#!/usr/bin/env bash
# phase3/beats-clean -- clean BEATs fine-tune (--backbone_lr 1e-5 --lr 1e-4 --steps 2000).
#
#   bash phase3/beats-clean/run.sh train          # train 3 seeds in parallel on GPUs 0, 2, 1
#   GPU=0 bash phase3/beats-clean/run.sh extract  # extract fp32 embeddings -> results/emb
#   bash phase3/beats-clean/run.sh links          # symlink ensemble-g8 dumps -> results/emb_eg8
#   bash phase3/beats-clean/run.sh dev            # stage A (dev only; replicated byte-identical)
#   bash phase3/beats-clean/run.sh eval           # stage B (after stage A is committed)
#   bash phase3/beats-clean/run.sh curves         # save config.json + curve.csv -> scores/
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}
S=phase3/beats-clean
SEEDS=(2040 2041 2042)
GPUS_MAP=(0 2 1)
CKPT=data/pretrained/hf/BEATs_iter3.pt
RECIPE="--steps 2000 --warmup 200 --backbone_lr 1e-5 --lr 1e-4 --wd 0.01 --micro_bs 16 --accum 16
        --m 0.4 --arc_s 30 --freq_mask 40 --time_mask 80 --amp bf16 --grad_ckpt 0 --sdpa 1
        --num_workers 6 --cache_dir data/cache --beats_ckpt $CKPT --valid_every 200 --state_every 400"
RUNS=$(for s in "${SEEDS[@]}"; do printf 'BEATsASD_bt_clean_s%s ' "$s"; done)
SRC_EG8=/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb
mkdir -p "$S/results"

train_one() {
    local seed=$1 gpu=$2
    local desc="bt_clean_s${seed}"
    local ck="check_points/BEATsASD_${desc}"
    local log="$S/results/train_BEATsASD_${desc}.log"
    if [ -f "$ck/model.pth" ] && [ -f "$ck/done" ]; then
        echo "[$(date +%T)] skip ${desc} (done)"; return 0
    fi
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    local resume="" attempt=1
    if [ -f "$ck/state_last.pth" ]; then resume="--crash_resume $ck/state_last.pth"; fi
    while :; do
        echo "[$(date +%T)] start ${desc} gpu=${gpu} attempt=${attempt} ${resume}" | tee -a "$log"
        $PY ablation/beats/train_beats.py --gpu_num "$gpu" --seed "$seed" --desc "$desc" $RECIPE $resume >> "$log" 2>&1
        rc=$?
        if ([ $rc -eq 0 ] || [ -f "$ck/done" ]) && [ -f "$ck/model.pth" ]; then
            rm -f "$ck/state_last.pth"
            touch "$ck/done"
            echo "[$(date +%T)] done ${desc} (rc=${rc})"
            return 0
        fi
        if [ $attempt -ge 4 ]; then
            echo "[$(date +%T)] FAIL ${desc} rc=${rc} after ${attempt} attempts"
            return 1
        fi
        attempt=$((attempt + 1))
        if [ -f "$ck/state_last.pth" ]; then resume="--crash_resume $ck/state_last.pth"; else resume=""; fi
    done
}

rep_score() {
    local stage=$1
    local a="$S/results/${stage}_try1" b="$S/results/${stage}_try2"
    rm -rf "$a" "$b"
    $PY "$S/score.py" "$stage" "$a" || return 1
    $PY "$S/score.py" "$stage" "$b" || return 1
    if diff -rq "$a" "$b"; then
        mkdir -p "$S/scores"
        cp -f "$a"/* "$S/scores/"
        echo "[$(date +%T)] ${stage}: tries 1 and 2 byte-identical -> $S/scores/"
    else
        echo "[$(date +%T)] ${stage}: MISMATCH between tries 1 and 2 (RAM flip); retrying try3"
        local c="$S/results/${stage}_try3"
        rm -rf "$c"
        $PY "$S/score.py" "$stage" "$c" || return 1
        if diff -rq "$a" "$c"; then
            mkdir -p "$S/scores"; cp -f "$a"/* "$S/scores/"
        elif diff -rq "$b" "$c"; then
            mkdir -p "$S/scores"; cp -f "$b"/* "$S/scores/"
        else
            echo "ABORT: all 3 tries differed"; return 1
        fi
    fi
}

case ${1:-} in
train)
    pids=()
    for i in 0 1 2; do
        train_one "${SEEDS[$i]}" "${GPUS_MAP[$i]}" &
        pids+=($!)
        sleep 3
    done
    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    exit $fail ;;
extract)
    $PY ablation/beats/extract.py --gpu "${GPU:-0}" --out "$S/results/emb" --runs $RUNS ;;
links)
    mkdir -p "$S/results/emb_eg8"
    ln -sfn "$SRC_EG8/meta.npz" "$S/results/emb_eg8/meta.npz"
    for sp in train dev eval; do ln -sfn "$SRC_EG8/$sp" "$S/results/emb_eg8/$sp"; done ;;
dev|eval)
    rep_score "$1" ;;
curves)
    for r in $RUNS; do
        mkdir -p "$S/scores/$r"
        cp "check_points/$r/config.json" "$S/scores/$r/"
    done
    $PY -c "
import csv, os, re
PAT = re.compile(r'EPOCH:\s*(\d+)\s*\|\s*Train_loss:\s*([\d.eE+-]+)\s*\|\s*Train_accuracy:\s*([\d.eE+-]+)\s*\|\s*Valid_loss:\s*([\d.eE+-]+)\s*\|\s*Valid_accuracy:\s*([\d.eE+-]+)')
for s in (2040, 2041, 2042):
    r = f'BEATsASD_bt_clean_s{s}'
    txt = open(f'$S/results/train_{r}.log', errors='ignore').read().replace('\r', '\n')
    rows = sorted({int(m[0]): list(m) for m in PAT.findall(txt)}.values(), key=lambda x: int(x[0]))
    with open(f'$S/scores/{r}/curve.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['epoch', 'train_loss', 'train_acc', 'valid_loss', 'valid_acc']); w.writerows(rows)
    print(r, len(rows), 'rows')
" ;;
*)
    sed -n 2,9p "$0"; exit 1 ;;
esac
