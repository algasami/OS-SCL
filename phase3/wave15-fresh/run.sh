#!/usr/bin/env bash
# phase3/wave15-fresh (see README.md): Clean non-post-hoc fresh-seed confirmation (9 new nets, seeds 2070+).
#
#   bash phase3/wave15-fresh/run.sh train    # train 3 BEATs + 6 FS across GPUs 0, 2, 1 (~45-49 h, resumable)
#   bash phase3/wave15-fresh/run.sh status   # print live progress of all 9 runs + GPU status
#   bash phase3/wave15-fresh/run.sh records  # archive config.json, wall.csv, crashes.csv, curve.csv -> scores/
#   bash phase3/wave15-fresh/run.sh extract  # verified FS (3-shift TTA) + BEATs (L6/8/10/12) -> results/
#   bash phase3/wave15-fresh/run.sh score    # ONCE: frozen Wave 1 / 1.5 rules, 2-of-3 byte-identical -> scores/
set -uo pipefail
cd "$(dirname "$0")/../.."
S=phase3/wave15-fresh
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}
LOCKS=/tmp/os-scl-wave15-fresh-locks
CKPT=data/pretrained/hf/BEATs_iter3.pt
SHA=8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34

BEATS_RECIPE="--steps 10000 --warmup 960 --lr 1e-4 --wd 0.01 --micro_bs 16 --accum 16 --m 0.4 --arc_s 30
              --freq_mask 40 --time_mask 80 --amp bf16 --grad_ckpt 0 --sdpa 1 --num_workers 6
              --cache_dir data/cache --beats_ckpt $CKPT --valid_every 250 --state_every 500"

FS_G_RUNS=(SCLTFSTgramMFN_w15f_nogain_s2070 SCLTFSTgramMFN_w15f_nogain_s2071 SCLTFSTgramMFN_w15f_nogain_s2072 SCLTFSTgramMFN_w15f_nogain_s2073)
FS_S_RUNS=(SCLTFSTgramMFN_w15f_spec_s2070 SCLTFSTgramMFN_w15f_spec_s2071)
FS_ALL=("${FS_G_RUNS[@]}" "${FS_S_RUNS[@]}")
BT_ALL=(BEATsASD_w15f_bt_arc_s2070 BEATsASD_w15f_bt_arc_s2071 BEATsASD_w15f_bt_arc_s2072)

mkdir -p "$S/results" "$S/scores" "$LOCKS"

check_beats_ckpt() {
    echo "$SHA  $CKPT" | sha256sum -c > /dev/null || { echo "FAIL: $CKPT sha256 mismatch"; exit 1; }
}

train_beats_one() {
    local gpu=$1 seed=$2
    local desc="w15f_bt_arc_s${seed}"
    local ck="check_points/BEATsASD_${desc}"
    local log="$S/results/train_BEATsASD_${desc}.log"
    if [ -f "$ck/model.pth" ] && [ -f "$ck/done" ]; then
        echo "[$(date +%T)] skip ${desc} (done)"
        return 0
    fi
    while ! mkdir "${LOCKS}/gpu${gpu}" 2>/dev/null; do sleep 30; done
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    local t0=$(date +%s) resume="" attempt=1
    if [ -f "$ck/state_last.pth" ]; then resume="--crash_resume $ck/state_last.pth"; fi
    echo "[$(date +%T)] TRAIN BEATs start ${desc} gpu=${gpu} ${resume}" | tee -a "$log"
    while :; do
        # shellcheck disable=SC2086
        $PY ablation/beats/train_beats.py --gpu_num "$gpu" --seed "$seed" --desc "$desc" $BEATS_RECIPE $resume >> "$log" 2>&1
        rc=$?
        if ([ $rc -eq 0 ] || [ -f "$ck/done" ]) && [ -f "$ck/model.pth" ]; then
            rm -f "$ck/state_last.pth"
            echo "start,end,seconds,gpu" > "$ck/wall.csv"
            echo "$t0,$(date +%s),$(( $(date +%s) - t0 )),$gpu" >> "$ck/wall.csv"
            touch "$ck/done"
            rmdir "${LOCKS}/gpu${gpu}" 2>/dev/null || true
            echo "[$(date +%T)] TRAIN BEATs done ${desc}"
            return 0
        fi
        if [ $attempt -ge 4 ]; then
            rmdir "${LOCKS}/gpu${gpu}" 2>/dev/null || true
            echo "[$(date +%T)] FAIL BEATs ${desc} rc=${rc} after ${attempt} attempts"
            return 1
        fi
        attempt=$((attempt + 1))
        if [ -f "$ck/state_last.pth" ]; then resume="--crash_resume $ck/state_last.pth"; else resume=""; fi
        mkdir -p "$ck"
        [ -f "$ck/crashes.csv" ] || echo "time,rc,next_attempt" > "$ck/crashes.csv"
        echo "$(date +%s),${rc},${attempt}" >> "$ck/crashes.csv"
        echo "[$(date +%T)] RETRY BEATs ${desc} rc=${rc} attempt=${attempt} ${resume:-fresh}" | tee -a "$log"
    done
}

train_fs_one() {
    local gpu=$1 type=$2 seed=$3
    local desc="w15f_${type}_s${seed}"
    local flags="--wave_aug 1 --wave_aug_ops noise,shift"
    if [ "$type" = "spec" ]; then flags="$flags --spec_branch 1"; fi
    # shellcheck disable=SC2086
    ABL_ROOT=phase3 GPUS="$gpu" IDLE_SLEEP=15 bash ablation/train_one.sh wave15-fresh "$desc" 300 \
        --m 0.4 --fussion 1 --ht basic --num_workers 8 --seed "$seed" \
        --amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache --probe_every 5 $flags
}

extract_beats_one() {
    local gpu=$1 run=$2
    local log="$S/results/extract_${run}.log"
    if [ -f "$S/results/beats_emb/${run}/DONE" ]; then
        echo "[$(date +%T)] skip extract ${run} (DONE)"
        return 0
    fi
    for t in 1 2 3 4; do
        echo "[$(date +%T)] extract BEATs ${run} gpu=${gpu} try=${t}" | tee -a "$log"
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY phase3/beats-adabeam/extract.py \
            --gpu "$gpu" --mode finetuned --ckpt_dir check_points \
            --out "$S/results/beats_emb" --run "$run" >> "$log" 2>&1
        if [ -f "$S/results/beats_emb/${run}/DONE" ]; then
            echo "[$(date +%T)] extract BEATs done ${run}"
            return 0
        fi
        echo "[$(date +%T)] extract BEATs ${run} try ${t} failed: $(tail -1 "$log" | cut -c1-140)"
    done
    return 1
}

extract_fs_split() {
    local gpu=$1 split=$2
    local log="$S/results/extract_fs_${split}.log"
    for t in 1 2 3; do
        echo "[$(date +%T)] extract FS split=${split} gpu=${gpu} try=${t}" | tee -a "$log"
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY synthesis/fresh-confirm/extract.py \
            --gpu "$gpu" --split "$split" --out "$S/results/fs_emb" --runs "${FS_ALL[@]}" >> "$log" 2>&1 && {
            echo "[$(date +%T)] extract FS split=${split} done"
            return 0
        }
        echo "[$(date +%T)] extract FS split=${split} try ${t} failed: $(tail -1 "$log" | cut -c1-140)"
        sleep 10
    done
    return 1
}

rep_score() {
    local final="$S/scores" k j
    local base="$S/results/score_tries"
    mkdir -p "$base"
    for k in 1 2 3; do
        rm -rf "$base/$k"
        echo "[score] try $k starting ($(date))"
        if ! OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            "$PY" "$S/score.py" score "$PWD/$base/$k" > "$base/$k.log" 2>&1; then
            echo "[score] try $k FAILED: $(tail -5 "$base/$k.log")"
            rm -rf "$base/$k"
            continue
        fi
        for j in $(seq 1 $((k - 1))); do
            if [ -d "$base/$j" ] && diff -rq "$base/$j" "$base/$k" > /dev/null; then
                mkdir -p "$final"
                cp -p "$base/$k"/* "$final/"
                echo "[score] tries $j and $k agree byte-for-byte -> $final ($(date))"
                return 0
            fi
        done
        echo "[score] try $k finished, waiting for matching partner"
    done
    echo "FAIL score: no 2 of 3 tries agreed byte-for-byte"
    return 1
}

case "${1:?usage: run.sh train|status|records|extract|score}" in
train)
    check_beats_ckpt
    echo "=== wave15-fresh train start ($(date)) ==="
    # Balanced 3-GPU schedule (PCIe order 0 x16, 2 x4, 1 x1; 1 job per GPU):
    #   GPU 0: bt_arc s2070 (~18.3h) -> spec s2070 (~11.7h) -> nogain s2070 (~11.3h)  [~41.3h]
    #   GPU 2: bt_arc s2071 (~18.5h) -> spec s2071 (~11.9h) -> nogain s2071 (~11.5h)  [~41.9h]
    #   GPU 1: bt_arc s2072 (~21.5h) -> nogain s2072 (~13.7h) -> nogain s2073 (~13.7h) [~48.9h]
    (
        train_beats_one 0 2070 &&
        train_fs_one 0 spec 2070 &&
        train_fs_one 0 nogain 2070
    ) > "$S/results/worker_gpu0.log" 2>&1 & p0=$!
    (
        train_beats_one 2 2071 &&
        train_fs_one 2 spec 2071 &&
        train_fs_one 2 nogain 2071
    ) > "$S/results/worker_gpu2.log" 2>&1 & p2=$!
    (
        train_beats_one 1 2072 &&
        train_fs_one 1 nogain 2072 &&
        train_fs_one 1 nogain 2073
    ) > "$S/results/worker_gpu1.log" 2>&1 & p1=$!
    rc=0
    for p in $p0 $p2 $p1; do wait "$p" || rc=1; done
    echo "=== wave15-fresh train end rc=${rc} ($(date)) ==="
    exit "$rc" ;;

status)
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
    echo "--- Checkpoints (9 total) ---"
    for r in "${BT_ALL[@]}" "${FS_ALL[@]}"; do
        ck="check_points/$r"
        if [ -f "$ck/done" ]; then
            echo "  DONE   $r ($(tail -1 "$ck/wall.csv" 2>/dev/null || echo no-wall))"
        elif [ -d "$ck" ]; then
            echo "  RUN    $r (last mtime: $(stat -c '%y' "$ck" | cut -c1-19))"
        else
            echo "  WAIT   $r"
        fi
    done ;;

records)
    for r in "${BT_ALL[@]}" "${FS_ALL[@]}"; do
        ck="check_points/$r"
        [ -f "$ck/done" ] || { echo "MISSING done: $r"; exit 1; }
        mkdir -p "$S/scores/$r"
        cp -p "$ck/config.json" "$ck/wall.csv" "$S/scores/$r/"
        [ -f "$ck/crashes.csv" ] && cp -p "$ck/crashes.csv" "$S/scores/$r/"
    done
    # Distill FS training curves
    $PY ablation/distill_curves.py ../phase3/wave15-fresh
    # Distill BEATs training curves
    $PY -c "
import csv, os, re
PAT = re.compile(r'EPOCH:\s*(\d+)\s*\|\s*Train_loss:\s*([\d.eE+-]+)\s*\|\s*Train_accuracy:\s*([\d.eE+-]+)\s*\|\s*Valid_loss:\s*([\d.eE+-]+)\s*\|\s*Valid_accuracy:\s*([\d.eE+-]+)')
for s in (2070, 2071, 2072):
    r = f'BEATsASD_w15f_bt_arc_s{s}'
    txt = open(f'$S/results/train_{r}.log', errors='ignore').read().replace('\r', '\n')
    rows = sorted({int(m[0]): list(m) for m in PAT.findall(txt)}.values(), key=lambda x: int(x[0]))
    with open(f'$S/scores/{r}/curve.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['epoch', 'train_loss', 'train_acc', 'valid_loss', 'valid_acc']); w.writerows(rows)
    print(r, len(rows), 'rows')
"
    echo "records + curves archived -> $S/scores/" ;;

extract)
    # Must have records archived first (synthesis/fresh-confirm/extract.py reads scores/<run>/config.json)
    for r in "${FS_ALL[@]}"; do
        [ -f "$S/scores/$r/config.json" ] || { echo "Run 'records' before 'extract' (missing $r/config.json)"; exit 1; }
    done
    echo "=== Extracting 3 BEATs across GPUs 0, 2, 1 ($(date)) ==="
    extract_beats_one 0 BEATsASD_w15f_bt_arc_s2070 & p0=$!
    extract_beats_one 2 BEATsASD_w15f_bt_arc_s2071 & p2=$!
    extract_beats_one 1 BEATsASD_w15f_bt_arc_s2072 & p1=$!
    rc=0
    for p in $p0 $p2 $p1; do wait "$p" || rc=1; done
    [ "$rc" -eq 0 ] || { echo "BEATs extract FAILED"; exit 1; }
    echo "=== Extracting 6 FS (dev first to write meta.npz once, then train + eval in parallel) ($(date)) ==="
    extract_fs_split 0 dev || exit 1
    extract_fs_split 0 train & p0=$!
    extract_fs_split 2 eval  & p2=$!
    for p in $p0 $p2; do wait "$p" || rc=1; done
    echo "=== Extract end rc=${rc} ($(date)) ==="
    exit "$rc" ;;

score)
    rep_score ;;

*)
    echo "unknown stage: $1 (expected train|status|records|extract|score)"; exit 1 ;;
esac
