#!/usr/bin/env bash
# phase3/frontend-v2 (see README.md): Replace redundant 65%-FLOPs TFgram with F1_stgram, F2_multires, F3_logspec.
# Strictly capped to GPUs 0 & 2 ONLY (GPU 1 ALWAYS left free per lab fairness policy).
#
#   bash phase3/frontend-v2/run.sh smoke     # verify B1 baseline + meta alignment
#   bash phase3/frontend-v2/run.sh train     # train 9 runs (F1, F2, F3 x seeds 2070-72) on GPUs 0 & 2 (~22-26 h)
#   bash phase3/frontend-v2/run.sh status    # live progress + GPU status
#   bash phase3/frontend-v2/run.sh records   # archive config.json, wall.csv, probe.csv, curve.csv -> scores/
#   bash phase3/frontend-v2/run.sh extract   # verified 3-shift TTA + gmean dumps on GPUs 0 & 2 -> results/fs_emb/
#   bash phase3/frontend-v2/run.sh dev       # Stage A (dev ONLY, 2-of-3 byte-identical -> scores/)
#   (commit scores/selection.json and scores/dev_*.csv cleanly before running eval)
#   bash phase3/frontend-v2/run.sh eval      # Stage B (eval ONCE, 2-of-3 byte-identical -> scores/)
set -uo pipefail
cd "$(dirname "$0")/../.."
S=phase3/frontend-v2
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}

F1_RUNS=(SCLTFSTgramMFN_fev2_f1_s2070 SCLTFSTgramMFN_fev2_f1_s2071 SCLTFSTgramMFN_fev2_f1_s2072)
F2_RUNS=(SCLTFSTgramMFN_fev2_f2_s2070 SCLTFSTgramMFN_fev2_f2_s2071 SCLTFSTgramMFN_fev2_f2_s2072)
F3_RUNS=(SCLTFSTgramMFN_fev2_f3_s2070 SCLTFSTgramMFN_fev2_f3_s2071 SCLTFSTgramMFN_fev2_f3_s2072)
CORE_RUNS=("${F1_RUNS[@]}" "${F2_RUNS[@]}" "${F3_RUNS[@]}")

mkdir -p "$S/results" "$S/scores"

train_one_arm() {
    local gpu=$1 arm=$2 seed=$3
    local desc="fev2_${arm}_s${seed}"
    local fussion=4 ht="basic" extra=""
    case "$arm" in
        f1) fussion=4; ht="basic"; extra="" ;;
        f2) fussion=8; ht="basic"; extra="" ;;
        f3) fussion=4; ht="wide";  extra="--spec_branch 1 --spec_log 1" ;;
        *)  echo "unknown arm: $arm"; return 1 ;;
    esac
    # Adopted M1_slowema training recipe on all candidate front-ends
    # shellcheck disable=SC2086
    ABL_ROOT=phase3 GPUS="$gpu" IDLE_SLEEP=15 bash ablation/train_one.sh frontend-v2 "$desc" 300 \
        --m 0.4 --fussion "$fussion" --ht "$ht" --num_workers 8 --seed "$seed" \
        --amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache --probe_every 5 \
        --wave_aug 1 --wave_aug_ops noise,shift --ema_fix 1 --ema_alpha 0.9999 \
        --mixup_wavmel 1 --save_final 1 $extra
}

archive_records() {
    local r ck dst
    for r in "${CORE_RUNS[@]}"; do
        ck="check_points/$r"
        dst="$S/scores/$r"
        if [ ! -f "$ck/done" ]; then
            echo "SKIP records for $r (not done)"
            continue
        fi
        mkdir -p "$dst"
        cp -p "$ck/config.json" "$dst/config.json"
        [ -f "$ck/wall.csv" ] && cp -p "$ck/wall.csv" "$dst/wall.csv"
        [ -f "$ck/crashes.csv" ] && cp -p "$ck/crashes.csv" "$dst/crashes.csv"
        [ -f "$ck/probe.csv" ] && cp -p "$ck/probe.csv" "$dst/probe.csv"
    done
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" ablation/distill_curves.py ../phase3/frontend-v2
    echo "archived records + curves -> $S/scores/"
}

extract_split() {
    local gpu=$1 split=$2
    local log="$S/results/extract_fs_${split}.log"
    local t
    for t in 1 2 3; do
        echo "[$(date +%T)] extract split=${split} gpu=${gpu} runs=${#CORE_RUNS[@]} try=${t}" | tee -a "$log"
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" synthesis/fresh-confirm/extract.py \
            --gpu "$gpu" --split "$split" --out "$S/results/fs_emb" --runs "${CORE_RUNS[@]}" >> "$log" 2>&1 && {
            echo "[$(date +%T)] extract split=${split} done"
            return 0
        }
        echo "[$(date +%T)] extract split=${split} try ${t} failed: $(tail -1 "$log" | cut -c1-140)"
        sleep 10
    done
    return 1
}

rep_score() {
    local stage=$1 final="$S/scores" k j
    local base="$S/results/${stage}_tries"
    mkdir -p "$base"
    for k in 1 2 3; do
        rm -rf "$base/$k"
        echo "[$stage] try $k starting ($(date))"
        if ! OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            "$PY" "$S/score.py" "$stage" "$PWD/$base/$k" > "$base/$k.log" 2>&1; then
            echo "[$stage] try $k FAILED: $(tail -5 "$base/$k.log")"
            rm -rf "$base/$k"
            continue
        fi
        for j in $(seq 1 $((k - 1))); do
            if [ -d "$base/$j" ] && diff -rq "$base/$j" "$base/$k" > /dev/null; then
                mkdir -p "$final"
                cp -p "$base/$k"/* "$final/"
                echo "[$stage] tries $j and $k agree byte-for-byte -> $final ($(date))"
                return 0
            fi
        done
        echo "[$stage] try $k finished, waiting for matching partner"
    done
    echo "FAIL $stage: no 2 of 3 tries agreed byte-for-byte; inspect $base/*.log"
    return 1
}

show_status() {
    echo "=== GPU STATUS ==="
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
    echo "=== RUN PROGRESS ==="
    local r ck ep
    for r in "${CORE_RUNS[@]}"; do
        ck="check_points/$r"
        if [ -f "$ck/done" ]; then
            echo "  DONE  $r ($(tail -1 "$ck/wall.csv" 2>/dev/null || echo no-wall))"
        elif [ -d "$ck" ]; then
            ep=$(tail -1 "$ck/probe.csv" 2>/dev/null | cut -d, -f1 || echo "starting")
            echo "  RUN   $r (last_probe_ep=${ep:-starting})"
        else
            echo "  WAIT  $r"
        fi
    done
}

case "${1:?usage: run.sh smoke|train|status|records|extract|dev|eval}" in
smoke)
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m py_compile "$S/score.py"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$S/score.py" smoke
    ;;
train)
    echo "=== phase3/frontend-v2 train start (2-GPU fairness cap: GPUs 0 & 2 ONLY; GPU 1 free) ($(date)) ==="
    # Balanced 2-GPU schedule: 5 lighter runs on GPU 0 (x16), 4 runs (incl. 2 f3) on GPU 2 (x4).
    (
        train_one_arm 0 f1 2070 &&
        train_one_arm 0 f2 2070 &&
        train_one_arm 0 f3 2070 &&
        train_one_arm 0 f1 2072 &&
        train_one_arm 0 f2 2072
    ) > "$S/results/worker_gpu0.log" 2>&1 & p0=$!
    (
        train_one_arm 2 f1 2071 &&
        train_one_arm 2 f2 2071 &&
        train_one_arm 2 f3 2071 &&
        train_one_arm 2 f3 2072
    ) > "$S/results/worker_gpu2.log" 2>&1 & p2=$!
    rc=0
    for p in $p0 $p2; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] && echo "=== phase3/frontend-v2 train ALL DONE ($(date)) ===" || echo "=== phase3/frontend-v2 train FAILED ==="
    exit "$rc"
    ;;
status)  show_status ;;
records) archive_records ;;
extract)
    ( extract_split 0 train ) & p0=$!
    ( extract_split 2 dev && extract_split 2 eval ) & p2=$!
    rc=0
    for p in $p0 $p2; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] && echo "=== extract ALL DONE ($(date)) ===" || echo "=== extract FAILED ==="
    exit "$rc"
    ;;
dev)  rep_score dev ;;
eval) rep_score eval ;;
*)    echo "unknown stage: $1"; exit 1 ;;
esac
