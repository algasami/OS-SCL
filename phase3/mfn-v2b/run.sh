#!/usr/bin/env bash
# phase3/mfn-v2b (see README.md): Late-epoch EMA checkpointing (--save_final 1) for M1_final & M1_slowema.
# Strictly capped to GPUs 0 & 2 only (GPU 1 ALWAYS left free per lab fairness policy).
#
#   bash phase3/mfn-v2b/run.sh smoke     # verify baseline + meta alignment
#   bash phase3/mfn-v2b/run.sh train     # train 6 runs (M1_final, M1_slowema x seeds 2070-72) on GPUs 0 & 2
#   bash phase3/mfn-v2b/run.sh status    # live progress + GPU status
#   bash phase3/mfn-v2b/run.sh records   # archive config.json, wall.csv, probe.csv, curve.csv -> scores/
#   bash phase3/mfn-v2b/run.sh extract   # verified 3-shift TTA + gmean dumps on GPUs 0 & 2 -> results/fs_emb/
#   bash phase3/mfn-v2b/run.sh dev       # Stage A (dev ONLY, 2-of-3 byte-identical -> scores/)
#   (commit scores/selection.json and scores/dev_*.csv cleanly before running eval)
#   bash phase3/mfn-v2b/run.sh eval      # Stage B (eval ONCE, 2-of-3 byte-identical -> scores/)
set -uo pipefail
cd "$(dirname "$0")/../.."
S=phase3/mfn-v2b
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}

M1F_RUNS=(SCLTFSTgramMFN_mfnv2b_m1f_s2070 SCLTFSTgramMFN_mfnv2b_m1f_s2071 SCLTFSTgramMFN_mfnv2b_m1f_s2072)
M1S_RUNS=(SCLTFSTgramMFN_mfnv2b_m1s_s2070 SCLTFSTgramMFN_mfnv2b_m1s_s2071 SCLTFSTgramMFN_mfnv2b_m1s_s2072)
CORE_RUNS=("${M1F_RUNS[@]}" "${M1S_RUNS[@]}")

mkdir -p "$S/results" "$S/scores"

train_one_arm() {
    local gpu=$1 arm=$2 seed=$3
    local desc="mfnv2b_${arm}_s${seed}"
    local extra=""
    case "$arm" in
        m1f) extra="--wave_aug 1 --wave_aug_ops noise,shift --ema_fix 1 --mixup_wavmel 1 --save_final 1" ;;
        m1s) extra="--wave_aug 1 --wave_aug_ops noise,shift --ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1" ;;
        *)   echo "unknown arm: $arm"; return 1 ;;
    esac
    # shellcheck disable=SC2086
    ABL_ROOT=phase3 GPUS="$gpu" IDLE_SLEEP=15 bash ablation/train_one.sh mfn-v2b "$desc" 300 \
        --m 0.4 --fussion 1 --ht basic --num_workers 8 --seed "$seed" \
        --amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache --probe_every 5 $extra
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
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" ablation/distill_curves.py ../phase3/mfn-v2b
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
    echo "=== phase3/mfn-v2b train start (2-GPU fairness cap: GPUs 0 & 2 ONLY; GPU 1 free) ($(date)) ==="
    (
        train_one_arm 0 m1f 2070 &&
        train_one_arm 0 m1s 2071 &&
        train_one_arm 0 m1f 2072
    ) > "$S/results/worker_gpu0.log" 2>&1 & p0=$!
    (
        train_one_arm 2 m1s 2070 &&
        train_one_arm 2 m1f 2071 &&
        train_one_arm 2 m1s 2072
    ) > "$S/results/worker_gpu2.log" 2>&1 & p2=$!
    rc=0
    for p in $p0 $p2; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] && echo "=== phase3/mfn-v2b train ALL DONE ($(date)) ===" || echo "=== phase3/mfn-v2b train FAILED ==="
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
