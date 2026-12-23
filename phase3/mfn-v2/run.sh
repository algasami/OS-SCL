#!/usr/bin/env bash
# phase3/mfn-v2 (see README.md): Fixing 4 from-scratch training bugs + Sub-Cluster ArcFace & BNNeck.
#
#   bash phase3/mfn-v2/run.sh train      # train 9 runs (M1, M2, M3 x seeds 2070-72) across GPUs 0, 2, 1
#   bash phase3/mfn-v2/run.sh train_m4   # optional Stage A2: train 3 runs (M4_all x seeds 2070-72)
#   bash phase3/mfn-v2/run.sh status     # live progress + GPU status
#   bash phase3/mfn-v2/run.sh records    # archive config.json, wall.csv, crashes.csv, curve.csv -> scores/
#   bash phase3/mfn-v2/run.sh extract    # verified 3-shift TTA + gmean dumps -> results/fs_emb/
#   bash phase3/mfn-v2/run.sh dev        # Stage A (dev ONLY, 2-of-3 byte-identical -> scores/)
#   (commit scores/selection.json and scores/dev_*.csv cleanly before running eval)
#   bash phase3/mfn-v2/run.sh eval       # Stage B (eval ONCE, 2-of-3 byte-identical -> scores/)
set -uo pipefail
cd "$(dirname "$0")/../.."
S=phase3/mfn-v2
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}
SEEDS=(2070 2071 2072)

M1_RUNS=(SCLTFSTgramMFN_mfnv2_m1_s2070 SCLTFSTgramMFN_mfnv2_m1_s2071 SCLTFSTgramMFN_mfnv2_m1_s2072)
M2_RUNS=(SCLTFSTgramMFN_mfnv2_m2_s2070 SCLTFSTgramMFN_mfnv2_m2_s2071 SCLTFSTgramMFN_mfnv2_m2_s2072)
M3_RUNS=(SCLTFSTgramMFN_mfnv2_m3_s2070 SCLTFSTgramMFN_mfnv2_m3_s2071 SCLTFSTgramMFN_mfnv2_m3_s2072)
M4_RUNS=(SCLTFSTgramMFN_mfnv2_m4_s2070 SCLTFSTgramMFN_mfnv2_m4_s2071 SCLTFSTgramMFN_mfnv2_m4_s2072)
CORE_RUNS=("${M1_RUNS[@]}" "${M2_RUNS[@]}" "${M3_RUNS[@]}")

mkdir -p "$S/results" "$S/scores"

train_one_arm() {
    local gpu=$1 arm=$2 seed=$3
    local desc="mfnv2_${arm}_s${seed}"
    local ht="basic" extra=""
    case "$arm" in
        m1) extra="--wave_aug 1 --wave_aug_ops noise,shift --ema_fix 1 --mixup_wavmel 1" ;;
        m2) extra="--aug_v2 1 --ema_fix 1 --mixup_wavmel 1" ;;
        m3) ht="wide"; extra="--wave_aug 1 --wave_aug_ops noise,shift --ema_fix 1 --mixup_wavmel 1 --arc_sub 16" ;;
        m4) ht="wide"; extra="--aug_v2 1 --ema_fix 1 --mixup_wavmel 1 --arc_sub 16" ;;
        *)  echo "unknown arm: $arm"; return 1 ;;
    esac
    # shellcheck disable=SC2086
    ABL_ROOT=phase3 GPUS="$gpu" IDLE_SLEEP=15 bash ablation/train_one.sh mfn-v2 "$desc" 300 \
        --m 0.4 --fussion 1 --ht "$ht" --num_workers 8 --seed "$seed" \
        --amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache --probe_every 5 $extra
}

present_runs() {
    local out=("${CORE_RUNS[@]}")
    if [ -f "check_points/${M4_RUNS[0]}/done" ] && [ -f "check_points/${M4_RUNS[1]}/done" ] && [ -f "check_points/${M4_RUNS[2]}/done" ]; then
        out+=("${M4_RUNS[@]}")
    fi
    echo "${out[@]}"
}

archive_records() {
    local runs r ck dst
    read -r -a runs <<< "$(present_runs)"
    for r in "${runs[@]}"; do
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
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" ablation/distill_curves.py ../phase3/mfn-v2
    echo "archived records + curves -> $S/scores/"
}

extract_split() {
    local gpu=$1 split=$2
    local log="$S/results/extract_fs_${split}.log"
    local runs t
    read -r -a runs <<< "$(present_runs)"
    for t in 1 2 3; do
        echo "[$(date +%T)] extract split=${split} gpu=${gpu} runs=${#runs[@]} try=${t}" | tee -a "$log"
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" synthesis/fresh-confirm/extract.py \
            --gpu "$gpu" --split "$split" --out "$S/results/fs_emb" --runs "${runs[@]}" >> "$log" 2>&1 && {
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
    for r in "${CORE_RUNS[@]}" "${M4_RUNS[@]}"; do
        ck="check_points/$r"
        if [ -f "$ck/done" ]; then
            echo "  DONE  $r ($(tail -1 "$ck/wall.csv" 2>/dev/null || echo no-wall))"
        elif [ -d "$ck" ]; then
            ep=$(grep -oE 'EPOCH: [0-9]+' "$S/results/train_${r#SCLTFSTgramMFN_}.log" 2>/dev/null | tail -1 || echo "starting")
            echo "  RUN   $r ($ep)"
        else
            echo "  WAIT  $r"
        fi
    done
}

case "${1:?usage: run.sh train|train_m4|status|records|extract|dev|eval|smoke}" in
smoke)
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m py_compile "$S/score.py"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$S/score.py" smoke
    ;;
train)
    echo "=== phase3/mfn-v2 train start ($(date)) ==="
    # Balanced 3-GPU schedule (PCIe order 0 x16, 2 x4, 1 x1; 1 job per GPU):
    # Each arm runs its 3 seeds in parallel (M1 finishes ~13h, M2 ~26h, M3 ~40h).
    (
        train_one_arm 0 m1 2070 &&
        train_one_arm 0 m2 2070 &&
        train_one_arm 0 m3 2070
    ) > "$S/results/worker_gpu0.log" 2>&1 & p0=$!
    (
        train_one_arm 2 m1 2071 &&
        train_one_arm 2 m2 2071 &&
        train_one_arm 2 m3 2071
    ) > "$S/results/worker_gpu2.log" 2>&1 & p2=$!
    (
        train_one_arm 1 m1 2072 &&
        train_one_arm 1 m2 2072 &&
        train_one_arm 1 m3 2072
    ) > "$S/results/worker_gpu1.log" 2>&1 & p1=$!
    rc=0
    for p in $p0 $p2 $p1; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] && echo "=== phase3/mfn-v2 train ALL DONE ($(date)) ===" || echo "=== phase3/mfn-v2 train FAILED ==="
    exit "$rc"
    ;;
train_m4)
    echo "=== phase3/mfn-v2 optional M4 train start ($(date)) ==="
    ( train_one_arm 0 m4 2070 ) > "$S/results/worker_m4_gpu0.log" 2>&1 & p0=$!
    ( train_one_arm 2 m4 2071 ) > "$S/results/worker_m4_gpu2.log" 2>&1 & p2=$!
    ( train_one_arm 1 m4 2072 ) > "$S/results/worker_m4_gpu1.log" 2>&1 & p1=$!
    rc=0
    for p in $p0 $p2 $p1; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] && echo "=== phase3/mfn-v2 M4 ALL DONE ($(date)) ===" || echo "=== phase3/mfn-v2 M4 FAILED ==="
    exit "$rc"
    ;;
status)  show_status ;;
records) archive_records ;;
extract)
    # 1 job per GPU: longest split (train) on GPU 0 (PCIe x16), dev on GPU 2, eval on GPU 1
    ( extract_split 0 train ) & p0=$!
    ( extract_split 2 dev   ) & p2=$!
    ( extract_split 1 eval  ) & p1=$!
    rc=0
    for p in $p0 $p2 $p1; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] && echo "=== extract ALL DONE ($(date)) ===" || echo "=== extract FAILED ==="
    exit "$rc"
    ;;
dev)  rep_score dev ;;
eval) rep_score eval ;;
*)    echo "unknown stage: $1"; exit 1 ;;
esac
