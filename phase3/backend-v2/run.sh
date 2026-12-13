#!/usr/bin/env bash
# phase3/backend-v2 (see README.md): Zero-retraining back-end scoring upgrades (CPU-only).
#
#   bash phase3/backend-v2/run.sh smoke  # syntax + dump/math verification (no dev/eval scoring)
#   bash phase3/backend-v2/run.sh raw    # extract verified results/raw_mel.npz (~1-2 min CPU)
#   bash phase3/backend-v2/run.sh dev    # Stage A (dev ONLY, 2-of-3 byte-identical -> scores/)
#   (commit scores/selection.json and scores/dev_*.csv cleanly before running eval)
#   bash phase3/backend-v2/run.sh eval   # Stage B (eval ONCE, 2-of-3 byte-identical -> scores/)
set -uo pipefail
cd "$(dirname "$0")/../.."
D=phase3/backend-v2
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}
mkdir -p "$D/results" "$D/scores"

# Run score.py <stage> in independent single-threaded processes until 2 of 3 agree byte-for-byte
# (smartlab1 non-ECC host RAM guard).
rep_score() {
    local stage=$1 final=$2 k j
    local base="$D/results/${stage}_tries"
    mkdir -p "$base"
    for k in 1 2 3; do
        rm -rf "$base/$k"
        echo "[$stage] try $k starting ($(date))"
        if ! OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            "$PY" "$D/score.py" "$stage" "$PWD/$base/$k" > "$base/$k.log" 2>&1; then
            echo "[$stage] try $k FAILED: $(tail -3 "$base/$k.log")"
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

run_raw() {
    local t
    for t in 1 2 3; do
        echo "[raw] try $t starting ($(date))"
        if OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            "$PY" "$D/tc_raw.py" --workers 8 > "$D/results/tc_raw.log" 2>&1; then
            tail -5 "$D/results/tc_raw.log"
            echo "[raw] done ($(date))"
            return 0
        fi
        echo "[raw] try $t FAILED: $(tail -3 "$D/results/tc_raw.log")"
    done
    echo "FAIL raw: 3 attempts failed; inspect $D/results/tc_raw.log"
    return 1
}

case "${1:?usage: run.sh smoke|raw|dev|eval}" in
smoke)
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m py_compile "$D/tc_raw.py" "$D/score.py"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$D/tc_raw.py" --smoke
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$D/score.py" smoke
    ;;
raw)  run_raw ;;
dev)  rep_score dev "$D/scores" ;;
eval) rep_score eval "$D/scores" ;;
*)    echo "unknown stage: $1 (expected smoke|raw|dev|eval)"; exit 1 ;;
esac
