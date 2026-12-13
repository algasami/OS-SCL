#!/usr/bin/env bash
# phase3/beats-adabeam: multi-layer BEATs + exact LOO LDN + standalone AdaBEAM/DMM.
#
#   bash phase3/beats-adabeam/run.sh extract   # 7 models across GPUs 0, 2, 1 -> results/emb/ (resumable)
#   bash phase3/beats-adabeam/run.sh links     # symlink ensemble-g8 from-scratch dumps -> results/fs_emb/
#   bash phase3/beats-adabeam/run.sh dev       # Stage A (dev IDs only; 2-of-3 byte-identical) -> scores/
#   (commit scores/selection.json + scores/dev_*.csv cleanly before Stage B; score.py eval refuses otherwise)
#   bash phase3/beats-adabeam/run.sh eval      # Stage B (eval once; 2-of-3 byte-identical) -> scores/
set -uo pipefail
cd "$(dirname "$0")/../.."
D=phase3/beats-adabeam
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}
CKPT_ARC=/home/f74134118/OS-SCL-beats/check_points
OLD_ARC=/home/f74134118/OS-SCL-beats/ablation/beats/results/emb
CKPT_CLEAN=check_points
OLD_CLEAN=phase3/beats-clean/results/emb
BEATS_CKPT=data/pretrained/hf/BEATs_iter3.pt
mkdir -p "$D/results" "$D/scores"

extract_one() {
    local g=$1 mode=$2 run=$3 ckpt_dir=${4:-} old_emb=${5:-} t
    local log="$D/results/extract_${run}.log"
    if [ -f "$D/results/emb/${run}/DONE" ]; then
        echo "[$(date +%T)] skip ${run} (DONE)"
        return 0
    fi
    local extra=()
    if [ "$mode" = "frozen" ]; then
        extra=(--beats_ckpt "$BEATS_CKPT")
    else
        extra=(--ckpt_dir "$ckpt_dir" --old_emb "$old_emb")
    fi
    for t in 1 2 3 4; do
        echo "[$(date +%T)] start ${run} (${mode}) gpu=${g} try=${t}" | tee -a "$log"
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY "$D/extract.py" \
            --gpu "$g" --mode "$mode" --run "$run" "${extra[@]}" >> "$log" 2>&1
        if [ -f "$D/results/emb/${run}/DONE" ]; then
            echo "[$(date +%T)] done ${run}"
            return 0
        fi
        echo "[$(date +%T)] extract ${run} try ${t} failed: $(tail -1 "$log" | cut -c1-150)"
    done
    echo "[$(date +%T)] FAIL ${run} after 4 tries"
    return 1
}

links() {
    local SRC=/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb E=$D/results/fs_emb split f
    mkdir -p "$E/flat"
    ln -sfn "$(readlink -f "$SRC/meta.npz")" "$E/meta.npz"
    for split in train dev eval; do
        mkdir -p "$E/$split"
        for f in "$SRC/$split"/SCLTFSTgramMFN_fc_*.npz; do
            ln -sfn "$(readlink -f "$f")" "$E/$split/"
        done
    done
}

# 2-of-3 byte-identical replicated scoring (smartlab1 faulty non-ECC host RAM guard).
rep_score() {
    local stage=$1 final="$D/scores"
    local a="$D/results/${stage}_try1" b="$D/results/${stage}_try2" c="$D/results/${stage}_try3"
    rm -rf "$a" "$b" "$c"
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 $PY "$D/score.py" "$stage" "$PWD/$a" > "$D/results/${stage}_try1.log" 2>&1 || {
        echo "try1 failed: $(tail -5 "$D/results/${stage}_try1.log")"; return 1; }
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 $PY "$D/score.py" "$stage" "$PWD/$b" > "$D/results/${stage}_try2.log" 2>&1 || {
        echo "try2 failed: $(tail -5 "$D/results/${stage}_try2.log")"; return 1; }
    if diff -rq "$a" "$b" > /dev/null; then
        mkdir -p "$final" && cp -p "$a"/* "$final/"
        echo "[$(date +%T)] ${stage}: tries 1 and 2 byte-identical -> ${final}"
        return 0
    fi
    echo "[$(date +%T)] ${stage}: MISMATCH tries 1 vs 2 (RAM flip); running try3"
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 $PY "$D/score.py" "$stage" "$PWD/$c" > "$D/results/${stage}_try3.log" 2>&1 || {
        echo "try3 failed: $(tail -5 "$D/results/${stage}_try3.log")"; return 1; }
    if diff -rq "$a" "$c" > /dev/null; then
        mkdir -p "$final" && cp -p "$a"/* "$final/"
        echo "[$(date +%T)] ${stage}: tries 1 and 3 byte-identical -> ${final}"
        return 0
    elif diff -rq "$b" "$c" > /dev/null; then
        mkdir -p "$final" && cp -p "$b"/* "$final/"
        echo "[$(date +%T)] ${stage}: tries 2 and 3 byte-identical -> ${final}"
        return 0
    fi
    echo "ABORT ${stage}: all 3 tries differed"
    return 1
}

case ${1:?usage: run.sh extract|links|dev|eval} in
links)
    links ;;
extract)
    # 1 job per GPU, assigned in 0 2 1 order (longest queue on GPU 0 PCIe x16)
    (
        extract_one 0 frozen BEATs_iter3_frozen &&
        extract_one 0 finetuned BEATsASD_bt_arc_s2040 "$CKPT_ARC" "$OLD_ARC" &&
        extract_one 0 finetuned BEATsASD_bt_clean_s2040 "$CKPT_CLEAN" "$OLD_CLEAN"
    ) & p0=$!
    (
        extract_one 2 finetuned BEATsASD_bt_arc_s2041 "$CKPT_ARC" "$OLD_ARC" &&
        extract_one 2 finetuned BEATsASD_bt_clean_s2041 "$CKPT_CLEAN" "$OLD_CLEAN"
    ) & p2=$!
    (
        extract_one 1 finetuned BEATsASD_bt_arc_s2042 "$CKPT_ARC" "$OLD_ARC" &&
        extract_one 1 finetuned BEATsASD_bt_clean_s2042 "$CKPT_CLEAN" "$OLD_CLEAN"
    ) & p1=$!
    rc=0
    for p in $p0 $p2 $p1; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] && echo "extract done ($(date))" || echo "extract FAILED"
    exit "$rc" ;;
dev)
    links && rep_score dev ;;
eval)
    links && rep_score eval ;;
*)
    echo "usage: run.sh extract|links|dev|eval"; exit 1 ;;
esac
