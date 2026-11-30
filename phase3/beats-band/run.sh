#!/usr/bin/env bash
# beats-band (see README): per-frequency-band kNN on BEATs' final tokens, inside X1f. Inference + CPU scoring.
#
#   bash phase3/beats-band/run.sh extract   # 3 BEATs nets, one per GPU (0, 2, 1) -> results/emb (scratch, ~1.3 GB each)
#   bash phase3/beats-band/run.sh dev       # DEV ONLY: dev_rules.csv, selection.json -> scores/
#   (commit scores/selection.json + scores/dev_rules.csv before the next stage; score.py eval refuses otherwise)
#   bash phase3/beats-band/run.sh eval      # systems.csv, bootstrap.json, decisions.json -> scores/
#   /home/f74134118/anaconda3/bin/python phase3/beats-band/make_plots.py
set -uo pipefail
cd "$(dirname "$0")/../.."
D=phase3/beats-band
PY=${PY:-/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python}
mkdir -p $D/results $D/scores

# score.py <stage> as independent processes until two write byte-identical output (smartlab1's RAM).
replicated() {
    local stage=$1 final=$2 k j
    local base=$D/results/${stage}_tries
    mkdir -p $base
    for k in 1 2 3 4 5 6; do
        rm -rf $base/$k
        if ! OMP_NUM_THREADS=8 $PY $D/score.py $stage "$PWD/$base/$k" > $base/$k.log 2>&1; then
            echo "try $k failed: $(tail -1 $base/$k.log | cut -c1-150)"; rm -rf $base/$k; continue
        fi
        for j in $(seq 1 $((k - 1))); do
            if [ -d $base/$j ] && diff -rq $base/$j $base/$k > /dev/null; then
                mkdir -p $final; cp -p $base/$k/* $final/
                echo "tries $j and $k agree byte for byte -> $final ($(date))"
                return 0
            fi
        done
        echo "try $k done, no agreeing partner yet"
    done
    echo "FAIL $stage: no two of 6 tries agreed; see $base/*.log"; return 1
}

extract_one() {   # gpu run; retried (faulty RAM segfaults); resumable (an existing npz is skipped)
    local g=$1 r=$2 t
    for t in 1 2 3; do
        $PY $D/extract.py --gpu $g --run $r > $D/results/extract_$r.log 2>&1 && return 0
        echo "extract $r try $t failed: $(tail -1 $D/results/extract_$r.log | cut -c1-150)"
    done
    return 1
}

links() {   # from-scratch members: symlink tree onto ensemble-g8's dumps (fresh-confirm writes a flat cache here)
    local SRC=/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb E=$D/results/fs_emb split f
    mkdir -p $E/flat
    ln -sfn "$(readlink -f $SRC/meta.npz)" $E/meta.npz
    for split in train dev eval; do
        mkdir -p $E/$split
        for f in $SRC/$split/SCLTFSTgramMFN_fc_*.npz; do ln -sfn "$(readlink -f "$f")" $E/$split/; done
    done
}

case ${1:?usage: run.sh extract|links|dev|eval} in
links) links ;;
extract)
    extract_one 0 BEATsASD_bt_arc_s2040 & p0=$!
    extract_one 2 BEATsASD_bt_arc_s2041 & p1=$!
    extract_one 1 BEATsASD_bt_arc_s2042 & p2=$!
    rc=0; for p in $p0 $p1 $p2; do wait $p || rc=1; done
    [ $rc = 0 ] && echo "extract done ($(date))" || echo "extract FAILED"; exit $rc ;;
dev)  links && replicated dev $D/scores ;;
eval) links && replicated eval $D/scores ;;
*) echo "unknown stage"; exit 1 ;;
esac
