"""R0 two ways: score.py's R0 (extract.py's batched pass) against eval.py's own CSVs (batch size 1).

Reads scores/ only. Writes <src>/r0_crosscheck.csv and prints the largest gap. A run without eval.py CSVs is
skipped. This is a check on the extraction, not a decision: F1-F6 use score.py's numbers.

    python crosscheck.py                     fresh runs (after `run.sh score` and `run.sh evalpy`)
    python crosscheck.py scores/dryrun_p1    the dry run's phase-1 seeds against their archived eval.py CSVs
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'ablation'))
from scores_path import scores_csv  # noqa: E402

SRC = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else 'scores')


TOL = 0.05


def main():
    with open(os.path.join(SRC, 'single.csv'), encoding='UTF-8') as f:
        rows = [r for r in csv.DictReader(f) if r['rule'] == 'R0']
    mach_path = os.path.join(SRC, 'single_machines.csv')
    mach_rows = {}
    if os.path.exists(mach_path):
        with open(mach_path, encoding='UTF-8') as f:
            for r in csv.DictReader(f):
                if r['rule'] == 'R0':
                    mach_rows[(r['run'], r['dataset'], r['machine'])] = r
    out, missing, worst, worst_mach = [], [], 0.0, 0.0
    for r in rows:
        try:
            with open(scores_csv(r['run'], r['dataset']), encoding='UTF-8') as f:
                ev_rows = list(csv.DictReader(f))
        except FileNotFoundError:
            missing.append((r['run'], r['dataset']))
            continue
        o = [x for x in ev_rows if x['scope'] == 'overall']
        if not o:
            missing.append((r['run'], r['dataset']))
            continue
        line = [r['run'], r['dataset']]
        for k in ('AUC', 'pAUC', 'mAUC'):
            a, b = float(r[k]), 100 * float(o[0][k])
            worst = max(worst, abs(a - b))
            line += [f'{a:.4f}', f'{b:.3f}', f'{a - b:+.4f}']
        for x in ev_rows:
            if x['scope'] == 'machine':
                mr = mach_rows.get((r['run'], r['dataset'], x['machine']))
                if mr is not None:
                    for k in ('AUC', 'pAUC', 'mAUC'):
                        worst_mach = max(worst_mach, abs(float(mr[k]) - 100 * float(x[k])))
        out.append(line)
    if missing:
        raise SystemExit(f'ABORT: missing eval.py CSV for {len(missing)} pair(s): {missing}')
    if not out:
        raise SystemExit('ABORT: no R0 rows found in single.csv')
    with open(os.path.join(SRC, 'r0_crosscheck.csv'), 'w', newline='', encoding='UTF-8') as f:
        w = csv.writer(f)
        w.writerow(['run', 'dataset'] + [f'{k}_{s}' for k in ('AUC', 'pAUC', 'mAUC') for s in ('score', 'evalpy', 'diff')])
        w.writerows(out)
    print(f'{len(out)} run x set pairs, max |score.py - eval.py| overall={worst:.4f}, '
          f'per-machine={worst_mach:.4f} points (tol {TOL}) -> r0_crosscheck.csv')
    if worst > TOL or worst_mach > TOL:
        raise SystemExit(f'ABORT: crosscheck exceeded tolerance {TOL}: overall={worst:.4f}, per-machine={worst_mach:.4f}')


if __name__ == '__main__':
    main()
