#!/usr/bin/env python
"""beats-band: pooled-token kNN rules for X1f's BEATs members (README, pre-registered at 613a850).

    python phase3/beats-band/score.py dev  [out]   # DEV ONLY: dev_rules.csv, selection.json
    python phase3/beats-band/score.py eval [out]   # rules.csv (dev + eval), bootstrap.json, decisions.json;
                                                   # refuses unless scores/selection.json is committed, unmodified
Run both through run.sh (independent processes until two outputs are byte-identical; smartlab1's RAM).

From-scratch members, GS12f, X1f and the bootstrap come from ../../synthesis/ensemble-g8/score.py's machinery
(imported, as ../beats-count does). The BEATs feature z-scores come from ../../ablation/pooled-knn/score.py's
Bank (imported); this file adds only the six README candidates, each re-z-scored on the bank (leave-one-out):
    M0 = zK'   M1 = z(zK' + zGmean)   M2 = z(zK' + zGmax)   M3 = z(zK' + zBmean)   M4 = z(zK' + zBmax)
    M5 = z(zK' + zGmean + zGmax + zBmean + zBmax)
X1f[Mi] = GS12f + 1.5 * sum_B Mi(B), added in seed order. Checks: M0 == ensemble-g8's BEATs vector (<1e-6);
GS12f + 1.5 * (ensemble-g8 BEATs vectors) == X1f bit for bit; X1f and GS12f match ensembles.csv (<5e-4).
"""
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))


def _imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # paired_boot's pool forks; module names must resolve
    spec.loader.exec_module(mod)
    return mod


eg = _imp('eg_score', os.path.join(REPO, 'synthesis', 'ensemble-g8', 'score.py'))
pks = _imp('pk_score', os.path.join(REPO, 'ablation', 'pooled-knn', 'score.py'))
fc, ge = eg.fc, eg.ge
N = fc.N
MACH = list(ge.MACH)
TOL = eg.TOL
COMMITTED = os.path.join(REPO, 'synthesis', 'ensemble-g8', 'scores', 'ensembles.csv')
FS_EMB = os.path.join(HERE, 'results', 'fs_emb')        # symlink tree onto ../OS-SCL-syn-fresh (run.sh links)
BAND_EMB = os.path.join(HERE, 'results', 'emb')         # extract.py
OLD_META = '/home/f74134118/OS-SCL-beats/ablation/beats/results/emb/meta.npz'
SCORES = os.path.join(HERE, 'scores')
SEL_REL = 'phase3/beats-band/scores/selection.json'
DEV_REL = 'phase3/beats-band/scores/dev_rules.csv'
G_SEEDS, S_SEEDS = (2060, 2061, 2062, 2063, 2064, 2065, 2066, 2067), (2060, 2061, 2062, 2063)
B_RUNS = [f'BEATsASD_bt_arc_s{s}' for s in (2040, 2041, 2042)]
W_B = 1.5
RULES = ('M0', 'M1', 'M2', 'M3', 'M4', 'M5')
CAND = RULES[1:]
TERMS = {'M1': ('Gmean',), 'M2': ('Gmax',), 'M3': ('Bmean',), 'M4': ('Bmax',),
         'M5': ('Gmean', 'Gmax', 'Bmean', 'Bmax')}
TIE, STOP = 0.05, 0.05                                   # README selection tie; stop rule
D1A = 0.20
HEADER = ['system', 'kind', 'rule', 'member', 'dataset', 'machine', *fc.COLS]


def f4(x):
    return f'{x:.4f}'


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def read(path):
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- BEATs member rules
class BBank(pks.Bank):
    """pooled-knn's Bank plus the README candidates, each re-z-scored on the bank (leave-one-out)."""

    @staticmethod
    def _z(raw, st, fit=False):
        o = pks.Bank._z(raw, st, fit)

        def z(name, x):
            if fit:
                st[name] = (x.mean(0), x.std(0))
            mu, sd = st[name]
            return (x - mu) / sd
        o['M0'] = o['zKp']
        for r, terms in TERMS.items():
            o[r] = z(r, o['zKp'] + sum(o[t] for t in terms))
        return o

    def score(self, te, labels):
        """pooled-knn's Bank.score, range-checking only the terms used here. BEATs' training CE is ~0 with
        a tiny spread, so zR0p (and S1p, C1..C6 built on it) overflows pooled-knn's 1e6 check; none is used."""
        keep = RULES + ('zKp', 'Gmean', 'Gmax', 'Bmean', 'Bmax')
        out = {k: np.full(len(labels), np.nan) for k in keep}
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            for c in np.unique(labels):
                msk = labels == c
                b, st = self.ids[c]
                q = {k: pks.l2b(k, te[k][msk]) for k in ('pre', 'gmean', 'gmax', 'bmean', 'bmax')}
                o = self._z(self._raw(q, te['ce'][msk], b), st)
                for k in keep:
                    assert np.isfinite(o[k]).all() and np.abs(o[k]).max() < 1e6, (c, k)
                    out[k][msk] = o[k]
        return out


bxe = _imp('bb_extract', os.path.join(HERE, 'extract.py'))     # chk_ok, drop: the row-checksum layer
KEYS = bxe.KEYS


class Rows:
    """One BEATs net's dump (extract.py layout). Rows are read per machine ID from disk with the page cache
    dropped first, and every row is checked against its GPU-computed checksum; a failing read is retried.
    smartlab1's host RAM flips bits: a 1.7 GB dump read whole came back different on every read."""

    def __init__(self, run):
        self.od = os.path.join(BAND_EMB, run)
        assert os.path.exists(os.path.join(self.od, 'DONE')), f'{run}: extraction not finished'
        self.chk = {}
        for s in ('tr', 'te'):
            p = os.path.join(self.od, f'chk_{s}.npz')
            c1, c2 = dict(np.load(p)), dict(np.load(p))
            assert all(np.array_equal(c1[k], c2[k]) for k in KEYS), f'{p} read back differently'
            self.chk[s] = c1
        mt = dict(np.load(os.path.join(self.od, 'meta.npz')))
        self.valid = mt['valid'].astype(bool)
        self.retries = 0

    def read(self, s, idx, tries=6):
        out = {}
        for k in KEYS:
            p = os.path.join(self.od, f'{s}_{k}.npy')
            for t in range(tries):
                bxe.drop(p)
                x = np.array(np.load(p, mmap_mode='r')[idx])
                if bxe.chk_ok(x, self.chk[s][k][idx]).all():
                    break
                self.retries += 1
            else:
                raise IOError(f'{p}: rows of this ID failed their checksum on {tries} reads')
            out[k] = x
        return out

    def intact(self, s, idx, arrs):
        return all(bxe.chk_ok(arrs[k], self.chk[s][k][idx]).all() for k in KEYS)


def beats_rules(run, m):
    """{rule: vector over all test clips, ge.meta order} for one BEATs net, scored one machine ID at a time
    (pooled-knn's Bank is per ID anyway: bank, z-statistics and queries never cross IDs)."""
    R = Rows(run)
    trl, tel = m['tr_label'], m['te_label']
    keep = RULES + ('zKp', 'Gmean', 'Gmax', 'Bmean', 'Bmax')
    out = {k: np.full(len(tel), np.nan) for k in keep}
    redo = 0
    for c in np.unique(tel):
        ti, qi = np.flatnonzero(trl == c), np.flatnonzero(tel == c)
        for t in range(4):
            tr, te = R.read('tr', ti), R.read('te', qi)
            tr['valid'] = R.valid[ti]
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                o = BBank(tr, trl[ti]).score(te, tel[qi])
            if R.intact('tr', ti, tr) and R.intact('te', qi, te):     # nothing flipped while in use
                break
            redo += 1
        else:
            raise IOError(f'{run} ID {c}: inputs changed in RAM during scoring on 4 tries')
        for k in keep:
            out[k][qi] = o[k]
    assert all(np.isfinite(v).all() for v in out.values()), run
    return ({r: out[r] for r in RULES}, {t: out[t] for t in keep[len(RULES):]},
            dict(read_retries=R.retries, id_redos=redo))


def vectors():
    m = ge.meta()
    ge.check_meta(os.path.join(FS_EMB, 'meta.npz'), m)
    ge.check_meta(OLD_META, m)
    sc = ([(fc.flat_path(FS_EMB, f'{N}fc_nogain_s{s}', m), 'G') for s in G_SEEDS] +
          [(fc.flat_path(FS_EMB, f'{N}fc_spec_s{s}', m), 'S') for s in S_SEEDS])
    assert fc.BEATS == B_RUNS, fc.BEATS
    bm = [(ge.dump_path(r), 'B') for r in B_RUNS]
    V = {'GS12f': fc.ens_vector(sc, {'G': 1.0, 'S': 1.0}),
         'X1f': fc.ens_vector(sc + bm, {'G': 1.0, 'S': 1.0, 'B': W_B})}
    ge_single = [fc.ens_vector([b], {'B': 1.0}) for b in bm]
    blk = V['GS12f']
    for v in ge_single:
        blk = blk + W_B * v
    assert np.array_equal(blk, V['X1f']), 'ABORT: GS12f + 1.5 * BEATs singles != X1f'
    single, terms, chk = {}, {}, {}
    for i, r in enumerate(B_RUNS):
        a, b, io = beats_rules(r, m)
        single[r], terms[r] = a, b
        print(r, 'io', io, flush=True)
        d = float(np.abs(a['M0'] - ge_single[i]).max())
        # 1e-4, not 1e-6: the re-extracted pre differs from ablation/beats' by <= 1.1e-4 (GPU fp32; extract.json P0),
        # and the LOO z-scaling amplifies it. Every candidate, M0 included, is built from the same new dumps.
        assert d < 1e-4, f'ABORT: {r} M0 differs from ensemble-g8 zK\' by {d}'
        chk[f'{r}_M0_vs_ensemble_g8_max_abs'] = d
    for rule in RULES:
        s = V['GS12f']
        for r in B_RUNS:
            s = s + W_B * single[r][rule]
        V[f'X1f[{rule}]'] = s
        V[f'X1f-lite[{rule}]'] = V['GS12f'] + 4.5 * single[B_RUNS[0]][rule]
    return V, single, terms, chk


# ----------------------------------------------------------------------------- metrics
def rows(ev, ds, V, single):
    R, out = {}, []
    for n in ['GS12f', 'X1f'] + [f'X1f[{r}]' for r in RULES] + [f'X1f-lite[{r}]' for r in RULES]:
        R[n] = fc.metrics(ev, V[n])
        kind = 'lite' if n.startswith('X1f-lite') else 'ensemble'
        rule = n.split('[')[1][:-1] if '[' in n else ''
        out += emit(n, kind, rule, '', ds, R[n])
    for rule in RULES:
        acc = []
        for r in B_RUNS:
            R[(r, rule)] = fc.metrics(ev, single[r][rule])
            acc.append(R[(r, rule)])
            out += emit(f'single[{rule}]', 'single', rule, r, ds, R[(r, rule)])
        mean = ({c: float(np.mean([x[0][c] for x in acc])) for c in fc.COLS},
                {mm: {c: float(np.mean([x[1][mm][c] for x in acc])) for c in fc.COLS} for mm in MACH})
        R[('mean', rule)] = mean
        out += emit(f'single[{rule}]', 'single', rule, 'mean', ds, mean)
    return R, out


def emit(n, kind, rule, member, ds, res):
    row, per = res
    o = [[n, kind, rule, member, ds, 'all'] + [f4(row[c]) for c in fc.COLS]]
    o += [[n, kind, rule, member, ds, mm] + [f4(per[mm][c]) for c in fc.COLS] for mm in MACH]
    return o


def check_committed(R, ds):
    worst = 0.0
    for x in read(COMMITTED):
        if x['machine'] == 'all' and x['dataset'] == ds and x['system'] in ('X1f', 'GS12f'):
            g = R[x['system']][0]['Amean']
            print(f"check {x['system']} {ds}: {g:.4f} vs ensemble-g8 {float(x['Amean']):.4f}", flush=True)
            worst = max(worst, abs(g - float(x['Amean'])))
    assert worst < TOL, f'ABORT: {ds} differs from ensemble-g8 by {worst}'
    d0 = abs(R['X1f[M0]'][0]['Amean'] - R['X1f'][0]['Amean'])
    print(f'check X1f[M0] (new dumps) vs X1f {ds}: |diff| {d0:.2e}', flush=True)
    assert d0 < TOL, f'ABORT: X1f[M0] differs from X1f by {d0}'
    return max(worst, d0)


def pick(R):
    base = R['X1f[M0]'][0]['Amean']
    am = {c: R[f'X1f[{c}]'][0]['Amean'] for c in CAND}
    best = max(am.values())
    chosen = min(c for c in CAND if best - am[c] <= TIE)        # tie within 0.05 -> lower index
    return dict(selected=chosen, dev_X1f_Amean=am, dev_X1f_M0_Amean=base,
                dev_delta=am[chosen] - base, stop=bool(am[chosen] - base < STOP))


# ----------------------------------------------------------------------------- stages
def stage_dev(out):
    os.makedirs(out, exist_ok=True)
    V, single, _, chk = vectors()
    ev = ge.evaluator('dev')                              # dev only: no eval evaluator in this stage
    R, out_rows = rows(ev, 'dev', V, single)
    worst = check_committed(R, 'dev')
    p = os.path.join(out, 'dev_rules.csv')
    fc.write_csv(p, HEADER, out_rows)
    sel = pick(R)
    sel.update(rule='highest X1f[Mi] dev Amean over M1-M5; tie within 0.05 -> lower index; stop if the '
                    'selected candidate is < +0.05 over X1f[M0]',
               dev_single_mean_Amean={r: R[('mean', r)][0]['Amean'] for r in RULES},
               dev_rules_csv_sha256=sha256(p), preregistration='613a850',
               checks=dict(dev_max_abs_diff_vs_ensemble_g8=float(worst), **chk),
               note='computed on dev only. Commit this file and dev_rules.csv before `score.py eval`.')
    with open(os.path.join(out, 'selection.json'), 'w') as f:
        json.dump(sel, f, indent=2)
    print(json.dumps({k: sel[k] for k in ('selected', 'dev_delta', 'stop', 'dev_X1f_Amean')}, indent=1))


def git(*a):
    return subprocess.run(['git', '-C', REPO, *a], capture_output=True, text=True)


def require_committed():
    for rel in (SEL_REL, DEV_REL):
        if git('cat-file', '-e', f'HEAD:{rel}').returncode != 0:
            sys.exit(f'REFUSE: {rel} is not in HEAD; run `run.sh dev` and commit it first')
        if git('diff', '--quiet', 'HEAD', '--', rel).returncode != 0:
            sys.exit(f'REFUSE: {rel} differs from HEAD')
    with open(os.path.join(REPO, SEL_REL), encoding='UTF-8') as f:
        sel = json.load(f)
    if sha256(os.path.join(REPO, DEV_REL)) != sel['dev_rules_csv_sha256']:
        sys.exit('REFUSE: dev_rules.csv does not match the sha256 in selection.json')
    if sel['stop']:
        sys.exit('REFUSE: the stop rule fired on dev; eval is never scored (README protocol)')
    return sel, git('rev-parse', 'HEAD').stdout.strip()


def stage_eval(out):
    sel, head = require_committed()
    os.makedirs(out, exist_ok=True)
    V, single, _, chk = vectors()
    ev_d = ge.evaluator('dev')
    Rd, dev_rows = rows(ev_d, 'dev', V, single)
    committed = [[*r.values()] for r in read(os.path.join(REPO, DEV_REL))]
    assert [[str(x) for x in r] for r in dev_rows] == committed, 'ABORT: dev differs from dev_rules.csv'
    assert pick(Rd)['selected'] == sel['selected']
    c = sel['selected']

    ev_e = ge.evaluator('eval')                           # eval, once
    Re, eval_rows = rows(ev_e, 'eval', V, single)
    worst_e = check_committed(Re, 'eval')
    fc.write_csv(os.path.join(out, 'rules.csv'), HEADER, dev_rows + eval_rows)

    names = [f'X1f[{r}]' for r in RULES] + ['GS12f', f'X1f-lite[{c}]', 'X1f-lite[M0]']
    vecs = {n: V[n] for n in names}
    pairs = [(f'X1f[{r}]', 'X1f[M0]') for r in CAND] + [(f'X1f[{c}]', 'GS12f'), (f'X1f-lite[{c}]', 'X1f-lite[M0]')]
    boot = {'eval': ge.paired_boot(ev_e, vecs, pairs), 'dev': ge.paired_boot(ev_d, vecs, pairs)}
    with open(os.path.join(out, 'bootstrap.json'), 'w') as f:
        json.dump(dict(pairs=boot, selected=c, draws=dict(n_boot=ge.N_BOOT, seed=ge.RNG_SEED),
                       checks=dict(eval_max_abs_diff_vs_ensemble_g8=float(worst_e), **chk)), f, indent=2)

    key = f'X1f[{c}]-X1f[M0]'
    d_e = Re[f'X1f[{c}]'][0]['Amean'] - Re['X1f[M0]'][0]['Amean']
    ci = boot['eval'][key]['mean_AUC_pAUC']
    seeds = {r: Re[(r, c)][0]['Amean'] - Re[(r, 'M0')][0]['Amean'] for r in B_RUNS}
    D = dict(a=dict(need=f'eval delta >= +{D1A}', got=d_e, ok=bool(d_e >= D1A)),
             b=dict(need='eval 95% CI lower > 0', got=ci, ok=bool(ci[1] > 0)),
             c=dict(need='single Mi - M0 eval > 0 on >= 2/3 seeds', got=seeds,
                    ok=bool(sum(v > 0 for v in seeds.values()) >= 2)))
    dec = dict(selected=c, D1=D, D1_pass=all(v['ok'] for v in D.values()), committed_selection_at=head,
               dev_delta=Rd[f'X1f[{c}]'][0]['Amean'] - Rd['X1f[M0]'][0]['Amean'])
    with open(os.path.join(out, 'decisions.json'), 'w') as f:
        json.dump(dec, f, indent=2)
    print(json.dumps(dec, indent=1))


if __name__ == '__main__':
    stage = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else SCORES
    {'dev': stage_dev, 'eval': stage_eval}[stage](out)
