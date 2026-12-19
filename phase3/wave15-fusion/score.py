#!/usr/bin/env python
"""phase3/wave15-fusion: Fusing Wave-1 From-Scratch & BEATs-AdaBEAM winners (CPU-only).

    python phase3/wave15-fusion/score.py smoke       # verify dumps + meta alignment (no scoring)
    python phase3/wave15-fusion/score.py dev  [out]  # Stage A (dev ONLY): dev_*.csv, selection.json
    python phase3/wave15-fusion/score.py eval [out]  # Stage B (eval ONCE): requires committed Stage A

Strict two-stage dev -> eval commit gate (see README.md and .agents/skills/run-study/SKILL.md).
Run `dev` and `eval` via `phase3/wave15-fusion/run.sh` (2-of-3 byte-identical replication).
"""
import csv
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn import metrics as skm
from sklearn.covariance import OAS

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))


def _imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Import Wave-1 scoring primitives directly for exact zero-drift reproduction
bv2 = _imp('bv2_score_w15', os.path.join(REPO, 'phase3', 'backend-v2', 'score.py'))
ba = _imp('ba_score_w15', os.path.join(REPO, 'phase3', 'beats-adabeam', 'score.py'))
ge = ba.ge
# Note: importing `ba` loads `fresh-confirm/score.py`, which patches `np.load` on `.npz` to evict
# page cache + CRC-check and return a plain dict. Align `bv2.robust_load` with that patched loader.
bv2.robust_load = lambda path: dict(np.load(path, allow_pickle=False))

MACH = list(bv2.MACH)
COLS = bv2.COLS
TOL = 5e-4
TIE_TOL = 0.05
PERID_GUARD = -0.05
UNLOCK_FULL_VS_COMB = 0.05
UNLOCK_FULL_VS_E1 = 0.20
UNLOCK_LITE_VS_COMB = 0.05
NOISE_FLOOR_ENS = 0.15
N_BOOT = 2000
BOOT_SEED = 0

ALPHAS = (0.15, 0.25, 0.35, 0.50, 0.65, 0.75)
ALPHA_TIE_RANK = {0.35: 0, 0.25: 1, 0.50: 2, 0.15: 3, 0.65: 4, 0.75: 5}
FS_TIE_RANK = {'FS_LDN': 0, 'FS_COMB': 1}

FS_NTERMS = {
    'FS_GS12f': 24.0,
    'FS_LDN': 24.0,
    'FS_COMB': 38.0,
    'COMB_single': 3.0,
}

GFLOPS = {
    'GS12f': 54.73,
    'FS_LDN': 54.73,
    'FS_COMB': 164.19,
    'COMB_single': 13.51,
    'B1_arc': 99.00,
    'B3_arc': 297.00,
    'B1_frozen': 99.00,
    'X1f': 351.72,
    'X1f_lite': 153.73,
    'E1_arc_adabeam': 351.72,
    'X1f_v2': 461.19,
}

REL_DIR = 'phase3/wave15-fusion/scores'
SEL_REL = f'{REL_DIR}/selection.json'
DEV_FILES = (
    f'{REL_DIR}/dev_fusion.csv',
    f'{REL_DIR}/dev_machines.csv',
    f'{REL_DIR}/dev_2net.csv',
    f'{REL_DIR}/dev_correlations.csv',
)

# Committed reference CSVs for strict incumbent reproduction checks
REF_EG8 = os.path.join(REPO, 'synthesis', 'ensemble-g8', 'scores', 'ensembles.csv')
REF_BV2_DEV = os.path.join(REPO, 'phase3', 'backend-v2', 'scores', 'dev_candidates.csv')
REF_BV2_EVAL = os.path.join(REPO, 'phase3', 'backend-v2', 'scores', 'eval_candidates.csv')
REF_BV2_DEC = os.path.join(REPO, 'phase3', 'backend-v2', 'scores', 'decisions.json')
REF_BA_BACK = os.path.join(REPO, 'phase3', 'beats-adabeam', 'scores', 'backends.csv')
REF_BA_ENS = os.path.join(REPO, 'phase3', 'beats-adabeam', 'scores', 'ensembles.csv')


def f4(x):
    return f'{float(x):.4f}'


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_csv(path):
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='UTF-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def cand_name(fs_key, b_key, alpha):
    return f'{fs_key}__{b_key}__a{int(round(alpha * 100)):02d}'


def cand_flops(fs_key, b_key):
    return round(GFLOPS[fs_key] + GFLOPS[b_key], 2)


# ----------------------------------------------------------------------------- lean Wave-1 feature/score builders
def load_aligned_meta():
    """Load meta.npz from FS dump and assert exact alignment with BEATs meta.npz."""
    meta = bv2.load_meta()
    ge.check_meta(ba.OLD_META, meta)
    return meta


def compute_raw_mel_maha(raw_npz, tr_label, te_label, te_idx):
    """Exact RAW_mel_maha (per-ID OAS Mahalanobis on 128-d mel_mean, CAL0)."""
    tr_mm = raw_npz['tr_mel_mean'].astype(np.float64)
    te_mm = raw_npz['te_mel_mean'][te_idx].astype(np.float64)
    te_raw = np.full(len(te_label), np.nan, dtype=np.float64)
    ref_by_id = {}
    for c in np.unique(te_label):
        ci = int(c)
        bm = tr_label == c
        qm = te_label == c
        xb, xq = tr_mm[bm], te_mm[qm]
        mu = xb.mean(axis=0)
        rb, rq = xb - mu, xq - mu
        oas = OAS(assume_centered=True).fit(rb)
        cov = 0.5 * (oas.covariance_ + oas.covariance_.T)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 1e-10)
        W = (evecs / np.sqrt(evals)) @ evecs.T
        wb, wq = rb @ W, rq @ W
        nc = len(wb)
        te_raw[qm] = np.linalg.norm(wq, axis=1)
        ref_by_id[ci] = np.linalg.norm(wb, axis=1) * (nc / (nc - 1.0))
    return (te_raw, ref_by_id)


def compute_fs_vectors(meta, splits):
    """Compute exact full-length score vectors (NaN outside `splits`) for FS blocks:
      - GS12f (24 terms)
      - FS_LDN = GS12f_GEO2_ldn_ratio (24 terms)
      - FS_COMB = COMB_ens (38 terms: CAL1_logce + GEO2_ldn_ratio + ENS2_c1t + 2*RAW_mel_maha)
      - COMB_single[run] for each of 8 fc_nogain seeds (3 terms)
    """
    n_total = len(meta['te_label'])
    tr_label = meta['tr_label']
    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
    te_label = meta['te_label'][te_indices]

    raw_npz = bv2.load_raw_mel(meta)
    raw_maha_bundle = compute_raw_mel_maha(raw_npz, tr_label, te_label, te_indices)
    z_raw_maha = bv2.calibrate_term(raw_maha_bundle, te_label, 'CAL1_logce', is_ce=False)

    s_gs12 = np.zeros(len(te_indices), dtype=np.float64)
    s_ldn = np.zeros(len(te_indices), dtype=np.float64)
    s_comb = 2.0 * z_raw_maha
    comb_single_sub = {}

    for run in bv2.ALL_RUNS:
        print(f'  [FS] {run}', flush=True)
        tr, te, idx_chk = bv2.load_member_splits(run, splits, meta)
        assert np.array_equal(idx_chk, te_indices)
        bank_mask = ~tr['valid'].astype(bool)

        tr_ce0, tr_pre0 = bv2.tta_reduce(tr['ce'], tr['pre'], tr['shifts'], (0.0,))
        te_ce0, te_pre0 = bv2.tta_reduce(te['ce'], te['pre'], te['shifts'], (0.0,))
        tr_ceT, tr_preT = bv2.tta_reduce(tr['ce'], tr['pre'], tr['shifts'], bv2.SMALL_SHIFTS)
        te_ceT, te_preT = bv2.tta_reduce(te['ce'], te['pre'], te['shifts'], bv2.SMALL_SHIFTS)

        r0_s0_ref, r0_tta_ref = {}, {}
        for c in np.unique(te_label):
            ci = int(c)
            bm = (tr_label == c) & bank_mask
            r0_s0_ref[ci] = tr_ce0[bm]
            r0_tta_ref[ci] = tr_ceT[bm]

        # Shift-0 K: GEO0_1nn (for GS12f) + GEO2_ldn_ratio (for FS_LDN)
        k_s0 = bv2.compute_all_geos(
            tr_pre0, te_pre0, tr_label, te_label, bank_mask, ('GEO0_1nn', 'GEO2_ldn_ratio')
        )
        # TTA K & Gmean: GEO2_ldn_ratio only (for COMB_ens and COMB_single)
        k_tta = bv2.compute_all_geos(
            tr_preT, te_preT, tr_label, te_label, bank_mask, ('GEO2_ldn_ratio',)
        )['GEO2_ldn_ratio']
        g_ldn = bv2.compute_all_geos(
            tr['gmean'].astype(np.float64),
            te['gmean'].astype(np.float64),
            tr_label,
            te_label,
            bank_mask,
            ('GEO2_ldn_ratio',),
        )['GEO2_ldn_ratio']

        z_r0_s0 = bv2.calibrate_term((te_ce0, r0_s0_ref), te_label, 'CAL0', is_ce=True)
        z_k0_1nn = bv2.calibrate_term(k_s0['GEO0_1nn'], te_label, 'CAL0', is_ce=False)
        z_k0_ldn = bv2.calibrate_term(k_s0['GEO2_ldn_ratio'], te_label, 'CAL0', is_ce=False)

        z_r0_tta_log = bv2.calibrate_term((te_ceT, r0_tta_ref), te_label, 'CAL1_logce', is_ce=True)
        z_k_tta_ldn = bv2.calibrate_term(k_tta, te_label, 'CAL1_logce', is_ce=False)
        z_g_ldn = bv2.calibrate_term(g_ldn, te_label, 'CAL1_logce', is_ce=False)

        s_gs12 += z_r0_s0 + z_k0_1nn
        s_ldn += z_r0_s0 + z_k0_ldn
        mem_comb = z_r0_tta_log + z_k_tta_ldn + z_g_ldn
        s_comb += mem_comb
        if run in bv2.G_RUNS:
            comb_single_sub[run] = mem_comb
        del tr, te

    def _expand(sub):
        full = np.full(n_total, np.nan, dtype=np.float64)
        full[te_indices] = sub
        return full

    out = {
        'GS12f': _expand(s_gs12),
        'FS_LDN': _expand(s_ldn),
        'FS_COMB': _expand(s_comb),
        'COMB_single': {r: _expand(v) for r, v in comb_single_sub.items()},
    }
    return out


def compute_beats_b6_one(run, mode, layer_spec, meta, active_ids):
    """Lean exact B6_adabeam_k5 (plus zKp for finetuned) using beats-adabeam Rows & GPU checksums."""
    R = ba.Rows(run, mode)
    trl, tel = meta['tr_label'], meta['te_label']
    target_layers = ba.LAYERS if layer_spec == 'Lmulti' else (int(layer_spec[1:]),)
    keys = [f'L{L}_{s}' for L in target_layers for s in ('bmean', 'bmax')]
    if mode == 'finetuned':
        keys.append('pre')

    b6_out = np.full(len(tel), np.nan, dtype=np.float64)
    zkp_out = np.full(len(tel), np.nan, dtype=np.float64) if mode == 'finetuned' else None
    redo = 0
    for c in active_ids:
        ti = np.flatnonzero((trl == c) & ~R.valid)
        qi = np.flatnonzero(tel == c)
        for _ in range(4):
            tr = R.read('tr', ti, keys)
            te = R.read('te', qi, keys)
            per_l = []
            for L in target_layers:
                bm_dc = ba.band_caches(te[f'L{L}_bmean'], tr[f'L{L}_bmean'], center=False)
                bx_dc = ba.band_caches(te[f'L{L}_bmax'], tr[f'L{L}_bmax'], center=False)
                b2_k5 = ba.score_band_caches(bm_dc, k=5, ldn='ratio')
                b3_k5 = ba.score_band_caches(bx_dc, k=5, ldn='ratio')
                per_l.append(ba.z_fit_apply(b2_k5[0] + b3_k5[0], b2_k5[1] + b3_k5[1]))
            if len(per_l) == 1:
                b6_id = per_l[0][1]
            else:
                b6_id = ba.z_fit_apply(
                    np.mean([pl[0] for pl in per_l], axis=0),
                    np.mean([pl[1] for pl in per_l], axis=0),
                )[1]
            if mode == 'finetuned':
                zk_id = ba.z_fit_apply(*ba.nn1_plain_loo_te(te['pre'], tr['pre']))[1]
            if R.intact('tr', ti, tr) and R.intact('te', qi, te):
                break
            redo += 1
        else:
            raise IOError(f'{run} ID {c}: RAM changed during scoring on 4 tries')
        b6_out[qi] = b6_id
        if mode == 'finetuned':
            zkp_out[qi] = zk_id
    return b6_out, zkp_out, dict(read_retries=R.retries, id_redos=redo)


def compute_beats_vectors(meta, splits):
    """Compute exact full-length BEATs score vectors on `splits` only."""
    sel_mask = np.isin(meta['te_dataset'], list(splits))
    active_ids = sorted(int(c) for c in np.unique(meta['te_label'][sel_mask]))
    b6_arc = {}
    zkp_arc = {}
    stats = {}
    for r in ba.FAMILIES['bt_arc']:
        print(f'  [BEATs] {r} (Lmulti B6_adabeam_k5 + zKp)', flush=True)
        b6_v, zk_v, st = compute_beats_b6_one(r, 'finetuned', 'Lmulti', meta, active_ids)
        b6_arc[r] = b6_v
        zkp_arc[r] = zk_v
        stats[r] = st

    print('  [BEATs] BEATs_iter3_frozen (L12 B6_adabeam_k5)', flush=True)
    b6_frz, _, st_frz = compute_beats_b6_one('BEATs_iter3_frozen', 'frozen', 'L12', meta, active_ids)
    stats['BEATs_iter3_frozen'] = st_frz

    out = {
        'b6_arc_seeds': b6_arc,
        'zkp_arc_seeds': zkp_arc,
        'B3_arc': np.mean([b6_arc[r] for r in ba.FAMILIES['bt_arc']], axis=0),
        'B1_arc': b6_arc['BEATsASD_bt_arc_s2040'],
        'B1_frozen': b6_frz,
        'B3_zKp': np.mean([zkp_arc[r] for r in ba.FAMILIES['bt_arc']], axis=0),
        'stats': stats,
    }
    return out


# ----------------------------------------------------------------------------- incumbent assertions
def assert_incumbents(meta, fs_vecs, b_vecs, ds):
    """Assert exact (< 5e-4 Amean) reproduction of all Wave-1 & Phase-2 incumbents on split `ds`."""
    ev = bv2.SplitEvaluator(meta, ds)
    sel = ev.sel

    # Reference systems from exact formulas
    gs12 = fs_vecs['GS12f'][sel]
    fs_ldn = fs_vecs['FS_LDN'][sel]
    fs_comb = fs_vecs['FS_COMB'][sel]
    x1f = gs12 + 4.5 * b_vecs['B3_zKp'][sel]
    e1 = gs12 + 4.5 * b_vecs['B3_arc'][sel]
    x1f_v2 = fs_comb + 7.125 * b_vecs['B3_zKp'][sel]
    b6_s2040 = b_vecs['B1_arc'][sel]
    b6_frz = b_vecs['B1_frozen'][sel]

    # Lookup committed references
    eg8_ref = {
        r['system']: (float(r['Amean']), float(r['Amean_perID']))
        for r in read_csv(REF_EG8)
        if r['dataset'] == ds and r['machine'] == 'all'
    }
    bv2_csv = REF_BV2_DEV if ds == 'dev' else REF_BV2_EVAL
    bv2_ref = {
        r['candidate']: (float(r['Amean']), float(r['Amean_perID']))
        for r in read_csv(bv2_csv)
    }
    with open(REF_BV2_DEC, encoding='UTF-8') as f:
        bv2_dec = json.load(f)
    ba_ens_ref = {
        r['system']: (float(r['Amean']), float(r['Amean_perID']))
        for r in read_csv(REF_BA_ENS)
        if r['dataset'] == ds and r['machine'] == 'all'
    }
    ba_back_ref = {
        (r['family'], r['layer'], r['rule'], r['member']): (float(r['Amean']), float(r['Amean_perID']))
        for r in read_csv(REF_BA_BACK)
        if r['dataset'] == ds and r['machine'] == 'all'
    }

    checks = [
        ('GS12f', ev.evaluate(gs12)[0], eg8_ref['GS12f']),
        ('X1f', ev.evaluate(x1f)[0], eg8_ref['X1f']),
        ('FS_LDN', ev.evaluate(fs_ldn)[0], bv2_ref['GS12f_GEO2_ldn_ratio']),
        ('FS_COMB', ev.evaluate(fs_comb)[0], bv2_ref['COMB_ens']),
        ('E1_arc_adabeam', ev.evaluate(e1)[0], ba_ens_ref['E1_arc_adabeam']),
        ('B1_arc_s2040', ev.evaluate(b6_s2040)[0], ba_back_ref[('bt_arc', 'Lmulti', 'B6_adabeam_k5', 'BEATsASD_bt_arc_s2040')]),
        ('B1_frozen', ev.evaluate(b6_frz)[0], ba_back_ref[('frozen', 'L12', 'B6_adabeam_k5', 'BEATs_iter3_frozen')]),
    ]
    # X1f_v2
    x1fv2_want = (
        float(bv2_dec['D3_external_descriptive'][f'X1f_v2_{ds}']['Amean']),
        float(bv2_dec['D3_external_descriptive'][f'X1f_v2_{ds}']['Amean_perID']),
    )
    checks.append(('X1f_v2', ev.evaluate(x1f_v2)[0], x1fv2_want))

    # Mean of 8 COMB_single & mean of 3 B6_adabeam_k5
    cs_mean = bv2.mean_metrics([ev.evaluate(fs_vecs['COMB_single'][r][sel]) for r in bv2.G_RUNS])[0]
    checks.append(('COMB_single_mean', cs_mean, bv2_ref['COMB_single']))
    b6_mean = bv2.mean_metrics([ev.evaluate(b_vecs['b6_arc_seeds'][r][sel]) for r in ba.FAMILIES['bt_arc']])[0]
    checks.append(('B6_arc_1net_mean', b6_mean, ba_back_ref[('bt_arc', 'Lmulti', 'B6_adabeam_k5', 'mean')]))

    diffs = {}
    worst = 0.0
    for name, got, (wa, wp) in checks:
        d = max(abs(got['Amean'] - wa), abs(got['Amean_perID'] - wp))
        diffs[name] = float(d)
        worst = max(worst, d)
        print(f'  check {name:18s} ({ds}): {got["Amean"]:.4f}/{got["Amean_perID"]:.4f} vs {wa:.4f}/{wp:.4f} (|d|={d:.2e})', flush=True)
        assert d < TOL, f'ABORT: {name} ({ds}) mismatch {d} >= {TOL}'
    return dict(max_abs_diff=float(worst), per_system=diffs)


# ----------------------------------------------------------------------------- fusion & evaluation
def fuse(fs_vec, fs_nterms, b_vec, alpha):
    return (1.0 - alpha) * (fs_vec / fs_nterms) + alpha * b_vec


def build_all_systems(meta, fs_vecs, b_vecs, ds):
    """Build and evaluate all reference systems, Track 1/2 grids, secondary diagnostics, and 2-net grid on `ds`."""
    ev = bv2.SplitEvaluator(meta, ds)
    sel = ev.sel

    # Reference systems (full vectors sliced to `ds`)
    refs = {
        'GS12f': (fs_vecs['GS12f'][sel], 'reference', 'GS12f', 'none', 0.0, GFLOPS['GS12f']),
        'FS_LDN': (fs_vecs['FS_LDN'][sel], 'reference', 'FS_LDN', 'none', 0.0, GFLOPS['FS_LDN']),
        'FS_COMB': (fs_vecs['FS_COMB'][sel], 'reference', 'FS_COMB', 'none', 0.0, GFLOPS['FS_COMB']),
        'X1f': (fs_vecs['GS12f'][sel] + 4.5 * b_vecs['B3_zKp'][sel], 'reference', 'GS12f', 'B3_zKp', 4.5 / 28.5, GFLOPS['X1f']),
        'E1_arc_adabeam': (fs_vecs['GS12f'][sel] + 4.5 * b_vecs['B3_arc'][sel], 'reference', 'GS12f', 'B3_arc', 4.5 / 28.5, GFLOPS['E1_arc_adabeam']),
        'X1f_v2': (fs_vecs['FS_COMB'][sel] + 7.125 * b_vecs['B3_zKp'][sel], 'reference', 'FS_COMB', 'B3_zKp', 7.125 / 45.125, GFLOPS['X1f_v2']),
        'B3_arc': (b_vecs['B3_arc'][sel], 'reference', 'none', 'B3_arc', 1.0, GFLOPS['B3_arc']),
        'B1_arc': (b_vecs['B1_arc'][sel], 'reference', 'none', 'B1_arc', 1.0, GFLOPS['B1_arc']),
        'B1_frozen': (b_vecs['B1_frozen'][sel], 'reference', 'none', 'B1_frozen', 1.0, GFLOPS['B1_frozen']),
    }

    # Fusion grid candidates
    grid_specs = [
        ('W15_full', 'FS_COMB', 'B3_arc'),
        ('W15_full', 'FS_LDN', 'B3_arc'),
        ('W15_lite', 'FS_COMB', 'B1_arc'),
        ('W15_lite', 'FS_LDN', 'B1_arc'),
        ('W15_frozen', 'FS_COMB', 'B1_frozen'),
        ('W15_frozen', 'FS_LDN', 'B1_frozen'),
    ]

    vecs = {}
    meta_info = {}
    results = {}

    for name, (v, track, fk, bk, alpha, fl) in refs.items():
        vecs[name] = v
        meta_info[name] = dict(track=track, fs=fk, beats=bk, alpha=alpha, gflops=fl)
        results[name] = ev.evaluate(v)

    for track, fk, bk in grid_specs:
        fv = fs_vecs[fk][sel]
        nt = FS_NTERMS[fk]
        bv = b_vecs[bk][sel]
        fl = cand_flops(fk, bk)
        for a in ALPHAS:
            name = cand_name(fk, bk, a)
            v = fuse(fv, nt, bv, a)
            vecs[name] = v
            meta_info[name] = dict(track=track, fs=fk, beats=bk, alpha=a, gflops=fl)
            results[name] = ev.evaluate(v)

    # 1-net BEATs seed-mean (3 seeds) & 1-net COMB_single mean (8 seeds)
    b6_1net_res = [ev.evaluate(b_vecs['b6_arc_seeds'][r][sel]) for r in ba.FAMILIES['bt_arc']]
    b6_1net_mean = bv2.mean_metrics(b6_1net_res)
    cs_1net_res = [ev.evaluate(fs_vecs['COMB_single'][r][sel]) for r in bv2.G_RUNS]
    cs_1net_mean = bv2.mean_metrics(cs_1net_res)

    # 2-net Ultra-Lite Pareto diagnostic: 8 COMB_single x 3 bt_arc B6 = 24 pairs per alpha
    twonet = {}
    for a in (0.0,) + ALPHAS + (1.0,):
        pair_res = []
        for gr in bv2.G_RUNS:
            fv = fs_vecs['COMB_single'][gr][sel]
            for br in ba.FAMILIES['bt_arc']:
                bv = b_vecs['b6_arc_seeds'][br][sel]
                pair_res.append(ev.evaluate(fuse(fv, FS_NTERMS['COMB_single'], bv, a)))
        ov, per = bv2.mean_metrics(pair_res)
        sd_am = float(np.std([r[0]['Amean'] for r in pair_res], ddof=1))
        sd_pid = float(np.std([r[0]['Amean_perID'] for r in pair_res], ddof=1))
        twonet[a] = dict(overall=ov, per_machine=per, std_Amean=sd_am, std_Amean_perID=sd_pid, n_pairs=len(pair_res))

    # Complementarity correlations on split `ds`
    corr_blocks = {
        'FS_COMB': fs_vecs['FS_COMB'][sel] / FS_NTERMS['FS_COMB'],
        'FS_LDN': fs_vecs['FS_LDN'][sel] / FS_NTERMS['FS_LDN'],
        'B3_arc': b_vecs['B3_arc'][sel],
        'B1_frozen': b_vecs['B1_frozen'][sel],
        'B3_zKp': b_vecs['B3_zKp'][sel],
    }
    corr_pairs = [
        ('FS_COMB', 'B3_arc'),
        ('FS_LDN', 'B3_arc'),
        ('FS_COMB', 'B1_frozen'),
        ('FS_LDN', 'B1_frozen'),
        ('FS_COMB', 'B3_zKp'),
        ('B3_arc', 'B3_zKp'),
        ('FS_COMB', 'FS_LDN'),
    ]
    corr_rows = []
    for k1, k2 in corr_pairs:
        v1, v2 = corr_blocks[k1], corr_blocks[k2]
        for subset_name, smask in (('all', np.ones(len(sel), dtype=bool)), ('normal', ev.y == 0), ('anomaly', ev.y == 1)):
            for mach in ['all'] + MACH:
                m = smask if mach == 'all' else (smask & ev.mach_masks[mach])
                pr = float(np.corrcoef(v1[m], v2[m])[0, 1])
                sr = float(spearmanr(v1[m], v2[m]).statistic)
                corr_rows.append([ds, f'{k1}_vs_{k2}', subset_name, mach, int(m.sum()), f4(pr), f4(sr)])

    return dict(
        ev=ev,
        vecs=vecs,
        meta_info=meta_info,
        results=results,
        b6_1net_mean=b6_1net_mean,
        cs_1net_mean=cs_1net_mean,
        twonet=twonet,
        corr_rows=corr_rows,
    )


def pick_track(pack, cand_names, guard_ref_perid=None):
    """Apply pre-registered per-ID guard, max dev pooled Amean, and 0.05 simplicity tie-breaker."""
    res = pack['results']
    info = pack['meta_info']
    if guard_ref_perid is not None:
        elig = [
            c for c in cand_names
            if res[c][0]['Amean_perID'] - guard_ref_perid >= PERID_GUARD - 1e-12
        ]
        if not elig:
            elig = list(cand_names)
    else:
        elig = list(cand_names)
    best_val = max(res[c][0]['Amean'] for c in elig)
    near = [c for c in elig if best_val - res[c][0]['Amean'] <= TIE_TOL + 1e-12]
    chosen = min(near, key=lambda c: (FS_TIE_RANK[info[c]['fs']], ALPHA_TIE_RANK[info[c]['alpha']]))
    return chosen, elig


def format_tables(pack, ds):
    comb_ov = pack['results']['FS_COMB'][0]
    e1_ov = pack['results']['E1_arc_adabeam'][0]
    x1f_ov = pack['results']['X1f'][0]

    fus_hdr = [
        'track', 'system', 'fs', 'beats', 'alpha', 'gflops', 'x1f_ratio', 'dataset',
        *COLS, 'd_vs_COMB', 'd_vs_E1', 'd_vs_X1f', 'd_perID_vs_COMB',
    ]
    mach_hdr = ['track', 'system', 'dataset', 'machine', *COLS]
    twonet_hdr = ['dataset', 'alpha', 'gflops', 'x1f_ratio', 'n_pairs', *COLS, 'std_Amean', 'std_Amean_perID']
    corr_hdr = ['dataset', 'pair', 'subset', 'machine', 'n_clips', 'pearson_r', 'spearman_rho']

    fus_rows, mach_rows = [], []
    # Include reference 1-net means first in table? Put all refs + grid in deterministic order
    for name, inf in pack['meta_info'].items():
        ov, per = pack['results'][name]
        fus_rows.append([
            inf['track'], name, inf['fs'], inf['beats'], f'{inf["alpha"]:.4f}',
            f'{inf["gflops"]:.2f}', f'{inf["gflops"] / GFLOPS["X1f"]:.3f}', ds,
            *[f4(ov[c]) for c in COLS],
            f4(ov['Amean'] - comb_ov['Amean']),
            f4(ov['Amean'] - e1_ov['Amean']),
            f4(ov['Amean'] - x1f_ov['Amean']),
            f4(ov['Amean_perID'] - comb_ov['Amean_perID']),
        ])
        mach_rows.append([inf['track'], name, ds, 'all', *[f4(ov[c]) for c in COLS]])
        for m in MACH:
            mach_rows.append([inf['track'], name, ds, m, *[f4(per[m][c]) for c in COLS]])

    # Also add single-net 3-seed mean B6_arc_1net and 8-seed mean COMB_single to fus_rows/mach_rows for reference
    for label, fl, (ov, per) in (
        ('B6_arc_1net_mean', GFLOPS['B1_arc'], pack['b6_1net_mean']),
        ('COMB_single_mean', GFLOPS['COMB_single'], pack['cs_1net_mean']),
    ):
        fus_rows.append([
            'reference', label, 'COMB_single' if 'COMB' in label else 'none',
            'none' if 'COMB' in label else 'B1_arc', '0.0000' if 'COMB' in label else '1.0000',
            f'{fl:.2f}', f'{fl / GFLOPS["X1f"]:.3f}', ds,
            *[f4(ov[c]) for c in COLS],
            f4(ov['Amean'] - comb_ov['Amean']),
            f4(ov['Amean'] - e1_ov['Amean']),
            f4(ov['Amean'] - x1f_ov['Amean']),
            f4(ov['Amean_perID'] - comb_ov['Amean_perID']),
        ])
        mach_rows.append(['reference', label, ds, 'all', *[f4(ov[c]) for c in COLS]])
        for m in MACH:
            mach_rows.append(['reference', label, ds, m, *[f4(per[m][c]) for c in COLS]])

    twonet_rows = []
    fl_2n = round(GFLOPS['COMB_single'] + GFLOPS['B1_arc'], 2)
    for a, d in pack['twonet'].items():
        ov = d['overall']
        fl = GFLOPS['COMB_single'] if a == 0.0 else (GFLOPS['B1_arc'] if a == 1.0 else fl_2n)
        twonet_rows.append([
            ds, f'{a:.2f}', f'{fl:.2f}', f'{fl / GFLOPS["X1f"]:.3f}', d['n_pairs'],
            *[f4(ov[c]) for c in COLS], f4(d['std_Amean']), f4(d['std_Amean_perID']),
        ])

    return (fus_hdr, fus_rows), (mach_hdr, mach_rows), (twonet_hdr, twonet_rows), (corr_hdr, pack['corr_rows'])


# ----------------------------------------------------------------------------- Paired stratified clip bootstrap
_BOOT = {}


def _eval_boot_draw(s, idx, mach, ids, y):
    m_i, id_i, y_i, s_i = mach[idx], ids[idx], y[idx], s[idx]
    p_a, p_p, i_a, i_p = [], [], [], []
    per_m = {}
    for mm in MACH:
        mk = m_i == mm
        a_m = 100.0 * float(skm.roc_auc_score(y_i[mk], s_i[mk]))
        p_m = 100.0 * float(skm.roc_auc_score(y_i[mk], s_i[mk], max_fpr=0.1))
        p_a.append(a_m)
        p_p.append(p_m)
        per_m[mm] = 0.5 * (a_m + p_m)
        ida, idp = [], []
        for mid in np.unique(id_i[mk]):
            k = mk & (id_i == mid)
            ida.append(100.0 * float(skm.roc_auc_score(y_i[k], s_i[k])))
            idp.append(100.0 * float(skm.roc_auc_score(y_i[k], s_i[k], max_fpr=0.1)))
        i_a.append(float(np.mean(ida)))
        i_p.append(float(np.mean(idp)))
    A, P = float(np.mean(p_a)), float(np.mean(p_p))
    Ai, Pi = float(np.mean(i_a)), float(np.mean(i_p))
    return (0.5 * (A + P), 0.5 * (Ai + Pi), per_m)


def _boot_worker(draw_indices):
    mach, ids, y = _BOOT['mach'], _BOOT['ids'], _BOOT['y']
    groups, pairs = _BOOT['groups'], _BOOT['pairs']
    out = {f'{a}-{b}': [] for a, b in pairs}
    for idx in draw_indices:
        vals = {}
        for name, vecs in groups.items():
            res = [_eval_boot_draw(v, idx, mach, ids, y) for v in vecs]
            am = float(np.mean([r[0] for r in res]))
            pid = float(np.mean([r[1] for r in res]))
            pm = {mm: float(np.mean([r[2][mm] for r in res])) for mm in MACH}
            vals[name] = (am, pid, pm)
        for a, b in pairs:
            va, vb = vals[a], vals[b]
            out[f'{a}-{b}'].append((
                va[0] - vb[0],
                va[1] - vb[1],
                {mm: va[2][mm] - vb[2][mm] for mm in MACH},
            ))
    return out


def paired_bootstrap(ev, groups_ds, pairs, n_boot=N_BOOT, seed=BOOT_SEED):
    """Stratified by (machine, id, y) paired clip bootstrap returning pooled, per-ID, and per-machine 95% CIs."""
    rng = np.random.default_rng(seed)
    strata = []
    for mm in MACH:
        mk = ev.mach == mm
        for mid in np.unique(ev.ids[mk]):
            for yv in (0, 1):
                ix = np.where(mk & (ev.ids == mid) & (ev.y == yv))[0]
                assert len(ix) > 0
                strata.append(ix)

    draws = [
        np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in strata])
        for _ in range(n_boot)
    ]

    # Exact point values
    full_idx = np.arange(len(ev.y))
    pts = {}
    for name, vecs in groups_ds.items():
        res = [_eval_boot_draw(v, full_idx, ev.mach, ev.ids, ev.y) for v in vecs]
        pts[name] = (
            float(np.mean([r[0] for r in res])),
            float(np.mean([r[1] for r in res])),
            {mm: float(np.mean([r[2][mm] for r in res])) for mm in MACH},
        )

    _BOOT['mach'] = ev.mach
    _BOOT['ids'] = ev.ids
    _BOOT['y'] = ev.y
    _BOOT['groups'] = groups_ds
    _BOOT['pairs'] = pairs

    n_proc = min(8, os.cpu_count() or 1)
    chunks = [draws[i::n_proc] for i in range(n_proc)]
    ctx = mp.get_context('fork')
    with ctx.Pool(n_proc) as pool:
        parts = pool.map(_boot_worker, chunks)

    summary = {}
    for a, b in pairs:
        key = f'{a}-{b}'
        all_d = [item for part in parts for item in part[key]]
        da = np.array([x[0] for x in all_d], dtype=np.float64)
        dp = np.array([x[1] for x in all_d], dtype=np.float64)
        pt_a = pts[a][0] - pts[b][0]
        pt_p = pts[a][1] - pts[b][1]
        pm = {}
        for mm in MACH:
            dm = np.array([x[2][mm] for x in all_d], dtype=np.float64)
            pm[mm] = [
                pts[a][2][mm] - pts[b][2][mm],
                float(np.percentile(dm, 2.5)),
                float(np.percentile(dm, 97.5)),
            ]
        summary[key] = dict(
            Amean=[pt_a, float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
            Amean_perID=[pt_p, float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))],
            per_machine=pm,
        )
    return summary


# ----------------------------------------------------------------------------- Stage A: dev
def stage_smoke():
    meta = load_aligned_meta()
    raw = bv2.load_raw_mel(meta)
    for r in ba.FAMILIES['bt_arc'] + ['BEATs_iter3_frozen']:
        p = os.path.join(ba.EMB_DIR, r, 'DONE')
        assert os.path.exists(p), f'missing {p}'
    print(
        f'SMOKE OK: meta aligned (tr={len(meta["tr_label"])}, te={len(meta["te_label"])}), '
        f'raw_mel={raw["tr_mel_mean"].shape}, 4 BEATs dumps DONE, 12 FS dumps path={bv2.EMB_DIR}',
        flush=True,
    )


def stage_dev(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    meta = load_aligned_meta()
    fs_vecs = compute_fs_vectors(meta, ('dev',))
    b_vecs = compute_beats_vectors(meta, ('dev',))
    chk = assert_incumbents(meta, fs_vecs, b_vecs, 'dev')

    pack = build_all_systems(meta, fs_vecs, b_vecs, 'dev')
    comb_ov = pack['results']['FS_COMB'][0]
    e1_ov = pack['results']['E1_arc_adabeam'][0]

    full_cands = [cand_name(fk, 'B3_arc', a) for fk in ('FS_COMB', 'FS_LDN') for a in ALPHAS]
    lite_cands = [cand_name(fk, 'B1_arc', a) for fk in ('FS_COMB', 'FS_LDN') for a in ALPHAS]
    vs_full_cands = [cand_name('FS_LDN', 'B3_arc', a) for a in ALPHAS]
    vs_lite_cands = [cand_name('FS_LDN', 'B1_arc', a) for a in ALPHAS]
    frz_comb_cands = [cand_name('FS_COMB', 'B1_frozen', a) for a in ALPHAS]
    frz_ldn_cands = [cand_name('FS_LDN', 'B1_frozen', a) for a in ALPHAS]

    best_full, elig_full = pick_track(pack, full_cands, guard_ref_perid=comb_ov['Amean_perID'])
    best_lite, elig_lite = pick_track(pack, lite_cands, guard_ref_perid=comb_ov['Amean_perID'])
    best_vs_full, _ = pick_track(pack, vs_full_cands, guard_ref_perid=None)
    best_vs_lite, _ = pick_track(pack, vs_lite_cands, guard_ref_perid=None)
    best_frz_comb, _ = pick_track(pack, frz_comb_cands, guard_ref_perid=None)
    best_frz_ldn, _ = pick_track(pack, frz_ldn_cands, guard_ref_perid=None)

    # 2-net best alpha (same alpha tie-break within 0.05)
    best_2n_val = max(pack['twonet'][a]['overall']['Amean'] for a in ALPHAS)
    near_2n = [a for a in ALPHAS if best_2n_val - pack['twonet'][a]['overall']['Amean'] <= TIE_TOL + 1e-12]
    best_2n_alpha = min(near_2n, key=lambda a: ALPHA_TIE_RANK[a])

    # Stop rules
    df_comb = pack['results'][best_full][0]['Amean'] - comb_ov['Amean']
    df_e1 = pack['results'][best_full][0]['Amean'] - e1_ov['Amean']
    dl_comb = pack['results'][best_lite][0]['Amean'] - comb_ov['Amean']
    unlock_full = bool(df_comb >= UNLOCK_FULL_VS_COMB and df_e1 >= UNLOCK_FULL_VS_E1)
    unlock_lite = bool(dl_comb >= UNLOCK_LITE_VS_COMB)
    stop = not (unlock_full or unlock_lite)

    (fh, fr), (mh, mr), (th, tr_), (ch, cr) = format_tables(pack, 'dev')
    p_fus = os.path.join(out_dir, 'dev_fusion.csv')
    p_mach = os.path.join(out_dir, 'dev_machines.csv')
    p_2n = os.path.join(out_dir, 'dev_2net.csv')
    p_corr = os.path.join(out_dir, 'dev_correlations.csv')
    write_csv(p_fus, fh, fr)
    write_csv(p_mach, mh, mr)
    write_csv(p_2n, th, tr_)
    write_csv(p_corr, ch, cr)

    sel = dict(
        stage='dev',
        best_full=best_full,
        best_full_spec=pack['meta_info'][best_full],
        best_full_dev=pack['results'][best_full][0],
        best_full_dev_d_vs_COMB=float(df_comb),
        best_full_dev_d_vs_E1=float(df_e1),
        eligible_full=elig_full,
        best_lite=best_lite,
        best_lite_spec=pack['meta_info'][best_lite],
        best_lite_dev=pack['results'][best_lite][0],
        best_lite_dev_d_vs_COMB=float(dl_comb),
        eligible_lite=elig_lite,
        best_vs_full=best_vs_full,
        best_vs_full_dev=pack['results'][best_vs_full][0],
        best_vs_lite=best_vs_lite,
        best_vs_lite_dev=pack['results'][best_vs_lite][0],
        best_frz_comb=best_frz_comb,
        best_frz_comb_dev=pack['results'][best_frz_comb][0],
        best_frz_ldn=best_frz_ldn,
        best_frz_ldn_dev=pack['results'][best_frz_ldn][0],
        best_2net_alpha=float(best_2n_alpha),
        best_2net_dev=pack['twonet'][best_2n_alpha]['overall'],
        unlock=dict(full=unlock_full, lite=unlock_lite),
        stop=bool(stop),
        incumbent_checks=chk,
        sha256={
            'dev_fusion.csv': sha256(p_fus),
            'dev_machines.csv': sha256(p_mach),
            'dev_2net.csv': sha256(p_2n),
            'dev_correlations.csv': sha256(p_corr),
        },
        note='Computed on dev only. Commit selection.json and dev_*.csv cleanly before `score.py eval`.',
    )
    with open(os.path.join(out_dir, 'selection.json'), 'w', encoding='UTF-8') as f:
        json.dump(sel, f, indent=2, sort_keys=True)

    print(f'beats_read_stats (dev): {b_vecs["stats"]}', flush=True)
    print('\n=== STAGE A (DEV) SUMMARY ===')
    print(f'FS_COMB dev: {comb_ov["Amean"]:.4f} (perID {comb_ov["Amean_perID"]:.4f})')
    print(f'B3_arc dev:  {pack["results"]["B3_arc"][0]["Amean"]:.4f} (perID {pack["results"]["B3_arc"][0]["Amean_perID"]:.4f})')
    print(f'best_full    = {best_full} -> {pack["results"][best_full][0]["Amean"]:.4f} (perID {pack["results"][best_full][0]["Amean_perID"]:.4f}, dCOMB={df_comb:+.4f}, dE1={df_e1:+.4f})')
    print(f'best_lite    = {best_lite} -> {pack["results"][best_lite][0]["Amean"]:.4f} (perID {pack["results"][best_lite][0]["Amean_perID"]:.4f}, dCOMB={dl_comb:+.4f})')
    print(f'best_vs_full = {best_vs_full} -> {pack["results"][best_vs_full][0]["Amean"]:.4f}')
    print(f'best_vs_lite = {best_vs_lite} -> {pack["results"][best_vs_lite][0]["Amean"]:.4f}')
    print(f'best_2net    = alpha={best_2n_alpha:.2f} -> {pack["twonet"][best_2n_alpha]["overall"]["Amean"]:.4f}')
    print(f'unlock={sel["unlock"]} -> stop={stop}', flush=True)


# ----------------------------------------------------------------------------- Stage B: eval
def _git(*args):
    return subprocess.run(['git', '-C', REPO, *args], capture_output=True, text=True)


def require_committed():
    for rel in (SEL_REL, *DEV_FILES):
        if _git('cat-file', '-e', f'HEAD:{rel}').returncode != 0:
            sys.exit(f'REFUSE: {rel} is not committed in HEAD; commit Stage A dev outputs first')
        if _git('diff', '--quiet', 'HEAD', '--', rel).returncode != 0:
            sys.exit(f'REFUSE: {rel} has uncommitted modifications vs HEAD')
    with open(os.path.join(REPO, SEL_REL), encoding='UTF-8') as f:
        sel = json.load(f)
    for rel in DEV_FILES:
        bn = os.path.basename(rel)
        got = sha256(os.path.join(REPO, rel))
        want = sel['sha256'][bn]
        if got != want:
            sys.exit(f'REFUSE: {rel} sha256 {got} != selection.json {want}')
    if sel['stop']:
        sys.exit('REFUSE: Stage A stop rule fired on dev; eval must NOT be scored')
    head = _git('rev-parse', 'HEAD').stdout.strip()
    return sel, head


def stage_eval(out_dir):
    sel, head = require_committed()
    os.makedirs(out_dir, exist_ok=True)
    meta = load_aligned_meta()
    fs_vecs = compute_fs_vectors(meta, ('dev', 'eval'))
    b_vecs = compute_beats_vectors(meta, ('dev', 'eval'))

    # 1. Verify exact dev reproduction against committed Stage A dev_fusion.csv
    chk_dev = assert_incumbents(meta, fs_vecs, b_vecs, 'dev')
    pack_dev = build_all_systems(meta, fs_vecs, b_vecs, 'dev')
    (_, dev_fus_rows), _, _, _ = format_tables(pack_dev, 'dev')
    committed_dev = [[*r.values()] for r in read_csv(os.path.join(REPO, DEV_FILES[0]))]
    assert [[str(x) for x in r] for r in dev_fus_rows] == committed_dev, \
        'ABORT: dev recomputation differs from committed dev_fusion.csv'
    print('verified exact string match with committed dev_fusion.csv', flush=True)

    # 2. Evaluate eval ONCE
    chk_ev = assert_incumbents(meta, fs_vecs, b_vecs, 'eval')
    pack_ev = build_all_systems(meta, fs_vecs, b_vecs, 'eval')
    (fh, fr), (mh, mr), (th, tr_), (ch, cr) = format_tables(pack_ev, 'eval')
    write_csv(os.path.join(out_dir, 'eval_fusion.csv'), fh, fr)
    write_csv(os.path.join(out_dir, 'eval_machines.csv'), mh, mr)
    write_csv(os.path.join(out_dir, 'eval_2net.csv'), th, tr_)
    write_csv(os.path.join(out_dir, 'eval_correlations.csv'), ch, cr)

    # 3. Lite 3-seed sensitivity check (best_lite's FS & alpha across s2040, s2041, s2042)
    ev_e = pack_ev['ev']
    sel_e = ev_e.sel
    bl_fs = sel['best_lite_spec']['fs']
    bl_alpha = float(sel['best_lite_spec']['alpha'])
    lite_seed_rows = []
    lite_seed_res = []
    for br in ba.FAMILIES['bt_arc']:
        v = fuse(fs_vecs[bl_fs][sel_e], FS_NTERMS[bl_fs], b_vecs['b6_arc_seeds'][br][sel_e], bl_alpha)
        r_ev = ev_e.evaluate(v)
        lite_seed_res.append(r_ev)
        lite_seed_rows.append([br, bl_fs, f'{bl_alpha:.2f}', *[f4(r_ev[0][c]) for c in COLS]])
    ls_mean_ov, _ = bv2.mean_metrics(lite_seed_res)
    lite_seed_rows.append(['mean', bl_fs, f'{bl_alpha:.2f}', *[f4(ls_mean_ov[c]) for c in COLS]])
    write_csv(
        os.path.join(out_dir, 'eval_lite_seeds.csv'),
        ['beats_seed', 'fs', 'alpha', *COLS],
        lite_seed_rows,
    )

    # 4. Paired clip bootstrap (2,000 draws, seed 0)
    bf = sel['best_full']
    bl = sel['best_lite']
    bvf = sel['best_vs_full']
    bvl = sel['best_vs_lite']
    bfc = sel['best_frz_comb']
    bfl = sel['best_frz_ldn']

    groups_ev = {
        bf: [pack_ev['vecs'][bf]],
        bl: [pack_ev['vecs'][bl]],
        bvf: [pack_ev['vecs'][bvf]],
        bvl: [pack_ev['vecs'][bvl]],
        bfc: [pack_ev['vecs'][bfc]],
        bfl: [pack_ev['vecs'][bfl]],
        'FS_COMB': [pack_ev['vecs']['FS_COMB']],
        'FS_LDN': [pack_ev['vecs']['FS_LDN']],
        'GS12f': [pack_ev['vecs']['GS12f']],
        'X1f': [pack_ev['vecs']['X1f']],
        'E1_arc_adabeam': [pack_ev['vecs']['E1_arc_adabeam']],
        'X1f_v2': [pack_ev['vecs']['X1f_v2']],
        'B3_arc': [pack_ev['vecs']['B3_arc']],
        'B6_arc_1net': [b_vecs['b6_arc_seeds'][r][sel_e] for r in ba.FAMILIES['bt_arc']],
    }
    pairs = [
        (bf, 'FS_COMB'),
        (bf, 'E1_arc_adabeam'),
        (bf, 'B6_arc_1net'),
        (bf, 'B3_arc'),
        (bf, 'X1f'),
        (bf, 'X1f_v2'),
        (bl, 'X1f'),
        (bl, 'FS_COMB'),
        (bl, bf),
        (bvf, 'FS_LDN'),
        (bvf, 'FS_COMB'),
        (bvf, 'E1_arc_adabeam'),
        (bvf, 'GS12f'),
        (bvl, 'X1f'),
        (bfc, 'FS_COMB'),
        (bfl, 'FS_LDN'),
    ]
    # Deduplicate pairs while preserving order
    seen_p = set()
    uniq_pairs = []
    for p in pairs:
        if p[0] != p[1] and p not in seen_p:
            seen_p.add(p)
            uniq_pairs.append(p)

    print(f'running {N_BOOT}-draw paired stratified clip bootstrap on {len(uniq_pairs)} pairs...', flush=True)
    boot = paired_bootstrap(ev_e, groups_ev, uniq_pairs, n_boot=N_BOOT, seed=BOOT_SEED)
    with open(os.path.join(out_dir, 'bootstrap.json'), 'w', encoding='UTF-8') as f:
        json.dump(dict(n_boot=N_BOOT, seed=BOOT_SEED, pairs=boot), f, indent=2, sort_keys=True)

    # 5. Evaluate pre-registered decisions D1 & D2
    def _ci_gt0(k):
        return boot[k]['Amean'][1] > 0.0

    def _pid_gt0(k):
        return boot[k]['Amean_perID'][0] > 0.0

    d1_k_comb = f'{bf}-FS_COMB'
    d1_k_e1 = f'{bf}-E1_arc_adabeam'
    d1_k_b6 = f'{bf}-B6_arc_1net'
    d1_pass = bool(
        sel['unlock']['full']
        and _ci_gt0(d1_k_comb) and _pid_gt0(d1_k_comb)
        and _ci_gt0(d1_k_e1) and _pid_gt0(d1_k_e1)
        and _ci_gt0(d1_k_b6) and _pid_gt0(d1_k_b6)
    )

    d2_k_x1f = f'{bl}-X1f'
    d2_k_comb = f'{bl}-FS_COMB'
    d2_gap_full = pack_ev['results'][bl][0]['Amean'] - pack_ev['results'][bf][0]['Amean']
    d2_flops_ok = bool(pack_ev['meta_info'][bl]['gflops'] <= 0.75 * GFLOPS['X1f'] + 1e-6)
    d2_pass = bool(
        sel['unlock']['lite']
        and _ci_gt0(d2_k_x1f)
        and _ci_gt0(d2_k_comb)
        and (d2_gap_full >= -NOISE_FLOOR_ENS)
        and d2_flops_ok
    )

    decisions = dict(
        committed_selection_at=head,
        incumbent_checks=dict(dev=chk_dev, eval=chk_ev),
        D1_full=dict(
            pass_=d1_pass,
            system=bf,
            gflops=pack_ev['meta_info'][bf]['gflops'],
            x1f_ratio=round(pack_ev['meta_info'][bf]['gflops'] / GFLOPS['X1f'], 3),
            dev=pack_dev['results'][bf][0],
            eval=pack_ev['results'][bf][0],
            ci_vs_COMB=boot[d1_k_comb]['Amean'],
            ci_perID_vs_COMB=boot[d1_k_comb]['Amean_perID'],
            ci_vs_E1=boot[d1_k_e1]['Amean'],
            ci_perID_vs_E1=boot[d1_k_e1]['Amean_perID'],
            ci_vs_B6_1net=boot[d1_k_b6]['Amean'],
            ci_perID_vs_B6_1net=boot[d1_k_b6]['Amean_perID'],
            ci_vs_B3_arc=boot[f'{bf}-B3_arc']['Amean'],
            ci_vs_X1f=boot[f'{bf}-X1f']['Amean'],
            ci_vs_X1f_v2=boot[f'{bf}-X1f_v2']['Amean'],
        ),
        D2_lite=dict(
            pass_=d2_pass,
            system=bl,
            gflops=pack_ev['meta_info'][bl]['gflops'],
            x1f_ratio=round(pack_ev['meta_info'][bl]['gflops'] / GFLOPS['X1f'], 3),
            dev=pack_dev['results'][bl][0],
            eval=pack_ev['results'][bl][0],
            lite_3seed_mean_eval=ls_mean_ov,
            ci_vs_X1f=boot[d2_k_x1f]['Amean'],
            ci_vs_COMB=boot[d2_k_comb]['Amean'],
            gap_vs_best_full=float(d2_gap_full),
            ci_vs_best_full=boot[f'{bl}-{bf}']['Amean'] if bl != bf else [0.0, 0.0, 0.0],
            flops_ok=d2_flops_ok,
        ),
        diagnostics=dict(
            valvesafe_full=dict(
                system=bvf,
                gflops=pack_ev['meta_info'][bvf]['gflops'],
                dev=pack_dev['results'][bvf][0],
                eval=pack_ev['results'][bvf][0],
                eval_valve=pack_ev['results'][bvf][1]['valve']['Amean'],
                gs12f_eval_valve=pack_ev['results']['GS12f'][1]['valve']['Amean'],
            ),
            valvesafe_lite=dict(
                system=bvl,
                gflops=pack_ev['meta_info'][bvl]['gflops'],
                dev=pack_dev['results'][bvl][0],
                eval=pack_ev['results'][bvl][0],
                eval_valve=pack_ev['results'][bvl][1]['valve']['Amean'],
            ),
            frozen_comb=dict(
                system=bfc,
                eval=pack_ev['results'][bfc][0],
                ci_vs_COMB=boot[f'{bfc}-FS_COMB']['Amean'],
            ),
            frozen_ldn=dict(
                system=bfl,
                eval=pack_ev['results'][bfl][0],
                ci_vs_FS_LDN=boot[f'{bfl}-FS_LDN']['Amean'],
            ),
            twonet=dict(
                alpha=sel['best_2net_alpha'],
                gflops=round(GFLOPS['COMB_single'] + GFLOPS['B1_arc'], 2),
                dev=pack_dev['twonet'][sel['best_2net_alpha']]['overall'],
                eval=pack_ev['twonet'][sel['best_2net_alpha']]['overall'],
                std_Amean_eval=pack_ev['twonet'][sel['best_2net_alpha']]['std_Amean'],
            ),
            B3_arc_standalone=dict(
                dev=pack_dev['results']['B3_arc'][0],
                eval=pack_ev['results']['B3_arc'][0],
            ),
        ),
    )
    with open(os.path.join(out_dir, 'decisions.json'), 'w', encoding='UTF-8') as f:
        json.dump(decisions, f, indent=2, sort_keys=True)

    print(f'beats_read_stats (eval): {b_vecs["stats"]}', flush=True)
    print('\n=== STAGE B (EVAL) SUMMARY ===')
    print(f'D1_full ({bf}): eval {pack_ev["results"][bf][0]["Amean"]:.4f} / perID {pack_ev["results"][bf][0]["Amean_perID"]:.4f} -> PASS={d1_pass}')
    print(f'D2_lite ({bl}): eval {pack_ev["results"][bl][0]["Amean"]:.4f} / perID {pack_ev["results"][bl][0]["Amean_perID"]:.4f} (3-seed mean {ls_mean_ov["Amean"]:.4f}) -> PASS={d2_pass}')
    print(f'valvesafe_full ({bvf}): eval {pack_ev["results"][bvf][0]["Amean"]:.4f} (valve {pack_ev["results"][bvf][1]["valve"]["Amean"]:.4f} vs GS12f {pack_ev["results"]["GS12f"][1]["valve"]["Amean"]:.4f})')
    print(f'twonet (alpha={sel["best_2net_alpha"]:.2f}): eval {pack_ev["twonet"][sel["best_2net_alpha"]]["overall"]["Amean"]:.4f} / perID {pack_ev["twonet"][sel["best_2net_alpha"]]["overall"]["Amean_perID"]:.4f}', flush=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('smoke', 'dev', 'eval'):
        sys.exit('usage: score.py smoke | dev [out_dir] | eval [out_dir]')
    stage = sys.argv[1]
    if stage == 'smoke':
        stage_smoke()
        return
    out_dir = sys.argv[2] if len(sys.argv) >= 3 else os.path.join(HERE, 'scores')
    if stage == 'dev':
        stage_dev(out_dir)
    else:
        stage_eval(out_dir)


if __name__ == '__main__':
    main()
