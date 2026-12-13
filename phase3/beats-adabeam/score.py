#!/usr/bin/env python
"""phase3/beats-adabeam: multi-layer BEATs + exact LOO LDN + standalone AdaBEAM/DMM scoring.

    python phase3/beats-adabeam/score.py dev  [out]   # Stage A: dev IDs ONLY -> dev_*.csv, selection.json
    python phase3/beats-adabeam/score.py eval [out]   # Stage B: dev + eval once (requires committed Stage A)

Run via run.sh (replicated independent processes until two outputs agree byte for byte; smartlab1 RAM guard).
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
from sklearn import metrics as skm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))


def _imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


eg = _imp('eg_score', os.path.join(REPO, 'synthesis', 'ensemble-g8', 'score.py'))
bxe = _imp('ba_extract', os.path.join(HERE, 'extract.py'))
fc, ge, sf = eg.fc, eg.ge, eg.sf
N = fc.N
MACH = list(ge.MACH)
TOL = eg.TOL

COMMITTED_EG8 = os.path.join(REPO, 'synthesis', 'ensemble-g8', 'scores', 'ensembles.csv')
COMMITTED_CLEAN = os.path.join(REPO, 'phase3', 'beats-clean', 'scores', 'singles.csv')
FS_EMB = os.path.join(HERE, 'results', 'fs_emb')
EMB_DIR = os.path.join(HERE, 'results', 'emb')
OLD_META = '/home/f74134118/OS-SCL-beats/ablation/beats/results/emb/meta.npz'
SCORES = os.path.join(HERE, 'scores')

REL_DIR = 'phase3/beats-adabeam/scores'
GATE_FILES = (
    f'{REL_DIR}/selection.json',
    f'{REL_DIR}/dev_layers.csv',
    f'{REL_DIR}/dev_backends.csv',
    f'{REL_DIR}/dev_ensembles.csv',
)

G_SEEDS = tuple(range(2060, 2068))
S_SEEDS = (2060, 2061, 2062, 2063)
SEEDS = (2040, 2041, 2042)
W_B = 1.5

FAMILIES = {
    'frozen': ['BEATs_iter3_frozen'],
    'bt_arc': [f'BEATsASD_bt_arc_s{s}' for s in SEEDS],
    'bt_clean': [f'BEATsASD_bt_clean_s{s}' for s in SEEDS],
}
FAM_ORDER = ('frozen', 'bt_arc', 'bt_clean')
FAM_TIE_RANK = {'frozen': 0, 'bt_clean': 1, 'bt_arc': 2}

LAYERS = bxe.LAYERS                                          # (6, 8, 10, 12)
LAYER_CANDS = ('L6', 'L8', 'L10', 'L12', 'Lmulti')
# Tie within 0.05 prefers single layer over Lmulti, and higher layer index among single layers
LAYER_TIE_RANK = {'L12': 0, 'L10': 1, 'L8': 2, 'L6': 3, 'Lmulti': 4}

RULES_CORE = (
    'B0_global',
    'B1_global_ldn',
    'B2_beam_mean',
    'B3_beam_max',
    'B4_dmm_mean',
    'B5_dmm_max',
    'B6_adabeam_k5',
    'B7_adabeam_diff',
    'B8_adabeam_center',
)
RULES_ADABEAM = RULES_CORE[2:]                               # B2..B8
RULES_ALL = RULES_CORE + ('B9_adabeam_plus_zKp',)
RULE_TIE_RANK = {r: i for i, r in enumerate(RULES_ALL)}

ENS_ALL = (
    'GS12f',
    'E0_X1f',
    'E1_arc_adabeam',
    'E2_clean_adabeam',
    'E3_frozen_adabeam',
    'E4_hybrid_arc_frozen',
    'E5_hybrid_lite',
)
ENS_CANDS = ENS_ALL[2:]                                      # E1..E5
ENS_N_BEATS = {
    'GS12f': 0,
    'E0_X1f': 3,
    'E1_arc_adabeam': 3,
    'E2_clean_adabeam': 3,
    'E3_frozen_adabeam': 1,
    'E4_hybrid_arc_frozen': 4,
    'E5_hybrid_lite': 2,
}

K_LDN = 5
EPS_LDN = 1e-6
TIE = 0.05
STOP_SINGLE_POOLED = 0.50
STOP_SINGLE_PERID = 0.45
STOP_ENS_POOLED = 0.05
STOP_ENS_PERID = -0.05
D1_POOLED = 0.50
D1_PERID = 0.50
N_BOOT = 2000
RNG_SEED = 0


def f4(x):
    return f'{x:.4f}'


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_csv(path):
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- RAM-safe per-ID dump reader
class Rows:
    """One run's extracted dump (extract.py layout). Reads per machine ID after dropping page cache,
    verifying every row against its GPU float64 checksum before and after use."""

    def __init__(self, run, mode):
        self.run = run
        self.mode = mode
        self.keys = bxe.keys_for_mode(mode)
        self.od = os.path.join(EMB_DIR, run)
        assert os.path.exists(os.path.join(self.od, 'DONE')), f'{run}: extraction not finished ({self.od})'
        self.chk = {}
        for s in ('tr', 'te'):
            p = os.path.join(self.od, f'chk_{s}.npz')
            c1, c2 = dict(np.load(p)), dict(np.load(p))
            assert all(np.array_equal(c1[k], c2[k]) for k in self.keys), f'{p} read back differently'
            self.chk[s] = c1
        mt = dict(np.load(os.path.join(self.od, 'meta.npz')))
        self.valid = mt['valid'].astype(bool)
        self.valid_s2040 = mt['valid_s2040'].astype(bool) if 'valid_s2040' in mt else None
        self.retries = 0

    def read(self, s, idx, keys, tries=6):
        out = {}
        for k in keys:
            p = os.path.join(self.od, f'{s}_{k}.npy')
            for _ in range(tries):
                bxe.drop(p)
                x = np.array(np.load(p, mmap_mode='r')[idx])
                if bxe.chk_ok(x, self.chk[s][k][idx]).all():
                    break
                self.retries += 1
            else:
                raise IOError(f'{p}: rows failed GPU checksum on {tries} reads')
            out[k] = x
        return out

    def intact(self, s, idx, arrs):
        return all(bxe.chk_ok(arrs[k], self.chk[s][k][idx]).all() for k in arrs)


# ----------------------------------------------------------------------------- LOO kNN + LDN math
def l2_norm(x, center_ref=None, out_dtype=np.float64):
    x64 = x.astype(np.float64)
    if center_ref is not None:
        x64 = x64 - center_ref
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    assert (nrm > 0).all() and np.isfinite(nrm).all(), 'zero or non-finite vector norm'
    out = x64 / nrm
    return out.astype(out_dtype) if out_dtype != np.float64 else out


def z_fit_apply(loo, te):
    mu = float(loo.mean())
    sd = float(loo.std())
    assert sd > 0 and np.isfinite(mu) and np.isfinite(sd), (mu, sd)
    zl = (loo - mu) / sd
    zt = (te - mu) / sd
    assert np.isfinite(zl).all() and np.isfinite(zt).all()
    assert np.abs(zt).max() < 1e6, float(np.abs(zt).max())
    return zl, zt


def nn1_plain_loo_te(q, b):
    """Exact 1-NN cosine distance matching ablation/pooled-knn (fp64, unclipped)."""
    qn, bn = l2_norm(q), l2_norm(b)
    s_bb = bn @ bn.T
    np.fill_diagonal(s_bb, -np.inf)
    d_loo = 1.0 - s_bb.max(1)
    d_te = 1.0 - (qn @ bn.T).max(1)
    return d_loo, d_te


class DistCache:
    """Precomputed bank-vs-bank and query-vs-bank cosine distances for exact zero-leakage LOO LDN."""

    def __init__(self, q_unit, b_unit, k_ldn=K_LDN):
        self.m = len(b_unit)
        self.nq = len(q_unit)
        self.k_ldn = k_ldn
        assert self.m > k_ldn + 1, f'bank too small ({self.m}) for k_ldn={k_ldn}'
        D_bb = np.maximum(1.0 - (b_unit @ b_unit.T).astype(np.float64), 0.0)
        np.fill_diagonal(D_bb, np.inf)
        D_qb = np.maximum(1.0 - (q_unit @ b_unit.T).astype(np.float64), 0.0)
        self.D_bb = D_bb

        k_top = k_ldn + 1
        p_idx = np.argpartition(D_bb, k_top, axis=1)[:, :k_top]
        p_val = np.take_along_axis(D_bb, p_idx, axis=1)
        order = np.argsort(p_val, axis=1)
        self.top_idx = np.take_along_axis(p_idx, order, axis=1)         # (m, k_ldn+1)
        self.top_val = np.take_along_axis(p_val, order, axis=1)         # (m, k_ldn+1)
        self.rho_full = self.top_val[:, :k_ldn].mean(axis=1)            # (m,)
        self.sum_kp1 = self.top_val.sum(axis=1)                         # (m,)

        q_pidx = np.argpartition(D_qb, k_ldn, axis=1)[:, :k_ldn]
        q_pval = np.take_along_axis(D_qb, q_pidx, axis=1)
        q_ord = np.argsort(q_pval, axis=1)
        self.te_top_idx = np.take_along_axis(q_pidx, q_ord, axis=1)     # (nq, k_ldn)
        self.te_top_val = np.take_along_axis(q_pval, q_ord, axis=1)     # (nq, k_ldn)

    def score(self, k=1, ldn='none'):
        assert 1 <= k <= self.k_ldn
        nn_b = self.top_idx[:, :k]                                      # (m, k)
        d_loo = self.top_val[:, :k].mean(axis=1)
        nn_q = self.te_top_idx[:, :k]                                   # (nq, k)
        d_te = self.te_top_val[:, :k].mean(axis=1)
        if ldn == 'none':
            return d_loo, d_te

        # Exact zero-leakage LOO density rho_{-i}(j): exclude clip i from neighbor j's K_ldn-NN too
        i_col = np.arange(self.m)[:, None, None]                        # (m, 1, 1)
        j_top = self.top_idx[nn_b, :self.k_ldn]                         # (m, k, k_ldn)
        in_top = (j_top == i_col).any(axis=2)                           # (m, k)
        d_ji = self.D_bb[nn_b, np.arange(self.m)[:, None]]              # (m, k)
        rho_ji = np.where(in_top, (self.sum_kp1[nn_b] - d_ji) / self.k_ldn, self.rho_full[nn_b])
        rho_ji = np.maximum(rho_ji, 0.0)
        rho_loo = rho_ji.mean(axis=1)
        rho_te = self.rho_full[nn_q].mean(axis=1)

        if ldn == 'ratio':
            return d_loo / (rho_loo + EPS_LDN), d_te / (rho_te + EPS_LDN)
        if ldn == 'diff':
            return d_loo - 0.5 * rho_loo, d_te - 0.5 * rho_te
        raise ValueError(ldn)


def band_caches(q_band, b_band, center=False):
    """Build 8 per-band DistCache objects (fp32 matmul after fp64 normalization, matching pooled-knn)."""
    n_bands = b_band.shape[1]
    assert n_bands == 8, b_band.shape
    caches = []
    for bi in range(n_bands):
        mu = b_band[:, bi].astype(np.float64).mean(axis=0, keepdims=True) if center else None
        bu = l2_norm(b_band[:, bi], center_ref=mu, out_dtype=np.float32)
        qu = l2_norm(q_band[:, bi], center_ref=mu, out_dtype=np.float32)
        caches.append(DistCache(qu, bu))
    return caches


def score_band_caches(caches, k=1, ldn='ratio'):
    """Per-band z-score -> mean across 8 bands -> re-z-score on LOO bank."""
    zl_list, zt_list = [], []
    for dc in caches:
        rl, rt = dc.score(k=k, ldn=ldn)
        zl, zt = z_fit_apply(rl, rt)
        zl_list.append(zl)
        zt_list.append(zt)
    return z_fit_apply(np.mean(zl_list, axis=0), np.mean(zt_list, axis=0))


def score_layer_id(tr_id, te_id, layer):
    """Compute all B0..B8 (loo, te) pairs for one machine ID and one layer L."""
    gm_dc = DistCache(l2_norm(te_id[f'L{layer}_gmean']), l2_norm(tr_id[f'L{layer}_gmean']))
    bm_dc = band_caches(te_id[f'L{layer}_bmean'], tr_id[f'L{layer}_bmean'], center=False)
    bx_dc = band_caches(te_id[f'L{layer}_bmax'], tr_id[f'L{layer}_bmax'], center=False)
    bm_c_dc = band_caches(te_id[f'L{layer}_bmean'], tr_id[f'L{layer}_bmean'], center=True)
    bx_c_dc = band_caches(te_id[f'L{layer}_bmax'], tr_id[f'L{layer}_bmax'], center=True)

    out = {}
    out['B0_global'] = z_fit_apply(*gm_dc.score(k=1, ldn='none'))
    out['B1_global_ldn'] = z_fit_apply(*gm_dc.score(k=1, ldn='ratio'))
    b2 = score_band_caches(bm_dc, k=1, ldn='ratio')
    b3 = score_band_caches(bx_dc, k=1, ldn='ratio')
    out['B2_beam_mean'] = b2
    out['B3_beam_max'] = b3
    out['B4_dmm_mean'] = z_fit_apply(b2[0] + b3[0], b2[1] + b3[1])
    out['B5_dmm_max'] = z_fit_apply(np.maximum(b2[0], b3[0]), np.maximum(b2[1], b3[1]))

    b2_k5 = score_band_caches(bm_dc, k=5, ldn='ratio')
    b3_k5 = score_band_caches(bx_dc, k=5, ldn='ratio')
    out['B6_adabeam_k5'] = z_fit_apply(b2_k5[0] + b3_k5[0], b2_k5[1] + b3_k5[1])

    b2_df = score_band_caches(bm_dc, k=1, ldn='diff')
    b3_df = score_band_caches(bx_dc, k=1, ldn='diff')
    out['B7_adabeam_diff'] = z_fit_apply(b2_df[0] + b3_df[0], b2_df[1] + b3_df[1])

    b2_ct = score_band_caches(bm_c_dc, k=1, ldn='ratio')
    b3_ct = score_band_caches(bx_c_dc, k=1, ldn='ratio')
    out['B8_adabeam_center'] = z_fit_apply(b2_ct[0] + b3_ct[0], b2_ct[1] + b3_ct[1])
    return out


# ----------------------------------------------------------------------------- Part 1 & Part 2 runners
def run_layer_scan(run, mode, m, active_ids):
    """Part 1: BEAM_mean_LDN (B2_beam_mean) for L6, L8, L10, L12, Lmulti on active_ids."""
    R = Rows(run, mode)
    trl, tel = m['tr_label'], m['te_label']
    keys = [f'L{L}_bmean' for L in LAYERS]
    out = {lc: np.full(len(tel), np.nan) for lc in LAYER_CANDS}
    redo = 0
    for c in active_ids:
        ti = np.flatnonzero((trl == c) & ~R.valid)
        qi = np.flatnonzero(tel == c)
        for _ in range(4):
            tr = R.read('tr', ti, keys)
            te = R.read('te', qi, keys)
            per_l = {}
            for L in LAYERS:
                dc = band_caches(te[f'L{L}_bmean'], tr[f'L{L}_bmean'], center=False)
                per_l[f'L{L}'] = score_band_caches(dc, k=1, ldn='ratio')
            ml_loo = np.mean([per_l[f'L{L}'][0] for L in LAYERS], axis=0)
            ml_te = np.mean([per_l[f'L{L}'][1] for L in LAYERS], axis=0)
            per_l['Lmulti'] = z_fit_apply(ml_loo, ml_te)
            if R.intact('tr', ti, tr) and R.intact('te', qi, te):
                break
            redo += 1
        else:
            raise IOError(f'{run} ID {c}: layer scan RAM changed during use on 4 tries')
        for lc in LAYER_CANDS:
            out[lc][qi] = per_l[lc][1]
    return out, dict(read_retries=R.retries, id_redos=redo)


def run_backend_progression(run, mode, layer_spec, m, active_ids, valid_override=None):
    """Part 2: B0..B8 (plus zKp, S0, and B9_cand[r] = z(r + zKp) for finetuned) at layer_spec."""
    R = Rows(run, mode)
    valid_mask = R.valid if valid_override is None else valid_override
    trl, tel = m['tr_label'], m['te_label']
    target_layers = LAYERS if layer_spec == 'Lmulti' else (int(layer_spec[1:]),)
    keys = [f'L{L}_{s}' for L in target_layers for s in ('gmean', 'bmean', 'bmax')]
    if mode == 'finetuned':
        keys += ['pre', 'ce']

    out = {r: np.full(len(tel), np.nan) for r in RULES_CORE}
    b9_cand = {r: np.full(len(tel), np.nan) for r in RULES_ADABEAM} if mode == 'finetuned' else {}
    extra = {k: np.full(len(tel), np.nan) for k in ('zKp', 'S0')} if mode == 'finetuned' else {}
    redo = 0
    for c in active_ids:
        ti = np.flatnonzero((trl == c) & ~valid_mask)
        qi = np.flatnonzero(tel == c)
        for _ in range(4):
            tr = R.read('tr', ti, keys)
            te = R.read('te', qi, keys)
            if len(target_layers) == 1:
                res = score_layer_id(tr, te, target_layers[0])
            else:
                per_l = [score_layer_id(tr, te, L) for L in target_layers]
                res = {}
                for r in RULES_CORE:
                    res[r] = z_fit_apply(
                        np.mean([pl[r][0] for pl in per_l], axis=0),
                        np.mean([pl[r][1] for pl in per_l], axis=0),
                    )
            if mode == 'finetuned':
                zk_loo, zk_te = z_fit_apply(*nn1_plain_loo_te(te['pre'], tr['pre']))
                s0_te = te['ce'].astype(np.float64)
                b9_id = {r: z_fit_apply(res[r][0] + zk_loo, res[r][1] + zk_te)[1] for r in RULES_ADABEAM}
            if R.intact('tr', ti, tr) and R.intact('te', qi, te):
                break
            redo += 1
        else:
            raise IOError(f'{run} ID {c}: backend scoring RAM changed during use on 4 tries')
        for r in RULES_CORE:
            out[r][qi] = res[r][1]
        if mode == 'finetuned':
            extra['zKp'][qi] = zk_te
            extra['S0'][qi] = s0_te
            for r in RULES_ADABEAM:
                b9_cand[r][qi] = b9_id[r]
    return out, b9_cand, extra, dict(read_retries=R.retries, id_redos=redo)


# ----------------------------------------------------------------------------- From-scratch + incumbent loader
def load_base_vectors(m):
    ge.check_meta(os.path.join(FS_EMB, 'meta.npz'), m)
    ge.check_meta(OLD_META, m)
    sc = (
        [(fc.flat_path(FS_EMB, f'{N}fc_nogain_s{s}', m), 'G') for s in G_SEEDS]
        + [(fc.flat_path(FS_EMB, f'{N}fc_spec_s{s}', m), 'S') for s in S_SEEDS]
    )
    bm = [(ge.dump_path(r), 'B') for r in FAMILIES['bt_arc']]
    gs12 = fc.ens_vector(sc, {'G': 1.0, 'S': 1.0})
    x1f = fc.ens_vector(sc + bm, {'G': 1.0, 'S': 1.0, 'B': W_B})
    ge_beats = [fc.ens_vector([b], {'B': 1.0}) for b in bm]
    blk = gs12
    for v in ge_beats:
        blk = blk + W_B * v
    assert np.array_equal(blk, x1f), 'ABORT: GS12f + 1.5 * ensemble-g8 BEATs != X1f'
    return gs12, x1f, ge_beats


# ----------------------------------------------------------------------------- Metrics & selection helpers
def mean_metric(res_list):
    overall = {c: float(np.mean([r[0][c] for r in res_list])) for c in fc.COLS}
    per = {mm: {c: float(np.mean([r[1][mm][c] for r in res_list])) for c in fc.COLS} for mm in MACH}
    return overall, per


def emit_rows(prefix, ds, res):
    row, per = res
    out = [prefix + [ds, 'all'] + [f4(row[c]) for c in fc.COLS]]
    out += [prefix + [ds, mm] + [f4(per[mm][c]) for c in fc.COLS] for mm in MACH]
    return out


def pick_best_layer(am_by_layer):
    best = max(am_by_layer.values())
    cands = [lc for lc in LAYER_CANDS if best - am_by_layer[lc] <= TIE]
    return min(cands, key=lambda lc: LAYER_TIE_RANK[lc])


def pick_best_rule(am_by_rule, rules):
    best = max(am_by_rule[r] for r in rules)
    cands = [r for r in rules if best - am_by_rule[r] <= TIE]
    return min(cands, key=lambda r: RULE_TIE_RANK[r])


def check_eg8(ev, gs12, x1f, e0_x1f, ds):
    worst = 0.0
    for row in read_csv(COMMITTED_EG8):
        if row['machine'] == 'all' and row['dataset'] == ds and row['system'] in ('GS12f', 'X1f'):
            vec = gs12 if row['system'] == 'GS12f' else x1f
            got = fc.metrics(ev, vec)[0]['Amean']
            want = float(row['Amean'])
            print(f"check {row['system']} {ds}: {got:.4f} vs ensemble-g8 {want:.4f}", flush=True)
            worst = max(worst, abs(got - want))
    assert worst < TOL, f'ABORT: {ds} differs from ensemble-g8 by {worst}'
    d0 = abs(fc.metrics(ev, e0_x1f)[0]['Amean'] - fc.metrics(ev, x1f)[0]['Amean'])
    print(f'check E0_X1f (new dumps) vs X1f {ds}: |diff| {d0:.2e}', flush=True)
    assert d0 < TOL, f'ABORT: E0_X1f differs from X1f by {d0}'
    return float(max(worst, d0))


def check_bt_clean_p0(ev, extra_clean, ds):
    committed = {
        (x['run'], x['rule']): float(x['Amean'])
        for x in read_csv(COMMITTED_CLEAN)
        if x['dataset'] == ds and x['machine'] == 'all' and x['rule'] in ('S0', 'zKp')
    }
    worst = 0.0
    for r in FAMILIES['bt_clean']:
        for rule in ('S0', 'zKp'):
            got = fc.metrics(ev, extra_clean[r][rule])[0]['Amean']
            want = committed[(r, rule)]
            worst = max(worst, abs(got - want))
    print(f'check bt_clean P0 {ds} (S0, zKp vs beats-clean/scores/singles.csv): max |diff| {worst:.2e}', flush=True)
    assert worst < TOL, f'ABORT: bt_clean P0 failed on {ds}: {worst}'
    return float(worst)


# ----------------------------------------------------------------------------- Paired clip bootstrap (pooled + per-ID)
_BOOT_CTX = {}


def _eval_vec_boot(s, idx, mach, ids, y):
    m_i, id_i, y_i, s_i = mach[idx], ids[idx], y[idx], s[idx]
    p_a, p_p, i_a, i_p = [], [], [], []
    for mm in MACH:
        mk = m_i == mm
        p_a.append(skm.roc_auc_score(y_i[mk], s_i[mk]))
        p_p.append(skm.roc_auc_score(y_i[mk], s_i[mk], max_fpr=0.1))
        ida, idp = [], []
        for mid in np.unique(id_i[mk]):
            k = mk & (id_i == mid)
            ida.append(skm.roc_auc_score(y_i[k], s_i[k]))
            idp.append(skm.roc_auc_score(y_i[k], s_i[k], max_fpr=0.1))
        i_a.append(np.mean(ida))
        i_p.append(np.mean(idp))
    A, P = 100.0 * float(np.mean(p_a)), 100.0 * float(np.mean(p_p))
    Ai, Pi = 100.0 * float(np.mean(i_a)), 100.0 * float(np.mean(i_p))
    return A, P, 0.5 * (A + P), Ai, Pi, 0.5 * (Ai + Pi)


def _boot_worker(draw_indices):
    mach = _BOOT_CTX['mach']
    ids = _BOOT_CTX['ids']
    y = _BOOT_CTX['y']
    groups = _BOOT_CTX['groups']      # {name: [vec_sel, ...]}
    pairs = _BOOT_CTX['pairs']
    out = {f'{a}-{b}': [] for a, b in pairs}
    for idx in draw_indices:
        vals = {}
        for name, vecs in groups.items():
            res = [_eval_vec_boot(v, idx, mach, ids, y) for v in vecs]
            vals[name] = tuple(float(np.mean([r[j] for r in res])) for j in range(6))
        for a, b in pairs:
            va, vb = vals[a], vals[b]
            out[f'{a}-{b}'].append(tuple(va[j] - vb[j] for j in range(6)))
    return out


def paired_boot_full(ev, groups_full, pairs, n_boot=N_BOOT, seed=RNG_SEED):
    """Paired stratified clip bootstrap returning BOTH pooled and per-ID [point, lo95, hi95].
    groups_full: {name: list_of_score_vectors} (1 vector for ensembles/frozen, 3 for seed-means)."""
    groups_sel = {k: [np.asarray(v[ev.sel], dtype=np.float64) for v in vs] for k, vs in groups_full.items()}
    rng = np.random.default_rng(seed)
    draws = [ev.resample(rng) for _ in range(n_boot)]

    # Exact point estimates on full split
    full_idx = np.arange(len(ev.sel))
    pt_vals = {}
    for name, vecs in groups_sel.items():
        res = [_eval_vec_boot(v, full_idx, ev.mach, ev.id, ev.y) for v in vecs]
        pt_vals[name] = tuple(float(np.mean([r[j] for r in res])) for j in range(6))

    _BOOT_CTX.clear()
    _BOOT_CTX.update(mach=ev.mach, ids=ev.id, y=ev.y, groups=groups_sel, pairs=pairs)
    n_proc = min(8, os.cpu_count() or 1)
    chunks = [draws[i::n_proc] for i in range(n_proc)]
    with mp.get_context('fork').Pool(n_proc) as pool:
        parts = pool.map(_boot_worker, chunks)

    mnames = ('AUC', 'pAUC', 'Amean', 'AUC_perID', 'pAUC_perID', 'Amean_perID')
    out = {}
    for a, b in pairs:
        key = f'{a}-{b}'
        arr = np.array([row for p in parts for row in p[key]], dtype=np.float64)    # (n_boot, 6)
        assert len(arr) == n_boot
        va, vb = pt_vals[a], pt_vals[b]
        out[key] = {}
        for j, mn in enumerate(mnames):
            lo, hi = np.percentile(arr[:, j], [2.5, 97.5])
            out[key][mn] = [float(va[j] - vb[j]), float(lo), float(hi)]
    return out


# ----------------------------------------------------------------------------- Full scoring pipeline
def run_all_parts(m, active_ids, fixed_layers=None, fixed_b9_src=None, fixed_best_rule=None):
    """Run Parts 1, 2, 3 on `active_ids`. If fixed_* are None (Stage A), select them on dev."""
    gs12, x1f, ge_beats = load_base_vectors(m)
    ev_dev = ge.evaluator('dev')
    io_log = {}

    # ---- Part 1: Model x Layer scan (B2_beam_mean)
    p1_vecs = {}
    for fam in FAM_ORDER:
        mode = 'frozen' if fam == 'frozen' else 'finetuned'
        for r in FAMILIES[fam]:
            p1_vecs[r], io_log[f'p1_{r}'] = run_layer_scan(r, mode, m, active_ids)

    p1_dev = {}
    best_layer = {}
    for fam in FAM_ORDER:
        p1_dev[fam] = {}
        for lc in LAYER_CANDS:
            res_list = [fc.metrics(ev_dev, p1_vecs[r][lc]) for r in FAMILIES[fam]]
            p1_dev[fam][lc] = mean_metric(res_list)[0]['Amean']
        best_layer[fam] = fixed_layers[fam] if fixed_layers else pick_best_layer(p1_dev[fam])

    # ---- Part 2: Backend progression on best_layer[fam] (+ bt_arc L12 comparison if distinct)
    targets = [(fam, best_layer[fam]) for fam in FAM_ORDER]
    if best_layer['bt_arc'] != 'L12':
        targets.append(('bt_arc', 'L12'))

    p2_vecs = {}            # (fam, layer_spec, run) -> {rule: vec}
    p2_b9_cand = {}         # (fam, layer_spec, run) -> {r_in_B2..B8: vec}
    p2_extra = {}           # run -> {'zKp': vec, 'S0': vec}
    for fam, lspec in targets:
        mode = 'frozen' if fam == 'frozen' else 'finetuned'
        for r in FAMILIES[fam]:
            vecs, b9c, extra, io = run_backend_progression(r, mode, lspec, m, active_ids)
            io_log[f'p2_{fam}_{lspec}_{r}'] = io
            # Self-consistency: Part 2 B2_beam_mean must equal Part 1 layer scan bit-for-bit on active_ids
            act_mask = np.isin(m['te_label'], active_ids)
            d_b2 = float(np.abs(vecs['B2_beam_mean'][act_mask] - p1_vecs[r][lspec][act_mask]).max())
            assert d_b2 < 1e-12, f'B2 mismatch Part1 vs Part2 for {r} {lspec}: {d_b2}'
            p2_vecs[(fam, lspec, r)] = vecs
            if mode == 'finetuned':
                p2_b9_cand[(fam, lspec, r)] = b9c
                if r not in p2_extra:
                    p2_extra[r] = extra
                else:
                    assert float(np.abs(p2_extra[r]['zKp'][act_mask] - extra['zKp'][act_mask]).max()) < 1e-12

    # Check bt_arc zKp vector against ensemble-g8 BEATs vectors on active_ids
    act_mask = np.isin(m['te_label'], active_ids)
    bt_arc_zkp_chk = {}
    for i, r in enumerate(FAMILIES['bt_arc']):
        d = float(np.abs(p2_extra[r]['zKp'][act_mask] - ge_beats[i][act_mask]).max())
        assert d < 1e-4, f'ABORT: {r} zKp differs from ensemble-g8 by {d}'
        bt_arc_zkp_chk[f'{r}_zKp_vs_ensemble_g8_max_abs'] = d

    # Resolve B9_adabeam_plus_zKp for every fine-tuned target
    b9_src = {}
    for fam, lspec in targets:
        if fam == 'frozen':
            continue
        if fixed_b9_src is not None and f'{fam}:{lspec}' in fixed_b9_src:
            src_rule = fixed_b9_src[f'{fam}:{lspec}']
        else:
            am = {
                rule: mean_metric([fc.metrics(ev_dev, p2_vecs[(fam, lspec, r)][rule]) for r in FAMILIES[fam]])[0]['Amean']
                for rule in RULES_ADABEAM
            }
            src_rule = pick_best_rule(am, RULES_ADABEAM)
        b9_src[f'{fam}:{lspec}'] = src_rule
        for r in FAMILIES[fam]:
            p2_vecs[(fam, lspec, r)]['B9_adabeam_plus_zKp'] = p2_b9_cand[(fam, lspec, r)][src_rule]

    # Pick per-family best_rule[fam] at best_layer[fam]
    best_rule = {}
    for fam in FAM_ORDER:
        lspec = best_layer[fam]
        rules = RULES_CORE if fam == 'frozen' else RULES_ALL
        if fixed_best_rule is not None:
            best_rule[fam] = fixed_best_rule[fam]
        else:
            am = {
                rule: mean_metric([fc.metrics(ev_dev, p2_vecs[(fam, lspec, r)][rule]) for r in FAMILIES[fam]])[0]['Amean']
                for rule in rules
            }
            best_rule[fam] = pick_best_rule(am, rules)

    # ---- Part 3: Ensemble vectors
    arc_zkp = [p2_extra[r]['zKp'] for r in FAMILIES['bt_arc']]
    arc_best = [p2_vecs[('bt_arc', best_layer['bt_arc'], r)][best_rule['bt_arc']] for r in FAMILIES['bt_arc']]
    clean_best = [p2_vecs[('bt_clean', best_layer['bt_clean'], r)][best_rule['bt_clean']] for r in FAMILIES['bt_clean']]
    frozen_best = p2_vecs[('frozen', best_layer['frozen'], FAMILIES['frozen'][0])][best_rule['frozen']]

    ens_vecs = {
        'GS12f': gs12,
        'E0_X1f': gs12 + W_B * (arc_zkp[0] + arc_zkp[1] + arc_zkp[2]),
        'E1_arc_adabeam': gs12 + W_B * (arc_best[0] + arc_best[1] + arc_best[2]),
        'E2_clean_adabeam': gs12 + W_B * (clean_best[0] + clean_best[1] + clean_best[2]),
        'E3_frozen_adabeam': gs12 + 4.5 * frozen_best,
        'E4_hybrid_arc_frozen': gs12 + W_B * (arc_zkp[0] + arc_zkp[1] + arc_zkp[2]) + 2.25 * frozen_best,
        'E5_hybrid_lite': gs12 + 2.25 * arc_zkp[0] + 2.25 * frozen_best,
    }
    return dict(
        gs12=gs12, x1f=x1f, p1_vecs=p1_vecs, best_layer=best_layer, targets=targets,
        p2_vecs=p2_vecs, p2_extra=p2_extra, b9_src=b9_src, best_rule=best_rule,
        ens_vecs=ens_vecs, checks=bt_arc_zkp_chk, io_log=io_log,
    )


def build_tables(ev, ds, data):
    """Build CSV rows and metric dicts for layers, backends, and ensembles on dataset `ds`."""
    layer_rows, layer_res = [], {}
    for fam in FAM_ORDER:
        for lc in LAYER_CANDS:
            acc = []
            for r in FAMILIES[fam]:
                res = fc.metrics(ev, data['p1_vecs'][r][lc])
                acc.append(res)
                layer_rows += emit_rows([fam, lc, r], ds, res)
            mres = mean_metric(acc)
            layer_res[(fam, lc)] = mres
            if len(acc) > 1:
                layer_rows += emit_rows([fam, lc, 'mean'], ds, mres)

    backend_rows, backend_res = [], {}
    # Reference baseline: bt_arc zKp and bt_clean zKp
    for fam in ('bt_arc', 'bt_clean'):
        acc = []
        for r in FAMILIES[fam]:
            res = fc.metrics(ev, data['p2_extra'][r]['zKp'])
            acc.append(res)
            backend_rows += emit_rows([fam, 'L12', 'zKp_ref', r], ds, res)
        mres = mean_metric(acc)
        backend_res[(fam, 'L12', 'zKp_ref')] = mres
        backend_rows += emit_rows([fam, 'L12', 'zKp_ref', 'mean'], ds, mres)

    for fam, lspec in data['targets']:
        rules = RULES_CORE if fam == 'frozen' else RULES_ALL
        for rule in rules:
            acc = []
            for r in FAMILIES[fam]:
                res = fc.metrics(ev, data['p2_vecs'][(fam, lspec, r)][rule])
                acc.append(res)
                backend_rows += emit_rows([fam, lspec, rule, r], ds, res)
            mres = mean_metric(acc)
            backend_res[(fam, lspec, rule)] = mres
            if len(acc) > 1:
                backend_rows += emit_rows([fam, lspec, rule, 'mean'], ds, mres)

    ens_rows, ens_res = [], {}
    for name in ENS_ALL:
        res = fc.metrics(ev, data['ens_vecs'][name])
        ens_res[name] = res
        ens_rows += emit_rows([name, str(ENS_N_BEATS[name])], ds, res)

    return layer_rows, layer_res, backend_rows, backend_res, ens_rows, ens_res


def select_on_dev(data, backend_res, ens_res):
    """Apply exact pre-registered dev-only selection & stop rules."""
    base_single = backend_res[('bt_arc', 'L12', 'zKp_ref')][0]
    base_s_pool, base_s_pid = base_single['Amean'], base_single['Amean_perID']

    # Overall best_single across (fam, best_layer[fam], rule)
    all_single_cands = []
    for fam in FAM_ORDER:
        lspec = data['best_layer'][fam]
        rules = RULES_CORE if fam == 'frozen' else RULES_ALL
        for rule in rules:
            ov = backend_res[(fam, lspec, rule)][0]
            all_single_cands.append((fam, lspec, rule, ov['Amean'], ov['Amean_perID']))

    elig_single = [c for c in all_single_cands if c[4] >= base_s_pid]
    if elig_single:
        top_s = max(c[3] for c in elig_single)
        tied_s = [c for c in elig_single if top_s - c[3] <= TIE]
        chosen_s = min(tied_s, key=lambda c: (RULE_TIE_RANK[c[2]], FAM_TIE_RANK[c[0]]))
        single_eligible = True
    else:
        chosen_s = max(all_single_cands, key=lambda c: c[3])
        single_eligible = False

    s_d_pool = chosen_s[3] - base_s_pool
    s_d_pid = chosen_s[4] - base_s_pid
    single_unlock = bool(single_eligible and s_d_pool >= STOP_SINGLE_POOLED and s_d_pid >= STOP_SINGLE_PERID)

    # Overall best_ens among E1..E5
    base_ens = ens_res['E0_X1f'][0]
    base_e_pool, base_e_pid = base_ens['Amean'], base_ens['Amean_perID']
    ens_rule_rank = {
        'E1_arc_adabeam': RULE_TIE_RANK[data['best_rule']['bt_arc']],
        'E2_clean_adabeam': RULE_TIE_RANK[data['best_rule']['bt_clean']],
        'E3_frozen_adabeam': RULE_TIE_RANK[data['best_rule']['frozen']],
        'E4_hybrid_arc_frozen': RULE_TIE_RANK[data['best_rule']['frozen']],
        'E5_hybrid_lite': RULE_TIE_RANK[data['best_rule']['frozen']],
    }
    all_ens_cands = [(e, ens_res[e][0]['Amean'], ens_res[e][0]['Amean_perID']) for e in ENS_CANDS]
    elig_ens = [c for c in all_ens_cands if c[2] - base_e_pid >= STOP_ENS_PERID]
    if elig_ens:
        top_e = max(c[1] for c in elig_ens)
        tied_e = [c for c in elig_ens if top_e - c[1] <= TIE]
        chosen_e = min(tied_e, key=lambda c: (ENS_N_BEATS[c[0]], ens_rule_rank[c[0]], ENS_CANDS.index(c[0])))
        ens_eligible = True
    else:
        chosen_e = max(all_ens_cands, key=lambda c: c[1])
        ens_eligible = False

    e_d_pool = chosen_e[1] - base_e_pool
    e_d_pid = chosen_e[2] - base_e_pid
    ens_unlock = bool(ens_eligible and e_d_pool >= STOP_ENS_POOLED and e_d_pid >= STOP_ENS_PERID)

    return dict(
        best_layer=data['best_layer'],
        b9_source_rule=data['b9_src'],
        best_rule=data['best_rule'],
        bt_arc_zKp_dev=dict(Amean=base_s_pool, Amean_perID=base_s_pid),
        best_single=dict(
            family=chosen_s[0], layer=chosen_s[1], rule=chosen_s[2],
            Amean=chosen_s[3], Amean_perID=chosen_s[4],
            delta_Amean=s_d_pool, delta_Amean_perID=s_d_pid,
            eligible=single_eligible, unlock=single_unlock,
        ),
        E0_X1f_dev=dict(Amean=base_e_pool, Amean_perID=base_e_pid),
        GS12f_dev=dict(Amean=ens_res['GS12f'][0]['Amean'], Amean_perID=ens_res['GS12f'][0]['Amean_perID']),
        best_ens=dict(
            system=chosen_e[0], n_beats=ENS_N_BEATS[chosen_e[0]],
            Amean=chosen_e[1], Amean_perID=chosen_e[2],
            delta_Amean=e_d_pool, delta_Amean_perID=e_d_pid,
            eligible=ens_eligible, unlock=ens_unlock,
        ),
        ens_dev_Amean={e: ens_res[e][0]['Amean'] for e in ENS_ALL},
        ens_dev_Amean_perID={e: ens_res[e][0]['Amean_perID'] for e in ENS_ALL},
        stop=bool(not (single_unlock or ens_unlock)),
    )


# ----------------------------------------------------------------------------- Stage A (dev) & Stage B (eval)
LAYER_HDR = ['family', 'layer', 'member', 'dataset', 'machine', *fc.COLS]
BACKEND_HDR = ['family', 'layer', 'rule', 'member', 'dataset', 'machine', *fc.COLS]
ENS_HDR = ['system', 'n_beats', 'dataset', 'machine', *fc.COLS]


def stage_dev(out):
    os.makedirs(out, exist_ok=True)
    m = ge.meta()
    dev_ids = np.unique(m['te_label'][m['te_dataset'] == 'dev'])
    assert len(dev_ids) == 23, len(dev_ids)

    data = run_all_parts(m, dev_ids)
    ev_dev = ge.evaluator('dev')
    chk_eg8 = check_eg8(ev_dev, data['gs12'], data['x1f'], data['ens_vecs']['E0_X1f'], 'dev')
    chk_clean = check_bt_clean_p0(ev_dev, data['p2_extra'], 'dev')

    l_rows, _, b_rows, b_res, e_rows, e_res = build_tables(ev_dev, 'dev', data)
    p_l = os.path.join(out, 'dev_layers.csv')
    p_b = os.path.join(out, 'dev_backends.csv')
    p_e = os.path.join(out, 'dev_ensembles.csv')
    fc.write_csv(p_l, LAYER_HDR, l_rows)
    fc.write_csv(p_b, BACKEND_HDR, b_rows)
    fc.write_csv(p_e, ENS_HDR, e_rows)

    sel = select_on_dev(data, b_res, e_res)
    sel.update(
        checks=dict(
            dev_max_abs_vs_ensemble_g8=chk_eg8,
            dev_bt_clean_p0_max_abs=chk_clean,
            **data['checks'],
        ),
        sha256=dict(
            dev_layers_csv=sha256(p_l),
            dev_backends_csv=sha256(p_b),
            dev_ensembles_csv=sha256(p_e),
        ),
        note='Stage A (dev IDs only). Commit selection.json and dev_*.csv cleanly before score.py eval.',
    )
    with open(os.path.join(out, 'selection.json'), 'w') as f:
        json.dump(sel, f, indent=2)
    print(json.dumps({k: sel[k] for k in ('best_layer', 'best_rule', 'best_single', 'best_ens', 'stop')}, indent=2))


def git(*a):
    return subprocess.run(['git', '-C', REPO, *a], capture_output=True, text=True)


def require_committed():
    for rel in GATE_FILES:
        if git('cat-file', '-e', f'HEAD:{rel}').returncode != 0:
            sys.exit(f'REFUSE: {rel} is not committed in HEAD; run `run.sh dev` and commit Stage A first')
        if git('diff', '--quiet', 'HEAD', '--', rel).returncode != 0:
            sys.exit(f'REFUSE: {rel} has unstaged/staged changes vs HEAD')
        if git('status', '--porcelain', '--', rel).stdout.strip():
            sys.exit(f'REFUSE: {rel} is dirty in git status')
    with open(os.path.join(REPO, GATE_FILES[0]), encoding='UTF-8') as f:
        sel = json.load(f)
    for key, rel in (('dev_layers_csv', GATE_FILES[1]),
                     ('dev_backends_csv', GATE_FILES[2]),
                     ('dev_ensembles_csv', GATE_FILES[3])):
        if sha256(os.path.join(REPO, rel)) != sel['sha256'][key]:
            sys.exit(f'REFUSE: {rel} sha256 disagrees with selection.json')
    if sel['stop']:
        sys.exit('REFUSE: Stage A stop rule fired on dev; eval is never scored (README protocol)')
    return sel, git('rev-parse', 'HEAD').stdout.strip()


def stage_eval(out):
    sel, head = require_committed()
    os.makedirs(out, exist_ok=True)
    m = ge.meta()
    all_ids = np.unique(m['te_label'])
    assert len(all_ids) == 41, len(all_ids)

    data = run_all_parts(
        m, all_ids,
        fixed_layers=sel['best_layer'],
        fixed_b9_src=sel['b9_source_rule'],
        fixed_best_rule=sel['best_rule'],
    )

    ev_d, ev_e = ge.evaluator('dev'), ge.evaluator('eval')
    chk_d_eg8 = check_eg8(ev_d, data['gs12'], data['x1f'], data['ens_vecs']['E0_X1f'], 'dev')
    chk_e_eg8 = check_eg8(ev_e, data['gs12'], data['x1f'], data['ens_vecs']['E0_X1f'], 'eval')
    chk_d_clean = check_bt_clean_p0(ev_d, data['p2_extra'], 'dev')
    chk_e_clean = check_bt_clean_p0(ev_e, data['p2_extra'], 'eval')

    dl_rows, _, db_rows, db_res, de_rows, de_res = build_tables(ev_d, 'dev', data)
    for rows_got, rel in ((dl_rows, GATE_FILES[1]), (db_rows, GATE_FILES[2]), (de_rows, GATE_FILES[3])):
        committed = [list(r.values()) for r in read_csv(os.path.join(REPO, rel))]
        assert [[str(x) for x in r] for r in rows_got] == committed, f'ABORT: dev output differs from committed {rel}'

    el_rows, _, eb_rows, eb_res, ee_rows, ee_res = build_tables(ev_e, 'eval', data)
    fc.write_csv(os.path.join(out, 'layers.csv'), LAYER_HDR, dl_rows + el_rows)
    fc.write_csv(os.path.join(out, 'backends.csv'), BACKEND_HDR, db_rows + eb_rows)
    fc.write_csv(os.path.join(out, 'ensembles.csv'), ENS_HDR, de_rows + ee_rows)

    # Descriptive 95%-bank sensitivity check on frozen at (best_layer['frozen'], best_rule['frozen'])
    fr_run = FAMILIES['frozen'][0]
    fr_rows_obj = Rows(fr_run, 'frozen')
    fr_95_vecs, _, _, _ = run_backend_progression(
        fr_run, 'frozen', sel['best_layer']['frozen'], m, all_ids, valid_override=fr_rows_obj.valid_s2040
    )
    fr_rule = sel['best_rule']['frozen']
    frozen_95 = {
        ds: fc.metrics(ev, fr_95_vecs[fr_rule])[0]
        for ds, ev in (('dev', ev_d), ('eval', ev_e))
    }

    # Paired stratified clip bootstrap (2,000 draws, seed 0; pooled + per-ID)
    bs = sel['best_single']
    be = sel['best_ens']['system']
    groups = {
        'bt_arc_zKp': [data['p2_extra'][r]['zKp'] for r in FAMILIES['bt_arc']],
        'best_single': [data['p2_vecs'][(bs['family'], bs['layer'], r)][bs['rule']] for r in FAMILIES[bs['family']]],
        **{name: [data['ens_vecs'][name]] for name in ENS_ALL},
    }
    pairs = list(dict.fromkeys([
        ('best_single', 'bt_arc_zKp'),
        *((e, 'E0_X1f') for e in ENS_CANDS),
        (be, 'GS12f'),
        ('E3_frozen_adabeam', 'GS12f'),
        ('E0_X1f', 'GS12f'),
    ]))
    boot = {
        'dev': paired_boot_full(ev_d, groups, pairs),
        'eval': paired_boot_full(ev_e, groups, pairs),
    }
    with open(os.path.join(out, 'bootstrap.json'), 'w') as f:
        json.dump(dict(
            pairs=boot,
            draws=dict(n_boot=N_BOOT, seed=RNG_SEED),
            selected=dict(best_single=bs, best_ens=be),
        ), f, indent=2)

    # Evaluate pre-registered D1 and D2 on eval
    s_eval = eb_res[(bs['family'], bs['layer'], bs['rule'])][0]
    s_ref_eval = eb_res[('bt_arc', 'L12', 'zKp_ref')][0]
    d1_pool = s_eval['Amean'] - s_ref_eval['Amean']
    d1_pid = s_eval['Amean_perID'] - s_ref_eval['Amean_perID']
    d1_ci_pool = boot['eval']['best_single-bt_arc_zKp']['Amean']
    d1_ci_pid = boot['eval']['best_single-bt_arc_zKp']['Amean_perID']
    D1 = dict(
        best_single=bs,
        eval_Amean=s_eval['Amean'], eval_Amean_perID=s_eval['Amean_perID'],
        ref_eval_Amean=s_ref_eval['Amean'], ref_eval_Amean_perID=s_ref_eval['Amean_perID'],
        delta_eval_Amean=d1_pool, delta_eval_Amean_perID=d1_pid,
        ci_eval_Amean=d1_ci_pool, ci_eval_Amean_perID=d1_ci_pid,
        a_pooled_ge_050=bool(d1_pool >= D1_POOLED),
        b_perid_ge_050=bool(d1_pid >= D1_PERID),
        c_ci_pool_lb_pos=bool(d1_ci_pool[1] > 0),
        passed=bool(d1_pool >= D1_POOLED and d1_pid >= D1_PERID and d1_ci_pool[1] > 0),
    )

    e_eval = ee_res[be][0]
    e_ref_eval = ee_res['E0_X1f'][0]
    e_gs_eval = ee_res['GS12f'][0]
    d2_pool = e_eval['Amean'] - e_ref_eval['Amean']
    d2_pid = e_eval['Amean_perID'] - e_ref_eval['Amean_perID']
    d2_ci_pool = boot['eval'][f'{be}-E0_X1f']['Amean']
    d2_ci_pid = boot['eval'][f'{be}-E0_X1f']['Amean_perID']
    d2_ci_gs = boot['eval'][f'{be}-GS12f']['Amean']
    D2 = dict(
        best_ens=be,
        eval_Amean=e_eval['Amean'], eval_Amean_perID=e_eval['Amean_perID'],
        ref_eval_Amean=e_ref_eval['Amean'], ref_eval_Amean_perID=e_ref_eval['Amean_perID'],
        delta_eval_Amean=d2_pool, delta_eval_Amean_perID=d2_pid,
        ci_eval_Amean=d2_ci_pool, ci_eval_Amean_perID=d2_ci_pid,
        ci_vs_GS12f=d2_ci_gs,
        a_ci_pool_lb_pos=bool(d2_ci_pool[1] > 0),
        b_perid_ge_0=bool(d2_pid >= 0.0),
        c_beats_GS12f=bool(e_eval['Amean'] > e_gs_eval['Amean']),
        passed=bool(d2_ci_pool[1] > 0 and d2_pid >= 0.0 and e_eval['Amean'] > e_gs_eval['Amean']),
    )

    dec = dict(
        committed_selection_at=head,
        best_layer=sel['best_layer'],
        best_rule=sel['best_rule'],
        b9_source_rule=sel['b9_source_rule'],
        D1=D1,
        D2=D2,
        ensembles={
            ds: {name: {k: res[name][0][k] for k in ('Amean', 'Amean_perID')} for name in ENS_ALL}
            for ds, res in (('dev', de_res), ('eval', ee_res))
        },
        frozen_95pct_bank_sensitivity=frozen_95,
        checks=dict(
            dev_max_abs_vs_ensemble_g8=chk_d_eg8,
            eval_max_abs_vs_ensemble_g8=chk_e_eg8,
            dev_bt_clean_p0_max_abs=chk_d_clean,
            eval_bt_clean_p0_max_abs=chk_e_clean,
            **data['checks'],
        ),
    )
    with open(os.path.join(out, 'decisions.json'), 'w') as f:
        json.dump(dec, f, indent=2)
    print(json.dumps(dict(D1=D1, D2=D2), indent=2))


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else ''
    dest = sys.argv[2] if len(sys.argv) > 2 else SCORES
    if stage == 'dev':
        stage_dev(dest)
    elif stage == 'eval':
        stage_eval(dest)
    else:
        sys.exit(__doc__)
