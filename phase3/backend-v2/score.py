#!/usr/bin/env python
"""phase3/backend-v2: Zero-retraining back-end scoring upgrades (Stage A dev -> Stage B eval).

    python phase3/backend-v2/score.py smoke       # verify dumps + math primitives (no dev/eval scoring)
    python phase3/backend-v2/score.py dev  [out]  # Stage A (dev ONLY): dev_*.csv, selection.json
    python phase3/backend-v2/score.py eval [out]  # Stage B (eval ONCE): requires committed selection.json

Strict two-stage dev -> eval commit gate (see README.md and .agents/skills/run-study/SKILL.md).
Run `dev` and `eval` via `phase3/backend-v2/run.sh` (replicated byte-identical across processes).
"""
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
from scipy.stats import norm
from sklearn import metrics as skm
from sklearn.cluster import KMeans
from sklearn.covariance import OAS

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))

# ----------------------------------------------------------------------------- paths & constants
EMB_DIR = os.environ.get(
    'BV2_EMB_DIR',
    '/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb',
)
RAW_NPZ = os.environ.get('BV2_RAW_NPZ', os.path.join(HERE, 'results', 'raw_mel.npz'))
SCORES_DIR = os.path.join(HERE, 'scores')

G_SEEDS = (2060, 2061, 2062, 2063, 2064, 2065, 2066, 2067)
S_SEEDS = (2060, 2061, 2062, 2063)
G_RUNS = [f'SCLTFSTgramMFN_fc_nogain_s{s}' for s in G_SEEDS]
S_RUNS = [f'SCLTFSTgramMFN_fc_spec_s{s}' for s in S_SEEDS]
ALL_RUNS = G_RUNS + S_RUNS
BEATS_RUNS = [f'BEATsASD_bt_arc_s{s}' for s in (2040, 2041, 2042)]

MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
COLS = ('AUC', 'pAUC', 'mAUC', 'Amean', 'AUC_perID', 'pAUC_perID', 'Amean_perID')
SMALL_SHIFTS = (0.0, 0.01, -0.01)
IQR_TO_SIGMA = 1.3489795003921634  # norm.ppf(0.75) - norm.ppf(0.25)

TOL = 5e-4
TIE_TOL = 0.05
PERID_GUARD = -0.05
UNLOCK_SINGLE = 0.10
UNLOCK_ENS = 0.05
UNLOCK_TC = 0.50
N_BOOT = 2000
BOOT_SEED = 0

CAL_AXES = ('CAL1_logce', 'CAL2_robust', 'CAL3_probit')
GEO_AXES = (
    'GEO1_k5',
    'GEO2_ldn_ratio',
    'GEO3_ldn_diff',
    'GEO4_center',
    'GEO5a_maha',
    'GEO5b_white_knn',
    'GEO6_subcluster',
)
ENS_AXES = ('ENS1_gmean', 'ENS2_c1t', 'ENS3_joint_knn')
RAW_PROBES = ('RAW_mel_maha', 'RAW_mel_ms_maha', 'RAW_mel_ldn')
RAW_WEIGHTS = (1.0, 2.0, 4.0)

SINGLE_SIMPLICITY = [
    'C1T',
    'C1T_CAL1_logce',
    'C1T_CAL2_robust',
    'C1T_CAL3_probit',
    'C1T_GEO1_k5',
    'C1T_GEO4_center',
    'C1T_GEO2_ldn_ratio',
    'C1T_GEO3_ldn_diff',
    'C1T_GEO5a_maha',
    'C1T_GEO5b_white_knn',
    'C1T_GEO6_subcluster',
    'COMB_single',
]
ENS_SIMPLICITY = [
    'GS12f',
    'GS12f_CAL1_logce',
    'GS12f_CAL2_robust',
    'GS12f_CAL3_probit',
    'GS12f_GEO1_k5',
    'GS12f_GEO4_center',
    'GS12f_GEO2_ldn_ratio',
    'GS12f_GEO3_ldn_diff',
    'GS12f_GEO5a_maha',
    'GS12f_GEO5b_white_knn',
    'GS12f_GEO6_subcluster',
    'ENS1_gmean',
    'ENS2_c1t',
    'ENS3_joint_knn',
    'ENS_RAW_w1',
    'ENS_RAW_w2',
    'ENS_RAW_w4',
    'COMB_ens',
]

SEL_REL = 'phase3/backend-v2/scores/selection.json'
DEV_FILES = (
    'phase3/backend-v2/scores/dev_candidates.csv',
    'phase3/backend-v2/scores/dev_machines.csv',
    'phase3/backend-v2/scores/dev_single_seeds.csv',
    'phase3/backend-v2/scores/dev_raw.csv',
)


# ----------------------------------------------------------------------------- safe I/O
def _imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def robust_load(path):
    """Evict page cache, verify zip CRC by loading all arrays, retry on smartlab1 RAM flips."""
    for t in range(4):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        try:
            with np.load(path, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        except (zipfile.BadZipFile, ValueError, OSError) as e:
            print(f'reread {path} after {type(e).__name__} (try {t})', file=sys.stderr, flush=True)
    raise IOError(f'{path}: failed 4 CRC-checked reads after page-cache eviction')


def range_check_dump(a, path, keys):
    for k in keys:
        v = a[k]
        assert np.isfinite(v).all(), (path, k, 'non-finite')
        lim = 1e3 if k == 'ce' else 1e4
        mx = float(np.abs(v).max())
        assert mx < lim, (path, k, mx)
        if k == 'ce':
            assert float(v.min()) >= 0.0, (path, k, float(v.min()))


def tail_below_data(path):
    if '/data/' in path:
        return path.split('/data/', 1)[1]
    if path.startswith('data/'):
        return path[len('data/'):]
    raise ValueError(path)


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


def f4(x):
    return f'{float(x):.4f}'


# ----------------------------------------------------------------------------- math primitives
def l2(x):
    x = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(nrm, 1e-12)


def tta_reduce(ce, pre, shifts, keep):
    """Exact replica of synthesis/single-final/score.py::tta_reduce."""
    sh = [round(float(x), 4) for x in shifts]
    cols = [sh.index(round(x, 4)) for x in keep]
    if len(cols) == 1:
        return ce[:, cols[0]].astype(np.float64), pre[:, cols[0]].astype(np.float64)
    # Match single-final exactly: fp32 per-shift norm & mean, then cast downstream to fp64
    p32 = pre[:, cols]
    p32 = p32 / np.linalg.norm(p32, axis=2, keepdims=True)
    return ce[:, cols].mean(1).astype(np.float64), p32.mean(1).astype(np.float64)


def calibrate_1d(x_te, x_ref, cal_mode, is_ce=False):
    """Per-ID calibration in float64. Monotone, continuous, finite."""
    q = np.asarray(x_te, dtype=np.float64)
    r = np.asarray(x_ref, dtype=np.float64)
    if cal_mode == 'CAL0':
        sd = float(r.std())
        assert sd > 0.0, 'zero std in CAL0'
        return (q - float(r.mean())) / sd
    if cal_mode == 'CAL1_logce':
        if is_ce:
            q = np.log(np.maximum(q, 0.0) + 1e-6)
            r = np.log(np.maximum(r, 0.0) + 1e-6)
        sd = float(r.std())
        assert sd > 0.0, 'zero std in CAL1_logce'
        return (q - float(r.mean())) / sd
    if cal_mode == 'CAL2_robust':
        med = float(np.median(r))
        q75, q25 = np.percentile(r, [75.0, 25.0])
        scale = max(float(q75 - q25) / IQR_TO_SIGMA, 1e-6)
        return (q - med) / scale
    if cal_mode == 'CAL3_probit':
        s = np.sort(r)
        n = len(s)
        u, cnt = np.unique(s, return_counts=True)
        c_end = np.cumsum(cnt)
        c_start = c_end - cnt
        # Mid-rank Weibull plotting positions: rank in [1..n], p = rank / (n + 1)
        mid_rank = 0.5 * (c_start + 1.0 + c_end)
        p = mid_rank / (n + 1.0)
        q_knots = norm.ppf(p)
        q75, q25 = np.percentile(s, [75.0, 25.0])
        s_rob = float(q75 - q25) / IQR_TO_SIGMA
        if s_rob < 1e-6:
            s_rob = max(float(s.std()), 1e-6)
        if len(u) == 1:
            return (q - u[0]) / s_rob
        out = np.interp(q, u, q_knots)
        hi = q > u[-1]
        if hi.any():
            out[hi] = q_knots[-1] + (q[hi] - u[-1]) / s_rob
        lo = q < u[0]
        if lo.any():
            out[lo] = q_knots[0] + (q[lo] - u[0]) / s_rob
        return out
    raise ValueError(f'unknown cal_mode: {cal_mode}')


def calibrate_term(raw_bundle, te_label, cal_mode, is_ce=False):
    """Apply calibrate_1d per machine ID c to a RawTerm(te, ref_by_id)."""
    te_raw, ref_by_id = raw_bundle
    out = np.full(len(te_label), np.nan, dtype=np.float64)
    for c in np.unique(te_label):
        m = te_label == c
        out[m] = calibrate_1d(te_raw[m], ref_by_id[int(c)], cal_mode, is_ce=is_ce)
    assert np.isfinite(out).all() and np.abs(out).max() < 1e6, (cal_mode, is_ce, float(np.nanmax(np.abs(out))))
    return out


def _nn1_cos(q, b, loo=False):
    s = q @ b.T
    if loo:
        np.fill_diagonal(s, -np.inf)
    return 1.0 - s.max(axis=1)


def _knn_cos(q, b, k=5, loo=False):
    """Return (mean_d_k, idx_k) using exact k smallest cosine distances."""
    d = 1.0 - (q @ b.T)
    if loo:
        np.fill_diagonal(d, np.inf)
    idx = np.argpartition(d, k, axis=1)[:, :k]
    dk = np.take_along_axis(d, idx, axis=1).mean(axis=1)
    return dk, idx


def _nn1_l2(q, b, loo=False):
    q2 = np.sum(q * q, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True).T
    d2 = q2 + b2 - 2.0 * (q @ b.T)
    np.maximum(d2, 0.0, out=d2)
    if loo:
        np.fill_diagonal(d2, np.inf)
    return np.sqrt(d2.min(axis=1))


def _kmeans_subcluster_cos(u_q, u_b, k=16):
    """Per-ID KMeans(K=16, random_state=0, n_init=10) min cosine distance with exact LOO centroids."""
    km = KMeans(n_clusters=k, random_state=0, n_init=10, algorithm='lloyd')
    labels = km.fit_predict(u_b)
    centers = l2(km.cluster_centers_)
    te_d = 1.0 - (u_q @ centers.T).max(axis=1)

    # Exact LOO bank distances (remove clip i from its assigned cluster centroid)
    nc = len(u_b)
    d = u_b.shape[1]
    sums = np.zeros((k, d), dtype=np.float64)
    counts = np.bincount(labels, minlength=k)
    np.add.at(sums, labels, u_b)
    sim_all = u_b @ centers.T
    diff = sums[labels] - u_b
    nrm = np.linalg.norm(diff, axis=1)
    own_sim = np.where(counts[labels] > 1, np.sum(u_b * diff, axis=1) / np.maximum(nrm, 1e-12), -np.inf)
    sim_all[np.arange(nc), labels] = own_sim
    ref_d = 1.0 - sim_all.max(axis=1)
    return te_d, ref_d


def compute_all_geos(tr_vec, te_vec, tr_label, te_label, bank_mask, geos):
    """Compute raw (te_raw, ref_by_id) for each requested geometry on one feature matrix.

    Input vectors are L2-normalized per clip in float64 before all distance geometries.
    """
    u_tr = l2(tr_vec)
    u_te = l2(te_vec)
    te_ids = np.unique(te_label)
    all_tr_ids = np.unique(tr_label)
    nte = len(te_label)

    # Pre-fit pooled within-class OAS ZCA whitener once if GEO5a or GEO5b requested
    need_zca = ('GEO5a_maha' in geos) or ('GEO5b_white_knn' in geos)
    mu_by_id = {}
    W_zca = None
    if need_zca:
        res_list = []
        for c in all_tr_ids:
            bm = (tr_label == c) & bank_mask
            assert bm.sum() > 10, (c, int(bm.sum()))
            ub = u_tr[bm]
            mu = ub.mean(axis=0)
            mu_by_id[int(c)] = mu
            res_list.append(ub - mu)
        R = np.concatenate(res_list, axis=0)
        oas = OAS(assume_centered=True).fit(R)
        cov = 0.5 * (oas.covariance_ + oas.covariance_.T)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 1e-10)
        W_zca = (evecs / np.sqrt(evals)) @ evecs.T
        del R, res_list

    out = {g: (np.full(nte, np.nan, dtype=np.float64), {}) for g in geos}
    need_k5 = any(g in geos for g in ('GEO1_k5', 'GEO2_ldn_ratio', 'GEO3_ldn_diff'))

    for c in te_ids:
        ci = int(c)
        bm = (tr_label == c) & bank_mask
        qm = te_label == c
        assert bm.sum() > 100, (ci, int(bm.sum()))
        ub, uq = u_tr[bm], u_te[qm]

        if 'GEO0_1nn' in geos:
            out['GEO0_1nn'][0][qm] = _nn1_cos(uq, ub, loo=False)
            out['GEO0_1nn'][1][ci] = _nn1_cos(ub, ub, loo=True)

        if need_k5:
            rho5, b_idx5 = _knn_cos(ub, ub, k=5, loo=True)
            q_d5, q_idx5 = _knn_cos(uq, ub, k=5, loo=False)
            if 'GEO1_k5' in geos:
                out['GEO1_k5'][0][qm] = q_d5
                out['GEO1_k5'][1][ci] = rho5
            if 'GEO2_ldn_ratio' in geos or 'GEO3_ldn_diff' in geos:
                b_nb = rho5[b_idx5].mean(axis=1)
                q_nb = rho5[q_idx5].mean(axis=1)
                if 'GEO2_ldn_ratio' in geos:
                    out['GEO2_ldn_ratio'][0][qm] = q_d5 / np.maximum(q_nb, 1e-8)
                    out['GEO2_ldn_ratio'][1][ci] = rho5 / np.maximum(b_nb, 1e-8)
                if 'GEO3_ldn_diff' in geos:
                    out['GEO3_ldn_diff'][0][qm] = q_d5 - 0.5 * q_nb
                    out['GEO3_ldn_diff'][1][ci] = rho5 - 0.5 * b_nb

        if 'GEO4_center' in geos:
            mu = mu_by_id[ci] if ci in mu_by_id else ub.mean(axis=0)
            bc, qc = l2(ub - mu), l2(uq - mu)
            out['GEO4_center'][0][qm] = _nn1_cos(qc, bc, loo=False)
            out['GEO4_center'][1][ci] = _nn1_cos(bc, bc, loo=True)

        if need_zca:
            mu = mu_by_id[ci]
            wb = (ub - mu) @ W_zca
            wq = (uq - mu) @ W_zca
            if 'GEO5a_maha' in geos:
                nc = len(wb)
                out['GEO5a_maha'][0][qm] = np.linalg.norm(wq, axis=1)
                out['GEO5a_maha'][1][ci] = np.linalg.norm(wb, axis=1) * (nc / (nc - 1.0))
            if 'GEO5b_white_knn' in geos:
                out['GEO5b_white_knn'][0][qm] = _nn1_l2(wq, wb, loo=False)
                out['GEO5b_white_knn'][1][ci] = _nn1_l2(wb, wb, loo=True)

        if 'GEO6_subcluster' in geos:
            te_d, ref_d = _kmeans_subcluster_cos(uq, ub, k=16)
            out['GEO6_subcluster'][0][qm] = te_d
            out['GEO6_subcluster'][1][ci] = ref_d

    return out


def compute_raw_probes(raw_npz, tr_label, te_label, te_idx):
    """Compute Axis D raw-audio probes (bank = all training clips of ID c, LOO)."""
    tr_mm = raw_npz['tr_mel_mean'].astype(np.float64)
    tr_ms = raw_npz['tr_mel_std'].astype(np.float64)
    te_mm = raw_npz['te_mel_mean'][te_idx].astype(np.float64)
    te_ms = raw_npz['te_mel_std'][te_idx].astype(np.float64)
    tr_both = np.concatenate([tr_mm, tr_ms], axis=1)
    te_both = np.concatenate([te_mm, te_ms], axis=1)

    nte = len(te_label)
    bundles = {p: (np.full(nte, np.nan, dtype=np.float64), {}) for p in RAW_PROBES}

    for c in np.unique(te_label):
        ci = int(c)
        bm = tr_label == c
        qm = te_label == c
        assert bm.sum() > 100, (ci, int(bm.sum()))

        # Per-ID OAS Mahalanobis on mel_mean (128-d) and [mel_mean, mel_std] (256-d)
        for name, xtr, xte in (('RAW_mel_maha', tr_mm, te_mm), ('RAW_mel_ms_maha', tr_both, te_both)):
            xb, xq = xtr[bm], xte[qm]
            mu = xb.mean(axis=0)
            rb, rq = xb - mu, xq - mu
            oas = OAS(assume_centered=True).fit(rb)
            cov = 0.5 * (oas.covariance_ + oas.covariance_.T)
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 1e-10)
            W = (evecs / np.sqrt(evals)) @ evecs.T
            wb, wq = rb @ W, rq @ W
            nc = len(wb)
            bundles[name][0][qm] = np.linalg.norm(wq, axis=1)
            bundles[name][1][ci] = np.linalg.norm(wb, axis=1) * (nc / (nc - 1.0))

        # Per-ID centered ratio-LDN (k=5) on mel_mean (128-d)
        xb, xq = tr_mm[bm], te_mm[qm]
        mu = xb.mean(axis=0)
        bc, qc = l2(xb - mu), l2(xq - mu)
        rho5, b_idx5 = _knn_cos(bc, bc, k=5, loo=True)
        q_d5, q_idx5 = _knn_cos(qc, bc, k=5, loo=False)
        bundles['RAW_mel_ldn'][0][qm] = q_d5 / np.maximum(rho5[q_idx5].mean(axis=1), 1e-8)
        bundles['RAW_mel_ldn'][1][ci] = rho5 / np.maximum(rho5[b_idx5].mean(axis=1), 1e-8)

    return bundles


# ----------------------------------------------------------------------------- evaluation & bootstrap
class SplitEvaluator:
    """Computes both pooled-ID (eval.py) and per-ID (DCASE literature) metrics on one split."""

    def __init__(self, meta, ds):
        self.ds = ds
        self.sel = np.where(meta['te_dataset'] == ds)[0]
        self.mach = meta['te_machine'][self.sel]
        self.ids = meta['te_id'][self.sel]
        self.y = meta['te_y'][self.sel]
        self.mach_masks = {m: (self.mach == m) for m in MACH}
        self.id_masks = {
            m: {i: (self.mach == m) & (self.ids == i) for i in sorted(np.unique(self.ids[self.mach == m]))}
            for m in MACH
        }
        self.strata = []
        for m in MACH:
            for i in sorted(self.id_masks[m]):
                for yy in (0, 1):
                    ix = np.where(self.id_masks[m][i] & (self.y == yy))[0]
                    assert len(ix) > 0, (ds, m, i, yy)
                    self.strata.append(ix)

    def resample(self, rng):
        return np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in self.strata])

    def evaluate(self, score_split, idx=None):
        """score_split: (len(self.sel),) aligned to self.sel. Returns (overall_dict, per_machine_dict)."""
        s = score_split if idx is None else score_split[idx]
        y = self.y if idx is None else self.y[idx]
        mach = self.mach if idx is None else self.mach[idx]
        ids = self.ids if idx is None else self.ids[idx]
        assert np.isfinite(s).all(), f'non-finite scores in {self.ds}'

        per = {}
        for m in MACH:
            mm = self.mach_masks[m] if idx is None else (mach == m)
            ym, sm, im = y[mm], s[mm], ids[mm]
            a_pool = 100.0 * skm.roc_auc_score(ym, sm)
            p_pool = 100.0 * skm.roc_auc_score(ym, sm, max_fpr=0.1)
            uniq_ids = sorted(self.id_masks[m]) if idx is None else sorted(np.unique(im))
            id_aucs = [100.0 * skm.roc_auc_score(ym[im == i], sm[im == i]) for i in uniq_ids]
            id_paucs = [100.0 * skm.roc_auc_score(ym[im == i], sm[im == i], max_fpr=0.1) for i in uniq_ids]
            a_pid = float(np.mean(id_aucs))
            p_pid = float(np.mean(id_paucs))
            per[m] = dict(
                AUC=a_pool,
                pAUC=p_pool,
                mAUC=float(min(id_aucs)),
                Amean=0.5 * (a_pool + p_pool),
                AUC_perID=a_pid,
                pAUC_perID=p_pid,
                Amean_perID=0.5 * (a_pid + p_pid),
            )
        overall = {k: float(np.mean([per[m][k] for m in MACH])) for k in COLS}
        return overall, per


def mean_metrics(list_of_res):
    """Mean over seeds of (overall, per) pairs."""
    ov = {k: float(np.mean([r[0][k] for r in list_of_res])) for k in COLS}
    per = {m: {k: float(np.mean([r[1][m][k] for r in list_of_res])) for k in COLS} for m in MACH}
    return ov, per


def paired_bootstrap_ens(ev, vec_a, vec_b, n_boot=N_BOOT, seed=BOOT_SEED, extra_machines=()):
    """Paired stratified clip-bootstrap of (vec_a - vec_b) for ensembles (pooled + per-ID)."""
    rng = np.random.default_rng(seed)
    pt_a, per_a = ev.evaluate(vec_a)
    pt_b, per_b = ev.evaluate(vec_b)
    keys = ('AUC', 'pAUC', 'mAUC', 'Amean', 'AUC_perID', 'pAUC_perID', 'Amean_perID')
    draws = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    mdraws = {m: np.empty(n_boot, dtype=np.float64) for m in extra_machines}
    for b in range(n_boot):
        idx = ev.resample(rng)
        ra, pa = ev.evaluate(vec_a, idx)
        rb, pb = ev.evaluate(vec_b, idx)
        for k in keys:
            draws[k][b] = ra[k] - rb[k]
        for m in extra_machines:
            mdraws[m][b] = pa[m]['Amean'] - pb[m]['Amean']
    out = {}
    for k in keys:
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out[k] = [float(pt_a[k] - pt_b[k]), float(lo), float(hi)]
    for m in extra_machines:
        lo, hi = np.percentile(mdraws[m], [2.5, 97.5])
        out[f'{m}_Amean'] = [float(per_a[m]['Amean'] - per_b[m]['Amean']), float(lo), float(hi)]
    return out


def paired_bootstrap_single(ev, list_a, list_b, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired stratified clip-bootstrap of 8-seed mean(a_s - b_s) (pooled + per-ID)."""
    assert len(list_a) == len(list_b)
    rng = np.random.default_rng(seed)
    pts_a = [ev.evaluate(v)[0] for v in list_a]
    pts_b = [ev.evaluate(v)[0] for v in list_b]
    keys = ('AUC', 'pAUC', 'mAUC', 'Amean', 'AUC_perID', 'pAUC_perID', 'Amean_perID')
    draws = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    for b in range(n_boot):
        idx = ev.resample(rng)
        da = {k: [] for k in keys}
        for va, vb in zip(list_a, list_b):
            ra, _ = ev.evaluate(va, idx)
            rb, _ = ev.evaluate(vb, idx)
            for k in keys:
                da[k].append(ra[k] - rb[k])
        for k in keys:
            draws[k][b] = float(np.mean(da[k]))
    out = {}
    for k in keys:
        pt = float(np.mean([a[k] - b[k] for a, b in zip(pts_a, pts_b)]))
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out[k] = [pt, float(lo), float(hi)]
    return out


# ----------------------------------------------------------------------------- dump loading & extraction
def load_meta():
    m = robust_load(os.path.join(EMB_DIR, 'meta.npz'))
    return m


def load_member_splits(run, splits, meta):
    """Load train + requested test splits ('dev', or 'dev'+'eval') for one network, range-checked."""
    tr_path = os.path.join(EMB_DIR, 'train', f'{run}.npz')
    tr = robust_load(tr_path)
    range_check_dump(tr, tr_path, ('ce', 'pre', 'gmean'))
    assert np.array_equal(tr['idx'], np.arange(len(meta['tr_label']))), (run, 'train idx mismatch')
    assert [round(float(x), 4) for x in tr['shifts']] == [0.0, 0.01, -0.01], (run, tr['shifts'])

    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
    # Map global test index -> local position in te_indices
    pos = np.full(len(meta['te_label']), -1, dtype=np.int64)
    pos[te_indices] = np.arange(len(te_indices))

    nte = len(te_indices)
    K = len(tr['shifts'])
    te = {
        'ce': np.full((nte, K), np.nan, dtype=np.float32),
        'pre': np.full((nte, K, tr['pre'].shape[-1]), np.nan, dtype=np.float32),
        'gmean': np.full((nte, tr['gmean'].shape[-1]), np.nan, dtype=np.float32),
        'shifts': tr['shifts'],
    }
    filled = np.zeros(nte, dtype=bool)
    for ds in splits:
        p = os.path.join(EMB_DIR, ds, f'{run}.npz')
        d = robust_load(p)
        range_check_dump(d, p, ('ce', 'pre', 'gmean'))
        assert np.array_equal(d['shifts'], tr['shifts']), (run, ds)
        loc = pos[d['idx']]
        assert (loc >= 0).all() and not filled[loc].any(), (run, ds)
        for k in ('ce', 'pre', 'gmean'):
            te[k][loc] = d[k]
        filled[loc] = True
    assert filled.all(), (run, int((~filled).sum()))
    return tr, te, te_indices


def load_raw_mel(meta):
    assert os.path.exists(RAW_NPZ), f'missing {RAW_NPZ}; run `bash phase3/backend-v2/run.sh raw` first'
    raw = robust_load(RAW_NPZ)
    for k in ('tr_mel_mean', 'tr_mel_std', 'te_mel_mean', 'te_mel_std'):
        v = raw[k]
        assert np.isfinite(v).all() and np.abs(v).max() <= 200.0, (RAW_NPZ, k)
    assert [tail_below_data(p) for p in meta['tr_paths']] == list(raw['tr_tails']), 'raw_mel tr_tails mismatch'
    assert [tail_below_data(p) for p in meta['te_paths']] == list(raw['te_tails']), 'raw_mel te_tails mismatch'
    return raw


def precompute_raw_terms(meta, splits):
    """Load each of the 12 networks once, compute all raw terms (CE + all distance geometries).

    Returns:
      terms[run] = {
          'R0_s0': (te_ce0, ref_by_id),
          'R0_tta': (te_ceT, ref_by_id),
          'K_s0': {geo: (te_d, ref_by_id)},
          'K_tta': {geo: (te_d, ref_by_id)},     # G_RUNS only (plus GEO0_1nn for S_RUNS for ENS2_c1t)
          'Gmean': {geo: (te_d, ref_by_id)},     # G_RUNS all geos; S_RUNS GEO0_1nn (plus extra if needed)
      }
      joint_pre = (tr_joint, te_joint)           # concatenated L2-normalized shift-0 pre across all 12 nets
      te_indices, te_label, split_slices
    """
    tr_label = meta['tr_label']
    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
    te_label = meta['te_label'][te_indices]
    split_slices = {}
    off = 0
    for ds in splits:
        n = int((meta['te_dataset'] == ds).sum())
        split_slices[ds] = slice(off, off + n)
        off += n

    all_geos = ('GEO0_1nn',) + GEO_AXES
    terms = {}
    tr_joint_parts, te_joint_parts = [], []

    for run in ALL_RUNS:
        is_g = run in G_RUNS
        print(f'  loading & computing raw terms: {run} ({"G" if is_g else "S"})', flush=True)
        tr, te, idx_chk = load_member_splits(run, splits, meta)
        assert np.array_equal(idx_chk, te_indices)
        bank_mask = ~tr['valid'].astype(bool)

        # Shift-0 CE & pre
        tr_ce0, tr_pre0 = tta_reduce(tr['ce'], tr['pre'], tr['shifts'], (0.0,))
        te_ce0, te_pre0 = tta_reduce(te['ce'], te['pre'], te['shifts'], (0.0,))
        # TTA (3-shift) CE & pre
        tr_ceT, tr_preT = tta_reduce(tr['ce'], tr['pre'], tr['shifts'], SMALL_SHIFTS)
        te_ceT, te_preT = tta_reduce(te['ce'], te['pre'], te['shifts'], SMALL_SHIFTS)

        # Store L2-normalized shift-0 pre for ENS3_joint_knn (fp32 to save RAM; cast to fp64 in geo)
        tr_joint_parts.append(l2(tr_pre0).astype(np.float32))
        te_joint_parts.append(l2(te_pre0).astype(np.float32))

        r0_s0_ref, r0_tta_ref = {}, {}
        for c in np.unique(te_label):
            ci = int(c)
            bm = (tr_label == c) & bank_mask
            r0_s0_ref[ci] = tr_ce0[bm]
            r0_tta_ref[ci] = tr_ceT[bm]

        # Shift-0 K: all geometries (needed for GS12f + Axis B ensemble candidates)
        k_s0 = compute_all_geos(tr_pre0, te_pre0, tr_label, te_label, bank_mask, all_geos)

        # TTA K and Gmean:
        # - G_RUNS need all geometries (for C1T Axis B + COMB_single + COMB_ens)
        # - S_RUNS need GEO0_1nn for ENS1_gmean / ENS2_c1t, and might need winning Axis B geo in COMB_ens;
        #   computing all_geos for S_RUNS too only adds ~25s and guarantees COMB_ens needs zero reload!
        k_tta = compute_all_geos(tr_preT, te_preT, tr_label, te_label, bank_mask, all_geos)
        gmean_geos = compute_all_geos(
            tr['gmean'].astype(np.float64),
            te['gmean'].astype(np.float64),
            tr_label,
            te_label,
            bank_mask,
            all_geos,
        )

        terms[run] = dict(
            R0_s0=(te_ce0, r0_s0_ref),
            R0_tta=(te_ceT, r0_tta_ref),
            K_s0=k_s0,
            K_tta=k_tta,
            Gmean=gmean_geos,
        )
        del tr, te

    tr_joint = np.concatenate(tr_joint_parts, axis=1)
    te_joint = np.concatenate(te_joint_parts, axis=1)
    del tr_joint_parts, te_joint_parts
    return terms, (tr_joint, te_joint), te_indices, te_label, split_slices


# ----------------------------------------------------------------------------- score vector builders
def build_single_vec(member_terms, te_label, cal_mode='CAL0', geo_mode='GEO0_1nn'):
    z_r0 = calibrate_term(member_terms['R0_tta'], te_label, cal_mode, is_ce=True)
    z_k = calibrate_term(member_terms['K_tta'][geo_mode], te_label, cal_mode, is_ce=False)
    z_g = calibrate_term(member_terms['Gmean'][geo_mode], te_label, cal_mode, is_ce=False)
    return z_r0 + z_k + z_g


def build_ens_vec(
    terms,
    joint_geos,
    raw_bundles,
    tr_label,
    te_label,
    joint_vecs,
    cal_mode='CAL0',
    geo_mode='GEO0_1nn',
    ens_mode='GS12f',
    raw_probe=None,
    raw_w=0.0,
):
    """Build any ensemble score vector cleanly (supports GS12f, Axes A/B/C/D, and COMB_ens).

    Returns (score_vec, n_fs_terms).
    """
    s = np.zeros(len(te_label), dtype=np.float64)
    if ens_mode == 'GS12f':
        for r in ALL_RUNS:
            t = terms[r]
            s += calibrate_term(t['R0_s0'], te_label, cal_mode, is_ce=True)
            s += calibrate_term(t['K_s0'][geo_mode], te_label, cal_mode, is_ce=False)
        n_terms = 24.0
    elif ens_mode == 'ENS1_gmean':
        for r in ALL_RUNS:
            t = terms[r]
            s += calibrate_term(t['R0_s0'], te_label, cal_mode, is_ce=True)
            s += calibrate_term(t['K_s0'][geo_mode], te_label, cal_mode, is_ce=False)
            s += calibrate_term(t['Gmean'][geo_mode], te_label, cal_mode, is_ce=False)
        n_terms = 36.0
    elif ens_mode == 'ENS2_c1t':
        for r in ALL_RUNS:
            t = terms[r]
            s += calibrate_term(t['R0_tta'], te_label, cal_mode, is_ce=True)
            s += calibrate_term(t['K_tta'][geo_mode], te_label, cal_mode, is_ce=False)
            s += calibrate_term(t['Gmean'][geo_mode], te_label, cal_mode, is_ce=False)
        n_terms = 36.0
    elif ens_mode == 'ENS3_joint_knn':
        for r in ALL_RUNS:
            s += calibrate_term(terms[r]['R0_s0'], te_label, cal_mode, is_ce=True)
        if geo_mode not in joint_geos:
            all_true = np.ones(len(tr_label), dtype=bool)
            joint_geos[geo_mode] = compute_all_geos(
                joint_vecs[0], joint_vecs[1], tr_label, te_label, all_true, (geo_mode,)
            )[geo_mode]
        s += 12.0 * calibrate_term(joint_geos[geo_mode], te_label, cal_mode, is_ce=False)
        n_terms = 24.0
    else:
        raise ValueError(f'unknown ens_mode: {ens_mode}')

    if raw_probe is not None and raw_w > 0.0:
        s = s + float(raw_w) * calibrate_term(raw_bundles[raw_probe], te_label, cal_mode, is_ce=False)
        n_terms += float(raw_w)
    return s, n_terms


# ----------------------------------------------------------------------------- incumbent checks
def check_incumbents(ev_single_c1t, ev_gs12f, ds):
    """Assert exact reproduction (< 5e-4 Amean) against committed Phase-2 scores."""
    ref_single = {}
    for rel in ('synthesis/fresh-confirm/scores/single.csv', 'synthesis/ensemble-g8/scores/single.csv'):
        for row in read_csv(os.path.join(REPO, rel)):
            if row['run'] in G_RUNS and row['dataset'] == ds and row['rule'] == 'C1T':
                ref_single[row['run']] = (float(row['Amean']), float(row['Amean_perID']))
    assert len(ref_single) == len(G_RUNS), (ds, len(ref_single))

    worst_single = 0.0
    for r, (ov, _) in zip(G_RUNS, ev_single_c1t):
        wa, wp = ref_single[r]
        da, dp = abs(ov['Amean'] - wa), abs(ov['Amean_perID'] - wp)
        worst_single = max(worst_single, da, dp)

    ref_gs = None
    for row in read_csv(os.path.join(REPO, 'synthesis/ensemble-g8/scores/ensembles.csv')):
        if row['system'] == 'GS12f' and row['dataset'] == ds and row['machine'] == 'all':
            ref_gs = (float(row['Amean']), float(row['Amean_perID']))
            break
    assert ref_gs is not None
    d_gs = max(abs(ev_gs12f[0]['Amean'] - ref_gs[0]), abs(ev_gs12f[0]['Amean_perID'] - ref_gs[1]))
    print(
        f'incumbent check ({ds}): C1T max|diff|={worst_single:.2e} (<{TOL}), '
        f'GS12f max|diff|={d_gs:.2e} (<{TOL}) '
        f'[GS12f={ev_gs12f[0]["Amean"]:.4f} vs {ref_gs[0]:.4f}]',
        flush=True,
    )
    assert worst_single < TOL and d_gs < TOL, (ds, worst_single, d_gs)
    return dict(c1t_max_abs_diff=float(worst_single), gs12f_max_abs_diff=float(d_gs))


# ----------------------------------------------------------------------------- selection logic
def pick_best(scores_dict, base_name, simplicity_order):
    """Apply pre-registered per-ID guard (>= -0.05) + dev pooled Amean max + 0.05 tie-breaker."""
    base_pid = scores_dict[base_name][0]['Amean_perID']
    eligible = [
        c for c in simplicity_order
        if c in scores_dict and (scores_dict[c][0]['Amean_perID'] - base_pid >= PERID_GUARD - 1e-12)
    ]
    assert base_name in eligible
    best_val = max(scores_dict[c][0]['Amean'] for c in eligible)
    # Within TIE_TOL of best_val -> pick earliest in simplicity_order
    chosen = next(c for c in eligible if best_val - scores_dict[c][0]['Amean'] <= TIE_TOL + 1e-12)
    return chosen, eligible


def evaluate_all_candidates(meta, terms, joint_vecs, raw_bundles, te_label, split_slices, ds, fixed_specs=None):
    """Compute all single, raw, and ensemble candidates on split `ds`.

    If `fixed_specs` is None (Stage A dev), selects best_raw, COMB_single, and COMB_ens on dev.
    If `fixed_specs` is provided (Stage B eval), uses the frozen dev specs without re-selecting.
    """
    ev = SplitEvaluator(meta, ds)
    sl = split_slices[ds]
    tr_label = meta['tr_label']
    joint_geos = {}

    # ---- Axis D standalone raw probes
    raw_vecs = {p: calibrate_term(raw_bundles[p], te_label, 'CAL0', is_ce=False) for p in RAW_PROBES}
    raw_res = {p: ev.evaluate(raw_vecs[p][sl]) for p in RAW_PROBES}
    if fixed_specs is None:
        best_tc = max(raw_res[p][1]['ToyConveyor']['Amean'] for p in RAW_PROBES)
        best_raw = next(p for p in RAW_PROBES if best_tc - raw_res[p][1]['ToyConveyor']['Amean'] <= TIE_TOL + 1e-12)
    else:
        best_raw = fixed_specs['best_raw']

    # ---- Single-network candidates (8 fc_nogain seeds)
    single_specs = {'C1T': ('CAL0', 'GEO0_1nn', 'incumbent')}
    for c in CAL_AXES:
        single_specs[f'C1T_{c}'] = (c, 'GEO0_1nn', 'AxisA')
    for g in GEO_AXES:
        single_specs[f'C1T_{g}'] = ('CAL0', g, 'AxisB')

    single_vecs = {}
    single_seed_res = {}
    single_res = {}
    for name, (cm, gm, _ax) in single_specs.items():
        vecs = [build_single_vec(terms[r], te_label, cm, gm) for r in G_RUNS]
        sres = [ev.evaluate(v[sl]) for v in vecs]
        single_vecs[name] = vecs
        single_seed_res[name] = sres
        single_res[name] = mean_metrics(sres)

    # Construct COMB_single
    if fixed_specs is None:
        base_ov = single_res['C1T'][0]
        pass_A = [
            c for c in CAL_AXES
            if (single_res[f'C1T_{c}'][0]['Amean'] - base_ov['Amean'] > 0.0)
            and (single_res[f'C1T_{c}'][0]['Amean_perID'] - base_ov['Amean_perID'] >= PERID_GUARD - 1e-12)
        ]
        pass_B = [
            g for g in GEO_AXES
            if (single_res[f'C1T_{g}'][0]['Amean'] - base_ov['Amean'] > 0.0)
            and (single_res[f'C1T_{g}'][0]['Amean_perID'] - base_ov['Amean_perID'] >= PERID_GUARD - 1e-12)
        ]
        best_A = max(pass_A, key=lambda c: single_res[f'C1T_{c}'][0]['Amean']) if pass_A else None
        best_B = max(pass_B, key=lambda g: single_res[f'C1T_{g}'][0]['Amean']) if pass_B else None
        comb_single_spec = dict(cal=best_A, geo=best_B, distinct=bool(best_A and best_B))
    else:
        comb_single_spec = fixed_specs['comb_single_spec']

    if comb_single_spec['distinct']:
        cm, gm = comb_single_spec['cal'], comb_single_spec['geo']
        single_specs['COMB_single'] = (cm, gm, 'Combined')
        vecs = [build_single_vec(terms[r], te_label, cm, gm) for r in G_RUNS]
        sres = [ev.evaluate(v[sl]) for v in vecs]
        single_vecs['COMB_single'] = vecs
        single_seed_res['COMB_single'] = sres
        single_res['COMB_single'] = mean_metrics(sres)

    # ---- Ensemble candidates (12 networks)
    # spec = (cal_mode, geo_mode, ens_mode, raw_probe, raw_w, axis_label)
    ens_specs = {'GS12f': ('CAL0', 'GEO0_1nn', 'GS12f', None, 0.0, 'incumbent')}
    for c in CAL_AXES:
        ens_specs[f'GS12f_{c}'] = (c, 'GEO0_1nn', 'GS12f', None, 0.0, 'AxisA')
    for g in GEO_AXES:
        ens_specs[f'GS12f_{g}'] = ('CAL0', g, 'GS12f', None, 0.0, 'AxisB')
    for e in ENS_AXES:
        ens_specs[e] = ('CAL0', 'GEO0_1nn', e, None, 0.0, 'AxisC')
    for w in RAW_WEIGHTS:
        ens_specs[f'ENS_RAW_w{int(w)}'] = ('CAL0', 'GEO0_1nn', 'GS12f', best_raw, w, 'AxisD')

    ens_vecs = {}
    ens_nterms = {}
    ens_res = {}
    for name, (cm, gm, em, rp, rw, _ax) in ens_specs.items():
        v, nt = build_ens_vec(terms, joint_geos, raw_bundles, tr_label, te_label, joint_vecs, cm, gm, em, rp, rw)
        ens_vecs[name] = v
        ens_nterms[name] = nt
        ens_res[name] = ev.evaluate(v[sl])

    # Construct COMB_ens
    if fixed_specs is None:
        ebase = ens_res['GS12f'][0]
        def _best_pass(names):
            ok = [
                n for n in names
                if (ens_res[n][0]['Amean'] - ebase['Amean'] > 0.0)
                and (ens_res[n][0]['Amean_perID'] - ebase['Amean_perID'] >= PERID_GUARD - 1e-12)
            ]
            return max(ok, key=lambda n: ens_res[n][0]['Amean']) if ok else None

        pA = _best_pass([f'GS12f_{c}' for c in CAL_AXES])
        pB = _best_pass([f'GS12f_{g}' for g in GEO_AXES])
        pC = _best_pass(list(ENS_AXES))
        pD = _best_pass([f'ENS_RAW_w{int(w)}' for w in RAW_WEIGHTS])
        n_pass = sum(x is not None for x in (pA, pB, pC, pD))
        comb_ens_spec = dict(
            cal=pA.split('GS12f_', 1)[1] if pA else 'CAL0',
            geo=pB.split('GS12f_', 1)[1] if pB else 'GEO0_1nn',
            ens=pC if pC else 'GS12f',
            raw_probe=best_raw if pD else None,
            raw_w=float(pD.split('_w', 1)[1]) if pD else 0.0,
            axes_passed=[k for k, v in (('A', pA), ('B', pB), ('C', pC), ('D', pD)) if v is not None],
            distinct=bool(n_pass >= 2),
        )
    else:
        comb_ens_spec = fixed_specs['comb_ens_spec']

    if comb_ens_spec['distinct']:
        ens_specs['COMB_ens'] = (
            comb_ens_spec['cal'],
            comb_ens_spec['geo'],
            comb_ens_spec['ens'],
            comb_ens_spec['raw_probe'],
            comb_ens_spec['raw_w'],
            'Combined',
        )
        v, nt = build_ens_vec(
            terms, joint_geos, raw_bundles, tr_label, te_label, joint_vecs,
            comb_ens_spec['cal'], comb_ens_spec['geo'], comb_ens_spec['ens'],
            comb_ens_spec['raw_probe'], comb_ens_spec['raw_w'],
        )
        ens_vecs['COMB_ens'] = v
        ens_nterms['COMB_ens'] = nt
        ens_res['COMB_ens'] = ev.evaluate(v[sl])

    return dict(
        ev=ev,
        sl=sl,
        best_raw=best_raw,
        raw_vecs=raw_vecs,
        raw_res=raw_res,
        single_specs=single_specs,
        single_vecs=single_vecs,
        single_seed_res=single_seed_res,
        single_res=single_res,
        comb_single_spec=comb_single_spec,
        ens_specs=ens_specs,
        ens_vecs=ens_vecs,
        ens_nterms=ens_nterms,
        ens_res=ens_res,
        comb_ens_spec=comb_ens_spec,
    )


def format_tables(pack, ds):
    """Produce deterministic CSV rows for candidates, machines, single seeds, and raw probes."""
    cand_rows, mach_rows, seed_rows, raw_rows = [], [], [], []
    base_s = pack['single_res']['C1T'][0]
    for name in SINGLE_SIMPLICITY:
        if name not in pack['single_res']:
            continue
        ov, per = pack['single_res'][name]
        axis = pack['single_specs'][name][2]
        da = ov['Amean'] - base_s['Amean']
        dp = ov['Amean_perID'] - base_s['Amean_perID']
        ok = dp >= PERID_GUARD - 1e-12
        cand_rows.append(
            ['single', name, axis, ds] + [f4(ov[k]) for k in COLS] + [f4(da), f4(dp), str(bool(ok))]
        )
        for m in MACH:
            mach_rows.append(['single', name, ds, m] + [f4(per[m][k]) for k in COLS])
        for r, (sov, _) in zip(G_RUNS, pack['single_seed_res'][name]):
            seed_rows.append([r, name, ds] + [f4(sov[k]) for k in COLS])

    base_e = pack['ens_res']['GS12f'][0]
    for name in ENS_SIMPLICITY:
        if name not in pack['ens_res']:
            continue
        ov, per = pack['ens_res'][name]
        axis = pack['ens_specs'][name][5]
        da = ov['Amean'] - base_e['Amean']
        dp = ov['Amean_perID'] - base_e['Amean_perID']
        ok = dp >= PERID_GUARD - 1e-12
        cand_rows.append(
            ['ensemble', name, axis, ds] + [f4(ov[k]) for k in COLS] + [f4(da), f4(dp), str(bool(ok))]
        )
        for m in MACH:
            mach_rows.append(['ensemble', name, ds, m] + [f4(per[m][k]) for k in COLS])

    for p in RAW_PROBES:
        ov, per = pack['raw_res'][p]
        raw_rows.append([p, ds, 'all'] + [f4(ov[k]) for k in COLS])
        for m in MACH:
            raw_rows.append([p, ds, m] + [f4(per[m][k]) for k in COLS])

    return cand_rows, mach_rows, seed_rows, raw_rows


CAND_HDR = ['track', 'candidate', 'axis', 'dataset', *COLS, 'd_Amean', 'd_Amean_perID', 'per_id_guard_ok']
MACH_HDR = ['track', 'candidate', 'dataset', 'machine', *COLS]
SEED_HDR = ['run', 'candidate', 'dataset', *COLS]
RAW_HDR = ['probe', 'dataset', 'machine', *COLS]


# ----------------------------------------------------------------------------- Stage A: dev
def stage_dev(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    meta = load_meta()
    raw_npz = load_raw_mel(meta)
    splits = ('dev',)  # DEV ONLY: eval is never loaded or scored in Stage A
    terms, joint_vecs, te_indices, te_label, split_slices = precompute_raw_terms(meta, splits)
    raw_bundles = compute_raw_probes(raw_npz, meta['tr_label'], te_label, te_indices)

    pack = evaluate_all_candidates(meta, terms, joint_vecs, raw_bundles, te_label, split_slices, 'dev')
    chk = check_incumbents(pack['single_seed_res']['C1T'], pack['ens_res']['GS12f'], 'dev')

    best_single, elig_single = pick_best(pack['single_res'], 'C1T', SINGLE_SIMPLICITY)
    best_ens, elig_ens = pick_best(pack['ens_res'], 'GS12f', ENS_SIMPLICITY)

    # Best ENS_RAW_w* on ToyConveyor with overall dev Amean >= -0.05
    gs_ov, gs_per = pack['ens_res']['GS12f']
    raw_ens_names = [f'ENS_RAW_w{int(w)}' for w in RAW_WEIGHTS]
    raw_ens_ok = [
        n for n in raw_ens_names
        if pack['ens_res'][n][0]['Amean'] - gs_ov['Amean'] >= PERID_GUARD - 1e-12
    ]
    if raw_ens_ok:
        best_ens_raw = max(raw_ens_ok, key=lambda n: pack['ens_res'][n][1]['ToyConveyor']['Amean'])
        d_tc = pack['ens_res'][best_ens_raw][1]['ToyConveyor']['Amean'] - gs_per['ToyConveyor']['Amean']
    else:
        best_ens_raw = raw_ens_names[0]
        d_tc = pack['ens_res'][best_ens_raw][1]['ToyConveyor']['Amean'] - gs_per['ToyConveyor']['Amean']

    c1t_ov = pack['single_res']['C1T'][0]
    d_single = pack['single_res'][best_single][0]['Amean'] - c1t_ov['Amean']
    d_ens = pack['ens_res'][best_ens][0]['Amean'] - gs_ov['Amean']

    unlock_single = bool(best_single != 'C1T' and d_single >= UNLOCK_SINGLE)
    unlock_ens = bool(best_ens != 'GS12f' and d_ens >= UNLOCK_ENS)
    unlock_tc = bool((best_ens_raw in raw_ens_ok) and d_tc >= UNLOCK_TC)
    stop = not (unlock_single or unlock_ens or unlock_tc)

    cand_rows, mach_rows, seed_rows, raw_rows = format_tables(pack, 'dev')
    p_cand = os.path.join(out_dir, 'dev_candidates.csv')
    p_mach = os.path.join(out_dir, 'dev_machines.csv')
    p_seed = os.path.join(out_dir, 'dev_single_seeds.csv')
    p_raw = os.path.join(out_dir, 'dev_raw.csv')
    write_csv(p_cand, CAND_HDR, cand_rows)
    write_csv(p_mach, MACH_HDR, mach_rows)
    write_csv(p_seed, SEED_HDR, seed_rows)
    write_csv(p_raw, RAW_HDR, raw_rows)

    sel = dict(
        stage='dev',
        best_raw=pack['best_raw'],
        comb_single_spec=pack['comb_single_spec'],
        comb_ens_spec=pack['comb_ens_spec'],
        best_single=best_single,
        best_single_dev_Amean=pack['single_res'][best_single][0]['Amean'],
        best_single_dev_dAmean=float(d_single),
        best_single_dev_dAmean_perID=float(
            pack['single_res'][best_single][0]['Amean_perID'] - c1t_ov['Amean_perID']
        ),
        best_ens=best_ens,
        best_ens_dev_Amean=pack['ens_res'][best_ens][0]['Amean'],
        best_ens_dev_dAmean=float(d_ens),
        best_ens_dev_dAmean_perID=float(
            pack['ens_res'][best_ens][0]['Amean_perID'] - gs_ov['Amean_perID']
        ),
        best_ens_raw=best_ens_raw,
        best_ens_raw_dev_tc_dAmean=float(d_tc),
        best_ens_raw_dev_overall_dAmean=float(pack['ens_res'][best_ens_raw][0]['Amean'] - gs_ov['Amean']),
        unlock=dict(single=unlock_single, ens=unlock_ens, tc_raw=unlock_tc),
        stop=bool(stop),
        eligible_single=elig_single,
        eligible_ens=elig_ens,
        incumbent_checks=chk,
        sha256={
            'dev_candidates.csv': sha256(p_cand),
            'dev_machines.csv': sha256(p_mach),
            'dev_single_seeds.csv': sha256(p_seed),
            'dev_raw.csv': sha256(p_raw),
        },
        note='Computed on dev only. Commit selection.json and dev_*.csv cleanly before `score.py eval`.',
    )
    with open(os.path.join(out_dir, 'selection.json'), 'w', encoding='UTF-8') as f:
        json.dump(sel, f, indent=2, sort_keys=True)

    print('\n=== STAGE A (DEV) SUMMARY ===')
    print(f'C1T dev:   {c1t_ov["Amean"]:.4f} (perID {c1t_ov["Amean_perID"]:.4f})')
    print(f'best_single = {best_single} (Δ={d_single:+.4f}, Δ_perID={sel["best_single_dev_dAmean_perID"]:+.4f})')
    print(f'GS12f dev: {gs_ov["Amean"]:.4f} (perID {gs_ov["Amean_perID"]:.4f})')
    print(f'best_ens    = {best_ens} (Δ={d_ens:+.4f}, Δ_perID={sel["best_ens_dev_dAmean_perID"]:+.4f})')
    print(f'best_raw    = {pack["best_raw"]} -> {best_ens_raw} (TC Δ={d_tc:+.4f})')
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


def beats_zkp_vectors(meta, te_indices):
    """Load the 3 BEATs dumps and compute zK' on te_indices for descriptive D3 (external track)."""
    ge = _imp('ge_score_bv2', os.path.join(REPO, 'synthesis', 'grand-ensemble', 'score.py'))
    te_label = meta['te_label'][te_indices]
    tr_label = meta['tr_label']
    sum_b = np.zeros(len(te_indices), dtype=np.float64)
    for r in BEATS_RUNS:
        p = ge.dump_path(r)
        a = robust_load(p)
        range_check_dump({'pre': a['tr_pre']}, p, ('pre',))
        range_check_dump({'pre': a['te_pre']}, p, ('pre',))
        bank_mask = ~a['valid'].astype(bool)
        g = compute_all_geos(
            a['tr_pre'].astype(np.float64),
            a['te_pre'][te_indices].astype(np.float64),
            tr_label,
            te_label,
            bank_mask,
            ('GEO0_1nn',),
        )['GEO0_1nn']
        sum_b += calibrate_term(g, te_label, 'CAL0', is_ce=False)
    return sum_b


def stage_eval(out_dir):
    sel, head = require_committed()
    os.makedirs(out_dir, exist_ok=True)
    meta = load_meta()
    raw_npz = load_raw_mel(meta)
    splits = ('dev', 'eval')
    terms, joint_vecs, te_indices, te_label, split_slices = precompute_raw_terms(meta, splits)
    raw_bundles = compute_raw_probes(raw_npz, meta['tr_label'], te_label, te_indices)

    fixed_specs = dict(
        best_raw=sel['best_raw'],
        comb_single_spec=sel['comb_single_spec'],
        comb_ens_spec=sel['comb_ens_spec'],
    )

    # ---- Verify exact dev reproduction against committed Stage A dev_candidates.csv
    pack_dev = evaluate_all_candidates(
        meta, terms, joint_vecs, raw_bundles, te_label, split_slices, 'dev', fixed_specs=fixed_specs
    )
    chk_dev = check_incumbents(pack_dev['single_seed_res']['C1T'], pack_dev['ens_res']['GS12f'], 'dev')
    cand_dev, _, _, _ = format_tables(pack_dev, 'dev')
    committed_dev = [[*r.values()] for r in read_csv(os.path.join(REPO, DEV_FILES[0]))]
    assert [[str(x) for x in r] for r in cand_dev] == committed_dev, \
        'ABORT: dev recomputation differs from committed dev_candidates.csv'
    print('verified exact match with committed dev_candidates.csv', flush=True)

    # ---- Evaluate eval ONCE
    pack_ev = evaluate_all_candidates(
        meta, terms, joint_vecs, raw_bundles, te_label, split_slices, 'eval', fixed_specs=fixed_specs
    )
    chk_ev = check_incumbents(pack_ev['single_seed_res']['C1T'], pack_ev['ens_res']['GS12f'], 'eval')

    cand_rows, mach_rows, seed_rows, raw_rows = format_tables(pack_ev, 'eval')
    write_csv(os.path.join(out_dir, 'eval_candidates.csv'), CAND_HDR, cand_rows)
    write_csv(os.path.join(out_dir, 'eval_machines.csv'), MACH_HDR, mach_rows)
    write_csv(os.path.join(out_dir, 'eval_single_seeds.csv'), SEED_HDR, seed_rows)
    write_csv(os.path.join(out_dir, 'eval_raw.csv'), RAW_HDR, raw_rows)

    # ---- Paired clip-bootstrap on eval (2,000 draws, seed 0)
    ev_e = pack_ev['ev']
    sl_e = pack_ev['sl']
    bs = sel['best_single']
    be = sel['best_ens']
    br = sel['best_ens_raw']

    boot = dict(n_boot=N_BOOT, seed=BOOT_SEED, single={}, ensemble={})
    if bs != 'C1T':
        boot['single'][f'{bs}-C1T'] = paired_bootstrap_single(
            ev_e,
            [v[sl_e] for v in pack_ev['single_vecs'][bs]],
            [v[sl_e] for v in pack_ev['single_vecs']['C1T']],
        )
    # Descriptive axis winners on single
    for name in SINGLE_SIMPLICITY:
        if name not in ('C1T', bs) and name in pack_ev['single_vecs']:
            # Only bootstrap top dev performer per axis to keep runtime snappy
            pass
    if be != 'GS12f':
        boot['ensemble'][f'{be}-GS12f'] = paired_bootstrap_ens(
            ev_e, pack_ev['ens_vecs'][be][sl_e], pack_ev['ens_vecs']['GS12f'][sl_e],
            extra_machines=tuple(MACH),
        )
    if br != be:
        boot['ensemble'][f'{br}-GS12f'] = paired_bootstrap_ens(
            ev_e, pack_ev['ens_vecs'][br][sl_e], pack_ev['ens_vecs']['GS12f'][sl_e],
            extra_machines=('ToyConveyor',),
        )

    # ---- D1 & D2 decisions (from-scratch track)
    s_base = pack_ev['single_res']['C1T'][0]
    s_best = pack_ev['single_res'][bs][0]
    s_seed_deltas = [
        pack_ev['single_seed_res'][bs][i][0]['Amean'] - pack_ev['single_seed_res']['C1T'][i][0]['Amean']
        for i in range(len(G_RUNS))
    ]
    s_n_pos = int(sum(x > 0.0 for x in s_seed_deltas))
    s_ci = boot['single'].get(f'{bs}-C1T', {}).get('Amean', [0.0, 0.0, 0.0])
    d1 = dict(
        best_single=bs,
        eval_dAmean=float(s_best['Amean'] - s_base['Amean']),
        eval_dAmean_perID=float(s_best['Amean_perID'] - s_base['Amean_perID']),
        eval_ci95_Amean=s_ci,
        seed_deltas=[round(float(x), 4) for x in s_seed_deltas],
        seeds_pos=s_n_pos,
        n_seeds=len(G_RUNS),
        cond_not_incumbent=bool(bs != 'C1T'),
        cond_ci_gt_0=bool(bs != 'C1T' and s_ci[1] > 0.0),
        cond_seeds_ge_6=bool(s_n_pos >= 6),
        cond_perid_ge_0=bool(s_best['Amean_perID'] - s_base['Amean_perID'] >= 0.0),
    )
    d1['adopt'] = bool(
        d1['cond_not_incumbent'] and d1['cond_ci_gt_0'] and d1['cond_seeds_ge_6'] and d1['cond_perid_ge_0']
    )

    e_base = pack_ev['ens_res']['GS12f'][0]
    e_best = pack_ev['ens_res'][be][0]
    e_ci = boot['ensemble'].get(f'{be}-GS12f', {}).get('Amean', [0.0, 0.0, 0.0])
    d2 = dict(
        best_ens=be,
        eval_dAmean=float(e_best['Amean'] - e_base['Amean']),
        eval_dAmean_perID=float(e_best['Amean_perID'] - e_base['Amean_perID']),
        eval_ci95_Amean=e_ci,
        cond_not_incumbent=bool(be != 'GS12f'),
        cond_ci_gt_0=bool(be != 'GS12f' and e_ci[1] > 0.0),
        cond_perid_ge_0=bool(e_best['Amean_perID'] - e_base['Amean_perID'] >= 0.0),
    )
    d2['adopt'] = bool(d2['cond_not_incumbent'] and d2['cond_ci_gt_0'] and d2['cond_perid_ge_0'])

    # ---- D3 descriptive external-pretraining check (secondary only)
    d3 = None
    if be != 'GS12f':
        sum_b = beats_zkp_vectors(meta, te_indices)
        x1f = pack_ev['ens_vecs']['GS12f'] + 1.5 * sum_b
        # Verify X1f reproduction against synthesis/ensemble-g8/scores/ensembles.csv
        ref_x1f = {}
        for row in read_csv(os.path.join(REPO, 'synthesis/ensemble-g8/scores/ensembles.csv')):
            if row['system'] == 'X1f' and row['machine'] == 'all':
                ref_x1f[row['dataset']] = float(row['Amean'])
        x1f_dev = pack_dev['ev'].evaluate(x1f[pack_dev['sl']])[0]
        x1f_ev = ev_e.evaluate(x1f[sl_e])[0]
        assert abs(x1f_dev['Amean'] - ref_x1f['dev']) < TOL, (x1f_dev['Amean'], ref_x1f['dev'])
        assert abs(x1f_ev['Amean'] - ref_x1f['eval']) < TOL, (x1f_ev['Amean'], ref_x1f['eval'])

        w_b = 1.5 * (pack_ev['ens_nterms'][be] / 24.0)
        x1f_v2 = pack_ev['ens_vecs'][be] + w_b * sum_b
        v2_dev = pack_dev['ev'].evaluate(x1f_v2[pack_dev['sl']])[0]
        v2_ev = ev_e.evaluate(x1f_v2[sl_e])[0]
        boot['external_X1f_v2_minus_X1f'] = paired_bootstrap_ens(ev_e, x1f_v2[sl_e], x1f[sl_e])
        d3 = dict(
            label='WITH EXTERNAL PRETRAINING (descriptive only; excluded from from-scratch decisions)',
            w_beats=float(w_b),
            X1f_dev=x1f_dev,
            X1f_eval=x1f_ev,
            X1f_v2_dev=v2_dev,
            X1f_v2_eval=v2_ev,
            eval_dAmean=float(v2_ev['Amean'] - x1f_ev['Amean']),
            eval_dAmean_perID=float(v2_ev['Amean_perID'] - x1f_ev['Amean_perID']),
            eval_ci95_Amean=boot['external_X1f_v2_minus_X1f']['Amean'],
        )

    with open(os.path.join(out_dir, 'bootstrap.json'), 'w', encoding='UTF-8') as f:
        json.dump(boot, f, indent=2, sort_keys=True)

    dec = dict(
        committed_selection_at=head,
        incumbent_checks=dict(dev=chk_dev, eval=chk_ev),
        D1_single=d1,
        D2_ensemble=d2,
        D3_external_descriptive=d3,
    )
    with open(os.path.join(out_dir, 'decisions.json'), 'w', encoding='UTF-8') as f:
        json.dump(dec, f, indent=2, sort_keys=True)

    print('\n=== STAGE B (EVAL) DECISIONS ===')
    print(json.dumps(dec, indent=2, sort_keys=True), flush=True)


# ----------------------------------------------------------------------------- smoke test (no dev/eval scoring)
def stage_smoke():
    """Verify all 12 dump files load cleanly and unit-test calibration & geometry math on synthetic data."""
    meta = load_meta()
    assert len(meta['tr_label']) == 36283 and len(meta['te_label']) == 17971
    print(f'meta.npz ok: train={len(meta["tr_label"])}, te={len(meta["te_label"])}', flush=True)

    # Check all 12 networks exist and pass CRC + range check on train/dev/eval (no scoring!)
    for r in ALL_RUNS:
        for sp in ('train', 'dev', 'eval'):
            p = os.path.join(EMB_DIR, sp, f'{r}.npz')
            assert os.path.exists(p), f'missing {p}'
            if r in (G_RUNS[0], G_RUNS[-1], S_RUNS[0]):
                a = robust_load(p)
                range_check_dump(a, p, ('ce', 'pre', 'gmean'))
                assert [round(float(x), 4) for x in a['shifts']] == [0.0, 0.01, -0.01]
    print(f'all {len(ALL_RUNS)} fresh network dumps verified present & sample CRC/range-checked', flush=True)

    # Synthetic unit tests on calibration & geometry primitives
    rng = np.random.default_rng(42)
    ref = rng.exponential(scale=1.0, size=840)
    q = np.array([ref.min() - 1.0, ref.min(), np.median(ref), ref.max(), ref.max() + 5.0, ref.max() + 20.0])
    for cm in ('CAL0', 'CAL1_logce', 'CAL2_robust', 'CAL3_probit'):
        out = calibrate_1d(q, ref, cm, is_ce=True)
        assert np.isfinite(out).all() and np.all(np.diff(out) > 0), (cm, out)
    # Specifically verify CAL3_probit has no saturation above bank max and matches continuity at boundaries
    p_out = calibrate_1d(q, ref, 'CAL3_probit', is_ce=False)
    assert p_out[-1] > p_out[-2] > p_out[-3] > 2.5, p_out
    print('calibration primitives (CAL0..CAL3_probit): strictly monotone & tail-preserving OK', flush=True)

    # Synthetic unit test on all distance geometries (3 IDs x 150 train, 30 query, d=32)
    n_ids, n_per, n_q, d = 3, 150, 30, 32
    tr_vec = np.vstack([rng.standard_normal((n_per, d)) + 3.0 * i for i in range(n_ids)])
    te_vec = np.vstack([rng.standard_normal((n_q, d)) + 3.0 * i for i in range(n_ids)])
    tr_lab = np.repeat(np.arange(n_ids), n_per)
    te_lab = np.repeat(np.arange(n_ids), n_q)
    bm = np.ones(len(tr_lab), dtype=bool)
    all_geos = ('GEO0_1nn',) + GEO_AXES
    res = compute_all_geos(tr_vec, te_vec, tr_lab, te_lab, bm, all_geos)
    for g, (tv, rb) in res.items():
        assert tv.shape == (len(te_lab),) and np.isfinite(tv).all(), g
        assert len(rb) == n_ids and all(np.isfinite(v).all() for v in rb.values()), g
        z = calibrate_term((tv, rb), te_lab, 'CAL0')
        assert np.isfinite(z).all()
    print(f'geometry primitives ({len(all_geos)} modes): all finite & calibrated OK', flush=True)
    print('SCORE SMOKE PASSED (zero dev/eval scoring performed)', flush=True)


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else ''
    out = sys.argv[2] if len(sys.argv) > 2 else SCORES_DIR
    if stage == 'smoke':
        stage_smoke()
    elif stage == 'dev':
        stage_dev(out)
    elif stage == 'eval':
        stage_eval(out)
    else:
        sys.exit(__doc__)
