#!/usr/bin/env python
"""Fast CPU technical rigor audit for phase3/wave15-fusion (read-only on existing Wave-1 dumps).

Checks:
  1. Exact zero-leakage LOO density rho_{-i}(j) vs backend-v2's rho5[b_idx5] on GEO2_ldn_ratio.
  2. 3-seed BEATs sensitivity for VS_lite (FS_LDN + B1_arc at alpha=0.65 across s2040/41/42).
  3. All-18 eval machine-ID breakdown & regression check (W15_full, W15_lite, VS_full, VS_lite vs X1f/GS12f).
"""
import csv
import importlib.util
import json
import os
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


w15 = _imp('w15_audit', os.path.join(HERE, 'score.py'))
bv2 = w15.bv2
ba = w15.ba


def exact_loo_ldn_ratio(tr_vec, te_vec, tr_label, te_label, bank_mask, k=5, eps=1e-8):
    """Exact zero-leakage LOO Ratio-LDN: excludes bank clip i from neighbor j's k-NN density rho_{-i}(j)."""
    u_tr = bv2.l2(tr_vec)
    u_te = bv2.l2(te_vec)
    te_out = np.full(len(te_label), np.nan, dtype=np.float64)
    ref_by_id = {}
    for c in np.unique(te_label):
        ci = int(c)
        bm = (tr_label == c) & bank_mask
        qm = te_label == c
        ub, uq = u_tr[bm], u_te[qm]
        m = len(ub)
        D_bb = 1.0 - (ub @ ub.T)
        np.fill_diagonal(D_bb, np.inf)
        k_top = k + 1
        p_idx = np.argpartition(D_bb, k_top, axis=1)[:, :k_top]
        p_val = np.take_along_axis(D_bb, p_idx, axis=1)
        order = np.argsort(p_val, axis=1)
        top_idx = np.take_along_axis(p_idx, order, axis=1)
        top_val = np.take_along_axis(p_val, order, axis=1)
        rho_full = top_val[:, :k].mean(axis=1)
        sum_kp1 = top_val.sum(axis=1)

        nn_b = top_idx[:, :k]
        i_col = np.arange(m)[:, None, None]
        j_top = top_idx[nn_b, :k]
        in_top = (j_top == i_col).any(axis=2)
        d_ji = D_bb[nn_b, np.arange(m)[:, None]]
        rho_ji = np.where(in_top, (sum_kp1[nn_b] - d_ji) / k, rho_full[nn_b])
        b_nb_exact = rho_ji.mean(axis=1)
        ref_by_id[ci] = rho_full / np.maximum(b_nb_exact, eps)

        q_d5, q_idx5 = bv2._knn_cos(uq, ub, k=k, loo=False)
        q_nb = rho_full[q_idx5].mean(axis=1)
        te_out[qm] = q_d5 / np.maximum(q_nb, eps)
    return (te_out, ref_by_id)


def compute_fs_exact_loo(meta, splits):
    """Compute FS_LDN, FS_COMB, and COMB_single using exact zero-leakage LOO Ratio-LDN."""
    n_total = len(meta['te_label'])
    tr_label = meta['tr_label']
    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
    te_label = meta['te_label'][te_indices]

    raw_npz = bv2.load_raw_mel(meta)
    raw_maha_bundle = w15.compute_raw_mel_maha(raw_npz, tr_label, te_label, te_indices)
    z_raw_maha = bv2.calibrate_term(raw_maha_bundle, te_label, 'CAL1_logce', is_ce=False)

    s_ldn = np.zeros(len(te_indices), dtype=np.float64)
    s_comb = 2.0 * z_raw_maha
    cs_sub = {}
    for run in bv2.ALL_RUNS:
        tr, te, _ = bv2.load_member_splits(run, splits, meta)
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

        k0_ex = exact_loo_ldn_ratio(tr_pre0, te_pre0, tr_label, te_label, bank_mask)
        kT_ex = exact_loo_ldn_ratio(tr_preT, te_preT, tr_label, te_label, bank_mask)
        g_ex = exact_loo_ldn_ratio(
            tr['gmean'].astype(np.float64), te['gmean'].astype(np.float64), tr_label, te_label, bank_mask
        )

        z_r0_s0 = bv2.calibrate_term((te_ce0, r0_s0_ref), te_label, 'CAL0', is_ce=True)
        z_k0 = bv2.calibrate_term(k0_ex, te_label, 'CAL0', is_ce=False)
        z_r0_log = bv2.calibrate_term((te_ceT, r0_tta_ref), te_label, 'CAL1_logce', is_ce=True)
        z_kT = bv2.calibrate_term(kT_ex, te_label, 'CAL1_logce', is_ce=False)
        z_g = bv2.calibrate_term(g_ex, te_label, 'CAL1_logce', is_ce=False)

        s_ldn += z_r0_s0 + z_k0
        mem_comb = z_r0_log + z_kT + z_g
        s_comb += mem_comb
        if run in bv2.G_RUNS:
            cs_sub[run] = mem_comb
        del tr, te

    def _expand(sub):
        full = np.full(n_total, np.nan, dtype=np.float64)
        full[te_indices] = sub
        return full

    return {
        'FS_LDN': _expand(s_ldn),
        'FS_COMB': _expand(s_comb),
        'COMB_single': {r: _expand(v) for r, v in cs_sub.items()},
    }


def per_id_table(ev, vec_map):
    """Return list of rows for every (machine, id) on split `ev.ds`."""
    rows = []
    for mm in w15.MACH:
        mk = ev.mach == mm
        for mid in sorted(np.unique(ev.ids[mk])):
            k = mk & (ev.ids == mid)
            rec = {'machine': mm, 'id': str(mid), 'n': int(k.sum()), 'n_anom': int((ev.y[k] == 1).sum())}
            for name, v in vec_map.items():
                a = 100.0 * float(skm.roc_auc_score(ev.y[k], v[k]))
                p = 100.0 * float(skm.roc_auc_score(ev.y[k], v[k], max_fpr=0.1))
                rec[name] = 0.5 * (a + p)
            rows.append(rec)
    return rows


def main():
    out_dir = sys.argv[1] if len(sys.argv) >= 2 else os.path.join(HERE, 'scores')
    os.makedirs(out_dir, exist_ok=True)
    meta = w15.load_aligned_meta()

    print('Computing standard Wave-1.5 vectors (eval)...', flush=True)
    fs_std = w15.compute_fs_vectors(meta, ('eval',))
    b_vecs = w15.compute_beats_vectors(meta, ('eval',))
    print('Computing exact zero-leakage LOO FS vectors (eval)...', flush=True)
    fs_ex = compute_fs_exact_loo(meta, ('eval',))

    ev = bv2.SplitEvaluator(meta, 'eval')
    sel = ev.sel

    # ---- Audit 1: Exact zero-leakage LOO comparison
    loo_checks = {}
    for label, v_std, v_ex in [
        ('FS_LDN', fs_std['FS_LDN'][sel], fs_ex['FS_LDN'][sel]),
        ('FS_COMB', fs_std['FS_COMB'][sel], fs_ex['FS_COMB'][sel]),
        (
            'W15_full (a35)',
            w15.fuse(fs_std['FS_COMB'][sel], 38.0, b_vecs['B3_arc'][sel], 0.35),
            w15.fuse(fs_ex['FS_COMB'][sel], 38.0, b_vecs['B3_arc'][sel], 0.35),
        ),
        (
            'VS_full (a65)',
            w15.fuse(fs_std['FS_LDN'][sel], 24.0, b_vecs['B3_arc'][sel], 0.65),
            w15.fuse(fs_ex['FS_LDN'][sel], 24.0, b_vecs['B3_arc'][sel], 0.65),
        ),
        (
            'VS_lite (s2040, a65)',
            w15.fuse(fs_std['FS_LDN'][sel], 24.0, b_vecs['B1_arc'][sel], 0.65),
            w15.fuse(fs_ex['FS_LDN'][sel], 24.0, b_vecs['B1_arc'][sel], 0.65),
        ),
    ]:
        r_std = ev.evaluate(v_std)[0]
        r_ex = ev.evaluate(v_ex)[0]
        loo_checks[label] = {
            'std_Amean': round(r_std['Amean'], 4),
            'exact_loo_Amean': round(r_ex['Amean'], 4),
            'diff_Amean': round(r_ex['Amean'] - r_std['Amean'], 4),
            'std_perID': round(r_std['Amean_perID'], 4),
            'exact_loo_perID': round(r_ex['Amean_perID'], 4),
            'diff_perID': round(r_ex['Amean_perID'] - r_std['Amean_perID'], 4),
        }
    cs_std = bv2.mean_metrics([ev.evaluate(fs_std['COMB_single'][r][sel]) for r in bv2.G_RUNS])[0]
    cs_ex = bv2.mean_metrics([ev.evaluate(fs_ex['COMB_single'][r][sel]) for r in bv2.G_RUNS])[0]
    loo_checks['COMB_single (8-seed mean)'] = {
        'std_Amean': round(cs_std['Amean'], 4),
        'exact_loo_Amean': round(cs_ex['Amean'], 4),
        'diff_Amean': round(cs_ex['Amean'] - cs_std['Amean'], 4),
        'std_perID': round(cs_std['Amean_perID'], 4),
        'exact_loo_perID': round(cs_ex['Amean_perID'], 4),
        'diff_perID': round(cs_ex['Amean_perID'] - cs_std['Amean_perID'], 4),
    }

    # ---- Audit 2: 3-seed BEATs sensitivity on VS_lite (FS_LDN + B1_arc, alpha=0.65)
    vs_lite_seeds = []
    vs_seed_res = []
    for br in ba.FAMILIES['bt_arc']:
        v = w15.fuse(fs_std['FS_LDN'][sel], 24.0, b_vecs['b6_arc_seeds'][br][sel], 0.65)
        ov, per = ev.evaluate(v)
        vs_seed_res.append((ov, per))
        vs_lite_seeds.append({
            'beats_seed': br,
            'Amean': round(ov['Amean'], 4),
            'Amean_perID': round(ov['Amean_perID'], 4),
            'AUC': round(ov['AUC'], 4),
            'pAUC': round(ov['pAUC'], 4),
            'mAUC': round(ov['mAUC'], 4),
            'eval_valve': round(per['valve']['Amean'], 4),
            'eval_ToyConveyor': round(per['ToyConveyor']['Amean'], 4),
        })
    vs_mean_ov, vs_mean_per = bv2.mean_metrics(vs_seed_res)
    vs_lite_seeds.append({
        'beats_seed': 'mean',
        'Amean': round(vs_mean_ov['Amean'], 4),
        'Amean_perID': round(vs_mean_ov['Amean_perID'], 4),
        'AUC': round(vs_mean_ov['AUC'], 4),
        'pAUC': round(vs_mean_ov['pAUC'], 4),
        'mAUC': round(vs_mean_ov['mAUC'], 4),
        'eval_valve': round(vs_mean_per['valve']['Amean'], 4),
        'eval_ToyConveyor': round(vs_mean_per['ToyConveyor']['Amean'], 4),
    })

    # ---- Audit 3: All-18 eval machine-ID breakdown
    vec_map = {
        'GS12f': fs_std['GS12f'][sel],
        'X1f': fs_std['GS12f'][sel] + 4.5 * b_vecs['B3_zKp'][sel],
        'FS_COMB': fs_std['FS_COMB'][sel],
        'B3_arc': b_vecs['B3_arc'][sel],
        'W15_full': w15.fuse(fs_std['FS_COMB'][sel], 38.0, b_vecs['B3_arc'][sel], 0.35),
        'W15_lite': w15.fuse(fs_std['FS_COMB'][sel], 38.0, b_vecs['B1_arc'][sel], 0.35),
        'VS_full': w15.fuse(fs_std['FS_LDN'][sel], 24.0, b_vecs['B3_arc'][sel], 0.65),
        'VS_lite': w15.fuse(fs_std['FS_LDN'][sel], 24.0, b_vecs['B1_arc'][sel], 0.65),
    }
    id_rows = per_id_table(ev, vec_map)

    audit_json = {
        'exact_loo_check': loo_checks,
        'vs_lite_3seed_sensitivity': vs_lite_seeds,
    }
    with open(os.path.join(out_dir, 'rigor_audit.json'), 'w', encoding='UTF-8') as f:
        json.dump(audit_json, f, indent=2, sort_keys=True)

    id_cols = ['machine', 'id', 'n', 'n_anom'] + list(vec_map.keys()) + ['d_W15_full_vs_X1f', 'd_VS_full_vs_X1f']
    with open(os.path.join(out_dir, 'eval_per_id_audit.csv'), 'w', newline='', encoding='UTF-8') as f:
        w = csv.writer(f)
        w.writerow(id_cols)
        for r in id_rows:
            w.writerow([
                r['machine'], r['id'], r['n'], r['n_anom'],
                *[f'{r[k]:.4f}' for k in vec_map],
                f"{r['W15_full'] - r['X1f']:+.4f}",
                f"{r['VS_full'] - r['X1f']:+.4f}",
            ])

    print('\n=== AUDIT 1: EXACT ZERO-LEAKAGE LOO CHECK (EVAL) ===')
    for k, d in loo_checks.items():
        print(f'  {k:28s}: pooled {d["std_Amean"]:.4f} -> {d["exact_loo_Amean"]:.4f} ({d["diff_Amean"]:+.4f}) | perID {d["std_perID"]:.4f} -> {d["exact_loo_perID"]:.4f} ({d["diff_perID"]:+.4f})')
    print('\n=== AUDIT 2: VS_LITE 3-SEED SENSITIVITY (EVAL) ===')
    for r in vs_lite_seeds:
        print(f'  {r["beats_seed"]:24s}: Amean={r["Amean"]:.4f} perID={r["Amean_perID"]:.4f} valve={r["eval_valve"]:.4f} TC={r["eval_ToyConveyor"]:.4f}')
    print('\n=== AUDIT 3: ALL-18 EVAL MACHINE-ID BREAKDOWN (Amean) ===')
    print(f'{"machine":12s} {"id":6s} {"X1f":>7s} {"FS_CMB":>7s} {"B3_arc":>7s} {"W15_f":>7s} {"VS_f":>7s} {"dW15":>7s} {"dVS":>7s}')
    for r in id_rows:
        print(
            f'{r["machine"]:12s} {r["id"]:6s} {r["X1f"]:7.2f} {r["FS_COMB"]:7.2f} {r["B3_arc"]:7.2f} '
            f'{r["W15_full"]:7.2f} {r["VS_full"]:7.2f} {r["W15_full"]-r["X1f"]:+7.2f} {r["VS_full"]-r["X1f"]:+7.2f}'
        )


if __name__ == '__main__':
    main()
