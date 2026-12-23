#!/usr/bin/env python
"""phase3/mfn-v2: Score from-scratch training bugfix & objective arms under frozen Wave-1/1.5 rules.

    python phase3/mfn-v2/score.py smoke       # verify baseline + meta alignment (no dev/eval scoring)
    python phase3/mfn-v2/score.py dev  [out]  # Stage A (dev ONLY): dev_*.csv, selection.json
    python phase3/mfn-v2/score.py eval [out]  # Stage B (eval ONCE): requires committed Stage A

Run `dev` and `eval` via `phase3/mfn-v2/run.sh` (2-of-3 byte-identical replication).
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
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w15 = _imp('w15_score_mfnv2', os.path.join(REPO, 'phase3', 'wave15-fusion', 'score.py'))
bv2 = w15.bv2
ba = w15.ba

MACH = list(w15.MACH)
COLS = w15.COLS
TOL = 5e-4
TIE_TOL = 0.05
PERID_GUARD = -0.05
UNLOCK_SINGLE_POOLED = 0.10
UNLOCK_SINGLE_PERID = 0.05
UNLOCK_LDN3_POOLED = 0.15
UNLOCK_LDN3_PERID = 0.05
M4_TRIGGER_DELTA = 0.05
N_BOOT = 2000
BOOT_SEED = 0

SEEDS = (2070, 2071, 2072)
W15F_FS_EMB = os.path.join(REPO, 'phase3', 'wave15-fresh', 'results', 'fs_emb')
W15F_BT_EMB = os.path.join(REPO, 'phase3', 'wave15-fresh', 'results', 'beats_emb')
W15F_SEEDS_CSV = os.path.join(REPO, 'phase3', 'wave15-fresh', 'scores', 'seeds.csv')
MFNV2_EMB = os.path.join(HERE, 'results', 'fs_emb')

ARMS_CORE = ('B0', 'M1_bugfix', 'M2_bugfix_aug', 'M3_bugfix_sub16')
ARMS_ALL = ARMS_CORE + ('M4_all',)
ARM_SIMPLICITY = {a: i for i, a in enumerate(ARMS_ALL)}

ARM_RUNS = {
    'B0': [f'SCLTFSTgramMFN_w15f_nogain_s{s}' for s in SEEDS],
    'M1_bugfix': [f'SCLTFSTgramMFN_mfnv2_m1_s{s}' for s in SEEDS],
    'M2_bugfix_aug': [f'SCLTFSTgramMFN_mfnv2_m2_s{s}' for s in SEEDS],
    'M3_bugfix_sub16': [f'SCLTFSTgramMFN_mfnv2_m3_s{s}' for s in SEEDS],
    'M4_all': [f'SCLTFSTgramMFN_mfnv2_m4_s{s}' for s in SEEDS],
}
BT_FRESH_RUNS = [f'BEATsASD_w15f_bt_arc_s{s}' for s in SEEDS]

REL_DIR = 'phase3/mfn-v2/scores'
SEL_REL = f'{REL_DIR}/selection.json'
DEV_FILES = (
    f'{REL_DIR}/dev_arms.csv',
    f'{REL_DIR}/dev_seeds.csv',
    f'{REL_DIR}/dev_machines.csv',
)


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


def emb_dir_for(arm):
    return W15F_FS_EMB if arm == 'B0' else MFNV2_EMB


def available_arms(splits):
    arms = list(ARMS_CORE)
    m4_ok = all(
        os.path.exists(os.path.join(MFNV2_EMB, sp, f'{r}.npz'))
        for r in ARM_RUNS['M4_all']
        for sp in ('train',) + tuple(splits)
    )
    if m4_ok:
        arms.append('M4_all')
    return arms


def load_meta_checked():
    meta = dict(np.load(os.path.join(W15F_FS_EMB, 'meta.npz'), allow_pickle=False))
    if os.path.exists(os.path.join(MFNV2_EMB, 'meta.npz')):
        m2 = dict(np.load(os.path.join(MFNV2_EMB, 'meta.npz'), allow_pickle=False))
        for k in ('tr_paths', 'tr_label', 'te_paths', 'te_label', 'te_y', 'te_machine', 'te_id', 'te_dataset'):
            assert np.array_equal(meta[k], m2[k]), f'meta mismatch on {k}'
    return meta


def load_member_from(emb_dir, run, splits, meta):
    """RAM-safe CRC-verified member loader (mirrors backend-v2::load_member_splits)."""
    tr_p = os.path.join(emb_dir, 'train', f'{run}.npz')
    tr = bv2.robust_load(tr_p)
    bv2.range_check_dump(tr, tr_p, ('ce', 'pre', 'gmean'))
    assert len(tr['valid']) == len(meta['tr_label']), (run, len(tr['valid']))

    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
    pos = np.full(len(meta['te_label']), -1, dtype=np.int64)
    pos[te_indices] = np.arange(len(te_indices), dtype=np.int64)

    nte = len(te_indices)
    K = tr['pre'].shape[1]
    te = {
        'ce': np.full((nte, K), np.nan, dtype=np.float32),
        'pre': np.full((nte, K, tr['pre'].shape[-1]), np.nan, dtype=np.float32),
        'gmean': np.full((nte, tr['gmean'].shape[-1]), np.nan, dtype=np.float32),
        'shifts': tr['shifts'],
    }
    filled = np.zeros(nte, dtype=bool)
    for ds in splits:
        p = os.path.join(emb_dir, ds, f'{run}.npz')
        d = bv2.robust_load(p)
        bv2.range_check_dump(d, p, ('ce', 'pre', 'gmean'))
        assert np.array_equal(d['shifts'], tr['shifts']), (run, ds)
        loc = pos[d['idx']]
        assert (loc >= 0).all() and not filled[loc].any(), (run, ds)
        for k in ('ce', 'pre', 'gmean'):
            te[k][loc] = d[k]
        filled[loc] = True
    assert filled.all(), (run, int((~filled).sum()))
    return tr, te, te_indices


def compute_arm_vectors(meta, arms, splits):
    """Compute exact full-length score vectors (NaN outside `splits`) for each arm & seed."""
    n_total = len(meta['te_label'])
    tr_label = meta['tr_label']
    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
    te_label = meta['te_label'][te_indices]

    raw_npz = bv2.load_raw_mel(meta)
    raw_maha = w15.compute_raw_mel_maha(raw_npz, tr_label, te_label, te_indices)
    z_raw_maha = bv2.calibrate_term(raw_maha, te_label, 'CAL1_logce', is_ce=False)

    def _expand(sub):
        full = np.full(n_total, np.nan, dtype=np.float64)
        full[te_indices] = sub
        return full

    out = {}
    for arm in arms:
        ed = emb_dir_for(arm)
        seeds_v = {k: {} for k in ('R0', 'C1T', 'C1T_ldn', 'COMB_single')}
        s_ldn3 = np.zeros(len(te_indices), dtype=np.float64)
        s_comb3 = 0.5 * z_raw_maha  # 0.5 / (3 * 3) = 5.56% raw-to-neural ratio, matching COMB_ens (2 / 36)
        for r in ARM_RUNS[arm]:
            print(f'  [{arm}] {r}', flush=True)
            tr, te, idx_chk = load_member_from(ed, r, splits, meta)
            assert np.array_equal(idx_chk, te_indices)
            bm_all = ~tr['valid'].astype(bool)

            tr_ce0, tr_pre0 = bv2.tta_reduce(tr['ce'], tr['pre'], tr['shifts'], (0.0,))
            te_ce0, te_pre0 = bv2.tta_reduce(te['ce'], te['pre'], te['shifts'], (0.0,))
            tr_ceT, tr_preT = bv2.tta_reduce(tr['ce'], tr['pre'], tr['shifts'], bv2.SMALL_SHIFTS)
            te_ceT, te_preT = bv2.tta_reduce(te['ce'], te['pre'], te['shifts'], bv2.SMALL_SHIFTS)

            r0_s0_ref, r0_tta_ref = {}, {}
            for c in np.unique(te_label):
                ci = int(c)
                bm = (tr_label == c) & bm_all
                r0_s0_ref[ci] = tr_ce0[bm]
                r0_tta_ref[ci] = tr_ceT[bm]

            k_s0 = bv2.compute_all_geos(tr_pre0, te_pre0, tr_label, te_label, bm_all, ('GEO2_ldn_ratio',))
            k_tta = bv2.compute_all_geos(
                tr_preT, te_preT, tr_label, te_label, bm_all, ('GEO0_1nn', 'GEO2_ldn_ratio')
            )
            g_geo = bv2.compute_all_geos(
                tr['gmean'].astype(np.float64), te['gmean'].astype(np.float64),
                tr_label, te_label, bm_all, ('GEO0_1nn', 'GEO2_ldn_ratio')
            )

            z_r0_s0 = bv2.calibrate_term((te_ce0, r0_s0_ref), te_label, 'CAL0', is_ce=True)
            z_k0_ldn = bv2.calibrate_term(k_s0['GEO2_ldn_ratio'], te_label, 'CAL0', is_ce=False)

            z_r0_t = bv2.calibrate_term((te_ceT, r0_tta_ref), te_label, 'CAL0', is_ce=True)
            z_r0_t_log = bv2.calibrate_term((te_ceT, r0_tta_ref), te_label, 'CAL1_logce', is_ce=True)
            z_kt_1nn = bv2.calibrate_term(k_tta['GEO0_1nn'], te_label, 'CAL0', is_ce=False)
            z_kt_ldn = bv2.calibrate_term(k_tta['GEO2_ldn_ratio'], te_label, 'CAL0', is_ce=False)
            z_g_1nn = bv2.calibrate_term(g_geo['GEO0_1nn'], te_label, 'CAL0', is_ce=False)
            z_g_ldn = bv2.calibrate_term(g_geo['GEO2_ldn_ratio'], te_label, 'CAL0', is_ce=False)

            c1t = z_r0_t + z_kt_1nn + z_g_1nn
            c1t_ldn = z_r0_t + z_kt_ldn + z_g_ldn
            comb_s = z_r0_t_log + z_kt_ldn + z_g_ldn

            seeds_v['R0'][r] = _expand(te_ce0)
            seeds_v['C1T'][r] = _expand(c1t)
            seeds_v['C1T_ldn'][r] = _expand(c1t_ldn)
            seeds_v['COMB_single'][r] = _expand(comb_s)

            s_ldn3 += z_r0_s0 + z_k0_ldn
            s_comb3 += comb_s
            del tr, te

        out[arm] = dict(
            seeds=seeds_v,
            FS_LDN3=_expand(s_ldn3),
            COMB_ens3=_expand(s_comb3),
        )
    return out


def compute_fresh_beats_b6(meta, splits):
    """Load fresh w15f_bt_arc_s2070..72 multi-layer dumps and compute exact Lmulti B6_adabeam_k5."""
    orig_dir = ba.EMB_DIR
    ba.EMB_DIR = W15F_BT_EMB
    try:
        sel_mask = np.isin(meta['te_dataset'], list(splits))
        active_ids = sorted(int(c) for c in np.unique(meta['te_label'][sel_mask]))
        b6_seeds = {}
        stats = {}
        for r in BT_FRESH_RUNS:
            print(f'  [BEATs-fresh] {r} (Lmulti B6_adabeam_k5)', flush=True)
            b6_v, _, st = w15.compute_beats_b6_one(r, 'finetuned', 'Lmulti', meta, active_ids)
            b6_seeds[r] = b6_v
            stats[r] = st
    finally:
        ba.EMB_DIR = orig_dir
    return dict(
        seeds=b6_seeds,
        B3_arc=np.mean([b6_seeds[r] for r in BT_FRESH_RUNS], axis=0),
        stats=stats,
    )


def assert_baseline_b0(meta, arm_vecs, ds):
    """Assert exact (< 5e-4) reproduction of B0 (w15f_nogain s2070-72) against wave15-fresh/scores/seeds.csv."""
    ev = bv2.SplitEvaluator(meta, ds)
    sel = ev.sel
    ref = {
        (r['group'], r['seed_run']): (float(r['Amean']), float(r['Amean_perID']))
        for r in read_csv(W15F_SEEDS_CSV)
        if r['dataset'] == ds
    }
    worst = 0.0
    for rule, grp in (('C1T', 'C1T_fresh'), ('COMB_single', 'COMB_single_fresh')):
        for run in ARM_RUNS['B0']:
            got = ev.evaluate(arm_vecs['B0']['seeds'][rule][run][sel])[0]
            wa, wp = ref[(grp, run)]
            d = max(abs(got['Amean'] - wa), abs(got['Amean_perID'] - wp))
            worst = max(worst, d)
            assert d < TOL, (ds, rule, run, got['Amean'], wa, d)
    print(f'baseline B0 check ({ds}): max|diff|={worst:.2e} (<{TOL})', flush=True)
    return float(worst)


def evaluate_split(meta, arm_vecs, bt_vecs, arms, ds):
    ev = bv2.SplitEvaluator(meta, ds)
    sel = ev.sel
    res_arms = {}
    res_seeds = {}
    for arm in arms:
        d = arm_vecs[arm]
        res_seeds[arm] = {}
        arm_m = {}
        for rule in ('R0', 'C1T', 'C1T_ldn', 'COMB_single'):
            slist = [ev.evaluate(d['seeds'][rule][r][sel]) for r in ARM_RUNS[arm]]
            res_seeds[arm][rule] = {r: sr for r, sr in zip(ARM_RUNS[arm], slist)}
            arm_m[rule] = bv2.mean_metrics(slist)
        arm_m['FS_LDN3'] = ev.evaluate(d['FS_LDN3'][sel])
        arm_m['COMB_ens3'] = ev.evaluate(d['COMB_ens3'][sel])

        # Downstream external-track diagnostics (WITH EXTERNAL PRETRAINING)
        pairs_2n = []
        for gr in ARM_RUNS[arm]:
            fv = d['seeds']['COMB_single'][gr][sel] / 3.0
            for br in BT_FRESH_RUNS:
                bv = bt_vecs['seeds'][br][sel]
                pairs_2n.append(ev.evaluate(0.65 * fv + 0.35 * bv))
        arm_m['EXT_W15_2net'] = bv2.mean_metrics(pairs_2n)

        vs_lites = []
        fs_ldn_norm = d['FS_LDN3'][sel] / 6.0
        for br in BT_FRESH_RUNS:
            vs_lites.append(ev.evaluate(0.35 * fs_ldn_norm + 0.65 * bt_vecs['seeds'][br][sel]))
        arm_m['EXT_VS_lite3'] = bv2.mean_metrics(vs_lites)
        arm_m['EXT_VS_full3'] = ev.evaluate(0.35 * fs_ldn_norm + 0.65 * bt_vecs['B3_arc'][sel])

        res_arms[arm] = arm_m
    return ev, res_arms, res_seeds


def format_tables(res_arms, res_seeds, arms, ds):
    arm_hdr = ['arm', 'track', 'metric', 'dataset', *COLS, 'd_vs_B0', 'd_perID_vs_B0']
    seed_hdr = ['arm', 'seed_run', 'rule', 'dataset', *COLS, 'd_vs_B0_seed']
    mach_hdr = ['arm', 'metric', 'dataset', 'machine', *COLS]

    metrics_order = (
        ('R0', 'from_scratch'),
        ('C1T', 'from_scratch'),
        ('C1T_ldn', 'from_scratch'),
        ('COMB_single', 'from_scratch'),
        ('FS_LDN3', 'from_scratch'),
        ('COMB_ens3', 'from_scratch'),
        ('EXT_W15_2net', 'external_diagnostic'),
        ('EXT_VS_lite3', 'external_diagnostic'),
        ('EXT_VS_full3', 'external_diagnostic'),
    )
    arm_rows, seed_rows, mach_rows = [], [], []
    for arm in arms:
        for m, trk in metrics_order:
            ov, per = res_arms[arm][m]
            b0_ov = res_arms['B0'][m][0]
            arm_rows.append([
                arm, trk, m, ds, *[f4(ov[c]) for c in COLS],
                f4(ov['Amean'] - b0_ov['Amean']),
                f4(ov['Amean_perID'] - b0_ov['Amean_perID']),
            ])
            mach_rows.append([arm, m, ds, 'all', *[f4(ov[c]) for c in COLS]])
            for mm in MACH:
                mach_rows.append([arm, m, ds, mm, *[f4(per[mm][c]) for c in COLS]])
        for rule in ('R0', 'C1T', 'C1T_ldn', 'COMB_single'):
            for r, b0r in zip(ARM_RUNS[arm], ARM_RUNS['B0']):
                ov = res_seeds[arm][rule][r][0]
                b0_s = res_seeds['B0'][rule][b0r][0]['Amean']
                seed_rows.append([arm, r, rule, ds, *[f4(ov[c]) for c in COLS], f4(ov['Amean'] - b0_s)])
    return (arm_hdr, arm_rows), (seed_hdr, seed_rows), (mach_hdr, mach_rows)


def stage_smoke():
    meta = load_meta_checked()
    raw = bv2.load_raw_mel(meta)
    for r in ARM_RUNS['B0']:
        for sp in ('train', 'dev', 'eval'):
            p = os.path.join(W15F_FS_EMB, sp, f'{r}.npz')
            assert os.path.exists(p), f'missing {p}'
    for r in BT_FRESH_RUNS:
        p = os.path.join(W15F_BT_EMB, r, 'DONE')
        assert os.path.exists(p), f'missing {p}'
    print(f'SMOKE OK: B0 (3 fresh FS) + 3 fresh BEATs + raw_mel={raw["tr_mel_mean"].shape} verified', flush=True)


def stage_dev(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    meta = load_meta_checked()
    arms = available_arms(('dev',))
    arm_vecs = compute_arm_vectors(meta, arms, ('dev',))
    bt_vecs = compute_fresh_beats_b6(meta, ('dev',))
    chk_b0 = assert_baseline_b0(meta, arm_vecs, 'dev')

    _, res_arms, res_seeds = evaluate_split(meta, arm_vecs, bt_vecs, arms, 'dev')
    b0_cs = res_arms['B0']['COMB_single'][0]
    b0_ldn3 = res_arms['B0']['FS_LDN3'][0]

    # Guard + max dev pooled COMB_single + 0.05 simplicity tie-break
    eligible = [
        a for a in arms
        if res_arms[a]['COMB_single'][0]['Amean_perID'] - b0_cs['Amean_perID'] >= PERID_GUARD - 1e-12
    ]
    assert 'B0' in eligible
    best_val = max(res_arms[a]['COMB_single'][0]['Amean'] for a in eligible)
    near = [a for a in eligible if best_val - res_arms[a]['COMB_single'][0]['Amean'] <= TIE_TOL + 1e-12]
    best_arm = min(near, key=lambda a: ARM_SIMPLICITY[a])

    # Optional M4 trigger check
    m1_val = res_arms['M1_bugfix']['COMB_single'][0]['Amean']
    recommend_m4 = bool(
        'M4_all' not in arms
        and 'M2_bugfix_aug' in eligible and 'M3_bugfix_sub16' in eligible
        and (res_arms['M2_bugfix_aug']['COMB_single'][0]['Amean'] - m1_val >= M4_TRIGGER_DELTA)
        and (res_arms['M3_bugfix_sub16']['COMB_single'][0]['Amean'] - m1_val >= M4_TRIGGER_DELTA)
    )

    ba_cs = res_arms[best_arm]['COMB_single'][0]
    ba_ldn3 = res_arms[best_arm]['FS_LDN3'][0]
    d_cs = ba_cs['Amean'] - b0_cs['Amean']
    d_cs_pid = ba_cs['Amean_perID'] - b0_cs['Amean_perID']
    d_ldn3 = ba_ldn3['Amean'] - b0_ldn3['Amean']
    d_ldn3_pid = ba_ldn3['Amean_perID'] - b0_ldn3['Amean_perID']

    unlock_single = bool(best_arm != 'B0' and d_cs >= UNLOCK_SINGLE_POOLED and d_cs_pid >= UNLOCK_SINGLE_PERID)
    unlock_ldn3 = bool(best_arm != 'B0' and d_ldn3 >= UNLOCK_LDN3_POOLED and d_ldn3_pid >= UNLOCK_LDN3_PERID)
    stop = not (unlock_single or unlock_ldn3)

    (ah, ar), (sh, sr), (mh, mr) = format_tables(res_arms, res_seeds, arms, 'dev')
    p_arms = os.path.join(out_dir, 'dev_arms.csv')
    p_seeds = os.path.join(out_dir, 'dev_seeds.csv')
    p_mach = os.path.join(out_dir, 'dev_machines.csv')
    write_csv(p_arms, ah, ar)
    write_csv(p_seeds, sh, sr)
    write_csv(p_mach, mh, mr)

    sel = dict(
        stage='dev',
        arms_evaluated=arms,
        eligible_arms=eligible,
        best_arm=best_arm,
        best_arm_dev_COMB_single=ba_cs,
        best_arm_dev_d_COMB_single=float(d_cs),
        best_arm_dev_d_COMB_single_perID=float(d_cs_pid),
        best_arm_dev_d_FS_LDN3=float(d_ldn3),
        best_arm_dev_d_FS_LDN3_perID=float(d_ldn3_pid),
        recommend_m4=recommend_m4,
        unlock=dict(single=unlock_single, ldn3=unlock_ldn3),
        stop=bool(stop),
        baseline_b0_max_diff=chk_b0,
        sha256={
            'dev_arms.csv': sha256(p_arms),
            'dev_seeds.csv': sha256(p_seeds),
            'dev_machines.csv': sha256(p_mach),
        },
        note='Computed on dev only. Commit selection.json and dev_*.csv cleanly before `score.py eval`.',
    )
    with open(os.path.join(out_dir, 'selection.json'), 'w', encoding='UTF-8') as f:
        json.dump(sel, f, indent=2, sort_keys=True)

    print(f'beats_read_stats (dev): {bt_vecs["stats"]}', flush=True)
    print('\n=== STAGE A (DEV) SUMMARY ===')
    for a in arms:
        cs = res_arms[a]['COMB_single'][0]
        l3 = res_arms[a]['FS_LDN3'][0]
        c3 = res_arms[a]['COMB_ens3'][0]
        print(f'  {a:18s}: COMB_single={cs["Amean"]:.4f}/{cs["Amean_perID"]:.4f} '
              f'(d={cs["Amean"]-b0_cs["Amean"]:+.4f}) | FS_LDN3={l3["Amean"]:.4f} | COMB_ens3={c3["Amean"]:.4f}')
    print(f'best_arm={best_arm} | recommend_m4={recommend_m4} | unlock={sel["unlock"]} -> stop={stop}', flush=True)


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
    meta = load_meta_checked()
    arms = list(sel['arms_evaluated'])
    arm_vecs = compute_arm_vectors(meta, arms, ('dev', 'eval'))
    bt_vecs = compute_fresh_beats_b6(meta, ('dev', 'eval'))

    chk_dev = assert_baseline_b0(meta, arm_vecs, 'dev')
    _, res_dev_arms, res_dev_seeds = evaluate_split(meta, arm_vecs, bt_vecs, arms, 'dev')
    (_, dev_arm_rows), _, _ = format_tables(res_dev_arms, res_dev_seeds, arms, 'dev')
    committed_dev = [[*r.values()] for r in read_csv(os.path.join(REPO, DEV_FILES[0]))]
    assert [[str(x) for x in r] for r in dev_arm_rows] == committed_dev, \
        'ABORT: dev recomputation differs from committed dev_arms.csv'
    print('verified exact string match with committed dev_arms.csv', flush=True)

    chk_ev = assert_baseline_b0(meta, arm_vecs, 'eval')
    ev_e, res_ev_arms, res_ev_seeds = evaluate_split(meta, arm_vecs, bt_vecs, arms, 'eval')
    (ah, ar), (sh, sr), (mh, mr) = format_tables(res_ev_arms, res_ev_seeds, arms, 'eval')
    write_csv(os.path.join(out_dir, 'eval_arms.csv'), ah, ar)
    write_csv(os.path.join(out_dir, 'eval_seeds.csv'), sh, sr)
    write_csv(os.path.join(out_dir, 'eval_machines.csv'), mh, mr)

    # Paired 2,000-draw stratified clip bootstrap for all arms vs B0
    sel_e = ev_e.sel
    groups = {}
    pairs = []
    for arm in arms:
        d = arm_vecs[arm]
        groups[f'{arm}_COMB_single'] = [d['seeds']['COMB_single'][r][sel_e] for r in ARM_RUNS[arm]]
        groups[f'{arm}_FS_LDN3'] = [d['FS_LDN3'][sel_e]]
        groups[f'{arm}_COMB_ens3'] = [d['COMB_ens3'][sel_e]]
        groups[f'{arm}_EXT_W15_2net'] = [
            0.65 * (d['seeds']['COMB_single'][gr][sel_e] / 3.0) + 0.35 * bt_vecs['seeds'][br][sel_e]
            for gr in ARM_RUNS[arm] for br in BT_FRESH_RUNS
        ]
        groups[f'{arm}_EXT_VS_full3'] = [0.35 * (d['FS_LDN3'][sel_e] / 6.0) + 0.65 * bt_vecs['B3_arc'][sel_e]]
        if arm != 'B0':
            for m in ('COMB_single', 'FS_LDN3', 'COMB_ens3', 'EXT_W15_2net', 'EXT_VS_full3'):
                pairs.append((f'{arm}_{m}', f'B0_{m}'))

    print(f'running {N_BOOT}-draw paired stratified clip bootstrap on {len(pairs)} pairs...', flush=True)
    boot = w15.paired_bootstrap(ev_e, groups, pairs, n_boot=N_BOOT, seed=BOOT_SEED)
    with open(os.path.join(out_dir, 'bootstrap.json'), 'w', encoding='UTF-8') as f:
        json.dump(dict(n_boot=N_BOOT, seed=BOOT_SEED, pairs=boot), f, indent=2, sort_keys=True)

    ba_name = sel['best_arm']
    k_cs = f'{ba_name}_COMB_single-B0_COMB_single'
    k_c3 = f'{ba_name}_COMB_ens3-B0_COMB_ens3'
    k_l3 = f'{ba_name}_FS_LDN3-B0_FS_LDN3'
    k_2n = f'{ba_name}_EXT_W15_2net-B0_EXT_W15_2net'
    k_vs = f'{ba_name}_EXT_VS_full3-B0_EXT_VS_full3'

    seed_deltas = [
        res_ev_seeds[ba_name]['COMB_single'][r][0]['Amean'] - res_ev_seeds['B0']['COMB_single'][b0r][0]['Amean']
        for r, b0r in zip(ARM_RUNS[ba_name], ARM_RUNS['B0'])
    ]
    n_pos = sum(x > 0.0 for x in seed_deltas)

    d1_pass = bool(boot[k_cs]['Amean'][1] > 0.0 and boot[k_cs]['Amean_perID'][0] > 0.0 and n_pos == len(SEEDS))
    d2_c3 = bool(boot[k_c3]['Amean'][1] > 0.0 and boot[k_c3]['Amean_perID'][0] > 0.0)
    d2_l3 = bool(boot[k_l3]['Amean'][1] > 0.0 and boot[k_l3]['Amean_perID'][0] > 0.0)
    d2_pass = bool(d2_c3 or d2_l3)

    decisions = dict(
        committed_selection_at=head,
        baseline_checks=dict(dev=chk_dev, eval=chk_ev),
        best_arm=ba_name,
        D1_single=dict(
            pass_=d1_pass,
            eval=res_ev_arms[ba_name]['COMB_single'][0],
            b0_eval=res_ev_arms['B0']['COMB_single'][0],
            ci_Amean=boot[k_cs]['Amean'],
            ci_Amean_perID=boot[k_cs]['Amean_perID'],
            seed_deltas=[round(float(x), 4) for x in seed_deltas],
            seeds_pos=int(n_pos),
        ),
        D2_ensemble=dict(
            pass_=d2_pass,
            comb_ens3_pass=d2_c3,
            fs_ldn3_pass=d2_l3,
            comb_ens3_eval=res_ev_arms[ba_name]['COMB_ens3'][0],
            fs_ldn3_eval=res_ev_arms[ba_name]['FS_LDN3'][0],
            ci_COMB_ens3=boot[k_c3]['Amean'],
            ci_COMB_ens3_perID=boot[k_c3]['Amean_perID'],
            ci_FS_LDN3=boot[k_l3]['Amean'],
            ci_FS_LDN3_perID=boot[k_l3]['Amean_perID'],
        ),
        D3_external_descriptive=dict(
            label='WITH EXTERNAL PRETRAINING (descriptive only; excluded from from-scratch decisions)',
            w15_2net_eval=res_ev_arms[ba_name]['EXT_W15_2net'][0],
            w15_2net_b0_eval=res_ev_arms['B0']['EXT_W15_2net'][0],
            ci_W15_2net=boot[k_2n]['Amean'],
            vs_full3_eval=res_ev_arms[ba_name]['EXT_VS_full3'][0],
            vs_full3_b0_eval=res_ev_arms['B0']['EXT_VS_full3'][0],
            ci_VS_full3=boot[k_vs]['Amean'],
        ),
    )
    with open(os.path.join(out_dir, 'decisions.json'), 'w', encoding='UTF-8') as f:
        json.dump(decisions, f, indent=2, sort_keys=True)

    print(f'beats_read_stats (eval): {bt_vecs["stats"]}', flush=True)
    print('\n=== STAGE B (EVAL) SUMMARY ===')
    print(f'D1_single ({ba_name}): {res_ev_arms[ba_name]["COMB_single"][0]["Amean"]:.4f} '
          f'vs B0 {res_ev_arms["B0"]["COMB_single"][0]["Amean"]:.4f} '
          f'CI={boot[k_cs]["Amean"]} seeds={n_pos}/3 -> PASS={d1_pass}')
    print(f'D2_ens    ({ba_name}): COMB_ens3={res_ev_arms[ba_name]["COMB_ens3"][0]["Amean"]:.4f} '
          f'FS_LDN3={res_ev_arms[ba_name]["FS_LDN3"][0]["Amean"]:.4f} -> PASS={d2_pass}')
    print(f'D3_ext    ({ba_name}): W15_2net={res_ev_arms[ba_name]["EXT_W15_2net"][0]["Amean"]:.4f} '
          f'VS_full3={res_ev_arms[ba_name]["EXT_VS_full3"][0]["Amean"]:.4f}', flush=True)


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
