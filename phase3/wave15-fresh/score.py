#!/usr/bin/env python
"""phase3/wave15-fresh: Frozen-rule fresh-seed confirmation of Wave 1 & Wave 1.5 (scored ONCE).

    python phase3/wave15-fresh/score.py smoke           # verify syntax + pre-registration gate
    python phase3/wave15-fresh/score.py score [out_dir] # ONCE: evaluate all 9 fresh nets under frozen rules

Zero dev selection or hyperparameter tuning: every rule, weight (alpha=0.35 / 0.65, raw_w=1.0),
and decision criterion (C1-C5) is frozen in README.md before training starts.
Run via `bash phase3/wave15-fresh/run.sh score` (2-of-3 byte-identical replication).
"""
import csv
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


w15 = _imp('w15_score_fresh', os.path.join(REPO, 'phase3', 'wave15-fusion', 'score.py'))
bv2 = w15.bv2
ba = w15.ba
ge = w15.ge

MACH = w15.MACH
COLS = w15.COLS
N_BOOT = 2000
BOOT_SEED = 0
NOISE_FLOOR_ENS = 0.15

FS_G_RUNS = [f'SCLTFSTgramMFN_w15f_nogain_s{s}' for s in (2070, 2071, 2072, 2073)]
FS_S_RUNS = [f'SCLTFSTgramMFN_w15f_spec_s{s}' for s in (2070, 2071)]
FS_ALL = FS_G_RUNS + FS_S_RUNS
BT_ALL = [f'BEATsASD_w15f_bt_arc_s{s}' for s in (2070, 2071, 2072)]

FS_EMB = os.path.join(HERE, 'results', 'fs_emb')
BT_EMB = os.path.join(HERE, 'results', 'beats_emb')

# Exact frozen constants (pre-registered before training)
ALPHA_LEGACY = 4.5 / 28.5
ALPHA_D1 = 0.35
ALPHA_VS = 0.65
RAW_W6 = 1.0          # preserves exact 1/18 = 2/36 = 5.56% raw-to-neural weight ratio of 12-net COMB_ens
NTERMS_GS6 = 12.0     # 6 * 2
NTERMS_COMB6 = 19.0   # 6 * 3 + 1.0


def f4(x):
    return f'{float(x):.4f}'


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='UTF-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _git(*args):
    return subprocess.run(['git', '-C', REPO, *args], capture_output=True, text=True)


def assert_prereg_committed():
    rel = 'phase3/wave15-fresh/README.md'
    if _git('cat-file', '-e', f'HEAD:{rel}').returncode != 0:
        sys.exit(f'REFUSE: {rel} must be committed in HEAD before scoring')
    return _git('rev-parse', 'HEAD').stdout.strip()


def load_fresh_fs_member(run, splits, meta):
    """Load one fresh FS dump from FS_EMB using CRC-safe loader + range checks."""
    p_tr = os.path.join(FS_EMB, 'train', f'{run}.npz')
    tr = bv2.robust_load(p_tr)
    bv2.range_check_dump(tr, p_tr, ('ce', 'pre', 'gmean'))
    assert np.array_equal(tr['idx'], np.arange(len(meta['tr_label']))), (run, 'train idx mismatch')
    assert np.array_equal(np.round(tr['shifts'], 4), np.array([0.0, 0.01, -0.01])), (run, tr['shifts'])

    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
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
        p = os.path.join(FS_EMB, ds, f'{run}.npz')
        d = bv2.robust_load(p)
        bv2.range_check_dump(d, p, ('ce', 'pre', 'gmean'))
        loc = pos[d['idx']]
        assert (loc >= 0).all() and not filled[loc].any(), (run, ds)
        for k in ('ce', 'pre', 'gmean'):
            te[k][loc] = d[k]
        filled[loc] = True
    assert filled.all(), (run, int((~filled).sum()))
    return tr, te, te_indices


def compute_fresh_fs(meta, splits=('dev', 'eval')):
    """Compute frozen Wave-1 from-scratch vectors for all 6 fresh FS runs."""
    n_total = len(meta['te_label'])
    tr_label = meta['tr_label']
    te_indices = np.concatenate([np.where(meta['te_dataset'] == ds)[0] for ds in splits])
    te_label = meta['te_label'][te_indices]

    raw_npz = bv2.load_raw_mel(meta)
    raw_maha = w15.compute_raw_mel_maha(raw_npz, tr_label, te_label, te_indices)
    z_raw_maha = bv2.calibrate_term(raw_maha, te_label, 'CAL1_logce', is_ce=False)

    s_gs6 = np.zeros(len(te_indices), dtype=np.float64)
    s_ldn6 = np.zeros(len(te_indices), dtype=np.float64)
    s_comb6 = RAW_W6 * z_raw_maha
    c1t_sub, comb_s_sub = {}, {}

    for run in FS_ALL:
        print(f'  [fresh FS] {run}', flush=True)
        tr, te, idx_chk = load_fresh_fs_member(run, splits, meta)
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

        k_s0 = bv2.compute_all_geos(
            tr_pre0, te_pre0, tr_label, te_label, bank_mask, ('GEO0_1nn', 'GEO2_ldn_ratio')
        )
        k_tta = bv2.compute_all_geos(
            tr_preT, te_preT, tr_label, te_label, bank_mask, ('GEO0_1nn', 'GEO2_ldn_ratio')
        )
        g_geos = bv2.compute_all_geos(
            tr['gmean'].astype(np.float64),
            te['gmean'].astype(np.float64),
            tr_label,
            te_label,
            bank_mask,
            ('GEO0_1nn', 'GEO2_ldn_ratio'),
        )

        z_r0_s0 = bv2.calibrate_term((te_ce0, r0_s0_ref), te_label, 'CAL0', is_ce=True)
        z_k0_1nn = bv2.calibrate_term(k_s0['GEO0_1nn'], te_label, 'CAL0', is_ce=False)
        z_k0_ldn = bv2.calibrate_term(k_s0['GEO2_ldn_ratio'], te_label, 'CAL0', is_ce=False)

        z_r0_tta = bv2.calibrate_term((te_ceT, r0_tta_ref), te_label, 'CAL0', is_ce=True)
        z_kT_1nn = bv2.calibrate_term(k_tta['GEO0_1nn'], te_label, 'CAL0', is_ce=False)
        z_g_1nn = bv2.calibrate_term(g_geos['GEO0_1nn'], te_label, 'CAL0', is_ce=False)

        z_r0_log = bv2.calibrate_term((te_ceT, r0_tta_ref), te_label, 'CAL1_logce', is_ce=True)
        z_kT_ldn = bv2.calibrate_term(k_tta['GEO2_ldn_ratio'], te_label, 'CAL1_logce', is_ce=False)
        z_g_ldn = bv2.calibrate_term(g_geos['GEO2_ldn_ratio'], te_label, 'CAL1_logce', is_ce=False)

        s_gs6 += z_r0_s0 + z_k0_1nn
        s_ldn6 += z_r0_s0 + z_k0_ldn
        mem_comb = z_r0_log + z_kT_ldn + z_g_ldn
        s_comb6 += mem_comb
        if run in FS_G_RUNS:
            c1t_sub[run] = z_r0_tta + z_kT_1nn + z_g_1nn
            comb_s_sub[run] = mem_comb
        del tr, te

    def _expand(sub):
        full = np.full(n_total, np.nan, dtype=np.float64)
        full[te_indices] = sub
        return full

    return {
        'GS6_fresh': _expand(s_gs6),
        'FS_LDN6_fresh': _expand(s_ldn6),
        'COMB_ens6_fresh': _expand(s_comb6),
        'C1T_seeds': {r: _expand(v) for r, v in c1t_sub.items()},
        'COMB_single_seeds': {r: _expand(v) for r, v in comb_s_sub.items()},
    }


def compute_fresh_beats(meta, splits=('dev', 'eval')):
    """Compute exact Lmulti B6_adabeam_k5 and zKp for the 3 fresh BEATs runs (GPU-checksum guarded)."""
    old_emb_dir = ba.EMB_DIR
    ba.EMB_DIR = BT_EMB
    try:
        sel_mask = np.isin(meta['te_dataset'], list(splits))
        active_ids = sorted(int(c) for c in np.unique(meta['te_label'][sel_mask]))
        b6_seeds, zkp_seeds, stats = {}, {}, {}
        for r in BT_ALL:
            print(f'  [fresh BEATs] {r} (Lmulti B6_adabeam_k5 + zKp)', flush=True)
            b6_v, zk_v, st = w15.compute_beats_b6_one(r, 'finetuned', 'Lmulti', meta, active_ids)
            b6_seeds[r] = b6_v
            zkp_seeds[r] = zk_v
            stats[r] = st
    finally:
        ba.EMB_DIR = old_emb_dir
    print(f'fresh BEATs read stats: {stats}', flush=True)
    return {
        'b6_seeds': b6_seeds,
        'zkp_seeds': zkp_seeds,
        'B3_arc_fresh': np.mean([b6_seeds[r] for r in BT_ALL], axis=0),
        'B1_arc_fresh': b6_seeds[BT_ALL[0]],
        'B3_zKp_fresh': np.mean([zkp_seeds[r] for r in BT_ALL], axis=0),
    }


def stage_smoke():
    head = assert_prereg_committed()
    meta = w15.load_aligned_meta()
    raw = bv2.load_raw_mel(meta)
    print(f'SMOKE OK: HEAD={head[:7]}, meta aligned, raw_mel={raw["tr_mel_mean"].shape}, 9 fresh run names ready.')


def stage_score(out_dir):
    head = assert_prereg_committed()
    os.makedirs(out_dir, exist_ok=True)
    # Check all fresh dumps exist and meta matches
    fresh_meta = bv2.robust_load(os.path.join(FS_EMB, 'meta.npz'))
    ge.check_meta(ba.OLD_META, fresh_meta)
    for r in BT_ALL:
        assert os.path.exists(os.path.join(BT_EMB, r, 'DONE')), f'missing BEATs DONE: {r}'

    fs_f = compute_fresh_fs(fresh_meta, ('dev', 'eval'))
    bt_f = compute_fresh_beats(fresh_meta, ('dev', 'eval'))

    # Also compute existing 12-net FS vectors for descriptive semi-fresh (12 existing FS + 3 fresh BEATs) check
    fs_old = w15.compute_fs_vectors(fresh_meta, ('dev', 'eval'))

    sys_hdr = ['track', 'freshness', 'system', 'dataset', *COLS]
    mach_hdr = ['track', 'freshness', 'system', 'dataset', 'machine', *COLS]
    seed_hdr = ['group', 'seed_run', 'dataset', *COLS]
    sys_rows, mach_rows, seed_rows = [], [], []
    by_ds = {}

    for ds in ('dev', 'eval'):
        ev = bv2.SplitEvaluator(fresh_meta, ds)
        sl = ev.sel

        # 100% Fresh vectors
        v = {
            'GS6_fresh': fs_f['GS6_fresh'][sl],
            'FS_LDN6_fresh': fs_f['FS_LDN6_fresh'][sl],
            'COMB_ens6_fresh': fs_f['COMB_ens6_fresh'][sl],
            'B3_arc_fresh': bt_f['B3_arc_fresh'][sl],
            'B1_arc_fresh': bt_f['B1_arc_fresh'][sl],
            'X1f6_fresh': w15.fuse(fs_f['GS6_fresh'][sl], NTERMS_GS6, bt_f['B3_zKp_fresh'][sl], ALPHA_LEGACY),
            'W15_full6_fresh': w15.fuse(fs_f['COMB_ens6_fresh'][sl], NTERMS_COMB6, bt_f['B3_arc_fresh'][sl], ALPHA_D1),
            'W15_lite6_fresh': w15.fuse(fs_f['COMB_ens6_fresh'][sl], NTERMS_COMB6, bt_f['B1_arc_fresh'][sl], ALPHA_D1),
            'VS_full6_fresh': w15.fuse(fs_f['FS_LDN6_fresh'][sl], NTERMS_GS6, bt_f['B3_arc_fresh'][sl], ALPHA_VS),
            'VS_lite6_fresh': w15.fuse(fs_f['FS_LDN6_fresh'][sl], NTERMS_GS6, bt_f['B1_arc_fresh'][sl], ALPHA_VS),
            # Semi-fresh descriptive checks (existing 12 FS + 3 fresh BEATs)
            'W15_full12_semifresh': w15.fuse(fs_old['FS_COMB'][sl], 38.0, bt_f['B3_arc_fresh'][sl], ALPHA_D1),
            'VS_full12_semifresh': w15.fuse(fs_old['FS_LDN'][sl], 24.0, bt_f['B3_arc_fresh'][sl], ALPHA_VS),
            'VS_lite12_semifresh': w15.fuse(fs_old['FS_LDN'][sl], 24.0, bt_f['B1_arc_fresh'][sl], ALPHA_VS),
        }

        track_meta = {
            'GS6_fresh': ('from_scratch', 'fresh'),
            'FS_LDN6_fresh': ('from_scratch', 'fresh'),
            'COMB_ens6_fresh': ('from_scratch', 'fresh'),
            'B3_arc_fresh': ('external', 'fresh'),
            'B1_arc_fresh': ('external', 'fresh'),
            'X1f6_fresh': ('external', 'fresh'),
            'W15_full6_fresh': ('external', 'fresh'),
            'W15_lite6_fresh': ('external', 'fresh'),
            'VS_full6_fresh': ('external', 'fresh'),
            'VS_lite6_fresh': ('external', 'fresh'),
            'W15_full12_semifresh': ('external', 'semi_fresh'),
            'VS_full12_semifresh': ('external', 'semi_fresh'),
            'VS_lite12_semifresh': ('external', 'semi_fresh'),
        }

        res = {}
        for name, vec in v.items():
            ov, per = ev.evaluate(vec)
            res[name] = (ov, per)
            tr, fr = track_meta[name]
            sys_rows.append([tr, fr, name, ds, *[f4(ov[c]) for c in COLS]])
            mach_rows.append([tr, fr, name, ds, 'all', *[f4(ov[c]) for c in COLS]])
            for m in MACH:
                mach_rows.append([tr, fr, name, ds, m, *[f4(per[m][c]) for c in COLS]])

        # Seed-mean groups
        c1t_list = [ev.evaluate(fs_f['C1T_seeds'][r][sl]) for r in FS_G_RUNS]
        cs_list = [ev.evaluate(fs_f['COMB_single_seeds'][r][sl]) for r in FS_G_RUNS]
        zkp_list = [ev.evaluate(bt_f['zkp_seeds'][r][sl]) for r in BT_ALL]
        b6_list = [ev.evaluate(bt_f['b6_seeds'][r][sl]) for r in BT_ALL]
        w15_l3_vecs = [w15.fuse(fs_f['COMB_ens6_fresh'][sl], NTERMS_COMB6, bt_f['b6_seeds'][r][sl], ALPHA_D1) for r in BT_ALL]
        vs_l3_vecs = [w15.fuse(fs_f['FS_LDN6_fresh'][sl], NTERMS_GS6, bt_f['b6_seeds'][r][sl], ALPHA_VS) for r in BT_ALL]
        w15_l3_list = [ev.evaluate(x) for x in w15_l3_vecs]
        vs_l3_list = [ev.evaluate(x) for x in vs_l3_vecs]

        twonet_vecs = [
            w15.fuse(fs_f['COMB_single_seeds'][gr][sl], 3.0, bt_f['b6_seeds'][br][sl], ALPHA_D1)
            for gr in FS_G_RUNS for br in BT_ALL
        ]
        twonet_list = [ev.evaluate(x) for x in twonet_vecs]

        for grp, rnames, rlist, tr in [
            ('C1T_fresh', FS_G_RUNS, c1t_list, 'from_scratch'),
            ('COMB_single_fresh', FS_G_RUNS, cs_list, 'from_scratch'),
            ('B_zKp_fresh', BT_ALL, zkp_list, 'external'),
            ('B6_arc_1net_fresh', BT_ALL, b6_list, 'external'),
            ('W15_lite6_3seed_mean', BT_ALL, w15_l3_list, 'external'),
            ('VS_lite6_3seed_mean', BT_ALL, vs_l3_list, 'external'),
        ]:
            for rn, (ov, _) in zip(rnames, rlist):
                seed_rows.append([grp, rn, ds, *[f4(ov[c]) for c in COLS]])
            ov_m, per_m = bv2.mean_metrics(rlist)
            res[grp] = (ov_m, per_m)
            sys_rows.append([tr, 'fresh', grp, ds, *[f4(ov_m[c]) for c in COLS]])
            mach_rows.append([tr, 'fresh', grp, ds, 'all', *[f4(ov_m[c]) for c in COLS]])
            for m in MACH:
                mach_rows.append([tr, 'fresh', grp, ds, m, *[f4(per_m[m][c]) for c in COLS]])

        ov_2n, per_2n = bv2.mean_metrics(twonet_list)
        res['W15_2net_fresh'] = (ov_2n, per_2n)
        sys_rows.append(['external', 'fresh', 'W15_2net_fresh', ds, *[f4(ov_2n[c]) for c in COLS]])
        mach_rows.append(['external', 'fresh', 'W15_2net_fresh', ds, 'all', *[f4(ov_2n[c]) for c in COLS]])
        for m in MACH:
            mach_rows.append(['external', 'fresh', 'W15_2net_fresh', ds, m, *[f4(per_2n[m][c]) for c in COLS]])

        by_ds[ds] = dict(
            ev=ev, v=v, res=res,
            c1t_list=c1t_list, cs_list=cs_list, zkp_list=zkp_list, b6_list=b6_list,
            w15_l3_vecs=w15_l3_vecs, vs_l3_vecs=vs_l3_vecs, twonet_vecs=twonet_vecs,
        )

    write_csv(os.path.join(out_dir, 'systems.csv'), sys_hdr, sys_rows)
    write_csv(os.path.join(out_dir, 'machines.csv'), mach_hdr, mach_rows)
    write_csv(os.path.join(out_dir, 'seeds.csv'), seed_hdr, seed_rows)

    # Paired 2,000-draw stratified clip bootstrap on EVAL
    ev_pack = by_ds['eval']
    sl_e = ev_pack['ev'].sel
    groups_ev = {
        'C1T_fresh': [fs_f['C1T_seeds'][r][sl_e] for r in FS_G_RUNS],
        'COMB_single_fresh': [fs_f['COMB_single_seeds'][r][sl_e] for r in FS_G_RUNS],
        'B_zKp_fresh': [bt_f['zkp_seeds'][r][sl_e] for r in BT_ALL],
        'B6_arc_1net_fresh': [bt_f['b6_seeds'][r][sl_e] for r in BT_ALL],
        'GS6_fresh': [ev_pack['v']['GS6_fresh']],
        'FS_LDN6_fresh': [ev_pack['v']['FS_LDN6_fresh']],
        'COMB_ens6_fresh': [ev_pack['v']['COMB_ens6_fresh']],
        'X1f6_fresh': [ev_pack['v']['X1f6_fresh']],
        'W15_full6_fresh': [ev_pack['v']['W15_full6_fresh']],
        'W15_lite6_fresh': [ev_pack['v']['W15_lite6_fresh']],
        'W15_lite6_3seed_mean': ev_pack['w15_l3_vecs'],
        'VS_full6_fresh': [ev_pack['v']['VS_full6_fresh']],
        'VS_lite6_fresh': [ev_pack['v']['VS_lite6_fresh']],
        'VS_lite6_3seed_mean': ev_pack['vs_l3_vecs'],
        'W15_2net_fresh': ev_pack['twonet_vecs'],
    }
    pairs = [
        ('COMB_single_fresh', 'C1T_fresh'),
        ('B6_arc_1net_fresh', 'B_zKp_fresh'),
        ('COMB_ens6_fresh', 'GS6_fresh'),
        ('FS_LDN6_fresh', 'GS6_fresh'),
        ('W15_full6_fresh', 'X1f6_fresh'),
        ('W15_full6_fresh', 'COMB_ens6_fresh'),
        ('W15_full6_fresh', 'B6_arc_1net_fresh'),
        ('W15_lite6_fresh', 'X1f6_fresh'),
        ('W15_lite6_fresh', 'COMB_ens6_fresh'),
        ('W15_lite6_fresh', 'W15_full6_fresh'),
        ('W15_lite6_3seed_mean', 'X1f6_fresh'),
        ('W15_lite6_3seed_mean', 'COMB_ens6_fresh'),
        ('W15_lite6_3seed_mean', 'W15_full6_fresh'),
        ('VS_full6_fresh', 'X1f6_fresh'),
        ('VS_full6_fresh', 'FS_LDN6_fresh'),
        ('VS_full6_fresh', 'GS6_fresh'),
        ('VS_lite6_3seed_mean', 'X1f6_fresh'),
        ('W15_2net_fresh', 'COMB_single_fresh'),
        ('W15_2net_fresh', 'B6_arc_1net_fresh'),
    ]
    print(f'running {N_BOOT}-draw paired clip bootstrap on {len(pairs)} pairs...', flush=True)
    boot = w15.paired_bootstrap(ev_pack['ev'], groups_ev, pairs, n_boot=N_BOOT, seed=BOOT_SEED)
    with open(os.path.join(out_dir, 'bootstrap.json'), 'w', encoding='UTF-8') as f:
        json.dump(dict(n_boot=N_BOOT, seed=BOOT_SEED, pairs=boot), f, indent=2, sort_keys=True)

    # Evaluate pre-registered C1-C5 clean confirmation verdicts
    er = ev_pack['res']
    c1_seed_d = [ev_pack['cs_list'][i][0]['Amean'] - ev_pack['c1t_list'][i][0]['Amean'] for i in range(len(FS_G_RUNS))]
    c2_seed_d = [ev_pack['b6_list'][i][0]['Amean'] - ev_pack['zkp_list'][i][0]['Amean'] for i in range(len(BT_ALL))]

    def _ok(k):
        return boot[k]['Amean'][1] > 0.0 and boot[k]['Amean_perID'][0] > 0.0

    c1_pass = bool(_ok('COMB_single_fresh-C1T_fresh') and sum(d > 0 for d in c1_seed_d) >= 3)
    c2_pass = bool(
        boot['B6_arc_1net_fresh-B_zKp_fresh']['Amean'][0] >= 2.0
        and _ok('B6_arc_1net_fresh-B_zKp_fresh')
        and sum(d > 0 for d in c2_seed_d) == 3
    )
    c3_pass = bool(_ok('COMB_ens6_fresh-GS6_fresh'))
    c4_pass = bool(
        _ok('W15_full6_fresh-X1f6_fresh')
        and _ok('W15_full6_fresh-COMB_ens6_fresh')
        and _ok('W15_full6_fresh-B6_arc_1net_fresh')
        and boot['W15_lite6_fresh-X1f6_fresh']['Amean'][1] > 0.0
        and boot['W15_lite6_fresh-COMB_ens6_fresh']['Amean'][1] > 0.0
        and boot['W15_lite6_3seed_mean-X1f6_fresh']['Amean'][1] > 0.0
        and boot['W15_lite6_3seed_mean-COMB_ens6_fresh']['Amean'][1] > 0.0
        and (er['W15_lite6_fresh'][0]['Amean'] - er['W15_full6_fresh'][0]['Amean'] >= -NOISE_FLOOR_ENS)
        and (er['W15_lite6_3seed_mean'][0]['Amean'] - er['W15_full6_fresh'][0]['Amean'] >= -NOISE_FLOOR_ENS)
    )
    vs_valve_ok = bool(er['VS_full6_fresh'][1]['valve']['Amean'] >= er['GS6_fresh'][1]['valve']['Amean'] - 0.15)
    c5_pass = bool(
        boot['VS_full6_fresh-X1f6_fresh']['Amean'][1] > 0.0
        and boot['VS_full6_fresh-FS_LDN6_fresh']['Amean'][1] > 0.0
        and vs_valve_ok
        and er['W15_2net_fresh'][0]['Amean'] > er['COMB_single_fresh'][0]['Amean']
        and er['W15_2net_fresh'][0]['Amean'] > er['B6_arc_1net_fresh'][0]['Amean']
        and er['W15_2net_fresh'][0]['Amean_perID'] > er['COMB_single_fresh'][0]['Amean_perID']
        and er['W15_2net_fresh'][0]['Amean_perID'] > er['B6_arc_1net_fresh'][0]['Amean_perID']
    )

    decisions = dict(
        prereg_commit=head,
        C1_single_fs=dict(pass_=c1_pass, eval=er['COMB_single_fresh'][0], ci=boot['COMB_single_fresh-C1T_fresh']['Amean'], seed_deltas=[round(x, 4) for x in c1_seed_d]),
        C2_single_beats=dict(pass_=c2_pass, eval=er['B6_arc_1net_fresh'][0], ci=boot['B6_arc_1net_fresh-B_zKp_fresh']['Amean'], seed_deltas=[round(x, 4) for x in c2_seed_d]),
        C3_ens_fs=dict(pass_=c3_pass, eval=er['COMB_ens6_fresh'][0], ci=boot['COMB_ens6_fresh-GS6_fresh']['Amean']),
        C4_w15_fusion=dict(
            pass_=c4_pass,
            full_eval=er['W15_full6_fresh'][0],
            lite_s2070_eval=er['W15_lite6_fresh'][0],
            lite_3seed_eval=er['W15_lite6_3seed_mean'][0],
            ci_vs_X1f6=boot['W15_full6_fresh-X1f6_fresh']['Amean'],
            ci_vs_COMB6=boot['W15_full6_fresh-COMB_ens6_fresh']['Amean'],
            ci_vs_B6=boot['W15_full6_fresh-B6_arc_1net_fresh']['Amean'],
        ),
        C5_valvesafe_and_2net=dict(
            pass_=c5_pass,
            vs_full_eval=er['VS_full6_fresh'][0],
            vs_lite_3seed_eval=er['VS_lite6_3seed_mean'][0],
            vs_full_valve=er['VS_full6_fresh'][1]['valve']['Amean'],
            gs6_valve=er['GS6_fresh'][1]['valve']['Amean'],
            vs_valve_ok=vs_valve_ok,
            twonet_eval=er['W15_2net_fresh'][0],
        ),
        semifresh_12plus3=dict(
            W15_full12=er['W15_full12_semifresh'][0],
            VS_full12=er['VS_full12_semifresh'][0],
            VS_lite12=er['VS_lite12_semifresh'][0],
        ),
    )
    with open(os.path.join(out_dir, 'decisions.json'), 'w', encoding='UTF-8') as f:
        json.dump(decisions, f, indent=2, sort_keys=True)

    print('\n=== CLEAN FRESH-SEED CONFIRMATION (EVAL, SCORED ONCE) ===')
    for k in ('C1_single_fs', 'C2_single_beats', 'C3_ens_fs', 'C4_w15_fusion', 'C5_valvesafe_and_2net'):
        print(f'  {k:24s}: PASS={decisions[k]["pass_"]}')


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('smoke', 'score'):
        sys.exit('usage: score.py smoke | score [out_dir]')
    if sys.argv[1] == 'smoke':
        stage_smoke()
    else:
        out_dir = sys.argv[2] if len(sys.argv) >= 3 else os.path.join(HERE, 'scores')
        stage_score(out_dir)


if __name__ == '__main__':
    main()
