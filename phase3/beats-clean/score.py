#!/usr/bin/env python
"""phase3/beats-clean: score clean BEATs runs alone and fused into X1f (README pre-registration).

    python phase3/beats-clean/score.py dev  [out]   # Stage A: dev only, picks rules/variants -> selection.json
    python phase3/beats-clean/score.py eval [out]   # Stage B: eval once (requires committed selection.json)

Run via run.sh (two independent processes until byte-identical; smartlab1 RAM guard).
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


eg = _imp('eg_score', os.path.join(REPO, 'synthesis', 'ensemble-g8', 'score.py'))
bt = _imp('bt_score', os.path.join(REPO, 'ablation', 'beats', 'score.py'))
fc, ge, sf = eg.fc, eg.ge, eg.sf
eb = ge.eb
ge.CACHE = os.path.join(HERE, 'results', 'vec_cache')

N = fc.N
MACH = list(ge.MACH)
TOL = eg.TOL
SEEDS = (2040, 2041, 2042)
RUNS = [f'BEATsASD_bt_clean_s{s}' for s in SEEDS]
EMB_CLEAN = os.path.join(HERE, 'results', 'emb')
EMB_EG8 = os.path.join(HERE, 'results', 'emb_eg8')
COMMITTED_EG8 = os.path.join(REPO, 'synthesis', 'ensemble-g8', 'scores', 'ensembles.csv')
G_SEEDS = tuple(range(2060, 2068))
S_SEEDS = (2060, 2061, 2062, 2063)
SINGLE_RULES = ('S0', 'K', 'zKp', 'S1p', 'C1b')
CAND_SINGLE = ('K', 'zKp', 'S1p', 'C1b')
ENS_CANDS = ('X1f_clean', 'X1f_clean_S1p', 'X1f_clean_C1b')
TIE = 0.05
BT_ARC_ZKP = {'dev': 90.80, 'eval': 92.26}
BT_ARC_R0 = {'dev': 77.69, 'eval': 77.49}


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def load_base(m):
    ge.check_meta(os.path.join(EMB_EG8, 'meta.npz'), m)
    go = [(fc.flat_path(EMB_EG8, f'{N}fc_nogain_s{s}', m), 'G') for s in G_SEEDS]
    sm = [(fc.flat_path(EMB_EG8, f'{N}fc_spec_s{s}', m), 'S') for s in S_SEEDS]
    bm = [(ge.dump_path(r), 'B') for r in fc.BEATS]
    gs12 = fc.ens_vector(go + sm, {'G': 1.0, 'S': 1.0})
    x1f = fc.ens_vector(go + sm + bm, {'G': 1.0, 'S': 1.0, 'B': 1.5})
    return gs12, x1f


def load_clean(m):
    ge.check_meta(os.path.join(EMB_CLEAN, 'meta.npz'), m)
    keys = ('tr_ce', 'tr_pre', 'tr_gmean', 'te_ce', 'te_pre', 'te_gmean')
    B, diag = {}, {}
    rule_keys = ('S0', 'K', 'zKp', 'zR0p', 'S1p', 'C1b')
    for r in RUNS:
        path = os.path.join(EMB_CLEAN, f'{r}.npz')
        a = bt.load_npz(path, keys)
        def _calc(a=a):
            d = bt.beats_rules(m, a)
            return np.stack([d[k] for k in rule_keys], axis=0)
        stacked, _ = sf.twice(_calc)
        rules = {k: stacked[i] for i, k in enumerate(rule_keys)}
        B[r] = rules
        trl = m['tr_label']
        ref_stds = [float(a['tr_ce'][(trl == c) & ~a['valid']].std()) for c in np.unique(trl)]
        diag[r] = dict(
            tr_ce_zero_frac=float((a['tr_ce'] == 0).mean()),
            tr_ce_min_id_std=float(min(ref_stds)),
            tr_ce_med_id_std=float(np.median(ref_stds)),
            max_abs_zR0p=float(np.max(np.abs(rules['zR0p']))),
            max_abs_S1p=float(np.max(np.abs(rules['S1p']))),
            max_abs_zKp=float(np.max(np.abs(rules['zKp']))),
        )
    return B, diag


def build_systems(gs12, x1f, B):
    V = {
        'GS12f': gs12,
        'X1f': x1f,
        'X1f_clean': gs12 + 1.5 * sum(B[r]['zKp'] for r in RUNS),
        'X1f_clean_S1p': gs12 + 1.5 * sum(B[r]['S1p'] for r in RUNS),
        'X1f_clean_C1b': gs12 + 1.5 * sum(B[r]['C1b'] for r in RUNS),
    }
    for i, r in enumerate(RUNS):
        V[f'X1f_clean_lite_B{i}'] = gs12 + 4.5 * B[r]['zKp']
    return V


def check_incumbents(ev, V, ds):
    committed = {(x['system'], x['dataset'], x['machine']): x
                 for x in csv.DictReader(open(COMMITTED_EG8, encoding='UTF-8'))}
    repro = {}
    for name in ('GS12f', 'X1f'):
        row, _ = fc.metrics(ev, V[name])
        cm = committed[(name, ds, 'all')]
        diff = abs(row['Amean'] - float(cm['Amean']))
        repro[name] = dict(Amean=row['Amean'], committed=float(cm['Amean']), abs_diff=diff)
        assert diff < TOL, f'ABORT: {name} {ds} differs from ensemble-g8 by {diff:.5f}'
    return repro


def score_table(ev, ds, B, V):
    s_rows, e_rows = [], []
    s_map, e_map = {}, {}
    for r in RUNS:
        for rule in SINGLE_RULES:
            row, per = fc.metrics(ev, B[r][rule])
            s_map[(r, rule)] = row
            s_rows.append([r, ds, rule, 'all'] + [f'{row[k]:.4f}' for k in fc.COLS])
            for mm in MACH:
                s_rows.append([r, ds, rule, mm] + [f'{per[mm][k]:.4f}' for k in fc.COLS])
    for name, v in V.items():
        row, per = fc.metrics(ev, v)
        e_map[name] = row
        e_rows.append([name, ds, 'all'] + [f'{row[k]:.4f}' for k in fc.COLS])
        for mm in MACH:
            e_rows.append([name, ds, mm] + [f'{per[mm][k]:.4f}' for k in fc.COLS])
    return s_rows, e_rows, s_map, e_map


def stage_dev(out):
    os.makedirs(out, exist_ok=True)
    m = ge.meta()
    gs12, x1f = load_base(m)
    B, diag = load_clean(m)
    V = build_systems(gs12, x1f, B)
    ev = ge.evaluator('dev')
    repro = check_incumbents(ev, V, 'dev')
    s_rows, e_rows, s_map, e_map = score_table(ev, 'dev', B, V)
    fc.write_csv(os.path.join(out, 'dev_singles.csv'), ['run', 'dataset', 'rule', 'machine', *fc.COLS], s_rows)
    fc.write_csv(os.path.join(out, 'dev_systems.csv'), ['system', 'dataset', 'machine', *fc.COLS], e_rows)

    single_means = {rule: float(np.mean([s_map[(r, rule)]['Amean'] for r in RUNS])) for rule in SINGLE_RULES}
    best_single = max(CAND_SINGLE, key=lambda rule: single_means[rule])
    ens_scores = {k: e_map[k]['Amean'] for k in ENS_CANDS}
    top_ens = max(ens_scores.values())
    if top_ens - ens_scores['X1f_clean'] <= TIE:
        best_ens = 'X1f_clean'
    else:
        best_ens = max(ENS_CANDS, key=lambda k: ens_scores[k])
    lite_scores = {f'B{i}': e_map[f'X1f_clean_lite_B{i}']['Amean'] for i in range(len(RUNS))}
    top_lite = max(lite_scores.values())
    best_lite = next(f'B{i}' for i in range(len(RUNS)) if top_lite - lite_scores[f'B{i}'] <= TIE)

    sel = dict(
        repro_dev=repro,
        ce_diagnostics=diag,
        single_dev_mean_Amean=single_means,
        best_single_rule=best_single,
        ens_dev_Amean=ens_scores,
        incumbent_dev_Amean={'GS12f': e_map['GS12f']['Amean'], 'X1f': e_map['X1f']['Amean']},
        best_ens=best_ens,
        lite_dev_Amean=lite_scores,
        best_lite=best_lite,
        dev_systems_sha256=sha256(os.path.join(out, 'dev_systems.csv')),
        dev_singles_sha256=sha256(os.path.join(out, 'dev_singles.csv')),
    )
    with open(os.path.join(out, 'selection.json'), 'w') as f:
        json.dump(sel, f, indent=2)
    print(json.dumps(sel, indent=2))


def stage_eval(out):
    sel_path = os.path.join(HERE, 'scores', 'selection.json')
    assert os.path.exists(sel_path), 'Run and commit Stage A (dev) first'
    sel = json.load(open(sel_path, encoding='UTF-8'))
    # Verify selection.json is committed in git before scoring eval
    st = subprocess.run(['git', 'status', '--porcelain', sel_path], capture_output=True, text=True, cwd=REPO).stdout
    assert not st.strip(), f'Commit {sel_path} before scoring eval:\n{st}'

    os.makedirs(out, exist_ok=True)
    m = ge.meta()
    gs12, x1f = load_base(m)
    B, diag = load_clean(m)
    V = build_systems(gs12, x1f, B)
    all_s_rows, all_e_rows, s_all, e_all, repro = [], [], {}, {}, {}
    for ds in ('dev', 'eval'):
        ev = ge.evaluator(ds)
        repro[ds] = check_incumbents(ev, V, ds)
        sr, er, sm, em = score_table(ev, ds, B, V)
        all_s_rows += sr
        all_e_rows += er
        s_all[ds], e_all[ds] = sm, em
    fc.write_csv(os.path.join(out, 'singles.csv'), ['run', 'dataset', 'rule', 'machine', *fc.COLS], all_s_rows)
    fc.write_csv(os.path.join(out, 'systems.csv'), ['system', 'dataset', 'machine', *fc.COLS], all_e_rows)

    best_ens = sel['best_ens']
    best_lite_name = f'X1f_clean_lite_{sel["best_lite"]}'
    pairs = list(dict.fromkeys([
        (best_ens, 'X1f'),
        ('X1f_clean', 'X1f'),
        (best_ens, 'GS12f'),
        (best_lite_name, 'X1f'),
        (best_lite_name, 'GS12f'),
    ]))
    boot = {}
    for ds in ('dev', 'eval'):
        ev = ge.evaluator(ds)
        boot[ds] = ge.paired_boot(ev, V, pairs)
    with open(os.path.join(out, 'bootstrap.json'), 'w') as f:
        json.dump(boot, f, indent=2)

    single_means = {ds: {rule: float(np.mean([s_all[ds][(r, rule)]['Amean'] for r in RUNS]))
                         for rule in SINGLE_RULES} for ds in ('dev', 'eval')}
    max_zR0p = max(d['max_abs_zR0p'] for d in diag.values())
    d1a = (single_means['dev']['zKp'] - BT_ARC_ZKP['dev'] >= 0.50 and
           single_means['eval']['zKp'] - BT_ARC_ZKP['eval'] >= 0.50)
    d1b = single_means['eval']['S0'] >= 88.0
    d1c = max_zR0p < 1e4
    ci_best_x1f = boot['eval'][f'{best_ens}-X1f']['mean_AUC_pAUC']
    ci_best_gs12 = boot['eval'][f'{best_ens}-GS12f']['mean_AUC_pAUC']
    d2 = bool(ci_best_x1f[1] > 0 and ci_best_gs12[1] > 0)

    dec = dict(
        repro=repro,
        ce_diagnostics=diag,
        single_means=single_means,
        picked=dict(best_single_rule=sel['best_single_rule'], best_ens=best_ens, best_lite=best_lite_name),
        systems={ds: {k: e_all[ds][k]['Amean'] for k in V} for ds in ('dev', 'eval')},
        D1=dict(a_zkp_gain_ge_050=bool(d1a), b_eval_r0_ge_88=bool(d1b), c_max_zR0p_lt_1e4=bool(d1c),
                max_abs_zR0p=max_zR0p, passed=bool(d1a and d1b and d1c)),
        D2=dict(best_ens=best_ens, eval_ci_vs_X1f=ci_best_x1f, eval_ci_vs_GS12f=ci_best_gs12, passed=d2),
        eval_ci_X1f_clean_vs_X1f=boot['eval']['X1f_clean-X1f']['mean_AUC_pAUC'],
        eval_ci_lite_vs_X1f=boot['eval'][f'{best_lite_name}-X1f']['mean_AUC_pAUC'],
    )
    with open(os.path.join(out, 'decisions.json'), 'w') as f:
        json.dump(dec, f, indent=2)
    print(json.dumps(dec, indent=2))


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else ''
    dest = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'scores')
    if stage == 'dev':
        stage_dev(dest)
    elif stage == 'eval':
        stage_eval(dest)
    else:
        sys.exit(__doc__)
