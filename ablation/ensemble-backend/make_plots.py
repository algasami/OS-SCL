#!/usr/bin/env python
"""Figures for ensemble-backend.

Run from the repo root:
    /home/f74134118/anaconda3/bin/python ablation/ensemble-backend/make_plots.py

Reads scores/ only (summary.csv, ensemble_curve.csv, bootstrap.json,
rule_metrics.csv). A figure whose inputs are missing is skipped, not fatal.
Palette follows the repo's make_plots.py files (max 3 categorical slots:
blue #2a78d6, orange #eb6834, aqua #1baf7a with dark-ink direct labels);
single models and the paper are references and stay achromatic.
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BAND = '#efeeea'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
AQUA = '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
PAPER_DEV = {'AUC': 95.71, 'pAUC': 90.23, 'mAUC': 91.23}
PAPER_EVAL_MEAN = 93.22
PAPER_MACH = {'fan': 98.41, 'pump': 96.25, 'slider': 99.63, 'ToyCar': 96.55,
              'ToyConveyor': 83.56, 'valve': 99.85}
RELU = [f'SCLTFSTgramMFN_tfl_relu_max_s{s}' for s in (2024, 2025, 2026, 2027)]

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def save(fig, name):
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.relpath(out))


def read(name):
    path = os.path.join(SCORES, name)
    if not os.path.exists(path):
        print(f'skip: {name} missing')
        return None
    if name.endswith('.json'):
        return json.load(open(path))
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def summary_lookup(rows):
    return {(r['system'], r['dataset'], r['rule']): r for r in rows}


def fmt_delta(v, decimals=2):
    sign = '+' if v >= 0 else '\u2212'
    return f'{sign}{abs(v):.{decimals}f}'


def paper_line(ax, y, text):
    ax.axhline(y, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.annotate(text, (1.0, y), xycoords=('axes fraction', 'data'), xytext=(-4, 4),
                textcoords='offset points', ha='right', fontsize=8, color=INK)


def fig1_size(curve, summ):
    rows = [r for r in curve if r['rule'] == 'E1']
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    panels = [('dev', 'AUC', 'dev: overall AUC', PAPER_DEV['AUC'], 'paper 95.71'),
              ('eval', 'mean_AUC_pAUC', 'eval: mean of AUC and pAUC (the paper\'s eval number)',
               PAPER_EVAL_MEAN, 'paper 93.22')]
    for ax, (ds, key, title, pap, plab) in zip(axes, panels):
        rr = [r for r in rows if r['dataset'] == ds]
        rng = np.random.default_rng(0)
        for r in rr:
            ax.scatter(int(r['n']) + rng.uniform(-0.18, 0.18), float(r[key]), s=9, color=MUTED,
                       alpha=0.45, lw=0, zorder=2)
        ns = range(1, 9)
        means = [np.mean([float(r[key]) for r in rr if int(r['n']) == n]) for n in ns]
        assert all(means[i] < means[i + 1] for i in range(len(means) - 1)), f'{ds} mean not rising'
        ax.plot(ns, means, color=INK_2, lw=2, zorder=3, marker='o', ms=4)
        ax.annotate('mean over all subsets', xy=(6, means[5]), xytext=(0.97, 0.12),
                    textcoords='axes fraction', ha='right', fontsize=8, color=INK_2,
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
        head = float(summ[('relu4', ds, 'E1')][key])
        assert head > pap, f'E1[relu4] {ds} {key}={head} not above paper {pap}'
        ax.scatter([4], [head], s=70, color=BLUE, edgecolor=SURFACE, lw=1.8, zorder=5)
        ax.annotate(f'E1[relu4] {head:.2f}', (4, head), xytext=(-10, 0), textcoords='offset points',
                    ha='right', va='center', fontsize=8.5, color=INK,
                    bbox=dict(boxstyle='round,pad=0.15', fc=SURFACE, ec='none', alpha=0.85))
        paper_line(ax, pap, plab)
        ax.set_xticks(list(ns))
        ax.set_xlabel('models in the ensemble (n)')
        ax.grid(axis='y')
        ax.set_title(title, loc='left', fontsize=9.5, color=INK)
    axes[0].set_ylabel('score (%)')
    fig.suptitle('Every added model raises the mean score; four seeds of the paper\'s model '
                 'clear its dev AUC and eval number',
                 x=0.06, y=1.09, ha='left', fontsize=11, color=INK)
    fig.text(0.06, 1.01, 'Grey dots: every subset of the 8 checkpoints (E1, per-ID z-scored R0). '
             'Blue: the pre-registered headline, the 4 relu_max seeds.', fontsize=8.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig1_ensemble_size.png')


def fig2_machines(summ):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    for ax, ds in zip(axes, ['dev', 'eval']):
        y = np.arange(len(MACH))
        single = [np.mean([float(summ[(r, ds, 'S0')][m]) for r in RELU]) for m in MACH]
        ens = [float(summ[('relu4', ds, 'E1')][m]) for m in MACH]
        for i in range(len(MACH)):
            ax.plot([single[i], ens[i]], [y[i], y[i]], color=GRID, lw=2.5, zorder=1)
        ax.scatter(single, y, s=40, color=INK_2, edgecolor=SURFACE, lw=1.2, zorder=3,
                   label='single model (mean of 4 relu_max)')
        ax.scatter(ens, y, s=55, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=4, label='E1[relu4]')
        if ds == 'dev':
            ax.scatter([PAPER_MACH[m] for m in MACH], y, s=70, marker='|', color=INK, lw=1.8, zorder=5,
                       label='paper')
            deltas = [ens[i] - single[i] for i in range(len(MACH))]
            assert MACH[int(np.argmax(deltas))] == 'ToyConveyor'
        else:
            assert ens[MACH.index('valve')] < single[MACH.index('valve')]
        ax.set_yticks(y, MACH)
        ax.invert_yaxis()
        ax.set_xscale('function', functions=(lambda v: -np.log(100.5 - v), lambda v: 100.5 - np.exp(-v)))
        ax.set_xticks([80, 85, 90, 95, 98, 99, 100])
        ax.set_xlim(78, 100.2)
        ax.grid(axis='x')
        ax.set_xlabel('machine AUC (%)  —  axis stretched near 100')
        ax.set_title(f'{ds}' + ('' if ds == 'dev' else '  (the paper gives no per-machine eval AUC)'),
                     loc='left', fontsize=9.5, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.06, 1.0), ncol=3, fontsize=8.5)
    d = summ[('relu4', 'dev', 'E1')]
    pump_gap = PAPER_MACH['pump'] - float(d['pump'])
    assert pump_gap > 1.0
    fig.suptitle(f'On dev the ensemble gains most on ToyConveyor; pump stays '
                 f'{pump_gap:.1f} below the paper',
                 x=0.06, y=1.16, ha='left', fontsize=11, color=INK)
    fig.text(0.06, 1.075, 'On eval, pooled valve AUC drops although every valve ID improves: held-out '
             'z-statistics (~44 clips per ID) mis-scale the IDs against each other.',
             fontsize=8.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig2_per_machine.png')


def fig3_fusion(summ):
    runs = RELU + [r.replace('relu_max', 'linear_avg') for r in RELU]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    for ax, ds in zip(axes, ['dev', 'eval']):
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.axhspan(0, 0.2, color=BAND, lw=0, zorder=0)
        x = np.arange(len(runs))
        s1 = [float(summ[(r, ds, 'S1')]['AUC']) - float(summ[(r, ds, 'S0')]['AUC']) for r in runs]
        s1p = [float(summ[(r, ds, 'S1p')]['AUC']) - float(summ[(r, ds, 'S0')]['AUC']) for r in runs]
        ax.scatter(x - 0.12, s1, s=46, color=BLUE, edgecolor=SURFACE, lw=1.4, zorder=3,
                   label='S1: statistics from held-out clips (pre-registered)')
        ax.scatter(x + 0.12, s1p, s=46, color=ORANGE, edgecolor=SURFACE, lw=1.4, zorder=3,
                   label='S1′: statistics from training clips (sensitivity)')
        ax.set_xticks(x, [r.split('tfl_')[1].replace('_s', '\ns') for r in runs], fontsize=7.5)
        ax.grid(axis='y')
        pos = sum(v > 0 for v in s1)
        posp = sum(v > 0 for v in s1p)
        assert posp == len(runs), f'{ds} S1p not positive in all cells'
        assert pos < len(runs), f'{ds} S1 unexpectedly positive in all cells'
        ax.set_title(f'{ds}: S1 positive {pos}/8, S1′ positive {posp}/8', loc='left', fontsize=9.5, color=INK)
    axes[0].set_ylabel('fusion − R0, overall AUC (points)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.06, 1.0), ncol=2, fontsize=8.5)
    fig.suptitle('Fusing R0 with kNN: inconsistent with held-out statistics, '
                 'positive in every cell with training-clip statistics',
                 x=0.06, y=1.16, ha='left', fontsize=11, color=INK)
    fig.text(0.06, 1.075, 'Shaded band: 0 to +0.2, the D3 adoption threshold for the mean. '
             'Each pair of dots is one checkpoint scored three ways.', fontsize=8.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig3_fusion_delta.png')


def fig4_vs_paper(boot):
    items = [('dev', 'E1_AUC', 'dev AUC', PAPER_DEV['AUC']),
             ('dev', 'E1_pAUC', 'dev pAUC', PAPER_DEV['pAUC']),
             ('dev', 'E1_mAUC', 'dev mAUC', PAPER_DEV['mAUC']),
             ('eval', 'E1_mean_AUC_pAUC', 'eval mean(AUC, pAUC)', PAPER_EVAL_MEAN)]
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.4))
    n_above = 0
    for ax, (ds, key, lab, pap) in zip(axes, items):
        pt, lo, hi = boot[ds][key]
        n_above += pt > pap
        assert lo <= pap <= hi, f'{lab} CI [{lo}, {hi}] excludes paper {pap}'
        ax.plot([0, 0], [lo, hi], color=BLUE, lw=2.2, solid_capstyle='round', zorder=3)
        ax.scatter([0], [pt], s=60, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=4)
        ax.annotate(f'{pt:.2f}\n[{lo:.2f}, {hi:.2f}]', (0, pt), xytext=(-10, 0), textcoords='offset points',
                    ha='right', va='center', fontsize=8, color=INK)
        ax.axhline(pap, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.annotate(f'paper {pap:.2f}', (0.98, pap), xycoords=('axes fraction', 'data'), xytext=(0, 4),
                    textcoords='offset points', ha='right', fontsize=8, color=INK)
        pad = 0.25 * (hi - lo)
        ax.set_ylim(min(lo, pap) - pad, max(hi, pap) + pad)
        ax.set_xlim(-1.3, 0.9)
        ax.set_xticks([])
        ax.grid(axis='y')
        ax.set_title(lab, loc='left', fontsize=9.5, color=INK)
    fig.suptitle(f'E1[relu4] exceeds the paper on {n_above} of 4 numbers by point estimate; '
                 'every 95% interval still includes the paper\'s value',
                 x=0.06, y=1.13, ha='left', fontsize=11, color=INK)
    fig.text(0.06, 1.03, 'Stratified bootstrap over test clips (2000 draws): test-set sampling only, '
             'not seed variance. Each panel has its own scale.', fontsize=8.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig4_vs_paper.png')


def fig5_rules_and_valve(summ, rule_rows):
    comps = [('relu4', 'relu4 (4× paper)'),
             ('lin4', 'lin4 (4× linear)'),
             ('mix8', 'mix8 (all 8)')]
    rules = [('E0', 'E0'), ('E1', 'E1'), ('E1p', 'E1′'), ('E2', 'E2')]

    # Assertions for left panel (eval ordering across all 3 compositions)
    eval_e1p_gains = []
    eval_e2_gains = []
    for comp, _ in comps:
        e0 = float(summ[(comp, 'eval', 'E0')]['AUC'])
        e1 = float(summ[(comp, 'eval', 'E1')]['AUC'])
        e1p = float(summ[(comp, 'eval', 'E1p')]['AUC'])
        e2 = float(summ[(comp, 'eval', 'E2')]['AUC'])
        assert e1p > e1, f'{comp}: E1p ({e1p}) did not beat E1 ({e1}) on eval'
        assert e0 > e1, f'{comp}: E0 ({e0}) did not beat E1 ({e1}) on eval'
        assert e2 > e1, f'{comp}: E2 ({e2}) did not beat E1 ({e1}) on eval'
        eval_e1p_gains.append(e1p - e1)
        eval_e2_gains.append(e2 - e1)

    # Extract eval valve per-ID and pooled AUC from rule_metrics.csv
    rlookup = {(r['system'], r['dataset'], r['rule'], r['machine'], r['scope'], r['id']): float(r['AUC']) * 100.0
               for r in rule_rows}
    valve_ids = sorted({r['id'] for r in rule_rows
                        if r['dataset'] == 'eval' and r['machine'] == 'valve' and r['scope'] == 'id'})
    assert valve_ids == ['id_01', 'id_03', 'id_05'], f'unexpected eval valve IDs: {valve_ids}'
    cats = [(vid, 'id', vid) for vid in valve_ids] + [('ALL', 'machine', 'pooled\n(valve)')]

    valve_data = {rule: [] for rule in ('S0', 'E0', 'E1', 'E1p')}
    for cid, scope, _ in cats:
        valve_data['S0'].append(float(np.mean([rlookup[(m, 'eval', 'S0', 'valve', scope, cid)] for m in RELU])))
        for rule in ('E0', 'E1', 'E1p'):
            valve_data[rule].append(rlookup[('relu4', 'eval', rule, 'valve', scope, cid)])

    # Assertions for right panel (calibration paradox on eval valve)
    for i, vid in enumerate(valve_ids):
        for rule in ('E0', 'E1', 'E1p'):
            assert valve_data[rule][i] >= valve_data['S0'][i] - 1e-9, f'{rule} dropped on {vid}'
    idx_id05 = valve_ids.index('id_05')
    assert valve_data['E1'][idx_id05] > valve_data['S0'][idx_id05]
    e1_id05_d = valve_data['E1'][idx_id05] - valve_data['S0'][idx_id05]
    e0_pool_d = valve_data['E0'][-1] - valve_data['S0'][-1]
    e1_pool_d = valve_data['E1'][-1] - valve_data['S0'][-1]
    e1p_pool_d = valve_data['E1p'][-1] - valve_data['S0'][-1]
    assert e1_pool_d < 0 and e0_pool_d > 0 and e1p_pool_d > 0

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(11.6, 4.45),
        gridspec_kw={'width_ratios': [1.18, 1.05], 'wspace': 0.24},
    )

    # --- Left panel: ensemble normalisation rules across compositions ---
    step = 0.85
    gap = 1.25
    xticks, xlabels = [], []
    group_centers = []
    for gi, (comp, clab) in enumerate(comps):
        x0 = gi * (3 * step + gap)
        xs = [x0 + ri * step for ri in range(len(rules))]
        group_centers.append((np.mean(xs), clab))
        xticks.extend(xs)
        xlabels.extend([rl for _, rl in rules])
        if gi > 0:
            sep_x = x0 - gap / 2.0
            ax0.axvline(sep_x, color=GRID, lw=0.9, ls='--', zorder=1)

        dev_y = [float(summ[(comp, 'dev', rk)]['AUC']) for rk, _ in rules]
        eval_y = [float(summ[(comp, 'eval', rk)]['AUC']) for rk, _ in rules]
        ax0.plot(xs, dev_y, color=BLUE, lw=1.8, marker='o', ms=5.8,
                 mec=SURFACE, mew=1.1, zorder=3,
                 label='dev' if gi == 0 else None)
        ax0.plot(xs, eval_y, color=ORANGE, lw=1.8, marker='s', ms=5.6,
                 mec=SURFACE, mew=1.1, zorder=4,
                 label='eval' if gi == 0 else None)

        # Direct labels for eval E1 dip, E1' peak (+delta vs E1), and E2
        d_e1p = eval_y[2] - eval_y[1]
        ax0.annotate(f'{eval_y[2]:.2f}\n({fmt_delta(d_e1p)})',
                     (xs[2], eval_y[2]), xytext=(0, 7), textcoords='offset points',
                     ha='center', va='bottom', fontsize=7.6, color=INK)
        ax0.annotate(f'{eval_y[1]:.2f}',
                     (xs[1], eval_y[1]), xytext=(0, -10), textcoords='offset points',
                     ha='center', va='top', fontsize=7.6, color=INK_2)
        ax0.annotate(f'{eval_y[3]:.2f}',
                     (xs[3], eval_y[3]), xytext=(0, -10), textcoords='offset points',
                     ha='center', va='top', fontsize=7.6, color=INK_2)

    for cx, clab in group_centers:
        ax0.text(cx, 96.95, clab, ha='center', va='top', fontsize=8.5,
                 color=INK, fontweight='semibold')

    ax0.set_xticks(xticks, xlabels, fontsize=8.2)
    ax0.set_xlim(-0.55, xticks[-1] + 0.55)
    ax0.set_ylim(95.55, 97.02)
    ax0.set_yticks([95.6, 95.8, 96.0, 96.2, 96.4, 96.6, 96.8])
    ax0.set_ylabel('overall AUC (%)')
    ax0.set_xlabel('ensemble scoring rule')
    ax0.grid(axis='y')
    ax0.legend(loc='lower right', fontsize=8.5, ncol=2, handletextpad=0.4, columnspacing=1.0)
    ax0.set_title('Ensemble rules across compositions (dev vs eval)', loc='left', fontsize=9.5, color=INK)

    # --- Right panel: eval valve per-ID vs pooled calibration paradox ---
    cat_x = [0.0, 1.0, 2.0, 3.35]
    sep_valve = 2.68
    xmax_right = 4.54
    ax1.axvspan(sep_valve, xmax_right, color=BAND, lw=0, zorder=0)
    ax1.axvline(sep_valve, color=GRID, lw=0.9, ls='--', zorder=1)
    ax1.text(1.0, 100.43, 'per-ID (scope = id)', ha='center', va='top',
             fontsize=8.2, color=INK_2)
    ax1.text(3.60, 100.43, 'pooled', ha='center', va='top',
             fontsize=8.2, color=INK, fontweight='semibold')

    offsets = {'S0': -0.27, 'E0': -0.09, 'E1': 0.09, 'E1p': 0.27}
    styles = [
        ('S0',  'mean single S0',      INK_2,  'o', 48),
        ('E0',  'E0 (raw sum)',        AQUA,   's', 50),
        ('E1',  'E1 (held-out z)',     BLUE,   'D', 50),
        ('E1p', 'E1′ (train-clip z)',  ORANGE, '^', 56),
    ]

    for ci, cx in enumerate(cat_x):
        s0_v = valve_data['S0'][ci]
        ax1.plot([cx - 0.35, cx + 0.35], [s0_v, s0_v],
                 color=INK_2, lw=1.0, ls=(0, (3, 2)), zorder=2)
        if ci >= 2:  # draw vertical delta stems from S0 on id_05 and pooled
            for rk, col in (('E0', AQUA), ('E1', BLUE), ('E1p', ORANGE)):
                yv = valve_data[rk][ci]
                ax1.plot([cx + offsets[rk], cx + offsets[rk]], [s0_v, yv],
                         color=col, lw=1.8, zorder=3)

    for rk, lab, col, mk, sz in styles:
        xs = [cx + offsets[rk] for cx in cat_x]
        ax1.scatter(xs, valve_data[rk], s=sz, color=col, marker=mk,
                    edgecolor=SURFACE, lw=1.2, zorder=5, label=lab)

    # Direct dark-ink annotations on right panel (mandatory for aqua E0 and key deltas)
    for ci in (0, 1):
        ax1.annotate('all 100.00', (cat_x[ci], 100.0), xytext=(0, -13),
                     textcoords='offset points', ha='center', va='top',
                     fontsize=7.6, color=INK_2)

    # id_05 annotations — all three ensemble gains staggered cleanly in open space above id_05
    x_05 = cat_x[2]
    e0_id05_d = valve_data['E0'][2] - valve_data['S0'][2]
    e1p_id05_d = valve_data['E1p'][2] - valve_data['S0'][2]
    ax1.annotate(f'{valve_data["S0"][2]:.2f}', (x_05 + offsets['S0'], valve_data['S0'][2]),
                 xytext=(-2, -11), textcoords='offset points',
                 ha='center', va='top', fontsize=7.6, color=INK_2)
    ax1.annotate(f'E0 {valve_data["E0"][2]:.2f}\n({fmt_delta(e0_id05_d)})',
                 (x_05 + offsets['E0'], valve_data['E0'][2]),
                 xytext=(-30, 16), textcoords='offset points',
                 ha='center', va='bottom', fontsize=7.5, color=INK,
                 arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))
    ax1.annotate(f'E1 {valve_data["E1"][2]:.2f}\n({fmt_delta(e1_id05_d)})',
                 (x_05 + offsets['E1'], valve_data['E1'][2]),
                 xytext=(-4, 52), textcoords='offset points',
                 ha='center', va='bottom', fontsize=7.5, color=INK,
                 arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))
    ax1.annotate(f'E1′ {valve_data["E1p"][2]:.2f}\n({fmt_delta(e1p_id05_d)})',
                 (x_05 + offsets['E1p'], valve_data['E1p'][2]),
                 xytext=(10, 15), textcoords='offset points',
                 ha='center', va='bottom', fontsize=7.5, color=INK,
                 arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))

    # pooled valve annotations
    x_pl = cat_x[3]
    ax1.annotate(f'{valve_data["S0"][3]:.2f}', (x_pl + offsets['S0'], valve_data['S0'][3]),
                 xytext=(-6, -11), textcoords='offset points',
                 ha='center', va='top', fontsize=7.6, color=INK_2)
    ax1.annotate(f'E0 {valve_data["E0"][3]:.2f} ({fmt_delta(e0_pool_d)})',
                 (x_pl + offsets['E0'], valve_data['E0'][3]),
                 xytext=(6, 11), textcoords='offset points',
                 ha='center', va='bottom', fontsize=7.6, color=INK)
    ax1.annotate(f'E1′ {valve_data["E1p"][3]:.2f}\n({fmt_delta(e1p_pool_d)})',
                 (x_pl + offsets['E1p'], valve_data['E1p'][3]),
                 xytext=(9, 0), textcoords='offset points',
                 ha='left', va='center', fontsize=7.6, color=INK)
    ax1.annotate(f'E1 {valve_data["E1"][3]:.2f}\n({fmt_delta(e1_pool_d)})',
                 (x_pl + offsets['E1'], valve_data['E1'][3]),
                 xytext=(0, -11), textcoords='offset points',
                 ha='center', va='top', fontsize=7.8, color=INK, fontweight='semibold')

    ax1.set_xticks(cat_x, [c[2] for c in cats], fontsize=8.3)
    ax1.set_xlim(-0.48, xmax_right)
    ax1.set_ylim(96.35, 100.54)
    ax1.set_yticks([96.5, 97.0, 97.5, 98.0, 98.5, 99.0, 99.5, 100.0])
    ax1.set_ylabel('eval valve AUC (%)')
    ax1.set_xlabel('eval valve subset (relu4)')
    ax1.grid(axis='y')
    ax1.legend(loc='lower left', fontsize=8.0, handletextpad=0.35, labelspacing=0.35)
    ax1.set_title('Eval valve (relu4): held-out z-stats break pooled calibration',
                  loc='left', fontsize=9.5, color=INK)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.14)
    fig.suptitle(
        f'Training-clip z-stats (E1′) beat held-out z-stats (E1) by '
        f'+{min(eval_e1p_gains):.2f} to +{max(eval_e1p_gains):.2f} on eval; '
        f'E1 drops pooled valve by {fmt_delta(e1_pool_d)} despite gaining on every ID',
        x=0.06, y=0.97, ha='left', fontsize=10.8, color=INK,
    )
    fig.text(
        0.06, 0.905,
        'Left: E1 is the weakest rule on eval in every composition while E1′ leads and E2 beats E1. '
        'Right: dashed line = mean single S0; E0 and E1′ gain both per-ID and pooled.',
        fontsize=8.4, color=INK_2,
    )
    save(fig, 'fig5_ensemble_rules_and_valve.png')


def main():
    summ_rows = read('summary.csv')
    curve = read('ensemble_curve.csv')
    boot = read('bootstrap.json')
    rule_rows = read('rule_metrics.csv')
    summ = summary_lookup(summ_rows) if summ_rows else None
    if curve and summ:
        fig1_size(curve, summ)
    if summ:
        fig2_machines(summ)
        fig3_fusion(summ)
    if boot:
        fig4_vs_paper(boot)
    if summ and rule_rows:
        fig5_rules_and_valve(summ, rule_rows)


if __name__ == '__main__':
    main()
