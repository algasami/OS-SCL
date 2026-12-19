#!/usr/bin/env python
"""Generate figures for phase3/wave15-fusion.

Reads exclusively from committed `scores/` files (local + cross-study Phase-2/3 summaries).
Run with base conda Python (has matplotlib):
    /home/f74134118/anaconda3/bin/python phase3/wave15-fusion/make_plots.py
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')

SURFACE = '#fcfcfb'
INK = '#1e1e1e'
INK_2 = '#555555'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE = '#2a78d6'    # Slot 1
ORANGE = '#eb6834'  # Slot 2
AQUA = '#1baf7a'    # Slot 3 (always paired with dark-ink direct labels)

MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
MACH_SHORT = {'fan': 'fan', 'pump': 'pump', 'slider': 'slider',
              'ToyCar': 'ToyCar', 'ToyConveyor': 'ToyCnv', 'valve': 'valve'}


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'axes.edgecolor': '#cccccc',
        'axes.labelcolor': INK,
        'xtick.color': INK_2,
        'ytick.color': INK_2,
        'text.color': INK,
        'grid.color': GRID,
        'grid.linewidth': 0.75,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
    })


def ufmt(x, fmt='+.2f'):
    return format(x, fmt).replace('-', '\u2212')


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return json.load(f)


def save_fig(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=180, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print('wrote', out)


def idx_by_sys(rows):
    return {r['system']: r for r in rows}


def idx_mach(rows):
    return {(r['system'], r['machine']): r for r in rows}


# ----------------------------------------------------------------------------- Fig 1
def fig1_headline_progression():
    dev_rows = read_csv(os.path.join(SCORES, 'dev_fusion.csv'))
    ev_rows = read_csv(os.path.join(SCORES, 'eval_fusion.csv'))
    tw_dev = read_csv(os.path.join(SCORES, 'dev_2net.csv'))
    tw_ev = read_csv(os.path.join(SCORES, 'eval_2net.csv'))
    sel = read_json(os.path.join(SCORES, 'selection.json'))
    dec = read_json(os.path.join(SCORES, 'decisions.json'))
    if not (dev_rows and ev_rows and tw_dev and tw_ev and sel and dec):
        return print('skip fig1 (missing Stage B scores)')

    dd = idx_by_sys(dev_rows)
    ed = idx_by_sys(ev_rows)
    bf = sel['best_full']
    bl = sel['best_lite']
    bvf = sel['best_vs_full']
    a2n = f"{sel['best_2net_alpha']:.2f}"
    r2n_d = next(r for r in tw_dev if r['alpha'] == a2n)
    r2n_e = next(r for r in tw_ev if r['alpha'] == a2n)

    items = [
        ('GS12f\n(P2 FS)', float(dd['GS12f']['Amean']), float(ed['GS12f']['Amean']), float(ed['GS12f']['Amean_perID'])),
        ('X1f\n(P2 ext)', float(dd['X1f']['Amean']), float(ed['X1f']['Amean']), float(ed['X1f']['Amean_perID'])),
        ('E1_arc\n(W1 ext)', float(dd['E1_arc_adabeam']['Amean']), float(ed['E1_arc_adabeam']['Amean']), float(ed['E1_arc_adabeam']['Amean_perID'])),
        ('B6_arc\n(1 BEATs)', float(dd['B6_arc_1net_mean']['Amean']), float(ed['B6_arc_1net_mean']['Amean']), float(ed['B6_arc_1net_mean']['Amean_perID'])),
        ('COMB_ens\n(W1 FS)', float(dd['FS_COMB']['Amean']), float(ed['FS_COMB']['Amean']), float(ed['FS_COMB']['Amean_perID'])),
        ('X1f_v2\n(W1 desc)', float(dd['X1f_v2']['Amean']), float(ed['X1f_v2']['Amean']), float(ed['X1f_v2']['Amean_perID'])),
        ('B3_arc\n(3 BEATs)', float(dd['B3_arc']['Amean']), float(ed['B3_arc']['Amean']), float(ed['B3_arc']['Amean_perID'])),
        ('W15 2-net\n(0.32x)', float(r2n_d['Amean']), float(r2n_e['Amean']), float(r2n_e['Amean_perID'])),
        ('W15 lite*\n(D2 0.75x)', float(dd[bl]['Amean']), float(ed[bl]['Amean']), float(ed[bl]['Amean_perID'])),
        ('W15 full*\n(D1 1.31x)', float(dd[bf]['Amean']), float(ed[bf]['Amean']), float(ed[bf]['Amean_perID'])),
        ('VS full\n(1.00x)', float(dd[bvf]['Amean']), float(ed[bvf]['Amean']), float(ed[bvf]['Amean_perID'])),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={'width_ratios': [1.45, 1.0]})

    # Left: Pooled dev vs eval progression
    ax = axs[0]
    x = np.arange(len(items))
    w = 0.37
    d_vals = [it[1] for it in items]
    e_vals = [it[2] for it in items]
    ax.bar(x - w / 2, d_vals, w, color=BLUE, label='dev (pooled)')
    ax.bar(x + w / 2, e_vals, w, color=ORANGE, label='eval (pooled)')
    ax.axvline(6.5, color=MUTED, ls=':', lw=1.0)
    ax.text(6.65, 97.32, 'Wave 1.5', fontsize=8, color=INK, fontweight='bold')

    for i, (dv, ev) in enumerate(zip(d_vals, e_vals)):
        ax.text(i - w / 2, dv + 0.06, f'{dv:.2f}', ha='center', va='bottom', fontsize=6.6, color=BLUE, rotation=90)
        ax.text(i + w / 2, ev + 0.06, f'{ev:.2f}', ha='center', va='bottom', fontsize=6.8, color=INK, fontweight='bold' if i >= 7 else 'normal', rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.2)
    ax.set_ylim(93.8, 97.65)
    ax.set_ylabel('Pooled-ID Amean (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=8.3)
    d_x1f = dec['D1_full']['ci_vs_X1f']
    d_comb = dec['D1_full']['ci_vs_COMB']
    ax.set_title(
        f'Pooled Amean: W15 full {ed[bf]["Amean"][:5]} ({ufmt(d_x1f[0])} vs X1f, {ufmt(d_comb[0])} vs COMB_ens)',
        fontsize=9.5, fontweight='bold', pad=8,
    )

    # Right: Per-ID eval vs published literature
    ax = axs[1]
    lit_items = [
        ('PerMix TFSTgram (FS)', 93.97, 'lit'),
        ('BEATs + LoRA (TASLP)', 95.01, 'lit'),
        ('X1f (our P2)', float(ed['X1f']['Amean_perID']), 'prev'),
        ('PerMix BEATs (3 seeds)', 95.58, 'lit'),
        ('COMB_ens (our W1 FS)', float(ed['FS_COMB']['Amean_perID']), 'prev'),
        ('B6_arc 1-net (our W1)', float(ed['B6_arc_1net_mean']['Amean_perID']), 'prev'),
        ('AdaBEAM (TASLP, 5 trials)', 96.20, 'lit_ada'),
        ('B3_arc 3-net (standalone)', float(ed['B3_arc']['Amean_perID']), 'prev'),
        ('W15 2-net (0.32x X1f)', float(r2n_e['Amean_perID']), 'w15'),
        ('VS full FS_LDN+B3 (1.00x)', float(ed[bvf]['Amean_perID']), 'w15_vs'),
        ('W15 full* D1 (1.31x)', float(ed[bf]['Amean_perID']), 'w15'),
        ('W15 lite* D2 (0.75x)', float(ed[bl]['Amean_perID']), 'w15'),
    ]
    y = np.arange(len(lit_items))
    vals = [it[1] for it in lit_items]
    cols = []
    for _, _, kind in lit_items:
        if kind == 'lit' or kind == 'lit_ada':
            cols.append('#b8b7b2')
        elif kind == 'prev':
            cols.append(BLUE)
        elif kind == 'w15_vs':
            cols.append(AQUA)
        else:
            cols.append(ORANGE)

    ax.axvspan(96.0, 96.4, color='#d9d8d2', alpha=0.45, zorder=0)
    ax.axvline(96.2, color=INK, ls='--', lw=0.9, alpha=0.75)
    ax.barh(y, vals, height=0.66, color=cols, zorder=2)
    ax.errorbar(96.2, 6, xerr=0.2, fmt='none', ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    for i, (lbl, v, kind) in enumerate(lit_items):
        fw = 'bold' if kind.startswith('w15') or kind == 'lit_ada' else 'normal'
        off = 0.24 if kind == 'lit_ada' else 0.05
        txt = f'{v:.2f} ± 0.2' if kind == 'lit_ada' else f'{v:.2f}'
        ax.text(v + off, i, txt, va='center', ha='left', fontsize=7.6, color=INK, fontweight=fw)

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in lit_items], fontsize=7.8)
    ax.set_xlim(93.5, 97.45)
    ax.set_xlabel('Eval Per-ID Amean (%) — literature convention')
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    ax.set_title(
        f'Per-ID Eval vs Literature: W15 ({float(ed[bf]["Amean_perID"]):.2f}) beats AdaBEAM (96.2)',
        fontsize=9.5, fontweight='bold', pad=8,
    )

    fig.suptitle(
        'Wave 1.5 Fusion: D1 (full) and D2 (lite) both pass on eval (post hoc, external-pretraining track)',
        fontsize=10.6, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, 'fig1_headline_progression.png')


# ----------------------------------------------------------------------------- Fig 2
def fig2_alpha_sweep():
    dev_rows = read_csv(os.path.join(SCORES, 'dev_fusion.csv'))
    ev_rows = read_csv(os.path.join(SCORES, 'eval_fusion.csv'))
    tw_dev = read_csv(os.path.join(SCORES, 'dev_2net.csv'))
    tw_ev = read_csv(os.path.join(SCORES, 'eval_2net.csv'))
    sel = read_json(os.path.join(SCORES, 'selection.json'))
    if not (dev_rows and ev_rows and tw_dev and tw_ev and sel):
        return print('skip fig2 (missing scores)')

    dd = idx_by_sys(dev_rows)
    ed = idx_by_sys(ev_rows)
    alphas = [0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 1.0]

    def get_curve(dmap, fk, bk):
        ys = []
        for a in alphas:
            if a == 0.0:
                ys.append(float(dmap[fk]['Amean']))
            elif a == 1.0:
                ys.append(float(dmap[bk]['Amean']))
            else:
                ys.append(float(dmap[f'{fk}__{bk}__a{int(round(a * 100)):02d}']['Amean']))
        return ys

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.7), sharey=True)
    for ax, ds, dmap, tw in ((axs[0], 'dev', dd, tw_dev), (axs[1], 'eval', ed, tw_ev)):
        y_cb3 = get_curve(dmap, 'FS_COMB', 'B3_arc')
        y_cb1 = get_curve(dmap, 'FS_COMB', 'B1_arc')
        y_lb3 = get_curve(dmap, 'FS_LDN', 'B3_arc')
        y_lb1 = get_curve(dmap, 'FS_LDN', 'B1_arc')
        tw_map = {float(r['alpha']): float(r['Amean']) for r in tw}
        y_2n = [tw_map[a] for a in alphas]

        ax.axvline(4.5 / 28.5, color=MUTED, ls=':', lw=1.0)
        ax.text(4.5 / 28.5 + 0.015, 94.70, 'legacy α=0.16\n(X1f / E1)', fontsize=7.4, color=INK_2)

        ax.plot(alphas, y_cb3, color=BLUE, lw=2.1, marker='o', ms=4.5, label='FS_COMB + B3_arc (3B, 1.31×)')
        ax.plot(alphas, y_cb1, color=BLUE, lw=1.3, ls='--', marker='o', ms=3.3, alpha=0.8, label='FS_COMB + B1_arc (1B, 0.75×)')
        ax.plot(alphas, y_lb3, color=ORANGE, lw=2.1, marker='s', ms=4.5, label='FS_LDN + B3_arc (3B, 1.00×)')
        ax.plot(alphas, y_lb1, color=ORANGE, lw=1.3, ls='--', marker='s', ms=3.3, alpha=0.8, label='FS_LDN + B1_arc (1B, 0.44×)')
        ax.plot(alphas, y_2n, color=AQUA, lw=1.9, marker='^', ms=4.5, label='W15_2net (1 FS + 1B, 0.32×)')

        # Highlight dev-selected picks
        a_bf = sel['best_full_spec']['alpha']
        y_bf = float(dmap[sel['best_full']]['Amean'])
        ax.scatter([a_bf], [y_bf], s=110, marker='*', color=BLUE, edgecolor=INK, lw=0.7, zorder=6)
        ax.annotate(f'D1* α={a_bf:.2f}\n({y_bf:.2f})', xy=(a_bf, y_bf),
                    xytext=(a_bf - 0.14, y_bf + 0.20 if ds == 'dev' else y_bf + 0.24),
                    fontsize=7.6, color=INK, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=INK_2, lw=0.8))

        a_vs = float(dmap[sel['best_vs_full']]['alpha'])
        y_vs = float(dmap[sel['best_vs_full']]['Amean'])
        ax.scatter([a_vs], [y_vs], s=110, marker='*', color=ORANGE, edgecolor=INK, lw=0.7, zorder=6)
        ax.annotate(f'VS* α={a_vs:.2f}\n({y_vs:.2f})', xy=(a_vs, y_vs),
                    xytext=(a_vs + 0.08, y_vs + 0.30 if ds == 'dev' else y_vs + 0.17),
                    fontsize=7.6, color=INK, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=INK_2, lw=0.8))

        # Reference horizontal lines
        e1_v = float(dmap['E1_arc_adabeam']['Amean'])
        ax.axhline(e1_v, color=INK_2, ls='-.', lw=0.85, alpha=0.6)
        if ds == 'dev':
            ax.text(0.01, e1_v - 0.14, f'E1_arc ({e1_v:.2f})', ha='left', fontsize=7.4, color=INK_2)
        else:
            ax.text(0.99, e1_v - 0.14, f'E1_arc ({e1_v:.2f})', ha='right', fontsize=7.4, color=INK_2)

        ax.set_xlabel('BEATs weight α in (1 − α)·(FS / n_terms) + α·B')
        ax.set_xticks(alphas)
        ax.set_xticklabels([f'{a:.2f}' for a in alphas], fontsize=7.8)
        ax.set_ylim(94.55, 97.35)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(f'{ds.upper()} pooled Amean across fusion weight α', fontsize=9.8, fontweight='bold')

    axs[0].set_ylabel('Pooled-ID Amean (%)')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=8.0, frameon=False)
    fig.suptitle(
        'Broad, smooth optimum across α ∈ [0.35, 0.65]: legacy α=0.16 left >1 pt on the table; 1 BEATs matches 3',
        fontsize=10.3, fontweight='bold', y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, 'fig2_alpha_sweep.png')


# ----------------------------------------------------------------------------- Fig 3
def fig3_per_machine_synergy():
    ev_m = read_csv(os.path.join(SCORES, 'eval_machines.csv'))
    sel = read_json(os.path.join(SCORES, 'selection.json'))
    boot = read_json(os.path.join(SCORES, 'bootstrap.json'))
    if not (ev_m and sel and boot):
        return print('skip fig3 (missing eval_machines/bootstrap)')

    mm = idx_mach(ev_m)
    bf = sel['best_full']
    bvf = sel['best_vs_full']
    pairs = boot['pairs']

    fig, axs = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Left: Synergy of D1_full vs BOTH parents (FS_COMB and B3_arc) with 95% CIs
    ax = axs[0]
    x = np.arange(len(MACH))
    w = 0.36
    p_comb = pairs[f'{bf}-FS_COMB']['per_machine']
    p_b3 = pairs[f'{bf}-B3_arc']['per_machine']
    d_c = [p_comb[m][0] for m in MACH]
    lo_c = [p_comb[m][0] - p_comb[m][1] for m in MACH]
    hi_c = [p_comb[m][2] - p_comb[m][0] for m in MACH]
    d_b = [p_b3[m][0] for m in MACH]
    lo_b = [p_b3[m][0] - p_b3[m][1] for m in MACH]
    hi_b = [p_b3[m][2] - p_b3[m][0] for m in MACH]

    ax.axhline(0.0, color=INK, lw=0.9)
    ax.bar(x - w / 2, d_c, w, color=BLUE, label='W15 full − FS_COMB (from-scratch parent)')
    ax.errorbar(x - w / 2, d_c, yerr=[lo_c, hi_c], fmt='none', ecolor=INK, elinewidth=1.0, capsize=2.5)
    ax.bar(x + w / 2, d_b, w, color=ORANGE, label='W15 full − B3_arc (BEATs parent)')
    ax.errorbar(x + w / 2, d_b, yerr=[lo_b, hi_b], fmt='none', ecolor=INK, elinewidth=1.0, capsize=2.5)

    for i, (vc, vb, hc, hb, lc, lb) in enumerate(zip(d_c, d_b, hi_c, hi_b, lo_c, lo_b)):
        yc = vc + hc + 0.10 if vc >= 0 else vc - lc - 0.14
        yb = vb + hb + 0.10 if vb >= 0 else vb - lb - 0.14
        ax.text(i - w / 2, yc, ufmt(vc), ha='center', va='bottom' if vc >= 0 else 'top', fontsize=7.3, color=BLUE, fontweight='bold')
        ax.text(i + w / 2, yb, ufmt(vb), ha='center', va='bottom' if vb >= 0 else 'top', fontsize=7.3, color=ORANGE, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([MACH_SHORT[m] for m in MACH], fontsize=8.5)
    ax.set_ylim(-1.6, 3.6)
    ax.set_ylabel('Eval Pooled Amean Δ (%) [95% CI]')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=7.9)
    ax.set_title('True Synergy: W15 full beats BOTH parents on 5/6 types (+0.96/+2.43 on ToyCnv)', fontsize=9.2, fontweight='bold')

    # Right: Eval Δ vs X1f comparing W15 full (FS_COMB+B3) vs Valve-Safe (FS_LDN+B3)
    ax = axs[1]
    d_bf_x = [float(mm[(bf, m)]['Amean']) - float(mm[('X1f', m)]['Amean']) for m in MACH]
    d_vs_x = [float(mm[(bvf, m)]['Amean']) - float(mm[('X1f', m)]['Amean']) for m in MACH]
    d_fc_x = [float(mm[('FS_COMB', m)]['Amean']) - float(mm[('X1f', m)]['Amean']) for m in MACH]

    w3 = 0.27
    ax.axhline(0.0, color=INK, lw=0.9)
    ax.bar(x - w3, d_fc_x, w3, color='#b8b7b2', label='FS_COMB alone (W1, −1.73 valve)')
    ax.bar(x, d_bf_x, w3, color=BLUE, label='W15 full (FS_COMB + B3, 96.78)')
    ax.bar(x + w3, d_vs_x, w3, color=AQUA, label='VS full (FS_LDN + B3, 96.87, 6/6 ≥ X1f)')

    for i, (vb, vv) in enumerate(zip(d_bf_x, d_vs_x)):
        dx_b = -0.05 if MACH[i] == 'slider' else 0.0
        dx_v = 0.06 if MACH[i] == 'slider' else 0.0
        ax.text(i + dx_b, vb + (0.12 if vb >= 0 else -0.14), ufmt(vb), ha='center',
                va='bottom' if vb >= 0 else 'top', fontsize=7.0, color=BLUE, fontweight='bold')
        ax.text(i + w3 + dx_v, vv + (0.12 if vv >= 0 else -0.14), ufmt(vv), ha='center',
                va='bottom' if vv >= 0 else 'top', fontsize=7.0, color=INK, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([MACH_SHORT[m] for m in MACH], fontsize=8.5)
    ax.set_ylim(-2.5, 6.1)
    ax.set_ylabel('Eval Pooled Amean Δ vs X1f (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=7.8)
    ax.set_title('Solving the valve trade-off: VS full beats X1f on 6/6 types (valve 97.06 vs 96.71)', fontsize=9.2, fontweight='bold')

    fig.suptitle(
        'Per-Machine Eval Diagnosis: Complementarity lifts ToyConveyor to 89.47 and slider to 100.00',
        fontsize=10.4, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, 'fig3_per_machine_synergy.png')


# ----------------------------------------------------------------------------- Fig 4
def fig4_compute_pareto():
    ev_rows = read_csv(os.path.join(SCORES, 'eval_fusion.csv'))
    tw_ev = read_csv(os.path.join(SCORES, 'eval_2net.csv'))
    sel = read_json(os.path.join(SCORES, 'selection.json'))
    if not (ev_rows and tw_ev and sel):
        return print('skip fig4 (missing eval scores)')

    ed = idx_by_sys(ev_rows)
    bf = sel['best_full']
    bl = sel['best_lite']
    bvf = sel['best_vs_full']
    bvl = sel['best_vs_lite']
    bfl = sel['best_frz_ldn']
    a2n = f"{sel['best_2net_alpha']:.2f}"
    r2n_e = next(r for r in tw_ev if r['alpha'] == a2n)

    # Optional cross-study X1f-lite & C1T
    x1f_lite_ev = None
    bc_rows = read_csv(os.path.join(REPO, 'phase3', 'beats-count', 'scores', 'systems.csv'))
    for r in bc_rows:
        if r.get('system') == 'B0_block' and r.get('dataset') == 'eval' and r.get('machine') == 'all':
            x1f_lite_ev = float(r['Amean'])
            break
    c1t_ev = None
    bv2_rows = read_csv(os.path.join(REPO, 'phase3', 'backend-v2', 'scores', 'eval_candidates.csv'))
    for r in bv2_rows:
        if r.get('candidate') == 'C1T':
            c1t_ev = float(r['Amean'])
            break

    fig, ax = plt.subplots(figsize=(10.2, 5.4))

    # Group 1: From-scratch (Blue squares)
    fs_pts = [
        ('COMB_single\n(1 net)', 13.51, float(ed['COMB_single_mean']['Amean']), (6, -12)),
        ('GS12f (P2)', 54.73, float(ed['GS12f']['Amean']), (6, -10)),
        ('FS_LDN (W1)', 54.73, float(ed['FS_LDN']['Amean']), (6, 4)),
        ('COMB_ens (W1)', 164.19, float(ed['FS_COMB']['Amean']), (7, -11)),
    ]
    if c1t_ev is not None:
        fs_pts.insert(0, ('C1T (P2, 1 net)', 13.51, c1t_ev, (6, 4)))

    # Group 2: Legacy / Wave-1 external (Achromatic grey circles)
    prev_ext = [
        ('B6_arc 1-net', 99.00, float(ed['B6_arc_1net_mean']['Amean']), (-4, -18)),
        ('B3_arc 3-net', 297.00, float(ed['B3_arc']['Amean']), (-18, -16)),
        ('X1f (P2)', 351.72, float(ed['X1f']['Amean']), (7, -8)),
        ('E1_arc (W1)', 351.72, float(ed['E1_arc_adabeam']['Amean']), (7, 4)),
        ('X1f_v2 (W1)', 461.19, float(ed['X1f_v2']['Amean']), (-48, -16)),
    ]
    if x1f_lite_ev is not None:
        prev_ext.append(('X1f-lite', 153.73, x1f_lite_ev, (7, -10)))

    # Group 3: Wave 1.5 external (Orange stars & Aqua diamonds for valve-safe / zero-train)
    w15_pts = [
        ('W15 2-net\n(1 FS + 1B, 0.32×)', 112.51, float(r2n_e['Amean']), (-88, 12)),
        ('W15 lite* D2\n(0.75× X1f)', float(ed[bl]['gflops']), float(ed[bl]['Amean']), (-12, -26)),
        ('W15 full* D1\n(1.31× X1f)', float(ed[bf]['gflops']), float(ed[bf]['Amean']), (-58, 9)),
    ]
    vs_pts = [
        ('FS_LDN + frozen B\n(0 BEATs train)', float(ed[bfl]['gflops']), float(ed[bfl]['Amean']), (-16, 13)),
        ('VS lite (FS_LDN+1B)\n96.87 @ 0.44× X1f', float(ed[bvl]['gflops']), float(ed[bvl]['Amean']), (9, 5)),
        ('VS full (FS_LDN+3B)\n96.87 @ 1.00× X1f', float(ed[bvf]['gflops']), float(ed[bvf]['Amean']), (-25, 11)),
    ]

    ax.scatter([p[1] for p in fs_pts], [p[2] for p in fs_pts], marker='s', s=58, color=BLUE, zorder=4, label='From-scratch track (zero pretraining)')
    ax.scatter([p[1] for p in prev_ext], [p[2] for p in prev_ext], marker='o', s=52, color='#8a8983', zorder=3, label='Phase 2 / Wave 1 external (BEATs)')
    ax.scatter([p[1] for p in w15_pts], [p[2] for p in w15_pts], marker='*', s=165, color=ORANGE, edgecolor=INK, lw=0.6, zorder=6, label='Wave 1.5 pre-registered (FS_COMB + B6 / 2-net)')
    ax.scatter([p[1] for p in vs_pts], [p[2] for p in vs_pts], marker='D', s=62, color=AQUA, edgecolor=INK, lw=0.6, zorder=5, label='Wave 1.5 valve-safe / frozen (FS_LDN + B6)')

    # Draw Pareto frontier step/line across dominant points
    all_pts = [(p[1], p[2]) for p in fs_pts + prev_ext + w15_pts + vs_pts]
    all_pts.sort(key=lambda t: (t[0], -t[1]))
    pareto = []
    best_y = -1e9
    for gx, gy in all_pts:
        if gy > best_y + 1e-6:
            pareto.append((gx, gy))
            best_y = gy
    ax.plot([p[0] for p in pareto], [p[1] for p in pareto], color=INK, ls='--', lw=1.0, alpha=0.55, zorder=2, label='Pareto frontier')

    for grp, col, fw in ((fs_pts, BLUE, 'normal'), (prev_ext, INK_2, 'normal'), (w15_pts, INK, 'bold'), (vs_pts, INK, 'bold')):
        for lbl, gx, gy, (dx, dy) in grp:
            ax.annotate(lbl, xy=(gx, gy), xytext=(dx, dy), textcoords='offset points',
                        fontsize=7.6, color=col, fontweight=fw)

    ax.set_xlabel('Forward Compute (GFLOPs / 10 s clip, CUDA FlopCounterMode)')
    ax.set_ylabel('Eval Pooled-ID Amean (%)')
    ax.set_xlim(0, 505)
    ax.set_ylim(94.15, 97.25)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=8.0)
    ax.set_title(
        f'Compute Pareto Frontier: VS lite hits {float(ed[bvl]["Amean"]):.2f} at 153.7 GFLOPs (0.44× X1f); 2-net hits {float(r2n_e["Amean"]):.2f} at 0.32×',
        fontsize=9.8, fontweight='bold', pad=10,
    )
    fig.tight_layout()
    save_fig(fig, 'fig4_compute_pareto.png')


# ----------------------------------------------------------------------------- Fig 5
def fig5_complementarity_and_seeds():
    corr_rows = read_csv(os.path.join(SCORES, 'eval_correlations.csv'))
    ls_rows = read_csv(os.path.join(SCORES, 'eval_lite_seeds.csv'))
    ev_rows = read_csv(os.path.join(SCORES, 'eval_fusion.csv'))
    tw_ev = read_csv(os.path.join(SCORES, 'eval_2net.csv'))
    dec = read_json(os.path.join(SCORES, 'decisions.json'))
    sel = read_json(os.path.join(SCORES, 'selection.json'))
    if not (corr_rows and ls_rows and ev_rows and tw_ev and dec and sel):
        return print('skip fig5 (missing scores)')

    cmap = {(r['pair'], r['subset'], r['machine']): float(r['spearman_rho']) for r in corr_rows}
    ed = idx_by_sys(ev_rows)

    fig, axs = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={'width_ratios': [1.2, 1.0]})

    # Left: Per-machine normal-clip Spearman rho (explaining why FS_LDN+B3 gains even more!)
    ax = axs[0]
    x = np.arange(len(MACH))
    w = 0.27
    r_cb = [cmap[('FS_COMB_vs_B3_arc', 'normal', m)] for m in MACH]
    r_lb = [cmap[('FS_LDN_vs_B3_arc', 'normal', m)] for m in MACH]
    r_fr = [cmap[('FS_COMB_vs_B1_frozen', 'normal', m)] for m in MACH]

    ax.bar(x - w, r_cb, w, color=BLUE, label=f'FS_COMB vs B3_arc (all ρ={cmap[("FS_COMB_vs_B3_arc","normal","all")]:.2f})')
    ax.bar(x, r_lb, w, color=ORANGE, label=f'FS_LDN vs B3_arc (all ρ={cmap[("FS_LDN_vs_B3_arc","normal","all")]:.2f})')
    ax.bar(x + w, r_fr, w, color=AQUA, label=f'FS_COMB vs B1_frozen (all ρ={cmap[("FS_COMB_vs_B1_frozen","normal","all")]:.2f})')

    for i, (v1, v2, v3) in enumerate(zip(r_cb, r_lb, r_fr)):
        ax.text(i - w, v1 + 0.015, f'{v1:.2f}', ha='center', va='bottom', fontsize=7.0, color=BLUE)
        ax.text(i, v2 + 0.015, f'{v2:.2f}', ha='center', va='bottom', fontsize=7.0, color=ORANGE, fontweight='bold')
        ax.text(i + w, v3 + 0.015, f'{v3:.2f}', ha='center', va='bottom', fontsize=7.0, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([MACH_SHORT[m] for m in MACH], fontsize=8.5)
    ax.set_ylim(0.35, 0.88)
    ax.set_ylabel('Normal-Clip Spearman Correlation (ρ)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=7.6)
    ax.set_title('Lower normal-clip correlation (ρ=0.60) explains FS_LDN + B3_arc extra gain', fontsize=9.3, fontweight='bold')

    # Right: Lite seed sensitivity + 2-net spread + zero-train frozen delta
    ax = axs[1]
    seeds = [r for r in ls_rows if r['beats_seed'] != 'mean']
    s_labels = ['s2040\n(D2*)', 's2041', 's2042']
    s_vals = [float(r['Amean']) for r in seeds]
    s_pids = [float(r['Amean_perID']) for r in seeds]
    bf_ev = float(ed[sel['best_full']]['Amean'])
    a2n = f"{sel['best_2net_alpha']:.2f}"
    r2n = next(r for r in tw_ev if r['alpha'] == a2n)
    v2n, sd2n = float(r2n['Amean']), float(r2n['std_Amean'])

    cats = s_labels + ['Lite\n3-seed\nmean', 'W15 full\n(3B)', 'W15 2-net\n(24 pairs)', 'FS_LDN+\nfrozen B']
    vals = s_vals + [float(dec['D2_lite']['lite_3seed_mean_eval']['Amean']), bf_ev, v2n, float(dec['diagnostics']['frozen_ldn']['eval']['Amean'])]
    cols = [BLUE, BLUE, BLUE, ORANGE, '#555555', AQUA, '#999999']
    xp = np.arange(len(cats))
    ax.bar(xp, vals, width=0.6, color=cols, zorder=3)
    ax.errorbar(5, v2n, yerr=sd2n, fmt='none', ecolor=INK, elinewidth=1.2, capsize=3.5, zorder=4)
    ax.axhline(bf_ev - 0.15, color=MUTED, ls='--', lw=0.95)
    ax.text(6.42, bf_ev - 0.15 - 0.03, f'D2 bound\n({bf_ev - 0.15:.2f})', fontsize=7.4, color=INK_2, ha='right', va='top')

    for i, v in enumerate(vals):
        off = sd2n + 0.04 if i == 5 else 0.04
        ax.text(i, v + off, f'{v:.2f}', ha='center', va='bottom', fontsize=7.6, color=INK, fontweight='bold' if i in (0, 3, 4) else 'normal')

    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(95.4, 97.15)
    ax.set_ylabel('Eval Pooled-ID Amean (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.set_title('Seed Robustness: 3/3 BEATs seeds clear D2 margin (mean 96.72); frozen adds +0.33 to FS_LDN', fontsize=8.8, fontweight='bold')

    fig.suptitle(
        'Mechanism & Robustness: Cross-family orthogonality and low seed sensitivity',
        fontsize=10.3, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, 'fig5_complementarity_and_seeds.png')


def main():
    style()
    fig1_headline_progression()
    fig2_alpha_sweep()
    fig3_per_machine_synergy()
    fig4_compute_pareto()
    fig5_complementarity_and_seeds()


if __name__ == '__main__':
    main()
