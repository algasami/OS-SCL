#!/usr/bin/env python
"""beats-band figures; reads committed scores/ only.

    /home/f74134118/anaconda3/bin/python phase3/beats-band/make_plots.py
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SC = os.path.join(HERE, 'scores')
PL = os.path.join(HERE, 'plots')
PKNN_SC = os.path.join(REPO, 'ablation', 'pooled-knn', 'scores')

SURF = '#fcfcfb'
INK = '#1e1e1e'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
AQUA = '#1baf7a'

DPI = 170
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
CAND = ['M1', 'M2', 'M3', 'M4', 'M5']
LABEL = {
    'M1': 'M1\nglobal mean',
    'M2': 'M2\nglobal max',
    'M3': 'M3\nband mean',
    'M4': 'M4\nband max',
    'M5': 'M5\nall four',
}
SEEDS = [f'BEATsASD_bt_arc_s{s}' for s in (2040, 2041, 2042)]
MINUS = '\u2212'


def init_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'axes.unicode_minus': True,
        'figure.facecolor': SURF,
        'axes.facecolor': SURF,
        'savefig.facecolor': SURF,
        'axes.edgecolor': '#cccccc',
        'axes.labelcolor': INK_2,
        'xtick.color': INK_2,
        'ytick.color': INK_2,
        'text.color': INK,
        'grid.color': GRID,
        'grid.linewidth': 0.75,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
    })


def fmt_d(v, nd=2):
    """Signed delta with unicode minus; avoid −0.00."""
    if abs(v) < 0.5 * (10 ** (-nd)):
        return f'{0.0:.{nd}f}'
    sign = '+' if v > 0 else MINUS
    return f'{sign}{abs(v):.{nd}f}'


def load_dev_rules():
    p = os.path.join(SC, 'dev_rules.csv')
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        rows = list(csv.DictReader(f))

    idx = {(r['system'], r['member'], r['machine']): float(r['Amean']) for r in rows}

    def g(system, member='', mach='all'):
        return idx[(system, member, mach)]

    return g


def style_axes(ax, zero_axis='y'):
    ax.set_facecolor(SURF)
    if zero_axis == 'y':
        ax.axhline(0, color=INK, lw=0.85, zorder=2)
        ax.grid(axis='y')
    elif zero_axis == 'x':
        ax.axvline(0, color=INK, lw=0.85, zorder=2)
        ax.grid(axis='x')
    elif zero_axis == 'x_only':
        ax.grid(axis='x')
    ax.set_axisbelow(True)


def fig1_single_vs_x1f(g):
    """Headline: single BEATs vs X1f vs X1f-lite across M1–M5 with +0.05 stop line."""
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    style_axes(ax, 'y')

    x = np.arange(len(CAND))
    w = 0.255

    sing = [g(f'single[{c}]', 'mean') - g('single[M0]', 'mean') for c in CAND]
    ens = [g(f'X1f[{c}]', '') - g('X1f[M0]', '') for c in CAND]
    lite = [g(f'X1f-lite[{c}]', '') - g('X1f-lite[M0]', '') for c in CAND]
    seed_pts = [[g(f'single[{c}]', s) - g('single[M0]', s) for s in SEEDS] for c in CAND]

    assert max(sing) > 0.40 and max(ens) < 0.05 and max(lite) < 0.05

    ax.bar(x - w, sing, w, color=BLUE, label='one BEATs net (3-seed mean)', zorder=3)
    ax.bar(x, ens, w, color=ORANGE, label='inside X1f (3 BEATs + GS12f)', zorder=3)
    ax.bar(x + w, lite, w, color=AQUA, label='inside X1f-lite (1 BEATs + GS12f)', zorder=3)

    for i, pts in enumerate(seed_pts):
        ax.scatter([i - w] * len(pts), pts, s=16, color=INK, zorder=4,
                   label='individual BEATs seeds' if i == 0 else None)

    ax.axhline(0.05, color=MUTED, ls='--', lw=1.0, zorder=2)
    ax.text(len(CAND) - 0.50, 0.062, 'stop rule:\nX1f needs +0.05',
            color=INK_2, ha='right', va='bottom', fontsize=7.8, linespacing=1.15, zorder=5)

    for i in range(len(CAND)):
        top_s = max(sing[i], max(seed_pts[i]))
        ax.text(i - w, top_s + 0.014, fmt_d(sing[i]), ha='center', va='bottom',
                fontsize=7.7, color=INK, fontweight='bold')

        v_e = ens[i]
        if v_e >= -0.005:
            ax.text(i, max(v_e, 0) + 0.008, fmt_d(v_e), ha='center', va='bottom', fontsize=7.4, color=INK)
        else:
            ax.text(i, v_e - 0.009, fmt_d(v_e), ha='center', va='top', fontsize=7.4, color=INK)

        v_l = lite[i]
        if v_l >= -0.005:
            ax.text(i + w, max(v_l, 0) + 0.008, fmt_d(v_l), ha='center', va='bottom', fontsize=7.4, color=INK)
        else:
            ax.text(i + w, v_l - 0.009, fmt_d(v_l), ha='center', va='top', fontsize=7.4, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[c] for c in CAND], fontsize=8.5, color=INK)
    ax.set_xlim(-0.55, len(CAND) - 0.42)
    ax.set_ylim(-0.075, 0.49)
    ax.set_ylabel('dev Amean Δ vs zK′ (M0)')
    ax.set_title(
        f'Band kNN lifts one BEATs net up to {fmt_d(max(sing))} dev; '
        f'X1f (≤{fmt_d(max(ens))}) and X1f-lite (≤{fmt_d(max(lite))}) stay below +0.05',
        fontsize=9.6, fontweight='bold', color=INK, loc='left', pad=10,
    )
    ax.legend(fontsize=8, loc='upper left', ncol=1)
    fig.tight_layout()
    out = os.path.join(PL, 'fig1_single_vs_x1f.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('wrote', out)


def fig2_machine_m3(g):
    """Headline per-machine breakdown for M3 (best single & X1f dev)."""
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    style_axes(ax, 'y')

    x = np.arange(len(MACH))
    w = 0.36
    s3 = [g('single[M3]', 'mean', m) - g('single[M0]', 'mean', m) for m in MACH]
    e3 = [g('X1f[M3]', '', m) - g('X1f[M0]', '', m) for m in MACH]
    seed_pts = [[g('single[M3]', s, m) - g('single[M0]', s, m) for s in SEEDS] for m in MACH]

    tc_idx = MACH.index('ToyConveyor')
    assert s3[tc_idx] > 1.5 and e3[tc_idx] < 0.06

    ax.bar(x - w / 2, s3, w, color=BLUE, label='one BEATs net, M3 − M0 (3-seed mean)', zorder=3)
    ax.bar(x + w / 2, e3, w, color=ORANGE, label='X1f[M3] − X1f', zorder=3)
    for i, pts in enumerate(seed_pts):
        ax.scatter([i - w / 2] * len(pts), pts, s=15, color=INK, zorder=4,
                   label='individual BEATs seeds' if i == 0 else None)

    for i, (a, b) in enumerate(zip(s3, e3)):
        top_a = max(a, max(seed_pts[i]))
        ax.text(i - w / 2, top_a + 0.03, fmt_d(a), ha='center', va='bottom',
                fontsize=8, color=INK, fontweight='bold' if i == tc_idx else 'normal')
        if b >= -0.005:
            ax.text(i + w / 2, max(b, 0) + 0.03, fmt_d(b), ha='center', va='bottom', fontsize=8, color=INK)
        else:
            ax.text(i + w / 2, b - 0.03, fmt_d(b), ha='center', va='top', fontsize=8, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(MACH, fontsize=9, color=INK)
    ax.set_ylim(-0.18, 1.82)
    ax.set_ylabel('dev Amean Δ (M3 vs M0)')
    ax.set_title(
        f'Band mean (M3): single-net gain concentrates on ToyConveyor ({fmt_d(s3[tc_idx])}, 3/3 seeds); '
        f'X1f keeps {fmt_d(e3[tc_idx])}',
        fontsize=9.6, fontweight='bold', color=INK, loc='left', pad=10,
    )
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    out = os.path.join(PL, 'fig2_machine_m3.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('wrote', out)


def fig3_dilution_and_all_rules(g):
    """Explanatory/diagnostic: absolute level dilution (left) + all M1–M5 single-net deltas per machine (right)."""
    order = sorted(MACH, key=lambda m: g('single[M0]', 'mean', m))
    y = np.arange(len(order))

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(11.8, 4.8), sharey=True,
        gridspec_kw={'width_ratios': [1.08, 1.0], 'wspace': 0.07},
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.84, bottom=0.12)
    style_axes(axL, 'x_only')
    style_axes(axR, 'x')

    # Subtle alternating row bands so machines align effortlessly across panels
    for i in range(len(order)):
        if i % 2 == 0:
            axL.axhspan(i - 0.42, i + 0.42, color='#f3f2ee', zorder=0)
            axR.axhspan(i - 0.42, i + 0.42, color='#f3f2ee', zorder=0)

    # --- Left panel: absolute dev Amean (single[M0] -> single[M3] vs GS12f & X1f[M0]) ---
    s0_vals = [g('single[M0]', 'mean', m) for m in order]
    s3_vals = [g('single[M3]', 'mean', m) for m in order]
    gs_vals = [g('GS12f', '', m) for m in order]
    x0_vals = [g('X1f[M0]', '', m) for m in order]

    dy_b = -0.15
    dy_e = 0.15

    for i, (s0, s3) in enumerate(zip(s0_vals, s3_vals)):
        axL.plot([s0, s3], [i + dy_b, i + dy_b], color=BLUE, lw=2.2, zorder=3)

    axL.scatter(s0_vals, y + dy_b, s=44, facecolor=SURF, edgecolor=BLUE, lw=1.5,
                zorder=4, label='single BEATs [M0]')
    axL.scatter(s3_vals, y + dy_b, s=46, color=BLUE, zorder=5, label='single BEATs [M3]')
    axL.scatter(gs_vals, y + dy_e, s=44, marker='s', facecolor=SURF, edgecolor=INK, lw=1.4,
                zorder=4, label='GS12f (12 from-scratch)')
    axL.scatter(x0_vals, y + dy_e, s=44, marker='D', color=ORANGE, zorder=5, label='X1f [M0]')

    # Diagnostic annotations on key machines
    i_tc = order.index('ToyConveyor')
    tc_gap = s3_vals[i_tc] - gs_vals[i_tc]
    assert tc_gap < -12.0
    axL.annotate(
        '', xy=(gs_vals[i_tc] - 0.45, i_tc), xytext=(s3_vals[i_tc] + 0.45, i_tc),
        arrowprops=dict(arrowstyle='<->', color=INK_2, lw=0.95, ls='--'), zorder=4,
    )
    axL.text((s3_vals[i_tc] + gs_vals[i_tc]) / 2, i_tc - 0.10,
             f'{MINUS}{abs(tc_gap):.1f} pts vs GS12f', ha='center', va='bottom',
             fontsize=7.8, color=INK, fontweight='bold')
    axL.text(s0_vals[i_tc] - 0.3, i_tc + dy_b - 0.21,
             f'{s0_vals[i_tc]:.1f}→{s3_vals[i_tc]:.1f}', ha='left', va='bottom',
             fontsize=7.4, color=BLUE)
    axL.text(gs_vals[i_tc] + 0.65, i_tc + dy_e,
             f'GS12f {gs_vals[i_tc]:.1f}', ha='left', va='center', fontsize=7.5, color=INK_2)

    i_fan = order.index('fan')
    fan_gap = s3_vals[i_fan] - gs_vals[i_fan]
    axL.annotate(
        '', xy=(gs_vals[i_fan] - 0.45, i_fan), xytext=(s3_vals[i_fan] + 0.45, i_fan),
        arrowprops=dict(arrowstyle='<->', color=MUTED, lw=0.85, ls='--'), zorder=4,
    )
    axL.text((s3_vals[i_fan] + gs_vals[i_fan]) / 2, i_fan - 0.09,
             f'{MINUS}{abs(fan_gap):.1f} pts', ha='center', va='bottom', fontsize=7.5, color=INK_2)

    i_car = order.index('ToyCar')
    car_lead = s3_vals[i_car] - gs_vals[i_car]
    car_d = s3_vals[i_car] - s0_vals[i_car]
    assert car_lead > 0.5 and car_d < 0.2
    axL.annotate(
        f'BEATs leads GS12f by +{car_lead:.1f} pt;\nM3 adds only {fmt_d(car_d)}',
        xy=(s0_vals[i_car] - 0.45, i_car + dy_b), xytext=(72.0, i_car),
        ha='left', va='center', fontsize=7.7, color=INK,
        arrowprops=dict(arrowstyle='->', color=MUTED, lw=0.85),
    )

    axL.set_xlim(66.5, 102.0)
    axL.set_xlabel('dev Amean (%)')
    axL.set_yticks(y)
    axL.set_yticklabels(order, fontsize=9, color=INK)
    axL.invert_yaxis()
    axL.set_title('A. Absolute level: BEATs lags GS12f where M3 gains most',
                  loc='left', fontsize=9.2, color=INK, pad=7)
    axL.legend(loc='lower left', fontsize=7.8, ncol=1, handletextpad=0.5)

    # --- Right panel: single-net Δ vs M0 across all 5 rules (M1–M5) ---
    rule_specs = [
        ('M1', 'M1 gmean', 'o', SURF, BLUE, -0.22),
        ('M3', 'M3 bmean', 's', BLUE, BLUE, -0.11),
        ('M2', 'M2 gmax', '^', SURF, ORANGE, 0.00),
        ('M4', 'M4 bmax', 'v', ORANGE, ORANGE, 0.11),
        ('M5', 'M5 all four', 'D', AQUA, INK, 0.22),
    ]

    deltas = {c: [g(f'single[{c}]', 'mean', m) - g('single[M0]', 'mean', m) for m in order] for c in CAND}
    for i in range(len(order)):
        row_d = [deltas[c][i] for c in CAND]
        axR.plot([min(row_d), max(row_d)], [i, i], color='#cfcec9', lw=2.4, zorder=2)

    for c, lbl, mk, mfc, mec, dy in rule_specs:
        axR.scatter(
            deltas[c], y + dy, s=44, marker=mk, facecolor=mfc, edgecolor=mec,
            lw=1.3 if mfc == SURF else 0.75, zorder=4, label=lbl,
        )

    # Direct dark-ink labels for key trade-offs
    d_m4_tc = deltas['M4'][i_tc]
    d_m3_tc = deltas['M3'][i_tc]
    d_m5_tc = deltas['M5'][i_tc]
    axR.text(d_m4_tc - 0.05, i_tc + 0.11, f'M4 {fmt_d(d_m4_tc)}', ha='right', va='center',
             fontsize=7.6, color=INK)
    axR.text(d_m3_tc + 0.06, i_tc - 0.11, f'M3 {fmt_d(d_m3_tc)}', ha='left', va='center',
             fontsize=7.6, color=INK, fontweight='bold')
    axR.text(d_m5_tc + 0.06, i_tc + 0.24, f'M5 {fmt_d(d_m5_tc)}', ha='left', va='center',
             fontsize=7.5, color=INK)

    i_pump = order.index('pump')
    d_m2_p = deltas['M2'][i_pump]
    d_m5_p = deltas['M5'][i_pump]
    x1f_m5_p = g('X1f[M5]', '', 'pump') - g('X1f[M0]', '', 'pump')
    assert d_m5_p > 0.8 and x1f_m5_p < -0.015
    axR.text(d_m2_p + 0.06, i_pump - 0.05, f'M2 {fmt_d(d_m2_p)}', ha='left', va='center',
             fontsize=7.6, color=INK)
    axR.text(d_m5_p + 0.06, i_pump + 0.24,
             f'M5 {fmt_d(d_m5_p)} (X1f: {fmt_d(x1f_m5_p)})', ha='left', va='center',
             fontsize=7.5, color=INK)

    axR.text(deltas['M3'][i_fan] + 0.06, i_fan - 0.11, f'M3 {fmt_d(deltas["M3"][i_fan])}',
             ha='left', va='center', fontsize=7.5, color=INK)

    axR.set_xlim(-0.92, 2.15)
    axR.set_xlabel('Single BEATs dev Δ Amean vs M0')
    axR.set_title('B. Rule trade-offs across machines (single BEATs, 3-seed mean)',
                  loc='left', fontsize=9.2, color=INK, pad=7)
    axR.legend(loc='lower right', fontsize=7.8, ncol=1, handletextpad=0.5)

    fig.suptitle(
        f'Why X1f dilutes BEATs gains: ToyConveyor stays {abs(tc_gap):.1f} pts below GS12f, '
        f'and max/band rules trade off across machines',
        x=0.10, ha='left', y=0.955, fontsize=10.3, fontweight='bold', color=INK,
    )
    out = os.path.join(PL, 'fig3_dilution_and_all_rules_by_machine.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('wrote', out)


def fig4_beats_vs_mfn_pooled_knn(g):
    """Cross-study diagnostic: BEATs (beats-band) vs MFN (ablation/pooled-knn)."""
    sel_p = os.path.join(PKNN_SC, 'select.json')
    conf_p = os.path.join(PKNN_SC, 'confirm.json')
    if not (os.path.exists(sel_p) and os.path.exists(conf_p)):
        print('skip fig4 (missing ablation/pooled-knn/scores/select.json or confirm.json)')
        return

    sel = json.load(open(sel_p, encoding='UTF-8'))
    conf = json.load(open(conf_p, encoding='UTF-8'))

    pairs = [
        ('Gmean', 'M1', 'C1'),
        ('Gmax', 'M2', 'C2'),
        ('Bmean', 'M3', 'C4'),
        ('Bmax', 'M4', 'C5'),
        ('All four', 'M5', 'C6'),
    ]

    bt_d = [g(f'single[{mc}]', 'mean') - g('single[M0]', 'mean') for _, mc, _ in pairs]
    bt_seeds = [[g(f'single[{mc}]', s) - g('single[M0]', s) for s in SEEDS] for _, mc, _ in pairs]
    mfn_d = [float(sel['candidates'][ck]['d_Amean']) for _, _, ck in pairs]
    mfn_seeds = [list(sel['candidates'][ck]['d_Amean_per_seed']) for _, _, ck in pairs]

    # Verify key cross-study claims directly from data
    assert mfn_d[1] < -0.25 and mfn_d[3] < -0.20   # max pooling hurts MFN
    assert bt_d[1] > 0.20 and bt_d[3] > 0.05       # max pooling helps BEATs
    assert bt_d[2] == max(bt_d)                     # Bmean wins on BEATs

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(12.2, 4.7), gridspec_kw={'width_ratios': [1.14, 1.06], 'wspace': 0.22},
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.14)
    style_axes(axL, 'y')
    style_axes(axR, 'y')

    # --- Left panel: pooling-rule Δ dev Amean on BEATs vs MFN ---
    x = np.arange(len(pairs))
    w = 0.36
    axL.bar(x - w / 2, bt_d, w, color=BLUE, label='BEATs vs zK′ (3-seed dev)', zorder=3)
    axL.bar(x + w / 2, mfn_d, w, color=ORANGE, label='MFN vs S1′ (4-seed dev, pooled-knn)', zorder=3)

    for i in range(len(pairs)):
        axL.scatter([i - w / 2] * len(bt_seeds[i]), bt_seeds[i], s=14, color=INK, zorder=4,
                    label='individual seeds' if i == 0 else None)
        axL.scatter([i + w / 2] * len(mfn_seeds[i]), mfn_seeds[i], s=14, color=INK, zorder=4)

        b_top = max(bt_d[i], max(bt_seeds[i]))
        axL.text(i - w / 2, b_top + 0.018, fmt_d(bt_d[i]), ha='center', va='bottom',
                 fontsize=7.6, color=INK, fontweight='bold' if i == 2 else 'normal')

        m_v = mfn_d[i]
        if m_v >= 0:
            m_top = max(m_v, max(mfn_seeds[i]))
            axL.text(i + w / 2, m_top + 0.018, fmt_d(m_v), ha='center', va='bottom', fontsize=7.6, color=INK)
        else:
            m_bot = min(m_v, min(mfn_seeds[i]))
            axL.text(i + w / 2, m_bot - 0.022, fmt_d(m_v), ha='center', va='top', fontsize=7.6, color=INK)

    axL.set_xticks(x)
    axL.set_xticklabels([f'{nm}\n({mc} / {ck})' for nm, mc, ck in pairs], fontsize=8.2, color=INK)
    axL.set_ylim(-0.46, 0.65)
    axL.set_ylabel('Single-model dev Δ Amean')
    axL.set_title('A. Max pooling hurts MFN but helps BEATs; Bmean wins on BEATs',
                  loc='left', fontsize=9.1, color=INK, pad=7)
    axL.legend(loc='upper left', fontsize=7.6, ncol=2, columnspacing=1.0, handletextpad=0.45)

    # --- Right panel: single-to-ensemble transfer retention ---
    mfn_eval_s = float(conf['eval8']['Amean'])
    mfn_eval_e = float(conf['ensemble_eval']['Amean'])
    mfn_dev_s = float(conf['dev8']['Amean'])
    mfn_dev_e = float(conf['ensemble_dev']['Amean'])

    bt_m3_s = g('single[M3]', 'mean') - g('single[M0]', 'mean')
    bt_m3_x1f = g('X1f[M3]', '') - g('X1f[M0]', '')
    bt_m3_lite = g('X1f-lite[M3]', '') - g('X1f-lite[M0]', '')

    ret_mfn_eval = 100.0 * mfn_eval_e / mfn_eval_s
    ret_mfn_dev = 100.0 * mfn_dev_e / mfn_dev_s
    ret_x1f = 100.0 * bt_m3_x1f / bt_m3_s
    ret_lite = 100.0 * bt_m3_lite / bt_m3_s

    assert 30.0 < ret_mfn_eval < 45.0
    assert 3.0 < ret_x1f < 7.0
    assert ret_lite < 1.0

    bars = [
        ('MFN C1 → G8\neval (8/8)', ret_mfn_eval, ORANGE, 1.0,
         f'{ret_mfn_eval:.1f}%\n({fmt_d(mfn_eval_e)}/{fmt_d(mfn_eval_s)})'),
        ('MFN C1 → G8\ndev (8/8)', ret_mfn_dev, ORANGE, 0.52,
         f'{ret_mfn_dev:.1f}%\n({fmt_d(mfn_dev_e)}/{fmt_d(mfn_dev_s)})'),
        ('BEATs M3 → X1f\ndev (3/15)', ret_x1f, BLUE, 1.0,
         f'{ret_x1f:.1f}%\n({fmt_d(bt_m3_x1f, 3)}/{fmt_d(bt_m3_s)})'),
        ('BEATs M3 → lite\ndev (1/13)', ret_lite, AQUA, 1.0,
         f'{ret_lite:.1f}%\n({fmt_d(bt_m3_lite, 3)}/{fmt_d(bt_m3_s)})'),
    ]

    # Pre-registered expectation band (30–50% from pooled-knn eval analogue)
    axR.axhspan(30.0, 50.0, color='#ecebe6', zorder=1)
    axR.axhline(30.0, color=MUTED, ls=':', lw=0.9, zorder=2)
    axR.axhline(50.0, color=MUTED, ls=':', lw=0.9, zorder=2)
    axR.text(len(bars) - 0.50, 47.6, 'pre-registered expectation (30–50%)',
             ha='right', va='top', fontsize=7.6, color=INK_2)

    xr = np.arange(len(bars))
    for i, (_, val, col, alp, ann) in enumerate(bars):
        axR.bar(i, val, 0.54, color=col, alpha=alp, zorder=3)
        axR.text(i, val + 1.2, ann, ha='center', va='bottom', fontsize=7.5, color=INK,
                 fontweight='bold' if i in (0, 2, 3) else 'normal')

    axR.set_xticks(xr)
    axR.set_xticklabels([b[0] for b in bars], fontsize=8.0, color=INK)
    axR.set_xlim(-0.55, len(bars) - 0.45)
    axR.set_ylim(0, 55)
    axR.set_ylabel('Ensemble retention of single-net Δ (%)')
    axR.set_title('B. Transfer to ensemble: BEATs→X1f retains ~5%, X1f-lite <1%',
                  loc='left', fontsize=9.1, color=INK, pad=7)

    fig.suptitle(
        f'Cross-study vs MFN (pooled-knn): BEATs tolerates max pooling, '
        f'yet X1f retains {ret_x1f:.1f}% vs G8\'s {ret_mfn_eval:.0f}% eval transfer',
        x=0.075, ha='left', y=0.955, fontsize=10.2, fontweight='bold', color=INK,
    )
    out = os.path.join(PL, 'fig4_beats_vs_mfn_pooled_knn.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('wrote', out)


def main():
    init_style()
    g = load_dev_rules()
    if g is None:
        print('skip all figures (no scores/dev_rules.csv)')
        return
    os.makedirs(PL, exist_ok=True)
    fig1_single_vs_x1f(g)
    fig2_machine_m3(g)
    fig3_dilution_and_all_rules(g)
    fig4_beats_vs_mfn_pooled_knn(g)


if __name__ == '__main__':
    main()
