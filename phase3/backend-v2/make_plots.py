#!/usr/bin/env python
"""Generate figures for phase3/backend-v2.

Reads exclusively from committed `scores/` files (local + cross-study Phase-2 summaries).
Run with base conda Python (has matplotlib):
    /home/f74134118/anaconda3/bin/python phase3/backend-v2/make_plots.py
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
BLUE = '#2a78d6'    # Slot 1: dev / primary arm
ORANGE = '#eb6834'  # Slot 2: eval / secondary arm
AQUA = '#1baf7a'    # Slot 3: combined / highlight (always dark-ink direct labels)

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


def fmt_delta(x, dp=2):
    s = f'{x:+.{dp}f}'
    return s.replace('-', '\u2212')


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


# ----------------------------------------------------------------------------- Fig 1
def fig1_axis_ablation():
    dev_rows = read_csv(os.path.join(SCORES, 'dev_candidates.csv'))
    ev_rows = read_csv(os.path.join(SCORES, 'eval_candidates.csv'))
    boot = read_json(os.path.join(SCORES, 'bootstrap.json'))
    if not dev_rows or not ev_rows:
        return print('skip fig1 (missing dev/eval_candidates.csv)')

    dev_d = {(r['track'], r['candidate']): float(r['d_Amean']) for r in dev_rows}
    ev_d = {(r['track'], r['candidate']): float(r['d_Amean']) for r in ev_rows}

    single_order = [
        ('C1T_CAL1_logce', 'A: CAL1 log-CE'),
        ('C1T_CAL2_robust', 'A: CAL2 robust IQR'),
        ('C1T_CAL3_probit', 'A: CAL3 probit'),
        ('C1T_GEO1_k5', 'B: GEO1 k=5'),
        ('C1T_GEO2_ldn_ratio', 'B: GEO2 LDN-ratio'),
        ('C1T_GEO3_ldn_diff', 'B: GEO3 LDN-diff'),
        ('C1T_GEO4_center', 'B: GEO4 center'),
        ('C1T_GEO5a_maha', 'B: GEO5a OAS-Maha'),
        ('C1T_GEO5b_white_knn', 'B: GEO5b white-1NN'),
        ('C1T_GEO6_subcluster', 'B: GEO6 K=16'),
        ('COMB_single', 'COMB_single* (A+B)'),
    ]
    ens_order = [
        ('GS12f_CAL1_logce', 'A: CAL1 log-CE'),
        ('GS12f_CAL2_robust', 'A: CAL2 robust IQR'),
        ('GS12f_CAL3_probit', 'A: CAL3 probit'),
        ('GS12f_GEO1_k5', 'B: GEO1 k=5'),
        ('GS12f_GEO2_ldn_ratio', 'B: GEO2 LDN-ratio'),
        ('GS12f_GEO3_ldn_diff', 'B: GEO3 LDN-diff'),
        ('GS12f_GEO4_center', 'B: GEO4 center'),
        ('GS12f_GEO5a_maha', 'B: GEO5a OAS-Maha'),
        ('GS12f_GEO5b_white_knn', 'B: GEO5b white-1NN'),
        ('GS12f_GEO6_subcluster', 'B: GEO6 K=16'),
        ('ENS1_gmean', 'C: ENS1 +gmean'),
        ('ENS2_c1t', 'C: ENS2 C1T'),
        ('ENS3_joint_knn', 'C: ENS3 joint-kNN'),
        ('ENS_RAW_w1', 'D: +RAW w=1'),
        ('ENS_RAW_w2', 'D: +RAW w=2'),
        ('ENS_RAW_w4', 'D: +RAW w=4'),
        ('COMB_ens', 'COMB_ens* (A+B+C+D)'),
    ]

    assert ev_d[('single', 'COMB_single')] > 0.80 and ev_d[('ensemble', 'COMB_ens')] > 0.85

    fig, axs = plt.subplots(1, 2, figsize=(12.2, 5.6), gridspec_kw={'width_ratios': [1.0, 1.15]})
    panels = [
        (axs[0], 'single', single_order, 'Single network (8-seed mean Δ vs C1ᵀ: 94.11 / 94.37)',
         boot['single']['COMB_single-C1T']['Amean'] if boot else None),
        (axs[1], 'ensemble', ens_order, '12-network ensemble (Δ vs GS12f: 95.01 / 95.03)',
         boot['ensemble']['COMB_ens-GS12f']['Amean'] if boot else None),
    ]
    for ax, trk, order, subtitle, comb_ci in panels:
        y = np.arange(len(order))
        h = 0.36
        dv = [dev_d[(trk, k)] for k, _ in order]
        ev = [ev_d[(trk, k)] for k, _ in order]
        ax.axvline(0.0, color=INK, lw=0.9, ls='--', zorder=2)
        ax.barh(y - h / 2, dv, height=h, color=BLUE, alpha=0.88, label='dev', zorder=3)
        ax.barh(y + h / 2, ev, height=h, color=ORANGE, alpha=0.90, label='eval', zorder=3)

        # Highlight axis separators lightly
        for i in range(1, len(order)):
            if order[i][1][0] != order[i - 1][1][0]:
                ax.axhline(i - 0.5, color=GRID, lw=0.8, ls=':', zorder=1)

        # Direct labels on key bars (LDN-ratio, COMB, and outliers)
        for i, (k, _) in enumerate(order):
            for val, dy, is_ev in ((dv[i], -h / 2, False), (ev[i], h / 2, True)):
                is_hi = k in ('COMB_single', 'COMB_ens', 'C1T_GEO2_ldn_ratio', 'GS12f_GEO2_ldn_ratio',
                              'GS12f_GEO4_center', 'ENS_RAW_w4')
                if is_hi:
                    if is_ev and ('COMB' in k) and comb_ci is not None:
                        anchor = comb_ci[2] + 0.04
                        ha = 'left'
                    else:
                        anchor = val + (0.03 if val >= 0 else -0.03)
                        ha = 'left' if val >= 0 else 'right'
                    ax.text(anchor, i + dy, fmt_delta(val, 2), va='center', ha=ha,
                            fontsize=7.5, color=INK, fontweight='bold' if 'COMB' in k else 'normal')

        if comb_ci is not None:
            pt, lo, hi = comb_ci
            yi = len(order) - 1 + h / 2
            ax.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt='none', ecolor=INK,
                        elinewidth=1.2, capsize=2.8, zorder=5)

        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in order], fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlim(-0.80, 1.78)
        ax.set_xlabel('Δ pooled Amean (percentage points)')
        ax.set_title(subtitle, loc='left', fontsize=9.3, color=INK_2, pad=6)
        ax.grid(axis='x')
        ax.set_axisbelow(True)

    axs[0].legend(loc='upper right', fontsize=8.5)
    fig.suptitle(
        f'Ratio LDN drives +0.86/+0.59 eval alone; dev-picked COMB gains {fmt_delta(ev_d[("single", "COMB_single")])} '
        f'(single) and {fmt_delta(ev_d[("ensemble", "COMB_ens")])} (ensemble) on eval',
        x=0.01, y=1.01, ha='left', fontsize=10.4, fontweight='bold',
    )
    fig.text(0.01, -0.02, '*Dev-selected winners with 95% stratified clip-bootstrap CIs on eval (2,000 draws). '
             'Post-hoc study on 12 fresh Phase-2 networks.', fontsize=7.8, color=MUTED)
    fig.tight_layout()
    save_fig(fig, 'fig1_axis_ablation.png')


# ----------------------------------------------------------------------------- Fig 2
def fig2_progression_cross_study():
    dev_rows = read_csv(os.path.join(SCORES, 'dev_candidates.csv'))
    ev_rows = read_csv(os.path.join(SCORES, 'eval_candidates.csv'))
    dec = read_json(os.path.join(SCORES, 'decisions.json'))
    if not dev_rows or not ev_rows or not dec:
        return print('skip fig2 (missing scores)')

    dev_m = {(r['track'], r['candidate']): r for r in dev_rows}
    ev_m = {(r['track'], r['candidate']): r for r in ev_rows}

    # Cross-study Phase-2 R0 fresh 8-seed mean from committed CSVs (graceful fallback)
    r0_dev, r0_ev, r0_dev_pid, r0_ev_pid = 93.32, 93.41, 93.49, 93.42
    p2_single = []
    for rel in ('synthesis/fresh-confirm/scores/single.csv', 'synthesis/ensemble-g8/scores/single.csv'):
        p2_single += read_csv(os.path.join(REPO, rel))
    if p2_single:
        g_r0_d = [r for r in p2_single if '_fc_nogain_' in r['run'] and r['rule'] == 'R0' and r['dataset'] == 'dev']
        g_r0_e = [r for r in p2_single if '_fc_nogain_' in r['run'] and r['rule'] == 'R0' and r['dataset'] == 'eval']
        if len(g_r0_d) == 8 and len(g_r0_e) == 8:
            r0_dev = float(np.mean([float(r['Amean']) for r in g_r0_d]))
            r0_ev = float(np.mean([float(r['Amean']) for r in g_r0_e]))
            r0_dev_pid = float(np.mean([float(r['Amean_perID']) for r in g_r0_d]))
            r0_ev_pid = float(np.mean([float(r['Amean_perID']) for r in g_r0_e]))

    d3 = dec['D3_external_descriptive']
    # (label, dev_pool, ev_pool, dev_pid, ev_pid, is_new)
    items = [
        ('Paper\nOS-SCL', 92.97, 93.22, np.nan, np.nan, False),
        ('Single\nR0 (8s)', r0_dev, r0_ev, r0_dev_pid, r0_ev_pid, False),
        ('Single\nC1ᵀ (8s)', float(dev_m[('single', 'C1T')]['Amean']), float(ev_m[('single', 'C1T')]['Amean']),
         float(dev_m[('single', 'C1T')]['Amean_perID']), float(ev_m[('single', 'C1T')]['Amean_perID']), False),
        ('Single\nCOMB*', float(dev_m[('single', 'COMB_single')]['Amean']), float(ev_m[('single', 'COMB_single')]['Amean']),
         float(dev_m[('single', 'COMB_single')]['Amean_perID']), float(ev_m[('single', 'COMB_single')]['Amean_perID']), True),
        ('Ens\nGS12f', float(dev_m[('ensemble', 'GS12f')]['Amean']), float(ev_m[('ensemble', 'GS12f')]['Amean']),
         float(dev_m[('ensemble', 'GS12f')]['Amean_perID']), float(ev_m[('ensemble', 'GS12f')]['Amean_perID']), False),
        ('Ens\nCOMB*', float(dev_m[('ensemble', 'COMB_ens')]['Amean']), float(ev_m[('ensemble', 'COMB_ens')]['Amean']),
         float(dev_m[('ensemble', 'COMB_ens')]['Amean_perID']), float(ev_m[('ensemble', 'COMB_ens')]['Amean_perID']), True),
        ('Ext.\nX1f', d3['X1f_dev']['Amean'], d3['X1f_eval']['Amean'],
         d3['X1f_dev']['Amean_perID'], d3['X1f_eval']['Amean_perID'], False),
        ('Ext.\nX1f_v2†', d3['X1f_v2_dev']['Amean'], d3['X1f_v2_eval']['Amean'],
         d3['X1f_v2_dev']['Amean_perID'], d3['X1f_v2_eval']['Amean_perID'], True),
    ]

    assert items[3][2] > items[4][2], 'COMB_single eval should beat GS12f eval'
    assert items[5][2] > items[6][2], 'COMB_ens eval should beat X1f eval'

    fig, axs = plt.subplots(1, 2, figsize=(13.2, 4.5), sharey=True)
    x = np.arange(len(items))
    w = 0.36

    for ax, mode, title in (
        (axs[0], 'pooled', 'Pooled-ID Amean (eval.py convention)'),
        (axs[1], 'perid', 'Per-ID Amean (DCASE / literature convention)'),
    ):
        dv = [it[1] if mode == 'pooled' else it[3] for it in items]
        ev = [it[2] if mode == 'pooled' else it[4] for it in items]
        ax.axvline(5.5, color=MUTED, lw=1.0, ls='--', zorder=1)
        ax.text(2.5, 96.88, 'From-scratch track', fontsize=8.0, color=INK_2, ha='center', va='bottom', fontweight='bold')
        ax.text(6.5, 96.88, 'External (BEATs)', fontsize=8.0, color=INK_2, ha='center', va='bottom', fontweight='bold')

        for i in range(len(items)):
            if not np.isnan(dv[i]):
                ax.bar(i - w / 2, dv[i], width=w, color=BLUE, alpha=0.92 if items[i][5] else 0.55,
                       edgecolor=INK if items[i][5] else 'none', linewidth=0.7,
                       label='dev' if i == 1 else None, zorder=3)
                ax.text(i - w / 2 - 0.02, dv[i] + 0.06, f'{dv[i]:.2f}', ha='center', va='bottom',
                        fontsize=6.5, color=INK, fontweight='bold' if items[i][5] else 'normal')
            if not np.isnan(ev[i]):
                ax.bar(i + w / 2, ev[i], width=w, color=ORANGE, alpha=0.94 if items[i][5] else 0.58,
                       edgecolor=INK if items[i][5] else 'none', linewidth=0.7,
                       label='eval' if i == 1 else None, zorder=3)
                ax.text(i + w / 2 + 0.02, ev[i] + 0.06, f'{ev[i]:.2f}', ha='center', va='bottom',
                        fontsize=6.5, color=INK, fontweight='bold' if items[i][5] else 'normal')

        if mode == 'perid':
            for val, lbl, yoff in (
                (93.97, 'PerMix TFSTgram (93.97)', 0.05),
                (95.58, 'PerMix BEATs (95.58)', 0.05),
                (96.20, 'AdaBEAM (96.2)', 0.05),
            ):
                ax.axhline(val, color='#888888', lw=0.8, ls=':', zorder=2)
                ax.text(-0.42, val + yoff, lbl, fontsize=7.0, color=INK_2, va='bottom')

        ax.set_xticks(x)
        ax.set_xticklabels([it[0] for it in items], fontsize=7.9)
        ax.set_ylim(92.5, 97.25)
        ax.set_title(title, loc='left', fontsize=9.3, color=INK_2, pad=6)
        ax.grid(axis='y')
        ax.set_axisbelow(True)

    axs[0].set_ylabel('Amean (%)')
    axs[0].legend(loc='upper left', fontsize=8.3)
    fig.suptitle(
        'Zero-retraining back-end: single COMB (95.25) beats 12-net GS12f (95.03); '
        'from-scratch COMB_ens (95.95) beats external X1f (95.51)',
        x=0.01, y=1.01, ha='left', fontsize=10.2, fontweight='bold',
    )
    fig.text(0.01, -0.03, '*Adopted post-hoc on 12 fresh Phase-2 networks (outlined bars). '
             '†Descriptive external check (X1f_v2 = COMB_ens + 2.375·ΣzK′[BEATs]).', fontsize=7.8, color=MUTED)
    fig.tight_layout()
    save_fig(fig, 'fig2_progression_cross_study.png')


# ----------------------------------------------------------------------------- Fig 3
def fig3_per_machine_diagnosis():
    ev_m = read_csv(os.path.join(SCORES, 'eval_machines.csv'))
    boot = read_json(os.path.join(SCORES, 'bootstrap.json'))
    if not ev_m:
        return print('skip fig3 (missing eval_machines.csv)')

    def get_m(trk, cand, col='Amean'):
        return {r['machine']: float(r[col]) for r in ev_m if r['track'] == trk and r['candidate'] == cand}

    s_base = get_m('single', 'C1T')
    s_ldn = get_m('single', 'C1T_GEO2_ldn_ratio')
    s_comb = get_m('single', 'COMB_single')

    e_base = get_m('ensemble', 'GS12f')
    e_ldn = get_m('ensemble', 'GS12f_GEO2_ldn_ratio')
    e_comb = get_m('ensemble', 'COMB_ens')

    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.1), sharey=True)
    x = np.arange(len(MACH))
    w = 0.34

    # Left: Single
    d_sldn = [s_ldn[m] - s_base[m] for m in MACH]
    d_scmb = [s_comb[m] - s_base[m] for m in MACH]
    axs[0].axhline(0.0, color=INK, lw=0.9, ls='--', zorder=2)
    axs[0].bar(x - w / 2, d_sldn, w, color=BLUE, alpha=0.88, label='GEO2_ldn_ratio only (+0.86)', zorder=3)
    axs[0].bar(x + w / 2, d_scmb, w, color=ORANGE, alpha=0.90, label='COMB_single (+0.88)', zorder=3)
    for i in range(len(MACH)):
        for v, dx in ((d_sldn[i], -w / 2), (d_scmb[i], w / 2)):
            va = 'bottom' if v >= 0 else 'top'
            yoff = 0.08 if v >= 0 else -0.08
            axs[0].text(i + dx, v + yoff, fmt_delta(v, 2), ha='center', va=va, fontsize=7.4, color=INK)
    axs[0].set_title('Single network eval Δ vs C1ᵀ (8-seed mean)', loc='left', fontsize=9.3, color=INK_2)
    axs[0].legend(loc='upper left', fontsize=8.2)

    # Right: Ensemble
    d_eldn = [e_ldn[m] - e_base[m] for m in MACH]
    d_ecmb = [e_comb[m] - e_base[m] for m in MACH]
    axs[1].axhline(0.0, color=INK, lw=0.9, ls='--', zorder=2)
    axs[1].bar(x - w / 2, d_eldn, w, color=BLUE, alpha=0.88, label='GEO2_ldn_ratio only (+0.59)', zorder=3)
    axs[1].bar(x + w / 2, d_ecmb, w, color=ORANGE, alpha=0.90, label='COMB_ens (+0.93)', zorder=3)
    for i, m in enumerate(MACH):
        va0 = 'bottom' if d_eldn[i] >= 0 else 'top'
        axs[1].text(i - w / 2, d_eldn[i] + (0.08 if d_eldn[i] >= 0 else -0.08),
                    fmt_delta(d_eldn[i], 2), ha='center', va=va0, fontsize=7.4, color=INK)
        if boot and f'{m}_Amean' in boot['ensemble']['COMB_ens-GS12f']:
            pt, lo, hi = boot['ensemble']['COMB_ens-GS12f'][f'{m}_Amean']
            axs[1].errorbar(i + w / 2, pt, yerr=[[pt - lo], [hi - pt]], fmt='none',
                            ecolor=INK, elinewidth=1.1, capsize=2.6, zorder=5)
            ylab = (hi + 0.12) if pt >= 0 else (lo - 0.12)
            va1 = 'bottom' if pt >= 0 else 'top'
            axs[1].text(i + w / 2, ylab, fmt_delta(pt, 2), ha='center', va=va1,
                        fontsize=7.4, color=INK, fontweight='bold')
    axs[1].set_title('12-network ensemble eval Δ vs GS12f (with 95% CIs on COMB_ens)', loc='left', fontsize=9.3, color=INK_2)
    axs[1].legend(loc='upper left', fontsize=8.2)

    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([MACH_SHORT[m] for m in MACH], fontsize=8.5)
        ax.set_ylim(-3.1, 5.95)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Eval pooled Amean Δ (percentage points)')

    fig.suptitle(
        'GEO2_ldn_ratio improves all 6 eval machines (incl. valve); COMB_ens surges +4.36 on ToyConveyor but trades −1.67 on valve',
        x=0.01, y=1.01, ha='left', fontsize=10.1, fontweight='bold',
    )
    fig.text(0.01, -0.02, 'Valve drop in COMB_ens stems from CAL1_logce (−0.70), gmean/TTA (−0.95), and RAW_mel_maha (−0.18); '
             'per-ID eval valve drop is smaller (−0.66).', fontsize=7.8, color=MUTED)
    fig.tight_layout()
    save_fig(fig, 'fig3_per_machine_diagnosis.png')


# ----------------------------------------------------------------------------- Fig 4
def fig4_seeds_and_raw_probe():
    ev_seeds = read_csv(os.path.join(SCORES, 'eval_single_seeds.csv'))
    ev_cands = read_csv(os.path.join(SCORES, 'eval_candidates.csv'))
    dev_raw = read_csv(os.path.join(SCORES, 'dev_raw.csv'))
    ev_raw = read_csv(os.path.join(SCORES, 'eval_raw.csv'))
    ev_mach = read_csv(os.path.join(SCORES, 'eval_machines.csv'))
    if not ev_seeds or not dev_raw or not ev_raw:
        return print('skip fig4 (missing seed or raw CSVs)')

    seeds = [f's{s}' for s in range(2060, 2068)]
    def seed_vals(cand):
        d = {r['run'][-5:]: float(r['Amean']) for r in ev_seeds if r['candidate'] == cand}
        return [d[s] for s in seeds]

    v_c1t = seed_vals('C1T')
    v_ldn = seed_vals('C1T_GEO2_ldn_ratio')
    v_cmb = seed_vals('COMB_single')
    gs12f_ev = next(float(r['Amean']) for r in ev_cands if r['track'] == 'ensemble' and r['candidate'] == 'GS12f')

    n_beat_gs = sum(v > gs12f_ev for v in v_cmb)
    assert all(a > b for a, b in zip(v_cmb, v_c1t)), 'expected 8/8 seeds positive'

    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Left: 8 fresh seeds on eval
    x = np.arange(len(seeds))
    axs[0].axhline(gs12f_ev, color=INK, lw=1.0, ls='--', zorder=2)
    axs[0].text(7.35, gs12f_ev + 0.04, f'12-net GS12f ({gs12f_ev:.2f})', ha='right', va='bottom',
                fontsize=7.6, color=INK, fontweight='bold')
    for i in range(len(seeds)):
        axs[0].plot([i, i], [v_c1t[i], v_cmb[i]], color='#cccccc', lw=1.4, zorder=2)
    axs[0].scatter(x, v_c1t, s=42, color='#888888', marker='o', label='C1ᵀ incumbent (mean 94.37)', zorder=3)
    axs[0].scatter(x, v_ldn, s=42, color=BLUE, marker='s', label='GEO2_ldn_ratio (mean 95.23)', zorder=4)
    axs[0].scatter(x, v_cmb, s=48, color=ORANGE, marker='^', label='COMB_single (mean 95.25)', zorder=5)
    for i in range(len(seeds)):
        axs[0].text(i, max(v_cmb[i], v_ldn[i]) + 0.08, fmt_delta(v_cmb[i] - v_c1t[i], 2), ha='center', va='bottom',
                    fontsize=7.2, color=INK)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(seeds, fontsize=8.3)
    axs[0].set_ylim(93.75, 96.30)
    axs[0].set_ylabel('Eval pooled Amean (%)')
    axs[0].set_title(f'8/8 fresh seeds gain +0.71 to +1.10; {n_beat_gs}/8 beat 12-net GS12f',
                     loc='left', fontsize=9.2, color=INK_2)
    axs[0].legend(loc='lower right', fontsize=7.9)
    axs[0].grid(axis='y')
    axs[0].set_axisbelow(True)

    # Right: Axis D RAW_mel_maha (zero neural net) vs GS12f per machine
    r_dev = {r['machine']: float(r['Amean']) for r in dev_raw if r['probe'] == 'RAW_mel_maha'}
    r_ev = {r['machine']: float(r['Amean']) for r in ev_raw if r['probe'] == 'RAW_mel_maha'}
    gs_ev_m = {r['machine']: float(r['Amean']) for r in ev_mach if r['track'] == 'ensemble' and r['candidate'] == 'GS12f'}
    assert r_ev['ToyConveyor'] > gs_ev_m['ToyConveyor']

    xm = np.arange(len(MACH))
    w = 0.27
    axs[1].bar(xm - w, [r_dev[m] for m in MACH], w, color=BLUE, alpha=0.88, label='RAW_mel_maha dev (no NN)', zorder=3)
    axs[1].bar(xm, [r_ev[m] for m in MACH], w, color=ORANGE, alpha=0.90, label='RAW_mel_maha eval (no NN)', zorder=3)
    axs[1].bar(xm + w, [gs_ev_m[m] for m in MACH], w, color='#888888', alpha=0.72, label='12-net GS12f eval', zorder=3)
    # Direct label ToyConveyor and valve
    for idx_m in (4, 5):
        m = MACH[idx_m]
        axs[1].text(idx_m, r_ev[m] + 0.9, f'{r_ev[m]:.1f}', ha='center', va='bottom',
                    fontsize=7.6, color=INK, fontweight='bold')
        axs[1].text(idx_m + w, gs_ev_m[m] + 0.9, f'{gs_ev_m[m]:.1f}', ha='center', va='bottom',
                    fontsize=7.3, color=INK_2)
    axs[1].annotate('Zero-NN beats 12-net\nGS12f (+0.70 eval)', xy=(4.0, r_ev['ToyConveyor'] + 4.8),
                    xytext=(3.35, 102.5), fontsize=7.6, color=INK, fontweight='bold', ha='center',
                    arrowprops=dict(arrowstyle='->', color=INK, lw=0.9))
    axs[1].set_xticks(xm)
    axs[1].set_xticklabels([MACH_SHORT[m] for m in MACH], fontsize=8.5)
    axs[1].set_ylim(45, 117)
    axs[1].set_ylabel('Pooled Amean (%)')
    axs[1].set_title('Raw log-Mel OAS Mahalanobis (zero NN) vs 12-net GS12f', loc='left', fontsize=9.2, color=INK_2)
    axs[1].legend(loc='upper left', ncol=2, fontsize=7.5)
    axs[1].grid(axis='y')
    axs[1].set_axisbelow(True)

    fig.suptitle(
        'Diagnostic evidence: 8/8 fresh single seeds gain uniformly, and zero-NN raw Mel beats GS12f on eval ToyConveyor',
        x=0.01, y=1.01, ha='left', fontsize=10.1, fontweight='bold',
    )
    fig.tight_layout()
    save_fig(fig, 'fig4_single_seeds_and_raw_probe.png')


def main():
    style()
    fig1_axis_ablation()
    fig2_progression_cross_study()
    fig3_per_machine_diagnosis()
    fig4_seeds_and_raw_probe()


if __name__ == '__main__':
    main()
