#!/usr/bin/env python3
"""Generate comprehensive Stage A+B figures for phase3/frontend-v2.

Reads exclusively from committed scores/ files in phase3/frontend-v2/scores/.
Run with base conda Python:
    /home/f74134118/anaconda3/bin/python phase3/frontend-v2/make_plots.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
SCORES_DIR = STUDY_DIR / 'scores'
PLOTS_DIR = STUDY_DIR / 'plots'

# OS-SCL 3-slot visual standard (plot-study skill)
BG = '#fcfcfb'
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'

C_B1 = '#3a3a3a'       # achromatic incumbent (M1_slowema)
C_B1_LIGHT = '#8a8983'
C_F1 = '#2a78d6'       # Slot 1: Blue (F1_stgram, 0.35x FLOPs)
C_F2 = '#1baf7a'       # Slot 3: Aqua (F2_multires, 0.36x FLOPs — dark-ink direct labels)
C_F3 = '#eb6834'       # Slot 2: Orange (F3_logspec, 0.39x FLOPs)

MACHINES = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'figure.facecolor': BG,
    'axes.facecolor': BG,
    'savefig.facecolor': BG,
    'axes.edgecolor': '#bdbcb8',
    'axes.linewidth': 0.8,
    'axes.labelcolor': INK2,
    'xtick.color': INK2,
    'ytick.color': INK2,
    'text.color': INK,
    'grid.color': GRID,
    'grid.linewidth': 0.75,
    'legend.frameon': False,
})


def fmt_delta(v: float, digits: int = 2) -> str:
    sign = '+' if v > 0 else ('\u2212' if v < 0 else '')
    return f'{sign}{abs(v):.{digits}f}'


def style_ax(ax, grid_axis: str = 'y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle='-', zorder=0)
    ax.set_axisbelow(True)


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fig1_dev_vs_eval_reversal():
    dev_p = SCORES_DIR / 'dev_arms.csv'
    ev_p = SCORES_DIR / 'eval_arms.csv'
    boot_p = SCORES_DIR / 'bootstrap.json'
    dec_p = SCORES_DIR / 'decisions.json'
    if not all(p.exists() for p in (dev_p, ev_p, boot_p, dec_p)):
        print('skip fig1_dev_vs_eval_reversal (missing files)')
        return

    dev_map = {(r['arm'], r['metric']): float(r['Amean']) for r in load_csv(dev_p)}
    ev_map = {(r['arm'], r['metric']): float(r['Amean']) for r in load_csv(ev_p)}
    boot = json.load(open(boot_p, encoding='utf-8'))['pairs']
    dec = json.load(open(dec_p, encoding='utf-8'))

    # Verify claims from data
    assert dec['D1_single']['acc_pass'] is False and dec['D2_mix6']['pass_'] is False
    assert ev_map[('F1_stgram', 'COMB_single')] > ev_map[('B1', 'COMB_single')]
    assert dev_map[('F3_logspec', 'MIX6_COMB')] > 97.10 and ev_map[('F3_logspec', 'MIX6_COMB')] < 96.05

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={'width_ratios': [1.35, 1.0]})

    # --- Panel A: Dev (hollow diamond) vs Eval (solid bar) across arms ---
    metrics = ['COMB_single', 'COMB_ens3', 'MIX6_COMB']
    mlabs = ['COMB_single\n(1 net)', 'COMB_ens3\n(3 nets)', 'MIX6_COMB\n(3 B1 + 3 arm)*']
    arms = [
        ('B1', 'B1 M1_slowema (1.00\u00d7)', C_B1),
        ('F1_stgram', 'F1_stgram (0.35\u00d7)', C_F1),
        ('F2_multires', 'F2_multires (0.36\u00d7)', C_F2),
        ('F3_logspec', 'F3_logspec (0.39\u00d7)', C_F3),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (arm, lbl, col), off in zip(arms, offs):
        ev_v = [ev_map[(arm, m)] for m in metrics]
        dv_v = [dev_map[(arm, m)] for m in metrics]
        bars = ax1.bar(x + off, ev_v, width=w * 0.90, color=col,
                       alpha=0.88 if arm != 'B1' else 0.76, label=lbl, zorder=3)
        ax1.scatter(x + off, dv_v, s=28, facecolors=BG, edgecolors=INK,
                    marker='D', linewidths=0.9, zorder=5,
                    label='Dev Amean (hollow \u25c7)' if arm == 'B1' else None)
        for idx, (b, v) in enumerate(zip(bars, ev_v)):
            if (idx == 0 and arm in ('B1', 'F1_stgram', 'F3_logspec')) or (idx == 2 and arm in ('B1', 'F1_stgram', 'F3_logspec')):
                y_txt = v - 0.18 if (idx == 2 and arm == 'F3_logspec') else max(v, dv_v[idx]) + 0.08
                ax1.text(b.get_x() + b.get_width() / 2, y_txt, f'{v:.2f}',
                         ha='center', va='bottom' if y_txt > v else 'top',
                         fontsize=7.3, color=INK, fontweight='bold' if arm in ('F1_stgram', 'F3_logspec') else 'normal',
                         bbox=dict(fc=BG, ec='none', pad=0.4) if y_txt > v else None)

    # Annotate F3 MIX6 dev->eval reversal
    ax1.annotate('F3 dev 97.17 \u2192 eval 96.00\n(\u22121.17 reversal!)',
                 xy=(2 + 1.5 * w, dev_map[('F3_logspec', 'MIX6_COMB')]),
                 xytext=(1.15, 97.42),
                 arrowprops=dict(arrowstyle='->', color=C_F3, lw=1.1, connectionstyle='arc3,rad=-0.12'),
                 fontsize=7.6, fontweight='bold', color=INK,
                 bbox=dict(boxstyle='round,pad=0.26', fc='#fdf1eb', ec=C_F3, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(mlabs, fontsize=8.6)
    ax1.set_ylim(93.3, 97.95)
    ax1.set_ylabel('Amean (%) \u2014 bars = eval, \u25c7 = dev')
    ax1.set_title('A. Dev vs. Eval: F1 holds at 0.35\u00d7 FLOPs; F3 reverses', fontsize=9.8, fontweight='bold', loc='left', pad=8)
    style_ax(ax1, 'y')
    ax1.legend(loc='upper left', ncol=2, fontsize=7.4, columnspacing=0.8)

    # --- Panel B: Forest plot of Eval paired deltas vs B1 (95% bootstrap CI) ---
    rows = [
        ('F1 COMB_single (D1 pick)', 'F1_stgram_COMB_single-B1_COMB_single', C_F1, True),
        ('F2 COMB_single', 'F2_multires_COMB_single-B1_COMB_single', C_F2, False),
        ('F1 MIX6_COMB (exploratory)', 'F1_stgram_MIX6_COMB-B1_COMB_ens3', C_F1, False),
        ('F2 MIX6_COMB (exploratory)', 'F2_multires_MIX6_COMB-B1_COMB_ens3', C_F2, False),
        ('F3 MIX6_COMB (D2 pick)', 'F3_logspec_MIX6_COMB-B1_COMB_ens3', C_F3, True),
        ('F1 VS_mix6_full (ext, desc.)', 'F1_stgram_EXT_VS_mix6_full-B1_EXT_VS_mix6_full', C_F1, False),
        ('F3 VS_mix6_full (D3 pick)', 'F3_logspec_EXT_VS_mix6_full-B1_EXT_VS_mix6_full', C_F3, True),
    ]
    ys = np.arange(len(rows))
    ax2.axvline(0.0, color=INK, lw=0.9, zorder=2)
    ax2.axvline(-0.15, color=MUTED, linestyle=':', lw=0.9, zorder=2)
    ax2.text(-0.18, 2.5, 'D1_eff CI gate\n(\u22120.15)', ha='right', va='center', fontsize=7.1, color=INK2, style='italic')

    for i, (lbl, key, col, is_pick) in enumerate(rows):
        pt, lo, hi = boot[key]['Amean']
        ax2.errorbar([pt], [i], xerr=[[pt - lo], [hi - pt]], fmt='D' if is_pick else 'o',
                     color=col, markeredgecolor=INK, markeredgewidth=0.6, markersize=6.5 if is_pick else 5.5,
                     ecolor=col, elinewidth=1.5, capsize=3, zorder=4)
        txt = f'{fmt_delta(pt)} [{fmt_delta(lo)}, {fmt_delta(hi)}]'
        if hi < 0.0:
            ax2.text(hi + 0.03, i, txt, ha='left', va='center', fontsize=7.2, color=INK,
                     fontweight='bold' if is_pick else 'normal')
        else:
            ax2.text(hi + 0.03, i, txt, ha='left', va='center', fontsize=7.2, color=INK,
                     fontweight='bold' if is_pick else 'normal')

    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.82, 0.85)
    ax2.set_xlabel('Eval pooled Amean \u0394 vs B1 (pts, 95% CI)')
    ax2.set_title('B. Paired eval deltas (D1 & D2 FAIL; F1 MIX6 +0.22)', fontsize=9.8, fontweight='bold', loc='left', pad=8)
    style_ax(ax2, 'x')

    fig.suptitle(
        'Strict Stage B gates FAIL (F1 +0.06 [\u22120.16, +0.26] @ 0.35\u00d7 FLOPs; F3 MIX6 reverses \u22120.44); exploratory F1 MIX6 hits 96.65 (+0.22)',
        fontsize=10.4, fontweight='bold', y=1.02, color=INK
    )
    fig.text(0.5, -0.02,
             '*For B1, MIX6_COMB shows its 3-net COMB_ens3 incumbent (96.50 dev / 96.44 eval). Diamonds (\u25c6) in Panel B mark pre-registered Stage A picks.',
             ha='center', fontsize=7.8, color=INK2)
    fig.tight_layout()
    out = PLOTS_DIR / 'fig1_dev_vs_eval_reversal.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def fig2_per_machine_mechanism():
    boot_p = SCORES_DIR / 'bootstrap.json'
    dev_m = SCORES_DIR / 'dev_machines.csv'
    ev_m = SCORES_DIR / 'eval_machines.csv'
    if not all(p.exists() for p in (boot_p, dev_m, ev_m)):
        print('skip fig2_per_machine_mechanism (missing files)')
        return

    boot = json.load(open(boot_p, encoding='utf-8'))['pairs']
    dmap = {(r['arm'], r['metric'], r['machine']): float(r['Amean']) for r in load_csv(dev_m)}
    emap = {(r['arm'], r['metric'], r['machine']): float(r['Amean']) for r in load_csv(ev_m)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={'width_ratios': [1.2, 1.1]})

    # --- Panel A: Eval per-machine COMB_single delta vs B1 (F1, F2, F3) ---
    y = np.arange(len(MACHINES))
    h = 0.25
    # F3 valve is -10.73; clip axis at -2.2 and annotate exact value cleanly so other 5 machines stay readable!
    series = [
        ('F1_stgram_COMB_single-B1_COMB_single', 'F1_stgram (Mel+T, 0.35\u00d7)', C_F1, -h),
        ('F2_multires_COMB_single-B1_COMB_single', 'F2_multires (+Mel512, 0.36\u00d7)', C_F2, 0.0),
        ('F3_logspec_COMB_single-B1_COMB_single', 'F3_logspec (+log|FFT|, 0.39\u00d7)', C_F3, h),
    ]
    CLIP_LO = -2.25
    for key, lbl, col, off in series:
        pm = boot[key]['per_machine']
        pts = [pm[m][0] for m in MACHINES]
        pts_clip = [max(v, CLIP_LO) for v in pts]
        lo = [max(0.0, pts_clip[i] - max(pm[m][1], CLIP_LO)) for i, m in enumerate(MACHINES)]
        hi = [max(0.0, pm[m][2] - pts_clip[i]) if pts[i] > CLIP_LO else 0.0 for i, m in enumerate(MACHINES)]
        ax1.barh(y + off, pts_clip, height=h * 0.88, color=col, alpha=0.88, label=lbl, zorder=3)
        for i, m in enumerate(MACHINES):
            if pts[i] > CLIP_LO:
                ax1.errorbar([pts[i]], [i + off], xerr=[[pts[i] - max(pm[m][1], CLIP_LO)], [pm[m][2] - pts[i]]],
                             fmt='none', ecolor=INK, elinewidth=0.85, capsize=2.0, zorder=4)
            else:
                ax1.text(CLIP_LO + 0.06, i + off, f'\u2190 {fmt_delta(pts[i])} (off-scale!)',
                         ha='left', va='center', fontsize=7.4, color=BG, fontweight='bold', zorder=5)

    # Highlight key statistically significant machine mechanisms
    f1_pmp = boot['F1_stgram_COMB_single-B1_COMB_single']['per_machine']['pump']
    f2_tc = boot['F2_multires_COMB_single-B1_COMB_single']['per_machine']['ToyCar']
    ax1.text(f1_pmp[2] + 0.06, 1 - h, f'+{f1_pmp[0]:.2f}', va='center', ha='left', fontsize=7.4, color=INK, fontweight='bold')
    ax1.text(f2_tc[2] + 0.06, 3, f'+{f2_tc[0]:.2f}', va='center', ha='left', fontsize=7.4, color=INK, fontweight='bold')

    ax1.axvline(0.0, color=INK, lw=0.9, zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(MACHINES, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(CLIP_LO, 1.85)
    ax1.set_xlabel('Eval COMB_single \u0394 vs B1 (pts, 95% CI)')
    ax1.set_title('A. Single-net physics: F1 +pump/fan, F2 +ToyCar, F3 \u221210.7 valve', fontsize=9.6, fontweight='bold', loc='left', pad=8)
    style_ax(ax1, 'x')
    ax1.legend(loc='upper left', fontsize=7.4)

    # --- Panel B: MIX6_COMB dev vs eval per-machine (F1 vs F3) ---
    h2 = 0.20
    f3_dev = [dmap[('F3_logspec', 'MIX6_COMB', m)] - dmap[('B1', 'COMB_ens3', m)] for m in MACHINES]
    f3_ev = [emap[('F3_logspec', 'MIX6_COMB', m)] - emap[('B1', 'COMB_ens3', m)] for m in MACHINES]
    f1_ev = [emap[('F1_stgram', 'MIX6_COMB', m)] - emap[('B1', 'COMB_ens3', m)] for m in MACHINES]

    ax2.barh(y - h2, f3_dev, height=h2 * 0.9, color=C_F3, alpha=0.38, hatch='///', edgecolor=C_F3, lw=0.7,
             label='F3 MIX6_COMB (dev \u0394, +0.67)', zorder=3)
    ax2.barh(y,      f3_ev,  height=h2 * 0.9, color=C_F3, alpha=0.90,
             label='F3 MIX6_COMB (eval \u0394, \u22120.44)', zorder=3)
    ax2.barh(y + h2, f1_ev,  height=h2 * 0.9, color=C_F1, alpha=0.90,
             label='F1 MIX6_COMB (eval \u0394, +0.22, 6/6 up)', zorder=3)

    for i in range(len(MACHINES)):
        if i == 5:  # valve
            ax2.text(f3_ev[i] - 0.08, i, fmt_delta(f3_ev[i]), ha='right', va='center', fontsize=7.5, color=INK, fontweight='bold')
            ax2.text(f1_ev[i] + 0.08, i + h2, fmt_delta(f1_ev[i]), ha='left', va='center', fontsize=7.5, color=INK, fontweight='bold')
        elif i in (1, 4):  # pump, ToyConveyor
            ax2.text(f3_dev[i] + 0.08, i - h2, fmt_delta(f3_dev[i]), ha='left', va='center', fontsize=7.2, color=INK2)
            ax2.text(f1_ev[i] + 0.08, i + h2, fmt_delta(f1_ev[i]), ha='left', va='center', fontsize=7.3, color=INK, fontweight='bold')

    ax2.axvline(0.0, color=INK, lw=0.9, zorder=4)
    ax2.set_yticks(y)
    ax2.set_yticklabels(MACHINES, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(-4.65, 2.45)
    ax2.set_xlabel('MIX6_COMB \u0394 vs B1 COMB_ens3 (pts)')
    ax2.set_title('B. Why F3 reversed: eval valve \u22123.93 vs F1 6/6 positive', fontsize=9.6, fontweight='bold', loc='left', pad=8)
    style_ax(ax2, 'x')
    ax2.legend(loc='upper left', fontsize=7.4)

    fig.suptitle(
        'Acoustic mechanism: whole-clip log|FFT| (F3) boosts fan/pump but destroys impulsive eval valve; dropping TFgram (F1) lifts 6/6 types in MIX6',
        fontsize=10.2, fontweight='bold', y=1.02, color=INK
    )
    fig.tight_layout()
    out = PLOTS_DIR / 'fig2_per_machine_mechanism.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def fig3_compute_efficiency_frontier():
    ev_p = SCORES_DIR / 'eval_arms.csv'
    if not ev_p.exists():
        print('skip fig3_compute_efficiency_frontier (missing eval_arms.csv)')
        return

    ev_map = {(r['arm'], r['metric']): float(r['Amean']) for r in load_csv(ev_p)}

    # Exact CUDA GFLOPs/clip (3x TTA for COMB; shift-0 for FS_LDN; 99.00 per BEATs)
    # B1 = 4.503, F1 = 1.571, F2 = 1.624, F3 = 1.743
    pts = [
        # (label, gflops, eval_amean, color, marker, bold, dx, dy, ha)
        ('F1 COMB_single (1n)', 1.571 * 3, ev_map[('F1_stgram', 'COMB_single')], C_F1, 'D', True, 10, 4, 'left'),
        ('F1 FS_LDN3 (3n)', 1.571 * 3, ev_map[('F1_stgram', 'FS_LDN3')], C_F1, 's', True, 10, 10, 'left'),
        ('F2 COMB_single (1n)', 1.624 * 3, ev_map[('F2_multires', 'COMB_single')], C_F2, 'o', False, 8, -11, 'left'),
        ('B1 COMB_single (1n)', 4.503 * 3, ev_map[('B1', 'COMB_single')], C_B1, 'o', False, 8, -9, 'left'),
        ('B1 FS_LDN3 (3n)', 4.503 * 3, ev_map[('B1', 'FS_LDN3')], C_B1, '^', False, 8, -2, 'left'),
        ('F1 COMB_ens3 (3n)', 1.571 * 9, ev_map[('F1_stgram', 'COMB_ens3')], C_F1, 'D', True, 9, 10, 'left'),
        ('F1 MIX6_FS_LDN (6n)', 4.503 * 3 + 1.571 * 3, ev_map[('F1_stgram', 'MIX6_FS_LDN')], C_F1, 's', False, 8, -9, 'left'),
        ('B1 COMB_ens3 (3n)', 4.503 * 9, ev_map[('B1', 'COMB_ens3')], C_B1, 'o', False, 0, -13, 'center'),
        ('F1 MIX6_COMB (6n, expl.)', 4.503 * 9 + 1.571 * 9, ev_map[('F1_stgram', 'MIX6_COMB')], C_F1, 'D', True, -8, 12, 'right'),
        ('F3 MIX6_COMB (D2 fail)', 4.503 * 9 + 1.743 * 9, ev_map[('F3_logspec', 'MIX6_COMB')], C_F3, 'x', False, 0, -13, 'center'),
        ('F1 W15_2net (2n)', 1.571 * 3 + 99.0, ev_map[('F1_stgram', 'EXT_W15_2net')], C_F1, 'o', False, -8, -8, 'right'),
        ('F1 VS_lite3 (4n, 1B)', 1.571 * 3 + 99.0, ev_map[('F1_stgram', 'EXT_VS_lite3')], C_F1, 's', True, -8, 11, 'right'),
        ('B1 VS_lite3 (4n, 1B)', 4.503 * 3 + 99.0, ev_map[('B1', 'EXT_VS_lite3')], C_B1, '^', False, 9, -8, 'left'),
        ('B1 VS_full3 (6n, 3B)', 4.503 * 3 + 297.0, ev_map[('B1', 'EXT_VS_full3')], C_B1, '^', False, -8, -11, 'right'),
        ('F1 VS_mix6_full (9n, expl.)', 4.503 * 3 + 1.571 * 3 + 297.0, ev_map[('F1_stgram', 'EXT_VS_mix6_full')], C_F1, 's', True, -8, 10, 'right'),
    ]

    fig, ax = plt.subplots(figsize=(11.2, 5.2))

    # Horizontal arrows showing 2.87x FLOP savings at parity (B1 -> F1)
    for m, fl_b, fl_f in [
        ('COMB_single', 4.503 * 3, 1.571 * 3),
        ('COMB_ens3', 4.503 * 9, 1.571 * 9),
    ]:
        ax.annotate('', xy=(fl_f, ev_map[('F1_stgram', m)]), xytext=(fl_b, ev_map[('B1', m)]),
                    arrowprops=dict(arrowstyle='->', color=C_F1, lw=1.5, linestyle='--', shrinkA=6, shrinkB=6), zorder=3)

    ax.text(8.0, 96.48, '2.87\u00d7 fewer FLOPs\nat parity', ha='center', va='bottom',
            fontsize=7.8, color=C_F1, fontweight='bold')

    for lbl, fl, val, col, mk, bold, dx, dy, ha in pts:
        sz = 78 if bold else 46
        kw = dict(s=sz, color=col, marker=mk, lw=1.4 if mk == 'x' else (0.8 if bold else 0.6), zorder=5)
        if mk != 'x':
            kw['edgecolor'] = INK
        ax.scatter([fl], [val], **kw)
        ax.annotate(f'{lbl}: {val:.2f}', xy=(fl, val), xytext=(dx, dy), textcoords='offset points',
                    fontsize=7.5 if bold else 7.1, color=INK if bold else INK2,
                    fontweight='bold' if bold else 'normal', ha=ha, va='center')

    ax.axhline(96.2, color=MUTED, linestyle='--', lw=0.9, zorder=1)
    ax.text(390, 96.23, 'Published AdaBEAM (BEATs, 96.2 per-ID)', ha='right', fontsize=7.4, color=INK2, style='italic')
    ax.axhline(97.0, color='#d8c8be', linestyle=':', lw=0.9, zorder=1)
    ax.text(4.2, 97.03, '97.0 eval milestone', ha='left', fontsize=7.4, color='#8c4a27', style='italic')

    # Legend proxies
    ax.scatter([], [], s=50, color=C_B1, marker='o', label='Incumbent B1 (M1_slowema, fussion=1, 4.50 GFLOPs/net)')
    ax.scatter([], [], s=75, color=C_F1, edgecolor=INK, marker='D', label='F1_stgram (no TFgram, 1.57 GFLOPs/net = 0.35\u00d7 B1)')
    ax.scatter([], [], s=50, color=C_F2, edgecolor=INK, marker='o', label='F2_multires (+Mel512, 1.62 GFLOPs/net)')
    ax.scatter([], [], s=50, color=C_F3, marker='x', label='F3_logspec (+log|FFT|, 1.74 GFLOPs/net)')

    ax.set_xscale('log')
    ax.set_xlim(3.8, 430)
    ax.set_xticks([4.7, 13.5, 40.5, 55, 104, 315])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    ax.set_ylim(95.55, 97.50)
    ax.set_xlabel('Forward compute (GFLOPs / 10 s clip, log scale)')
    ax.set_ylabel('Clean Eval pooled Amean (%)')
    ax.set_title(
        f'Compute frontier: dropping TFgram (F1) matches B1 at 0.35\u00d7 FLOPs; exploratory F1 MIX6 hits {ev_map[("F1_stgram", "MIX6_COMB")]:.2f} (55 GF) / {ev_map[("F1_stgram", "EXT_VS_mix6_full")]:.2f} (+BEATs)',
        fontsize=9.9, fontweight='bold', loc='left', pad=10, color=INK
    )
    style_ax(ax, 'both')
    ax.legend(loc='lower right', fontsize=7.6)

    fig.tight_layout()
    out = PLOTS_DIR / 'fig3_compute_efficiency_frontier.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig1_dev_vs_eval_reversal()
    fig2_per_machine_mechanism()
    fig3_compute_efficiency_frontier()


if __name__ == '__main__':
    main()
