#!/usr/bin/env python
"""Figures for memory-bank.

Run from the repo root:
    /home/f74134118/anaconda3/bin/python ablation/memory-bank/make_plots.py

Reads scores/ only (summary.csv, bootstrap.json). A figure whose inputs are
missing is skipped, not fatal. Palette follows plot-study/SKILL.md (3 colour
slots + achromatic baselines):
  fig1–fig4: patch arms = MFN blue, TFgram orange, ImageNet green (mel-only
             hollow diamond, dark-ink labelled); R0/K′/S1′ are achromatic.
  fig5:      dev = blue, eval = orange (max = filled circle + 95% bootstrap CI
             where available, top10 = hollow diamond).
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
GREEN = '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
RELU_CKPTS = [f'SCLTFSTgramMFN_tfl_relu_max_s{s}' for s in (2024, 2025, 2026, 2027)]
LIN_CKPTS = [f'SCLTFSTgramMFN_tfl_linear_avg_s{s}' for s in (2024, 2025, 2026, 2027)]
CKPTS = RELU_CKPTS + LIN_CKPTS

# arm -> (label, colour, marker filled?)
ARMS = {
    'mfn': ('patch: MFN', BLUE, True),
    'tfgram': ('patch: TFgram', ORANGE, True),
    'imagenet': ('patch: ImageNet on input stack', GREEN, True),
    'imagenet_mel': ('patch: ImageNet on mel', GREEN, False),
}
ARM_SHORT = {
    'mfn': 'MFN (A1)',
    'tfgram': 'TFgram (A2)',
    'imagenet': 'ImageNet stack (A3)',
    'imagenet_mel': 'ImageNet mel (A4)',
}
P2_THRESHOLD = 0.2   # pre-registered, dev, mean F_arm - S1'
P3_PUMP = 0.5        # pre-registered, pump
P6_BAND = (-0.1, 0.2)

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(v, decimals=2):
    return f'{v:+.{decimals}f}'.replace('-', '\u2212')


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


def header(fig, title, sub, y_title=0.985, y_sub=0.925):
    fig.text(0.01, y_title, title, ha='left', va='top', fontsize=11, color=INK)
    fig.text(0.01, y_sub, sub, ha='left', va='top', fontsize=8.5, color=INK_2)


def val(summ, system, ds, rule, col='AUC'):
    return float(summ[(system, ds, rule)][col])


def fig1_standalone(summ):
    rows = [('S0', 'R0 (paper)', INK_2, True),
            ('Kp', 'K′ clip kNN', MUTED, True)]
    rows += [(f'P_{a}', ARMS[a][0], ARMS[a][1], ARMS[a][2]) for a in ARMS]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    gaps = {}
    for ax, ds in zip(axes, ['dev', 'eval']):
        y = np.arange(len(rows))
        means = {}
        for i, (rule, lab, col, filled) in enumerate(rows):
            v = np.array([val(summ, c, ds, rule) for c in CKPTS])
            means[rule] = v.mean()
            seedfree = np.ptp(v) < 1e-9
            if seedfree:
                v = v[:1]
            off = np.linspace(-0.16, 0.16, len(v)) if len(v) > 1 else np.zeros(1)
            ax.scatter(v, i + off, s=30,
                       facecolor=col if filled else SURFACE, edgecolor=col, lw=1.4,
                       marker='o' if filled else 'D', zorder=3, alpha=0.9)
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.6, zorder=4)
            ax.annotate(f'mean {v.mean():.1f}' + ('\n(seed-free: one value)' if seedfree else ''),
                        (0.012, i), xycoords=('axes fraction', 'data'), ha='left', va='center',
                        fontsize=8, color=INK_2)
        best_p = max(means[f'P_{a}'] for a in ARMS)
        worst_p = min(means[f'P_{a}'] for a in ARMS)
        assert best_p < min(means['S0'], means['Kp']) - 10.0, f'{ds}: expected >10 pt gap'
        tf_relu = np.mean([val(summ, c, ds, 'P_tfgram') for c in RELU_CKPTS])
        tf_lin = np.mean([val(summ, c, ds, 'P_tfgram') for c in LIN_CKPTS])
        assert tf_relu - tf_lin > 10.0, f'{ds}: expected TFgram bimodality'
        gaps[ds] = (means['Kp'] - best_p, means['S0'] - best_p,
                    means['Kp'] - worst_p, means['S0'] - worst_p)
        ax.set_yticks(y, [r[1] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.6)
        ax.set_xlim(25, 100)
        ax.grid(axis='x')
        ax.set_xlabel('overall AUC (%)')
        ax.set_title(ds, loc='left', fontsize=9.5, color=INK)
    lo = min(min(g) for g in gaps.values())
    hi = max(max(g) for g in gaps.values())
    header(fig, f'Patch scores sit {lo:.0f}\u2013{hi:.0f} AUC points below the clip-level scores as standalone detectors',
           'Dots: one per checkpoint (8); black tick: mean. Range = gap from the R0 / K\u2032 means to the best '
           'and worst patch-arm mean, dev and eval.\nTFgram patches are bimodal: ~50 (chance) on the linear_avg '
           'checkpoints, ~66 on relu_max.')
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    save(fig, 'fig1_standalone.png')
    print('fig1 gaps (K\'-best, R0-best, K\'-worst, R0-worst):', gaps)


def fig2_fusion_delta(summ, boot):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True)
    arms = list(ARMS)
    n_pos = 0
    for ax, ds in zip(axes, ['dev', 'eval']):
        ax.axvline(0, color=MUTED, lw=0.9, zorder=1)
        if ds == 'dev':
            ax.axvline(P2_THRESHOLD, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
            ax.annotate(f'P2: +{P2_THRESHOLD}\n(pre-registered)', (P2_THRESHOLD, -0.45), xytext=(4, 0),
                        textcoords='offset points', fontsize=7.5, color=INK, va='top')
        for i, a in enumerate(arms):
            lab, col, filled = ARMS[a]
            d = np.array([val(summ, c, ds, f'F_{a}') - val(summ, c, ds, 'S1p') for c in CKPTS])
            n_pos += int((d > 0).sum())
            ax.scatter(d, i - 0.12 + np.linspace(-0.1, 0.1, len(d)), s=26,
                       facecolor=col if filled else SURFACE, edgecolor=col, lw=1.3,
                       marker='o' if filled else 'D', alpha=0.85, zorder=3)
            m, lo, hi = boot[ds][f'F_{a}_minus_S1p_AUC']
            assert hi < 0.0, f'{ds} F_{a}: expected upper 95% CI < 0, got {hi}'
            ax.plot([lo, hi], [i + 0.25] * 2, color=INK, lw=1.8, solid_capstyle='butt', zorder=4)
            ax.scatter([m], [i + 0.25], s=34, color=INK, zorder=5)
            ax.annotate(f'{fmt_signed(m)}  [{fmt_signed(lo)}, {fmt_signed(hi)}]', (lo, i + 0.25), xytext=(-6, 0),
                        textcoords='offset points', ha='right', va='center', fontsize=7.5, color=INK)
        ax.set_yticks(range(len(arms)), [ARMS[a][0] for a in arms])
        ax.set_ylim(len(arms) - 0.4, -0.75)
        ax.set_xlim(-2.3, 0.75)
        ax.grid(axis='x')
        ax.set_xlabel('fusion R0+patch \u2212 S1\u2032, overall AUC (points)')
        ax.set_title(ds, loc='left', fontsize=9.5, color=INK)
    assert n_pos == 0, f'expected 0 positive checkpoint deltas, got {n_pos}'
    header(fig, 'Every fused patch arm is below S1\u2032 on both dev and eval; none comes near the '
           f'+{P2_THRESHOLD} bar',
           'Coloured dots: one per checkpoint (8). Black: bootstrap mean and 95% CI over test clips of the pooled '
           'difference (test-set sampling only).\n'
           f'Checkpoint-level differences above 0: {n_pos} of 64 (4 arms \u00d7 8 checkpoints \u00d7 dev/eval).')
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    save(fig, 'fig2_fusion_delta.png')


def fig3_per_machine(summ):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True, sharex=True)
    y = np.arange(len(MACH))
    for ax, ds in zip(axes, ['dev', 'eval']):
        ax.axvline(0, color=MUTED, lw=0.9, zorder=1)
        D = np.array([[val(summ, c, ds, 'F_mfn', m) - val(summ, c, ds, 'S1p', m) for m in MACH]
                      for c in CKPTS])
        mean = D.mean(0)
        ax.barh(y, mean, height=0.5, color=BLUE, alpha=0.9, zorder=2)
        for j in range(len(MACH)):
            ax.scatter(D[:, j], np.full(len(CKPTS), y[j]) + np.linspace(-0.18, 0.18, len(CKPTS)), s=9,
                       color=INK_2, alpha=0.5, lw=0, zorder=3)
            ax.annotate(fmt_signed(mean[j]), (0.012, y[j]), xycoords=('axes fraction', 'data'),
                        ha='left', va='center', fontsize=8.5, color=INK)
        pj = MACH.index('pump')
        ax.plot([P3_PUMP] * 2, [pj - 0.4, pj + 0.4], color=INK, lw=1.4, ls=(0, (3, 2)), zorder=4)
        ax.annotate(f'P3: +{P3_PUMP}\n(pump)', (P3_PUMP, pj), xytext=(5, 0), textcoords='offset points',
                    va='center', fontsize=7.5, color=INK)
        ax.set_yticks(y, MACH)
        ax.set_ylim(len(MACH) - 0.5, -0.6)
        ax.set_xlim(-4.2, 1.4)
        ax.grid(axis='x')
        ax.set_xlabel('F_mfn \u2212 S1\u2032, machine AUC (points)')
        ax.set_title(ds, loc='left', fontsize=9.5, color=INK)
    d_pump = {ds: float(np.mean([val(summ, c, ds, 'F_mfn', 'pump') - val(summ, c, ds, 'S1p', 'pump') for c in CKPTS]))
              for ds in ('dev', 'eval')}
    dev_means = [float(np.mean([val(summ, c, 'dev', 'F_mfn', m) - val(summ, c, 'dev', 'S1p', m) for c in CKPTS]))
                 for m in MACH]
    tc = dev_means[MACH.index('ToyConveyor')]
    assert d_pump['dev'] < 0 and d_pump['eval'] < 0, f'expected negative pump deltas, got {d_pump}'
    assert tc == min(dev_means), 'expected ToyConveyor to take the biggest dev hit'
    header(fig, f'MFN patch fusion never reaches the +{P3_PUMP} pump bar (dev {fmt_signed(d_pump["dev"])}, '
           f'eval {fmt_signed(d_pump["eval"])}); on dev ToyConveyor takes the biggest hit ({fmt_signed(tc)})',
           'Bars: mean over the 8 checkpoints (value at left). Grey dots: individual checkpoints. '
           'Dashed tick: the pre-registered P3 pump threshold.')
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save(fig, 'fig3_per_machine.png')


def fig4_standalone_per_machine(summ):
    # (label, rule, ckpts, colour, marker, filled, y_offset)
    series = [
        ('R0 (paper)', 'S0', CKPTS, INK, 's', True, -0.28),
        ('K\u2032 clip kNN', 'Kp', CKPTS, INK_2, 's', False, -0.19),
        ('P_mfn (A1)', 'P_mfn', CKPTS, BLUE, 'o', True, -0.04),
        ('P_tfgram \u00b7 relu_max (A2)', 'P_tfgram', RELU_CKPTS, ORANGE, 'o', True, +0.06),
        ('P_tfgram \u00b7 linear_avg (A2)', 'P_tfgram', LIN_CKPTS, ORANGE, 'o', False, +0.15),
        ('P_imagenet stack (A3)', 'P_imagenet', CKPTS, GREEN, 'o', True, +0.24),
        ('P_imagenet mel (A4)', 'P_imagenet_mel', CKPTS, GREEN, 'D', False, +0.33),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.5), sharey=True, sharex=True)
    y = np.arange(len(MACH))
    all_gaps = []
    tf_eval_valve = None
    tf_slider_splits = {}

    for ax, ds in zip(axes, ['dev', 'eval']):
        for j in range(len(MACH)):
            if j % 2 == 1:
                ax.axhspan(j - 0.44, j + 0.44, color=BAND, alpha=0.55, zorder=0)
        ax.axvline(50, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.annotate('50% chance', (50, -0.50), ha='center', va='bottom', fontsize=7.5, color=MUTED)
        ax.annotate('best patch\n\u2212 clip', (108.0, -0.50), ha='center', va='bottom',
                    fontsize=7.3, color=INK_2, linespacing=1.15)

        means_by_key = {}
        for lab, rule, ckpts, col, mk, filled, off in series:
            key = (lab, rule)
            means_by_key[key] = []
            for j, m in enumerate(MACH):
                vals = np.array([val(summ, c, ds, rule, m) for c in ckpts])
                mu = float(vals.mean())
                means_by_key[key].append(mu)
                if np.ptp(vals) > 1e-9:
                    ax.plot([vals.min(), vals.max()], [j + off, j + off],
                            color=col, lw=1.3, alpha=0.45, solid_capstyle='butt', zorder=2)
                ax.scatter([mu], [j + off], s=36,
                           facecolor=col if filled else SURFACE, edgecolor=col, lw=1.35,
                           marker=mk, zorder=3)

        r0_m = means_by_key[('R0 (paper)', 'S0')]
        kp_m = means_by_key[('K\u2032 clip kNN', 'Kp')]
        patch_keys = [(lab, rule) for lab, rule, *_ in series[2:]]
        for j, m in enumerate(MACH):
            min_clip = min(r0_m[j], kp_m[j])
            best_patch = max(means_by_key[k][j] for k in patch_keys)
            gap = best_patch - min_clip
            assert gap < -3.0, f'{ds} {m}: expected patch < clip, got gap={gap:.2f}'
            all_gaps.append(-gap)
            ax.annotate(fmt_signed(gap, 1), (108.0, j), ha='center', va='center',
                        fontsize=8, color=INK)

        # Callout 1: TFgram relu_max vs linear_avg bimodal split on slider
        sj = MACH.index('slider')
        tf_r = means_by_key[('P_tfgram \u00b7 relu_max (A2)', 'P_tfgram')][sj]
        tf_l = means_by_key[('P_tfgram \u00b7 linear_avg (A2)', 'P_tfgram')][sj]
        split = tf_r - tf_l
        assert split > 35.0, f'{ds} slider: expected >35 pt TFgram split, got {split:.1f}'
        tf_slider_splits[ds] = split
        y_mid = sj + 0.105
        ax.plot([tf_l + 1.8, tf_r - 1.8], [y_mid, y_mid], color=ORANGE, lw=0.9, ls=':', zorder=2)
        x_lbl = 69.0 if ds == 'dev' else 65.5
        ax.annotate(f'TFgram split +{split:.1f}', (x_lbl, y_mid), ha='center', va='center',
                    fontsize=7.3, color=INK,
                    bbox=dict(facecolor=SURFACE, edgecolor='none', pad=1.2), zorder=4)

        # Callout 2: eval valve inversion (< chance) for P_tfgram relu_max
        if ds == 'eval':
            vj = MACH.index('valve')
            tf_eval_valve = means_by_key[('P_tfgram \u00b7 relu_max (A2)', 'P_tfgram')][vj]
            assert tf_eval_valve < 40.0, f'expected eval valve inversion <40%, got {tf_eval_valve:.2f}'
            ax.annotate(f'{tf_eval_valve:.1f}% (< chance)',
                        xy=(tf_eval_valve, vj + 0.01), xytext=(30.0, vj - 0.30),
                        ha='left', va='center', fontsize=7.5, color=INK,
                        arrowprops=dict(arrowstyle='->', color=INK_2, lw=0.8, shrinkA=1, shrinkB=3),
                        zorder=5)

        ax.set_yticks(y, MACH)
        ax.set_ylim(len(MACH) - 0.45, -0.62)
        ax.set_xlim(28, 114.5)
        ax.set_xticks([30, 40, 50, 60, 70, 80, 90, 100])
        ax.grid(axis='x')
        ax.set_xlabel('standalone machine AUC (%)')
        ax.set_title(ds, loc='left', fontsize=9.5, color=INK, pad=10)

    def _h(idx):
        if idx is None:
            return Line2D([], [], linestyle='None', label='')
        lab, _r, _c, col, mk, filled, _o = series[idx]
        return Line2D([0], [0], marker=mk, linestyle='None', markersize=6,
                      markerfacecolor=col if filled else SURFACE, markeredgecolor=col,
                      markeredgewidth=1.35, label=lab)

    # Column-major 2x4 grid: [R0/K'], [MFN], [TFgram relu/lin], [ImageNet stack/mel]
    handles = [_h(i) for i in (0, 1, 2, None, 3, 4, 5, 6)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.51, 0.895),
               ncol=4, fontsize=8, handletextpad=0.35, columnspacing=1.2, labelcolor=INK_2)
    lo_gap, hi_gap = min(all_gaps), max(all_gaps)
    header(fig,
           f'Patch banks trail clip scoring on every machine ({lo_gap:.0f}\u2013{hi_gap:.0f} pts); '
           f'TFgram splits by family and inverts on eval valve ({tf_eval_valve:.1f}%)',
           'Markers: checkpoint-family mean; thin bars: min\u2013max across checkpoints (4 per TFgram family, 8 otherwise; '
           'mel arm is seed-free). Right column: best patch minus lower of R0/K\u2032.',
           y_title=0.985, y_sub=0.935)
    fig.tight_layout(rect=[0, 0, 1, 0.815])
    save(fig, 'fig4_standalone_per_machine.png')


def fig5_sensitivity_top10_ensemble(summ, boot):
    arms = list(ARMS)
    y = np.arange(len(arms))
    # Sub-lane offsets: dev max, dev top10, eval max, eval top10
    lanes = [
        ('dev', False, BLUE, 'o', True, -0.27),
        ('dev', True, BLUE, 'D', False, -0.09),
        ('eval', False, ORANGE, 'o', True, +0.09),
        ('eval', True, ORANGE, 'D', False, +0.27),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.4), sharey=True, sharex=True)

    n_top10_pos = 0
    max_top10_gain = 0.0
    max_single_top10 = -999.0
    max_ens_delta = -999.0

    # Left panel: single-model fusion (max vs top10)
    ax_s = axes[0]
    for i in range(len(arms)):
        if i % 2 == 1:
            ax_s.axhspan(i - 0.44, i + 0.44, color=BAND, alpha=0.55, zorder=0)
    ax_s.axvline(0, color=MUTED, lw=0.9, zorder=1)
    ax_s.axvline(P2_THRESHOLD, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax_s.annotate(f'P2: +{P2_THRESHOLD}', (P2_THRESHOLD, -0.49), ha='center', va='bottom',
                  fontsize=7.5, color=INK)

    for i, a in enumerate(arms):
        for ds, is_t10, col, mk, filled, off in lanes:
            rule = f'F_{a}_top10' if is_t10 else f'F_{a}'
            diffs = np.array([val(summ, c, ds, rule) - val(summ, c, ds, 'S1p') for c in CKPTS])
            m = float(diffs.mean())
            if is_t10:
                n_top10_pos += int((diffs > 0).sum())
                m_base = float(np.mean([val(summ, c, ds, f'F_{a}') - val(summ, c, ds, 'S1p') for c in CKPTS]))
                max_top10_gain = max(max_top10_gain, m - m_base)
                max_single_top10 = max(max_single_top10, m)
                assert m < 0.0, f'{ds} {rule}: expected mean < 0, got {m}'
                ax_s.scatter([m], [i + off], s=32, facecolor=SURFACE, edgecolor=col, lw=1.35,
                             marker=mk, zorder=4)
                ax_s.annotate(fmt_signed(m), (m, i + off), xytext=(-6, 0),
                              textcoords='offset points', ha='right', va='center',
                              fontsize=7.3, color=INK_2)
            else:
                bm, lo, hi = boot[ds][f'F_{a}_minus_S1p_AUC']
                assert hi < 0.0, f'{ds} F_{a}: expected upper CI < 0'
                ax_s.plot([lo, hi], [i + off, i + off], color=col, lw=2.0,
                          solid_capstyle='butt', zorder=3)
                ax_s.scatter([bm], [i + off], s=36, facecolor=col, edgecolor=col, lw=1.2,
                             marker=mk, zorder=4)
                ax_s.annotate(f'{fmt_signed(bm)} [{fmt_signed(lo)}, {fmt_signed(hi)}]',
                              (lo, i + off), xytext=(-5, 0), textcoords='offset points',
                              ha='right', va='center', fontsize=7.3, color=INK)

    ax_s.set_yticks(y, [ARM_SHORT[a] for a in arms])
    ax_s.set_ylim(len(arms) - 0.45, -0.58)
    ax_s.set_xlim(-1.85, 0.34)
    ax_s.set_xticks([-1.2, -1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2])
    ax_s.grid(axis='x')
    ax_s.set_xlabel('F_arm \u2212 S1\u2032, overall AUC (points)')
    ax_s.set_title('single-model fusion (mean of 8 checkpoints)', loc='left', fontsize=9.5, color=INK, pad=12)

    # Right panel: relu4 ensemble (E_arm - E_S1p, max vs top10)
    ax_e = axes[1]
    for i in range(len(arms)):
        if i % 2 == 1:
            ax_e.axhspan(i - 0.44, i + 0.44, color=BAND, alpha=0.55, zorder=0)
    ax_e.axvspan(P6_BAND[0], P6_BAND[1], color=BAND, alpha=0.85, zorder=0)
    ax_e.axvline(P6_BAND[0], color=GRID, lw=0.8, ls=':', zorder=1)
    ax_e.axvline(P6_BAND[1], color=GRID, lw=0.8, ls=':', zorder=1)
    ax_e.axvline(0, color=MUTED, lw=0.9, zorder=1)
    ax_e.annotate(f'P6: [{fmt_signed(P6_BAND[0], 1)}, +{P6_BAND[1]:.1f}]',
                  (0.05, -0.49), ha='center', va='bottom', fontsize=7.5, color=INK_2)

    for i, a in enumerate(arms):
        for ds, is_t10, col, mk, filled, off in lanes:
            rule = f'E_{a}_top10' if is_t10 else f'E_{a}'
            d = val(summ, 'relu4', ds, rule) - val(summ, 'relu4', ds, 'E_S1p')
            max_ens_delta = max(max_ens_delta, d)
            assert d < 0.0, f'{ds} {rule}: expected ensemble delta < 0, got {d}'
            bkey = f'E_{a}_minus_E_S1p_AUC'
            if (not is_t10) and (bkey in boot[ds]):
                bm, lo, hi = boot[ds][bkey]
                ax_e.plot([lo, hi], [i + off, i + off], color=col, lw=2.0,
                          solid_capstyle='butt', zorder=3)
                ax_e.scatter([bm], [i + off], s=36, facecolor=col, edgecolor=col, lw=1.2,
                             marker=mk, zorder=4)
                ax_e.annotate(f'{fmt_signed(bm)} [{fmt_signed(lo)}, {fmt_signed(hi)}]',
                              (lo, i + off), xytext=(-5, 0), textcoords='offset points',
                              ha='right', va='center', fontsize=7.3, color=INK)
            else:
                ax_e.scatter([d], [i + off], s=34 if filled else 32,
                             facecolor=col if filled else SURFACE, edgecolor=col, lw=1.35,
                             marker=mk, zorder=4)
                ax_e.annotate(fmt_signed(d), (d, i + off), xytext=(-6, 0),
                              textcoords='offset points', ha='right', va='center',
                              fontsize=7.3, color=INK if filled else INK_2)

    ax_e.grid(axis='x')
    ax_e.set_xlabel('E_arm \u2212 E_S1\u2032, overall AUC (points)')
    ax_e.set_title('relu4 ensemble (4 relu_max checkpoints)', loc='left', fontsize=9.5, color=INK, pad=12)

    assert n_top10_pos == 0, f'expected 0 positive top10 checkpoint deltas, got {n_top10_pos}'
    assert max_single_top10 < 0 and max_ens_delta < 0

    handles = [
        Line2D([0], [0], color=BLUE, lw=2.0, marker='o', markersize=5.5,
               markerfacecolor=BLUE, markeredgecolor=BLUE, label='dev \u00b7 max'),
        Line2D([0], [0], linestyle='None', marker='D', markersize=5.5,
               markerfacecolor=SURFACE, markeredgecolor=BLUE, markeredgewidth=1.35, label='dev \u00b7 top10'),
        Line2D([0], [0], color=ORANGE, lw=2.0, marker='o', markersize=5.5,
               markerfacecolor=ORANGE, markeredgecolor=ORANGE, label='eval \u00b7 max'),
        Line2D([0], [0], linestyle='None', marker='D', markersize=5.5,
               markerfacecolor=SURFACE, markeredgecolor=ORANGE, markeredgewidth=1.35, label='eval \u00b7 top10'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.52, 0.895),
               ncol=4, fontsize=8, handletextpad=0.45, columnspacing=1.3, labelcolor=INK_2)
    header(fig,
           f'Neither top-10 pooling (gain \u2264 +{max_top10_gain:.2f}) nor relu4 ensembling rescues patch banks '
           f'(0/64 top10 ckpts > 0; all ensembles < 0)',
           'Horizontal bars: paired 95% test-clip bootstrap CIs (bootstrap.json; all single-model max arms and primary '
           'E_mfn). Unbarred points: exact deltas from summary.csv.',
           y_title=0.985, y_sub=0.935)
    fig.tight_layout(rect=[0, 0, 1, 0.835])
    save(fig, 'fig5_sensitivity_top10_ensemble.png')


def main():
    rows = read('summary.csv')
    boot = read('bootstrap.json')
    summ = {(r['system'], r['dataset'], r['rule']): r for r in rows} if rows else None
    if summ:
        fig1_standalone(summ)
    else:
        print('skip fig1: summary.csv missing')
    if summ and boot:
        fig2_fusion_delta(summ, boot)
    else:
        print('skip fig2: summary.csv or bootstrap.json missing')
    if summ:
        fig3_per_machine(summ)
    else:
        print('skip fig3: summary.csv missing')
    if summ:
        fig4_standalone_per_machine(summ)
    else:
        print('skip fig4: summary.csv missing')
    if summ and boot:
        fig5_sensitivity_top10_ensemble(summ, boot)
    else:
        print('skip fig5: summary.csv or bootstrap.json missing')


if __name__ == '__main__':
    main()
