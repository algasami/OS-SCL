#!/usr/bin/env python
"""Figures for the gram-branch-redundancy ablation.

Run from the repo root:
    /home/f74134118/anaconda3/bin/python ablation/gram-branch-redundancy/make_plots.py

Reads committed scores/ files (local plus cross-study anchors in ../seed-sweep/scores/
and ../no-logmel/scores/ via scores_path) and writes PNGs to
ablation/gram-branch-redundancy/plots/. Missing optional inputs are skipped gracefully.
"""
import csv
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from scores_path import scores_csv, scores_dir  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
SEED_SWEEP_SUMMARY = os.path.join(HERE, '..', 'seed-sweep', 'scores', 'summary.csv')
NL_F2_MODELS = [f'SCLTFSTgramMFN_nl_f2_s{s}' for s in (2040, 2041, 2042, 2043)]
os.makedirs(PLOTS, exist_ok=True)

# ---------------------------------------------------------------- palette ---
# Validated 3-slot categorical palette + achromatic baselines (plot-study/SKILL.md).
# Aqua (#1baf7a) sits below 3:1 contrast on #fcfcfb, so every aqua mark carries
# dark-ink direct labels.
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
ARM_COLOR = {'f1': BLUE, 'f3': ORANGE, 'f4': AQUA}
NEUTRAL = '#c9c8c2'

BLUE_RAMP = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7',
             '#3987e5', '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b']
SEQ = LinearSegmentedColormap.from_list('blue_seq', BLUE_RAMP)
MUTED_RAMP = ['#f3f2ee', '#e6e5e0', '#d4d3cd', '#bebdb6', '#a4a39c', '#888780', '#6d6c66']
SEQ_MUTED = LinearSegmentedColormap.from_list('muted_seq', MUTED_RAMP)

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})

ARMS = [('f1', 'SCLTFSTgramMFN_test', 'f1  mel+Tgram+TFgram'),
        ('f3', 'SCLTFSTgramMFN_f3_mel_tfgram', 'f3  mel+TFgram'),
        ('f4', 'SCLTFSTgramMFN_f4_mel_tgram', 'f4  mel+Tgram')]
MACHINES = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
BRANCHES = ['Log-Mel', 'Tgram', 'TFgram']


def fmt_signed(v, decimals=2):
    return f'{v:+.{decimals}f}'.replace('-', '\u2212')


def save_fig(fig, name):
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote ablation/gram-branch-redundancy/plots/{name}')


def load_scores():
    out = {}
    for ds in ('dev', 'eval'):
        for arm, d, _ in ARMS:
            try:
                p = scores_csv(d, ds)
            except FileNotFoundError:
                return None
            if not os.path.exists(p):
                return None
            with open(p, encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    if r['scope'] in ('machine', 'overall'):
                        key = 'ALL' if r['scope'] == 'overall' else r['machine']
                        out[(ds, arm, key)] = {k: float(r[k]) * 100 for k in ('AUC', 'pAUC', 'mAUC')}
    return out


def load_cka():
    p = os.path.join(SCORES, 'cka.txt')
    if not os.path.exists(p):
        return None, None
    with open(p, encoding='utf-8') as f:
        txt = f.read()
    cka, r2, section = {'clip': {}, 'frame': {}}, {}, None
    for line in txt.splitlines():
        if 'clip level' in line:
            section = 'clip'
        elif 'frame level' in line:
            section = 'frame'
        elif 'predictability' in line:
            section = 'r2'
        m = re.search(r'CKA\(\s*([\w-]+)\s*,\s*([\w-]+)\s*\)\s*=\s*([\d.]+)', line)
        if m and section in ('clip', 'frame'):
            cka[section][(m.group(1), m.group(2))] = float(m.group(3))
        m = re.search(r'([\w-]+)\s*->\s*([\w-]+)\s*:\s*R\^2\s*=\s*([\d.]+)', line)
        if m:
            r2[(m.group(1), m.group(2))] = float(m.group(3))
    return cka, r2


def cka_matrix(pairs):
    M = np.eye(len(BRANCHES))
    for (a, b), v in pairs.items():
        i, j = BRANCHES.index(a), BRANCHES.index(b)
        M[i, j] = M[j, i] = v
    return M


def _curve_from_scores(model_name):
    """Prefer committed scores/<model>/curve.csv over gitignored raw logs."""
    try:
        p = os.path.join(scores_dir(model_name), 'curve.csv')
    except FileNotFoundError:
        return None
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    a = np.array([[float(r['epoch']), float(r['valid_loss']), float(r['valid_acc'])]
                  for r in rows])
    return a[:, 0], a[:, 1], a[:, 2] * 100


def _curve_from_log(path):
    if not os.path.exists(path):
        return None
    with open(path, errors='ignore') as f:
        txt = f.read().replace('\r', '\n')
    rows = re.findall(r'EPOCH:\s*(\d+)\s*\|\s*Train_loss:\s*([\d.]+)\s*\|\s*Train_accuracy:\s*([\d.]+)'
                      r'\s*\|\s*Valid_loss:\s*([\d.]+)\s*\|\s*Valid_accuracy:\s*([\d.]+)', txt)
    if not rows:
        return None
    a = np.array([[float(x) for x in r] for r in rows])
    return a[:, 0], a[:, 3], a[:, 4] * 100


def load_curve(arm):
    return (_curve_from_scores(dict((a, d) for a, d, _ in ARMS)[arm])
            or _curve_from_log(os.path.join(RESULTS, f'train_{arm}.log')))


def load_seed_sweep_auc():
    if not os.path.exists(SEED_SWEEP_SUMMARY):
        return None
    out = {}
    with open(SEED_SWEEP_SUMMARY, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['metric'] == 'AUC' and r['arm'] in ('f1', 'f4'):
                out[(r['arm'], r['dataset'])] = (float(r['mean']), float(r['std']), int(r['n']))
    if len(out) < 4:
        return None
    return out


def load_nl_f2_auc():
    out = {}
    for ds in ('dev', 'eval'):
        vals = []
        for model in NL_F2_MODELS:
            try:
                p = scores_csv(model, ds)
            except FileNotFoundError:
                return None
            if not os.path.exists(p):
                return None
            with open(p, encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    if r['scope'] == 'overall':
                        vals.append(float(r['AUC']) * 100)
                        break
        if len(vals) != len(NL_F2_MODELS):
            return None
        arr = np.array(vals)
        out[ds] = (float(arr.mean()), float(arr.std(ddof=1)), len(vals))
    return out


# ------------------------------------------------- fig 1: branch redundancy ---
def make_fig1(cka, r2):
    if not cka or not r2:
        print('skip fig1_branch_redundancy.png (missing scores/cka.txt)')
        return

    f_mtf = cka['frame'][('Log-Mel', 'TFgram')]
    f_lt = cka['frame'][('Log-Mel', 'Tgram')]
    f_ttf = cka['frame'][('Tgram', 'TFgram')]
    c_mtf = cka['clip'][('Log-Mel', 'TFgram')]
    r2_mtf = r2[('Log-Mel', 'TFgram')]
    r2_other_max = max(v for k, v in r2.items() if k != ('Log-Mel', 'TFgram'))

    assert f_mtf > 0.75 and max(f_lt, f_ttf) < 0.01, 'Unexpected frame CKA ordering'
    assert r2_mtf > 0.60 and r2_other_max < 0.05, 'Unexpected R^2 ordering'
    assert c_mtf > f_mtf, 'Expected clip CKA upward bias relative to frame CKA'

    fig = plt.figure(figsize=(12.2, 4.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.38, 0.90], wspace=0.58,
                          left=0.075, right=0.985, top=0.75, bottom=0.22)

    # Panel A (foreground): Frame-level CKA (unbiased)
    ax0 = fig.add_subplot(gs[0, 0])
    M_frame = cka_matrix(cka['frame'])
    ax0.imshow(M_frame, cmap=SEQ, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            v = M_frame[i, j]
            txt = f'{v:.3f}' if (i != j and v < 0.01) else f'{v:.2f}'
            ax0.text(j, i, txt, ha='center', va='center', fontsize=9.2,
                     color='#ffffff' if v > 0.55 else INK,
                     fontweight='bold' if i != j else 'normal')
    ax0.set_xticks(range(3), BRANCHES, fontsize=8.5)
    ax0.set_yticks(range(3), BRANCHES, fontsize=8.5)
    ax0.set_title('Frame-level CKA (unbiased)\n205k frames × 128 dims',
                  fontsize=9.3, fontweight='bold', color=INK, pad=9)
    for s in ax0.spines.values():
        s.set_visible(False)
    ax0.grid(False)

    # Panel B (foreground): Frame-level linear predictability (R^2)
    ax1 = fig.add_subplot(gs[0, 1])
    items = sorted(r2.items(), key=lambda kv: kv[1])
    lbls = [f'{a} \u2192 {b}' for (a, b), _ in items]
    vals = [v for _, v in items]
    hi = max(range(len(vals)), key=lambda i: vals[i])
    cols = [BLUE if i == hi else NEUTRAL for i in range(len(vals))]
    ax1.barh(range(len(vals)), vals, color=cols, height=0.58)
    for i, v in enumerate(vals):
        ax1.text(v + 0.014, i, f'{v:.3f}', va='center', fontsize=9,
                 color=INK if i == hi else INK_2,
                 fontweight='bold' if i == hi else 'normal')
    ax1.set_yticks(range(len(vals)), lbls, fontsize=8.5)
    ax1.set_xlim(0, 0.78)
    ax1.set_xlabel('R\u00b2  (frame-level linear fit)', fontsize=8.5)
    ax1.set_title('Frame-level linear predictability\ntarget explained by source (R\u00b2)',
                  fontsize=9.3, fontweight='bold', color=INK, pad=9)
    ax1.xaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.spines['left'].set_visible(False)

    # Panel C (de-emphasized): Biased Clip-level CKA [clip-CKA bias]
    ax2 = fig.add_subplot(gs[0, 2])
    M_clip = cka_matrix(cka['clip'])
    ax2.imshow(M_clip, cmap=SEQ_MUTED, vmin=0, vmax=1, alpha=0.82)
    for i in range(3):
        for j in range(3):
            v = M_clip[i, j]
            ax2.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8.8,
                     color=INK_2 if v < 0.75 else SURFACE,
                     fontweight='normal')
    ax2.set_xticks(range(3), BRANCHES, fontsize=8.0, color=MUTED)
    ax2.set_yticks(range(3), BRANCHES, fontsize=8.0, color=MUTED)
    ax2.set_title('Clip-level CKA  [biased]\n656 clips × 40,064 dims (N \u226a D)',
                  fontsize=8.8, color=MUTED, pad=9)
    for s in ax2.spines.values():
        s.set_visible(True)
        s.set_color(MUTED)
        s.set_linestyle('--')
        s.set_linewidth(0.9)
    ax2.grid(False)
    ax2.text(0.5, -0.24,
             '[clip-CKA bias] tfgram-redesign:\nN \u226a D inflates random signals to ~0.98',
             transform=ax2.transAxes, ha='center', va='top', fontsize=7.8,
             color=INK_2, style='italic',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#f4f3ef',
                       edgecolor=MUTED, linestyle='--', linewidth=0.75))

    # Subtle vertical divider separating unbiased foreground panels from biased clip panel
    pos1 = ax1.get_position()
    pos2 = ax2.get_position()
    div_x = 0.5 * (pos1.x1 + pos2.x0) - 0.015
    fig.add_artist(plt.Line2D([div_x, div_x], [0.10, 0.80], transform=fig.transFigure,
                              color=GRID, lw=1.0, ls='--'))

    fig.suptitle(
        f'TFgram duplicates Log-Mel (frame CKA {f_mtf:.2f}, R\u00b2 {r2_mtf:.2f}); '
        f'Tgram is orthogonal ({f_lt:.3f}\u2013{f_ttf:.3f})',
        fontsize=11.4, fontweight='bold', x=0.075, ha='left', y=0.955, color=INK,
    )
    fig.text(
        0.075, 0.885,
        'Trained fussion=1 branches (656 clips, 16 per ID)  \u00b7  read frame-level panels (left, centre); '
        'clip-level CKA (right) is upward-biased by N \u226a D',
        fontsize=8.5, color=MUTED, ha='left',
    )
    save_fig(fig, 'fig1_branch_redundancy.png')


# ------------------------------------------------ fig 2: per-machine scores ---
def make_fig2(S):
    if not S:
        print('skip fig2_per_machine_scores.png (missing eval CSVs)')
        return
    # Arms are offset within each machine row: several arms land within 0.1 pp of
    # each other (slider, valve), and drawn at one y they occlude each other.
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.98, top=0.85, bottom=0.07, hspace=0.28, wspace=0.10)
    OFFSET = {'f1': 0.26, 'f3': 0.0, 'f4': -0.26}
    ypos = {m: y for m, y in zip(MACHINES, np.arange(len(MACHINES))[::-1])}

    for r, metric in enumerate(['AUC', 'mAUC']):
        for c, ds in enumerate(['dev', 'eval']):
            ax = axes[r, c]
            lo = min(S[(ds, a, m)][metric] for a, _, _ in ARMS for m in MACHINES)
            for i, m in enumerate(MACHINES):
                y = ypos[m]
                if i % 2 == 0:
                    ax.axhspan(y - 0.5, y + 0.5, color='#f3f2ef', zorder=0, lw=0)
                vs = {arm: S[(ds, arm, m)][metric] for arm, _, _ in ARMS}
                spread = max(vs.values()) - min(vs.values())
                for arm, _, _ in ARMS:
                    yy = y + OFFSET[arm]
                    ax.plot(vs[arm], yy, 'o', ms=8.5, color=ARM_COLOR[arm], zorder=3,
                            markeredgecolor=SURFACE, markeredgewidth=1.6)
                    # selective direct labels: only rows where the arms actually differ
                    if spread > 1.0:
                        ax.text(vs[arm] + 0.45, yy, f'{vs[arm]:.1f}', va='center',
                                fontsize=7.6, color=INK_2, zorder=4)
            ax.set_yticks(list(ypos.values()), list(ypos.keys()), fontsize=9)
            ax.set_ylim(-0.62, len(MACHINES) - 0.38)
            ax.xaxis.grid(True)
            ax.set_axisbelow(True)
            ax.spines['left'].set_visible(False)
            ax.set_title(f'{metric}  \u00b7  {ds} set', fontsize=9.5, color=INK_2, pad=8, loc='left')
            ax.set_xlabel(f'{metric} (%)', fontsize=8.5)
            ax.set_xlim(lo - 2.5, 104.0)

    handles = [plt.Line2D([], [], marker='o', ls='', ms=8.5, color=ARM_COLOR[a],
                          markeredgecolor=SURFACE, markeredgewidth=1.6, label=lab)
               for a, _, lab in ARMS]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.113, 0.908),
               ncol=3, fontsize=9, handletextpad=0.4, columnspacing=1.8)
    fig.suptitle('Dropping TFgram costs nothing; dropping Tgram costs fan and ToyConveyor',
                 fontsize=11.5, fontweight='bold', x=0.115, ha='left', y=0.972)
    fig.text(0.115, 0.940, 'Per-machine scores, one seed per arm  \u00b7  higher is better  '
             '\u00b7  values shown where the arms differ by more than 1 point',
             fontsize=8.5, color=MUTED, ha='left')
    save_fig(fig, 'fig2_per_machine_scores.png')


# ----------------------------------------------------- fig 3: overall deltas ---
def make_fig3(S):
    if not S:
        print('skip fig3_overall_deltas.png (missing eval CSVs)')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharex=True)
    fig.subplots_adjust(left=0.145, right=0.975, top=0.755, bottom=0.145, wspace=0.30)
    metrics = ['AUC', 'pAUC', 'mAUC']
    rows = [(m, arm) for m in metrics for arm in ('f3', 'f4')]

    for c, ds in enumerate(['dev', 'eval']):
        ax = axes[c]
        y = np.arange(len(rows))[::-1]
        d = [S[(ds, arm, 'ALL')][m] - S[(ds, 'f1', 'ALL')][m] for m, arm in rows]
        ax.barh(y, d, color=[BLUE if v >= 0 else ORANGE for v in d], height=0.62)
        for yy, v in zip(y, d):
            off = 0.055 if v >= 0 else -0.055
            ax.text(v + off, yy, fmt_signed(v, 2), va='center',
                    ha='left' if v >= 0 else 'right', fontsize=8.8, color=INK_2)
        ax.axvline(0, color=MUTED, lw=1.0)
        ax.set_yticks(y, [f'{m}  \u00b7  {arm}' for m, arm in rows], fontsize=8.8)
        ax.set_xlim(-2.55, 2.55)
        ax.set_xlabel('change vs f1 (percentage points)', fontsize=8.5)
        ax.set_title(f'{ds} set', fontsize=9.5, color=INK_2, pad=7, loc='left')
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)

    fig.suptitle('f4 matches the full model everywhere; f3 loses on dev, gains on eval',
                 fontsize=11.5, fontweight='bold', x=0.145, ha='left', y=0.955)
    fig.text(0.145, 0.875, 'Blue = better than the 3-channel baseline, orange = worse.  '
             'The dev/eval sign flip for f3 is why n=1 cannot settle a ~1-point effect.',
             fontsize=8.5, color=MUTED, ha='left')
    save_fig(fig, 'fig3_overall_deltas.png')


# ------------------------------------------------------ fig 4: training curves ---
def make_fig4():
    curves = {a: c for a in ('f3', 'f4') if (c := load_curve(a)) is not None}
    if len(curves) < len(('f3', 'f4')):
        missing = [a for a in ('f3', 'f4') if a not in curves]
        print(f'skip fig4_training_curves.png (no curve data for {missing}; '
              'existing committed PNG preserved)')
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.745, bottom=0.145, wspace=0.20)
    ZOOM = 180

    ax = axes[0]
    for arm in ('f3', 'f4'):
        ep, vl, _ = curves[arm]
        ax.plot(ep, vl, lw=2.0, color=ARM_COLOR[arm], solid_capstyle='round',
                label=f'{arm}  final {vl[-1]:.3f}')
        ax.plot(ep[-1], vl[-1], 'o', ms=8, color=ARM_COLOR[arm],
                markeredgecolor=SURFACE, markeredgewidth=1.6)
    ax.set_yscale('log')
    ax.set_xlabel('epoch', fontsize=8.5)
    ax.set_ylabel('best validation loss (log scale)', fontsize=8.5)
    ax.set_title('Validation loss, full run', fontsize=9.5, color=INK_2, pad=8, loc='left')
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlim(-8, 312)
    ax.legend(fontsize=8.8, loc='lower left')

    ax = axes[1]
    for arm in ('f3', 'f4'):
        ep, _, va = curves[arm]
        k = ep >= ZOOM
        ax.plot(ep[k], va[k], lw=2.0, color=ARM_COLOR[arm], solid_capstyle='round',
                label=f'{arm}  final {va[-1]:.2f}%')
        ax.plot(ep[-1], va[-1], 'o', ms=8, color=ARM_COLOR[arm],
                markeredgecolor=SURFACE, markeredgewidth=1.6)
    ax.set_xlabel('epoch', fontsize=8.5)
    ax.set_ylabel('validation accuracy (%)', fontsize=8.5)
    ax.set_title(f'Validation accuracy, epoch {ZOOM}+ (plateau)', fontsize=9.5,
                 color=INK_2, pad=8, loc='left')
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.8, loc='lower right')

    fig.suptitle('f4 reaches a lower validation loss than f3, in 59% of the wall-clock time',
                 fontsize=11.5, fontweight='bold', x=0.075, ha='left', y=0.955)
    fig.text(0.075, 0.872, 'trainer.py logs only epochs that set a new minimum validation '
             'loss, so these are best-so-far envelopes  \u00b7  f3 5h24m, f4 3h10m',
             fontsize=8.5, color=MUTED, ha='left')
    save_fig(fig, 'fig4_training_curves.png')


# ----------------------------------------- fig 5: cross-study branch anchor ---
def make_fig5(S):
    if not S:
        print('skip fig5_branch_anchor_cross_study.png (missing local eval CSVs)')
        return
    ss = load_seed_sweep_auc()
    if not ss:
        print('skip fig5_branch_anchor_cross_study.png (missing ../seed-sweep/scores/summary.csv)')
        return
    nl = load_nl_f2_auc()
    if not nl:
        print('skip fig5_branch_anchor_cross_study.png (missing ../no-logmel/scores/ nl_f2 CSVs)')
        return

    d_f1_n4, d_f1_sd, n_f1 = ss[('f1', 'dev')]
    e_f1_n4, e_f1_sd, _ = ss[('f1', 'eval')]
    d_f4_n4, d_f4_sd, n_f4 = ss[('f4', 'dev')]
    e_f4_n4, e_f4_sd, _ = ss[('f4', 'eval')]
    d_nl, d_nl_sd, n_nl = nl['dev']
    e_nl, e_nl_sd, _ = nl['eval']

    d_f1_n1, e_f1_n1 = S[('dev', 'f1', 'ALL')]['AUC'], S[('eval', 'f1', 'ALL')]['AUC']
    d_f3_n1, e_f3_n1 = S[('dev', 'f3', 'ALL')]['AUC'], S[('eval', 'f3', 'ALL')]['AUC']
    d_f4_n1, e_f4_n1 = S[('dev', 'f4', 'ALL')]['AUC'], S[('eval', 'f4', 'ALL')]['AUC']

    assert d_f4_n4 >= d_f1_n4 > d_f3_n1 > d_nl, 'Expected dev ranking f4 >= f1 > f3 > nl_f2'
    assert e_f1_n4 - e_f1_n1 > 0.5, 'Expected off-stream f1 eval deficit > 0.5 pp'

    # Ordered from 3 branches -> 2 branches -> 1 branch (low-end Log-Mel anchor).
    # Keep arm colors identical to fig2/fig4 (f1=blue, f3=orange, f4=aqua), and
    # keep the low-end Log-Mel-only baseline anchor achromatic (#52514e).
    rows = [
        # (label, color, filled, dev_mean, dev_sd, eval_mean, eval_sd, y, note_eval)
        (f'f1  mel+Tgram+TFgram  (seed-sweep, n={n_f1})', BLUE, True,
         d_f1_n4, d_f1_sd, e_f1_n4, e_f1_sd, 5.6, None),
        ('f1  mel+Tgram+TFgram  (this study, n=1, off-stream)', BLUE, False,
         d_f1_n1, None, e_f1_n1, None, 4.7, f'{fmt_signed(e_f1_n1 - e_f1_n4, 2)} vs n={n_f1}'),
        (f'f4  mel+Tgram  (seed-sweep, n={n_f4})', AQUA, True,
         d_f4_n4, d_f4_sd, e_f4_n4, e_f4_sd, 3.3, None),
        ('f4  mel+Tgram  (this study, n=1)', AQUA, False,
         d_f4_n1, None, e_f4_n1, None, 2.4, None),
        ('f3  mel+TFgram  (this study, n=1)', ORANGE, False,
         d_f3_n1, None, e_f3_n1, None, 1.5, None),
        (f'nl_f2  Log-Mel only  (no-logmel, n={n_nl})', INK_2, True,
         d_nl, d_nl_sd, e_nl, e_nl_sd, 0.2, None),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), sharey=True)
    fig.subplots_adjust(left=0.33, right=0.985, top=0.69, bottom=0.135, wspace=0.14)

    panel_spec = [
        (0, 'dev', 'Dev AUC (%)', d_f1_n4, d_nl),
        (1, 'eval', 'Eval AUC (%)', e_f1_n4, e_nl),
    ]

    for idx, ds, title, f1_ref, nl_ref in panel_spec:
        ax = axes[idx]
        # Soft alternating group bands (3-branch, 2-branch, 1-branch)
        ax.axhspan(4.25, 6.05, color='#f4f3ef', zorder=0, lw=0)
        ax.axhspan(-0.25, 0.70, color='#f4f3ef', zorder=0, lw=0)

        # Reference vertical lines: on-stream f1 (n=4) and Log-Mel anchor (n=4)
        ax.axvline(f1_ref, color=BLUE, ls='--', lw=0.95, alpha=0.55, zorder=1)
        ax.axvline(nl_ref, color=MUTED, ls=':', lw=0.95, alpha=0.75, zorder=1)

        for lab, col, filled, dm, dsd, em, esd, y, note_eval in rows:
            m = dm if ds == 'dev' else em
            sd = dsd if ds == 'dev' else esd
            band_bg = '#f4f3ef' if (y >= 4.25 or y <= 0.70) else SURFACE
            if sd is not None:
                ax.errorbar(
                    m, y, xerr=sd, fmt='o', ms=7.8, color=col,
                    markerfacecolor=col, markeredgecolor=SURFACE, markeredgewidth=1.3,
                    ecolor=col, elinewidth=1.6, capsize=3.0, capthick=1.3, zorder=3,
                )
                label_x = m + sd + 0.08
                txt = f'{m:.2f} \u00b1 {sd:.2f}'
            else:
                ax.plot(
                    m, y, 'o', ms=7.8, color=col,
                    markerfacecolor=SURFACE, markeredgecolor=col, markeredgewidth=2.0,
                    zorder=3,
                )
                label_x = m + 0.09
                txt = f'{m:.2f}'
                if ds == 'eval' and note_eval:
                    txt = f'{m:.2f}  ({note_eval})'
                elif ds == 'dev' and lab.startswith('f3'):
                    txt = f'{m:.2f}  ({fmt_signed(d_f3_n1 - d_nl, 2)} vs Log-Mel)'

            # Dark-ink direct labels (required for aqua and crisp over reference lines)
            ax.text(label_x, y, txt, va='center', ha='left', fontsize=8.3,
                    color=INK if filled else INK_2,
                    fontweight='bold' if (filled and lab.startswith('f4')) else 'normal',
                    bbox=dict(facecolor=band_bg, edgecolor='none', pad=1.0, alpha=0.92),
                    zorder=4)

        # Clean top-of-panel reference labels (avoid overlap when nl_f2 ~ f1 on eval)
        if ds == 'dev':
            ax.text(f1_ref + 0.04, 6.14, f'f1 n={n_f1}', fontsize=7.6, color=BLUE,
                    ha='left', va='bottom')
            ax.text(nl_ref - 0.04, 6.14, f'Log-Mel n={n_nl}', fontsize=7.6, color=MUTED,
                    ha='right', va='bottom')
        else:
            ax.text(f1_ref + 0.04, 6.14, f'f1 n={n_f1} ({f1_ref:.2f}) \u2248 Log-Mel ({nl_ref:.2f})',
                    fontsize=7.6, color=INK_2, ha='left', va='bottom')

        ax.set_xlim(93.65, 97.45)
        ax.set_ylim(-0.35, 6.25)
        ax.set_xlabel('Overall AUC (%)', fontsize=8.5)
        ax.set_title(title, fontsize=9.6, fontweight='bold', color=INK, pad=16, loc='left')
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)

    axes[0].set_yticks([r[7] for r in rows], [r[0] for r in rows], fontsize=8.4)
    for tick, r in zip(axes[0].get_yticklabels(), rows):
        tick.set_color(INK if r[2] else INK_2)

    # Compact legend explaining marker fill (sample size) without repeating row labels
    leg_handles = [
        plt.Line2D([], [], marker='o', ls='', ms=7.5, color=INK_2,
                   markerfacecolor=INK_2, markeredgecolor=SURFACE, markeredgewidth=1.2,
                   label='n=4 mean \u00b1 1 SD (seed-sweep / no-logmel)'),
        plt.Line2D([], [], marker='o', ls='', ms=7.5, color=INK_2,
                   markerfacecolor=SURFACE, markeredgecolor=INK_2, markeredgewidth=1.8,
                   label='n=1 single seed (this study)'),
    ]
    fig.legend(handles=leg_handles, loc='upper left', bbox_to_anchor=(0.326, 0.842),
               ncol=2, fontsize=8.3, handletextpad=0.4, columnspacing=1.6)

    fig.suptitle(
        f'Cross-study anchor: f4 matches 3-branch f1 (n={n_f1}); '
        f'f3 sits near Log-Mel alone on dev ({d_f3_n1:.2f} vs {d_nl:.2f}%)',
        fontsize=11.0, fontweight='bold', x=0.02, ha='left', y=0.962, color=INK,
    )
    fig.text(
        0.02, 0.896,
        f'Links this study (n=1) to on-stream seed-sweep (n={n_f1}) and low-end Log-Mel-only anchor '
        f'nl_f2 (no-logmel, n={n_nl})  \u00b7  off-stream f1 (n=1) understates eval by '
        f'{fmt_signed(e_f1_n1 - e_f1_n4, 2)} pp',
        fontsize=8.3, color=MUTED, ha='left',
    )
    save_fig(fig, 'fig5_branch_anchor_cross_study.png')


def main():
    S = load_scores()
    cka, r2 = load_cka()
    make_fig1(cka, r2)
    make_fig2(S)
    make_fig3(S)
    make_fig4()
    make_fig5(S)


if __name__ == '__main__':
    main()
