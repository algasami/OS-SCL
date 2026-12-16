#!/usr/bin/env python
"""Figures for the TFgram gradient probe.

Run from the repo root:
    /home/f74134118/anaconda3/bin/python ablation/tfgram-gradient/make_plots.py

Reads scores/probe.json only; nothing is hardcoded. Writes PNGs to plots/.

The argument these figures carry is TFgram vs Tgram, so exactly two categorical
hues are in play and every other branch is context in neutral. The dead-weight
control is drawn as a reference, not a series.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(HERE, 'plots')
SCORE_PATH = os.path.join(HERE, 'scores', 'probe.json')
os.makedirs(PLOTS, exist_ok=True)
R = json.load(open(SCORE_PATH)) if os.path.exists(SCORE_PATH) else None

# ---------------------------------------------------------------- palette ---
# Categorical slots 1-2 of the reference palette, shared with
# ../frozen-tfgram/make_plots.py so the figure sets agree.
# scripts/validate_palette.js "#2a78d6,#eb6834" --mode light --pairs all:
#   CVD dE 24.7 (protan), normal-vision dE 33.6, contrast >= 3:1 -> ALL PASS.
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
SUBJECT = '#2a78d6'   # TFgram  (slot 1)
BENCH = '#eb6834'     # Tgram   (slot 2)
NEUTRAL = '#c9c8c2'   # context branches
CONTROL = '#8a8983'   # the zero-gradient dead-weight control

# fig3/fig4 vary the *training regime*, which is ordinal (init -> converged),
# not categorical -- so they use one hue in two steps rather than reusing the
# blue/orange identity pair, which stays bound to TFgram/Tgram everywhere.
# validate_palette.js "#86b6ef,#2a78d6" --mode light --ordinal -> ALL PASS
# (monotone L, dL >= 0.06, light end 2.06:1 vs surface).
REGIME = [('grad_init', 'at random init', '#86b6ef'),
          ('grad_trained', 'at converged ckpt', '#2a78d6')]
# Encoder modules only. head/arcface are the classifier and rotate far more;
# including them compresses the comparison that the figure is actually making.
ENCODER = ('TFgram_dead', 'MobileFaceNet', 'TFgram_live', 'Tgram')

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})

LABEL = {'TFgram_live': 'TFgram', 'TFgram_dead': 'TFgram (dead)', 'Tgram': 'Tgram',
         'MobileFaceNet': 'MobileFaceNet', 'head': 'head', 'arcface': 'arcface'}
COLOR = {'TFgram_live': SUBJECT, 'Tgram': BENCH, 'TFgram_dead': CONTROL}


def color_of(g):
    return COLOR.get(g, NEUTRAL)


def fmt_sci(v):
    return f'{v:.2e}'.replace('-', '\u2212')


def fmt_lr(v):
    s = f'{v:.0e}'
    mant, exp = s.split('e')
    return f'{mant}e{int(exp)}'.replace('-', '\u2212')


def finish(fig, path):
    fig.savefig(os.path.join(PLOTS, path), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


# --- fig 1: did TFgram actually rotate away from its init? -------------------
def fig1():
    if not R or 'drift' not in R:
        print('skip fig1_rotation_vs_control.png (missing scores/probe.json drift)')
        return
    d = R['drift']
    assert (1 - d['Tgram']['cosine']) > (1 - d['TFgram_live']['cosine']) \
        > (1 - d['MobileFaceNet']['cosine']) > (1 - d['TFgram_dead']['cosine'])
    order = sorted(ENCODER, key=lambda g: 1 - d[g]['cosine'])
    rot = [1 - d[g]['cosine'] for g in order]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.barh(range(len(order)), rot, height=.5, color=[color_of(g) for g in order])
    ax.set_yticks(range(len(order)), [LABEL[g] for g in order])
    ax.set_xlabel('rotation away from random init   (1 \u2212 cosine, scale-invariant)')
    ax.grid(axis='x'); ax.set_axisbelow(True)
    span = max(rot)
    for i, (g, v) in enumerate(zip(order, rot)):
        ax.text(v + span * .015, i, f'cos {d[g]["cosine"]:.4f}', va='center',
                fontsize=8, color=INK_2)
    ax.set_xlim(0, span * 1.60)
    ax.axvline(0, color=CONTROL, lw=1.4, zorder=3)
    ax.annotate(f'control: {d["TFgram_dead"]["params"]/1e6:.1f}M params that never\n'
                f'receive a gradient. Pure WeightEMA decay\n'
                f'({d["TFgram_dead"]["norm_ratio"]:.3f}\u00d7) rotates nothing.',
                xy=(span * .004, .18), xytext=(span * .72, .58), fontsize=8, color=INK_2,
                va='center', arrowprops=dict(arrowstyle='-', color=CONTROL, lw=.9))
    ax.set_title('TFgram moved: more rotation than the backbone, same order as Tgram',
                 loc='left', fontsize=10.5, color=INK, pad=18)
    ax.text(0, 1.045, 'encoder modules only; the classifier rotates far more '
            f'(head cos {d["head"]["cosine"]:.2f}, arcface cos {d["arcface"]["cosine"]:.2f})',
            transform=ax.transAxes, fontsize=8, color=MUTED)
    finish(fig, 'fig1_rotation_vs_control.png')


# --- fig 2: raw gradient |g| vs observed AdamW step |dW|/|W| -----------------
def fig2():
    if not R or 'grad_trained' not in R:
        print('skip fig2_adam_normalizes.png (missing scores/probe.json grad_trained)')
        return
    g = R['grad_trained']
    order = sorted([k for k in g if not k.startswith('_')],
                   key=lambda k: -g[k]['grad_norm'])
    cols = [color_of(k) for k in order]
    r_g = g['MobileFaceNet']['grad_norm'] / g['TFgram_live']['grad_norm']
    r_s = g['TFgram_live']['rel_step'] / g['MobileFaceNet']['rel_step']
    assert r_g > 1.0 and r_s > 1.0

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45), sharey=True)
    fig.subplots_adjust(wspace=.08, top=.77)

    ax = axes[0]
    gnorms = [g[k]['grad_norm'] for k in order]
    ax.barh(range(len(order)), gnorms, height=.58, color=cols)
    ax.set_xscale('log')
    lo, hi = min(gnorms), max(gnorms)
    ticks = [t for t in (.5, 1, 2, 5, 10) if lo * .7 <= t <= hi * 1.4]
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(lo * .72, hi * 2.15)
    for i, v in enumerate(gnorms):
        ax.text(v * 1.12, i, f'{v:.2f}', va='center', fontsize=7.6, color=INK_2)
    ax.set_yticks(range(len(order)), [LABEL[k] for k in order])
    ax.set_xlabel('mean |g|   (log scale)')
    ax.set_title('Raw gradient norm  |g|', loc='left', fontsize=9.3, color=INK_2)
    ax.grid(axis='x'); ax.set_axisbelow(True)
    ax.invert_yaxis()

    ax = axes[1]
    step = [g[k]['rel_step'] for k in order]
    ax.barh(range(len(order)), step, height=.58, color=cols)
    ax.tick_params(labelleft=False)
    ax.set_xlabel('relative step  |dW|/|W|   (confounded by 1/RMS(W))')
    ax.set_title('Observed AdamW relative step  |dW|/|W|', loc='left', fontsize=9.3, color=INK_2)
    ax.grid(axis='x'); ax.set_axisbelow(True)
    ax.invert_yaxis()
    for i, v in enumerate(step):
        ax.text(v + max(step) * .018, i, fmt_sci(v), va='center', fontsize=7.6, color=INK_2)
    ax.set_xlim(0, max(step) * 1.30)

    fig.suptitle(f'Converged probe: TFgram has {r_g:.0f}\u00d7 smaller |g| than '
                 f'MobileFaceNet, {r_s:.2f}\u00d7 larger |dW|/|W|',
                 x=.012, ha='left', fontsize=10.5, color=INK, y=.97)
    fig.text(.012, .885,
             f'Caveat: under AdamW, |dW|/|W| \u2248 c\u00b7lr/RMS(W) (reflects weight scale, '
             f'not gradient strength); {R["steps"]} steps, fresh AdamW lr={fmt_lr(R["lr"])} '
             f'on EMA ckpt',
             ha='left', fontsize=8, color=MUTED)
    finish(fig, 'fig2_adam_normalizes.png')


# --- fig 3: TFgram / Tgram ratios across probe metrics -----------------------
def fig3():
    if not R or 'grad_init' not in R or 'grad_trained' not in R:
        print('skip fig3_parity_with_tgram.png (missing scores/probe.json grad blocks)')
        return
    metrics = [('rel_grad', 'relative gradient\n|g|/|W|'),
               ('snr', 'gradient SNR\n(at noise floor)'),
               ('rel_step', 'AdamW rel. step\n|dW|/|W| (\u221d 1/RMS(W))')]
    rg_i = R['grad_init']['TFgram_live']['rel_grad'] / R['grad_init']['Tgram']['rel_grad']
    rg_t = R['grad_trained']['TFgram_live']['rel_grad'] / R['grad_trained']['Tgram']['rel_grad']
    rs_i = R['grad_init']['TFgram_live']['rel_step'] / R['grad_init']['Tgram']['rel_step']
    rs_t = R['grad_trained']['TFgram_live']['rel_step'] / R['grad_trained']['Tgram']['rel_step']
    assert rg_i > 1.0 and 0.5 < rg_t < 1.0 and rs_i < 1.0 and rs_t < 1.0

    x = np.arange(len(metrics))
    w = .34
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for j, (tag, name, col) in enumerate(REGIME):
        vals = [R[tag]['TFgram_live'][m] / R[tag]['Tgram'][m] for m, _ in metrics]
        pos = x + (j - .5) * w
        ax.bar(pos, vals, width=w - .03, color=col, label=name)
        for p, v in zip(pos, vals):
            ax.text(p, v + .03, f'{v:.2f}\u00d7', ha='center', fontsize=8, color=INK_2)
    ax.axhline(1.0, color=INK_2, lw=1.2, ls=(0, (4, 3)))
    ax.text(.99, 1.05, 'parity with Tgram', fontsize=8, color=INK_2, ha='right',
            transform=ax.get_yaxis_transform())
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylabel('TFgram / Tgram')
    ax.set_ylim(0, 1.75)
    ax.grid(axis='y'); ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=8.5)
    ax.set_title(f'TFgram/Tgram ratios: |g|/|W| is {rg_i:.2f}\u00d7 at init and '
                 f'{rg_t:.2f}\u00d7 at converged ckpt',
                 loc='left', fontsize=10.4, color=INK, pad=20)
    ax.text(0, 1.045,
            f'SNR compares noise-floor values (fig 4); |dW|/|W| is confounded by '
            f'1/RMS(W) under fresh AdamW (lr={fmt_lr(R["lr"])})',
            transform=ax.transAxes, fontsize=7.9, color=MUTED)
    finish(fig, 'fig3_parity_with_tgram.png')


# --- fig 4: the honest null -- SNR could not discriminate --------------------
def fig4():
    if not R or 'grad_init' not in R or 'grad_trained' not in R:
        print('skip fig4_snr_null.png (missing scores/probe.json grad blocks)')
        return
    floor = R['grad_trained']['_noise_floor']
    assert R['grad_init']['arcface']['snr'] > floor
    assert R['grad_trained']['TFgram_live']['snr'] < floor
    assert R['grad_trained']['Tgram']['snr'] < floor

    order = [k for k in R['grad_trained'] if not k.startswith('_')]
    order.sort(key=lambda k: -R['grad_trained'][k]['snr'])
    x = np.arange(len(order))
    w = .34
    fig, ax = plt.subplots(figsize=(7.6, 3.45))
    for j, (tag, name, col) in enumerate(REGIME):
        pos = x + (j - .5) * w
        ax.bar(pos, [R[tag][k]['snr'] for k in order], width=w - .03, color=col, label=name)
        for p, k in zip(pos, order):          # selective: only the two branches at issue
            if k in ('TFgram_live', 'Tgram'):
                v = R[tag][k]['snr']
                if v < floor and j == 1:
                    ax.text(p, v - .004, f'{v:.3f}', ha='center', va='top',
                            fontsize=7.3, color=SURFACE, fontweight='medium')
                else:
                    ax.text(p, max(v, floor) + .0055, f'{v:.3f}', ha='center', va='bottom',
                            fontsize=7.3, color=INK_2)
    ax.axhline(floor, color=INK_2, lw=1.3, ls=(0, (4, 3)))
    ax.annotate(f'pure-noise floor over {R["steps"]} steps = {floor:.3f}',
                xy=(len(order) - .68, floor), xytext=(len(order) - .55, .118),
                fontsize=8, color=INK_2, ha='right', va='bottom',
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=.9, relpos=(.93, 0.0)))
    ax.set_xticks(x, [LABEL[k] for k in order])
    ax.set_ylabel('|mean g| / mean |g|')
    ax.set_ylim(0, .24)
    ax.grid(axis='y'); ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=8.5)
    ax.set_title(f'Null result: TFgram and Tgram SNR sit near or below the '
                 f'{floor:.2f} noise floor',
                 loc='left', fontsize=10.5, color=INK, pad=18)
    ax.text(0, 1.045, 'arcface clears the floor at init, so the metric works '
            '\u2014 it simply separates nothing among feature branches',
            transform=ax.transAxes, fontsize=8, color=MUTED)
    finish(fig, 'fig4_snr_null.png')


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4()
