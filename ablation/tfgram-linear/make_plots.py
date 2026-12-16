#!/usr/bin/env python
"""Figures for the TFgram linear ablation.

Run from the repo root:
    /home/f74134118/anaconda3/bin/python ablation/tfgram-linear/make_plots.py

Reads scores/ only (branch_probe_stage*.json, per-run eval CSVs and curve.csv,
the two-random-Tgram-fronts control in ../tfgram-redesign/scores/tgram_probe.json,
and the paired 4-seed TFgram interventions in ../seed-sweep/scores/). Picks up
every seed present, so the same script draws stage 1 (n=1) and stage 1+2 (n=4).
A figure whose inputs are missing is skipped, not fatal.

Palette (plot-study skill):
  fig1 / fig3: relu_max = achromatic baseline (#52514e), linear_avg = blue (#2a78d6).
  fig2 / fig4: dev = blue (#2a78d6), eval = orange (#eb6834), zero/baseline = achromatic.
"""
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
SEED_SWEEP_SCORES = os.path.join(HERE, '..', 'seed-sweep', 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

# ---------------------------------------------------------------- palette ---
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE = '#2a78d6'     # slot 1: linear_avg (fig1/fig3); dev (fig2/fig4)
ORANGE = '#eb6834'   # slot 2: eval (fig2/fig4)
BASE = '#52514e'     # relu_max, the paper's branch -- achromatic baseline

ARMS = [('relu_max', 'ReLU + max  (paper)', BASE),
        ('linear_avg', 'linear + avg', BLUE)]
COLOR = {a: c for a, _, c in ARMS}
LABEL = {a: l for a, l, _ in ARMS}
SPLIT_COLOR = {'dev': BLUE, 'eval': ORANGE}
MACHINES = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
NON_TC = [m for m in MACHINES if m != 'ToyConveyor']

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(val, decimals=2):
    return f'{val:+.{decimals}f}'.replace('-', '−')


def fmt_p(p):
    return f'{p:.3f}' if p < 0.10 else f'{p:.2f}'


def paired_ci(diffs):
    arr = np.asarray(diffs, dtype=float)
    mean = float(arr.mean())
    n = len(arr)
    if n < 2:
        return mean, 0.0, np.nan
    se = float(arr.std(ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    _, p_val = stats.ttest_1samp(arr, 0.0)
    return mean, t_crit * se, float(p_val)


def save(fig, name):
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.relpath(out))


def arm_seed(name):
    m = re.search(r'tfl_(\w+?)_(\w+?)_s(\d+)$', name)
    return (f'{m.group(1)}_{m.group(2)}', int(m.group(3))) if m else (None, None)


def probe_runs():
    runs = {}
    for path in sorted(glob.glob(os.path.join(SCORES, 'branch_probe_stage*.json'))):
        with open(path, encoding='UTF-8') as f:
            runs.update(json.load(f))
    return runs


def tgram_control():
    path = os.path.join(HERE, '..', 'tfgram-redesign', 'scores', 'tgram_probe.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        rows = json.load(f)['results']
    return float(np.mean([r['pairs']['control: Tgram_front ~ Tgram_front_other_seed']['r2_a_to_b']
                          for r in rows]))


def auc_rows(name, split, scores_dir=SCORES):
    path = os.path.join(scores_dir, name, f'eval_{split}.csv')
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding='UTF-8') as f:
        for r in csv.DictReader(f):
            if r['scope'] in ('machine', 'overall'):
                out[r['machine']] = 100.0 * float(r['AUC'])
    return out


# ------------------------------------------------------- fig1: trajectory ---
def fig1():
    runs = probe_runs()
    if not runs:
        print('skip fig1 (no branch_probe_stage*.json)'); return
    order = ['init', 'student_e10', 'student_e30', 'student_e90', 'student_e300', 'ema_best']
    ticks = ['init', 'e10', 'e30', 'e90', 'e300', 'EMA']
    ctrl = tgram_control()

    lin_cka = [r['states'][s]['cka/Log-Mel~TFgram']
               for k, r in runs.items() if arm_seed(k)[0] == 'linear_avg'
               for s in order if s in r['states']]
    lin_r2 = [r['states'][s]['r2/Tgram-front->TFgram']
              for k, r in runs.items() if arm_seed(k)[0] == 'linear_avg'
              for s in order if s in r['states']]
    rel_ema_cka = [r['states']['ema_best']['cka/Log-Mel~TFgram']
                   for k, r in runs.items() if arm_seed(k)[0] == 'relu_max' and 'ema_best' in r['states']]
    max_cka = max(lin_cka)
    max_r2 = max(lin_r2)
    assert max_cka <= 0.02, f'linear_avg CKA unexpectedly high: {max_cka}'
    assert max_r2 <= 0.10, f'linear_avg R2 unexpectedly high: {max_r2}'
    if rel_ema_cka:
        assert min(rel_ema_cka) >= 0.65, f'relu_max EMA CKA unexpectedly low: {min(rel_ema_cka)}'

    panels = [('cka/Log-Mel~TFgram', 'frame CKA, TFgram ~ Log-Mel',
               'linear_avg never looks like Log-Mel'),
              ('r2/Tgram-front->TFgram', 'frame R², Tgram front → TFgram',
               'nor does it become a Tgram copy')]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for ax, (key, ylabel, title) in zip(axes, panels):
        for name, r in sorted(runs.items()):
            arm, seed = arm_seed(name)
            ys = [r['states'][s][key] if s in r['states'] else np.nan for s in order]
            ax.plot(range(len(order)), ys, '-o', color=COLOR.get(arm, MUTED), lw=1.6, ms=4,
                    alpha=0.9, label=f'{LABEL.get(arm, arm)}' if seed == min(
                        arm_seed(n)[1] for n in runs if arm_seed(n)[0] == arm) else None)
        ax.set_xticks(range(len(order)), ticks)
        ax.set_ylim(-0.03, 1.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', fontsize=9.5, color=INK)
        ax.grid(axis='y')
    ax = axes[1]
    if ctrl is not None:
        ax.axhline(ctrl, color=MUTED, lw=1, ls=':')
        ax.text(0.02, ctrl + 0.02, f'two random Tgram fronts: {ctrl:.2f}', color=INK_2, fontsize=8,
                transform=ax.get_yaxis_transform())
    ax.axhline(0.50, color=MUTED, lw=1, ls='--')
    ax.text(0.02, 0.52, 'gate G1: 0.50', color=INK_2, fontsize=8, transform=ax.get_yaxis_transform())
    axes[0].legend(loc='center right', fontsize=8)
    n = len({arm_seed(k)[1] for k in runs})
    fig.suptitle(
        f'linear_avg stays decorrelated through 300 epochs: CKA ≤ {max_cka:.3f} vs Log-Mel, '
        f'R² ≤ {max_r2:.3f} from Tgram (n={n} seed{"s" if n > 1 else ""})',
        x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, 'fig1_branch_trajectory.png')


# ---------------------------------------------------- fig2: paired deltas ---
def fig2():
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(SCORES, 'SCLTFSTgramMFN_tfl_*')))
    seeds = sorted({arm_seed(n)[1] for n in names})
    pairs = [s for s in seeds if all(os.path.isdir(os.path.join(SCORES, f'SCLTFSTgramMFN_tfl_{a}_s{s}'))
                                     for a in ('relu_max', 'linear_avg'))]
    if not pairs:
        print('skip fig2 (no complete seed pair)'); return
    cats = MACHINES + ['ALL']
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True)
    summary = {}
    for ax, split in zip(axes, ('dev', 'eval')):
        deltas, notc_deltas = [], []
        for s in pairs:
            a = auc_rows(f'SCLTFSTgramMFN_tfl_relu_max_s{s}', split)
            b = auc_rows(f'SCLTFSTgramMFN_tfl_linear_avg_s{s}', split)
            if a is None or b is None:
                continue
            deltas.append([b[c] - a[c] for c in cats])
            notc_deltas.append(np.mean([b[m] for m in NON_TC]) - np.mean([a[m] for m in NON_TC]))
        if not deltas:
            continue
        d = np.array(deltas)
        mean_all, _, p_all = paired_ci(d[:, -1])
        mean_notc, _, _ = paired_ci(notc_deltas)
        summary[split] = (mean_all, p_all, mean_notc)

        ax.axhspan(-1, 1, color=GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        for i in range(len(cats)):
            jitter = np.linspace(-0.12, 0.12, len(d)) if len(d) > 1 else [0]
            ax.scatter(i + np.array(jitter), d[:, i], s=24, color=SPLIT_COLOR[split], zorder=3)
            if len(d) > 1:
                ax.plot([i - 0.25, i + 0.25], [d[:, i].mean()] * 2, color=INK, lw=1.5, zorder=4)
        ax.set_xticks(range(len(cats)), [c.replace('ToyConveyor', 'ToyConv.') for c in cats], rotation=0, fontsize=8)
        p_note = f', p = {fmt_p(p_all)}' if len(d) > 1 else ''
        ax.set_title(
            f'{split}  (ALL {fmt_signed(mean_all)}{p_note}; excl. TC {fmt_signed(mean_notc)})',
            loc='left', fontsize=9.2, color=INK)
        ax.grid(axis='y')

    if not summary:
        plt.close(fig)
        print('skip fig2 (no eval CSVs found)'); return

    axes[0].set_ylabel('Δ AUC, linear_avg − relu_max (points)')
    axes[0].text(0.015, 0.94, 'grey band: ±1 pt run-to-run\nnoise (ToyConv.: >4 pts)',
                 transform=axes[0].transAxes, fontsize=8, color=INK_2, va='top')
    n = len(pairs)
    if 'dev' in summary and 'eval' in summary:
        dm, dp, dnt = summary['dev']
        em, ep, ent = summary['eval']
        if n >= 4:
            assert dp > 0.025 and ep > 0.025, f'expected null under p<0.025 gate, got dev={dp}, eval={ep}'
            assert dnt < 0.0, f'expected dev excl. TC <= 0, got {dnt}'
        p_dev = f' (p = {fmt_p(dp)})' if n > 1 else ''
        p_eval = f' (p = {fmt_p(ep)})' if n > 1 else ''
        title = (f'No significant gain from linear_avg: dev {fmt_signed(dm)}{p_dev}, '
                 f'eval {fmt_signed(em)}{p_eval}; ToyConveyor drives the spread (n={n}, bar = mean)')
    else:
        title = f'Paired AUC difference per machine (n={n} seed{"s" if n > 1 else ""})'
    fig.suptitle(title, x=0.01, ha='left', fontsize=9.6, color=INK)
    fig.tight_layout()
    save(fig, 'fig2_paired_auc.png')


# ------------------------------------------------------- fig3: curves -------
def fig3():
    curves = {}
    for path in sorted(glob.glob(os.path.join(SCORES, 'SCLTFSTgramMFN_tfl_*', 'curve.csv'))):
        name = os.path.basename(os.path.dirname(path))
        with open(path, encoding='UTF-8') as f:
            rows = list(csv.DictReader(f))
        if rows:
            curves[name] = rows
    if not curves:
        print('skip fig3 (no curve.csv)'); return

    final_accs = [100.0 * float(rows[-1]['valid_acc']) for rows in curves.values()]
    lo_acc, hi_acc = min(final_accs), max(final_accs)
    assert lo_acc >= 97.0 and hi_acc <= 99.5, f'unexpected final valid acc range: {lo_acc:.2f}–{hi_acc:.2f}%'

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    for name, rows in curves.items():
        arm, seed = arm_seed(name)
        ep = [int(r['epoch']) for r in rows]
        for ax, key in zip(axes, ('valid_loss', 'valid_acc')):
            ax.step(ep, [float(r[key]) for r in rows], where='post', color=COLOR.get(arm, MUTED),
                    lw=1.4, alpha=0.9, label=LABEL.get(arm) if seed == min(
                        arm_seed(n)[1] for n in curves if arm_seed(n)[0] == arm) else None)
    axes[0].set_yscale('log')
    axes[0].set_ylabel('validation loss (EMA, best so far)')
    axes[1].set_ylabel('validation accuracy (EMA, at best loss)')
    for ax in axes:
        ax.set_xlabel('epoch')
        ax.grid(axis='y')
    axes[1].legend(loc='lower right', fontsize=8)
    fig.suptitle(
        f'Both arms train alike: all {len(curves)} EMA runs reach {lo_acc:.1f}–{hi_acc:.1f}% validation accuracy',
        x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, 'fig3_valid_curves.png')


# ----------------------------------------- fig4: excl. TC vs seed-sweep -----
def fig4_excl_tc_vs_seedsweep():
    seeds = [2024, 2025, 2026, 2027]
    if not os.path.isdir(SEED_SWEEP_SCORES):
        print('skip fig4 (missing ../seed-sweep/scores)'); return

    specs = [
        ('linear_avg − relu_max\n(decorrelate · this study)', SCORES,
         'SCLTFSTgramMFN_tfl_linear_avg_s{s}', 'SCLTFSTgramMFN_tfl_relu_max_s{s}'),
        ('f4 − f1\n(drop TFgram · seed-sweep)', SEED_SWEEP_SCORES,
         'SCLTFSTgramMFN_sweep_f4_s{s}', 'SCLTFSTgramMFN_sweep_f1_s{s}'),
        ('ft_strict − f1\n(freeze, BN eval · seed-sweep)', SEED_SWEEP_SCORES,
         'SCLTFSTgramMFN_sweep_ft_strict_s{s}', 'SCLTFSTgramMFN_sweep_f1_s{s}'),
        ('ft_bnadapt − f1\n(freeze, BN adapt · seed-sweep)', SEED_SWEEP_SCORES,
         'SCLTFSTgramMFN_sweep_ft_bnadapt_s{s}', 'SCLTFSTgramMFN_sweep_f1_s{s}'),
    ]

    data = {'dev': [], 'eval': []}
    for label, sdir, arm_fmt, ref_fmt in specs:
        for split in ('dev', 'eval'):
            d_all, d_notc = [], []
            for s in seeds:
                a = auc_rows(arm_fmt.format(s=s), split, scores_dir=sdir)
                r = auc_rows(ref_fmt.format(s=s), split, scores_dir=sdir)
                if a is None or r is None:
                    print(f'skip fig4 (missing {split} CSV for {arm_fmt.format(s=s)} or baseline)')
                    return
                d_all.append(a['ALL'] - r['ALL'])
                d_notc.append(np.mean([a[m] for m in NON_TC]) - np.mean([r[m] for m in NON_TC]))
            m_all, ci_all, _ = paired_ci(d_all)
            m_notc, ci_notc, _ = paired_ci(d_notc)
            data[split].append((label, m_all, ci_all, m_notc, ci_notc))

    # Data-backed assertions closing the 5-study TFgram arc
    notc_means = [row[3] for split in ('dev', 'eval') for row in data[split]]
    max_abs_notc = max(abs(x) for x in notc_means)
    assert max_abs_notc < 0.10, f'expected all excl. TC deltas within ±0.10, got {max_abs_notc:.3f}'
    for split in ('dev', 'eval'):
        for label, _, _, m_notc, ci_notc in data[split]:
            assert (m_notc - ci_notc) < 0.0 < (m_notc + ci_notc), (
                f'expected excl. TC 95% CI to cross 0 for {label} ({split})')

    fig, axes = plt.subplots(1, 2, figsize=(9.9, 4.15), sharey=True, sharex=True)
    y_pos = np.arange(len(specs))[::-1].astype(float)
    dy = 0.165
    label_x = 1.29

    for ax, split in zip(axes, ('dev', 'eval')):
        col = SPLIT_COLOR[split]
        ax.axvline(0.0, color=INK_2, lw=1.0, zorder=1)
        ax.axhline(y_pos[0] - 0.5, color=GRID, lw=1.0, ls='--', zorder=1)
        ax.grid(axis='x', zorder=0)

        for y, (_, m_all, ci_all, m_notc, ci_notc) in zip(y_pos, data[split]):
            # All 6 machines: filled marker + solid CI bar
            ax.errorbar(m_all, y + dy, xerr=ci_all, fmt='o', color=col,
                        mfc=col, mec=col, ms=6.0, lw=1.8, capsize=3, capthick=1.4, zorder=4)
            # Excl. ToyConveyor: hollow marker + crisp CI bar
            ax.errorbar(m_notc, y - dy, xerr=ci_notc, fmt='o', color=col,
                        mfc=SURFACE, mec=col, mew=1.6, ms=6.0, lw=1.4, capsize=3, capthick=1.2, zorder=4)
            # Direct numeric mean labels in a clean right-hand column
            ax.text(label_x, y + dy, fmt_signed(m_all), va='center', ha='left',
                    fontsize=8.2, color=INK, fontweight='medium')
            ax.text(label_x, y - dy, fmt_signed(m_notc), va='center', ha='left',
                    fontsize=8.2, color=INK_2)

        ax.text(label_x, y_pos[0] + 0.44, 'mean Δ', va='bottom', ha='left',
                fontsize=7.8, color=MUTED)
        ax.set_title(f'{split}', loc='left', fontsize=9.8, color=INK, fontweight='bold')
        ax.set_xlabel('paired Δ AUC vs baseline (points, 95% t-CI)')
        ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
        ax.set_xticklabels(['−0.5', '0', '+0.5', '+1.0'])

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([s[0] for s in specs], fontsize=8.5, color=INK)
    axes[0].set_xlim(-0.92, 1.63)
    axes[0].set_ylim(-0.55, len(specs) - 0.35)

    handles = [
        Line2D([0], [0], marker='o', color=INK_2, mfc=INK_2, mec=INK_2, ms=6, lw=1.6,
               label='all 6 machines'),
        Line2D([0], [0], marker='o', color=INK_2, mfc=SURFACE, mec=INK_2, mew=1.6, ms=6, lw=1.4,
               label='excl. ToyConveyor (5 machines)'),
        Line2D([0], [0], color=BLUE, lw=2.2, label='dev'),
        Line2D([0], [0], color=ORANGE, lw=2.2, label='eval'),
    ]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.005, 0.895),
               ncol=4, fontsize=8.3, handlelength=1.6, columnspacing=1.5)

    lin_dev_notc = data['dev'][0][3]
    lin_eval_notc = data['eval'][0][3]
    fig.suptitle(
        f'Removing, freezing, or decorrelating TFgram all collapse within ±{max_abs_notc:.2f} AUC of zero '
        f'without ToyConveyor',
        x=0.01, y=0.99, ha='left', fontsize=9.8, color=INK)
    fig.text(
        0.01, 0.915,
        f'Paired 4-seed Δ AUC vs baseline (seeds 2024–2027, paired within host); '
        f'linear_avg − relu_max excl. TC: {fmt_signed(lin_dev_notc)} dev / {fmt_signed(lin_eval_notc)} eval',
        ha='left', fontsize=8.2, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    save(fig, 'fig4_excl_tc_vs_seedsweep.png')


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
    fig4_excl_tc_vs_seedsweep()
