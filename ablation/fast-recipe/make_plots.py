#!/usr/bin/env python
"""Figures for fast-recipe.

Run from the repo root:
    /home/f74134118/anaconda3/bin/python ablation/fast-recipe/make_plots.py

Reads scores/ only: <run>/{wall,probe,eval_dev,eval_eval}.csv, relu8_wall.csv,
the relu8 eval CSVs that live in other ablations' scores/ (via scores_path),
and optional ../seed-sweep/scores/per_machine.csv. A figure whose inputs are
missing is skipped, not fatal. Palette (2 categorical slots + achromatic
baselines):
  fig1–fig4: relu8 (today's recipe) achromatic, fr_f1 blue, fr_f4 orange,
             the paper a dashed ink line.
  fig5 (dev-vs-eval contrast breakdown): dev blue, eval orange,
             seed-sweep cross-study reference and D2 threshold achromatic.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from scores_path import scores_csv  # noqa: E402

SCORES = os.path.join(HERE, 'scores')
SEED_SWEEP_PM = os.path.join(HERE, '..', 'seed-sweep', 'scores', 'per_machine.csv')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
MACH_SHORT = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConv.', 'valve']
PAPER_DEV_AUC = 95.71
D2_BAR = -0.15
SEEDS = (2040, 2041, 2042, 2043)
ARMS = [('fr_f1', 'fr_f1 (TFSTgram, fast)', BLUE), ('fr_f4', 'fr_f4 (Log-Mel + Tgram, fast)', ORANGE)]
RELU8 = [f'SCLTFSTgramMFN_tfl_relu_max_s{s}' for s in (2024, 2025, 2026, 2027)] + \
        [f'SCLTFSTgramMFN_cs_relu_max_s{s}' for s in (2028, 2029, 2030, 2031)]

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.unicode_minus': True,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(v, decimals=2):
    if abs(v) < 0.5 * (10 ** (-decimals)):
        return f'+{0.0:.{decimals}f}' if v >= 0 else f'{0.0:.{decimals}f}'
    return f'{v:+.{decimals}f}'.replace('-', '\u2212')


def runs(arm):
    return [f'SCLTFSTgramMFN_{arm}_s{s}' for s in SEEDS]


def rows(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def eval_rows(run, ds):
    try:
        path = os.path.join(SCORES, run, f'eval_{ds}.csv')
        return rows(path) if os.path.exists(path) else rows(scores_csv(run, ds))
    except Exception:
        return None


def overall(run, ds, metric='AUC'):
    """Overall metric (%) from a run's eval.py CSV, wherever its scores live."""
    r = eval_rows(run, ds)
    if not r:
        return None
    for x in r:
        if x['scope'] == 'overall':
            return 100 * float(x[metric])
        # older CSVs use machine=ALL, id=ALL
    return None


def per_machine(run, ds, metric='AUC'):
    """Per-machine metric (%) dict from a run's eval.py CSV."""
    r = eval_rows(run, ds)
    if not r:
        return None
    out = {x['machine']: 100 * float(x[metric]) for x in r if x['scope'] == 'machine'}
    return out if all(m in out for m in MACH) else None


def welch_contrast(a, b):
    """Difference of means (a - b) and Welch standard error."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return diff, se


def save(fig, name):
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.relpath(out))


def paper_line(ax, y, text, xfrac=0.0, ha='left'):
    ax.axhline(y, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.annotate(text, (xfrac, y), xycoords=('axes fraction', 'data'), xytext=(4 if ha == 'left' else -4, 4),
                textcoords='offset points', ha=ha, fontsize=8, color=INK)


def fig1_speed():
    old = rows(os.path.join(SCORES, 'relu8_wall.csv'))
    hours = {'relu8': [int(r['seconds']) / 3600 for r in old] if old else []}
    slow = {}                       # runs on GPU 1, whose PCIe link trained at x1 (README, Results)
    for arm, _, _ in ARMS:
        hours[arm] = []
        slow[arm] = []
        for run in runs(arm):
            w = rows(os.path.join(SCORES, run, 'wall.csv'))
            if w:
                hours[arm].append(int(w[0]['seconds']) / 3600)
                slow[arm].append(w[0].get('gpu') == '1')
    if not hours['relu8'] or not any(hours[a] for a, _, _ in ARMS):
        print('skip fig1: wall-clock inputs missing')
        return
    fig, ax = plt.subplots(figsize=(8.2, 2.9))
    order = [('relu8', 'relu8 (today: fp32, deterministic cudnn)', INK_2)] + ARMS
    base = np.median(hours['relu8'])
    for y, (key, label, col) in enumerate(reversed(order)):
        h = hours[key]
        if not h:
            continue
        med = np.median(h)
        ax.barh(y, med, height=0.5, color=col, alpha=0.18 if key != 'relu8' else 0.25, zorder=1)
        sl = slow.get(key, [False] * len(h))
        hh = [v for v, q in zip(h, sl) if not q]
        hs = [v for v, q in zip(h, sl) if q]
        ax.scatter(hh, [y] * len(hh), s=44, color=col, edgecolor=SURFACE, lw=1.2, zorder=3)
        ax.scatter(hs, [y] * len(hs), s=44, color=SURFACE, edgecolor=col, lw=1.4, zorder=3)
        ax.annotate(f'{med:.1f} h  ({base / med:.1f}×)', (max(h), y), xytext=(8, 0), textcoords='offset points',
                    va='center', fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order)), [o[1] for o in reversed(order)])
    ax.set_xlabel('wall clock per 300-epoch run (hours, one A4000 each)')
    ax.set_xlim(0, base * 1.25)
    ax.grid(axis='x')
    fast = min(np.median(hours[a]) for a, _, _ in ARMS if hours[a])
    assert fast < base, f'expected fast recipe ({fast:.2f} h) < relu8 ({base:.2f} h)'
    ax.set_title(f'The fast recipe cuts a run from {base:.1f} h to {fast:.1f} h', loc='left', fontsize=10.5)
    fig.tight_layout()
    fig.text(0.01, -0.03, 'Dots = runs; bar and label = median. Hollow = GPU 1, whose PCIe link runs at x1 '
             '(GPU 0 x16, GPU 2 x4). relu8 GPUs are not recorded.', fontsize=7.5, color=INK_2)
    save(fig, 'fig1_speed.png')


def fig2_auc():
    ref = {ds: [v for v in (overall(r, ds) for r in RELU8) if v is not None] for ds in ('dev', 'eval')}
    got = {(a, ds): [v for v in (overall(r, ds) for r in runs(a)) if v is not None]
           for a, _, _ in ARMS for ds in ('dev', 'eval')}
    if not ref['dev'] or not any(got.values()):
        print('skip fig2: eval CSVs missing')
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, ds in zip(axes, ('dev', 'eval')):
        series = [('relu8', ref[ds], INK_2)] + [(a, got[(a, ds)], c) for a, _, c in ARMS]
        for x, (name, vals, col) in enumerate(series):
            if not vals:
                continue
            jit = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(x + jit, vals, s=40, color=col, edgecolor=SURFACE, lw=1.2, zorder=3)
            m = np.mean(vals)
            ax.plot([x - 0.25, x + 0.25], [m, m], color=col, lw=2, zorder=2)
            ax.annotate(f'{m:.2f}', (x + 0.27, m), va='center', fontsize=8, color=INK)
        if ds == 'dev':
            paper_line(ax, PAPER_DEV_AUC, 'paper 95.71')
        ax.set_xticks(range(3), [f'relu8\n(n={len(ref[ds])})'] +
                      [f'{a}\n(n={len(got[(a, ds)])})' for a, _, _ in ARMS])
        ax.set_xlim(-0.5, 2.7)
        ax.grid(axis='y')
        ax.set_title(f'{ds} set', loc='left', fontsize=9.5)
    axes[0].set_ylabel("overall AUC (%), eval.py's score (R0)")
    d1 = got[('fr_f1', 'dev')]
    e1 = got[('fr_f1', 'eval')]
    if d1 and ref['dev']:
        assert abs(np.mean(d1) - np.mean(ref['dev'])) <= 0.30, 'P2 dev parity failed'
    if e1 and ref['eval']:
        assert abs(np.mean(e1) - np.mean(ref['eval'])) <= 0.40, 'P2 eval parity failed'
    title = (f"fr_f1 vs today's recipe: dev mean {fmt_signed(np.mean(d1) - np.mean(ref['dev']))}"
             if d1 else 'Single models by recipe')
    fig.suptitle(title + ' (bar = mean, dots = seeds)', x=0.06, ha='left', fontsize=10.5)
    fig.tight_layout()
    save(fig, 'fig2_auc.png')


def probe_rows(run):
    r = rows(os.path.join(SCORES, run, 'probe.csv'))
    return [x for x in r if x.get('AUC')] if r else None


def fig3_probe():
    have = {a: [(run, probe_rows(run)) for run in runs(a)] for a, _, _ in ARMS}
    if not any(p for a in have for _, p in have[a] if p and len(p) > 2):
        print('skip fig3: probe.csv missing')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    best = []
    for ax, (arm, label, col) in zip(axes, ARMS):
        for run, p in have[arm]:
            if not p:
                continue
            ep = [int(x['epoch']) + 1 for x in p]
            auc = [100 * float(x['AUC']) for x in p]
            ax.plot(ep, auc, color=col, lw=1.2, alpha=0.85)
            i = int(np.argmax(auc))
            best.append(auc[i])
            ax.scatter([ep[i]], [auc[i]], s=36, color=col, edgecolor=SURFACE, lw=1.2, zorder=3)
            sel = overall(run, 'dev')
            if sel is not None:
                ax.scatter([ep[-1]], [sel], s=40, marker='s', color=SURFACE, edgecolor=col, lw=1.4, zorder=3)
        paper_line(ax, PAPER_DEV_AUC, 'paper 95.71')
        ax.set_ylim(90, 96.2)
        ax.set_xlim(0, 310)
        ax.set_xlabel('epoch')
        ax.grid(axis='y')
        ax.set_title(label, loc='left', fontsize=9.5)
    axes[0].set_ylabel('dev AUC (%) of the EMA net, probed every 5 epochs')
    h = [plt.Line2D([], [], marker='o', ls='', color=INK_2, ms=6, label='best probed epoch (test-set selection)'),
         plt.Line2D([], [], marker='s', ls='', color=INK_2, mfc=SURFACE, ms=6, label='saved checkpoint (val loss)')]
    fig.legend(handles=h, loc='upper right', bbox_to_anchor=(0.98, 1.0), ncol=2, fontsize=8)
    reach = max(best) if best else float('nan')
    assert reach < PAPER_DEV_AUC, f'expected oracle probe max ({reach:.2f}) < paper ({PAPER_DEV_AUC})'
    fig.suptitle(f'Picking epochs on the test set reaches at most {reach:.2f} dev AUC '
                 f'({"above" if reach >= PAPER_DEV_AUC else "below"} the paper)', x=0.06, y=1.04, ha='left',
                 fontsize=10.5)
    fig.tight_layout()
    save(fig, 'fig3_probe.png')


def fig4_oracle_by_machine():
    """Oracle gain = metrics at the best probed epoch (by overall AUC) minus the saved checkpoint's."""
    gains = {a: [] for a, _, _ in ARMS}
    for arm, _, _ in ARMS:
        for run in runs(arm):
            p = probe_rows(run)
            ev = rows(os.path.join(SCORES, run, 'eval_dev.csv'))
            if not p or not ev:
                continue
            b = max(p, key=lambda x: float(x['AUC']))
            sel = {x['machine']: 100 * float(x['AUC']) for x in ev if x['scope'] == 'machine'}
            gains[arm].append([100 * float(b[f'{m}_AUC']) - sel[m] for m in MACH])
    if not any(gains.values()):
        print('skip fig4: probe.csv or eval_dev.csv missing')
        return
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    w = 0.36
    for k, (arm, label, col) in enumerate(ARMS):
        g = np.array(gains[arm])
        if not len(g):
            continue
        x = np.arange(len(MACH)) + (k - 0.5) * w
        ax.bar(x, g.mean(0), width=w - 0.04, color=col, label=f'{label}, n={len(g)}', zorder=2)
        for j in range(len(MACH)):
            ax.scatter([x[j]] * len(g), g[:, j], s=10, color=INK_2, zorder=3)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(range(len(MACH)), MACH)
    ax.set_ylabel('dev AUC at best probed epoch\n\u2212 saved checkpoint (points)')
    ax.grid(axis='y')
    ax.legend(loc='upper left', fontsize=8)
    allg = np.concatenate([np.array(g) for g in gains.values() if len(g)])
    top = MACH[int(np.argmax(allg.mean(0)))]
    assert top == 'ToyConveyor', f'expected top oracle machine ToyConveyor, got {top}'
    ax.set_title(f'Where test-set selection would gain: most in {top}', loc='left', fontsize=10.5)
    fig.tight_layout()
    save(fig, 'fig4_oracle_by_machine.png')


def load_seed_sweep_delta():
    """Optional cross-study f4 - f1 per-machine AUC delta from ../seed-sweep/scores/per_machine.csv."""
    r = rows(SEED_SWEEP_PM)
    if not r:
        return None
    tbl = {(x['arm'], x['dataset'], x['machine'], x['metric']): float(x['mean']) for x in r}
    out = {}
    for ds in ('dev', 'eval'):
        if not all(('f4', ds, m, 'AUC') in tbl and ('f1', ds, m, 'AUC') in tbl for m in MACH):
            return None
        out[ds] = {m: tbl[('f4', ds, m, 'AUC')] - tbl[('f1', ds, m, 'AUC')] for m in MACH}
    return out


def fig5_f4_vs_f1_breakdown():
    """Explanatory + cross-study breakdown of why D2 fails and where AUC/pAUC contrasts move."""
    pm = {}
    ov = {}
    for arm in ('fr_f1', 'fr_f4'):
        for ds in ('dev', 'eval'):
            pm[(arm, ds)] = {s: per_machine(f'SCLTFSTgramMFN_{arm}_s{s}', ds, 'AUC') for s in SEEDS}
            pm[(arm, ds)] = {s: v for s, v in pm[(arm, ds)].items() if v is not None}
            for metric in ('AUC', 'pAUC'):
                vals = [overall(f'SCLTFSTgramMFN_{arm}_s{s}', ds, metric) for s in SEEDS]
                ov[(arm, ds, metric)] = [v for v in vals if v is not None]

    if not all(len(pm[(a, ds)]) >= 2 for a in ('fr_f1', 'fr_f4') for ds in ('dev', 'eval')):
        print('skip fig5: fr_f1 / fr_f4 eval CSVs missing')
        return

    ref_ov = {}
    for ds in ('dev', 'eval'):
        for metric in ('AUC', 'pAUC'):
            vals = [overall(r, ds, metric) for r in RELU8]
            ref_ov[(ds, metric)] = [v for v in vals if v is not None]
    has_relu8 = all(len(ref_ov[(ds, m)]) >= 2 for ds in ('dev', 'eval') for m in ('AUC', 'pAUC'))
    if not has_relu8:
        print('note fig5: relu8 eval CSVs missing; plotting fr_f4 - fr_f1 contrast only')

    ss_delta = load_seed_sweep_delta()
    if ss_delta is None:
        print('note fig5: ../seed-sweep/scores/per_machine.csv missing; omitting cross-study markers')

    # Per-machine paired deltas (fr_f4 - fr_f1)
    paired = {}
    means = {}
    for ds in ('dev', 'eval'):
        common = [s for s in SEEDS if s in pm[('fr_f1', ds)] and s in pm[('fr_f4', ds)]]
        paired[ds] = {m: np.array([pm[('fr_f4', ds)][s][m] - pm[('fr_f1', ds)][s][m] for s in common])
                      for m in MACH}
        means[ds] = {m: float(paired[ds][m].mean()) for m in MACH}

    # Overall AUC & pAUC contrasts
    c_f4_f1 = {(ds, m): welch_contrast(ov[('fr_f4', ds, m)], ov[('fr_f1', ds, m)])
               for ds in ('dev', 'eval') for m in ('AUC', 'pAUC')}
    c_f1_r8 = ({(ds, m): welch_contrast(ov[('fr_f1', ds, m)], ref_ov[(ds, m)])
                for ds in ('dev', 'eval') for m in ('AUC', 'pAUC')} if has_relu8 else None)

    # Data-backed assertions matching study findings
    tc_dev, tc_eval = means['dev']['ToyConveyor'], means['eval']['ToyConveyor']
    assert tc_dev < -1.0 and tc_eval > 3.0, f'unexpected ToyConveyor split: {tc_dev:+.2f} / {tc_eval:+.2f}'
    assert max(MACH, key=lambda m: abs(means['dev'][m])) == 'ToyConveyor'
    assert max(MACH, key=lambda m: abs(means['eval'][m])) == 'ToyConveyor'
    f4_dev_auc, _ = c_f4_f1[('dev', 'AUC')]
    f4_eval_auc, _ = c_f4_f1[('eval', 'AUC')]
    f4_eval_pauc, _ = c_f4_f1[('eval', 'pAUC')]
    assert f4_dev_auc < D2_BAR and f4_eval_auc > 0.5, f'unexpected D2 AUC contrast: {f4_dev_auc:+.2f} / {f4_eval_auc:+.2f}'
    assert f4_eval_pauc > 0.8, f'unexpected eval pAUC swing: {f4_eval_pauc:+.2f}'
    if c_f1_r8 is not None:
        assert c_f1_r8[('eval', 'pAUC')][0] < -0.30, 'expected fr_f1 - relu8 eval pAUC soft spot'

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(11.8, 4.6), gridspec_kw={'width_ratios': [1.32, 1.0], 'wspace': 0.38}
    )
    axL.set_axisbelow(True)
    axR.set_axisbelow(True)

    # --- Left panel: per-machine Δ AUC (fr_f4 − fr_f1) on dev & eval + seed-sweep ref ---
    w = 0.36
    xs = np.arange(len(MACH))
    for k, (ds, col) in enumerate([('dev', BLUE), ('eval', ORANGE)]):
        offs = xs + (k - 0.5) * w
        vals = [means[ds][m] for m in MACH]
        axL.bar(offs, vals, width=w - 0.04, color=col, alpha=0.82, zorder=2.5,
                label=f'{ds} (n={len(pm[("fr_f4", ds)])})')
        for j, m in enumerate(MACH):
            pts = paired[ds][m]
            jit = np.linspace(-0.075, 0.075, len(pts))
            axL.scatter(offs[j] + jit, pts, s=16, color=INK_2, edgecolor=SURFACE, lw=0.6, zorder=4)
        if ss_delta is not None:
            ss_vals = [ss_delta[ds][m] for m in MACH]
            axL.scatter(offs, ss_vals, s=34, marker='D', facecolor=SURFACE, edgecolor=INK, lw=1.35, zorder=5)

    axL.axhline(0, color=INK_2, lw=0.95, zorder=2)

    # Direct mean annotations on ToyConveyor (index 4)
    tc_i = MACH.index('ToyConveyor')
    axL.annotate(fmt_signed(tc_dev, 1), (tc_i - 0.5 * w - 0.19, tc_dev),
                 ha='right', va='center', fontsize=8.5, fontweight='semibold', color=INK)
    axL.annotate(fmt_signed(tc_eval, 1), (tc_i + 0.5 * w + 0.19, tc_eval),
                 ha='left', va='center', fontsize=8.5, fontweight='semibold', color=INK)
    if ss_delta is not None:
        axL.annotate(f'ss {fmt_signed(ss_delta["dev"]["ToyConveyor"], 1)}',
                     (tc_i - 0.5 * w, ss_delta['dev']['ToyConveyor']),
                     xytext=(-5, 6), textcoords='offset points', ha='right', va='bottom',
                     fontsize=7.5, color=INK_2)
        axL.annotate(f'ss {fmt_signed(ss_delta["eval"]["ToyConveyor"], 1)}',
                     (tc_i + 0.5 * w + 0.19, ss_delta['eval']['ToyConveyor']),
                     ha='left', va='center', fontsize=7.5, color=INK_2)

    all_y = [v for ds in ('dev', 'eval') for m in MACH for v in paired[ds][m]]
    if ss_delta is not None:
        all_y += [ss_delta[ds][m] for ds in ('dev', 'eval') for m in MACH]
    axL.set_ylim(min(all_y) - 0.65, max(all_y) + 0.75)
    axL.set_xticks(xs, MACH)
    axL.set_ylabel('\u0394 AUC: fr_f4 \u2212 fr_f1 (points)')
    axL.grid(axis='y')
    axL.set_title('Per-machine \u0394 AUC (fr_f4 \u2212 fr_f1)', loc='left', fontsize=9.5)

    leg_h = [
        plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=0.82, label='dev mean (n=4)'),
        plt.Rectangle((0, 0), 1, 1, fc=ORANGE, alpha=0.82, label='eval mean (n=4)'),
        plt.Line2D([], [], marker='o', ls='', color=INK_2, ms=4.5, label='paired seeds'),
    ]
    if ss_delta is not None:
        leg_h.append(plt.Line2D([], [], marker='D', ls='', color=INK, mfc=SURFACE,
                                mew=1.35, ms=5.2, label='seed-sweep f4 \u2212 f1 (earlier host)'))
    axL.legend(handles=leg_h, loc='upper left', fontsize=7.8, handletextpad=0.5, borderaxespad=0.4)

    # --- Right panel: overall AUC & pAUC contrasts with Welch ±SE vs D2's −0.15 bar ---
    row_specs = []
    if c_f1_r8 is not None:
        row_specs.extend([
            (3.2, 'fr_f1 \u2212 relu8\nAUC', c_f1_r8[('dev', 'AUC')], c_f1_r8[('eval', 'AUC')]),
            (2.2, 'fr_f1 \u2212 relu8\npAUC', c_f1_r8[('dev', 'pAUC')], c_f1_r8[('eval', 'pAUC')]),
        ])
    row_specs.extend([
        (1.0, 'fr_f4 \u2212 fr_f1\nAUC', c_f4_f1[('dev', 'AUC')], c_f4_f1[('eval', 'AUC')]),
        (0.0, 'fr_f4 \u2212 fr_f1\npAUC', c_f4_f1[('dev', 'pAUC')], c_f4_f1[('eval', 'pAUC')]),
    ])

    axR.axvline(0, color=INK_2, lw=0.95, zorder=2)
    axR.axvline(D2_BAR, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=2)
    if c_f1_r8 is not None:
        axR.axhline(1.6, color=GRID, lw=0.9, ls=':', zorder=1)

    x_lo, x_hi = D2_BAR, 0.0
    for y0, _, (d_m, d_se), (e_m, e_se) in row_specs:
        for dy, m_val, se_val, col in [(+0.17, d_m, d_se, BLUE), (-0.17, e_m, e_se, ORANGE)]:
            y = y0 + dy
            axR.errorbar(m_val, y, xerr=se_val, fmt='o', color=col, ecolor=col,
                         elinewidth=1.6, capsize=3, capthick=1.2, ms=5.5,
                         markeredgecolor=SURFACE, markeredgewidth=0.9, zorder=4)
            x_lo = min(x_lo, m_val - se_val)
            x_hi = max(x_hi, m_val + se_val)
            if m_val < 0:
                axR.annotate(fmt_signed(m_val, 2), (m_val - se_val, y), xytext=(-5, 0),
                             textcoords='offset points', ha='right', va='center', fontsize=8, color=INK)
            else:
                axR.annotate(fmt_signed(m_val, 2), (m_val + se_val, y), xytext=(5, 0),
                             textcoords='offset points', ha='left', va='center', fontsize=8, color=INK)

    y_top = (3.85 if c_f1_r8 is not None else 1.75)
    axR.set_ylim(-0.60, y_top)
    axR.set_xlim(x_lo - 0.56, x_hi + 0.48)
    axR.annotate(f'D2 bar ({fmt_signed(D2_BAR, 2)})', (D2_BAR, y_top - 0.06), xytext=(-4, 0),
                 textcoords='offset points', ha='right', va='top', fontsize=7.8, color=INK)
    axR.set_yticks([r[0] for r in row_specs], [r[1] for r in row_specs])
    axR.set_xlabel('\u0394 overall score (points, mean \u00b1 Welch SE)')
    axR.grid(axis='x')
    axR.set_title('Overall AUC & pAUC contrasts', loc='left', fontsize=9.5)

    r_leg = [
        plt.Line2D([], [], marker='o', color=BLUE, lw=1.5, ms=5.5, label='dev'),
        plt.Line2D([], [], marker='o', color=ORANGE, lw=1.5, ms=5.5, label='eval'),
    ]
    axR.legend(handles=r_leg, loc='upper right', fontsize=8, handletextpad=0.5, borderaxespad=0.4)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.13)
    fig.suptitle(
        f'Why D2 fails: ToyConveyor splits {fmt_signed(tc_dev, 1)} dev / {fmt_signed(tc_eval, 1)} eval; '
        f'eval pAUC swings {fmt_signed(f4_eval_pauc, 2)}',
        x=0.07, y=0.97, ha='left', fontsize=10.5,
    )
    save(fig, 'fig5_f4_vs_f1_breakdown.png')


if __name__ == '__main__':
    fig1_speed()
    fig2_auc()
    fig3_probe()
    fig4_oracle_by_machine()
    fig5_f4_vs_f1_breakdown()
