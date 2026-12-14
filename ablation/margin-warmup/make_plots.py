#!/usr/bin/env python
"""Figures and a text summary for margin-warmup.

Run from the repo root (matplotlib lives in base, not os-scl):
    /home/f74134118/anaconda3/bin/python ablation/margin-warmup/make_plots.py

Reads scores/ only. This ablation's mw_* runs come from ./scores. The registered
no-logmel runs (nl_*) are found by name with ../scores_path.py, or, before the
no-logmel branch is merged, in $MW_EXTRA_SCORES (run.sh points it at the
no-logmel worktree's scores/, read-only). Any figure whose inputs are missing is
skipped. $MW_SCORES / $MW_PLOTS override the directories (tests only).

Palette as in ../no-logmel: TF (f6) orange, T (f7) green, T+TF (f5) blue, the
Log-Mel control (f2) achromatic. An arm keeps its colour; the fix is drawn
solid, the registered run dashed and lighter.
"""
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from scores_path import scores_dir  # noqa: E402

SCORES = os.environ.get('MW_SCORES') or os.path.join(HERE, 'scores')
PLOTS = os.environ.get('MW_PLOTS') or os.path.join(HERE, 'plots')
EXTRA = [p for p in os.environ.get('MW_EXTRA_SCORES', '').split(':') if p]
os.makedirs(PLOTS, exist_ok=True)

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BAND = '#efeeea'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
SEEDS = (2040, 2041, 2042, 2043)
HOLD, RAMP_END, M_FINAL = 60, 120, 0.4      # the registered schedule, --m_warmup 60,120
MACHINES = ('valve', 'slider', 'pump', 'fan', 'ToyCar', 'ToyConveyor')

# (arm, label, colour)
ARMS = [('f6', 'TF only', ORANGE), ('f7', 'T only', GREEN), ('f2', 'Log-Mel only (control)', INK_2),
        ('f5', 'T+TF', BLUE)]

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(v, decimals=1):
    return f'{v:+.{decimals}f}'.replace('-', '−')


def label_colour(col):
    """Keep aqua (#1baf7a) and achromatic arm labels in high-contrast dark ink."""
    return INK if col in (GREEN, INK_2) else col


def rows(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def run_dir(run):
    for base in [SCORES] + EXTRA:
        if os.path.isdir(os.path.join(base, run)):
            return os.path.join(base, run)
    try:
        return scores_dir(run)
    except FileNotFoundError:
        return None


def name(fix, arm, seed):
    return f'SCLTFSTgramMFN_{"mw" if fix else "nl"}_{arm}_s{seed}'


def table(fix, arm, seed, file):
    d = run_dir(name(fix, arm, seed))
    return rows(os.path.join(d, file)) if d else None


def overall(fix, arm, seed, ds):
    r = table(fix, arm, seed, f'eval_{ds}.csv')
    for x in r or []:
        if x['scope'] == 'overall':
            return 100 * float(x['AUC'])
    return None


def machine_auc(fix, arm, seed, ds):
    r = table(fix, arm, seed, f'eval_{ds}.csv')
    out = {}
    for x in r or []:
        if x['scope'] == 'machine':
            out[x['machine']] = 100 * float(x['AUC'])
    return out or None


def values(fix, arm, ds):
    v = [overall(fix, arm, s, ds) for s in SEEDS]
    return {s: x for s, x in zip(SEEDS, v) if x is not None}


def welch_se(*groups):
    """Welch SE for a linear combination (±1 weights) of independent sample means."""
    return float(np.sqrt(sum(np.var(g, ddof=1) / len(g) for g in groups)))


def save(fig, fname):
    fig.savefig(os.path.join(PLOTS, fname), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', fname)


def schedule_bands(ax):
    ax.axvspan(0, HOLD, color=BAND, lw=0, zorder=0)
    ax.axvspan(HOLD, RAMP_END, color=BAND, alpha=0.45, lw=0, zorder=0)


def end_label(ax, x, y, text, col):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7.5, color=col)


# ---------------------------------------------------------------- fig1: probe curves
def fig1():
    arms = [a for a in ARMS if any(table(True, a[0], s, 'probe.csv') for s in SEEDS)]
    if not arms:
        print('skip fig1: no mw_* probe.csv in scores/')
        return
    fig, axes = plt.subplots(1, len(arms), figsize=(4.6 * len(arms), 3.8), sharey=True, squeeze=False)
    fig.subplots_adjust(wspace=0.38)
    ends = {}
    for ax, (arm, label, col) in zip(axes[0], arms):
        schedule_bands(ax)
        for fix in (False, True):
            for s in SEEDS:
                r = table(fix, arm, s, 'probe.csv')
                if not r:
                    continue
                e = [int(x['epoch']) + 1 for x in r]
                a = [100 * float(x['AUC']) for x in r]
                ax.plot(e, a, color=col, lw=1.6 if fix else 1.1, alpha=1 if fix else 0.55,
                        ls='-' if fix else (0, (4, 2)), zorder=3 if fix else 2)
                ends.setdefault((arm, fix), []).append(a[-1])
        ys = {fix: np.mean(ends[(arm, fix)]) for fix in (False, True) if (arm, fix) in ends}
        if len(ys) == 2 and abs(ys[True] - ys[False]) < 5:     # keep the two (2-line) end labels apart
            hi = max(ys, key=ys.get)
            ys[hi] += 2.5
            ys[not hi] -= 2.5
        for fix, y in ys.items():
            v = ends[(arm, fix)]
            end_label(ax, 300, y, f'{"warm-up" if fix else "reg."} {np.mean(v):.1f}'
                      + (f'\nn={len(v)}' if len(v) > 1 else ''), label_colour(col))
        ax.set_title(label, loc='left', fontsize=9.5, color=label_colour(col))
        ax.set_xlim(0, 300)
        ax.set_xlabel('epoch')
        ax.grid(axis='y')
        ax.text(HOLD / 2, 0.02, 'm = 0', transform=ax.get_xaxis_transform(), ha='center', fontsize=7, color=INK_2)
        ax.text((HOLD + RAMP_END) / 2, 0.02, 'ramp', transform=ax.get_xaxis_transform(), ha='center',
                fontsize=7, color=INK_2)
    axes[0][0].set_ylabel('probe dev AUC (%), EMA net, scored at m = 0.4')
    deltas = [(lab, np.mean(ends[(a, True)]) - np.mean(ends[(a, False)]))
              for a, lab, _ in arms if (a, True) in ends and (a, False) in ends]
    if deltas:
        t = ('Final probe AUC, warm-up − registered: '
             + ', '.join(f'{lab.split(" (")[0]} {fmt_signed(d, 1)}' for lab, d in deltas))
    else:
        t = 'Probe dev AUC under the margin warm-up (registered runs not found)'
    fig.suptitle(t, x=0.01, ha='left', fontsize=11, y=1.03)
    fig.text(0.01, -0.06, 'Solid: --m_warmup 60,120. Dashed (reg.): the registered ../no-logmel run (fixed m = 0.4). '
             'Shaded: student margin 0 (dark), ramping to 0.4 (light). One line per seed.',
             fontsize=7.5, color=INK_2)
    save(fig, 'fig1_probe_curves.png')


# ---------------------------------------------------------------- fig2: train accuracy at m = 0.4
def gap_break(e, a, gap=10):
    """NaN between EPOCH lines more than `gap` epochs apart: no line drawn where nothing was logged."""
    E, A = [], []
    for i, (x, y) in enumerate(zip(e, a)):
        if i and x - e[i - 1] > gap:
            E.append(np.nan)
            A.append(np.nan)
        E.append(x)
        A.append(y)
    return E, A


def fig2():
    arms = [a for a in ARMS if any(table(True, a[0], s, 'curve_mw.csv') for s in SEEDS)]
    if not arms:
        print('skip fig2: no mw_* curve_mw.csv in scores/')
        return
    fig, axes = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 3.6), sharey=True, squeeze=False)
    trapped = []
    for ax, (arm, label, col) in zip(axes[0], arms):
        schedule_bands(ax)
        for s in SEEDS:
            r = table(False, arm, s, 'curve.csv')       # registered: Train_accuracy is already at m = 0.4
            if r:
                ax.plot(*gap_break([int(x['epoch']) for x in r], [float(x['train_acc']) for x in r]), color=col,
                        lw=1.2, alpha=0.75, ls=(0, (3, 1.5)))
            r = table(True, arm, s, 'curve_mw.csv')
            if r:
                e = [int(x['epoch']) for x in r]
                a = [float(x['train_acc_mfinal']) for x in r]
                ax.plot(*gap_break(e, a), color=col, lw=1.5, marker='.', ms=2.5, zorder=3)
                late = [v for ep, v in zip(e, a) if ep >= RAMP_END]
                if late and max(late) == 0:
                    trapped.append(label)
        ep = np.linspace(0, 300, 601)     # the margin shares the axis: both run 0 to 0.4
        ax.plot(ep, np.clip((ep - HOLD) / (RAMP_END - HOLD), 0, 1) * M_FINAL, color=MUTED, lw=1.1, ls=':')
        ax.annotate('student m', (HOLD + 0.5 * (RAMP_END - HOLD), M_FINAL / 2), xytext=(-6, 4),
                    textcoords='offset points', fontsize=7, color=INK_2, ha='right', va='bottom')
        ax.set_title(label, loc='left', fontsize=9.5, color=label_colour(col))
        ax.set_xlim(0, 300)
        ax.set_xlabel('epoch (printed only when valid loss improves)')
        ax.grid(axis='y')
    axes[0][0].set_ylabel('train accuracy at m = 0.4 (mixup batches); margin m')
    t = ('Warm-up runs still collapse to 0 margin accuracy: ' + ', '.join(trapped)) if trapped else \
        'Train accuracy measured at the final margin: registered runs hit 0 at ~epoch 55'
    fig.suptitle(t, x=0.01, ha='left', fontsize=11, y=1.03)
    fig.text(0.01, -0.07, 'Solid: warm-up run, its logged Train_acc_mfinal. Dashed: registered run\'s Train_accuracy '
             '(margin 0.4). Both count cos(θ_y + 0.4) > every other cos. The ~0.4 ceiling is mixup. Gaps: no line logged for > 10 epochs.',
             fontsize=7.5, color=INK_2)
    save(fig, 'fig2_train_margin_acc.png')


# ---------------------------------------------------------------- fig3: geometry (diag_margin)
DIAG = re.compile(r'^(SCLTFSTgramMFN_\S+?)(?:@(e\d+):(\w+))?\s+acc\(no margin\) ([\d.]+)\s+acc\(margin [\d.]+\) '
                  r'([\d.]+)\s+cos tgt ([+-][\d.]+)')


def diag_rows():
    files = glob.glob(os.path.join(SCORES, 'diag_margin_*.txt'))
    for base in EXTRA + [os.path.join(HERE, '..', 'no-logmel', 'scores')]:
        files += glob.glob(os.path.join(base, 'diag_margin_*.txt'))
    out = {}
    for f in sorted(set(os.path.realpath(p) for p in files)):
        for line in open(f):
            m = DIAG.match(line.strip())
            if m:   # later files (by name) overwrite earlier rows of the same target
                run, ep, who, acc, marg, cos = m.groups()
                out[(run, ep or 'final', who or 'ema_net')] = (float(acc), float(marg), float(cos))
    return out


def fig3():
    d = diag_rows()
    mw = {k: v for k, v in d.items() if '_mw_' in k[0]}
    if not mw:
        print('skip fig3: no diag_margin rows for mw_* runs')
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.axvspan(0, 1.05, ymin=0.5 / 1.1 + 0.05 / 1.1, color=BAND, lw=0, zorder=0)
    ax.text(0.03, 0.52, 'pass region', ha='left', va='bottom', fontsize=7.5, color=INK_2)
    colour = {a: c for a, _, c in ARMS}
    labelled = set()
    for (run, ep, who), (acc, marg, cos) in sorted(d.items()):
        arm = re.search(r'_(f\d)_', run).group(1)
        col = colour.get(arm, MUTED)
        fix = '_mw_' in run
        if not fix and arm not in ('f6', 'f7'):
            continue
        mk = {'e60': 's', 'e100': 'D', 'final': 'o'}[ep]
        ax.scatter(cos, marg, s=44 if who == 'ema_net' else 30, marker=mk,
                   color=col if fix else SURFACE, edgecolor=col, linewidth=1.3, zorder=3)
        # Label only the points that stand apart; the e60 / EMA points pile up near the
        # origin and the footnote explains their markers.
        lab_col = col if col != GREEN else INK_2
        key = (arm, ep, who, fix)
        if key in labelled:
            continue
        labelled.add(key)
        if fix and ep == 'final':
            dy = {'f2': 6, 'f6': -2, 'f7': -10}.get(arm, 0)
            ax.annotate(f'{arm} final', (cos, marg), xytext=(-8, dy), ha='right',
                        textcoords='offset points', fontsize=6.5, color=lab_col)
        elif fix and ep == 'e100' and who != 'ema_net':
            dx, dy, ha = {'f2': (6, 4, 'left'), 'f6': (6, -10, 'left'), 'f7': (-6, 8, 'right')}.get(arm, (6, 0, 'left'))
            ax.annotate(f'{arm} e100 student', (cos, marg), xytext=(dx, dy), ha=ha,
                        textcoords='offset points', fontsize=6.5, color=lab_col)
        elif not fix:
            dy = {'f6': 6, 'f7': -12}.get(arm, 0)
            ax.annotate(f'registered {arm}', (cos, marg), xytext=(0, dy), ha='center',
                        textcoords='offset points', fontsize=6.5, color=lab_col)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('mean cos(embedding, own class weight)')
    ax.set_ylabel('train top-1 with margin 0.4 (1024 clips)')
    ax.grid()
    fin = {k[0]: v for k, v in mw.items() if k[1] == 'final'}
    passed = [r for r, v in fin.items() if v[1] >= 0.5 and v[2] > 0]
    t = (f'{len(passed)} of {len(fin)} warm-up runs end outside the margin trap' if fin
         else 'Margin-trap geometry during the warm-up')
    ax.set_title(t, loc='left', fontsize=11)
    fig.text(0.01, -0.04, 'Filled: warm-up runs (square e60 end of hold, diamond e100 mid-ramp, circle final '
             'best-EMA; small = student). Hollow: registered nl_f6/nl_f7 (../no-logmel diag).',
             fontsize=7.5, color=INK_2)
    save(fig, 'fig3_geometry.png')


# ---------------------------------------------------------------- fig4: AUC per seed
def fig4():
    have = [a for a in ARMS if values(True, a[0], 'dev')]
    if not have:
        print('skip fig4: no mw_* eval CSVs')
        return
    sets = [ds for ds in ('dev', 'eval') if any(values(True, a[0], ds) for a in have)]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.9 * len(sets), 3.9), squeeze=False)
    rng = np.random.default_rng(0)
    short = {'f6': 'TF', 'f7': 'T', 'f2': 'LM', 'f5': 'T+TF'}
    for ax, ds in zip(axes[0], sets):
        for i, (arm, label, col) in enumerate(have):
            for j, fix in enumerate((False, True)):
                v = values(fix, arm, ds)
                if not v:
                    continue
                x = i * 2.6 + j
                a = np.array(list(v.values()))
                ax.scatter(x + rng.uniform(-0.1, 0.1, len(a)), a, s=30, color=col if fix else SURFACE,
                           edgecolor=col, linewidth=1.3, zorder=3)
                ax.plot([x - 0.25, x + 0.25], [a.mean()] * 2, color=col, lw=2, zorder=2)
                ax.annotate(f'{a.mean():.1f}', (x + 0.28, a.mean()), va='center', fontsize=7.5, color=INK_2)
        ax.set_xticks([i * 2.6 + j for i in range(len(have)) for j in (0, 1)],
                      [f'{short[a[0]]}\n{"reg." if j == 0 else "warm-up"}'
                       for a in have for j in (0, 1)], fontsize=7.5)
        ax.set_xlim(-0.55, (len(have) - 1) * 2.6 + 1.85)
        ax.grid(axis='y')
        ax.set_ylabel(f'{ds} AUC (%), eval.py R0, m = 0.4')
    parts = []
    for arm, label, _ in have:
        a, b = values(True, arm, 'dev'), values(False, arm, 'dev')
        if a and b:
            d = np.mean(list(a.values())) - np.mean(list(b.values()))
            parts.append(f'{label.split(" (")[0]} {fmt_signed(d, 1)}')
    fig.suptitle('Dev AUC, warm-up − registered: ' + ', '.join(parts) if parts else 'AUC per seed',
                 x=0.01, ha='left', fontsize=11, y=1.03)
    fig.text(0.01, -0.06, 'Hollow: registered ../no-logmel run (fixed m = 0.4). Filled: --m_warmup 60,120. '
             'Bar: mean over the seeds present. LM = Log-Mel only, the control.', fontsize=7.5, color=INK_2)
    save(fig, 'fig4_auc.png')


# ---------------------------------------------------------------- fig5: verdicts & mechanism split
def fig5():
    arms_req = ('f2', 'f6', 'f7')
    evals = {}
    for arm in arms_req:
        for fix in (False, True):
            for ds in ('dev', 'eval'):
                v = values(fix, arm, ds)
                if len(v) < 2:
                    print(f'skip fig5: insufficient eval_{ds}.csv for {"mw" if fix else "nl"}_{arm}')
                    return
                evals[(fix, arm, ds)] = np.array([v[s] for s in SEEDS if s in v])

    # Load final-epoch probe AUC and last-saved epoch from curve.csv (dev only)
    probes, last_eps = {}, {}
    for arm in arms_req:
        for fix in (False, True):
            p_list, e_list = [], []
            for s in SEEDS:
                pr = table(fix, arm, s, 'probe.csv')
                cv = table(fix, arm, s, 'curve.csv')
                if not pr or not cv:
                    print(f'skip fig5: missing probe.csv/curve.csv for {"mw" if fix else "nl"}_{arm}_s{s}')
                    return
                p_list.append(100 * float(pr[-1]['AUC']))
                e_list.append(int(cv[-1]['epoch']))
            probes[(fix, arm)] = np.array(p_list)
            last_eps[(fix, arm)] = np.array(e_list)

    # Pre-registered contrasts (4-seed means, Welch ±SE)
    contrasts = []
    specs = [
        ('W6 − W2', 'TF trap-specific', 'V1 PASS',
         lambda ds: (evals[(True, 'f6', ds)].mean() - evals[(False, 'f6', ds)].mean()
                     - (evals[(True, 'f2', ds)].mean() - evals[(False, 'f2', ds)].mean()),
                     welch_se(evals[(True, 'f6', ds)], evals[(False, 'f6', ds)],
                              evals[(True, 'f2', ds)], evals[(False, 'f2', ds)]))),
        ('W7 − W2', 'T trap-specific', 'V1 PASS',
         lambda ds: (evals[(True, 'f7', ds)].mean() - evals[(False, 'f7', ds)].mean()
                     - (evals[(True, 'f2', ds)].mean() - evals[(False, 'f2', ds)].mean()),
                     welch_se(evals[(True, 'f7', ds)], evals[(False, 'f7', ds)],
                              evals[(True, 'f2', ds)], evals[(False, 'f2', ds)]))),
        ('W2', 'Log-Mel control', 'neutral',
         lambda ds: (evals[(True, 'f2', ds)].mean() - evals[(False, 'f2', ds)].mean(),
                     welch_se(evals[(True, 'f2', ds)], evals[(False, 'f2', ds)]))),
        ('R1', 'mw_f6 − mw_f2', 'V4 FAIL',
         lambda ds: (evals[(True, 'f6', ds)].mean() - evals[(True, 'f2', ds)].mean(),
                     welch_se(evals[(True, 'f6', ds)], evals[(True, 'f2', ds)]))),
        ('R2', 'mw_f7 − mw_f6', 'T vs TF',
         lambda ds: (evals[(True, 'f7', ds)].mean() - evals[(True, 'f6', ds)].mean(),
                     welch_se(evals[(True, 'f7', ds)], evals[(True, 'f6', ds)]))),
    ]
    by_key = {}
    for key, sub, verdict, fn in specs:
        d_val, d_se = fn('dev')
        e_val, e_se = fn('eval')
        contrasts.append((key, sub, verdict, d_val, d_se, e_val, e_se))
        by_key[key] = {'dev': (d_val, d_se), 'eval': (e_val, e_se)}

    # Data-backed assertions matching pre-registered verdict rules and mechanism split
    assert by_key['W6 − W2']['dev'][0] >= 1.0 and by_key['W6 − W2']['eval'][0] > 0.0
    assert by_key['W7 − W2']['dev'][0] >= 1.0 and by_key['W7 − W2']['eval'][0] > 0.0
    assert abs(by_key['W2']['dev'][0]) < 0.5 and abs(by_key['W2']['eval'][0]) < 0.5
    assert by_key['R1']['dev'][0] < -0.20 and by_key['R1']['eval'][0] < -0.20
    f7_ckpt_gap = probes[(False, 'f7')].mean() - evals[(False, 'f7', 'dev')].mean()
    f6_end_gain = evals[(True, 'f6', 'dev')].mean() - evals[(False, 'f6', 'dev')].mean()
    assert f7_ckpt_gap > 7.0
    assert f6_end_gain > 1.0

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={'width_ratios': [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    # ---- Left panel: forest plot of pre-registered contrasts (dev blue, eval orange)
    ys = np.array([4.3, 3.3, 2.3, 1.0, 0.0])
    axL.axvline(0.0, color=INK, lw=0.85, zorder=1)
    # V1 bar (+1.0) governs the two V1 trap-specific rows; V4 bar (-0.20) governs lower residual block
    axL.plot([1.0, 1.0], [2.78, 4.85], color=INK_2, lw=1.0, ls='--', zorder=1)
    axL.text(1.25, 4.80, 'V1 bar (+1.0)', fontsize=7.5, color=INK_2, ha='left', va='top')
    axL.plot([-0.20, -0.20], [-0.55, 1.55], color=INK_2, lw=1.0, ls=':', zorder=1)
    axL.text(-0.45, -0.48, 'V4 bar (−0.20)', fontsize=7.5, color=INK_2, ha='right', va='bottom')
    axL.axhline(1.65, color=GRID, lw=0.9, ls='-', zorder=0)

    for y, (key, sub, verdict, dv, dse, ev, ese) in zip(ys, contrasts):
        for dy, val, se, col, mk in ((0.14, dv, dse, BLUE, 'o'), (-0.14, ev, ese, ORANGE, 's')):
            axL.errorbar(val, y + dy, xerr=se, fmt=mk, color=col, mfc=col, mec=col,
                         ms=5.2, lw=1.4, capsize=2.6, capthick=1.1, zorder=4)
            txt = fmt_signed(val, 1)
            if val >= 0:
                axL.annotate(txt, (val + se, y + dy), xytext=(4, 0), textcoords='offset points',
                             va='center', ha='left', fontsize=7.5, color=col)
            else:
                axL.annotate(txt, (val - se, y + dy), xytext=(-4, 0), textcoords='offset points',
                             va='center', ha='right', fontsize=7.5, color=col)
        if verdict in ('V1 PASS', 'V4 FAIL', 'neutral'):
            axL.text(18.0, y, verdict, va='center', ha='right', fontsize=7.5,
                     color=INK if verdict != 'neutral' else INK_2,
                     fontweight='bold' if verdict != 'neutral' else 'normal')

    axL.set_yticks(ys)
    axL.set_yticklabels([f'{k}\n({sub})' for k, sub, *_ in contrasts], fontsize=8)
    axL.set_xlim(-12.2, 18.6)
    axL.set_ylim(-0.62, 4.95)
    axL.set_xlabel('Δ overall AUC (pts, 4-seed mean ± Welch SE)')
    axL.grid(axis='x')
    axL.set_title('Pre-registered contrasts: V1 passes, V4 fails', loc='left', fontsize=9.8, color=INK)
    # Minimal inline legend for dev/eval in upper-left whitespace
    axL.plot([], [], 'o-', color=BLUE, ms=5, lw=1.4, label='dev')
    axL.plot([], [], 's-', color=ORANGE, ms=5, lw=1.4, label='eval')
    axL.legend(loc='upper left', fontsize=8, handlelength=1.4, borderaxespad=0.4)

    # ---- Right panel: "two different gains" decomposition (saved model.pth vs ep-300 probe)
    arm_meta = [
        ('f2', 'Log-Mel (f2)\ncontrol', INK_2),
        ('f6', 'TF only (f6)\nend-state gain', ORANGE),
        ('f7', 'T only (f7)\nckpt-selection trap', GREEN),
    ]
    xs_group = np.array([0.0, 2.3, 4.6])
    for x0, (arm, xlab, col) in zip(xs_group, arm_meta):
        lcol = label_colour(col)
        s_nl = evals[(False, arm, 'dev')].mean()
        p_nl = probes[(False, arm)].mean()
        s_mw = evals[(True, arm, 'dev')].mean()
        p_mw = probes[(True, arm)].mean()
        ep_nl = last_eps[(False, arm)].mean()
        ep_mw = last_eps[(True, arm)].mean()

        x_nl_s, x_nl_p = x0 - 0.44, x0 - 0.14
        x_mw_s, x_mw_p = x0 + 0.14, x0 + 0.44

        # Connect saved -> ep-300 within each regime, and bridge nl ep-300 -> mw saved
        axR.plot([x_nl_s, x_nl_p], [s_nl, p_nl], color=col, lw=1.8, ls='-', alpha=0.8, zorder=2)
        axR.plot([x_nl_p, x_mw_s], [p_nl, s_mw], color=MUTED, lw=1.0, ls=':', zorder=1)
        axR.plot([x_mw_s, x_mw_p], [s_mw, p_mw], color=col, lw=1.8, ls='-', zorder=2)

        # Markers: hollow = reg (nl), filled = warm-up (mw); circle = saved model.pth, square = ep-300 probe
        axR.scatter([x_nl_s], [s_nl], s=54, marker='o', color=SURFACE, edgecolor=col, lw=1.6, zorder=4)
        axR.scatter([x_nl_p], [p_nl], s=44, marker='s', color=SURFACE, edgecolor=col, lw=1.5, zorder=4)
        axR.scatter([x_mw_s], [s_mw], s=54, marker='o', color=col, edgecolor=col, lw=1.4, zorder=4)
        axR.scatter([x_mw_p], [p_mw], s=44, marker='s', color=col, edgecolor=col, lw=1.4, zorder=4)

        # Direct value + last-saved-epoch annotations tailored per arm for crisp zero-overlap layout
        if arm == 'f2':
            axR.annotate(f'{s_nl:.1f}\n(ep {ep_nl:.0f})', (x_nl_s, s_nl), xytext=(-2, -16),
                         textcoords='offset points', ha='center', va='top', fontsize=7.2, color=lcol)
            axR.annotate(f'{s_mw:.1f}\n(ep {ep_mw:.0f})', (x_mw_s, s_mw), xytext=(8, 9),
                         textcoords='offset points', ha='center', va='bottom', fontsize=7.2, color=lcol)
            axR.text(x0, s_nl - 5.2, f'Δ saved {fmt_signed(s_mw - s_nl, 1)}',
                     ha='center', va='top', fontsize=7.3, color=INK_2)
        elif arm == 'f6':
            axR.annotate(f'{s_nl:.1f}\n(ep {ep_nl:.0f})', (x_nl_s, s_nl), xytext=(-4, -14),
                         textcoords='offset points', ha='center', va='top', fontsize=7.2, color=lcol)
            axR.annotate(f'{s_mw:.1f}\n(ep {ep_mw:.0f})', (x_mw_s, s_mw), xytext=(8, 8),
                         textcoords='offset points', ha='center', va='bottom', fontsize=7.2, color=lcol)
            axR.annotate(f'{fmt_signed(s_mw - s_nl, 1)} saved\n({fmt_signed(p_mw - p_nl, 1)} end-state)',
                         (x0 + 0.05, p_mw + 4.4), ha='center', va='bottom', fontsize=7.3, color=lcol)
        elif arm == 'f7':
            axR.annotate(f'{s_nl:.1f}\n(ep {ep_nl:.0f})', (x_nl_s, s_nl), xytext=(0, -11),
                         textcoords='offset points', ha='center', va='top', fontsize=7.2, color=lcol)
            axR.annotate(f'{p_nl:.1f}', (x_nl_p, p_nl), xytext=(-4, 7),
                         textcoords='offset points', ha='right', va='bottom', fontsize=7.2, color=lcol)
            axR.annotate(f'{s_mw:.1f}\n(ep {ep_mw:.0f})', (x_mw_s, s_mw), xytext=(10, 8),
                         textcoords='offset points', ha='center', va='bottom', fontsize=7.2, color=lcol)
            # Bracket-like callout for the ~8-pt checkpoint-selection trap
            axR.annotate(f'+{p_nl - s_nl:.1f} pts\nckpt trap',
                         xy=((x_nl_s + x_nl_p) / 2, (s_nl + p_nl) / 2),
                         xytext=(x0 + 0.12, s_nl + 2.2),
                         arrowprops=dict(arrowstyle='->', color=INK_2, lw=0.9, shrinkA=2, shrinkB=4),
                         ha='left', va='center', fontsize=7.3, color=INK, fontweight='bold')
            axR.text(x0 + 0.25, p_mw + 4.9, f'+{p_mw - p_nl:.1f} end-state',
                     ha='center', va='bottom', fontsize=7.2, color=INK_2)

    axR.set_xticks(xs_group)
    axR.set_xticklabels([xlab for _, xlab, _ in arm_meta], fontsize=8)
    axR.set_xlim(-0.95, 5.65)
    axR.set_ylim(64.5, 98.8)
    axR.set_ylabel('dev AUC (%), 4-seed mean')
    axR.grid(axis='y')
    axR.set_title('Two different gains: saved model.pth vs ep-300 probe', loc='left', fontsize=9.8, color=INK)
    # Marker legend in lower-left whitespace
    leg_h = [
        plt.Line2D([], [], marker='o', ls='none', mfc=SURFACE, mec=INK_2, ms=6, lw=1.4, label='reg. model.pth'),
        plt.Line2D([], [], marker='s', ls='none', mfc=SURFACE, mec=INK_2, ms=5.5, lw=1.4, label='reg. ep-300 probe'),
        plt.Line2D([], [], marker='o', ls='none', mfc=INK_2, mec=INK_2, ms=6, label='warm-up model.pth'),
        plt.Line2D([], [], marker='s', ls='none', mfc=INK_2, mec=INK_2, ms=5.5, label='warm-up ep-300 probe'),
    ]
    axR.legend(handles=leg_h, loc='lower left', fontsize=7.4, ncol=1, handletextpad=0.4, borderaxespad=0.4)

    r1_d, r1_e = by_key['R1']['dev'][0], by_key['R1']['eval'][0]
    w6_d, w7_d = by_key['W6 − W2']['dev'][0], by_key['W7 − W2']['dev'][0]
    fig.suptitle(
        f'V1 holds (W6−W2 {fmt_signed(w6_d, 1)}, W7−W2 {fmt_signed(w7_d, 1)} dev), '
        f'V4 fails (R1 {fmt_signed(r1_d, 1)}/{fmt_signed(r1_e, 1)}); '
        f'f7 gains via ckpt selection (~{f7_ckpt_gap:.0f} pts), f6 via end state',
        x=0.01, ha='left', fontsize=10.5, y=1.02)
    fig.text(0.01, -0.05,
             'Left: 4-vs-4 contrasts on eval.py R0 overall AUC with Welch ±SE bars (n=4 seeds: 2040–2043). '
             'Right: paired dev AUC of saved model.pth (circle, annotated with mean last-saved epoch from curve.csv) '
             'vs final-epoch probe.csv (square).',
             fontsize=7.5, color=INK_2)
    save(fig, 'fig5_verdicts_and_mechanism_split.png')


# ---------------------------------------------------------------- fig6: per-machine delta
def fig6():
    arm_specs = [
        ('f6', 'TF only (f6)', ORANGE, +0.24),
        ('f7', 'T only (f7)', GREEN, 0.00),
        ('f2', 'Log-Mel control (f2)', INK_2, -0.24),
    ]
    deltas = {}
    for ds in ('dev', 'eval'):
        for arm, _, _, _ in arm_specs:
            per_m = {m: [] for m in MACHINES}
            for s in SEEDS:
                a_mw = machine_auc(True, arm, s, ds)
                a_nl = machine_auc(False, arm, s, ds)
                if not a_mw or not a_nl:
                    print(f'skip fig6: missing eval_{ds}.csv for {arm}_s{s}')
                    return
                for m in MACHINES:
                    per_m[m].append(a_mw[m] - a_nl[m])
            deltas[(ds, arm)] = {m: np.array(per_m[m]) for m in MACHINES}

    # Assertions backing the per-machine narrative
    assert all(deltas[('dev', 'f6')][m].mean() > 3.5 for m in ('valve', 'slider', 'pump'))
    assert deltas[('dev', 'f6')]['ToyConveyor'].mean() < 0 and deltas[('eval', 'f6')]['ToyConveyor'].mean() < 0
    assert deltas[('eval', 'f6')]['valve'].mean() > 15.0 and deltas[('eval', 'f7')]['slider'].mean() > 20.0

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.7), sharey=True)
    fig.subplots_adjust(wspace=0.14)
    y_base = np.arange(len(MACHINES))[::-1].astype(float)

    for ax, ds in zip(axes, ('dev', 'eval')):
        # Alternating machine row bands for visual grouping
        for idx, yb in enumerate(y_base):
            if idx % 2 == 0:
                ax.axhspan(yb - 0.44, yb + 0.44, color=BAND, alpha=0.55, lw=0, zorder=0)
        # Subtle divider separating stationary trio (valve, slider, pump) from fan, ToyCar, ToyConveyor
        ax.axhline(2.5, color=MUTED, lw=0.8, ls='--', alpha=0.7, zorder=1)
        ax.axvline(0.0, color=INK, lw=0.85, zorder=2)

        for arm, lab, col, dy in arm_specs:
            lcol = label_colour(col)
            for yb, m in zip(y_base, MACHINES):
                vals = deltas[(ds, arm)][m]
                mu = float(vals.mean())
                y = yb + dy
                # Lollipop stem from 0 to mean
                ax.plot([0.0, mu], [y, y], color=col, lw=1.8, alpha=0.85, zorder=3)
                # Individual paired seed dots
                ax.scatter(vals, np.full_like(vals, y), s=18, color=col, alpha=0.45,
                           edgecolor='none', zorder=4)
                # Mean marker
                ax.scatter([mu], [y], s=44, color=col, edgecolor=SURFACE, lw=0.7, zorder=5)
                # Direct value label placed outside the furthest seed dot so it never overlaps dots
                txt = fmt_signed(mu, 1)
                if mu >= 0:
                    x_anchor = max(mu, float(vals.max()))
                    ax.annotate(txt, (x_anchor, y), xytext=(4, 0), textcoords='offset points',
                                ha='left', va='center', fontsize=7.0, color=lcol)
                else:
                    x_anchor = min(mu, float(vals.min()))
                    ax.annotate(txt, (x_anchor, y), xytext=(-4, 0), textcoords='offset points',
                                ha='right', va='center', fontsize=7.0, color=lcol)

        ax.set_xlim(-10.5, 31.0) if ds == 'dev' else ax.set_xlim(-12.5, 34.5)
        ax.set_ylim(-0.55, len(MACHINES) - 0.45)
        ax.set_xlabel(f'{ds} Δ machine AUC (mw − nl, pts)')
        ax.grid(axis='x')
        ax.set_title(f'{ds} set (n = 4 paired seeds)', loc='left', fontsize=9.8, color=INK)

    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels(MACHINES, fontsize=8.8)
    # Group annotations in right margin of dev panel
    axes[0].text(30.3, 5.38, 'stationary', ha='right', va='top', fontsize=7.4, color=INK_2, style='italic')
    axes[0].text(30.3, 2.38, 'other / noisy', ha='right', va='top', fontsize=7.4, color=INK_2, style='italic')

    # Clean horizontal legend on top of right panel
    leg_h = [
        plt.Line2D([], [], marker='o', color=ORANGE, lw=1.8, ms=6, label='TF only (f6)'),
        plt.Line2D([], [], marker='o', color=GREEN, lw=1.8, ms=6, label='T only (f7)'),
        plt.Line2D([], [], marker='o', color=INK_2, lw=1.8, ms=6, label='Log-Mel control (f2)'),
    ]
    axes[1].legend(handles=leg_h, loc='lower right', fontsize=8.0, handlelength=1.6, borderaxespad=0.5)

    f6_v_e = deltas[('eval', 'f6')]['valve'].mean()
    f7_s_e = deltas[('eval', 'f7')]['slider'].mean()
    f6_tc_d = deltas[('dev', 'f6')]['ToyConveyor'].mean()
    f6_tc_e = deltas[('eval', 'f6')]['ToyConveyor'].mean()
    fig.suptitle(
        f'Warm-up gains concentrate in stationary machines (eval valve {fmt_signed(f6_v_e, 1)} f6, '
        f'slider {fmt_signed(f7_s_e, 1)} f7), while ToyConveyor stays noisy/negative ({fmt_signed(f6_tc_d, 1)}/{fmt_signed(f6_tc_e, 1)} f6)',
        x=0.01, ha='left', fontsize=10.3, y=1.01)
    fig.text(0.01, -0.04,
             'Paired per-seed Δ = mw_* − nl_* (small translucent dots) and 4-seed mean (large circle + stem) on '
             'eval.py R0 machine-level AUC. Dashed line separates stationary machines (valve, slider, pump) from fan, ToyCar, ToyConveyor.',
             fontsize=7.5, color=INK_2)
    save(fig, 'fig6_per_machine_delta.png')


# ---------------------------------------------------------------- summary
def summary():
    print('\n== dev / eval AUC (eval.py R0), mean over seeds present')
    print(f'{"arm":24s} {"ds":4s} {"registered":>16s} {"warm-up":>16s} {"delta":>7s}')
    delta = {}
    for arm, label, _ in ARMS:
        for ds in ('dev', 'eval'):
            a, b = values(True, arm, ds), values(False, arm, ds)
            if not a and not b:
                continue
            ma = np.mean(list(a.values())) if a else np.nan
            mb = np.mean(list(b.values())) if b else np.nan
            delta[(arm, ds)] = ma - mb
            print(f'{label:24s} {ds:4s} {mb:10.2f} (n={len(b)}) {ma:10.2f} (n={len(a)}) {ma - mb:+7.2f}')
    for arm in ('f6', 'f7', 'f5'):
        for ds in ('dev', 'eval'):
            if (arm, ds) in delta and ('f2', ds) in delta:
                print(f'W({arm}) - W(f2) {ds}: {delta[(arm, ds)] - delta[("f2", ds)]:+.2f}  '
                      '(decision: >= +1.0 dev, > 0 eval)')
    d = diag_rows()
    fin = sorted((k[0], v) for k, v in d.items() if '_mw_' in k[0] and k[1] == 'final')
    if fin:
        print('\n== mechanism (final best-EMA; pass = acc(margin 0.4) >= 0.5 and cos tgt > 0)')
        for run, (acc, marg, cos) in fin:
            print(f'{run:34s} acc {acc:.3f} acc@0.4 {marg:.3f} cos tgt {cos:+.3f} -> '
                  f'{"PASS" if marg >= 0.5 and cos > 0 else ("TRAPPED" if marg < 0.05 or cos < 0 else "partial")}')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
    summary()
