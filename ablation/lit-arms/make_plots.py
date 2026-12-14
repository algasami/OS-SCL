"""Figures and the summary table for ablation/lit-arms.

Reads scores/ only: each la_<arm>_s<seed>/{eval_dev,eval_eval,probe}.csv here, and the
paired baseline fr_f1_s<seed> from ../fast-recipe/scores via scores_path. Written
before any 300-epoch score existed (README addendum); missing inputs skip a figure.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Prints the summary that run.sh tees to scores/summary.txt.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from scores_path import scores_csv  # noqa: E402

SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
GREEN = '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
SEEDS = (2040, 2041, 2042, 2043)
BASE = ('fr_f1', 'baseline fr_f1', INK_2)
ARMS = [('la_aug', 'aug (wave augmentation)', BLUE),
        ('la_gate', 'gate (TriStat)', ORANGE),
        ('la_eca', 'eca (channel attention)', GREEN)]
D1_DEV, D1_EVAL = 0.20, 0.0
RNG = np.random.default_rng(0)

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def run_name(arm, seed):
    return f'SCLTFSTgramMFN_{arm}_s{seed}'


def rows(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def eval_rows(arm, seed, ds):
    run = run_name(arm, seed)
    local = os.path.join(SCORES, run, f'eval_{ds}.csv')
    if os.path.exists(local):
        return rows(local)
    try:
        return rows(scores_csv(run, ds))
    except Exception:
        return None


def overall(arm, seed, ds, key='AUC'):
    r = eval_rows(arm, seed, ds)
    if not r:
        return None
    for x in r:
        if x['scope'] == 'overall':
            return 100 * float(x[key])
    return None


def machine(arm, seed, ds):
    r = eval_rows(arm, seed, ds)
    return {x['machine']: 100 * float(x['AUC']) for x in r if x['scope'] == 'machine'} if r else None


def by_seed(arm, ds, key='AUC'):
    """{seed: value} for the seeds that have a score."""
    out = {}
    for s in SEEDS:
        v = overall(arm, s, ds, key)
        if v is not None:
            out[s] = v
    return out


def contrast(arm, ds, key='AUC'):
    """Arm − baseline: mean diff, Welch se, bootstrap 95% interval, paired Δs, n."""
    a, b = by_seed(arm, ds, key), by_seed(BASE[0], ds, key)
    if len(a) < 2 or len(b) < 2:
        return None
    A, B = np.array(list(a.values())), np.array(list(b.values()))
    d = A.mean() - B.mean()
    se = np.sqrt(A.var(ddof=1) / len(A) + B.var(ddof=1) / len(B))
    boot = [RNG.choice(A, len(A)).mean() - RNG.choice(B, len(B)).mean() for _ in range(20000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    paired = {s: a[s] - b[s] for s in a if s in b}
    return dict(d=d, se=se, lo=lo, hi=hi, paired=paired, n=len(A), mean=A.mean(), base=B.mean())


def verdict(dev, ev):
    if dev is None or ev is None:
        return 'incomplete'
    if dev['n'] < 4 or ev['n'] < 4:
        return f'incomplete (n={min(dev["n"], ev["n"])})'
    if dev['d'] >= D1_DEV and ev['d'] >= D1_EVAL:
        return 'PASS' + (' (weak: dev interval includes 0)' if dev['lo'] <= 0 else '')
    return 'fail'


def fmt_delta(v, prec=2):
    s = f'{v:+.{prec}f}'
    return s.replace('-', '−')


def save(fig, name):
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.relpath(out, HERE))


# ---------------------------------------------------------------- fig1: per-seed AUC
def fig1_auc():
    series = [BASE] + ARMS
    have = {(a, ds): by_seed(a, ds) for a, _, _ in series for ds in ('dev', 'eval')}
    if not any(have[(a, 'dev')] for a, _, _ in ARMS):
        print('skip fig1: no la_* eval CSVs in scores/')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for ax, ds in zip(axes, ('dev', 'eval')):
        for x, (arm, label, col) in enumerate(series):
            v = list(have[(arm, ds)].values())
            if not v:
                continue
            jit = np.linspace(-0.12, 0.12, len(v))
            base = arm == BASE[0]
            ax.scatter(x + jit, v, s=40, color=SURFACE if base else col, edgecolor=col, lw=1.4, zorder=3)
            m = np.mean(v)
            ax.plot([x - 0.25, x + 0.25], [m, m], color=col, lw=2, zorder=2)
            ax.annotate(f'{m:.2f}', (x + 0.27, m), va='center', fontsize=8, color=INK)
        ax.set_xticks(range(len(series)), [f'{s[1].split(" (")[0]}\n(n={len(have[(s[0], ds)])})' for s in series])
        ax.set_xlim(-0.5, len(series) - 0.3)
        ax.grid(axis='y')
        ax.set_title(f'{ds} set', loc='left', fontsize=9.5)
    axes[0].set_ylabel("overall AUC (%), eval.py's score (R0)")
    b_dev = np.mean(list(have[(BASE[0], 'dev')].values())) if have[(BASE[0], 'dev')] else None
    a_dev = np.mean(list(have[('la_aug', 'dev')].values())) if have[('la_aug', 'dev')] else None
    if b_dev is not None and a_dev is not None:
        title = f'aug separates on dev ({fmt_delta(a_dev - b_dev)} vs fr_f1); gate and eca stay flat on dev'
    else:
        title = 'Each arm against the fast-recipe paper model (bar = mean, dots = seeds 2040–2043)'
    fig.suptitle(title, x=0.06, ha='left', fontsize=10.5)
    fig.text(0.06, -0.03, 'Hollow = baseline fr_f1 (../fast-recipe). Bar = 4-seed mean; dots = seeds 2040–2043.',
             fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig1_auc.png')


# ---------------------------------------------------------------- fig2: contrasts vs the D1 bar
def fig2_contrasts():
    c = {(a, ds): contrast(a, ds) for a, _, _ in ARMS for ds in ('dev', 'eval')}
    if not any(c.values()):
        print('skip fig2: no arm has 2+ scored seeds')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2), sharey=True)
    passed = []
    for ax, ds, bar in zip(axes, ('dev', 'eval'), (D1_DEV, D1_EVAL)):
        for y, (arm, label, col) in enumerate(reversed(ARMS)):
            r = c[(arm, ds)]
            if not r:
                continue
            ax.plot([r['lo'], r['hi']], [y, y], color=col, lw=1.2, zorder=2)
            ax.plot([r['d'] - r['se'], r['d'] + r['se']], [y, y], color=col, lw=4, alpha=0.45, zorder=2,
                    solid_capstyle='butt')
            ax.scatter([r['d']], [y], s=46, color=col, edgecolor=SURFACE, lw=1.2, zorder=3)
            ax.scatter(list(r['paired'].values()), [y + 0.22] * len(r['paired']), s=12, color=col, alpha=0.7,
                       marker='|', zorder=3)
            ax.annotate(fmt_delta(r['d']), (r['hi'], y), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=8, color=INK)
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.axvline(bar, color=INK, lw=1.0, ls=(0, (4, 3)))
        ax.set_ylim(-0.5, len(ARMS) - 0.2)          # headroom above the top arm's paired ticks
        ax.annotate(f'D1 bar {fmt_delta(bar)}', (bar, len(ARMS) - 0.3), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=7.5, color=INK)
        ax.set_yticks(range(len(ARMS)), [a[1] for a in reversed(ARMS)])
        ax.grid(axis='x')
        ax.set_xlabel(f'{ds} AUC − fr_f1 (points)')
        ax.set_title(f'{ds} set', loc='left', fontsize=9.5)
    for arm, label, _ in ARMS:
        if verdict(c[(arm, 'dev')], c[(arm, 'eval')]).startswith('PASS'):
            passed.append(label.split(' (')[0])
    n = min((r['n'] for r in c.values() if r), default=0)
    t = (f'{len(passed)} of 3 arms pass D1' + (f': {", ".join(passed)}' if passed else '')) if n == 4 \
        else f'Arm − baseline so far (n={n}; D1 needs all 4 seeds)'
    fig.suptitle(t, x=0.06, ha='left', fontsize=10.5, y=1.04)
    fig.text(0.06, -0.08, 'Dot = mean difference; thick bar = ±1 Welch se; thin line = bootstrap 95%; '
             'ticks above = the four seed-paired Δs. Dashed = D1 bar (dev ≥ +0.20 and eval ≥ 0).',
             fontsize=7.5, color=INK_2)
    save(fig, 'fig2_contrasts.png')


# ---------------------------------------------------------------- fig3: per-machine Δ
def fig3_machines():
    deltas = {}
    for arm, _, _ in ARMS:
        for ds in ('dev', 'eval'):
            a = [machine(arm, s, ds) for s in SEEDS]
            b = [machine(BASE[0], s, ds) for s in SEEDS]
            a, b = [x for x in a if x], [x for x in b if x]
            if len(a) >= 2 and b:
                deltas[(arm, ds)] = [np.mean([x[m] for x in a]) - np.mean([x[m] for x in b]) for m in MACH]
    if not deltas:
        print('skip fig3: per-machine inputs missing')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True)
    w = 0.26
    for ax, ds in zip(axes, ('dev', 'eval')):
        for k, (arm, label, col) in enumerate(ARMS):
            if (arm, ds) not in deltas:
                continue
            x = np.arange(len(MACH)) + (k - 1) * w
            ax.bar(x, deltas[(arm, ds)], width=w - 0.03, color=col, label=label, zorder=2)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(range(len(MACH)), MACH, fontsize=8)
        ax.grid(axis='y')
        ax.set_title(f'{ds} set', loc='left', fontsize=9.5)
    axes[0].set_ylabel('machine AUC, arm − fr_f1 (points, mean of seeds)')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper right', ncol=3, fontsize=7.5, bbox_to_anchor=(0.99, 0.945))
    if ('la_aug', 'dev') in deltas and ('la_aug', 'eval') in deltas:
        tc_idx = MACH.index('ToyCar')
        d_dev_tc = deltas[('la_aug', 'dev')][tc_idx]
        d_ev_tc = deltas[('la_aug', 'eval')][tc_idx]
        title = (f'Per-machine Δ: aug gains on dev ToyCar ({fmt_delta(d_dev_tc)}) '
                 f'but drops on eval ToyCar ({fmt_delta(d_ev_tc)})')
    else:
        title = 'Where each arm moves the score, by machine type'
    fig.suptitle(title, x=0.06, y=1.01, ha='left', fontsize=10.5)
    fig.text(0.06, -0.02, 'ToyConveyor seed noise is > 4 points; a per-machine bar under ~1 point '
             'is not resolvable at n=4.', fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.01, 1, 0.90))
    save(fig, 'fig3_machines.png')


# ---------------------------------------------------------------- fig4: probe curves
def probe(arm, seed):
    run = run_name(arm, seed)
    local = os.path.join(SCORES, run, 'probe.csv')
    if not os.path.exists(local):
        try:
            local = os.path.join(os.path.dirname(scores_csv(run, 'dev')), 'probe.csv')
        except Exception:
            return None
    r = rows(local)
    return [x for x in r if x.get('AUC')] if r else None


def fig4_probe():
    have = {a: [p for p in (probe(a, s) for s in SEEDS) if p] for a, _, _ in [BASE] + ARMS}
    if not any(have[a] for a, _, _ in ARMS):
        print('skip fig4: no la_* probe.csv')
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharey=True)
    for ax, (arm, label, col) in zip(axes, ARMS):
        for p in have[BASE[0]]:
            ax.plot([int(x['epoch']) + 1 for x in p], [100 * float(x['AUC']) for x in p], color=MUTED, lw=1.0,
                    ls=(0, (4, 2)), zorder=2)
        for p in have[arm]:
            ax.plot([int(x['epoch']) + 1 for x in p], [100 * float(x['AUC']) for x in p], color=col, lw=1.4,
                    zorder=3)
        ax.set_ylim(90, 96.6)
        ax.set_xlim(100, 305)
        ax.set_xlabel('epoch')
        ax.grid(axis='y')
        ax.set_title(f'{label} (n={len(have[arm])})', loc='left', fontsize=9.5, color=col if col != GREEN else INK)
    axes[0].set_ylabel('dev AUC (%) of the EMA net, probed every 5 epochs')
    fig.suptitle('aug separates from fr_f1 by epoch ~175; gate and eca track the baseline',
                 x=0.06, ha='left', fontsize=10.5)
    fig.text(0.06, -0.03, 'Solid = arm; dashed grey = baseline fr_f1. Diagnostic only: the probe scores the dev test '
             'set and is never used for selection.', fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig4_probe.png')


# ---------------------------------------------------------------- summary
def summary():
    print('\n== R0 overall, arm − fr_f1 (mean diff, Welch se, bootstrap 95%, paired by seed)')
    for key in ('AUC', 'pAUC'):
        for arm, label, _ in ARMS:
            for ds in ('dev', 'eval'):
                r = contrast(arm, ds, key)
                if not r:
                    print(f'{key:4s} {label:28s} {ds:4s} -- not enough seeds')
                    continue
                pd = ' '.join(f'{v:+.2f}' for v in r['paired'].values())
                print(f'{key:4s} {label:28s} {ds:4s} {r["mean"]:.2f} vs {r["base"]:.2f}  '
                      f'{r["d"]:+.2f} (se {r["se"]:.2f}) [{r["lo"]:+.2f}, {r["hi"]:+.2f}]  paired {pd}  n={r["n"]}')
    print('\n== D1 (dev ≥ +0.20 and eval ≥ 0, AUC, 4-seed means)')
    for arm, label, _ in ARMS:
        print(f'{label:28s} {verdict(contrast(arm, "dev"), contrast(arm, "eval"))}')


# ---------------------------------------------------------------- D2: aug on fresh seeds
REP_SEEDS = (2044, 2045, 2046, 2047)
R1_DEV, R2_EVAL = 0.20, 0.0


def seeds_of(arm, seeds, ds, key='AUC'):
    return [v for v in (overall(arm, s, ds, key) for s in seeds) if v is not None]


def boot_ci(a, b, n=20000):
    a, b = np.array(a), np.array(b)
    d = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


def fig5_replication():
    base = {ds: seeds_of(BASE[0], SEEDS, ds) for ds in ('dev', 'eval')}
    st1 = {ds: seeds_of('la_aug', SEEDS, ds) for ds in ('dev', 'eval')}
    rep = {ds: seeds_of('la_aug', REP_SEEDS, ds) for ds in ('dev', 'eval')}
    if any(len(v[ds]) < 4 for v in (base, st1, rep) for ds in ('dev', 'eval')):
        print('skip fig5_replication: D2 scores incomplete')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    groups = [('baseline fr_f1\nseeds 2040–43', base, INK_2, True),
              ('aug, stage 1\nseeds 2040–43', st1, BLUE, False),
              ('aug, replication\nseeds 2044–47', rep, BLUE, False)]
    for ax, ds in zip(axes, ('dev', 'eval')):
        b = np.mean(base[ds])
        bar, name = (b + R1_DEV, 'R1 bar (base +0.20)') if ds == 'dev' else (b + R2_EVAL, 'R2 bar (base +0.00)')
        ax.axhline(bar, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.annotate(name, (2.68, bar), va='bottom', ha='right', fontsize=7.5, color=INK,
                    xytext=(0, 3), textcoords='offset points')
        if ds == 'dev':
            ax.axhline(95.71, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
            ax.annotate('paper 95.71', (-0.45, 95.71), va='bottom', ha='left', fontsize=7.5, color=INK_2,
                        xytext=(0, 2), textcoords='offset points')
        for x, (label, g, col, hollow) in enumerate(groups):
            v = np.array(g[ds])
            jit = np.linspace(-0.12, 0.12, len(v))
            ax.scatter(x + jit, v, s=40, color=SURFACE if hollow else col, edgecolor=col, lw=1.4, zorder=3)
            m = v.mean()
            ax.plot([x - 0.25, x + 0.25], [m, m], color=col, lw=2, zorder=2)
            txt = f'{m:.2f}' if hollow else f'{m:.2f} ({fmt_delta(m - b)})'
            # the base mean sits on the R2 line (base +0.00): label it just below
            ax.annotate(txt, (x + 0.28, m), va='top' if hollow else 'center', fontsize=8, color=INK,
                        xytext=(0, -3 if hollow else 0), textcoords='offset points',
                        bbox=dict(boxstyle='square,pad=0.1', fc=SURFACE, ec='none'), zorder=4)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_xlim(-0.5, 2.75)
        ax.grid(axis='y')
        ax.set_title(f'{ds} set', loc='left', fontsize=9.5)
    axes[0].set_ylabel("overall AUC (%), eval.py's score (R0)")
    d_dev = np.mean(rep['dev']) - np.mean(base['dev'])
    d_ev = np.mean(rep['eval']) - np.mean(base['eval'])
    fig.suptitle(f"Fresh seeds repeat aug's dev gain ({fmt_delta(d_dev)}) but not its eval gain ({fmt_delta(d_ev)})",
                 x=0.06, ha='left', fontsize=10.5)
    fig.text(0.06, -0.04, 'Bar = mean of 4 seeds; labels give mean and Δ vs fr_f1. Dashed = the pre-registered '
             'replication bars (R1 dev Δ ≥ +0.20, R2 eval Δ ≥ 0).', fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig5_replication.png')


# ---------------------------------------------------------------- fig6: S1' vs paper (concise headline + cross-study)
PAPER_REF = [
    ('dev', 'AUC', 'dev AUC (%)', 95.71),
    ('dev', 'pAUC', 'dev pAUC (%)', 90.23),
    ('dev', 'mAUC', 'dev mAUC (%)', 91.23),
    ('eval', 'mean_AUC_pAUC', 'eval mean(AUC, pAUC) (%)', 93.22),
]


def load_confirm_n4_s1p():
    """Optional cross-study reference: N4 single-model S1′ mean from ../confirm-seeds/scores/summary.csv."""
    p = os.path.normpath(os.path.join(HERE, '..', 'confirm-seeds', 'scores', 'summary.csv'))
    r = rows(p)
    if not r:
        return None
    n4_runs = {f'SCLTFSTgramMFN_cs_relu_max_s{s}' for s in (2028, 2029, 2030, 2031)}
    out = {}
    for ds, col, _, _ in PAPER_REF:
        vals = [float(x[col]) for x in r if x['system'] in n4_runs and x['rule'] == 'S1p' and x['dataset'] == ds]
        if len(vals) == 4:
            out[(ds, col)] = float(np.mean(vals))
    return out if len(out) == len(PAPER_REF) else None


def fig6_s1p_vs_paper():
    s1p_path = os.path.join(SCORES, 's1p.csv')
    s1p_rows = rows(s1p_path)
    if not s1p_rows:
        print('skip fig6_s1p_vs_paper: scores/s1p.csv missing')
        return
    groups = [
        ('fr_f1', 'fr_f1\n(base)', [run_name('fr_f1', s) for s in SEEDS], INK_2),
        ('la_gate', 'gate\n(40–43)', [run_name('la_gate', s) for s in SEEDS], ORANGE),
        ('la_eca', 'eca\n(40–43)', [run_name('la_eca', s) for s in SEEDS], GREEN),
        ('la_aug_st1', 'aug st1\n(40–43)', [run_name('la_aug', s) for s in SEEDS], BLUE),
        ('la_aug_rep', 'aug rep\n(44–47)', [run_name('la_aug', s) for s in REP_SEEDS], BLUE),
    ]
    data = {}
    for key, _, run_list, _ in groups:
        for rule in ('S0', 'S1p'):
            for ds, col, _, _ in PAPER_REF:
                vals = [float(x[col]) for x in s1p_rows
                        if x['run'] in run_list and x['rule'] == rule and x['dataset'] == ds]
                if len(vals) < 4:
                    print(f'skip fig6_s1p_vs_paper: incomplete {key} {rule} {ds} {col}')
                    return
                data[(key, rule, ds, col)] = np.array(vals)

    # Assertions backing the headline claim
    rep_dev_clears = [int(np.sum(data[('la_aug_rep', 'S1p', ds, col)] > ref))
                      for ds, col, _, ref in PAPER_REF if ds == 'dev']
    rep_ev_clear = int(np.sum(data[('la_aug_rep', 'S1p', 'eval', 'mean_AUC_pAUC')] > 93.22))
    st1_all_clears = [int(np.sum(data[('la_aug_st1', 'S1p', ds, col)] > ref))
                      for ds, col, _, ref in PAPER_REF]
    assert all(c == 4 for c in rep_dev_clears), f'expected 4/4 fresh aug seeds > paper dev, got {rep_dev_clears}'
    assert rep_ev_clear == 3, f'expected 3/4 fresh aug seeds > paper eval, got {rep_ev_clear}'
    assert all(c == 4 for c in st1_all_clears), f'expected 4/4 stage-1 aug seeds > paper, got {st1_all_clears}'
    for key, _, _, _ in groups:
        for ds, col, _, _ in PAPER_REF:
            assert data[(key, 'S1p', ds, col)].mean() > data[(key, 'S0', ds, col)].mean()

    n4_ref = load_confirm_n4_s1p()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.1))
    dx = 0.16

    for ax, (ds, col, label, pref) in zip(axes.flat, PAPER_REF):
        all_v = np.concatenate([data[(k, r, ds, col)] for k, _, _, _ in groups for r in ('S0', 'S1p')])
        ymin = min(all_v.min(), pref, n4_ref[(ds, col)] if n4_ref else pref)
        ymax = max(all_v.max(), pref, n4_ref[(ds, col)] if n4_ref else pref)
        span = ymax - ymin
        y_lo = ymin - 0.12 * span
        y_hi = ymax + 0.34 * span      # clean headroom for aligned S1′ mean + pass-count header
        ax.set_ylim(y_lo, y_hi)

        # Reference lines (achromatic), stopping cleanly at the dedicated right label margin
        n4_v = n4_ref[(ds, col)] if n4_ref else None
        ax.plot([-0.55, 4.42], [pref, pref], color=INK, lw=1.05, ls=(0, (5, 3)), zorder=1)
        paper_above = True if (n4_v is None or pref >= n4_v) else False
        close_refs = n4_v is not None and abs(pref - n4_v) < 0.09 * span
        ax.annotate(f'paper {pref:.2f}', (4.46, pref), ha='left',
                    va=('bottom' if paper_above else 'top') if close_refs else 'center',
                    xytext=(0, (1 if paper_above else -1) if close_refs else 0),
                    textcoords='offset points', fontsize=7.4, color=INK, zorder=5)
        if n4_v is not None:
            ax.plot([-0.55, 4.42], [n4_v, n4_v], color=MUTED, lw=0.95, ls=(0, (1.5, 2)), zorder=1)
            n4_above = not paper_above
            ax.annotate(f'N4 S1′ {n4_v:.2f}', (4.46, n4_v), ha='left',
                        va=('bottom' if n4_above else 'top') if close_refs else 'center',
                        xytext=(0, (1 if n4_above else -1) if close_refs else 0),
                        textcoords='offset points', fontsize=7.2, color=INK_2, zorder=5)

        # Visual divider between Stage-1 arms and fresh D2 replication
        ax.axvline(3.5, color=GRID, lw=0.9, ls=':', zorder=0)

        for x, (key, _, _, col_c) in enumerate(groups):
            v0 = data[(key, 'S0', ds, col)]
            v1 = data[(key, 'S1p', ds, col)]
            m0, m1 = v0.mean(), v1.mean()
            jit = np.linspace(-0.045, 0.045, len(v0))

            # Connector showing R0 -> S1′ lift
            ax.plot([x - dx, x + dx], [m0, m1], color=col_c, lw=1.1, alpha=0.55, zorder=2)

            # R0 (S0): hollow circles + thinner mean bar
            ax.scatter(x - dx + jit, v0, s=26, color=SURFACE, edgecolor=col_c, lw=1.2, zorder=3)
            ax.plot([x - dx - 0.09, x - dx + 0.09], [m0, m0], color=col_c, lw=1.5, ls=(0, (2, 1.5)), zorder=4)

            # S1′: filled circles + bold mean bar
            ax.scatter(x + dx + jit, v1, s=30, color=col_c, edgecolor=SURFACE, lw=0.5, zorder=3)
            ax.plot([x + dx - 0.11, x + dx + 0.11], [m1, m1], color=col_c, lw=2.3, zorder=4)

            # Aligned header readout in dark ink (ensures high contrast for aqua eca too)
            n_pass = int(np.sum(v1 > pref))
            ax.text(x, ymax + 0.24 * span, f'{m1:.2f}', ha='center', va='top', fontsize=8.0,
                    fontweight='bold' if m1 > pref else 'normal', color=INK,
                    bbox=dict(boxstyle='square,pad=0.06', fc=SURFACE, ec='none'))
            ax.text(x, ymax + 0.12 * span, f'{n_pass}/4', ha='center', va='top', fontsize=7.2,
                    color=INK if n_pass == 4 else INK_2,
                    bbox=dict(boxstyle='square,pad=0.04', fc=SURFACE, ec='none'))

        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[1] for g in groups], fontsize=8.2)
        ax.set_xlim(-0.55, 5.45)
        ax.grid(axis='y')
        ax.set_title(label, loc='left', fontsize=9.5, fontweight='bold')

    # Compact inline key (hollow vs filled, dark ink)
    handles = [
        plt.Line2D([0], [0], marker='o', color='none', markerfacecolor=SURFACE, markeredgecolor=INK_2,
                   markeredgewidth=1.3, markersize=5.5, label='R0 / S0 (hollow, left)'),
        plt.Line2D([0], [0], marker='o', color='none', markerfacecolor=INK_2, markeredgecolor=SURFACE,
                   markeredgewidth=0.5, markersize=6.0, label='S1′ (filled, right; top numbers = S1′ mean & seeds > paper)'),
    ]
    fig.legend(handles=handles, loc='upper right', ncol=2, fontsize=7.8, bbox_to_anchor=(0.99, 0.965))
    fig.suptitle(
        f'Under S1′, aug clears all 3 paper dev targets on {min(rep_dev_clears)}/4 fresh seeds '
        f'and eval on {rep_ev_clear}/4',
        x=0.04, y=1.005, ha='left', fontsize=10.8, fontweight='bold')
    n4_note = (' Dotted grey = confirm-seeds N4 single-model S1′ mean (n=4).' if n4_ref else '')
    fig.text(0.04, -0.015,
             'Source: scores/s1p.csv (n=4 seeds per group). Horizontal bars = group means; line links R0 → S1′ mean. '
             'Dashed black = paper single-model targets.' + n4_note,
             fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.01, 1, 0.945))
    save(fig, 'fig6_s1p_vs_paper.png')


# ---------------------------------------------------------------- fig7: aug per-machine replication (diagnostic)
def fig7_aug_machine_replication():
    base_m = {}
    for ds in ('dev', 'eval'):
        bm = [machine(BASE[0], s, ds) for s in SEEDS]
        if any(x is None for x in bm):
            print('skip fig7_aug_machine_replication: fr_f1 per-machine scores missing')
            return
        base_m[ds] = {m: float(np.mean([x[m] for x in bm])) for m in MACH}

    stages = [
        ('Stage 1 (seeds 2040–43)', SEEDS),
        ('Stage 2 fresh replication (seeds 2044–47)', REP_SEEDS),
    ]
    deltas = {}
    for st_idx, (_, seeds) in enumerate(stages):
        for ds in ('dev', 'eval'):
            runs = [machine('la_aug', s, ds) for s in seeds]
            if any(x is None for x in runs):
                print('skip fig7_aug_machine_replication: la_aug per-machine scores missing')
                return
            deltas[(st_idx, ds)] = {m: np.array([x[m] - base_m[ds][m] for x in runs]) for m in MACH}

    # Assertions backing the systematic ToyCar sign-flip claim
    tc_dev_all = np.concatenate([deltas[(0, 'dev')]['ToyCar'], deltas[(1, 'dev')]['ToyCar']])
    tc_ev_all = np.concatenate([deltas[(0, 'eval')]['ToyCar'], deltas[(1, 'eval')]['ToyCar']])
    assert np.all(tc_dev_all > 0), f'expected all 8 aug seeds > 0 on dev ToyCar, got {tc_dev_all}'
    assert np.all(tc_ev_all < 0), f'expected all 8 aug seeds < 0 on eval ToyCar, got {tc_ev_all}'

    tc_d0, tc_d1 = deltas[(0, 'dev')]['ToyCar'].mean(), deltas[(1, 'dev')]['ToyCar'].mean()
    tc_e0, tc_e1 = deltas[(0, 'eval')]['ToyCar'].mean(), deltas[(1, 'eval')]['ToyCar'].mean()

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True)
    tc_idx = MACH.index('ToyCar')
    dx = 0.17

    all_vals = np.concatenate([deltas[(i, ds)][m] for i in (0, 1) for ds in ('dev', 'eval') for m in MACH])
    y_lo = min(all_vals.min() - 0.95, -4.15)
    y_hi = max(all_vals.max() + 1.55, 6.45)

    for st_idx, (ax, (st_title, _)) in enumerate(zip(axes, stages)):
        ax.set_ylim(y_lo, y_hi)
        ax.set_yticks([-4, -2, 0, 2, 4])
        # Subtle highlight behind ToyCar
        ax.axvspan(tc_idx - 0.44, tc_idx + 0.44, color=GRID, alpha=0.45, zorder=0)
        ax.axhline(0, color=INK_2, lw=0.9, zorder=1)

        for x, m in enumerate(MACH):
            for ds, col, off in (('dev', BLUE, -dx), ('eval', ORANGE, dx)):
                vals = deltas[(st_idx, ds)][m]
                mean_v = float(vals.mean())
                jit = np.linspace(-0.045, 0.045, len(vals))
                # Faint lollipop bar from 0 to mean makes direction unmistakable
                ax.bar(x + off, mean_v, width=0.22, color=col, alpha=0.16, zorder=1)
                ax.scatter(x + off + jit, vals, s=30, color=col, edgecolor=SURFACE, lw=0.55, zorder=3)
                ax.plot([x + off - 0.12, x + off + 0.12], [mean_v, mean_v], color=col, lw=2.3, zorder=4)

            # Aligned top mean strip above the highest y-gridline (zero collision)
            md = float(deltas[(st_idx, 'dev')][m].mean())
            me = float(deltas[(st_idx, 'eval')][m].mean())
            ax.text(x, y_hi - 0.18, fmt_delta(md), ha='center', va='top', fontsize=7.7,
                    fontweight='bold' if m == 'ToyCar' else 'normal', color=BLUE)
            ax.text(x, y_hi - 0.72, fmt_delta(me), ha='center', va='top', fontsize=7.7,
                    fontweight='bold' if m == 'ToyCar' else 'normal', color=ORANGE)

        # Direct callout for ToyCar sign-flip inside the highlighted column
        ax.annotate('4/4 > 0', (tc_idx - dx, deltas[(st_idx, 'dev')]['ToyCar'].max()),
                    xytext=(0, 5), textcoords='offset points', ha='center', va='bottom',
                    fontsize=7.2, fontweight='bold', color=INK)
        ax.annotate('4/4 < 0', (tc_idx + dx, deltas[(st_idx, 'eval')]['ToyCar'].min()),
                    xytext=(0, -5), textcoords='offset points', ha='center', va='top',
                    fontsize=7.2, fontweight='bold', color=INK)

        ax.set_xticks(range(len(MACH)))
        ax.set_xticklabels(MACH, fontsize=8.4)
        ax.set_xlim(-0.72 if st_idx == 0 else -0.52, len(MACH) - 0.45)
        ax.grid(axis='y')
        ax.set_title(st_title, loc='left', fontsize=9.5, fontweight='bold')

    axes[0].set_ylabel('machine AUC Δ: la_aug − fr_f1 mean (points)')
    # Row key for the aligned top mean readout
    axes[0].text(-0.68, y_hi - 0.18, 'dev:', ha='left', va='top', fontsize=7.3, color=INK_2)
    axes[0].text(-0.68, y_hi - 0.72, 'eval:', ha='left', va='top', fontsize=7.3, color=INK_2)

    handles = [
        plt.Line2D([0], [0], marker='o', color=BLUE, lw=2.0, markersize=5.5, label='dev (left bar & dots)'),
        plt.Line2D([0], [0], marker='o', color=ORANGE, lw=2.0, markersize=5.5, label='eval (right bar & dots)'),
    ]
    fig.legend(handles=handles, loc='upper right', ncol=2, fontsize=8.0, bbox_to_anchor=(0.99, 0.965))
    fig.suptitle(
        f"ToyCar's dev ({fmt_delta(tc_d0)} / {fmt_delta(tc_d1)}) vs eval ({fmt_delta(tc_e0)} / {fmt_delta(tc_e1)}) "
        f"sign-flip repeats across all 8 aug seeds",
        x=0.04, y=1.01, ha='left', fontsize=10.6, fontweight='bold')
    fig.text(0.04, -0.02,
             'Each dot = one la_aug seed minus the 4-seed fr_f1 machine mean (unpaired); solid bar = 4-seed mean Δ; '
             'top numbers = mean Δ per machine. ToyCar dev (id_01–04) gains on 8/8 seeds while eval (id_05–07) '
             'drops on 8/8 — motivating ablation/aug-ops.',
             fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.94))
    save(fig, 'fig7_aug_machine_replication.png')


def summary_d2():
    b_dev, b_ev = seeds_of(BASE[0], SEEDS, 'dev'), seeds_of(BASE[0], SEEDS, 'eval')
    r_dev, r_ev = seeds_of('la_aug', REP_SEEDS, 'dev'), seeds_of('la_aug', REP_SEEDS, 'eval')
    if min(len(b_dev), len(b_ev), len(r_dev), len(r_ev)) < 4:
        print('\n== D2: replication incomplete')
        return
    print('\n== D2: aug on fresh seeds 2044–2047 vs fr_f1 2040–2043 (R0, unpaired)')
    for ds in ('dev', 'eval'):
        for key in ('AUC', 'pAUC'):
            b = seeds_of(BASE[0], SEEDS, ds, key)
            r = seeds_of('la_aug', REP_SEEDS, ds, key)
            p = seeds_of('la_aug', SEEDS, ds, key) + r
            se = np.sqrt(np.var(r, ddof=1) / len(r) + np.var(b, ddof=1) / len(b))
            lo, hi = boot_ci(r, b)
            plo, phi = boot_ci(p, b)
            print(f'{key:4s} {ds:4s} rep {np.mean(r):.2f} vs {np.mean(b):.2f}  {np.mean(r) - np.mean(b):+.2f} '
                  f'(se {se:.2f}) [{lo:+.2f}, {hi:+.2f}]  seeds {" ".join(f"{x:.2f}" for x in r)}  |  '
                  f'pooled n=8 {np.mean(p) - np.mean(b):+.2f} [{plo:+.2f}, {phi:+.2f}]')
    p_dev = seeds_of('la_aug', SEEDS, 'dev') + r_dev
    r1 = np.mean(r_dev) - np.mean(b_dev) >= R1_DEV
    r2 = np.mean(r_ev) - np.mean(b_ev) >= R2_EVAL
    r3 = boot_ci(p_dev, b_dev)[0] > 0
    print(f'R1 dev Δ ≥ +0.20: {"holds" if r1 else "fails"}   R2 eval Δ ≥ 0: {"holds" if r2 else "fails"}   '
          f'R3 pooled dev interval excludes 0: {"holds" if r3 else "fails"}')
    print(f'adopt aug (R1 and R2): {"YES" if r1 and r2 else "NO"}')


if __name__ == '__main__':
    fig1_auc()
    fig2_contrasts()
    fig3_machines()
    fig4_probe()
    fig5_replication()
    fig6_s1p_vs_paper()
    fig7_aug_machine_replication()
    summary()
    summary_d2()
