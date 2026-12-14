"""Figures for synthesis/fresh-confirm. Reads scores/ only; a figure whose inputs are missing is skipped.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base):
    make_plots.py                      the fresh scores (scores/*.csv, written by `run.sh score`)
    make_plots.py --src scores/dryrun_p1 --out <dir>
                                       layout check on the dry run (phase-1 seeds, all seen); never commit these

Colour: dev = blue, eval = orange, as in ../final. Everything seen in phase 1 is grey.
The paper's numbers are dotted ink lines. X1 uses external pretraining and says so on the axis.
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'ablation'))
from scores_path import scores_csv  # noqa: E402

ARGS = dict(zip(sys.argv[1::2], sys.argv[2::2]))
SRC = os.path.join(HERE, ARGS.get('--src', 'scores'))
REF = os.path.join(HERE, 'scores', 'dryrun_p1')           # this scorer on phase-1 seeds 2040-2043
P1 = os.path.join(HERE, '..', 'single-final', 'scores')   # phase-1 single networks, 8 seeds
GE_MEMBERS = os.path.join(HERE, '..', 'grand-ensemble', 'scores', 'members.csv')
SB_SCORES = os.path.join(HERE, '..', '..', 'ablation', 'spectrum-branch', 'scores')
PLOTS = ARGS.get('--out', os.path.join(HERE, 'plots'))
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
COL = {'dev': BLUE, 'eval': ORANGE}
MACH = ['fan', 'pump', 'slider', 'valve', 'ToyCar', 'ToyConveyor']
PAPER = {'dev': 92.97, 'eval': 93.22}                     # Amean; ../final/PUBLISHED.md
PAPER_F2 = {'dev_AUC': 95.71, 'dev_pAUC': 90.23, 'dev_mAUC': 91.23, 'eval_Amean': 93.22}
P1_SEEDS = [f'SCLTFSTgramMFN_ao_nogain_s{s}' for s in range(2040, 2048)]
RULE_LABEL = {'R0': 'R0\n(eval.py)', 'C1': 'C1', 'C1T': 'C1ᵀ\n(final rule)'}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.join(os.path.relpath(PLOTS, HERE), name))


def sg(x):
    return f'{x:+.2f}'.replace('-', '−')


def paper_line(ax, ds, what):
    """The paper's Amean as a dotted line, labelled in the right margin so it never sits on a dot."""
    ax.axhline(PAPER[ds], color=INK, lw=1, ls=':', zorder=1)
    ax.annotate(f'paper,\n{what}\n{PAPER[ds]:.2f}', (1.0, PAPER[ds]), xycoords=('axes fraction', 'data'),
                xytext=(4, -1), textcoords='offset points', va='top', fontsize=7.6, color=INK_2,
                annotation_clip=False)


def spread(n, width):
    """Deterministic horizontal offsets for n dots that share a category."""
    return np.zeros(1) if n == 1 else np.linspace(-width / 2, width / 2, n)


def dots(ax, x, ys, colour, width=0.16, size=34, label=None, z=3):
    ys = np.sort(np.asarray(ys, float))
    ax.scatter(x + spread(len(ys), width), ys, s=size, color=colour, edgecolor=SURFACE, linewidth=1.0,
               zorder=z, label=label)
    ax.plot([x - width * 0.8, x + width * 0.8], [ys.mean()] * 2, color=colour, lw=2, solid_capstyle='round',
            zorder=z - 1)
    return ys.mean()


def title(fig, head, sub, y=1.0):
    fig.text(0.01, y + 0.075, head, fontsize=11.5, fontweight='bold', ha='left', va='bottom')
    fig.text(0.01, y + 0.005, sub, fontsize=8.8, color=INK_2, ha='left', va='bottom')


def p1_single(ds, rule):
    """Phase-1 per-seed Amean of the 8 ao_nogain networks under one rule, or None."""
    if rule == 'R0':
        out = []
        for r in P1_SEEDS:
            try:
                rows = read(scores_csv(r, ds))
            except FileNotFoundError:
                return None
            o = [x for x in rows or [] if x['scope'] == 'overall']
            if not o:
                return None
            out.append(50 * (float(o[0]['AUC']) + float(o[0]['pAUC'])))
        return out
    rows = read(os.path.join(P1, 'metrics_stageB.csv' if ds == 'dev' else 'metrics_eval.csv'))
    if not rows:
        return None
    out = [float(x['Amean']) for x in rows
           if x['dataset'] == ds and x['rule'] == rule and x['machine'] == 'overall' and x['system'] in P1_SEEDS]
    return out if len(out) == len(P1_SEEDS) else None


def is_g(run):
    return '_nogain_' in run


# ------------------------------------------------------------------ fig 1: single networks, seed by seed
def fig1_single():
    S, D = read(os.path.join(SRC, 'single.csv')), read_json(os.path.join(SRC, 'decisions.json'))
    if not S or not D:
        return print('skip fig1 (no single.csv / decisions.json)')
    rules, GAP = ['R0', 'C1', 'C1T'], 1.4
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True)
    means = {}
    for ax, ds in zip(axes, ('dev', 'eval')):
        for i, rule in enumerate(rules):
            old = p1_single(ds, rule)
            new = [float(x['Amean']) for x in S if x['dataset'] == ds and x['rule'] == rule and is_g(x['run'])]
            if old:
                dots(ax, i * GAP - 0.2, old, MUTED, size=26, label='phase 1, 8 seeds (seen)' if i == 0 else None)
            means[(ds, rule)] = dots(ax, i * GAP + 0.2, new, COL[ds], label=f'fresh, {len(new)} seeds' if i == 0 else None)
            ax.annotate(f'{means[(ds, rule)]:.2f}', (i * GAP + 0.2 + 0.15, means[(ds, rule)]), xytext=(4, 0),
                        textcoords='offset points', va='center', fontsize=8.5, color=INK)
        bar = D['F1'][f'bar_{ds}']
        ax.plot([2 * GAP - 0.42, 2 * GAP + 0.95], [bar] * 2, color=INK, lw=1.2, ls=(0, (4, 2)))
        ax.annotate(f'F1 bar\n{bar:.2f}', (1.0, bar), xycoords=('axes fraction', 'data'), xytext=(4, 1),
                    textcoords='offset points', va='bottom', fontsize=7.6, color=INK_2, annotation_clip=False)
        paper_line(ax, ds, 'one run')
        ax.set_xticks([i * GAP for i in range(len(rules))])
        ax.set_xticklabels([RULE_LABEL[r] for r in rules])
        ax.set_xlim(-0.5, 2 * GAP + 0.95)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.set_title('dev test set' if ds == 'dev' else 'eval test set', loc='left', fontsize=9.5, color=INK_2)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, handletextpad=0.2)
    axes[0].set_ylabel('Amean = (AUC + pAUC) / 2, %')
    f1 = D['F1']
    verdict = 'holds' if f1['passed'] else 'does not hold'
    title(fig, f"F1 {verdict}: fresh single networks under C1ᵀ average {f1['dev']:.2f} on dev and "
               f"{f1['eval']:.2f} on eval",
          'One dot per network, the short line is the mean. The dashed line is the frozen non-inferiority bar '
          'for the C1ᵀ mean.')
    fig.tight_layout(w_pad=4.5)
    save(fig, 'fig1_single_seeds.png')


# ------------------------------------------------------------------ fig 2: the three ensembles
def fig2_ensembles():
    E, D = read(os.path.join(SRC, 'ensembles.csv')), read_json(os.path.join(SRC, 'decisions.json'))
    if not E or not D:
        return print('skip fig2 (no ensembles.csv / decisions.json)')
    ref = read(os.path.join(REF, 'ensembles.csv')) if os.path.abspath(SRC) != os.path.abspath(REF) else None
    names = ['G4', 'GS8', 'X1']
    n_s = D['F4'].get('n_S', 4)
    lab = ['G4\n4 nogain', f'GS8\n4 nogain + {n_s} spec', 'X1\nGS8 + 3 BEATs*']

    def val(rows, sysname, ds):
        return next(float(x['Amean']) for x in rows if x['system'] == sysname and x['dataset'] == ds
                    and x['machine'] == 'all')

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    for ax, ds in zip(axes, ('dev', 'eval')):
        ys = [val(E, n, ds) for n in names]
        if ref:
            ax.scatter(np.arange(3) - 0.14, [val(ref, n, ds) for n in names], s=46, marker='D', facecolor=SURFACE,
                       edgecolor=MUTED, linewidth=1.5, zorder=3, label='same build, phase-1 seeds 2040–43 (seen)')
        ax.scatter(np.arange(3) + (0.14 if ref else 0), ys, s=64, color=COL[ds], edgecolor=SURFACE, linewidth=1.0,
                   zorder=4, label='fresh seeds 2060–63')
        for i, y in enumerate(ys):
            ax.annotate(f'{y:.2f}', (i + (0.14 if ref else 0), y), xytext=(8, 0), textcoords='offset points',
                        va='center', fontsize=8.5)
        paper_line(ax, ds, 'one net')
        ax.set_xticks(range(3))
        ax.set_xticklabels(lab)
        ax.set_xlim(-0.5, 2.6)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.set_title('dev test set' if ds == 'dev' else 'eval test set', loc='left', fontsize=9.5, color=INK_2)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8, handletextpad=0.2)
    axes[0].set_ylabel('Amean, %')
    f4, f6 = D['F4'], D['F6']
    title(fig, f"Fresh ensembles on eval: GS8 − G4 = {sg(f4['delta']['eval'])} "
               f"[{sg(f4['eval_ci'][0])}, {sg(f4['eval_ci'][1])}],  X1 − GS8 = {sg(f6['delta']['eval'])} "
               f"[{sg(f6['eval_ci'][0])}, {sg(f6['eval_ci'][1])}]",
          'Brackets: 95 % bootstrap over test clips, these networks held fixed. * BEATs = external pretraining; '
          'the BEATs networks are the phase-1 ones.')
    fig.tight_layout(w_pad=4.5)
    save(fig, 'fig2_ensembles.png')


# ------------------------------------------------------------------ fig 3: F4b, member type at equal size
def fig3_f4b():
    F, D = read(os.path.join(SRC, 'f4b_subsets.csv')), read_json(os.path.join(SRC, 'decisions.json'))
    if not F or not D or 'F4b' not in D:
        return print('skip fig3 (no f4b_subsets.csv)')
    same = os.path.abspath(SRC) == os.path.abspath(REF)
    Fr, Dr = (None, None) if same else (read(os.path.join(REF, 'f4b_subsets.csv')),
                                        read_json(os.path.join(REF, 'decisions.json')))
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    rng = np.random.RandomState(0)
    for i, ds in enumerate(('dev', 'eval')):
        groups = [(i + 0.2 if Fr else i, F, D, COL[ds], 'fresh seeds')]
        if Fr:
            groups.insert(0, (i - 0.2, Fr, Dr, MUTED, 'phase-1 seeds (seen)'))
        for x, rows, dec, colour, name in groups:
            d = np.array([float(r['delta_vs_G4']) for r in rows if r['dataset'] == ds])
            ax.scatter(x + rng.uniform(-0.11, 0.11, len(d)), d, s=16, color=colour, alpha=0.75, edgecolor='none',
                       zorder=3)
            ax.plot([x - 0.15, x + 0.15], [d.mean()] * 2, color=colour, lw=2.2, solid_capstyle='round', zorder=4)
            ax.scatter([x], [dec['F4']['delta'][ds]], s=70, marker='D', facecolor=SURFACE, edgecolor=INK,
                       linewidth=1.4, zorder=5)
            ax.annotate(f"{name}\n{int((d > 0).sum())} of {len(d)} above", (x, ax.get_ylim()[0]), xytext=(0, 4),
                        textcoords='offset points', ha='center', va='bottom', fontsize=7.8, color=INK_2)
    ax.axhline(0, color=INK, lw=1)
    ax.annotate('G4\n(4 nogain)', (1.0, 0), xycoords=('axes fraction', 'data'), xytext=(4, 0),
                textcoords='offset points', va='center', fontsize=7.8, color=INK_2, annotation_clip=False)
    ax.scatter([], [], s=16, color=INK_2, label='one 2 nogain + 2 spec subset (4 networks)')
    ax.plot([], [], color=INK_2, lw=2.2, label='mean of the 36 subsets')
    ax.scatter([], [], s=70, marker='D', facecolor=SURFACE, edgecolor=INK, linewidth=1.4,
               label='GS8 (8 networks)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8, handletextpad=0.3,
              columnspacing=1.2)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.16 * (hi - lo), hi)
    for t in ax.texts[:-1]:
        t.xy = (t.xy[0], ax.get_ylim()[0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.1f}'.replace('-', '−')))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['dev test set', 'eval test set'])
    ax.set_xlim(-0.52, 1.52)
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.set_ylabel('Amean minus G4, points')
    b = D['F4b']
    title(fig, f"At equal size, mixing in spec networks moves Amean by {sg(b['dev']['mean_delta'])} on dev and "
               f"{sg(b['eval']['mean_delta'])} on eval",
          'Each dot swaps two of the four nogain networks for two spec networks. The 36 subsets share networks, '
          'so they are not independent.', y=1.0)
    fig.tight_layout()
    save(fig, 'fig3_f4b_type_vs_count.png')


# ------------------------------------------------------------------ fig 4: where fresh differs, by machine
def fig4_machines():
    M, ref = read(os.path.join(SRC, 'single_machines.csv')), read(os.path.join(P1, 'summary.csv'))
    if not M or not ref:
        return print('skip fig4 (no single_machines.csv or phase-1 summary.csv)')
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    worst = (0.0, '', '')
    for k, ds in enumerate(('dev', 'eval')):
        for j, mm in enumerate(MACH):
            base = [float(x['Amean_mean8']) for x in ref if x['dataset'] == ds and x['rule'] == 'C1T'
                    and x['machine'] == mm]
            new = [float(x['Amean']) for x in M if x['dataset'] == ds and x['rule'] == 'C1T' and x['machine'] == mm
                   and is_g(x['run'])]
            if not base or not new:
                continue
            d = np.array(new) - base[0]
            y = j + (-0.17 if k == 0 else 0.17)
            ax.scatter(d, [y] * len(d), s=18, color=COL[ds], alpha=0.45, edgecolor='none', zorder=3)
            ax.scatter([d.mean()], [y], s=62, color=COL[ds], edgecolor=SURFACE, linewidth=1.0, zorder=4,
                       label=('dev' if k == 0 else 'eval') + ': mean of the fresh seeds' if j == 0 else None)
            if abs(d.mean()) > abs(worst[0]):
                worst = (d.mean(), mm, ds)
    ax.scatter([], [], s=18, color=INK_2, alpha=0.6, label='one fresh network')
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(MACH)))
    ax.set_yticklabels(MACH)
    ax.invert_yaxis()
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    ax.set_xlabel('C1ᵀ Amean minus the phase-1 mean of 8 seeds, points')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8, handletextpad=0.3)
    title(fig, f'By machine type, the largest shift of the fresh mean is {sg(worst[0])} ({worst[1]}, {worst[2]})',
          'Single networks under C1ᵀ. Zero is the phase-1 mean for that machine type and test set.')
    fig.tight_layout()
    save(fig, 'fig4_machines.png')


# ------------------------------------------------------------------ fig 5: fc_spec regression diagnostic
def fig5_spec_diag():
    M = read(os.path.join(SRC, 'single_machines.csv'))
    if not M:
        return print('skip fig5 (no single_machines.csv)')
    fc_runs = sorted({x['run'] for x in M if '_spec_' in x['run']})
    if not fc_runs:
        return print('skip fig5 (no spec runs in single_machines.csv)')
    ge_rows = read(GE_MEMBERS)
    sb_rows = [x for x in ge_rows if x['type'] == 'S'] if ge_rows else None

    def load_runs_series(base_dir, run_names, fname, xcol, ycol, scale=1.0):
        out = {}
        for r in run_names:
            rows = read(os.path.join(base_dir, r, fname))
            if not rows:
                continue
            xs = np.array([int(row[xcol]) for row in rows], dtype=float)
            ys = np.array([float(row[ycol]) * scale for row in rows], dtype=float)
            out[r] = (xs, ys)
        return out

    sb_names = [f'SCLTFSTgramMFN_sb_spec_s{s}' for s in range(2040, 2044)]
    fc_curves = load_runs_series(SRC, fc_runs, 'curve.csv', 'epoch', 'valid_loss')
    fc_probes = load_runs_series(SRC, fc_runs, 'probe.csv', 'epoch', 'valve_AUC', scale=100.0)
    sb_curves = load_runs_series(SB_SCORES, sb_names, 'curve.csv', 'epoch', 'valid_loss')
    sb_probes = load_runs_series(SB_SCORES, sb_names, 'probe.csv', 'epoch', 'valve_AUC', scale=100.0)
    has_right = bool(fc_curves or fc_probes)

    is_fresh = os.path.abspath(SRC) != os.path.abspath(REF)
    if has_right:
        fig = plt.figure(figsize=(10.8, 4.7))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.08],
                              wspace=0.26, hspace=0.22)
        ax_l = fig.add_subplot(gs[:, 0])
        ax_rt = fig.add_subplot(gs[0, 1])
        ax_rb = fig.add_subplot(gs[1, 1], sharex=ax_rt)
    else:
        fig, ax_l = plt.subplots(figsize=(6.4, 4.2))

    # Left panel: per-machine S1' AUC of fresh fc_spec vs Phase-1 sb_spec (dev & eval)
    deltas = {}
    for k, ds in enumerate(('dev', 'eval')):
        for j, mm in enumerate(MACH):
            fc_vals = np.array([float(x['AUC']) for x in M
                                if x['run'] in fc_runs and x['dataset'] == ds
                                and x['rule'] == 'S1p' and x['machine'] == mm])
            if not len(fc_vals):
                continue
            y = j + (-0.18 if k == 0 else 0.18)
            if sb_rows:
                sb_vals = np.array([float(x[f'{mm}_AUC']) for x in sb_rows if x['dataset'] == ds])
                sb_mean = sb_vals.mean()
                d_fc = fc_vals - sb_mean
                d_sb = sb_vals - sb_mean
                ax_l.scatter(d_sb, [y] * len(d_sb), s=18, facecolor=SURFACE, edgecolor=MUTED,
                             linewidth=0.9, zorder=2,
                             label='Phase-1 sb_spec seed (around 0)' if (k == 0 and j == 0) else None)
                ax_l.scatter(d_fc, [y] * len(d_fc), s=22, color=COL[ds], alpha=0.42, edgecolor='none', zorder=3)
                ax_l.scatter([d_fc.mean()], [y], s=64, color=COL[ds], edgecolor=SURFACE, linewidth=1.0, zorder=4,
                             label=f'{ds}: fc_spec mean' if j == 0 else None)
                deltas[(ds, mm)] = (d_fc.mean(), fc_vals.mean(), sb_mean)
            else:
                ax_l.scatter(fc_vals, [y] * len(fc_vals), s=22, color=COL[ds], alpha=0.42, edgecolor='none', zorder=3)
                ax_l.scatter([fc_vals.mean()], [y], s=64, color=COL[ds], edgecolor=SURFACE, linewidth=1.0, zorder=4,
                             label=f'{ds}: fc_spec mean' if j == 0 else None)
                deltas[(ds, mm)] = (fc_vals.mean(), fc_vals.mean(), None)

    if sb_rows:
        ax_l.axvline(0, color=INK, lw=1.0, zorder=1)
        ax_l.set_xlim(-4.15, 1.35)
        ax_l.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.0f}'.replace('-', '−')))
        ax_l.set_xlabel("S1′ AUC minus Phase-1 sb_spec mean (4 seeds), points")
        ax_l.set_title("Per-machine S1′ AUC shift: fresh fc_spec vs Phase-1 sb_spec", loc='left',
                       fontsize=9.3, color=INK_2)
        # Direct labels on the key drops
        for (ds, mm), (dx, dy, va) in {
            ('dev', 'valve'): (0, 6, 'bottom'),
            ('eval', 'valve'): (0, -8, 'top'),
            ('eval', 'slider'): (0, -8, 'top'),
            ('dev', 'pump'): (0, 6, 'bottom'),
        }.items():
            if (ds, mm) in deltas:
                j = MACH.index(mm)
                y = j + (-0.18 if ds == 'dev' else 0.18)
                ax_l.annotate(sg(deltas[(ds, mm)][0]), (deltas[(ds, mm)][0], y),
                              xytext=(dx, dy), textcoords='offset points',
                              ha='center', va=va, fontsize=7.9, color=INK)
        if is_fresh:
            assert deltas[('dev', 'valve')][0] < -1.5, 'expected large dev valve drop on fc_spec'
            assert deltas[('eval', 'valve')][0] < -1.0, 'expected large eval valve drop on fc_spec'
            assert deltas[('eval', 'slider')][0] < -0.4, 'expected eval slider drop on fc_spec'
    else:
        ax_l.set_xlabel("S1′ AUC, %")
        ax_l.set_title("Per-machine S1′ AUC: fresh fc_spec", loc='left', fontsize=9.3, color=INK_2)

    ax_l.scatter([], [], s=22, color=INK_2, alpha=0.5, edgecolor='none', label='fresh fc_spec seed')
    ax_l.set_yticks(range(len(MACH)))
    ax_l.set_yticklabels(MACH)
    ax_l.invert_yaxis()
    ax_l.set_ylim(len(MACH) - 0.35, -0.65)
    ax_l.grid(axis='x')
    ax_l.set_axisbelow(True)
    ax_l.legend(loc='upper center', bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.8,
                handletextpad=0.3, columnspacing=1.0)

    # Right panels: EMA valid_loss (curve.csv) & dev valve_AUC (probe.csv) over epochs 100..300
    fc_end_loss, sb_end_loss = [], []
    if has_right:
        for r, (xs, ys) in sb_curves.items():
            m = xs >= 100
            ax_rt.plot(xs[m], ys[m], color=MUTED, lw=1.25, ls='--', alpha=0.85, zorder=2)
            sb_end_loss.append(ys[-1])
        for r, (xs, ys) in fc_curves.items():
            m = xs >= 100
            ax_rt.plot(xs[m], ys[m], color=BLUE, lw=1.45, alpha=0.9, zorder=3)
            ax_rt.scatter([xs[-1]], [ys[-1]], s=14, color=BLUE, zorder=4)
            fc_end_loss.append(ys[-1])
        if is_fresh and fc_end_loss:
            assert max(fc_end_loss) < 0.35, f'fc_spec valid_loss did not converge: {fc_end_loss}'
        ax_rt.set_yscale('log')
        ax_rt.set_ylim(0.24, 9.2)
        ax_rt.set_yticks([0.3, 0.5, 1.0, 2.0, 5.0])
        ax_rt.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f'{v:.1f}' if v < 1 else f'{int(v)}'))
        ax_rt.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax_rt.tick_params(axis='y', which='minor', length=0)
        ax_rt.set_ylabel('valid loss', fontsize=8.5)
        ax_rt.set_title('EMA valid loss converges normally (curve.csv)', loc='left', fontsize=9.1, color=INK_2)
        ax_rt.grid(axis='y')
        ax_rt.set_axisbelow(True)
        plt.setp(ax_rt.get_xticklabels(), visible=False)
        if fc_end_loss:
            note = f'final loss:\nfresh {min(fc_end_loss):.2f}–{max(fc_end_loss):.2f}'
            if sb_end_loss:
                note += f'\nPhase 1 {min(sb_end_loss):.2f}–{max(sb_end_loss):.2f}'
            ax_rt.text(0.98, 0.92, note, transform=ax_rt.transAxes, ha='right', va='top',
                       fontsize=7.8, color=INK_2)

        # Bottom-right: probe dev valve_AUC
        sb_end_v = []
        for r, (xs, ys) in sb_probes.items():
            m = xs >= 100
            ax_rb.plot(xs[m], ys[m], color=MUTED, lw=1.25, ls='--', alpha=0.85, zorder=2)
            sb_end_v.append(ys[-1])
        fc_end_v = {}
        for r, (xs, ys) in fc_probes.items():
            m = xs >= 100
            ax_rb.plot(xs[m], ys[m], color=BLUE, lw=1.45, alpha=0.9, zorder=3)
            fc_end_v[r.split('_')[-1]] = ys[-1]

        ax_rb.set_xlim(96, 358)
        ax_rb.set_xticks([100, 150, 200, 250, 300])
        ax_rb.set_ylim(89.8, 100.8)
        ax_rb.set_yticks([90, 92, 94, 96, 98, 100])
        ax_rb.set_xlabel('epoch', fontsize=8.5)
        ax_rb.set_ylabel('valve AUC, %', fontsize=8.5)
        ax_rb.set_title('Dev valve AUC diverges across seeds (probe.csv)', loc='left', fontsize=9.1, color=INK_2)
        ax_rb.grid(axis='y')
        ax_rb.set_axisbelow(True)

        # Direct right-edge seed labels
        if sb_end_v:
            ax_rb.text(304, max(sb_end_v) + 0.15, f'sb 2040–43 ({min(sb_end_v):.1f}–{max(sb_end_v):.1f})',
                       va='center', ha='left', fontsize=7.5, color=INK_2)
        if 's2063' in fc_end_v:
            ax_rb.text(304, fc_end_v['s2063'] - 0.35, f"s2063 ({fc_end_v['s2063']:.1f})",
                       va='center', ha='left', fontsize=7.5, color=INK)
        if 's2061' in fc_end_v:
            ax_rb.text(304, fc_end_v['s2061'], f"s2061 ({fc_end_v['s2061']:.1f})",
                       va='center', ha='left', fontsize=7.5, color=INK)
        if 's2060' in fc_end_v and 's2062' in fc_end_v:
            ymid = 0.5 * (fc_end_v['s2060'] + fc_end_v['s2062'])
            ax_rb.text(304, ymid, f"s2060/62 ({ymid:.1f})",
                       va='center', ha='left', fontsize=7.5, color=INK)

        ax_rb.plot([], [], color=BLUE, lw=1.5, label='fresh fc_spec (s2060–63)')
        if sb_curves or sb_probes:
            ax_rb.plot([], [], color=MUTED, lw=1.3, ls='--', label='Phase-1 sb_spec (s2040–43)')
        ax_rb.legend(loc='upper center', bbox_to_anchor=(0.45, -0.34), ncol=2, fontsize=7.8,
                     handletextpad=0.4, columnspacing=1.0)

    if sb_rows and ('dev', 'valve') in deltas and ('eval', 'valve') in deltas:
        dv_d, ev_d = deltas[('dev', 'valve')][0], deltas[('eval', 'valve')][0]
        es_d = deltas[('eval', 'slider')][0]
        head = (f"Fresh spec networks drop on valve ({sg(dv_d)} dev, {sg(ev_d)} eval) and eval slider "
                f"({sg(es_d)}) despite normal loss")
        sub = ("Optimization converges identically to Phase-1 sb_spec (final EMA valid loss 0.29–0.33 vs "
               "0.28–0.31), pointing to recipe variance rather than broken runs.")
    else:
        head = "Fresh spec networks show wide valve variance despite normal loss convergence"
        sub = "Per-machine S1′ AUC and training curves for fresh fc_spec seeds."
    title(fig, head, sub, y=0.96)
    fig.subplots_adjust(top=0.88, bottom=0.19)
    save(fig, 'fig5_spec_regression_diag.png')


# ------------------------------------------------------------------ fig 6: ensemble machines & F2 joint criterion
def fig6_ens_and_f2():
    E = read(os.path.join(SRC, 'ensembles.csv'))
    S = read(os.path.join(SRC, 'single.csv'))
    D = read_json(os.path.join(SRC, 'decisions.json'))
    if not E or not S or not D:
        return print('skip fig6 (no ensembles.csv / single.csv / decisions.json)')

    is_fresh = os.path.abspath(SRC) != os.path.abspath(REF)
    rows_m = MACH + ['all']
    labels_m = MACH + ['overall']

    def eval_e(sysname, ds, mm):
        return next(float(x['Amean']) for x in E
                    if x['system'] == sysname and x['dataset'] == ds and x['machine'] == mm)

    gs_d = {(ds, mm): eval_e('GS8', ds, mm) - eval_e('G4', ds, mm) for ds in ('dev', 'eval') for mm in rows_m}
    x1_d = {(ds, mm): eval_e('X1', ds, mm) - eval_e('GS8', ds, mm) for ds in ('dev', 'eval') for mm in rows_m}

    if is_fresh:
        assert gs_d[('eval', 'pump')] > 0 and gs_d[('eval', 'fan')] > 0
        assert gs_d[('eval', 'valve')] < 0 and gs_d[('eval', 'ToyConveyor')] < 0 and gs_d[('eval', 'slider')] < 0
        assert x1_d[('eval', 'ToyCar')] > 2.0

    # Shared physical point scale between GS8-G4 ([-0.80, 1.55], span 2.35) and X1-GS8 ([-0.80, 2.95], span 3.75)
    fig = plt.figure(figsize=(11.8, 4.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.35, 3.75, 0.45, 3.55], wspace=0.10)
    ax_gs = fig.add_subplot(gs[0, 0])
    ax_x1 = fig.add_subplot(gs[0, 1], sharey=ax_gs)
    ax_f2 = fig.add_subplot(gs[0, 3])

    bar_h = 0.32
    for ax, dmap, xlim, xticks, ptitle in [
        (ax_gs, gs_d, (-0.82, 1.53), [-0.5, 0.0, 0.5, 1.0, 1.5], 'GS8 − G4 (Δ Amean, pts)'),
        (ax_x1, x1_d, (-0.82, 2.93), [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5], 'X1 − GS8 (Δ Amean, pts)*'),
    ]:
        for j, mm in enumerate(rows_m):
            for k, ds in enumerate(('dev', 'eval')):
                v = dmap[(ds, mm)]
                y = j + (-0.17 if k == 0 else 0.17)
                ax.barh(y, v, height=bar_h, color=COL[ds], alpha=0.88 if mm != 'all' else 1.0,
                        edgecolor='none', zorder=3,
                        label=('dev' if k == 0 else 'eval') if (ax is ax_gs and j == 0) else None)
                if abs(v) >= 0.015 or mm == 'all':
                    ha = 'left' if v >= 0 else 'right'
                    dx = 3 if v >= 0 else -3
                    ax.annotate(sg(v), (v, y), xytext=(dx, 0), textcoords='offset points',
                                ha=ha, va='center', fontsize=7.1,
                                fontweight='bold' if mm == 'all' else 'normal', color=INK)
        ax.axvline(0, color=INK, lw=0.95, zorder=4)
        ax.axhline(5.5, color=GRID, lw=1.0, ls='--', zorder=1)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f'{v:g}'.replace('-', '−')))
        ax.grid(axis='x')
        ax.set_axisbelow(True)
        ax.set_title(ptitle, loc='left', fontsize=9.1, color=INK_2)

    ax_gs.set_yticks(range(len(rows_m)))
    ax_gs.set_yticklabels(labels_m)
    ax_gs.get_yticklabels()[-1].set_fontweight('bold')
    ax_gs.invert_yaxis()
    ax_gs.set_ylim(len(rows_m) - 0.35, -0.65)
    plt.setp(ax_x1.get_yticklabels(), visible=False)
    ax_gs.legend(loc='upper center', bbox_to_anchor=(1.15, -0.14), ncol=2, fontsize=8.0, handletextpad=0.35)

    # Right panel: F2 4-metric joint criterion vs paper per fresh seed (R0 vs C1T)
    g_runs = sorted({x['run'] for x in S if is_g(x['run'])})
    metrics = [
        ('dev_AUC', 'dev', 'AUC', 'dev AUC\n(> 95.71)'),
        ('dev_pAUC', 'dev', 'pAUC', 'dev pAUC\n(> 90.23)'),
        ('dev_mAUC', 'dev', 'mAUC', 'dev mAUC\n(> 91.23)'),
        ('eval_Amean', 'eval', 'Amean', 'eval Amean\n(> 93.22)'),
    ]
    markers = ['o', 's', '^', 'D']
    offsets = spread(len(g_runs), 0.16)

    def seed_margins(rule):
        out = {}
        for r in g_runs:
            vals = []
            for key, ds, col, _ in metrics:
                row = next(x for x in S if x['run'] == r and x['dataset'] == ds and x['rule'] == rule)
                vals.append(float(row[col]) - PAPER_F2[key])
            out[r] = np.array(vals)
        return out

    m_r0, m_c1t = seed_margins('R0'), seed_margins('C1T')
    pass_all_c1t = sum(bool(np.all(v > 0)) for v in m_c1t.values())
    pass_all_r0 = sum(bool(np.all(v > 0)) for v in m_r0.values())
    assert pass_all_c1t == D['F2_C1T']['seeds_above_all4']
    assert pass_all_r0 == D['F2_R0']['seeds_above_all4']
    if is_fresh:
        assert pass_all_c1t == 4 and pass_all_r0 == 1

    ax_f2.axhspan(-1.35, 0, color='#f3f0ec', alpha=0.85, zorder=0)
    ax_f2.axhline(0, color=INK, lw=1.05, ls=':', zorder=2)
    ax_f2.annotate('paper', (1.0, 0), xycoords=('axes fraction', 'data'), xytext=(4, 0),
                   textcoords='offset points', va='center', fontsize=7.6, color=INK_2, annotation_clip=False)

    xs_base = np.arange(len(metrics), dtype=float)
    for idx, r in enumerate(g_runs):
        mk = markers[idx % len(markers)]
        xs = xs_base + offsets[idx]
        # R0 (achromatic baseline)
        yr = m_r0[r]
        ax_f2.plot(xs, yr, color=MUTED, lw=1.15, ls='--', alpha=0.85, zorder=3)
        for xi, yi in zip(xs, yr):
            if yi > 0:
                ax_f2.scatter([xi], [yi], s=36, marker=mk, facecolor=MUTED, edgecolor=SURFACE,
                              linewidth=0.8, zorder=4)
            else:
                ax_f2.scatter([xi], [yi], s=38, marker=mk, facecolor=SURFACE, edgecolor=INK_2,
                              linewidth=1.25, zorder=5)
        # C1T (Slot 3 Aqua, paired with dark-ink direct labels)
        yc = m_c1t[r]
        ax_f2.plot(xs, yc, color=AQUA, lw=1.6, alpha=0.92, zorder=4)
        ax_f2.scatter(xs, yc, s=42, marker=mk, facecolor=AQUA, edgecolor=SURFACE, linewidth=0.8, zorder=5)

    # Per-metric pass counts in dark ink
    for i, (key, _, _, _) in enumerate(metrics):
        nc = sum(m_c1t[r][i] > 0 for r in g_runs)
        nr = sum(m_r0[r][i] > 0 for r in g_runs)
        ax_f2.text(i, 2.74, f'{nc}/{len(g_runs)}', ha='center', va='center',
                   fontsize=7.8, fontweight='bold', color=INK)
        ax_f2.text(i, -1.14, f'{nr}/{len(g_runs)}', ha='center', va='center',
                   fontsize=7.8, color=INK_2)
    ax_f2.text(-0.56, 2.74, 'C1ᵀ:', ha='left', va='center', fontsize=7.6, fontweight='bold', color=INK)
    ax_f2.text(-0.56, -1.14, 'R0:', ha='left', va='center', fontsize=7.6, color=INK_2)

    # Call out the tiny R0 s2061 pAUC miss (-0.004) in clear space below the point
    if is_fresh:
        for idx, r in enumerate(g_runs):
            if m_r0[r][1] <= 0 and abs(m_r0[r][1]) < 0.05:
                ax_f2.annotate(f'{m_r0[r][1]:+.3f}'.replace('-', '−'), (1 + offsets[idx], m_r0[r][1]),
                               xytext=(-6, -24), textcoords='offset points', ha='center', va='top',
                               fontsize=7.2, color=INK_2,
                               arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.75))

    ax_f2.set_xticks(range(len(metrics)))
    ax_f2.set_xticklabels([m[3] for m in metrics], fontsize=8.0)
    ax_f2.set_xlim(-0.62, 3.45)
    ax_f2.set_ylim(-1.35, 3.0)
    ax_f2.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_f2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f'{v:.1f}'.replace('-', '−')))
    ax_f2.set_ylabel('margin vs paper, points', fontsize=8.5)
    ax_f2.grid(axis='y')
    ax_f2.set_axisbelow(True)
    ax_f2.set_title(f'F2 joint pass (all 4 > paper): C1ᵀ {pass_all_c1t}/{len(g_runs)}, '
                    f'R0 {pass_all_r0}/{len(g_runs)}', loc='left', fontsize=9.1, color=INK_2)

    ax_f2.plot([], [], color=AQUA, lw=1.7, marker='o', markersize=5, label='C1ᵀ (all pass)')
    ax_f2.plot([], [], color=MUTED, lw=1.2, ls='--', marker='o', markersize=5, label='R0 (filled = pass)')
    ax_f2.scatter([], [], s=34, marker='o', facecolor=SURFACE, edgecolor=INK_2, lw=1.2, label='miss (≤ paper)')
    ax_f2.legend(loc='upper center', bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=7.6,
                 handletextpad=0.3, columnspacing=0.8)

    head = (f"Eval ensemble gains concentrate on ToyCar (X1 {sg(x1_d[('eval', 'ToyCar')])}) while GS8 cancels; "
            f"C1ᵀ clears F2 on {pass_all_c1t}/{len(g_runs)} seeds vs {pass_all_r0}/{len(g_runs)} for R0")
    sub = ("Left: per-machine Δ Amean on a shared point scale (* BEATs external, Phase-1 weights). "
           "Right: fresh seeds (shapes = s2060–63) relative to paper F2 thresholds; shaded = below paper.")
    title(fig, head, sub, y=0.96)
    fig.subplots_adjust(top=0.87, bottom=0.19)
    save(fig, 'fig6_ensemble_machines_and_f2.png')


if __name__ == '__main__':
    for f in (fig1_single, fig2_ensembles, fig3_f4b, fig4_machines, fig5_spec_diag, fig6_ens_and_f2):
        f()
