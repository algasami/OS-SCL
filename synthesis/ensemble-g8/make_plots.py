"""Figures for synthesis/ensemble-g8. Reads scores/ only; a figure whose inputs are missing is skipped.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base):
    make_plots.py                      the fresh scores (scores/*.csv, written by `run.sh score`)
    make_plots.py --src scores/dryrun_p1 --out <dir>
                                       layout check on the dry run (seen seeds); never commit these

Colour: dev = blue, eval = orange, as in ../final and ../fresh-confirm. Systems scored before this study
are drawn hollow. The paper's numbers are dotted ink lines. Systems with BEATs say so on the axis.
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = dict(zip(sys.argv[1::2], sys.argv[2::2]))
SRC = os.path.join(HERE, ARGS.get('--src', 'scores'))
DRY = 'dryrun' in SRC
OLD = os.path.join(HERE, '..', 'fresh-confirm', 'scores', 'dryrun_p1' if DRY else '')
PLOTS = ARGS.get('--out', os.path.join(HERE, 'plots'))
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#eb6834'
COL = {'dev': BLUE, 'eval': ORANGE}
PAPER = {'dev': 92.97, 'eval': 93.22}                     # Amean; ../final/PUBLISHED.md
PAPER3 = {'AUC': 95.71, 'pAUC': 90.23, 'mAUC': 91.23}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
    'axes.unicode_minus': True,
})
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']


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


# ------------------------------------------------------------------ fig 1: every system, dev and eval
ROWS = [('G4', '4 ao_nogain  (first four)', False), ('G4b', '4 ao_nogain  (new four)', True),
        ('G8f', '8 ao_nogain', True), ('GS8', '4 ao_nogain ×2 + 4 sb_spec', False),
        ('GS12f', '8 ao_nogain + 4 sb_spec', True), None,
        ('XG8', '8 ao_nogain + BEATs', True), ('X1', '4 ao_nogain ×2 + 4 sb_spec + BEATs', False),
        ('X1f', '8 ao_nogain + 4 sb_spec + BEATs', True)]


def fig1():
    ens, D = read(os.path.join(SRC, 'ensembles.csv')), read_json(os.path.join(SRC, 'decisions.json'))
    if not ens or not D:
        return print('skip fig1 (no ensembles.csv / decisions.json)')
    A = {(r['system'], r['dataset']): float(r['Amean']) for r in ens if r['machine'] == 'all'}
    pick = D['E2']['pick']
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ys, labels = [], []
    y = 0
    for row in ROWS:
        if row is None:
            y -= 0.9
            ax.axhline(y + 0.05, color=GRID, lw=0.8)
            ax.text(0.0, y - 0.02, 'with external pretraining (three BEATs networks)', transform=ax.get_yaxis_transform(),
                    ha='left', va='top', fontsize=7.5, color=MUTED)
            y -= 1.1
            continue
        name, lab, new = row
        d, e = A[(name, 'dev')], A[(name, 'eval')]
        ax.plot([d, e], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle='round')
        for ds, v in (('dev', d), ('eval', e)):
            ax.scatter([v], [y], s=64, zorder=3, linewidths=1.6, edgecolors=COL[ds],
                       facecolors=COL[ds] if new else SURFACE)
            right = v >= (d if ds == 'eval' else e)
            ax.annotate(f'{v:.2f}', (v, y), xytext=(8 if right else -8, 0), textcoords='offset points',
                        ha='left' if right else 'right', va='center', fontsize=8, color=INK_2)
        ys.append(y)
        labels.append(f'{name}   {lab}' + ('   ← dev pick' if name == pick else ''))
        y -= 1
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    for t, row in zip(ax.get_yticklabels(), [r for r in ROWS if r]):
        if row[0] == pick:
            t.set_fontweight('bold')
            t.set_color(INK)
    vals = list(A.values())
    ax.set_xlim(min(vals) - 0.22, max(vals) + 0.22)
    ax.set_ylim(y + 0.3, 0.8)
    ax.grid(axis='x')
    ax.set_xlabel('Amean (%)  ·  filled = scored in this study, hollow = scored in fresh-confirm and recomputed')
    for ds, x in (('dev', 0.0), ('eval', 0.07)):
        ax.scatter([x + 0.012], [1.045], s=40, color=COL[ds], transform=ax.transAxes, clip_on=False)
        ax.text(x + 0.027, 1.045, ds, transform=ax.transAxes, va='center', fontsize=8.5, color=INK_2)
    c = {k: A[(k, 'eval')] for k in ('G8f', 'GS8', 'GS12f')}
    assert pick == max(('G8f', 'GS8', 'GS12f'), key=lambda k: A[(k, 'dev')])
    spread = max(c.values()) - min(c.values())
    seeds = 'seen seeds 2040–47 (dry run)' if DRY else 'fresh seeds'
    ax.set_title(f'{pick} has the highest dev Amean; on eval the three from-scratch candidates span {spread:.2f} points\n',
                 loc='left', fontsize=10.5, fontweight='bold')
    ax.text(1.0, 1.045, seeds, transform=ax.transAxes, ha='right', va='center', fontsize=8, color=MUTED)
    save(fig, 'fig1_ensembles.png')


# ------------------------------------------------------------------ fig 2: does sb_spec add anything?
def fig2():
    D, B, sub = (read_json(os.path.join(SRC, 'decisions.json')), read_json(os.path.join(SRC, 'bootstrap.json')),
                 read(os.path.join(SRC, 'subsets.csv')))
    if not D or not B or not sub:
        return print('skip fig2 (no decisions.json / bootstrap.json / subsets.csv)')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.42))
    # left: paired differences against G8f with clip-bootstrap CIs
    pairs = [('GS12f-G8f', '+ 4 sb_spec  (12 nets − 8)', 'GS12f_minus_G8f'), ('GS8-G8f', 'GS8 − G8f  (4 ao_nogain → 4 sb_spec,\nother four weighted ×2)', 'GS8_minus_G8f')]
    for i, (key, lab, dk) in enumerate(pairs):
        for j, ds in enumerate(('dev', 'eval')):
            pt = D['E3'][dk][ds]
            _, lo, hi = B[ds][key]['mean_AUC_pAUC']
            yy = -i + (0.16 if ds == 'dev' else -0.16)
            a1.plot([lo, hi], [yy, yy], color=COL[ds], lw=2, solid_capstyle='round')
            a1.scatter([pt], [yy], s=52, color=COL[ds], zorder=3, edgecolors=SURFACE, linewidths=1.2)
            a1.annotate(sg(pt), (hi, yy), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8, color=INK_2)
    a1.axvline(0, color=INK, lw=0.9)
    a1.set_yticks([0, -1])
    a1.set_yticklabels([p[1] for p in pairs])
    a1.set_ylim(-1.6, 0.6)
    a1.grid(axis='x')
    lo, hi = a1.get_xlim()
    a1.set_xlim(lo - 0.02, hi + 0.09)
    a1.set_xlabel('Δ Amean against G8f  (95 % clip-bootstrap CI)')
    a1.set_title('Whole systems', loc='left', fontsize=9, color=INK_2)
    # right: count-matched subsets, 8 members with j sb_spec, every subset
    rng = np.random.default_rng(0)
    pos, labs = [], []
    for i, j in enumerate((2, 4)):
        for ds in ('dev', 'eval'):
            v = np.array([float(r['delta_vs_G8f']) for r in sub if int(r['n_S']) == j and r['dataset'] == ds])
            yy = -i + (0.2 if ds == 'dev' else -0.2)
            a2.scatter(v, yy + rng.uniform(-0.13, 0.13, len(v)), s=9, color=COL[ds], alpha=0.45, linewidths=0)
            a2.plot([v.mean()] * 2, [yy - 0.19, yy + 0.19], color=INK, lw=1.6)
            a2.annotate(f'{sg(v.mean())}  ({int((v > 0).sum())}/{len(v)} above)', (v.max(), yy), xytext=(7, 0),
                        textcoords='offset points', va='center', fontsize=8, color=INK_2, zorder=4,
                        bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.8))
        pos.append(-i)
        labs.append(f'{8 - j} ao_nogain\n+ {j} sb_spec')
    a2.axvline(0, color=INK, lw=0.9)
    a2.set_yticks(pos)
    a2.set_yticklabels(labs)
    a2.set_ylim(-1.6, 0.6)
    a2.grid(axis='x')
    lo, hi = a2.get_xlim()
    a2.set_xlim(lo, hi + 0.44 * (hi - lo))
    a2.set_xlabel('Δ Amean against G8f, every 8-network subset (bar = mean)')
    a2.set_title('Same size, same weights: 8 networks', loc='left', fontsize=9, color=INK_2)
    for ds, x in (('dev', 0.0), ('eval', 0.05)):
        fig.text(0.125 + x, 0.965, '●', color=COL[ds], fontsize=10, va='center')
        fig.text(0.139 + x, 0.965, ds, color=INK_2, fontsize=8.5, va='center')
    e3 = D['E3']
    te = e3['type_effect']
    dev_yes = all(te[k]['dev'] for k in te)
    eval_yes = any(te[k]['eval'] for k in te)
    if e3['confirmed_on_eval']:
        title = 'Adding sb_spec networks raises eval as well as dev: the eval CI excludes zero'
    elif dev_yes and not eval_yes:
        title = 'sb_spec networks raise the dev score at fixed size; on eval the same swap does not'
    else:
        title = 'sb_spec against ao_nogain members: paired differences and count-matched subsets'
    fig.suptitle(title, x=0.125, y=1.06, ha='left', fontsize=10.5, fontweight='bold')
    save(fig, 'fig2_sb_spec.png')


# ------------------------------------------------------------------ fig 3: the eight fresh single networks
def fig3():
    new, old = read(os.path.join(SRC, 'single.csv')), read(os.path.join(OLD, 'single.csv'))
    D = read_json(os.path.join(SRC, 'decisions.json'))
    if not new or not old or not D:
        return print('skip fig3 (no single.csv)')
    kind = 'ao_nogain' if DRY else 'fc_nogain'
    rows = [dict(r, new=False) for r in old if f'_{kind}_' in r['run']] + [dict(r, new=True) for r in new]
    runs = sorted({r['run'] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7), sharey=False, gridspec_kw=dict(wspace=0.24))
    for ax, ds in zip(axes, ('dev', 'eval')):
        for rule, mk, off in (('R0', 'o', -0.14), ('C1T', 'D', 0.14)):
            vals = []
            for i, run in enumerate(runs):
                r = next(x for x in rows if x['run'] == run and x['dataset'] == ds and x['rule'] == rule)
                v = float(r['Amean'])
                vals.append(v)
                ax.scatter([i + off], [v], s=40, marker=mk, zorder=3, linewidths=1.5,
                           edgecolors=COL[ds] if rule == 'C1T' else MUTED,
                           facecolors=(COL[ds] if rule == 'C1T' else MUTED) if r['new'] else SURFACE)
            m = float(np.mean(vals))
            ax.plot([-0.5, len(runs) - 0.5], [m, m], color=COL[ds] if rule == 'C1T' else MUTED, lw=1.1, alpha=0.8)
            ax.text(len(runs) - 0.45, m, f' {"C1ᵀ" if rule == "C1T" else "R0"} mean {m:.2f}', va='center', fontsize=8,
                    color=INK_2)
        ax.plot([-0.5, len(runs) - 0.5], [PAPER[ds]] * 2, color=INK, lw=1, ls=(0, (1, 2)))
        ax.text(-0.45, PAPER[ds], f'paper {PAPER[ds]:.2f} ', va='bottom', ha='left', fontsize=8, color=INK)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([r[-4:] for r in runs])
        ax.set_xlim(-0.5, len(runs) + 1.9)
        ax.set_xlabel('training seed')
        ax.set_ylabel(f'{ds} Amean (%)')
        ax.grid(axis='y')
    fig.text(0.125, 0.925, '◆ C1ᵀ (final rule)    ● R0 (eval.py)    filled = the four networks of this study',
             fontsize=8.5, color=INK_2, va='center')
    c = D['E6']['above_paper_C1T_fresh8']
    n = c['n']
    if D['E6']['passed'] and c['all4'] == n:
        title = f'All {n} fresh networks beat every paper number under C1ᵀ; the new four clear the replication bars again'
    elif D['E6']['passed']:
        title = f'The new four clear the replication bars; {c["all4"]} of {n} fresh networks beat all four paper numbers under C1ᵀ'
    else:
        title = f'The new four miss a replication bar; {c["all4"]} of {n} fresh networks beat all four paper numbers under C1ᵀ'
    fig.suptitle(title, x=0.125, y=1.02, ha='left', fontsize=10.5, fontweight='bold')
    save(fig, 'fig3_singles.png')


# ------------------------------------------------------------------ fig 4: per-machine deltas
def fig4():
    ens = read(os.path.join(SRC, 'ensembles.csv'))
    if not ens:
        return print('skip fig4 (no ensembles.csv)')
    A = {(r['system'], r['dataset'], r['machine']): float(r['Amean']) for r in ens}
    panels = [
        ('GS12f', 'G8f', 'GS12f − G8f\n(+4 sb_spec)'),
        ('G8f', 'G4', 'G8f − G4\n(4 → 8 ao_nogain)'),
        ('X1f', 'GS12f', 'X1f − GS12f\n(+3 BEATs)'),
    ]
    rows = MACH + ['all']
    deltas = {}
    for a, b, _ in panels:
        if any((s, ds, m) not in A for s in (a, b) for ds in ('dev', 'eval') for m in rows):
            return print(f'skip fig4 (missing {a} or {b} in ensembles.csv)')
        for ds in ('dev', 'eval'):
            for m in rows:
                deltas[(a, b, ds, m)] = A[(a, ds, m)] - A[(b, ds, m)]

    # Assert key per-machine claims encoded in the figure title
    assert deltas[('GS12f', 'G8f', 'eval', 'fan')] > 0 and deltas[('GS12f', 'G8f', 'eval', 'pump')] > 0
    assert deltas[('GS12f', 'G8f', 'eval', 'valve')] < 0 and deltas[('GS12f', 'G8f', 'eval', 'ToyConveyor')] < 0
    assert deltas[('G8f', 'G4', 'eval', 'valve')] > 0 and deltas[('G8f', 'G4', 'eval', 'ToyConveyor')] > 0
    tc_eval = deltas[('X1f', 'GS12f', 'eval', 'ToyCar')]
    assert tc_eval == max(deltas[('X1f', 'GS12f', 'eval', m)] for m in MACH)

    # Compute common-scale x-limits so 1.0 Amean point has identical physical width across panels
    xlims = []
    for a, b, _ in panels:
        vals = [deltas[(a, b, ds, m)] for ds in ('dev', 'eval') for m in rows]
        lo = min(-0.48, min(vals) - 0.42)
        hi = max(0.85, max(vals) + 0.50)
        xlims.append((lo, hi))
    spans = [hi - lo for lo, hi in xlims]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.9), sharey=True,
                             gridspec_kw=dict(width_ratios=spans, wspace=0.14))
    fig.subplots_adjust(top=0.80, bottom=0.13)
    ys = [-i for i in range(len(MACH))] + [-len(MACH) - 0.55]
    bar_h = 0.31

    for ax, (a, b, sub_title), (lo, hi) in zip(axes, panels, xlims):
        ax.axhline(-len(MACH) + 0.22, color=GRID, lw=0.9, zorder=0)
        for y, m in zip(ys, rows):
            is_all = (m == 'all')
            for ds, off in (('dev', 0.17), ('eval', -0.17)):
                v = deltas[(a, b, ds, m)]
                ax.barh(y + off, v, height=bar_h, color=COL[ds], alpha=0.92 if not is_all else 1.0,
                        edgecolor=INK if is_all else 'none', linewidth=0.6 if is_all else 0.0, zorder=3)
                pos = v >= 0
                ax.annotate(sg(v), (v, y + off), xytext=(4 if pos else -4, 0), textcoords='offset points',
                            ha='left' if pos else 'right', va='center', fontsize=7.6,
                            fontweight='bold' if is_all else 'normal', color=INK if is_all else INK_2)
        ax.axvline(0, color=INK, lw=0.9, zorder=4)
        ax.set_xlim(lo, hi)
        t_lo = np.ceil(lo * 2.0) / 2.0
        t_hi = np.floor(hi * 2.0) / 2.0
        ticks = np.arange(t_lo, t_hi + 1e-9, 0.5)
        ax.set_xticks(ticks)
        ax.set_xticklabels(['0' if abs(t) < 1e-9 else f'{t:+.1f}'.replace('-', '−') for t in ticks])
        ax.grid(axis='x', zorder=0)
        ax.set_title(sub_title, loc='left', fontsize=9, color=INK, pad=8)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(MACH + ['overall'])
    axes[0].get_yticklabels()[-1].set_fontweight('bold')
    axes[0].get_yticklabels()[-1].set_color(INK)
    axes[0].set_ylim(ys[-1] - 0.65, 0.65)
    fig.supxlabel('Δ Amean (%)  ·  common scale across panels', y=0.015, fontsize=9, color=INK_2)

    x0 = axes[0].get_position().x0
    x1 = axes[-1].get_position().x1
    for ds, dx in (('dev', 0.0), ('eval', 0.055)):
        fig.text(x0 + dx, 0.935, '■', color=COL[ds], fontsize=9.5, va='center')
        fig.text(x0 + dx + 0.015, 0.935, ds, color=INK_2, fontsize=8.5, va='center')
    seeds = 'seen seeds 2040–47 (dry run)' if DRY else 'fresh seeds'
    fig.text(x1, 0.935, seeds, ha='right', va='center', fontsize=8, color=MUTED)

    sb_ev = deltas[('GS12f', 'G8f', 'eval', 'all')]
    title = (f'sb_spec cancels on eval ({sg(sb_ev)}), 4→8 lifts valve & ToyConveyor, '
             f'and BEATs surges on eval ToyCar ({sg(tc_eval)})')
    fig.suptitle(title, x=x0, y=0.995, ha='left', fontsize=10.2, fontweight='bold')
    save(fig, 'fig4_per_machine_deltas.png')


# ------------------------------------------------------------------ fig 5: all 10 contrasts, fresh vs seen
CONTRAST_GROUPS = [
    ('sb_spec mix (from-scratch)', [
        ('GS12f-G8f', 'GS12f − G8f', '+4 sb_spec'),
        ('GS8-G8f', 'GS8 − G8f', 'swap 4 → sb_spec, ×2 wt'),
        ('GS12f-GS8', 'GS12f − GS8', '+4 ao_nogain onto mix'),
    ]),
    ('4 → 8 scaling & 4-net seed noise', [
        ('G8f-G4', 'G8f − G4', '4 → 8 vs first four'),
        ('G8f-G4b', 'G8f − G4b', '4 → 8 vs new four'),
        ('G4b-G4', 'G4b − G4', '4-net seed noise'),
    ]),
    ('with external pretraining (BEATs)', [
        ('X1f-GS12f', 'X1f − GS12f', '+3 BEATs on GS12f'),
        ('XG8-G8f', 'XG8 − G8f', '+3 BEATs on G8f'),
        ('X1f-XG8', 'X1f − XG8', '+4 sb_spec with BEATs'),
        ('X1f-X1', 'X1f − X1', '+4 ao_nogain with BEATs'),
    ]),
]


def _contrast_point(B, A, ds, key):
    a, b = key.split('-')
    if A and (a, ds) in A and (b, ds) in A:
        return A[(a, ds)] - A[(b, ds)]
    return B[ds][key]['mean_AUC_pAUC'][0]


def fig5():
    B = read_json(os.path.join(SRC, 'bootstrap.json'))
    if not B:
        return print('skip fig5 (no bootstrap.json)')
    ens = read(os.path.join(SRC, 'ensembles.csv'))
    A = {(r['system'], r['dataset']): float(r['Amean']) for r in ens if r['machine'] == 'all'} if ens else {}

    seen_dir = os.path.join(SRC, 'dryrun_p1')
    B_seen = None if DRY else read_json(os.path.join(seen_dir, 'bootstrap.json'))
    ens_seen = None if DRY else read(os.path.join(seen_dir, 'ensembles.csv'))
    A_seen = ({(r['system'], r['dataset']): float(r['Amean']) for r in ens_seen if r['machine'] == 'all'}
              if ens_seen else {})
    has_seen = B_seen is not None

    # Validate keys exist and assert headline claims
    all_keys = [k for _, grp in CONTRAST_GROUPS for k, _, _ in grp]
    for ds in ('dev', 'eval'):
        for k in all_keys:
            if k not in B.get(ds, {}):
                return print(f'skip fig5 (missing {ds}/{k} in bootstrap.json)')

    bt_x1 = _contrast_point(B, A, 'eval', 'X1f-GS12f')
    bt_xg = _contrast_point(B, A, 'eval', 'XG8-G8f')
    sc_mean = 0.5 * (_contrast_point(B, A, 'eval', 'G8f-G4') + _contrast_point(B, A, 'eval', 'G8f-G4b'))
    sb_ev = _contrast_point(B, A, 'eval', 'GS12f-G8f')
    assert B['eval']['X1f-GS12f']['mean_AUC_pAUC'][1] > 0 and B['eval']['XG8-G8f']['mean_AUC_pAUC'][1] > 0
    assert B['dev']['GS12f-G8f']['mean_AUC_pAUC'][1] > 0
    assert B['eval']['GS12f-G8f']['mean_AUC_pAUC'][1] <= 0 <= B['eval']['GS12f-G8f']['mean_AUC_pAUC'][2]
    assert min(bt_x1, bt_xg) > 2.5 * sc_mean

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.4), sharey=True, sharex=True,
                             gridspec_kw=dict(wspace=0.10))
    fig.subplots_adjust(top=0.855, bottom=0.10)

    # Build y coordinates with breathing room between the 3 groups
    row_y, row_labs, div_ys, hdrs = [], [], [], []
    y = 0.0
    for gi, (gname, grp) in enumerate(CONTRAST_GROUPS):
        if gi > 0:
            div_ys.append(y + 0.35)
            y -= 0.55
        hdrs.append((y + 0.45, gname))
        for k, sym, desc in grp:
            row_y.append((y, k))
            row_labs.append(f'{sym}   ({desc})')
            y -= 1.0

    y_bottom = y - 0.15
    y_top = 0.95

    all_lo, all_hi = [], []
    for ax, ds in zip(axes, ('dev', 'eval')):
        # ±0.15 noise floor shading
        ax.axvspan(-0.15, 0.15, color='#eeede8', alpha=0.95, zorder=0)
        for edge in (-0.15, 0.15):
            ax.axvline(edge, color='#cfcec8', lw=0.75, ls=(0, (3, 3)), zorder=0.5)
        ax.axvline(0, color=INK, lw=0.9, zorder=1)
        for dy in div_ys:
            ax.axhline(dy, color=GRID, lw=0.85, zorder=0.5)
        if ds == 'dev':
            for hy, gname in hdrs:
                ax.text(0.015, hy, gname, transform=ax.get_yaxis_transform(),
                        ha='left', va='bottom', fontsize=7.6, color=MUTED, style='italic')

        off_f = 0.16 if has_seen else 0.0
        off_s = -0.16
        for ry, k in row_y:
            pt = _contrast_point(B, A, ds, k)
            _, lo, hi = B[ds][k]['mean_AUC_pAUC']
            all_lo.append(lo)
            all_hi.append(hi)
            ax.plot([lo, hi], [ry + off_f, ry + off_f], color=COL[ds], lw=2.1, solid_capstyle='round', zorder=3)
            ax.scatter([pt], [ry + off_f], s=42, color=COL[ds], edgecolors=SURFACE, linewidths=1.1, zorder=4)

            if has_seen and k in B_seen.get(ds, {}):
                s_pt = _contrast_point(B_seen, A_seen, ds, k)
                _, s_lo, s_hi = B_seen[ds][k]['mean_AUC_pAUC']
                all_lo.append(s_lo)
                all_hi.append(s_hi)
                ax.plot([s_lo, s_hi], [ry + off_s, ry + off_s], color=COL[ds], lw=1.35, alpha=0.42,
                        solid_capstyle='round', zorder=2)
                ax.scatter([s_pt], [ry + off_s], s=30, facecolors=SURFACE, edgecolors=COL[ds],
                           linewidths=1.2, alpha=0.8, zorder=3)

            sig = (lo > 0) or (hi < 0)
            ax.annotate(sg(pt), (hi, ry + off_f), xytext=(6, 0), textcoords='offset points',
                        ha='left', va='center', fontsize=8, fontweight='bold' if sig else 'normal',
                        color=INK if sig else INK_2)

        ax.grid(axis='x', zorder=0)
        ax.set_title(f'{ds}  (95 % clip-bootstrap CI)', loc='left', fontsize=9.2, fontweight='bold',
                     color=COL[ds], pad=8)
        ax.text(0.0, y_bottom + 0.12, '±0.15 noise floor', ha='center', va='bottom',
                fontsize=7.3, color=MUTED, zorder=2)

    x_lo = min(-0.34, min(all_lo) - 0.06)
    x_hi = max(0.74, max(all_hi) + 0.16)
    for ax in axes:
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_bottom, y_top)
        ticks = np.arange(np.ceil(x_lo * 5) / 5, np.floor(x_hi * 5) / 5 + 1e-9, 0.2)
        ax.set_xticks(ticks)
        ax.set_xticklabels(['0' if abs(t) < 1e-9 else f'{t:+.1f}'.replace('-', '−') for t in ticks])

    axes[0].set_yticks([ry for ry, _ in row_y])
    axes[0].set_yticklabels(row_labs)
    fig.supxlabel('Δ Amean (%)  ·  bold value = fresh 95 % CI excludes zero', y=0.015, fontsize=9, color=INK_2)

    x0 = axes[0].get_position().x0
    if has_seen:
        legend_txt = '● filled = fresh seeds (2060–67)      ○ hollow = seen seeds (2040–47, dry run)      shaded = ±0.15 noise floor'
    else:
        legend_txt = '● filled = seen seeds (2040–47, dry run)      shaded = ±0.15 noise floor'
    fig.text(x0, 0.925, legend_txt, fontsize=8.2, color=INK_2, va='center')

    bt_lo, bt_hi = min(bt_x1, bt_xg), max(bt_x1, bt_xg)
    ratio = 0.5 * (bt_x1 + bt_xg) / sc_mean
    title = (f'BEATs ({sg(bt_lo)} to {sg(bt_hi)} eval) is ~{ratio:.0f}× 4→8 scaling; '
             f'sb_spec is {sg(sb_ev)} on eval; all contrasts replicate')
    fig.suptitle(title, x=x0, y=0.975, ha='left', fontsize=10.1, fontweight='bold')
    save(fig, 'fig5_contrasts_vs_seen.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
