"""Figures for phase3/beats-count. Reads scores/ (and ../beats-router/scores/ when present) only; a figure whose
inputs are missing is skipped (and optional cross-study overlays degrade gracefully).

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base):
    make_plots.py

Colour palette (3 categorical slots + achromatic ink):
- fig1: primary weighting ("block", BEATs block 4.5) = blue, secondary ("member", 1.5 per net) = orange;
        GS12f and X1f = ink.
- fig2: dev = blue, eval = orange (matching ../beats-router).
- fig3: beats-count (primary block weight) = blue, beats-router (64 machine-type routers + R*) = orange;
        shared endpoints GS12f and X1f = ink.
- fig4: 3 subsets per k panel = blue (dev pick), orange, aqua (with dark-ink direct labels).
- fig5: beats-count (primary block weight) = blue, D1(a) −0.20 boundary = orange, R* cross-study reference = achromatic.
"""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'scores')
ROUTER_SRC = os.path.join(HERE, '..', 'beats-router', 'scores')
COST = os.path.join(ROUTER_SRC, 'cost.json')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
WCOL = {'block': BLUE, 'member': ORANGE}
WLAB = {'block': 'block weight 4.5 (primary)', 'member': '1.5 per net (secondary)'}
DCOL = {'dev': BLUE, 'eval': ORANGE}
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']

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
    print('wrote', os.path.join('plots', name))


def sg(x, prec=2):
    return f'{x:+.{prec}f}'.replace('-', '−')


def flops_fractions():
    """{k: forward FLOPs of GS12f + k BEATs nets, fraction of X1f} from beats-router's cost.json, or None."""
    c = read_json(COST)
    try:
        mb = c['members']
        cG = 8 * mb['fc_nogain']['flops'] + 4 * mb['fc_spec']['flops']
        cB = mb['beats']['flops']
    except (TypeError, KeyError):
        return None
    return {k: (cG + k * cB) / (cG + 3 * cB) for k in range(4)}


def router_flops_map(masks):
    """{mask: type-weighted forward FLOPs, fraction of X1f} from beats-router's cost.json, or None."""
    c = read_json(COST)
    try:
        mb = c['members']
        cG = 8 * mb['fc_nogain']['flops'] + 4 * mb['fc_spec']['flops']
        cB = 3 * mb['beats']['flops']
    except (TypeError, KeyError):
        return None
    return {m: (cG + cB * m.count('1') / 6) / (cG + cB) for m in masks}


# ------------------------------------------------------------------ fig 1: Amean against the number of BEATs nets
def fig1():
    rows = read(os.path.join(SRC, 'systems.csv')) or read(os.path.join(SRC, 'dev_systems.csv'))
    if not rows:
        return print('skip fig1 (no systems.csv / dev_systems.csv)')
    sel = read_json(os.path.join(SRC, 'selection.json'))
    picks = {v['system']: k for k, v in sel['picks'].items()} if sel else {}
    R = [r for r in rows if r['machine'] == 'all']
    sets = [ds for ds in ('dev', 'eval') if any(r['dataset'] == ds for r in R)]
    A = {(r['system'], r['dataset']): float(r['Amean']) for r in R}
    fr = flops_fractions()
    fig, axes = plt.subplots(1, len(sets), figsize=(5.4 * len(sets), 4.2), squeeze=False,
                             gridspec_kw=dict(wspace=0.26))
    means = {}
    for ax, ds in zip(axes[0], sets):
        g, x = A[('GS12f', ds)], A[('X1f', ds)]
        labels = []
        for wt, off in (('block', -0.07), ('member', 0.07)):
            mk = [g]
            for k in (1, 2):
                ys = [A[(r['system'], ds)] for r in R if r['dataset'] == ds and r['weighting'] == wt and r['k'] == str(k)]
                names = [r['system'] for r in R if r['dataset'] == ds and r['weighting'] == wt and r['k'] == str(k)]
                ax.scatter([k + off] * len(ys), ys, s=26, color=WCOL[wt], alpha=0.75, linewidths=0, zorder=3)
                if wt == 'block':
                    labels.append((k + off, names, ys))
                mk.append(float(np.mean(ys)))
            mk.append(x)
            means[(wt, ds)] = mk
            ax.plot([0, 1 + off, 2 + off, 3], mk, color=WCOL[wt], lw=1.6, zorder=2)
        for k, y, lab in ((0, g, 'GS12f'), (3, x, 'X1f')):
            ax.scatter([k], [y], s=48, color=INK, zorder=4, edgecolors=SURFACE, linewidths=1.2)
            ax.annotate(f'{lab}  {y:.2f}', (k, y), xytext=(9 if k == 0 else -8, -2 if k == 0 else 10),
                        textcoords='offset points', ha='left' if k == 0 else 'right', va='center', fontsize=8,
                        fontweight='bold')
        lo_, hi_ = ax.get_ylim()
        span = hi_ - lo_
        ax.set_ylim(lo_ - 0.04 * span, hi_ + 0.07 * span)
        lo_, hi_ = ax.get_ylim()
        gap = 0.052 * (hi_ - lo_)
        halo = dict(facecolor=SURFACE, edgecolor='none', pad=0.8, alpha=0.88)
        for xk, names, ys in labels:      # subset labels left of the dots, spread so they never collide
            order = sorted(range(len(ys)), key=lambda i: ys[i])
            pos = []
            for i in order:
                pos.append(max(ys[i], pos[-1] + gap) if pos else ys[i])
            for i, yl in zip(order, pos):
                n = names[i]
                lab = n.split('_')[0] + (f'  ({picks[n]})' if n in picks else '')
                ax.annotate(lab, (xk, ys[i]), xytext=(xk - 0.11, yl), textcoords='data', ha='right', va='center',
                            fontsize=7, color=INK if n in picks else MUTED,
                            fontweight='bold' if n in picks else 'normal', bbox=halo, zorder=5,
                            arrowprops=dict(arrowstyle='-', color=GRID, lw=0.6, shrinkA=0, shrinkB=3))
        ax.set_xticks(range(4))
        if fr:
            ax.set_xticklabels([f'{k}\n{fr[k]:.3f}' for k in range(4)])
            ax.set_xlabel('BEATs networks k  /  forward FLOPs, fraction of X1f')
        else:
            ax.set_xticklabels([str(k) for k in range(4)])
            ax.set_xlabel('BEATs networks k')
        ax.set_xlim(-0.35, 3.35)
        ax.set_ylabel(f'{ds} Amean (%)')
        ax.grid(axis='y')
        ax.set_title(ds, loc='left', fontsize=9, color=INK_2, fontweight='bold')
    axes[0][0].legend([Line2D([], [], color=WCOL[w], lw=1.6, marker='o', ms=5) for w in ('block', 'member')],
                      [WLAB[w] for w in ('block', 'member')], loc='lower right', fontsize=8)
    fig.text(0.125, 0.955, 'dots = BEATs subsets, line = mean over the subsets of size k; (X1f-k) = the dev pick '
             'under the primary weighting', fontsize=8, color=MUTED)
    if 'eval' in sets:
        mk = means[('block', 'eval')]
        g12, g23 = mk[2] - mk[1], mk[3] - mk[2]
        shape = ('the second net adds more than the third' if g12 > g23 else 'the third net adds as much or more '
                 'than the second')
        title = (f'Eval Amean rises with every BEATs net under the primary weighting: mean '
                 f'{mk[1]:.2f} (k=1), {mk[2]:.2f} (k=2), {mk[3]:.2f} (X1f)' if mk[0] < mk[1] < mk[2] < mk[3] else
                 f'Eval Amean, primary weighting: GS12f {mk[0]:.2f}, mean {mk[1]:.2f} (k=1), {mk[2]:.2f} (k=2), '
                 f'X1f {mk[3]:.2f}')
        title += (f'\nGain {sg(g12)} from k=1 to 2 and {sg(g23)} from 2 to 3: {shape}, '
                  f'{"both" if max(abs(g12), abs(g23)) < 0.15 else "not both"} under the 0.15 ensemble noise floor')
    else:
        title = 'Dev Amean against the number of BEATs nets (eval not yet scored)'
    fig.suptitle(title, x=0.125, y=1.06 if '\n' in title else 1.02, ha='left', fontsize=10.5, fontweight='bold')
    save(fig, 'fig1_count.png')


# ------------------------------------------------------------------ fig 2: per-machine delta vs X1f of the picks
def fig2():
    rows, D = read(os.path.join(SRC, 'systems.csv')), read_json(os.path.join(SRC, 'decisions.json'))
    if not rows or not D:
        return print('skip fig2 (no systems.csv / decisions.json)')
    A = {(r['system'], r['dataset'], r['machine']): float(r['Amean']) for r in rows}
    P = D['selection']['picks']
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    allv = []
    for ax, key in zip(axes, ('X1f-1', 'X1f-2')):
        n = P[key]
        for i, mm in enumerate(MACH + ['all']):
            for ds, off in (('eval', -0.13), ('dev', 0.13)):
                d = A[(n, ds, mm)] - A[('X1f', ds, mm)]
                allv.append(d)
                ax.bar(i + off, d, width=0.24, color=DCOL[ds], zorder=2,
                       alpha=1.0 if ds == 'eval' else 0.55)
                if ds == 'eval':
                    ax.annotate(sg(d), (i + off, d), xytext=(0, 3 if d >= 0 else -3), textcoords='offset points',
                                ha='center', va='bottom' if d >= 0 else 'top', fontsize=7, color=ORANGE)
        ax.axhline(0, color=INK, lw=0.9)
        ax.axvline(len(MACH) - 0.5, color=GRID, lw=0.9)
        ax.set_xticks(range(len(MACH) + 1))
        ax.set_xticklabels(MACH + ['all'], rotation=0, fontsize=8)
        ax.grid(axis='y')
        d1 = D[f'D1_{key[-1]}']
        lo, hi = d1['a']['eval_ci_minus_X1f'][1:]
        ax.set_title(f'{key} = {n.split("_")[0]}, {4.5 / int(key[-1]):g} per BEATs net\n'
                     f'eval 95 % CI of Δ all [{sg(lo)}, {sg(hi)}];  D1_{key[-1]} {"passes" if d1["passed"] else "fails"}',
                     loc='left', fontsize=8.5, color=INK_2, fontweight='bold')
    axes[0].set_ylabel('Amean(X1f-k) − Amean(X1f), points')
    lim = max(abs(v) for v in allv) * 1.25
    axes[0].set_ylim(-lim, lim)
    axes[1].legend([Patch(color=ORANGE), Patch(color=BLUE, alpha=0.55)], ['eval', 'dev'], loc='lower right',
                   fontsize=8)
    e = {k: A[(P[k], 'eval', 'all')] - A[('X1f', 'eval', 'all')] for k in ('X1f-1', 'X1f-2')}
    neg = {k: [mm for mm in MACH if A[(P[k], 'eval', mm)] < A[('X1f', 'eval', mm)]] for k in e}
    title = (f'Against X1f on eval, X1f-1 is {sg(e["X1f-1"])} (lower on {len(neg["X1f-1"])} of 6 types) and '
             f'X1f-2 is {sg(e["X1f-2"])} (lower on {len(neg["X1f-2"])} of 6)')
    fig.suptitle(title, x=0.125, y=1.06, ha='left', fontsize=10.5, fontweight='bold')
    save(fig, 'fig2_machine_delta.png')


# ------------------------------------------------------------------ fig 3: beats-count vs beats-router frontier (eval)
def fig3():
    srows = read(os.path.join(SRC, 'systems.csv'))
    rrows = read(os.path.join(ROUTER_SRC, 'routers.csv'))
    rb = read_json(os.path.join(ROUTER_SRC, 'bootstrap.json'))
    fr_k = flops_fractions()
    if not srows or not rrows or not rb or not fr_k:
        return print('skip fig3 (missing systems.csv or ../beats-router/scores/{routers.csv,bootstrap.json,cost.json})')
    sel = read_json(os.path.join(SRC, 'selection.json'))
    x1f_lite = sel['picks']['X1f-1']['system'] if sel else 'B0_block'
    x1f_2 = sel['picks']['X1f-2']['system'] if sel else 'B01_block'

    S = {r['system']: float(r['Amean']) for r in srows
         if r['dataset'] == 'eval' and r['machine'] == 'all' and r['weighting'] in ('none', 'both', 'block')}
    if 'GS12f' not in S or 'X1f' not in S:
        return print('skip fig3 (no eval rows in systems.csv)')

    R = {r['router']: float(r['Amean']) for r in rrows if r['dataset'] == 'eval' and r['machine'] == 'all'}
    masks = sorted(R.keys())
    X_r = router_flops_map(masks)
    rstar_mask = rb['Rstar_mask']
    rstar_fl = X_r[rstar_mask]
    rstar_ev = R[rstar_mask]

    k1_subs = [r['system'] for r in srows
               if r['dataset'] == 'eval' and r['machine'] == 'all' and r['weighting'] == 'block' and r['k'] == '1']
    k2_subs = [r['system'] for r in srows
               if r['dataset'] == 'eval' and r['machine'] == 'all' and r['weighting'] == 'block' and r['k'] == '2']

    # Verify the headline dominance claims directly from loaded scores
    assert all(S[s] > rstar_ev and fr_k[1] < rstar_fl for s in k1_subs), 'expected all k=1 block subsets to dominate R*'
    assert S[x1f_lite] > rstar_ev and fr_k[1] < rstar_fl

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    xmin, xmax = 0.09, 1.07
    ymin, ymax = 94.96, 95.615

    # Dominance region relative to R*: fewer FLOPs AND higher eval Amean
    ax.fill_between([xmin, rstar_fl], [rstar_ev, rstar_ev], [ymax, ymax],
                    color=BLUE, alpha=0.055, lw=0, zorder=0)
    ax.plot([rstar_fl, rstar_fl], [rstar_ev, ymax], color=MUTED, lw=0.85, ls=':', zorder=1)
    ax.plot([xmin, rstar_fl], [rstar_ev, rstar_ev], color=MUTED, lw=0.85, ls=':', zorder=1)
    ax.text(xmin + 0.015, ymax - 0.015, 'dominates R*\n(fewer FLOPs & higher eval)',
            ha='left', va='top', fontsize=8, color=BLUE, fontweight='bold')

    # 64 machine-type routers (eval) + descriptive oracle upper envelope
    rng = np.random.default_rng(0)
    xs_all = np.array([X_r[m] for m in masks])
    ys_all = np.array([R[m] for m in masks])
    jit = rng.uniform(-0.009, 0.009, len(masks))
    other = np.array([m not in ('000000', '111111', rstar_mask) for m in masks])
    ax.scatter(xs_all[other] + jit[other], ys_all[other], s=22, color=ORANGE, alpha=0.42, linewidths=0, zorder=2)

    lv = sorted(set(xs_all))
    env = np.maximum.accumulate([max(ys_all[xs_all == v]) for v in lv])
    ax.plot(lv, env, color=ORANGE, lw=1.25, alpha=0.70, ls=(0, (4, 3)), zorder=2)
    ax.annotate('router eval oracle envelope (not dev-selectable)', (lv[3], env[3]),
                xytext=(0.59, 95.588), textcoords='data', ha='center', va='center',
                fontsize=7.5, color=ORANGE,
                bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.8, alpha=0.85),
                arrowprops=dict(arrowstyle='-', color=ORANGE, lw=0.7, alpha=0.7, shrinkA=0, shrinkB=3))

    # beats-count primary block-weighted curve (k = 0, 1, 2, 3)
    m_k1 = float(np.mean([S[s] for s in k1_subs]))
    m_k2 = float(np.mean([S[s] for s in k2_subs]))
    ax.plot([fr_k[0], fr_k[1], fr_k[2], fr_k[3]], [S['GS12f'], m_k1, m_k2, S['X1f']],
            color=BLUE, lw=2.1, zorder=3)

    # k=1 and k=2 subsets (non-picks + highlighted dev picks)
    for k, subs in ((1, k1_subs), (2, k2_subs)):
        for s in subs:
            is_pick = s in (x1f_lite, x1f_2)
            ax.scatter([fr_k[k]], [S[s]],
                       s=76 if is_pick else 42,
                       color=BLUE,
                       edgecolors=INK if is_pick else SURFACE,
                       linewidths=1.2 if is_pick else 0.9,
                       zorder=5 if is_pick else 4)

    # Shared endpoints: GS12f and X1f
    halo = dict(facecolor=SURFACE, edgecolor='none', pad=1.0, alpha=0.9)
    for k, name, dx, dy, ha in ((0, 'GS12f', 9, -8, 'left'), (3, 'X1f', -6, 18, 'right')):
        ax.scatter([fr_k[k]], [S[name]], s=66, color=INK, edgecolors=SURFACE, linewidths=1.2, zorder=6)
        ax.annotate(f'{name}  {S[name]:.2f}\n(k={k}, {fr_k[k]:.3f} FLOPs)', (fr_k[k], S[name]),
                    xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                    fontsize=8, color=INK, fontweight='bold', bbox=halo, zorder=6)

    # Dev-selected router R*
    rstar_delta = rstar_ev - S['X1f']
    ax.scatter([rstar_fl], [rstar_ev], s=84, marker='D', color=ORANGE, edgecolors=INK, linewidths=1.1, zorder=6)
    ax.annotate(f'R* (dev router: {", ".join(rb["Rstar"])})\n{rstar_fl:.3f} FLOPs, eval {rstar_ev:.2f} ({sg(rstar_delta)})',
                (rstar_fl, rstar_ev), xytext=(rstar_fl + 0.015, 95.265), textcoords='data',
                ha='left', va='center', fontsize=8, color=INK, fontweight='bold',
                bbox=dict(facecolor=SURFACE, edgecolor='none', pad=1.2, alpha=0.9),
                arrowprops=dict(arrowstyle='->', color=INK, lw=0.9, shrinkA=2, shrinkB=5))

    # Direct labels for beats-count subsets (placed into clear whitespace)
    lite_delta = S[x1f_lite] - S['X1f']
    ax.annotate(f'X1f-lite = {x1f_lite.split("_")[0]} (k=1, dev pick)\n'
                f'{fr_k[1]:.3f} FLOPs, eval {S[x1f_lite]:.2f} ({sg(lite_delta)})',
                (fr_k[1], S[x1f_lite]), xytext=(0.355, 95.448), textcoords='data',
                ha='right', va='center', fontsize=8, color=INK, fontweight='bold', bbox=halo, zorder=6,
                arrowprops=dict(arrowstyle='->', color=INK, lw=0.9, shrinkA=2, shrinkB=5))

    # Non-pick k=1 subsets (B2 above, B1 below-left)
    b2_y = S['B2_block']
    b1_y = S['B1_block']
    ax.annotate(f'B2  {b2_y:.2f}', (fr_k[1], b2_y), xytext=(0.365, 95.492), textcoords='data',
                ha='right', va='center', fontsize=7.5, color=INK_2, bbox=halo, zorder=5,
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7, shrinkA=0, shrinkB=4))
    ax.annotate(f'B1  {b1_y:.2f}', (fr_k[1], b1_y), xytext=(0.365, 95.382), textcoords='data',
                ha='right', va='center', fontsize=7.5, color=INK_2, bbox=halo, zorder=5,
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7, shrinkA=0, shrinkB=4))

    # k=2 subsets: X1f-2 (B01), B12, B02
    x2_delta = S[x1f_2] - S['X1f']
    ax.annotate(f'X1f-2 = {x1f_2.split("_")[0]} (k=2, dev pick)\n'
                f'{fr_k[2]:.3f} FLOPs, eval {S[x1f_2]:.2f} ({sg(x2_delta)})',
                (fr_k[2], S[x1f_2]), xytext=(0.765, 95.365), textcoords='data',
                ha='left', va='center', fontsize=8, color=INK, fontweight='bold', bbox=halo, zorder=6,
                arrowprops=dict(arrowstyle='->', color=INK, lw=0.9, shrinkA=2, shrinkB=5))
    ax.annotate(f'B02  {S["B02_block"]:.2f}\nB12  {S["B12_block"]:.2f}',
                (fr_k[2], S['B02_block']), xytext=(0.688, 95.512), textcoords='data',
                ha='right', va='center', fontsize=7.5, color=INK_2, bbox=halo, zorder=5,
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7, shrinkA=0, shrinkB=4))

    # Legend in empty lower-right quadrant
    handles = [
        Line2D([], [], color=BLUE, lw=2.1, marker='o', ms=5.5, label='beats-count (block weight 4.5, k ∈ {0..3})'),
        Line2D([], [], color='none', marker='o', ms=6.5, markerfacecolor=BLUE, markeredgecolor=INK,
               markeredgewidth=1.1, label='dev pick (X1f-lite, X1f-2)'),
        Line2D([], [], color='none', marker='o', ms=5, markerfacecolor=ORANGE, markeredgecolor='none',
               alpha=0.55, label='beats-router (64 machine-type routers)'),
        Line2D([], [], color='none', marker='D', ms=6.5, markerfacecolor=ORANGE, markeredgecolor=INK,
               markeredgewidth=1.0, label='R* (dev-selected machine-type router)'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=8, handletextpad=0.6, labelspacing=0.45)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks([fr_k[0], (fr_k[0] + fr_k[1]) / 2, fr_k[1], rstar_fl, fr_k[2], (fr_k[2] + fr_k[3]) / 2, fr_k[3]])
    ax.set_xticklabels([f'{v:.3f}' for v in
                        [fr_k[0], (fr_k[0] + fr_k[1]) / 2, fr_k[1], rstar_fl, fr_k[2], (fr_k[2] + fr_k[3]) / 2, fr_k[3]]],
                       fontsize=8)
    ax.set_xlabel('type-weighted forward FLOPs, fraction of X1f')
    ax.set_ylabel('eval Amean (%)')
    ax.grid(True)

    flops_red = (1.0 - fr_k[1] / rstar_fl) * 100.0
    gain_over_rstar = S[x1f_lite] - rstar_ev
    title = (f'Shrinking BEATs count dominates machine-type routing: all 3 k=1 subsets beat R* at fewer FLOPs\n'
             f'X1f-lite (k=1) uses {fr_k[1]:.3f} vs R* {rstar_fl:.3f} FLOPs (−{flops_red:.0f}%) and scores '
             f'{S[x1f_lite]:.2f} vs {rstar_ev:.2f} ({sg(gain_over_rstar)}) on eval')
    fig.suptitle(title, x=0.125, y=1.02, ha='left', fontsize=10.2, fontweight='bold')
    fig.text(0.125, 0.915, 'beats-count primary block-weight subsets overlaid on all 64 beats-router eval systems '
             '(dots horizontally jittered by cost level)', fontsize=8, color=MUTED)
    save(fig, 'fig3_count_vs_router_frontier.png')


# ------------------------------------------------------------------ fig 4: per-machine seed swings, k=1 vs k=2
def fig4():
    rows = read(os.path.join(SRC, 'systems.csv'))
    if not rows:
        return print('skip fig4 (no systems.csv)')
    A = {(r['system'], r['dataset'], r['machine']): float(r['Amean']) for r in rows}
    if ('X1f', 'eval', 'all') not in A:
        return print('skip fig4 (no eval rows in systems.csv)')
    sel = read_json(os.path.join(SRC, 'selection.json'))
    pick_map = {v['system']: k for k, v in sel['picks'].items()} if sel else {'B0_block': 'X1f-1', 'B01_block': 'X1f-2'}
    fr_k = flops_fractions()

    groups = [
        ('k = 1', 1, ['B0_block', 'B1_block', 'B2_block']),
        ('k = 2', 2, ['B01_block', 'B02_block', 'B12_block']),
    ]
    slot_cols = [BLUE, ORANGE, AQUA]

    # Compute per-machine deltas and verify seed-dependent drops + k=2 shrinkage
    deltas = {}
    panel_stats = {}
    for _, k, subs in groups:
        vals_mach = []
        for s in subs:
            for mm in MACH + ['all']:
                d = A[(s, 'eval', mm)] - A[('X1f', 'eval', mm)]
                deltas[(s, mm)] = d
                if mm != 'all':
                    vals_mach.append(d)
        panel_stats[k] = (min(vals_mach), max(vals_mach), max(abs(v) for v in vals_mach))

    worst_k1 = {s: min(MACH, key=lambda m: deltas[(s, m)]) for s in groups[0][2]}
    assert len(set(worst_k1.values())) == 3, f'expected 3 distinct worst machines at k=1, got {worst_k1}'
    assert panel_stats[1][2] > 1.8 * panel_stats[2][2], 'expected k=2 to roughly halve max |delta|'

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), sharey=True, gridspec_kw=dict(wspace=0.07))
    lim = max(panel_stats[1][2], panel_stats[2][2]) * 1.24

    for ax, (glabel, k, subs) in zip(axes, groups):
        lo_m, hi_m, max_abs = panel_stats[k]
        # Shaded per-machine swing band (min..max over the 6 machine types)
        ax.axhspan(lo_m, hi_m, color=GRID, alpha=0.35, zorder=0)
        ax.axhline(lo_m, color=MUTED, lw=0.85, ls=':', zorder=1)
        ax.axhline(hi_m, color=MUTED, lw=0.85, ls=':', zorder=1)
        ax.axhline(0, color=INK, lw=0.95, zorder=3)
        ax.axvline(len(MACH) - 0.5, color=GRID, lw=0.9, zorder=1)

        offs = (-0.25, 0.0, 0.25)
        for idx, (s, off, col) in enumerate(zip(subs, offs, slot_cols)):
            short = s.split('_')[0]
            for i, mm in enumerate(MACH + ['all']):
                d = deltas[(s, mm)]
                ax.bar(i + off, d, width=0.23, color=col, zorder=2,
                       edgecolor=INK if s in pick_map else 'none',
                       linewidth=0.65 if s in pick_map else 0.0)
                # Label notable per-machine swings in dark ink (never aqua text)
                is_worst_k1 = (k == 1 and mm == worst_k1[s])
                if mm != 'all' and (abs(d) >= 0.145 or is_worst_k1):
                    txt = f'{short}\n{sg(d)}' if is_worst_k1 else sg(d)
                    ax.annotate(txt, (i + off, d), xytext=(0, 3 if d >= 0 else -3),
                                textcoords='offset points', ha='center',
                                va='bottom' if d >= 0 else 'top',
                                fontsize=7.2 if is_worst_k1 else 6.8,
                                color=INK if is_worst_k1 else INK_2,
                                fontweight='bold' if is_worst_k1 else 'normal')

        # Annotate the swing band edges on the right margin of each machine area
        ax.text(len(MACH) - 0.56, lo_m - 0.012, f'min {sg(lo_m)}', ha='right', va='top',
                fontsize=7.2, color=MUTED)
        ax.text(len(MACH) - 0.56, hi_m + 0.012, f'max {sg(hi_m)}', ha='right', va='bottom',
                fontsize=7.2, color=MUTED)

        # Legend in clear upper band (horizontal row) so lower drops like B1 −0.59 stay unobstructed
        leg_handles = []
        for s, col in zip(subs, slot_cols):
            short = s.split('_')[0]
            if s in pick_map:
                tag = ' (X1f-lite)' if pick_map[s] == 'X1f-1' else f' ({pick_map[s]})'
            else:
                tag = ''
            leg_handles.append(Patch(facecolor=col, edgecolor=INK if s in pick_map else 'none',
                                     linewidth=0.7 if s in pick_map else 0.0,
                                     label=f'{short}{tag}: all {sg(deltas[(s, "all")])}'))
        ax.legend(handles=leg_handles, loc='upper center', bbox_to_anchor=(0.5, 0.995),
                  ncol=3, fontsize=7.4, handlelength=1.0, handletextpad=0.45, columnspacing=0.95)

        ax.set_xticks(range(len(MACH) + 1))
        ax.set_xticklabels(MACH + ['all'], fontsize=8)
        ax.grid(axis='y')
        fl_str = f', {fr_k[k]:.3f} FLOPs' if fr_k else ''
        ax.set_title(f'{glabel} (block weight {4.5 / k:g}/net{fl_str})\n'
                     f'per-machine range [{sg(lo_m)}, {sg(hi_m)}], max |Δ| = {max_abs:.2f}',
                     loc='left', fontsize=8.7, color=INK_2, fontweight='bold')

    axes[0].set_ylabel('eval Amean(subset) − Amean(X1f), points')
    axes[0].set_ylim(-lim, 0.45)

    w_str = ', '.join(f'{s.split("_")[0]}: {worst_k1[s]} {sg(deltas[(s, worst_k1[s])])}' for s in groups[0][2])
    title = (f'At k=1, which machine drops is seed-dependent ({w_str})\n'
             f'Going to k=2 cuts the worst per-machine drop in half (max |Δ| {panel_stats[1][2]:.2f} → '
             f'{panel_stats[2][2]:.2f}) while overall Amean stays within ±0.09')
    fig.suptitle(title, x=0.125, y=1.06, ha='left', fontsize=10.2, fontweight='bold')
    save(fig, 'fig4_seed_machine_swings.png')


# ------------------------------------------------------------------ fig 5: forest plot of paired eval 95% CIs vs X1f
def fig5():
    B = read_json(os.path.join(SRC, 'bootstrap.json'))
    if not B or 'eval' not in B.get('pairs', {}):
        return print('skip fig5 (no eval pairs in bootstrap.json)')
    ev = B['pairs']['eval']
    picks = set(B.get('picks', {}).values())
    pick_names = {v: k for k, v in B.get('picks', {}).items()}
    fr_k = flops_fractions()

    k2_keys = [('B01_block-X1f', 'B01'), ('B02_block-X1f', 'B02'), ('B12_block-X1f', 'B12')]
    k1_keys = [('B0_block-X1f', 'B0'), ('B1_block-X1f', 'B1'), ('B2_block-X1f', 'B2')]
    if not all(k in ev for k, _ in k2_keys + k1_keys):
        return print('skip fig5 (missing *_block-X1f entries in bootstrap.json)')

    # Optional cross-study R* - X1f reference from beats-router
    rb = read_json(os.path.join(ROUTER_SRC, 'bootstrap.json'))
    rstar_ci = None
    rstar_fl = None
    if rb and 'Rstar-X1f' in rb.get('pairs', {}).get('eval', {}):
        rstar_ci = rb['pairs']['eval']['Rstar-X1f']['mean_AUC_pAUC']
        rf = router_flops_map([rb['Rstar_mask']])
        rstar_fl = rf[rb['Rstar_mask']] if rf else None

    # Verify threshold assertions directly from loaded CIs
    for k, _ in k2_keys + k1_keys:
        pt, lo, _ = ev[k]['mean_AUC_pAUC']
        assert lo >= -0.20, f'{k} expected to pass D1(a) >= -0.20, got {lo}'
        assert pt >= -0.10, f'{k} expected to pass D1(b) >= -0.10, got {pt}'
    if rstar_ci is not None:
        assert rstar_ci[1] < -0.20 and rstar_ci[2] < 0.0

    # Row layout from top to bottom
    rows = []
    y = 6.4 if rstar_ci is not None else 5.2
    y_k2_top = y
    for pair_key, short in k2_keys:
        sys_name = pair_key.split('-')[0]
        rows.append((y, sys_name, short, ev[pair_key]['mean_AUC_pAUC'], 'k2'))
        y -= 0.78
    div_1 = y + 0.14
    y -= 0.45
    y_k1_top = y
    for pair_key, short in k1_keys:
        sys_name = pair_key.split('-')[0]
        rows.append((y, sys_name, short, ev[pair_key]['mean_AUC_pAUC'], 'k1'))
        y -= 0.78
    div_2 = None
    if rstar_ci is not None:
        div_2 = y + 0.14
        y -= 0.45
        rows.append((y, 'Rstar', 'R*', rstar_ci, 'router'))
        y -= 0.78

    ymin_ax = rows[-1][0] - 0.65
    ymax_ax = rows[0][0] + 0.78

    fig, ax = plt.subplots(figsize=(9.5, 4.9 if rstar_ci is not None else 4.3))

    # Shaded ensemble noise floor [−0.15, 0.00]
    ax.axvspan(-0.15, 0.0, color=GRID, alpha=0.48, lw=0, zorder=0)
    ax.axvline(-0.15, color=MUTED, lw=0.9, ls=':', zorder=1)
    ax.axvline(-0.10, color=INK_2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.axvline(-0.20, color=ORANGE, lw=1.25, ls=(0, (5, 3)), zorder=1)
    ax.axvline(0.0, color=INK, lw=1.0, zorder=2)

    # Top threshold labels (spaced so they never touch)
    ax.text(-0.20, ymax_ax + 0.08, 'D1(a) CI ≥ −0.20', ha='center', va='bottom', fontsize=7.8,
            color=ORANGE, fontweight='bold')
    ax.text(-0.10, ymax_ax + 0.08, 'D1(b) Δ ≥ −0.10', ha='center', va='bottom', fontsize=7.8, color=INK_2)
    ax.text(0.0, ymax_ax + 0.08, 'X1f (0)', ha='center', va='bottom', fontsize=7.8, color=INK, fontweight='bold')
    # Noise-floor label at the bottom of the shaded band (surface halo avoids vertical rule strike-through)
    ax.text(-0.075, ymin_ax + 0.08, '≈ 0.15 noise floor', ha='center', va='bottom', fontsize=7.3,
            color=MUTED, style='italic',
            bbox=dict(facecolor='#f1f0ed', edgecolor='none', pad=1.2, alpha=0.92), zorder=3)

    # Group dividers & subtle group headers (halo prevents −0.20 line striking through text)
    ax.axhline(div_1, color=GRID, lw=0.9, zorder=1)
    if div_2 is not None:
        ax.axhline(div_2, color=MUTED, lw=0.9, ls='--', alpha=0.65, zorder=1)

    hdr_bbox = dict(facecolor=SURFACE, edgecolor='none', pad=1.1, alpha=0.9)
    k2_hdr = f'k = 2  ({fr_k[2]:.3f} FLOPs)' if fr_k else 'k = 2'
    k1_hdr = f'k = 1  ({fr_k[1]:.3f} FLOPs)' if fr_k else 'k = 1'
    ax.text(-0.252, y_k2_top + 0.36, k2_hdr, ha='left', va='center', fontsize=7.8, color=BLUE,
            fontweight='bold', bbox=hdr_bbox, zorder=4)
    ax.text(-0.252, y_k1_top + 0.36, k1_hdr, ha='left', va='center', fontsize=7.8, color=BLUE,
            fontweight='bold', bbox=hdr_bbox, zorder=4)
    if rstar_ci is not None:
        r_hdr = f'cross-study ref  ({rstar_fl:.3f} FLOPs)' if rstar_fl else 'cross-study ref'
        ax.text(-0.252, rows[-1][0] + 0.36, r_hdr, ha='left', va='center', fontsize=7.8, color=INK_2,
                fontweight='bold', bbox=hdr_bbox, zorder=4)

    # Plot CI bars, point estimates, and right-aligned numerical readout
    ax.text(0.078, ymax_ax + 0.08, 'eval Δ  [95% CI]', ha='left', va='bottom', fontsize=7.8, color=MUTED)
    yticks, ylabels, ybold, ycols = [], [], [], []
    for y_pos, sys_name, short, (pt, lo, hi), grp in rows:
        is_pick = sys_name in picks
        is_router = (grp == 'router')
        col = INK_2 if is_router else BLUE
        lw = 2.6 if is_pick else (2.1 if is_router else 1.8)
        ax.plot([lo, hi], [y_pos, y_pos], color=col, lw=lw, solid_capstyle='round', zorder=3,
                alpha=1.0 if (is_pick or is_router) else 0.82)
        if is_router:
            ax.scatter([pt], [y_pos], s=56, marker='D', color=INK_2, edgecolors=INK, linewidths=0.9, zorder=4)
        else:
            ax.scatter([pt], [y_pos], s=62 if is_pick else 44, color=BLUE,
                       edgecolors=INK if is_pick else SURFACE, linewidths=1.1 if is_pick else 0.9, zorder=4)

        ci_txt = f'{sg(pt, 3)}  [{sg(lo, 3)}, {sg(hi, 3)}]'
        if hi < 0:
            ci_txt += '  (CI < 0)'
        ax.text(0.078, y_pos, ci_txt, ha='left', va='center', fontsize=8,
                color=INK if is_pick else INK_2, fontweight='bold' if is_pick else 'normal',
                family='DejaVu Sans')

        yticks.append(y_pos)
        if is_pick:
            tag = 'X1f-lite' if pick_names[sys_name] == 'X1f-1' else pick_names[sys_name]
            ylabels.append(f'{short}  ({tag}, dev pick)')
            ybold.append(True)
            ycols.append(INK)
        elif is_router:
            ylabels.append('R*  (beats-router)')
            ybold.append(False)
            ycols.append(INK_2)
        else:
            ylabels.append(short)
            ybold.append(False)
            ycols.append(INK_2)

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8.5)
    for tick, bold, col in zip(ax.get_yticklabels(), ybold, ycols):
        tick.set_color(col)
        if bold:
            tick.set_fontweight('bold')

    ax.set_xlim(-0.258, 0.255)
    ax.set_ylim(ymin_ax, ymax_ax)
    ax.set_xticks([-0.25, -0.20, -0.15, -0.10, -0.05, 0.00, 0.05])
    ax.set_xticklabels([sg(x, 2) if x != 0 else '0.00' for x in [-0.25, -0.20, -0.15, -0.10, -0.05, 0.00, 0.05]],
                       fontsize=8)
    ax.set_xlabel('paired eval Δ Amean vs X1f (points, 95% stratified clip-bootstrap CI)')
    ax.grid(axis='x', alpha=0.6)

    if rstar_ci is not None:
        title = (f'All 6 beats-count subsets clear D1(a) (CI ≥ −0.20) and D1(b) (Δ ≥ −0.10); dev router R* breaches −0.20\n'
                 f'X1f-lite (B0) is {sg(ev["B0_block-X1f"]["mean_AUC_pAUC"][0], 2)} '
                 f'[{sg(ev["B0_block-X1f"]["mean_AUC_pAUC"][1], 3)}, {sg(ev["B0_block-X1f"]["mean_AUC_pAUC"][2], 3)}]'
                 f' vs R* {sg(rstar_ci[0], 2)} [{sg(rstar_ci[1], 3)}, {sg(rstar_ci[2], 3)}]')
    else:
        title = (f'All 6 beats-count subsets clear D1(a) (CI ≥ −0.20) and D1(b) (Δ ≥ −0.10) on eval\n'
                 f'X1f-lite (B0) is {sg(ev["B0_block-X1f"]["mean_AUC_pAUC"][0], 2)} '
                 f'[{sg(ev["B0_block-X1f"]["mean_AUC_pAUC"][1], 3)}, {sg(ev["B0_block-X1f"]["mean_AUC_pAUC"][2], 3)}]')
    fig.suptitle(title, x=0.125, y=1.04, ha='left', fontsize=10.2, fontweight='bold')
    save(fig, 'fig5_subset_cis.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
