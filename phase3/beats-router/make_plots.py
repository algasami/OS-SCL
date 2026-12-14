"""Figures for phase3/beats-router. Reads scores/ only; a figure whose inputs are missing is skipped.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base):
    make_plots.py

Colour (3-slot palette): dev = blue (#2a78d6), eval = orange (#eb6834), BEATs component = aqua (#1baf7a,
always paired with dark-ink labels). Named systems (X1f, GS12f, R*, R_ci) and dataset-independent
baselines stay achromatic.
"""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
NEUTRAL_BAR, NEUTRAL_DARK = '#d8d7d1', '#6e6d68'
COL = {'dev': BLUE, 'eval': ORANGE}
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


def sg(x):
    return f'{x:+.2f}'.replace('-', '−')


def setname(types):
    return '{' + ', '.join(types) + '}' if types else '∅'


def legend_dots(ax, items, x0, y):
    """Dot + label pairs above an axes, in axes coordinates (labels ~0.0095 axes-width per character)."""
    x = x0
    for lab, c in items:
        ax.scatter([x + 0.006], [y], s=34, color=c, transform=ax.transAxes, clip_on=False)
        ax.text(x + 0.02, y, lab, color=INK_2, fontsize=8.5, va='center', transform=ax.transAxes)
        x += 0.02 + 0.0095 * len(lab) + 0.035


# ------------------------------------------------------------------ fig 1: per-machine BEATs effect
def fig1():
    md, B = read(os.path.join(SRC, 'machine_delta.csv')), read_json(os.path.join(SRC, 'bootstrap.json'))
    if not md or not B:
        return print('skip fig1 (no machine_delta.csv / bootstrap.json)')
    R = {(r['dataset'], r['machine']): r for r in md}
    rs, rci = B['Rstar'], B['Rci']
    fig, ax = plt.subplots(figsize=(9.8, 4.35))
    ymin, ymax = 0.0, 0.0
    for i, mm in enumerate(MACH):
        if mm in rs:
            ax.axvspan(i - 0.42, i + 0.42, color=GRID, alpha=0.55, lw=0, zorder=0)
        for ds, dx in (('dev', -0.14), ('eval', +0.14)):
            row = R[(ds, mm)]
            lo = float(row['ci_lo'])
            hi = float(row['ci_hi'])
            pt = float(row['delta_X1f_minus_GS12f'])
            ymin, ymax = min(ymin, lo), max(ymax, hi)
            x = i + dx
            c = COL[ds]
            ax.plot([x, x], [lo, hi], color=c, lw=2.2, solid_capstyle='round', zorder=2)
            ax.scatter([x], [pt], s=48, color=c, zorder=3, edgecolors=SURFACE, linewidths=1.2)
            # Place negative-estimate labels below ci_lo (clear of y=0) except fan dev whose hi is above 0
            # and valve eval whose label sits below ci_lo to stay well clear of valve dev's upper label
            below = (pt < 0 and not (mm == 'fan' and ds == 'dev')) or (mm == 'valve' and ds == 'eval')
            if below:
                ax.annotate(sg(pt), (x, lo), xytext=(0, -5), textcoords='offset points',
                            ha='center', va='top', fontsize=7.6, color=c, fontweight='medium')
            else:
                ax.annotate(sg(pt), (x, hi), xytext=(0, 5), textcoords='offset points',
                            ha='center', va='bottom', fontsize=7.6, color=c, fontweight='medium')
    # Highlight opposite-sign confident flip(s) where both 95% CIs strictly exclude 0 on opposite sides
    both_conf_flip = [
        m for m in MACH
        if (float(R[('dev', m)]['ci_hi']) < 0 < float(R[('eval', m)]['ci_lo']))
        or (float(R[('eval', m)]['ci_hi']) < 0 < float(R[('dev', m)]['ci_lo']))
    ]
    for m in both_conf_flip:
        idx = MACH.index(m)
        e_hi = float(R[('eval', m)]['ci_hi'])
        ax.annotate('both 95% CIs\nexclude 0\n(opposite signs)',
                    xy=(idx + 0.04, e_hi + 0.20), xytext=(idx + 0.02, 1.38),
                    ha='center', va='bottom', fontsize=7.6, color=INK,
                    arrowprops=dict(arrowstyle='->', color=MUTED, lw=0.9, shrinkA=2, shrinkB=4))
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    ax.set_xticks(range(len(MACH)))
    ax.set_xticklabels([f'{m}\n(R* on)' if m in rs else m for m in MACH])
    for t, m in zip(ax.get_xticklabels(), MACH):
        if m in rs:
            t.set_color(INK)
            t.set_fontweight('bold')
    ax.set_xlim(-0.55, len(MACH) - 0.45)
    ax.set_ylim(ymin - 0.34, ymax + 0.34)
    ax.grid(axis='y')
    ax.set_ylabel('Amean(X1f) − Amean(GS12f), points')
    legend_dots(ax, [('dev, 95 % paired clip-bootstrap CI', BLUE),
                     ('eval, 95 % paired clip-bootstrap CI', ORANGE)], 0.0, 1.035)
    ax.text(1.0, 1.035, 'shaded = R*, chosen on dev', transform=ax.transAxes, ha='right', va='center',
            fontsize=8, color=MUTED)
    flips = [m for m in MACH if (float(R[('dev', m)]['delta_X1f_minus_GS12f']) > 0) != (float(R[('eval', m)]['delta_X1f_minus_GS12f']) > 0)]
    if rci == rs:
        title = f'BEATs raises dev Amean on {", ".join(rs)}; all three have dev 95 % CIs above zero (R_ci = R*)'
    elif rci:
        title = f'BEATs raises dev Amean on {", ".join(rs)}; only {", ".join(rci)} has a dev CI above zero'
    else:
        title = f'BEATs raises dev Amean on {", ".join(rs)}; no type has a dev CI above zero'
    title += f'\nOn eval {len(flips)} of 6 types flip sign ({", ".join(flips)})'
    if both_conf_flip:
        title += f'; {", ".join(both_conf_flip)} is confidently opposite-signed'
    ax.set_title(title + '\n', loc='left', fontsize=10.2, fontweight='bold', pad=10)
    save(fig, 'fig1_machine_delta.png')


# ------------------------------------------------------------------ fig 2: cost-accuracy, all 64 routers
def fig2():
    rows, B = read(os.path.join(SRC, 'routers.csv')), read_json(os.path.join(SRC, 'bootstrap.json'))
    cost = read_json(os.path.join(SRC, 'cost.json'))
    if not rows or not B:
        return print('skip fig2 (no routers.csv / bootstrap.json)')
    A = {(r['router'], r['dataset']): float(r['Amean']) for r in rows if r['machine'] == 'all'}
    masks = sorted({r['router'] for r in rows})
    if cost:
        mb = cost['members']
        cG = 8 * mb['fc_nogain']['flops'] + 4 * mb['fc_spec']['flops']
        cB = 3 * mb['beats']['flops']
        X = {k: (cG + cB * k.count('1') / 6) / (cG + cB) for k in masks}
        xlabel = 'type-weighted forward FLOPs, fraction of X1f'
    else:
        X = {k: k.count('1') / 6 for k in masks}
        xlabel = 'machine types routed to BEATs / 6  (cost.json missing: not a FLOPs fraction)'
    rs, rci = B['Rstar_mask'], B['Rci_mask']
    named = {'111111': 'X1f', '000000': 'GS12f', rs: 'R*'}
    if rci not in named:
        named[rci] = 'R_ci'
    elif rci == rs:
        named[rs] = 'R* = R_ci'
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=False, gridspec_kw=dict(wspace=0.22))
    rng = np.random.default_rng(0)
    lab_bbox = dict(boxstyle='round,pad=0.14', fc=SURFACE, ec='none', alpha=0.85)
    for ax, ds in zip(axes, ('dev', 'eval')):
        xs = np.array([X[k] for k in masks])
        ys = np.array([A[(k, ds)] for k in masks])
        jit = rng.uniform(-0.006, 0.006, len(masks))
        other = np.array([k not in named for k in masks])
        ax.scatter(xs[other] + jit[other], ys[other], s=16, color=COL[ds], alpha=0.55, linewidths=0, zorder=2)
        # upper envelope over cost levels (descriptive; picking from it on eval is test-set selection)
        lv = sorted(set(xs))
        env = [max(ys[xs == v]) for v in lv]
        ax.plot(lv, np.maximum.accumulate(env), color=COL[ds], lw=1, alpha=0.6, zorder=1, ls=(0, (3, 2)))
        for k, lab in named.items():
            ax.scatter([X[k]], [A[(k, ds)]], s=46, color=INK, zorder=4, edgecolors=SURFACE, linewidths=1.2)
            left = X[k] > 0.9
            dy = -9 if k == rs else (6 if k == '000000' else 0)
            ax.annotate(f'{lab}  {A[(k, ds)]:.2f}', (X[k], A[(k, ds)]), xytext=(-8 if left else 8, dy),
                        textcoords='offset points', ha='right' if left else 'left', va='center', fontsize=8,
                        color=INK, fontweight='bold', bbox=lab_bbox, zorder=5)
        ax.set_title(f'{ds}', loc='left', fontsize=9, color=COL[ds], fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f'{ds} Amean (%)')
        ax.grid(True)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.02, hi + 0.08)
    d = {ds: A[(rs, ds)] - A[('111111', ds)] for ds in ('dev', 'eval')}
    frac = X[rs]
    unit = 'of X1f\'s FLOPs' if cost else 'of the BEATs-routed types'
    fig.suptitle(f'R* runs BEATs on half the types for {frac:.0%} {unit}; against X1f it is {sg(d["dev"])} on dev '
                 f'and {sg(d["eval"])} on eval', x=0.125, y=1.02, ha='left', fontsize=10.5, fontweight='bold')
    _, lo, hi = B['pairs']['eval']['Rstar-X1f']['mean_AUC_pAUC']
    fig.text(0.125, 0.955, f'all 64 machine-type routers; dashed = best router at or below each cost (descriptive only)'
             f';  eval 95 % CI of R* − X1f [{sg(lo)}, {sg(hi)}]', fontsize=8, color=MUTED)
    save(fig, 'fig2_frontier.png')


# ------------------------------------------------------------------ fig 3: D3, is the dev routing stable?
def fig3():
    md, B = read(os.path.join(SRC, 'machine_delta.csv')), read_json(os.path.join(SRC, 'bootstrap.json'))
    if not md or not B:
        return print('skip fig3 (no machine_delta.csv / bootstrap.json)')
    R = {(r['dataset'], r['machine']): float(r['frac_draws_pos']) for r in md}
    rs = B['Rstar']
    fig, ax = plt.subplots(figsize=(9.4, 3.7))
    x = np.arange(len(MACH))
    dv = np.array([R[('dev', m)] for m in MACH])
    ax.bar(x, dv, width=0.56, color=BLUE, zorder=2)
    for i, v in enumerate(dv):
        ax.text(i, v + 0.015, f'{v:.0%}', ha='center', va='bottom', fontsize=8, color=BLUE)
    ev = np.array([R[('eval', m)] for m in MACH])
    ax.scatter(x + 0.36, ev, s=34, color=ORANGE, zorder=3, edgecolors=SURFACE, linewidths=1.0)
    for y, lab in ((0.9, '90 %: decided "on"'), (0.1, '10 %: decided "off"')):
        ax.axhline(y, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.text(1.01, y, lab, ha='left', va='center', fontsize=7.5, color=INK, transform=ax.get_yaxis_transform())
    ax.set_xticks(x)
    ax.set_xticklabels([f'{m}\n(R* on)' if m in rs else m for m in MACH])
    ax.set_ylim(0, 1.12)
    ax.set_xlim(-0.5, len(MACH) - 0.4)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0', '25 %', '50 %', '75 %', '100 %'])
    ax.grid(axis='y')
    ax.set_ylabel('share of 2000 bootstrap draws\nwith Δ_m = X1f − GS12f > 0')
    legend_dots(ax, [('dev (D3)', BLUE), ('eval (descriptive)', ORANGE)], 0.0, 1.04)
    und = [m for m, v in zip(MACH, dv) if 0.1 < v < 0.9]
    same = B['d3']['dev']['frac_draws_set_equals_dev_Rstar']
    if und:
        title = (f'D3 fails: {len(und)} of 6 types are undecided on dev ({", ".join(und)}); '
                 f'a resampled dev picks R* itself in {same:.0%} of draws')
    else:
        title = f'D3 passes: every type is decided in ≥ 90 % of dev draws; a resampled dev picks R* in {same:.0%}'
    ax.set_title(title + '\n', loc='left', fontsize=10.5, fontweight='bold', pad=12)
    save(fig, 'fig3_stability.png')


# ------------------------------------------------------------------ fig 4: cross-base consistency
def fig4():
    cb_rows = read(os.path.join(SRC, 'crossbase.csv'))
    D = read_json(os.path.join(SRC, 'decisions.json'))
    if not cb_rows or not D or 'crossbase' not in D:
        return print('skip fig4 (no crossbase.csv / decisions.json)')
    pairs = ['X1f-GS12f', 'XG8-G8f', 'X1-GS8']
    pair_lab = {
        'X1f-GS12f': 'X1f − GS12f',
        'XG8-G8f': 'XG8 − G8f',
        'X1-GS8': 'X1 − GS8',
    }
    pair_sub = {
        'X1f-GS12f': '12-net fresh',
        'XG8-G8f': '8-net nogain',
        'X1-GS8': '8-net GS8',
    }
    mk = {'X1f-GS12f': 'o', 'XG8-G8f': 's', 'X1-GS8': '^'}
    rs = D['Rstar']['types']

    R = {(r['pair'], r['machine']): r for r in cb_rows}
    agrees = [int(R[(p, 'all')]['sign_agree']) for p in pairs]
    penalties = [float(D['crossbase'][p]['Rstar_applied_minus_ext_eval']) for p in pairs]
    assert all(a == 3 for a in agrees), f'expected 3/6 sign agree across bases, got {agrees}'
    assert all(p < 0 for p in penalties), f'expected negative eval R* penalties, got {penalties}'

    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(11.6, 4.4),
                                   gridspec_kw=dict(width_ratios=[2.25, 1.0], wspace=0.46))

    # Left panel: per-machine dev vs eval delta across all 3 Phase-2 bases
    ymin, ymax = 0.0, 0.0
    for i, mm in enumerate(MACH):
        if mm in rs:
            ax.axvspan(i - 0.43, i + 0.43, color=GRID, alpha=0.55, lw=0, zorder=0)
        n_flip = 0
        for k, p in enumerate(pairs):
            row = R[(p, mm)]
            dv, ev = float(row['delta_dev']), float(row['delta_eval'])
            if int(row['sign_agree']) == 0:
                n_flip += 1
            ymin, ymax = min(ymin, dv, ev), max(ymax, dv, ev)
            dx_sub = (k - 1) * 0.085
            for val, x_c, c in ((dv, i - 0.17 + dx_sub, BLUE), (ev, i + 0.17 + dx_sub, ORANGE)):
                ax.plot([x_c, x_c], [0, val], color=c, lw=1.25, alpha=0.55, zorder=2)
                ax.scatter([x_c], [val], s=44, marker=mk[p], color=c,
                           edgecolors=SURFACE, linewidths=0.85, zorder=3)
        badge = f'{n_flip}/3 flip' if n_flip else '0/3 flip'
        ax.text(i, 2.55, badge, ha='center', va='bottom', fontsize=7.6,
                color=INK if n_flip >= 2 else MUTED,
                fontweight='bold' if n_flip == 3 else 'normal')

    ax.set_axisbelow(True)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    ax.set_xticks(range(len(MACH)))
    ax.set_xticklabels([f'{m}\n(R* on)' if m in rs else m for m in MACH])
    for t, m in zip(ax.get_xticklabels(), MACH):
        if m in rs:
            t.set_color(INK)
            t.set_fontweight('bold')
    ax.set_xlim(-0.55, len(MACH) - 0.45)
    ax.set_ylim(ymin - 0.22, max(ymax + 0.48, 2.82))
    ax.grid(axis='y')
    ax.set_ylabel('Δ_m = Amean(base + BEATs) − Amean(base), points')
    # Colour + shape legend above left axes (axes coordinates)
    ax.scatter([0.012], [1.045], s=34, color=BLUE, transform=ax.transAxes, clip_on=False)
    ax.text(0.032, 1.045, 'dev', color=INK_2, fontsize=8.3, va='center', transform=ax.transAxes)
    ax.scatter([0.112], [1.045], s=34, color=ORANGE, transform=ax.transAxes, clip_on=False)
    ax.text(0.132, 1.045, 'eval', color=INK_2, fontsize=8.3, va='center', transform=ax.transAxes)
    sx = 0.255
    for p in pairs:
        ax.scatter([sx], [1.045], s=32, marker=mk[p], color=INK, transform=ax.transAxes, clip_on=False)
        lbl = pair_lab[p]
        ax.text(sx + 0.020, 1.045, lbl, color=INK_2, fontsize=8.0, va='center', transform=ax.transAxes)
        sx += 0.020 + 0.0135 * len(lbl) + 0.036

    # Right panel: eval penalty of applying R* on each base
    ax_r.set_axisbelow(True)
    ys = np.arange(len(pairs))[::-1]
    ax_r.barh(ys, penalties, height=0.46, color=ORANGE, alpha=0.88, zorder=2)
    ax_r.axvline(0, color=INK, lw=0.9, zorder=3)
    for y, p, val, ag in zip(ys, pairs, penalties, agrees):
        ax_r.text(val - 0.005, y, sg(val), ha='right', va='center',
                  fontsize=8.5, color=ORANGE, fontweight='bold')
        ax_r.scatter([0.006], [y], s=38, marker=mk[p], color=INK, zorder=4, clip_on=False)
    ax_r.set_yticks(ys)
    ax_r.set_yticklabels([f'{pair_lab[p]}\n({pair_sub[p]}; {ag}/6 agree)' for p, ag in zip(pairs, agrees)],
                         fontsize=8.0)
    ax_r.set_xlim(min(penalties) - 0.055, 0.02)
    ax_r.set_ylim(-0.6, len(pairs) - 0.4)
    ax_r.set_xticks([-0.15, -0.10, -0.05, 0.0])
    ax_r.set_xticklabels(['−0.15', '−0.10', '−0.05', '0'])
    ax_r.grid(axis='x')
    ax_r.set_xlabel('eval Δ Amean (R* − full), pts')
    ax_r.set_title('eval penalty of R* per base', loc='left', fontsize=9, color=ORANGE, fontweight='bold', pad=10)
    ax_r.spines['left'].set_visible(False)
    ax_r.spines['right'].set_visible(False)

    pen_str = ', '.join(sg(v) for v in penalties)
    fig.suptitle(f'Across all 3 Phase-2 bases, dev and eval agree on only 3/6 machines and R* loses {pen_str} on eval',
                 x=0.125, y=1.035, ha='left', fontsize=10.3, fontweight='bold')
    fig.text(0.125, 0.965,
             'pump and ToyConveyor flip sign on every base (same 3 BEATs nets + 3 from-scratch bases; shaded = R* types)',
             fontsize=8, color=MUTED)
    save(fig, 'fig4_crossbase_consistency.png')


# ------------------------------------------------------------------ fig 5: compute breakdown & P1 surprise
def fig5():
    cost = read_json(os.path.join(SRC, 'cost.json'))
    D = read_json(os.path.join(SRC, 'decisions.json'))
    if not cost or not D or 'cost' not in D:
        return print('skip fig5 (no cost.json / decisions.json)')

    specs = [
        ('params', 'Parameters', lambda t: f'{t / 1e6:.1f} M'),
        ('flops', 'Forward FLOPs', lambda t: f'{t / 1e9:.1f} G / clip'),
        ('lat_b32_ms_per_clip', 'Latency, batch 32', lambda t: f'{t:.1f} ms / clip'),
        ('lat_b1_ms', 'Latency, batch 1', lambda t: f'{t:.1f} ms / clip'),
    ]
    C = D['cost']
    M = cost['members']
    shares = [C[k]['beats_share_of_X1f'] * 100.0 for k, _, _ in specs]
    save_tw = [(1.0 - C[k]['Rstar']['type_weighted']) * 100.0 for k, _, _ in specs]
    save_dev = [(1.0 - C[k]['Rstar']['clip_weighted']['dev']) * 100.0 for k, _, _ in specs]
    save_ev = [(1.0 - C[k]['Rstar']['clip_weighted']['eval']) * 100.0 for k, _, _ in specs]
    ratios = [M['beats'][k] / M['fc_nogain'][k] for k, _, _ in specs]
    totals = [fmt(C[k]['X1f_total']) for k, _, fmt in specs]

    assert shares[0] > shares[1] > shares[2] > shares[3], f'expected monotonic BEATs share drop: {shares}'
    assert save_tw[0] > save_tw[1] > save_tw[2] > save_tw[3], f'expected monotonic R* savings drop: {save_tw}'

    ys = np.arange(len(specs))[::-1]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.4, 4.75), sharey=True,
                                     gridspec_kw=dict(width_ratios=[1.12, 1.0], wspace=0.14))

    # Panel A: BEATs share of X1f (100% stacked bar)
    ax_l.set_axisbelow(True)
    h = 0.42
    ax_l.barh(ys, shares, height=h, color=AQUA, zorder=2)
    ax_l.barh(ys, [100.0 - s for s in shares], left=shares, height=h, color=NEUTRAL_BAR, zorder=2)
    for y, s in zip(ys, shares):
        gs = 100.0 - s
        # Always dark ink on aqua (SKILL.md contrast rule)
        ax_l.text(s / 2.0, y, f'{s:.1f}%', ha='center', va='center',
                  fontsize=8.5, color=INK, fontweight='bold', zorder=3)
        if gs >= 12.0:
            ax_l.text(s + gs / 2.0, y, f'{gs:.1f}%', ha='center', va='center',
                      fontsize=8.0, color=INK_2, zorder=3)
        else:
            ax_l.text(101.4, y, f'{gs:.1f}%', ha='left', va='center',
                      fontsize=7.8, color=INK_2, zorder=3)

    # P1 prediction interval on the Forward FLOPs row (y = 2)
    y_fl = ys[1]
    ax_l.plot([88, 99], [y_fl + 0.34, y_fl + 0.34], color=INK, lw=1.6, solid_capstyle='butt', zorder=4)
    ax_l.plot([88, 88], [y_fl + 0.28, y_fl + 0.40], color=INK, lw=1.2, zorder=4)
    ax_l.plot([99, 99], [y_fl + 0.28, y_fl + 0.40], color=INK, lw=1.2, zorder=4)
    ax_l.scatter([95], [y_fl + 0.34], s=30, marker='D', color=INK, zorder=5)
    ax_l.text(86.5, y_fl + 0.34, 'P1 pred. 95% [88, 99]', ha='right', va='center',
              fontsize=7.6, color=INK, fontweight='bold')

    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([
        f'{lab}\n{tot}  (1 BEATs = {rat:.0f}× fc_nogain)' if rat >= 15
        else f'{lab}\n{tot}  (1 BEATs = {rat:.1f}× fc_nogain)'
        for (_, lab, _), tot, rat in zip(specs, totals, ratios)
    ], fontsize=8.2)
    ax_l.set_xlim(0, 111)
    ax_l.set_xticks([0, 25, 50, 75, 100])
    ax_l.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax_l.set_ylim(-0.58, len(specs) - 0.12)
    ax_l.grid(axis='x')
    ax_l.set_xlabel('share of X1f total (%)')
    ax_l.set_title('X1f composition: BEATs block vs GS12f base', loc='left',
                   fontsize=9, color=INK, fontweight='bold', pad=22)
    # Panel A legend
    ax_l.scatter([0.01], [1.042], s=42, marker='s', color=AQUA, transform=ax_l.transAxes, clip_on=False)
    ax_l.text(0.035, 1.042, 'BEATs block (3 nets)', color=INK, fontsize=8.0, va='center', transform=ax_l.transAxes)
    ax_l.scatter([0.45], [1.042], s=42, marker='s', color=NEUTRAL_BAR, transform=ax_l.transAxes, clip_on=False)
    ax_l.text(0.475, 1.042, 'GS12f base (12 nets)', color=INK_2, fontsize=8.0, va='center', transform=ax_l.transAxes)

    # Panel B: R* savings vs X1f (% saved)
    ax_r.set_axisbelow(True)
    ax_r.barh(ys, save_tw, height=h, color=NEUTRAL_BAR, edgecolor=NEUTRAL_DARK, linewidth=0.8, zorder=2)
    ev_bbox = dict(boxstyle='round,pad=0.10', fc=SURFACE, ec='none', alpha=0.88)
    for y, tw, ev, dv in zip(ys, save_tw, save_ev, save_dev):
        ax_r.plot([tw, dv], [y, y], color=MUTED, lw=1.2, ls=':', zorder=2)
        ax_r.text(tw - 1.2, y, f'{tw:.1f}%', ha='right', va='center',
                  fontsize=8.3, color=INK, fontweight='bold', zorder=3)
        ax_r.scatter([ev], [y], s=46, color=ORANGE, edgecolors=SURFACE, linewidths=1.0, zorder=4)
        # Place eval-clip label strictly above bar top edge so it never touches bar corners or dashed line
        ax_r.text(ev + 0.4, y + h / 2.0 + 0.06, f'{ev:.1f}%',
                  ha='center', va='bottom', fontsize=7.6, color=ORANGE, fontweight='medium',
                  bbox=ev_bbox, zorder=5)
        ax_r.scatter([dv], [y], s=46, color=BLUE, edgecolors=SURFACE, linewidths=1.0, zorder=4)
        ax_r.annotate(f'{dv:.1f}%', (dv, y), xytext=(6, 0), textcoords='offset points',
                      ha='left', va='center', fontsize=7.6, color=BLUE, fontweight='medium')

    # D1(a) savings threshold (FLOPs <= 70% <=> >= 30% saved)
    ax_r.axvline(30.0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax_r.text(31.0, len(specs) - 0.16, 'D1(a): ≥ 30% saved (FLOPs ≤ 70%)',
              ha='left', va='top', fontsize=7.5, color=INK)

    ax_r.set_xlim(0, 68)
    ax_r.set_xticks([0, 15, 30, 45, 60])
    ax_r.set_xticklabels(['0%', '15%', '30%', '45%', '60%'])
    ax_r.grid(axis='x')
    ax_r.set_xlabel('compute saved by R* vs X1f (%)')
    ax_r.set_title('R* savings: type-weighted (3/6) vs clip-weighted', loc='left',
                   fontsize=9, color=INK, fontweight='bold', pad=22)
    # Panel B legend
    ax_r.scatter([0.01], [1.042], s=42, marker='s', color=NEUTRAL_BAR, edgecolors=NEUTRAL_DARK,
                 linewidths=0.8, transform=ax_r.transAxes, clip_on=False)
    ax_r.text(0.036, 1.042, 'type-wt (50%)', color=INK, fontsize=8.0, va='center', transform=ax_r.transAxes)
    ax_r.scatter([0.365], [1.042], s=36, color=ORANGE, transform=ax_r.transAxes, clip_on=False)
    ax_r.text(0.39, 1.042, 'eval clips (54%)', color=INK_2, fontsize=8.0, va='center', transform=ax_r.transAxes)
    ax_r.scatter([0.745], [1.042], s=36, color=BLUE, transform=ax_r.transAxes, clip_on=False)
    ax_r.text(0.77, 1.042, 'dev clips (61%)', color=INK_2, fontsize=8.0, va='center', transform=ax_r.transAxes)

    fig.suptitle(
        f'BEATs is {shares[0]:.1f}% of X1f params and {shares[1]:.1f}% of FLOPs, '
        f'but only {shares[2]:.1f}% of b32 and {shares[3]:.1f}% of b1 latency',
        x=0.125, y=1.08, ha='left', fontsize=10.3, fontweight='bold'
    )
    fig.text(
        0.125, 1.022,
        f'RTX A4000 (GPU 0, fp32, forward only): 12 from-scratch nets dilute latency share, '
        f'capping R* type-wt savings at {save_tw[1]:.1f}% FLOPs / {save_tw[2]:.1f}% b32 / {save_tw[3]:.1f}% b1',
        fontsize=8, color=MUTED
    )
    save(fig, 'fig5_cost_breakdown.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
