"""Figures for phase3/id-gate stage 1. Reads scores/ only; a figure whose inputs are missing is skipped.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base):
    make_plots.py

Colour: dev = blue, eval = orange, as in phase3/beats-router. Machine type is never a colour (six types,
three validated slots): it is a marker shape plus a direct text label ("fan-00").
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
BLUE, ORANGE = '#2a78d6', '#eb6834'
COL = {'dev': BLUE, 'eval': ORANGE}
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
MARK = dict(zip(MACH, ['o', 's', '^', 'D', 'v', 'P']))
SYS = [('GS12f_kNN', 'GS12f-kNN\n(= from-scratch block)'), ('X1f_kNN', 'X1f-kNN'), ('beats_block', 'BEATs block')]
SAT = 0.999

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


def sg(x, n=2):
    return f'{x:+.{n}f}'.replace('-', '−')


def tag(r):
    return f'{r["machine"]}-{r["id"][3:]}'


# ------------------------------------------------------------------ fig 1: pi vs Delta on dev IDs
ROUNDOFF = 1e-12      # |pi| below this is float roundoff of an AUC of exactly 1 (stage1.json roundoff_note)


def fig1():
    rows, J = read(os.path.join(SRC, 'proxy_ids.csv')), read_json(os.path.join(SRC, 'stage1.json'))
    if not rows or not J:
        print('skip fig1: scores/proxy_ids.csv or stage1.json missing')
        return
    dev = [r for r in rows if r['set'] == 'dev']
    x = np.array([float(r['pi']) for r in dev])
    y = np.array([float(r['delta']) for r in dev])
    main, d0 = J['rho_pi_delta'], J['D0']
    degenerate = np.abs(x).max() < ROUNDOFF
    if degenerate:
        x = np.zeros_like(x)
    max_pi = J['descriptive'].get('max_abs_pi', {}).get('dev', float(np.abs(x).max()))
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for mm in MACH:
        k = [i for i, r in enumerate(dev) if r['machine'] == mm]
        ax.scatter(x[k], y[k], marker=MARK[mm], s=46, facecolor=INK, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    # one label per distinct point (IDs on the same point share it), stacked per side so none collide
    groups = {}
    for i, r in enumerate(dev):
        groups.setdefault((x[i], round(y[i], 4)), []).append(tag(r))
    labs = []
    for (gx, gy), names in sorted(groups.items(), key=lambda kv: kv[0][1]):
        if len(names) >= 4:
            txt = '\n'.join([f'{len(names)} IDs at Δ = {gy:g}:'] + [', '.join(names[i:i + 3])
                                                                   for i in range(0, len(names), 3)])
        else:
            txt = ', '.join(names)
        labs.append([gx, gy, txt, txt.count('\n') + 1])
    span = np.ptp(y) or 1.0
    unit = 0.042 * span                                     # one text line in data units
    sides = {1: [], -1: []}
    big = [l for l in labs if l[3] > 1]
    for l in big:
        sides[-1].append(l)
    k = 0
    for l in labs:
        if l in big:
            continue
        sides[1 if k % 2 == 0 else -1].append(l)
        k += 1
    xoff = 0.12 * (ax.get_xlim()[1] - ax.get_xlim()[0]) if not degenerate else 0.12
    for side, ls in sides.items():
        ls.sort(key=lambda l: l[1])
        pos = [l[1] for l in ls]
        for _ in range(200):                                # push apart until every pair clears its half-heights
            moved = False
            for i in range(1, len(ls)):
                need = (ls[i - 1][3] + ls[i][3]) / 2 * unit + 0.35 * unit
                if pos[i] - pos[i - 1] < need:
                    d = (need - (pos[i] - pos[i - 1])) / 2
                    pos[i - 1] -= d
                    pos[i] += d
                    moved = True
            if not moved:
                break
        for l, py in zip(ls, pos):
            ax.annotate(l[2], (l[0], l[1]), xytext=(l[0] + side * xoff, py), textcoords='data',
                        ha='left' if side > 0 else 'right', va='center', fontsize=7.2, color=INK_2, linespacing=1.1,
                        arrowprops=dict(arrowstyle='-', color=GRID, lw=0.7, shrinkA=2, shrinkB=4))
    ax.grid(axis='y', zorder=0)
    ax.set_ylabel('Δ_i  =  dev Amean_i(X1f) − Amean_i(GS12f)   (points)')
    hs = [plt.Line2D([], [], marker=MARK[mm], ls='', color=INK, markersize=6, label=mm) for mm in MACH]
    ax.legend(handles=hs, loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=8, handletextpad=0.3)
    sat = d0['a']
    if degenerate:
        ax.set_xlim(-1, 1)
        ax.set_xticks([0])
        ax.set_xlabel(f'π_i  =  proxyAUC_i(X1f-kNN) − proxyAUC_i(GS12f-kNN)  '
                      f'(0 on every ID up to roundoff, |π| ≤ {max_pi:.1e})')
        rho = '' if main['rho'] is None else \
            f'; ρ = {sg(main["rho"])} is computed on that roundoff'
        title = (f'π is 0 on all {len(dev)} dev IDs (proxy saturated on {sat["n_saturated"]} of {sat["of"]}), '
                 f'so it cannot track Δ\nΔ spans {sg(y.min())} to {sg(y.max())} points{rho}; '
                 f'D0 {"passes" if d0["passed"] else "fails"}')
    else:
        pad = 0.25 * np.ptp(x)
        ax.set_xlim(x.min() - pad, x.max() + pad)
        ax.set_xlabel('π_i  =  proxyAUC_i(X1f-kNN) − proxyAUC_i(GS12f-kNN)')
        rho = 'ρ undefined' if main['rho'] is None else \
            f'Spearman ρ = {sg(main["rho"])}, 95 % CI [{sg(main["ci_lo"])}, {sg(main["ci_hi"])}]'
        title = f'π_i against Δ_i on the {len(dev)} dev IDs: {rho}; D0 {"passes" if d0["passed"] else "fails"}'
    ax.set_title(title, loc='left', fontsize=9.5, color=INK)
    save(fig, 'fig1_pi_vs_delta.png')


# ------------------------------------------------------------------ fig 2: proxyAUC per system, saturation
def fig2():
    rows, J = read(os.path.join(SRC, 'proxy_ids.csv')), read_json(os.path.join(SRC, 'stage1.json'))
    if not rows or not J:
        print('skip fig2: scores/proxy_ids.csv or stage1.json missing')
        return
    vals = np.array([float(r[f'proxyAUC_{s}']) for r in rows for s, _ in SYS])
    lo = min(0.995, vals.min() - 0.0005)
    fig, axs = plt.subplots(1, len(SYS), figsize=(9.6, 3.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (s, lab) in zip(axs, SYS):
        ax.axhline(SAT, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for j, mm in enumerate(MACH):
            for ds, dx in (('dev', -0.17), ('eval', 0.17)):
                v = [float(r[f'proxyAUC_{s}']) for r in rows if r['machine'] == mm and r['set'] == ds]
                xs = j + dx + rng.uniform(-0.07, 0.07, len(v))
                ax.scatter(xs, v, s=22, color=COL[ds], edgecolor=SURFACE, linewidth=1, zorder=3)
        ax.set_xticks(range(len(MACH)))
        ax.set_xticklabels(MACH, rotation=35, ha='right', fontsize=8)
        ax.set_title(lab, fontsize=9, color=INK_2)
        ax.grid(axis='y', zorder=0)
        ax.set_ylim(lo, 1.0004)
    axs[0].set_ylabel('proxyAUC_i (other IDs\' training clips vs ID i\'s)')
    axs[-1].text(len(MACH) - 0.5, SAT, '0.999 (D0(a))', color=MUTED, fontsize=7.5, ha='right', va='top')
    nd = sum(r['set'] == 'dev' for r in rows)
    hs = [plt.Line2D([], [], marker='o', ls='', color=COL[ds], markersize=5.5, label=f'{ds} IDs ({n})')
          for ds, n in (('dev', nd), ('eval', len(rows) - nd))]
    axs[0].legend(handles=hs, loc='lower left', fontsize=8, handletextpad=0.2)
    d = J['descriptive']
    n_all = sum(all(float(r[f'proxyAUC_{s}']) >= SAT for s, _ in SYS) for r in rows)
    sep = d.get('n_ids_perfectly_separated')
    line2 = ''
    if sep:
        nsep = min(sep[s]['dev'] + sep[s]['eval'] for s, _ in SYS)
        mz = min(min(d['separation_margin_z'][s]['dev']['min'], d['separation_margin_z'][s]['eval']['min'])
                 for s, _ in SYS)
        line2 = (f'\n{nsep} of {len(rows)} are perfectly separated under every system; the smallest gap between '
                 f'stand-in anomalies and normals is {mz:.0f} (summed-z units)')
    fig.suptitle(f'{n_all} of {len(rows)} machine IDs reach proxyAUC ≥ 0.999 under all three systems{line2}',
                 x=0.06, ha='left', y=1.07, fontsize=9.5, color=INK)
    save(fig, 'fig2_proxyauc_saturation.png')


# ------------------------------------------------------------------ fig 3: per-ID delta vs baseline & within-type spread
def fig3():
    rows = read(os.path.join(SRC, 'proxy_ids.csv'))
    if not rows:
        print('skip fig3: scores/proxy_ids.csv missing')
        return
    dev = [r for r in rows if r['set'] == 'dev' and r.get('delta') and r.get('dev_Amean_GS12f')]
    if not dev:
        print('skip fig3: no dev truth rows in scores/proxy_ids.csv')
        return
    md_path = os.path.join(HERE, '..', 'beats-router', 'scores', 'machine_delta.csv')
    md_rows = read(md_path)
    pooled = {r['machine']: float(r['delta_X1f_minus_GS12f'])
              for r in (md_rows or []) if r['dataset'] == 'dev'}
    if not pooled:
        print('note fig3: ../beats-router/scores/machine_delta.csv missing; omitting pooled overlay')

    deltas = np.array([float(r['delta']) for r in dev])
    base = np.array([float(r['dev_Amean_GS12f']) for r in dev])

    # Data-backed assertions for headline claims
    zero_base = [float(r['dev_Amean_GS12f']) for r in dev if abs(float(r['delta'])) == 0.0]
    neg_base = [float(r['dev_Amean_GS12f']) for r in dev if float(r['delta']) < 0.0]
    big_base = [float(r['dev_Amean_GS12f']) for r in dev if abs(float(r['delta'])) >= 1.0]
    assert zero_base and min(zero_base) >= 99.9, f'expected all delta=0 IDs >= 99.9, got {min(zero_base)}'
    assert neg_base and max(neg_base) < 96.0, f'expected all negative-delta IDs < 96, got {max(neg_base)}'
    assert big_base and max(big_base) < 96.0, f'expected all |delta|>=1 IDs < 96, got {max(big_base)}'

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True,
                                   gridspec_kw=dict(width_ratios=[1.05, 1.15], wspace=0.10))

    # --- Left panel: per-ID delta grouped by machine type + pooled dev overlay
    axL.axhline(0, color=MUTED, lw=0.8, zorder=1)
    by_m = {mm: sorted([r for r in dev if r['machine'] == mm], key=lambda r: float(r['delta'])) for mm in MACH}
    spreads = {}
    mixed = []
    for j, mm in enumerate(MACH):
        rs = by_m[mm]
        ys = [float(r['delta']) for r in rs]
        spreads[mm] = max(ys) - min(ys)
        if min(ys) < 0 < max(ys):
            mixed.append(mm)
        axL.plot([j, j], [min(ys), max(ys)], color=BLUE, alpha=0.28, lw=2.2, solid_capstyle='round', zorder=2)
        # Spread horizontally only for IDs clustered within 0.04 pts so every ID is visible
        xs = np.full(len(rs), float(j))
        i = 0
        while i < len(rs):
            k = i + 1
            while k < len(rs) and abs(ys[k] - ys[i]) < 0.04:
                k += 1
            if k - i > 1:
                xs[i:k] = j + np.linspace(-0.11, 0.11, k - i)
            i = k
        axL.scatter(xs, ys, marker=MARK[mm], s=48, facecolor=BLUE, edgecolor=SURFACE, linewidth=1.3, zorder=3)
        if mm in pooled:
            pm = pooled[mm]
            axL.plot([j - 0.28, j + 0.28], [pm, pm], color=INK, lw=2.1, solid_capstyle='round', zorder=4)

        # Direct labels for notable within-type extremes
        left_labels = {
            ('pump', 'id_02'): (-8, 0, 'right', 'center'),
            ('pump', 'id_00'): (8, -1, 'left', 'center'),
            ('ToyCar', 'id_01'): (8, 0, 'left', 'center'),
            ('ToyCar', 'id_04'): (0, -10, 'center', 'top'),
            ('ToyConveyor', 'id_02'): (0, 8, 'center', 'bottom'),
            ('ToyConveyor', 'id_03'): (-8, 0, 'right', 'center'),
        }
        for xi, r in zip(xs, rs):
            key = (mm, r['id'])
            if key in left_labels:
                ox, oy, ha, va = left_labels[key]
                dv = float(r['delta'])
                dtxt = '0.00' if abs(dv) == 0 else sg(dv)
                axL.annotate(f'{r["id"]} ({dtxt})', (xi, dv), xytext=(ox, oy), textcoords='offset points',
                             ha=ha, va=va, fontsize=7.4, color=INK)

    axL.set_xticks(range(len(MACH)))
    axL.set_xticklabels(MACH, rotation=25, ha='right', fontsize=8.5)
    axL.set_xlim(-0.55, len(MACH) - 0.45)
    axL.grid(axis='y', zorder=0)
    axL.set_ylabel('Δ_i  =  dev Amean_i(X1f) − Amean_i(GS12f)   (points)')
    l_title = 'Per-ID dev Δ by machine type (with pooled type Δ)' if pooled else 'Per-ID dev Δ by machine type'
    axL.set_title(l_title, loc='left', fontsize=9, color=INK_2, pad=8)

    l_handles = [plt.Line2D([], [], marker='o', ls='', color=BLUE, markersize=5.5,
                            label='dev ID (per-ID Amean; shape = type)')]
    if pooled:
        l_handles.append(plt.Line2D([], [], color=INK, lw=2.1, label='pooled type dev Δ (beats-router)'))
    axL.legend(handles=l_handles, loc='upper right', fontsize=7.6, handletextpad=0.5, borderaxespad=0.3)

    # --- Right panel: per-ID delta vs baseline GS12f Amean
    axR.axhline(0, color=MUTED, lw=0.8, zorder=1)
    axR.axvline(96.0, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    axR.axvspan(74.2, 96.0, color=GRID, alpha=0.32, lw=0, zorder=0)
    # Theoretical upper ceiling: X1f <= 100  =>  delta <= 100 - GS12f
    xc = np.linspace(97.48, 100.0, 50)
    axR.plot(xc, 100.0 - xc, color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=1)
    axR.text(98.5, 1.84, 'X1f = 100 %\nceiling', color=MUTED, fontsize=7.2, ha='left', va='bottom', linespacing=1.15)
    axR.text(95.55, 1.88, 'hard IDs\n(< 96 %)', color=MUTED, fontsize=7.3, ha='right', va='center', linespacing=1.15)

    for mm in MACH:
        sub = [r for r in dev if r['machine'] == mm]
        axR.scatter([float(r['dev_Amean_GS12f']) for r in sub], [float(r['delta']) for r in sub],
                    marker=MARK[mm], s=48, facecolor=BLUE, edgecolor=SURFACE, linewidth=1.3, zorder=3)

    # Direct labels for non-ceiling notable IDs (avoiding collisions)
    right_labels = {
        ('pump', 'id_02'): ((-8, 0), 'right', 'center', False),
        ('ToyCar', 'id_01'): ((-8, 0), 'right', 'center', False),
        ('ToyCar', 'id_02'): ((-14, 10), 'right', 'bottom', True),
        ('valve', 'id_06'): ((-22, 6), 'right', 'center', True),
        ('slider', 'id_02'): ((-8, 2), 'right', 'center', False),
        ('pump', 'id_06'): ((-14, -10), 'right', 'top', True),
        ('ToyConveyor', 'id_02'): ((-4, 8), 'left', 'bottom', False),
        ('fan', 'id_04'): ((8, 4), 'left', 'bottom', False),
        ('pump', 'id_00'): ((8, -1), 'left', 'center', False),
        ('ToyConveyor', 'id_01'): ((-8, -1), 'right', 'center', False),
        ('ToyConveyor', 'id_03'): ((8, -1), 'left', 'center', False),
    }
    by_key = {(r['machine'], r['id']): r for r in dev}
    for key, ((ox, oy), ha, va, use_arrow) in right_labels.items():
        r = by_key[key]
        bx, dy = float(r['dev_Amean_GS12f']), float(r['delta'])
        kw = dict(arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6, shrinkA=1, shrinkB=4)) if use_arrow else {}
        axR.annotate(tag(r), (bx, dy), xytext=(ox, oy), textcoords='offset points',
                     ha=ha, va=va, fontsize=7.3, color=INK_2, **kw)

    # Callout for the 9 IDs stacked at delta = 0 near GS12f = 100%
    axR.annotate(f'{len(zero_base)} IDs at Δ = 0\n(GS12f ≥ {min(zero_base):.2f} %)',
                 (100.0, 0.0), xytext=(102.0, -0.66), textcoords='data',
                 ha='right', va='center', fontsize=7.4, color=INK, linespacing=1.15,
                 arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7, shrinkA=2, shrinkB=5))

    axR.set_xlim(74.2, 102.4)
    axR.set_ylim(-0.92, 2.52)
    axR.set_xlabel('baseline dev Amean_i(GS12f)   (%)')
    axR.grid(axis='y', zorder=0)
    axR.set_title('Per-ID dev Δ vs. baseline GS12f Amean', loc='left', fontsize=9, color=INK_2, pad=8)

    # Machine-type marker legend in upper-left empty whitespace of right panel
    m_handles = [plt.Line2D([], [], marker=MARK[mm], ls='', color=BLUE, markersize=5.8, label=mm) for mm in MACH]
    axR.legend(handles=m_handles, loc='upper left', ncol=2, fontsize=7.6,
               handletextpad=0.3, columnspacing=0.9, borderaxespad=0.4)

    max_m = max(spreads, key=spreads.get)
    title = (f'Within-type dev Δ spans up to {spreads[max_m]:.2f} pts ({max_m}; opposite signs on '
             f'{" and ".join(mixed)}), explaining beats-router\'s ID shift\n'
             f'All {len(zero_base)} IDs at Δ = 0 sit at the GS12f ceiling (≥ {min(zero_base):.2f} %); '
             f'every loss ({len(neg_base)}) and > 1 pt gain ({len(big_base)}) occurs on hard IDs (< 96 %)')
    fig.suptitle(title, x=0.06, ha='left', y=1.03, fontsize=9.5, color=INK)
    save(fig, 'fig3_perid_delta_vs_baseline.png')


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
