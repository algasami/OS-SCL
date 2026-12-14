"""Figures for synthesis/grand-ensemble. Reads scores/ only; skips a figure whose inputs are missing.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Colour = whether a candidate contains `sb_spec` (orange) or not (blue); the pick is labelled in bold;
references (A8, F1k) are achromatic. Dev vs eval series: blue = dev, orange = eval.
"""
import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
BLUE_LT, ORANGE_LT = '#a8c8f0', '#f6baa1'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
ORDER = ['G8', 'GA16', 'GS12', 'GT12', 'GST16', 'GAST24', 'NG18', 'FAST42', 'ALL50', 'GREEDY']
HAS_S = {'GS12', 'GST16', 'GAST24', 'NG18', 'FAST42', 'ALL50', 'GREEDY'}
TYPE_NAME = {'G': 'ao_nogain', 'A': 'la_aug', 'P': 'fr_f1', 'Ga': 'la_gate', 'E': 'la_eca', 'S': 'sb_spec',
             'T': 'tp', 'PM': 'pm', 'TS': 'soup', 'O': 'old relu', 'B': 'BEATs*'}


def fs(v, dp=2):
    """Signed delta string with unicode minus; avoids −0.00."""
    if abs(v) < 0.5 * 10 ** (-dp):
        return f'0.{"0" * dp}'
    return f'{v:+.{dp}f}'.replace('-', '−')


def ordinal(n):
    return f'{n}{"tsnrhtdd"[(n // 10 % 10 != 1) * (n % 10 < 4) * n % 10 :: 4]}'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def read(name):
    p = os.path.join(SCORES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def jload(name):
    p = os.path.join(SCORES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def systems(name):
    """{system: {'Amean':..., 'AUC':..., machine: AUC, machine+'_Amean': ..., (machine, id): AUC}}"""
    r = read(name)
    if not r:
        return None
    out = {}
    for x in r:
        d = out.setdefault(x['system'], {})
        if x['scope'] == 'overall':
            d.update({k: float(x[k]) for k in ('AUC', 'pAUC', 'mAUC', 'Amean')})
        elif x['id']:
            d[(x['scope'], x['id'])] = float(x['AUC'])
        else:
            d[x['scope']] = float(x['AUC'])
            d[x['scope'] + '_Amean'] = float(x['Amean'])
    return out


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + name)


# ------------------------------------------------- fig1: every candidate, dev and eval
def fig1_candidates():
    sd, se = systems('systems_dev.csv'), systems('systems_eval.csv')
    sel = jload('selection_dev.json')
    if not sd or not sel:
        print('skip fig1_candidates: no systems_dev.csv / selection_dev.json')
        return
    pick = sel['x0_pick']
    be = jload('bootstrap_eval.json')
    panels = [('dev', sd)] + ([('eval', se)] if se else [])
    rows = ORDER + ['A8']
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (ds, s) in zip(axes[0], panels):
        g8, a8 = s['G8']['Amean'], s['A8']['Amean']
        ax.axvline(a8, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.axvline(g8, color=INK_2, lw=0.8, ls=':', zorder=1)
        for yi, n in zip(y, rows):
            v = s[n]['Amean']
            c = MUTED if n == 'A8' else (ORANGE if n in HAS_S else BLUE)
            ax.plot([a8, v], [yi, yi], color=c, lw=1.2, alpha=0.45, zorder=2)
            ax.scatter([v], [yi], s=52, color=c, edgecolor=SURFACE, lw=1.4, zorder=3)
            txt = f'{v:.2f}'
            if n != 'A8':
                txt += f'  ({fs(v - a8)})'
            if ds == 'eval' and be and f'{n}-A8' in be:
                lo, hi = be[f'{n}-A8']['mean_AUC_pAUC'][1:]
                txt += f' [{fs(lo)}, {fs(hi)}]'
            ax.annotate(txt, (max(v, a8), yi), xytext=(8, 0), textcoords='offset points', va='center',
                        fontsize=7.5, color=INK, fontweight='bold' if n == pick else 'normal')
        vals = [s[n]['Amean'] for n in rows]
        ax.set_xlim(min(vals) - 0.1, max(vals) + (0.95 if ds == 'eval' else 0.45))
        ax.grid(axis='x')
        ax.set_title(f'{ds} Amean, Σ S1′ (Δ vs A8' + (', paired 95%)' if ds == 'eval' else ')'),
                     loc='left', fontsize=9.5)
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels([f'{n}  ← pick' if n == pick else ('A8 (bar)' if n == 'A8' else n) for n in rows])
    for t in axes[0][0].get_yticklabels():
        if t.get_text().startswith(pick + ' '):
            t.set_fontweight('bold')
    dec = jload('decisions.json')
    title = f'Dev pick {pick}: {fs(sd[pick]["Amean"] - sd["G8"]["Amean"])} over G8 on dev'
    if se and dec:
        d1 = dec['D1']
        assert d1['ci95_vs_A8'][0] <= 0 and not d1['replaces_A8']
        title += (f'; on eval {fs(d1["eval_delta_vs_A8"])} vs A8 [{fs(d1["ci95_vs_A8"][0])}, '
                  f'{fs(d1["ci95_vs_A8"][1])}] — ' + ('replaces A8' if d1['replaces_A8'] else 'tie, A8 stays'))
    fig.suptitle(title, x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.03, 'Orange = contains sb_spec, blue = does not, grey = E2′[A8] (dashed line). Dotted line = G8. '
             'All candidates were fixed before dev was scored; the pick was made on dev only.', fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig1_candidates.png')


# ------------------------------------------------- fig2: between-type diversity
def fig2_diversity():
    sets = [(ds, read(f'type_corr_{ds}.csv')) for ds in ('dev', 'eval')]
    sets = [(ds, r) for ds, r in sets if r]
    if not sets:
        print('skip fig2_diversity: no type_corr_*.csv')
        return
    cmap = LinearSegmentedColormap.from_list('blue1', ['#f2f6fc', '#9cc1ec', BLUE, '#123c70'])
    fig, axes = plt.subplots(1, len(sets), figsize=(5.0 * len(sets), 4.4), squeeze=False)
    sub = ''
    for idx_s, (ax, (ds, r)) in enumerate(zip(axes[0], sets)):
        types = [x['type'] for x in r]
        C = np.array([[float(x[t]) for t in types] for x in r])
        lo = np.floor(C[~np.eye(len(types), dtype=bool)].min() * 20) / 20
        im = ax.imshow(C, cmap=cmap, vmin=lo, vmax=1.0)
        for i in range(len(types)):
            for j in range(len(types)):
                if i != j:
                    v = C[i, j]
                    ax.text(j, i, f'{v:.2f}'[1:] if v < 1 else '1', ha='center', va='center', fontsize=6.3,
                            color=SURFACE if (v - lo) / (1 - lo) > 0.55 else INK)
        lab = [TYPE_NAME.get(t, t) for t in types]
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels(lab, rotation=55, ha='right', fontsize=7.5)
        ax.set_yticks(range(len(types)))
        ax.set_yticklabels(lab, fontsize=7.5)
        ax.spines[:].set_visible(False)
        ax.set_title(f'{ds}: score correlation between type means', loc='left', fontsize=9.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
        if idx_s == 0 and 'S' in types and 'G' in types:
            ix = types.index('G')
            assert C[ix, types.index('S')] < min(C[ix, types.index(t)] for t in ('A', 'T', 'TS'))
            near = sorted(((C[ix, j], types[j]) for j in range(len(types)) if j != ix and types[j] not in ('B',)),
                          reverse=True)
            sub = ', '.join(f'{TYPE_NAME[t]} {v:.2f}' for v, t in near[:4])
    fig.suptitle('sb_spec is the least correlated strong type (≈0.90 with ao_nogain); tp, soup and la_aug are near-copies',
                 x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.04, 'Pearson correlation of type-mean S1′ (BEATs*: zK′, external pretraining) within each machine ID, '
             f'averaged over IDs. Closest to ao_nogain on {sets[0][0]}: {sub}.', fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig2_diversity.png')


# ------------------------------------------------- fig3: greedy trace and selection optimism
def fig3_selection():
    sel = jload('selection_dev.json')
    if not sel:
        print('skip fig3_selection: no selection_dev.json')
        return
    gt = read('greedy_trace.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    ax = axes[0]
    tr = [t for t in sel['greedy_trace']]
    xs = [t['step'] for t in tr]
    ax.plot([t['step'] for t in tr if t['taken']], [t['amean'] for t in tr if t['taken']], color=BLUE, lw=2,
            marker='o', ms=7, mec=SURFACE, mew=1.4, label='dev (selection)')
    nt = [t for t in tr if not t['taken']]
    if nt:
        last = [t for t in tr if t['taken']][-1]
        ax.plot([last['step'], nt[0]['step']], [last['amean'], nt[0]['amean']], color=BLUE, lw=1.2, ls=':')
        ax.scatter([nt[0]['step']], [nt[0]['amean']], s=50, facecolor=SURFACE, edgecolor=BLUE, lw=1.4, zorder=3)
    for t in tr:
        if t['step'] == 1:
            xyoff, ha = (8, -11), 'left'
        elif not t['taken']:
            xyoff, ha = (-4, 9), 'right'
        else:
            xyoff, ha = (0, 8), 'center'
        ax.annotate(('+' if t['taken'] else 'stop: +') + TYPE_NAME[t['type']], (t['step'], t['amean']),
                    xytext=xyoff, textcoords='offset points', ha=ha, fontsize=7.5, color=INK)
    ys_all = [t['amean'] for t in tr]
    if gt:
        ev_vals = [float(r['eval_Amean']) for r in gt]
        ys_all.extend(ev_vals)
        ax.plot([int(r['step']) for r in gt], ev_vals, color=ORANGE, lw=2, marker='o',
                ms=7, mec=SURFACE, mew=1.4, label='eval (descriptive)')
    ax.set_xticks(xs)
    ax.set_xlim(min(xs) - 0.18, max(xs) + 0.25)
    ax.set_ylim(min(ys_all) - 0.04, max(ys_all) + 0.055)
    ax.set_xlabel('greedy step (one type-mean block added)')
    ax.set_ylabel('Amean (%)')
    ax.grid(axis='y')
    ax.legend(loc='lower right', fontsize=7.5)
    ax.set_title('GREEDY type-block selection', loc='left', fontsize=9.5)

    ax = axes[1]
    o1 = sel['O1']['splits']
    for name, c in (('GS12', ORANGE), ('GREEDY', BLUE)):
        pts = [(r['delta_A'], r['delta_B']) for r in o1 if r['pick'] == name]
        if pts:
            a, b = np.array(pts).T
            ax.scatter(a, b, s=40, color=c, edgecolor=SURFACE, lw=1.2, zorder=3,
                       label=f'half-A pick {name} ({len(pts)}): {fs(a.mean())} → {fs(b.mean())}')
    other = [(r['delta_A'], r['delta_B']) for r in o1 if r['pick'] not in ('GS12', 'GREEDY')]
    if other:
        a, b = np.array(other).T
        ax.scatter(a, b, s=40, color=MUTED, edgecolor=SURFACE, lw=1.2, label=f'other picks ({len(other)})')
    lim = [0, max(max(r['delta_A'], r['delta_B']) for r in o1) + 0.05]
    ax.plot(lim, lim, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel('Δ Amean pick − G8 on half A (selection)')
    ax.set_ylabel('Δ on half B (held out)')
    ax.grid()
    ax.legend(loc='upper left', fontsize=7.2)
    ax.set_title(f'O1: 20 clip split-halves, optimism {fs(sel["O1"]["optimism"])}', loc='left', fontsize=9.5)
    fig.suptitle(f'On held-out dev halves GREEDY\'s lead over G8 shrinks, GS12\'s holds '
                 f'(pick\'s honest margin over G8 {fs(sel["O1"]["honest_margin_vs_G8"])})', x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.03, 'Dashed diagonal = no shrinkage. Points below it lost part of their selection-half lead.',
             fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig3_selection.png')


# ------------------------------------------------- fig4: per machine, dev vs eval
def fig4_machines():
    sd, se = systems('systems_dev.csv'), systems('systems_eval.csv')
    sel = jload('selection_dev.json')
    if not sd or not sel:
        print('skip fig4_machines: inputs missing')
        return
    pick = sel['x0_pick']
    xd, xe = systems('x1_dev.csv'), systems('x1_eval.csv')
    x1 = sel['x1_pick']
    n_pan = 2 if (xd and xe) else 1
    fig, axes = plt.subplots(1, n_pan, figsize=(5.5 * n_pan, 3.85), squeeze=False)
    x = np.arange(len(MACH))
    w = 0.36
    series = [('dev', sd, BLUE)] + ([('eval', se, ORANGE)] if se else [])
    ax = axes[0][0]
    all_d = []
    for k, (ds, s, c) in enumerate(series):
        d = [s[pick][m + '_Amean'] - s['G8'][m + '_Amean'] for m in MACH]
        all_d.extend(d)
        xx = x + (k - (len(series) - 1) / 2) * w
        ax.bar(xx, d, width=w - 0.04, color=c, label=ds, zorder=2)
        for xi, v in zip(xx, d):
            ax.annotate(fs(v), (xi, v), xytext=(0, 3 if v >= 0 else -10), textcoords='offset points',
                        ha='center', fontsize=6.8, color=INK)
    ax.axhline(0, color=INK_2, lw=0.8)
    span = max(all_d) - min(all_d)
    ax.set_ylim(min(min(all_d), 0) - 0.14 * span, max(max(all_d), 0) + 0.14 * span)
    ax.set_xticks(x)
    ax.set_xticklabels(MACH, fontsize=8)
    ax.set_ylabel(f'Δ Amean per machine, {pick} − G8')
    ax.grid(axis='y')
    ax.legend(fontsize=7.5, loc='upper right')
    ax.set_title(f'from scratch: {pick} − G8', loc='left', fontsize=9.5)
    if n_pan == 2:
        ax = axes[0][1]
        all_d2 = []
        for k, (ds, s, c) in enumerate((('dev', xd, BLUE), ('eval', xe, ORANGE))):
            d = [s[x1][m + '_Amean'] - s['F1k'][m + '_Amean'] for m in MACH]
            all_d2.extend(d)
            xx = x + (k - 0.5) * w
            ax.bar(xx, d, width=w - 0.04, color=c, label=ds, zorder=2)
            for xi, v in zip(xx, d):
                ax.annotate(fs(v), (xi, v), xytext=(0, 3 if v >= 0 else -10), textcoords='offset points',
                            ha='center', fontsize=6.8, color=INK)
        ax.axhline(0, color=INK_2, lw=0.8)
        span2 = max(all_d2) - min(all_d2)
        ax.set_ylim(min(min(all_d2), 0) - 0.13 * span2, max(max(all_d2), 0) + 0.15 * span2)
        ax.set_xticks(x)
        ax.set_xticklabels(MACH, fontsize=8)
        ax.set_ylabel('Δ Amean per machine, X1 − F1k')
        ax.grid(axis='y')
        ax.legend(fontsize=7.5, loc='upper right')
        ax.set_title('WITH EXTERNAL PRETRAINING: X1 − F1k\n(D2 passes, thinly; mostly the GS12-vs-A8 swap; pending fresh seeds)',
                     loc='left', fontsize=9)
    sub = ''
    if se:
        dp = se[pick][('ToyCar', 'id_05')] - se['G8'][('ToyCar', 'id_05')]
        sub = f' Eval ToyCar id_05 AUC {se[pick][("ToyCar", "id_05")]:.2f} ({fs(dp)} vs G8).'
    ttl = f'Where {pick} gains and loses vs G8, dev vs eval'
    if se:
        ttl = (f'{pick}\'s fan and pump gains hold on eval; its dev ToyConveyor gain reverses. '
               f'X1 − F1k gains fan/pump/ToyConveyor, not ToyCar')
    fig.suptitle(ttl, x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.03, 'Amean = mean(AUC, pAUC) per machine.' + sub, fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig4_machines.png')


# ------------------------------------------------- fig5: X1 BEATs weight sweep & ToyCar/ToyConveyor trade-off
def fig5_x1_weight_sweep():
    sd, se = systems('systems_dev.csv'), systems('systems_eval.csv')
    xd, xe = systems('x1_dev.csv'), systems('x1_eval.csv')
    bd, be = jload('bootstrap_dev.json'), jload('bootstrap_eval.json')
    sel = jload('selection_dev.json')
    if not (sd and se and xd and xe and bd and be and sel):
        print('skip fig5_x1_weight_sweep: inputs missing')
        return

    ratios = [
        ('GS12', '0\n(GS12)', 'r=0 (GS12)'),
        ('X1[r=0.375]', '3/8\n(dev pick)', 'r=3/8 (pick)'),
        ('X1[r=0.75]', '3/4', 'r=3/4'),
        ('X1[r=1.5]', '3/2', 'r=3/2'),
    ]
    pick_x1 = sel['x1_pick']
    f1k_d, f1k_e = xd['F1k']['Amean'], xe['F1k']['Amean']
    dev_am = [sd['GS12']['Amean'] if k == 'GS12' else xd[k]['Amean'] for k, _, _ in ratios]
    ev_am = [se['GS12']['Amean'] if k == 'GS12' else xe[k]['Amean'] for k, _, _ in ratios]
    ev_tc = [se['GS12']['ToyCar'] if k == 'GS12' else xe[k]['ToyCar'] for k, _, _ in ratios]
    ev_ty = [se['GS12']['ToyConveyor'] if k == 'GS12' else xe[k]['ToyConveyor'] for k, _, _ in ratios]

    # Data assertions backing the title and panel claims
    assert pick_x1 == 'X1[r=0.375]'
    assert dev_am[1] > dev_am[2] > dev_am[3]
    assert ev_am[2] > ev_am[1] > ev_am[3] > ev_am[0]
    assert be['X1[r=0.375]-F1k']['mean_AUC_pAUC'][1] > 0
    assert ev_tc[3] > ev_tc[2] > ev_tc[1] > ev_tc[0]
    assert ev_ty[0] > ev_ty[1] > ev_ty[2] > ev_ty[3]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.35))

    # --- Left panel: dev & eval Amean vs BEATs ratio r + F1k bars & paired 95% CIs vs F1k
    ax = axes[0]
    x = np.arange(len(ratios), dtype=float)
    dx = 0.085
    xd_pos, xe_pos = x - dx, x + dx

    ax.axhline(f1k_e, color=INK_2, lw=1.0, ls=(0, (5, 3)), zorder=1)
    ax.axhline(f1k_d, color=MUTED, lw=1.0, ls=':', zorder=1)
    ax.text(3.22, f1k_e + 0.014, f'F1k eval {f1k_e:.2f}', fontsize=7.5, color=INK_2, ha='left', va='bottom')
    ax.text(3.22, f1k_d - 0.014, f'F1k dev {f1k_d:.2f}', fontsize=7.5, color=MUTED, ha='left', va='top')

    ax.plot(xd_pos, dev_am, color=BLUE, lw=1.8, zorder=2, label='dev (selects r = 3/8)')
    ax.plot(xe_pos, ev_am, color=ORANGE, lw=1.8, zorder=2, label='eval (peaks at r = 3/4)')

    for i, (k, _, _) in enumerate(ratios):
        is_pick = (k == pick_x1)
        sz = 68 if is_pick else 46
        ax.scatter([xd_pos[i]], [dev_am[i]], s=sz, color=BLUE,
                   edgecolor=INK if is_pick else SURFACE, lw=1.4, zorder=4)
        ax.scatter([xe_pos[i]], [ev_am[i]], s=sz, color=ORANGE,
                   edgecolor=INK if is_pick else SURFACE, lw=1.4, zorder=4)
        if k != 'GS12':
            d_lo, d_hi = bd[f'{k}-F1k']['mean_AUC_pAUC'][1:]
            e_lo, e_hi = be[f'{k}-F1k']['mean_AUC_pAUC'][1:]
            # Plot F1k + paired CI(X1 - F1k) so clearing the F1k line <=> CI lower bound > 0
            ax.errorbar(xd_pos[i], dev_am[i],
                        yerr=[[max(0.0, dev_am[i] - (f1k_d + d_lo))], [max(0.0, (f1k_d + d_hi) - dev_am[i])]],
                        fmt='none', ecolor=BLUE, elinewidth=1.5, capsize=3, capthick=1.2, alpha=0.85, zorder=3)
            ax.errorbar(xe_pos[i], ev_am[i],
                        yerr=[[max(0.0, ev_am[i] - (f1k_e + e_lo))], [max(0.0, (f1k_e + e_hi) - ev_am[i])]],
                        fmt='none', ecolor=ORANGE, elinewidth=1.5, capsize=3, capthick=1.2, alpha=0.9, zorder=3)
            ev_top = f1k_e + e_hi
            ax.annotate(f'{ev_am[i]:.2f}\n({fs(ev_am[i] - f1k_e)})',
                        (xe_pos[i], ev_top), xytext=(2, 4), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7.2, color=INK,
                        fontweight='bold' if is_pick else 'normal')
            if i == 1:
                ax.annotate(f'{dev_am[i]:.2f}', (xd_pos[i], dev_am[i]), xytext=(-7, 0),
                            textcoords='offset points', ha='right', va='center', fontsize=7.2,
                            color=INK, fontweight='bold')
            else:
                ax.annotate(f'{dev_am[i]:.2f}', (xd_pos[i], f1k_d + d_lo), xytext=(-2, -5),
                            textcoords='offset points', ha='center', va='top', fontsize=7.2, color=INK)
        else:
            ax.annotate(f'{dev_am[i]:.2f}', (xd_pos[i], dev_am[i]), xytext=(-2, -10),
                        textcoords='offset points', ha='center', va='top', fontsize=7.2, color=INK)
            ax.annotate(f'{ev_am[i]:.2f}', (xe_pos[i], ev_am[i]), xytext=(0, -10),
                        textcoords='offset points', ha='center', va='top', fontsize=7.2, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in ratios], fontsize=8)
    for t in ax.get_xticklabels():
        if 'dev pick' in t.get_text():
            t.set_fontweight('bold')
    ax.set_xlim(-0.42, 4.02)
    ax.set_ylim(94.78, 95.82)
    ax.set_xlabel('BEATs weight ratio r  (W_BEATs / W_GS12)')
    ax.set_ylabel('Amean (%)')
    ax.grid(axis='y')
    ax.legend(loc='upper left', fontsize=7.5)
    ax.set_title('WITH EXTERNAL PRETRAINING: Amean vs r (95% CI vs F1k)', loc='left', fontsize=9.2)

    # --- Right panel: eval ToyCar AUC vs eval ToyConveyor AUC across r
    ax = axes[1]
    ax.plot(ev_tc, ev_ty, color=ORANGE, lw=1.8, zorder=2)
    for i in range(len(ratios) - 1):
        xm, ym = 0.5 * (ev_tc[i] + ev_tc[i + 1]), 0.5 * (ev_ty[i] + ev_ty[i + 1])
        ax.annotate('', xy=(xm + 0.01 * (ev_tc[i + 1] - ev_tc[i]), ym + 0.01 * (ev_ty[i + 1] - ev_ty[i])),
                    xytext=(ev_tc[i], ev_ty[i]),
                    arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.3, shrinkA=6, shrinkB=0), zorder=2)

    offsets = [
        ((8, -14), 'left', 'top'),       # r=0 (GS12)
        ((0, 10), 'center', 'bottom'),   # r=3/8 (dev pick)
        ((8, 6), 'left', 'bottom'),      # r=3/4
        ((-8, -2), 'right', 'center'),   # r=3/2
    ]
    for i, (k, _, short) in enumerate(ratios):
        is_pick = (k == pick_x1)
        ax.scatter([ev_tc[i]], [ev_ty[i]], s=72 if is_pick else 50, color=ORANGE,
                   edgecolor=INK if is_pick else SURFACE, lw=1.4, zorder=4)
        xyoff, ha, va = offsets[i]
        lbl = f'{short}\n({ev_tc[i]:.2f}, {ev_ty[i]:.2f})'
        ax.annotate(lbl, (ev_tc[i], ev_ty[i]), xytext=xyoff, textcoords='offset points',
                    ha=ha, va=va, fontsize=7.3, color=INK, fontweight='bold' if is_pick else 'normal')

    # Achromatic F1k reference point
    f1k_tc, f1k_ty = xe['F1k']['ToyCar'], xe['F1k']['ToyConveyor']
    ax.scatter([f1k_tc], [f1k_ty], s=58, marker='s', color=INK_2, edgecolor=SURFACE, lw=1.3, zorder=4)
    ax.annotate(f'F1k (A8 + B3, r=3/8)\n({f1k_tc:.2f}, {f1k_ty:.2f})', (f1k_tc, f1k_ty),
                xytext=(-10, -2), textcoords='offset points', ha='right', va='center',
                fontsize=7.3, color=INK_2)
    ax.plot([f1k_tc, ev_tc[1]], [f1k_ty, ev_ty[1]], color=MUTED, lw=0.9, ls=':', zorder=1)
    ax.annotate(f'{fs(ev_ty[1] - f1k_ty)} ToyConv\nat matched ToyCar',
                (0.5 * (f1k_tc + ev_tc[1]), 0.5 * (f1k_ty + ev_ty[1])),
                xytext=(-8, 0), textcoords='offset points', ha='right', va='center',
                fontsize=7.0, color=INK_2)

    ax.set_xlim(95.70, 98.95)
    ax.set_ylim(88.55, 89.92)
    ax.set_xlabel('eval ToyCar AUC (%)')
    ax.set_ylabel('eval ToyConveyor AUC (%)')
    ax.grid()
    ax.set_title('Eval trade-off: heavier BEATs lifts ToyCar, erodes ToyConveyor', loc='left', fontsize=9.2)

    d_pick = ev_am[1] - f1k_e
    ci_lo, ci_hi = be['X1[r=0.375]-F1k']['mean_AUC_pAUC'][1:]
    fig.suptitle(f'Dev picks r = 3/8 ({dev_am[1]:.2f}); eval peaks at r = 3/4 ({ev_am[2]:.2f}) as BEATs trades ToyConveyor for ToyCar',
                 x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.04,
             f'WITH EXTERNAL PRETRAINING (D2). Left error bars show F1k + paired 95% CI(X1 − F1k); clearing the matching F1k line means CI > 0. '
             f'Dev pick X1[r=3/8] vs F1k on eval: {fs(d_pick)} [{fs(ci_lo)}, {fs(ci_hi)}].',
             fontsize=7.4, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig5_x1_weight_sweep.png')


# ------------------------------------------------- fig6: 53-member pool & D3 dev/eval reversal
def fig6_pool_reversal():
    mem = read('members.csv')
    sd, se = systems('systems_dev.csv'), systems('systems_eval.csv')
    if not (mem and sd and se):
        print('skip fig6_pool_reversal: inputs missing')
        return

    by_run = defaultdict(dict)
    for r in mem:
        by_run[(r['type'], r['run'])][r['dataset']] = float(r['mean_AUC_pAUC'])
    assert len(by_run) == 53

    by_type = defaultdict(list)
    for (t, _), d in by_run.items():
        by_type[t].append((d['dev'], d['eval']))

    strong_t = ['G', 'A', 'S', 'T', 'TS']
    weak_t = ['P', 'Ga', 'E', 'PM', 'O']
    ext_t = ['B']
    markers = {
        'G': 'o', 'S': 'D', 'TS': '^', 'T': 's', 'A': 'v',
        'E': '^', 'Ga': 's', 'O': 'v', 'PM': 'D', 'P': 'o',
        'B': 'P',
    }
    colors = {t: BLUE for t in strong_t}
    colors.update({t: ORANGE for t in weak_t})
    colors.update({t: GREEN for t in ext_t})

    t_means = {t: (np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts])) for t, pts in by_type.items()}

    # Rankings among the 10 pre-registered candidates (and 10 fixed pools incl. A8)
    ranked_dev = sorted(ORDER, key=lambda k: -sd[k]['Amean'])
    ranked_eval = sorted(ORDER, key=lambda k: -se[k]['Amean'])
    fixed10 = [k for k in ORDER if k != 'GREEDY'] + ['A8']
    ranked_dev_fix = sorted(fixed10, key=lambda k: -sd[k]['Amean'])
    rk_df, rk_da = ranked_dev.index('FAST42') + 1, ranked_dev.index('ALL50') + 1
    rk_ef, rk_ea = ranked_eval.index('FAST42') + 1, ranked_eval.index('ALL50') + 1
    rk_dff, rk_daf = ranked_dev_fix.index('FAST42') + 1, ranked_dev_fix.index('ALL50') + 1

    # Data assertions
    assert max(t_means[t][0] for t in weak_t) < min(t_means[t][0] for t in strong_t) - 0.9
    assert all(t_means[t][1] > t_means[t][0] + 0.7 for t in weak_t)
    assert (rk_df, rk_da) == (9, 10) and (rk_ef, rk_ea) == (1, 2)
    assert (rk_dff, rk_daf) == (8, 10)
    f42_tc_e = se['FAST42']['ToyCar'] - se['GS12']['ToyCar']
    a50_tc_e = se['ALL50']['ToyCar'] - se['GS12']['ToyCar']
    f42_tc_d = sd['FAST42']['ToyCar'] - sd['GS12']['ToyCar']
    a50_tc_d = sd['ALL50']['ToyCar'] - sd['GS12']['ToyCar']
    assert f42_tc_e > 1.3 and a50_tc_e > 1.4 and f42_tc_d < 0 and a50_tc_d < 0

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.45))

    # --- Left panel: single-member dev vs eval Amean across all 53 members
    ax = axes[0]
    lo, hi = 91.75, 95.08
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(92.05, 92.20, 'eval = dev', fontsize=7.2, color=MUTED, rotation=40, ha='left', va='bottom')
    ax.axvline(93.35, color=MUTED, lw=0.8, ls=':', zorder=1)
    ax.text(93.29, 94.96, '← dev-weak lag (~1.3 pts)', fontsize=7.2, color=INK_2, ha='right', va='top')

    for t in strong_t + weak_t + ext_t:
        pts = np.array(by_type[t])
        ax.scatter(pts[:, 0], pts[:, 1], s=22, marker=markers[t], color=colors[t],
                   alpha=0.32, edgecolor=SURFACE, lw=0.4, zorder=2)
    for t in strong_t + weak_t + ext_t:
        mx, my = t_means[t]
        ax.scatter([mx], [my], s=68, marker=markers[t], color=colors[t],
                   edgecolor=SURFACE, lw=1.3, zorder=4)

    # Direct dark-ink labels for all 11 type means (including green BEATs*)
    lbl_cfg = {
        'TS': ('TS (soup)', (-8, 6), 'right', 'bottom', True),
        'G': ('G (ao_nogain)', (10, -2), 'left', 'center', True),
        'A': ('A (la_aug)', (-8, 12), 'right', 'bottom', True),
        'T': ('T (tp)', (8, -8), 'left', 'top', True),
        'S': ('S (sb_spec)', (6, -12), 'left', 'top', True),
        'E': ('E (eca)', (-10, 8), 'right', 'bottom', True),
        'Ga': ('Ga (gate)', (-12, 4), 'right', 'center', True),
        'O': ('O (old)', (10, 4), 'left', 'center', True),
        'PM': ('PM', (-12, -3), 'right', 'center', True),
        'P': ('P (plain)', (10, -10), 'left', 'top', True),
        'B': ('B (BEATs*, zK′)', (8, -2), 'left', 'center', False),
    }
    for t, (txt, xyoff, ha, va, use_arrow) in lbl_cfg.items():
        mx, my = t_means[t]
        ap = dict(arrowstyle='-', color=MUTED, lw=0.65, shrinkA=0, shrinkB=4) if use_arrow else None
        ax.annotate(txt, (mx, my), xytext=xyoff, textcoords='offset points',
                    ha=ha, va=va, fontsize=7.2, color=INK, arrowprops=ap, zorder=5)

    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=BLUE, markeredgecolor=SURFACE, ms=6.5,
               label='dev-strong (G, A, S, T, TS; n=26)'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=ORANGE, markeredgecolor=SURFACE, ms=6.5,
               label='dev-weak (P, Ga, E, PM, O; n=24)'),
        Line2D([0], [0], marker='P', color='none', markerfacecolor=GREEN, markeredgecolor=SURFACE, ms=7.0,
               label='external BEATs* (B, zK′; n=3)'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=7.2)
    ax.set_xlim(90.0, 94.92)
    ax.set_ylim(91.75, 95.08)
    ax.set_xlabel('single-member dev Amean (%)')
    ax.set_ylabel('single-member eval Amean (%)')
    ax.grid()
    ax.set_title('All 53 members: P, Ga, E, PM, O lag on dev but match on eval', loc='left', fontsize=9.2)

    # --- Right panel: per-machine ΔAUC of FAST42 − GS12 and ALL50 − GS12, dev vs eval
    ax = axes[1]
    x = np.arange(len(MACH), dtype=float)
    w = 0.19
    series = [
        ('FAST42 − GS12 (dev)', sd, 'FAST42', BLUE, BLUE, -0.295),
        ('ALL50 − GS12 (dev)', sd, 'ALL50', BLUE_LT, BLUE, -0.105),
        ('FAST42 − GS12 (eval)', se, 'FAST42', ORANGE, ORANGE, +0.105),
        ('ALL50 − GS12 (eval)', se, 'ALL50', ORANGE_LT, ORANGE, +0.295),
    ]
    vals_by_key = {}
    all_v = []
    for lbl, s, sys_name, fc, ec, off in series:
        d = [s[sys_name][m] - s['GS12'][m] for m in MACH]
        vals_by_key[(sys_name, 'dev' if s is sd else 'eval')] = d
        all_v.extend(d)
        ax.bar(x + off, d, width=w - 0.015, facecolor=fc, edgecolor=ec, lw=0.9, label=lbl, zorder=2)

    # Clean direct annotations on all notable bars
    for i, m in enumerate(MACH):
        fd, ad = vals_by_key[('FAST42', 'dev')][i], vals_by_key[('ALL50', 'dev')][i]
        fe, ae = vals_by_key[('FAST42', 'eval')][i], vals_by_key[('ALL50', 'eval')][i]
        if m == 'ToyCar':
            ax.annotate(fs(fe), (x[i] + 0.105, fe), xytext=(-4, 3), textcoords='offset points',
                        ha='right', va='bottom', fontsize=7.0, color=INK, fontweight='bold')
            ax.annotate(fs(ae), (x[i] + 0.295, ae), xytext=(2, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7.0, color=INK, fontweight='bold')
            ax.annotate(fs(ad), (x[i] - 0.105, ad), xytext=(0, -8), textcoords='offset points',
                        ha='center', va='top', fontsize=6.7, color=INK_2)
        elif m == 'ToyConveyor':
            ax.annotate(fs(fd), (x[i] - 0.295, fd), xytext=(-4, -4), textcoords='offset points',
                        ha='right', va='top', fontsize=6.7, color=INK)
            ax.annotate(fs(ad), (x[i] - 0.105, ad), xytext=(0, -5), textcoords='offset points',
                        ha='center', va='top', fontsize=6.7, color=INK)
            ax.annotate(f'{fs(fe)}/{fs(ae)}', (x[i] + 0.08, ae), xytext=(0, -5), textcoords='offset points',
                        ha='left', va='top', fontsize=6.7, color=INK)
        elif m == 'valve':
            ax.annotate(f'{fs(fe)}/{fs(ae)}', (x[i] + 0.20, max(fe, ae)), xytext=(0, 3),
                        textcoords='offset points', ha='center', va='bottom', fontsize=6.8, color=INK)
        elif m in ('fan', 'pump'):
            ax.annotate(f'{fs(fd)}/{fs(ad)}', (x[i] - 0.20, min(fd, ad)), xytext=(0, -7),
                        textcoords='offset points', ha='center', va='top', fontsize=6.7, color=INK)

    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(MACH, fontsize=8)
    ax.set_ylim(min(all_v) - 0.26, max(all_v) + 0.30)
    ax.set_ylabel('Δ AUC vs GS12 (pts)')
    ax.grid(axis='y')
    ax.legend(loc='upper left', ncol=2, fontsize=7.1, columnspacing=1.0, handletextpad=0.5)
    ax.set_title('Per-machine ΔAUC vs GS12: eval ToyCar drives the D3 reversal', loc='left', fontsize=9.2)

    fig.suptitle(
        f'Dilute pools invert from {ordinal(rk_dff)}/{ordinal(rk_daf)} (fixed, {ordinal(rk_df)}/{ordinal(rk_da)} cand.) on dev '
        f'to 1st/2nd on eval via eval ToyCar ({fs(f42_tc_e)} / {fs(a50_tc_e)} AUC)',
        x=0.02, ha='left', fontsize=10.2,
    )
    fig.text(0.02, -0.04,
             'Left: faint marks = individual seeds (53 members); solid marks = type means; dashed line = eval = dev. '
             'Right: FAST42 / ALL50 are secondary (D3; not dev picks) — eval ToyCar lift is invisible on dev '
             f'({fs(f42_tc_d)} / {fs(a50_tc_d)}).',
             fontsize=7.4, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig6_pool_reversal.png')


if __name__ == '__main__':
    fig1_candidates()
    fig2_diversity()
    fig3_selection()
    fig4_machines()
    fig5_x1_weight_sweep()
    fig6_pool_reversal()
