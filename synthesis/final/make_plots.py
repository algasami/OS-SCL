"""Figures for synthesis/final. Reads scores/ (plus fresh-confirm & ensemble-g8 scores/) only; skips missing inputs.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base). Run collect.py first.
Palette (3 categorical slots + achromatic baselines):
  fig1/fig3/fig5-left: dev = blue, eval (from scratch) = orange, BEATs* external = green (dark-ink labelled).
  fig2/fig4: R0 baseline = zero line (achromatic), C1ᵀ = blue, from-scratch ensembles = orange (G8f light-fill/outlined,
             GS12/GS12f solid), BEATs* X1/X1f = green (dark-ink labelled).
  fig5-right: our eval systems = orange (from scratch) / green (BEATs*), hollow = pooled, filled = per-ID;
              published DCASE 2020 systems = achromatic.
"""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
FC = os.path.join(HERE, '..', 'fresh-confirm', 'scores')
EG = os.path.join(HERE, '..', 'ensemble-g8', 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
ORANGE_TINT = '#fbd8c8'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']

# Verified published DCASE 2020 Task 2 eval Amean benchmarks (per-ID except OS-SCL convention unstated);
# see synthesis/final/PUBLISHED.md and synthesis/final/README.md.
PUBLISHED_EVAL = {
    'os_scl': 93.22,
    'permix_mfn': 93.97,
    'permix_beats': 95.58,
    'adabeam': 96.2,
    'adabeam_sd': 0.2,
}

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
    s = f'{v:+.{decimals}f}'
    return s.replace('-', '−')


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def fl(x):
    return float(x) if x not in (None, '') else None


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + name)


# Short labels for the adopted systems, in progression order (secondary pools left out of fig1).
SHORT = [('OS-SCL (paper)', 'paper (reported)'),
         ('R0 =', 'single · R0 (eval.py)'),
         ('C1 =', 'single · C1'),
         ('C1ᵀ', 'single · C1ᵀ  [final]'),
         ('E2′[A8]', 'ensemble · A8 (8 nets)'),
         ('E2′[G8]', 'ensemble · G8 (8 nets)'),
         ('E2′[GS12]', 'ensemble · GS12 (12 nets)'),
         ('F1k', 'BEATs* · F1k'),
         ('X1 =', 'BEATs* · X1  [final]')]


def fig1_progression():
    S = read(os.path.join(SCORES, 'summary.csv'))
    if not S:
        return print('skip fig1 (no summary.csv)')
    rows = []
    for key, short in SHORT:
        r = next((x for x in S if x['system'].startswith(key) and x['track'] != 'fresh seeds (2060+)'), None)
        if r:
            rows.append((short, fl(r['dev_Amean']), fl(r['eval_Amean']), r['track']))
    # Fresh block. Single-network rows take the largest seed count on record (8 once ensemble-g8 is
    # in, else 4); G4b, the second four-network draw, is left to ensemble-g8's own fig1.
    FRESH = [('R0, fresh', 'single · R0 (eval.py)'), ('C1, fresh', 'single · C1'), ('C1T, fresh', 'single · C1ᵀ  [final]'),
             ('fresh G4', 'ensemble · G4 (4 nets)'), ('fresh G8f', 'ensemble · G8f (8 nets)'),
             ('fresh GS8', 'ensemble · GS8 (8 nets)'), ('fresh GS12f', 'ensemble · GS12f (12 nets)  [reported]'),
             ('fresh XG8', 'BEATs* · XG8 (G8f + 3)'), ('fresh X1', 'BEATs* · X1 (GS8 + 3)'),
             ('fresh X1f', 'BEATs* · X1f (GS12f + 3)  [reported]')]
    n_seen = len(rows)
    n_single = 0
    for key, short in FRESH:
        hit = [x for x in S if (x['system'].startswith(key) if ',' in key else x['system'] == key)]
        if not hit:
            continue
        x = hit[-1]                                   # collect.py appends the 8-seed rows after the 4-seed ones
        if ',' in key:
            n_single = int(x['system'].rsplit('mean of ', 1)[-1].rstrip(')'))
        rows.append((short, fl(x['dev_Amean']), fl(x['eval_Amean']), x['track']))
    g8 = any(r[0].startswith('ensemble · GS12f') for r in rows)
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * (len(rows) + 1) + 1.1))
    y = np.arange(len(rows))[::-1].astype(float)
    y[:n_seen] += 1.0 if len(rows) > n_seen else 0.0     # one empty row between seen and fresh
    for yi, (lab, d, e, tr) in zip(y, rows):
        if d is not None and e is not None:
            ax.plot([d, e], [yi, yi], color=GRID, lw=2, zorder=1)
        if d is not None:
            ax.scatter(d, yi, s=34, color=BLUE, zorder=3)
        if e is not None:
            ax.scatter(e, yi, s=34, color=ORANGE, zorder=3)
            ax.text(e + 0.06 if (d is None or e >= d) else e - 0.06, yi, f'{e:.2f}', va='center',
                    ha='left' if (d is None or e >= d) else 'right', fontsize=7.5, color=INK_2)
    paper_eval = rows[0][2]
    ax.axvline(paper_eval, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=0)
    ax.text(paper_eval + 0.03, y[0] + 0.62, f'paper eval {paper_eval:.2f}', fontsize=7.5, color=MUTED, ha='left')
    if len(rows) > n_seen:
        yd = y[n_seen - 1] - 0.62
        ax.axhline(yd, color=MUTED, lw=0.8)
        ax.text(0.012, yd - 0.16, f'below: fresh seeds 2060–{2067 if g8 else 2063}, rules frozen first, scored once'
                '      above: seeds seen during development', transform=ax.get_yaxis_transform(),
                fontsize=7.5, color=INK_2, ha='left', va='top')
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        if '[final]' in r[0] or '[reported]' in r[0]:
            t.set_fontweight('bold')
    ax.set_xlabel('Amean = mean over machines of (AUC + pAUC) / 2   (%)')
    ax.grid(axis='x')
    ax.set_ylim(y[-1] - 0.7, y[0] + 1.0)
    ax.scatter([], [], color=BLUE, s=34, label='dev')
    ax.scatter([], [], color=ORANGE, s=34, label='eval (labelled)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.085), ncol=2, fontsize=8)
    ev = {r[0]: r[2] for r in rows[:n_seen]}
    fe = {r[0]: r[2] for r in rows[n_seen:]}
    if fe and g8:
        ttl = (f"On eval, fresh seeds land within 0.3 of the seen ones: one network {fe['single · C1ᵀ  [final]']:.1f} "
               f"(C1ᵀ, {n_single} seeds), from-scratch ensemble {fe['ensemble · GS12f (12 nets)  [reported]']:.1f},\n"
               f"with BEATs* {fe['BEATs* · X1f (GS12f + 3)  [reported]']:.1f}; "
               f"the paper reports {paper_eval:.2f}   (* external pretraining, separate track)")
        seen_fresh = [('single · C1ᵀ  [final]', 'single · C1ᵀ  [final]'),
                      ('ensemble · GS12 (12 nets)', 'ensemble · GS12f (12 nets)  [reported]'),
                      ('BEATs* · X1  [final]', 'BEATs* · X1f (GS12f + 3)  [reported]')]
        gap = max(abs(fe[b] - ev[a]) for a, b in seen_fresh)
        assert gap <= 0.3, f'title says within 0.3, data say {gap:.2f}'
    elif fe:
        ttl = (f"On eval, fresh seeds land where the seen ones did: one network {fe['single · C1ᵀ  [final]']:.1f} (C1ᵀ), "
               f"from-scratch ensemble {fe['ensemble · GS8 (8 nets)']:.1f},\nwith BEATs* {fe['BEATs* · X1 (GS8 + 3)']:.1f}; "
               f"the paper reports {paper_eval:.2f}   (* external pretraining, separate track)")
    else:
        ttl = (f"Over the paper's eval mean: one network {ev['single · C1ᵀ  [final]'] - paper_eval:+.1f} (C1ᵀ), "
               f"with BEATs* {ev['BEATs* · X1  [final]'] - paper_eval:+.1f}   (* external pretraining, separate track)")
    ax.set_title(ttl, fontsize=9.5, loc='left')
    save(fig, 'fig1_progression.png')


def fig2_machines():
    M = read(os.path.join(SCORES, 'machines.csv'))
    if not M:
        return print('skip fig2 (no machines.csv)')
    get = {(r['system'], r['dataset'], r['machine']): fl(r['Amean']) for r in M}
    base = 'R0 (single, mean of 8)'
    series = [('C1T (single, mean of 8)', 'single · C1ᵀ', BLUE),
              ('GS12', 'ensemble · GS12', ORANGE),
              ('X1[r=0.375]', 'BEATs* · X1', GREEN)]
    fig, ax = plt.subplots(figsize=(7.4, 3.45))
    x = np.arange(len(MACH))
    w = 0.26
    deltas = {}
    for i, (key, lab, col) in enumerate(series):
        d = [get.get((key, 'eval', m), np.nan) - get.get((base, 'eval', m), np.nan) for m in MACH]
        deltas[key] = dict(zip(MACH, d))
        ax.bar(x + (i - 1) * w, d, w * 0.92, color=col, label=lab, zorder=2)
        if key.startswith('X1'):
            for xi, v in zip(x, d):
                ax.text(xi + w, v + (0.10 if v >= 0 else -0.10), fmt_signed(v, 1),
                        ha='center', va='bottom' if v >= 0 else 'top', fontsize=7, color=INK_2)
    valve_c1t = deltas['C1T (single, mean of 8)']['valve']
    valve_gs12 = deltas['GS12']['valve']
    tc_x1 = deltas['X1[r=0.375]']['ToyCar']
    assert valve_c1t < -1.5 and valve_gs12 > 0, f'unexpected seen valve deltas: {valve_c1t:.2f}, {valve_gs12:.2f}'
    assert tc_x1 > 3.5, f'unexpected seen X1 ToyCar delta: {tc_x1:.2f}'
    ax.text(MACH.index('valve') - w, valve_c1t - 0.12, fmt_signed(valve_c1t, 1),
            ha='center', va='top', fontsize=7, color=INK_2)
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(MACH)
    ax.set_ylim(min(valve_c1t - 0.65, -2.4), 6.25)
    ax.set_ylabel('eval Amean − R0 single net (points)')
    ax.grid(axis='y', zorder=0)
    ax.legend(fontsize=8, loc='upper left')
    ax.set_title(
        f"Seen seeds 2040–2047: gain over eval.py is mostly ToyConveyor and ToyCar (BEATs* adds {fmt_signed(tc_x1, 1)} on ToyCar);\n"
        f"the single-net kNN rule gives up {abs(valve_c1t):.1f} points on valve, which the ensembles recover",
        fontsize=9.5, loc='left',
    )
    save(fig, 'fig2_machines_eval.png')


def fig3_fresh():
    single = read(os.path.join(FC, 'single.csv'))
    more = read(os.path.join(EG, 'single.csv'))         # seeds 2064-2067 (ensemble-g8), if scored
    if single and more:
        single = single + more
    dec = json.load(open(os.path.join(FC, 'decisions.json'))) if os.path.exists(os.path.join(FC, 'decisions.json')) else None
    if not single or not dec:
        return print('skip fig3 (fresh-confirm not scored yet)')
    S = read(os.path.join(SCORES, 'summary.csv'))
    p1 = next(x for x in S if x['system'].startswith('C1ᵀ'))
    paper = next(x for x in S if x['track'] == 'paper')
    fig, axs = plt.subplots(1, 2, figsize=(11.4 if more else 9.0, 3.3), sharey=True)
    all_above = True

    def margin(ax, yv, text, colour):
        ax.annotate(text, (1.0, yv), xycoords=('axes fraction', 'data'), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=7.5, color=colour, annotation_clip=False)

    for ax, ds, col in zip(axs, ('dev', 'eval'), (BLUE, ORANGE)):
        rs = sorted((r for r in single if r['rule'] == 'C1T' and r['dataset'] == ds and '_fc_nogain_' in r['run']),
                    key=lambda r: r['run'])
        v = [float(r['Amean']) for r in rs]
        new = [bool(more) and r in more for r in rs]
        ax.scatter(range(len(v)), v, s=40, zorder=3, linewidth=1.4,
                   facecolor=[col if n or not more else SURFACE for n in new], edgecolor=col if more else SURFACE)
        ax.axhline(float(np.mean(v)), color=col, lw=1.6, zorder=2)
        ref = float(p1[f'{ds}_Amean'])
        ax.axhline(ref, color=MUTED, lw=0.9, ls=(0, (3, 3)))
        margin(ax, ref, f'seen seeds 2040–47 mean {ref:.2f}', INK_2)
        bar = dec.get('F1', {}).get(f'bar_{ds}')
        if bar is not None:
            ax.axhline(bar, color=INK, lw=1.0, ls=(0, (5, 2)))
            margin(ax, bar, f'F1 bar {bar:.2f}', INK_2)
        pv = float(paper[f'{ds}_Amean'])
        ax.axhline(pv, color=INK, lw=1.0, ls=(0, (1, 2)))
        margin(ax, pv, f'paper, one run {pv:.2f}', INK_2)
        all_above = all_above and min(v) > pv
        ax.set_xticks(range(len(v)))
        ax.set_xticklabels([r['run'].rsplit('_s', 1)[-1] for r in rs], fontsize=7.5 if more else 9)
        ax.set_xlabel('training seed')
        ax.set_xlim(-0.5, len(v) - 0.5)
        ax.set_title(f'{ds} test set: mean of {len(v)} fresh seeds {np.mean(v):.2f} (solid line)', fontsize=9, loc='left',
                     color=INK_2)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    axs[0].set_ylabel('C1ᵀ Amean, one network (%)')
    ok = dec.get('F1', {}).get('passed')
    if more and os.path.exists(os.path.join(EG, 'decisions.json')):
        eg_dec = json.load(open(os.path.join(EG, 'decisions.json')))
        ok = bool(ok) and bool(eg_dec.get('E6', {}).get('passed', True))
    if more:
        axs[0].annotate('hollow = first four (fresh-confirm), filled = ensemble-g8', (0.0, -0.26), xycoords='axes fraction',
                        fontsize=7.5, color=INK_2)
    fig.suptitle(('Every fresh network is above the paper under the frozen rule C1ᵀ, and the mean clears the F1 bar'
                  if ok and all_above else 'Fresh networks under the frozen rule C1ᵀ: the mean clears the F1 bar'
                  if ok else 'Fresh networks under the frozen rule C1ᵀ: the mean does not clear the F1 bar'),
                 fontsize=10.5, x=0.02, ha='left', fontweight='bold')
    fig.tight_layout(w_pad=7.5)
    save(fig, 'fig3_fresh_single.png')


def fig4_machines_fresh():
    M = read(os.path.join(SCORES, 'machines.csv'))
    sm_fc = read(os.path.join(FC, 'single_machines.csv'))
    sm_eg = read(os.path.join(EG, 'single_machines.csv'))
    if not M or not sm_fc or not sm_eg:
        return print('skip fig4 (missing machines.csv or fresh single_machines.csv)')
    get = {(r['system'], r['dataset'], r['machine']): fl(r['Amean']) for r in M}
    needed = ('fresh G8f', 'fresh GS12f', 'fresh X1f')
    if any((s, 'eval', m) not in get for s in needed for m in MACH):
        return print('skip fig4 (fresh ensemble machine rows missing)')

    single = [r for r in (sm_fc + sm_eg) if '_fc_nogain_' in r['run'] and r['dataset'] == 'eval']
    seeds = sorted({r['run'] for r in single})
    if len(seeds) < 8:
        return print(f'skip fig4 (expected 8 fresh seeds, found {len(seeds)})')

    r0 = {m: float(np.mean([float(r['Amean']) for r in single if r['rule'] == 'R0' and r['machine'] == m]))
          for m in MACH}
    c1t = {m: float(np.mean([float(r['Amean']) for r in single if r['rule'] == 'C1T' and r['machine'] == m]))
           for m in MACH}

    d_c1t = [c1t[m] - r0[m] for m in MACH]
    d_g8f = [get[('fresh G8f', 'eval', m)] - r0[m] for m in MACH]
    d_gs12f = [get[('fresh GS12f', 'eval', m)] - r0[m] for m in MACH]
    d_x1f = [get[('fresh X1f', 'eval', m)] - r0[m] for m in MACH]
    diff = [get[('fresh GS12f', 'eval', m)] - get[('fresh G8f', 'eval', m)] for m in MACH]

    c1t_v, g8f_v, gs12f_v = d_c1t[MACH.index('valve')], d_g8f[MACH.index('valve')], d_gs12f[MACH.index('valve')]
    x1f_tc, gs12f_tc = d_x1f[MACH.index('ToyCar')], d_gs12f[MACH.index('ToyCar')]
    mean_diff = float(np.mean(diff))
    assert c1t_v < -1.0, f'expected negative fresh valve delta for C1T, got {c1t_v:.2f}'
    assert g8f_v > c1t_v + 1.0 and gs12f_v > c1t_v + 1.0, 'expected ensembles to recover fresh valve drop'
    assert x1f_tc - gs12f_tc > 2.0, f'expected X1f ToyCar surge > 2 pts, got {x1f_tc - gs12f_tc:.2f}'
    assert diff[MACH.index('fan')] > 0.3 and diff[MACH.index('pump')] > 0.3
    assert diff[MACH.index('ToyConveyor')] < -0.3 and diff[MACH.index('valve')] < -0.3
    assert abs(mean_diff) < 0.05, f'expected GS12f vs G8f near tie, got {mean_diff:+.3f}'

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(7.6, 5.0), sharex=True,
        gridspec_kw={'height_ratios': [2.65, 1.15], 'hspace': 0.14},
    )
    x = np.arange(len(MACH))
    w = 0.195

    ax0.bar(x - 1.5 * w, d_c1t, w * 0.90, color=BLUE, label=f'single · C1ᵀ ({len(seeds)} fresh)', zorder=2)
    ax0.bar(x - 0.5 * w, d_g8f, w * 0.90, facecolor=ORANGE_TINT, edgecolor=ORANGE, linewidth=1.1,
            label='ensemble · G8f (8 ao_nogain)', zorder=2)
    ax0.bar(x + 0.5 * w, d_gs12f, w * 0.90, color=ORANGE, label='ensemble · GS12f (12 mixed)', zorder=2)
    ax0.bar(x + 1.5 * w, d_x1f, w * 0.90, color=GREEN, label='BEATs* · X1f (GS12f + 3)', zorder=2)

    for xi, v in zip(x, d_x1f):
        ax0.text(xi + 1.5 * w, v + (0.12 if v >= 0 else -0.12), fmt_signed(v, 1),
                 ha='center', va='bottom' if v >= 0 else 'top', fontsize=7, color=INK_2)
    ax0.text(MACH.index('valve') - 1.5 * w, c1t_v - 0.12, fmt_signed(c1t_v, 1),
             ha='center', va='top', fontsize=7, color=INK_2)

    ax0.axhline(0, color=MUTED, lw=0.9)
    ax0.set_ylim(min(c1t_v - 0.65, -2.2), 6.25)
    ax0.set_ylabel('eval Amean − R0 single net (points)')
    ax0.grid(axis='y', zorder=0)
    ax0.legend(fontsize=8, loc='upper left', ncol=2, columnspacing=1.2, handlelength=1.4)
    ax0.set_title(
        f"Fresh seeds 2060–2067 replicate the eval profile: C1ᵀ drops {abs(c1t_v):.1f} pts on valve "
        f"(G8f recovers to {fmt_signed(g8f_v, 2)}),\n"
        f"BEATs* X1f surges {fmt_signed(x1f_tc, 1)} on ToyCar, and GS12f trades fan/pump gains for ToyConveyor/valve",
        fontsize=9.3, loc='left',
    )

    for xi, dv in zip(x, diff):
        if dv >= 0:
            ax1.bar(xi, dv, 0.42, color=ORANGE, zorder=2)
            ax1.text(xi, dv + 0.045, fmt_signed(dv, 2), ha='center', va='bottom', fontsize=7.5, color=INK_2)
        else:
            ax1.bar(xi, dv, 0.42, facecolor=ORANGE_TINT, edgecolor=ORANGE, linewidth=1.1, zorder=2)
            ax1.text(xi, dv - 0.045, fmt_signed(dv, 2), ha='center', va='top', fontsize=7.5, color=INK_2)

    ax1.axhline(0, color=MUTED, lw=0.9)
    ax1.set_ylim(-0.78, 0.88)
    ax1.set_yticks([-0.5, 0.0, 0.5])
    ax1.set_yticklabels(['−0.5', '0.0', '+0.5'])
    ax1.set_ylabel('GS12f − G8f\n(points)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(MACH)
    ax1.grid(axis='y', zorder=0)
    ax1.text(0.99, 0.90, f'solid = GS12f higher · light = G8f higher  (mean {fmt_signed(mean_diff, 2)} tie)',
             transform=ax1.transAxes, ha='right', va='top', fontsize=7.5, color=INK_2)

    save(fig, 'fig4_machines_fresh.png')


def fig5_cost_and_literature():
    S = read(os.path.join(SCORES, 'summary.csv'))
    if not S:
        return print('skip fig5 (no summary.csv)')

    def find(prefix, last=False):
        hits = [r for r in S if r['system'].startswith(prefix)]
        if not hits:
            return None
        return hits[-1] if last else hits[0]

    r_c1t = find('C1T, fresh ao_nogain (mean of 8)', last=True)
    r_g4 = find('fresh G4', last=False)
    r_g8f = find('fresh G8f', last=True)
    r_gs12f = find('fresh GS12f', last=True)
    r_ng18 = find('E2′[NG18]')
    r_f42 = find('E2′[FAST42]')
    r_a50 = find('E2′[ALL50]')
    r_xg8 = find('fresh XG8', last=True)
    r_x1f = find('fresh X1f', last=True)
    needed = [r_c1t, r_g4, r_g8f, r_gs12f, r_ng18, r_f42, r_a50, r_xg8, r_x1f]
    if any(r is None for r in needed):
        return print('skip fig5 (required rows missing in summary.csv)')

    fresh_rows = [r_c1t, r_g4, r_g8f, r_gs12f]
    sec_rows = [r_ng18, r_f42, r_a50]
    ext_rows = [r_xg8, r_x1f]

    # Data assertions backing headline claims
    g8f_e, gs12f_e = fl(r_g8f['eval_Amean']), fl(r_gs12f['eval_Amean'])
    ng18_d, ng18_e = fl(r_ng18['dev_Amean']), fl(r_ng18['eval_Amean'])
    f42_d, f42_e = fl(r_f42['dev_Amean']), fl(r_f42['eval_Amean'])
    c1t_pid = fl(r_c1t['eval_Amean_perID'])
    gs12f_pid = fl(r_gs12f['eval_Amean_perID'])
    x1f_e, x1f_pid = fl(r_x1f['eval_Amean']), fl(r_x1f['eval_Amean_perID'])
    assert abs(gs12f_e - g8f_e) <= 0.05, f'G8f vs GS12f eval gap {gs12f_e - g8f_e:+.2f}'
    assert f42_d < ng18_d and f42_e > ng18_e, 'expected FAST42 dev/eval inversion vs NG18'
    assert c1t_pid > PUBLISHED_EVAL['permix_mfn'], 'expected C1T per-ID eval > PerMix TFSTgram-MFN'
    assert gs12f_e > gs12f_pid and x1f_e > x1f_pid, 'expected pooling to overstate ensemble eval'
    assert x1f_pid < PUBLISHED_EVAL['permix_beats'] < PUBLISHED_EVAL['adabeam']

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(12.8, 4.7),
        gridspec_kw={'width_ratios': [1.15, 1.0], 'wspace': 0.49},
    )

    # ---- Left panel: Accuracy vs. member count ----
    fx = [int(r['members']) for r in fresh_rows]
    fd = [fl(r['dev_Amean']) for r in fresh_rows]
    fe = [fl(r['eval_Amean']) for r in fresh_rows]
    sx = [int(r['members']) for r in sec_rows]
    sd = [fl(r['dev_Amean']) for r in sec_rows]
    se = [fl(r['eval_Amean']) for r in sec_rows]
    ex = [int(r['members']) for r in ext_rows]
    ee = [fl(r['eval_Amean']) for r in ext_rows]

    axL.plot(fx, fd, color=BLUE, lw=1.7, zorder=2)
    axL.scatter(fx, fd, color=BLUE, s=38, zorder=3, label='from-scratch dev (fresh)')
    axL.plot(fx, fe, color=ORANGE, lw=1.7, zorder=2)
    axL.scatter(fx, fe, color=ORANGE, s=38, zorder=3, label='from-scratch eval (fresh)')

    axL.plot(sx, sd, color=BLUE, lw=1.25, ls=(0, (4, 2.5)), zorder=2)
    axL.scatter(sx, sd, facecolor=SURFACE, edgecolor=BLUE, lw=1.3, marker='s', s=34, zorder=3)
    axL.plot(sx, se, color=ORANGE, lw=1.25, ls=(0, (4, 2.5)), zorder=2)
    axL.scatter(sx, se, facecolor=SURFACE, edgecolor=ORANGE, lw=1.3, marker='s', s=34, zorder=3)
    axL.scatter([], [], facecolor=SURFACE, edgecolor=INK_2, lw=1.3, marker='s', s=34,
                label='seen secondary pools (dev / eval)')

    axL.plot(ex, ee, color=GREEN, lw=1.3, zorder=2)
    axL.scatter(ex, ee, color=GREEN, marker='D', s=44, zorder=4, label='BEATs* external eval (XG8, X1f)')

    # Direct labels on Left panel (dark ink, positioned cleanly to avoid overlaps)
    axL.annotate(f'C1ᵀ\n{fe[0]:.2f}', (fx[0], fe[0]), xytext=(0, 9), textcoords='offset points',
                 fontsize=7.3, color=INK_2, ha='center', va='bottom')
    axL.annotate('G4', (fx[1], fe[1]), xytext=(-4, 7), textcoords='offset points',
                 fontsize=7.3, color=INK_2, ha='right', va='bottom')
    axL.annotate(f'G8f {fe[2]:.2f}', (fx[2], fe[2]), xytext=(-4, 7), textcoords='offset points',
                 fontsize=7.3, color=INK, fontweight='bold', ha='right', va='bottom')
    axL.annotate(f'GS12f {fe[3]:.2f}', (fx[3], fe[3]), xytext=(6, -11), textcoords='offset points',
                 fontsize=7.3, color=INK_2, ha='left', va='top')
    axL.annotate(f'XG8 {ee[0]:.2f}', (ex[0], ee[0]), xytext=(-6, 5), textcoords='offset points',
                 fontsize=7.5, color=INK, ha='right', va='bottom')
    axL.annotate(f'X1f {ee[1]:.2f}', (ex[1], ee[1]), xytext=(6, 4), textcoords='offset points',
                 fontsize=7.5, color=INK, fontweight='bold', ha='left', va='bottom')

    axL.annotate('NG18', (sx[0], sd[0]), xytext=(4, 5), textcoords='offset points',
                 fontsize=7.3, color=INK_2, ha='left', va='bottom')
    axL.annotate(f'FAST42\n{se[1]:.2f}', (sx[1], se[1]), xytext=(-3, 7), textcoords='offset points',
                 fontsize=7.3, color=INK_2, ha='center', va='bottom')
    axL.annotate(f'ALL50\ndev {sd[2]:.2f}', (sx[2], sd[2]), xytext=(-2, -8), textcoords='offset points',
                 fontsize=7.2, color=INK_2, ha='center', va='top')
    axL.text(39, 95.12, 'seen pools:\ndev↓  eval↑', fontsize=7.2, color=INK_2, ha='center', va='center',
             style='italic')

    axL.set_xscale('log')
    ticks = [1, 4, 8, 12, 18, 42, 50]
    axL.xaxis.set_major_locator(FixedLocator(ticks))
    axL.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    axL.xaxis.set_minor_locator(NullLocator())
    axL.tick_params(axis='x', labelsize=8.0)
    # Slightly separate adjacent 42 / 50 labels on log scale so digits never crowd
    for tick_lbl in axL.get_xticklabels():
        if tick_lbl.get_text() == '42':
            tick_lbl.set_ha('right')
        elif tick_lbl.get_text() == '50':
            tick_lbl.set_ha('left')
    axL.set_xlim(0.72, 68)
    axL.set_ylim(93.98, 95.74)
    axL.set_xlabel('Ensemble member count (log scale)')
    axL.set_ylabel('pooled Amean (%)')
    axL.grid(True, axis='both', zorder=0)
    axL.set_axisbelow(True)
    axL.legend(loc='lower right', fontsize=7.5, handlelength=1.8)
    axL.set_title('From-scratch returns flatten after 8 nets; BEATs* sits above', fontsize=9.2, loc='left', color=INK_2)

    # ---- Right panel: Pooled vs per-ID convention & published DCASE 2020 landscape (eval Amean) ----
    # Order top -> bottom: from-scratch block, then external-pretraining block.
    from_scratch = [
        ('OS-SCL paper (1 run†)', None, PUBLISHED_EVAL['os_scl'], 'pub_muted', None),
        ('PerMix · TFSTgram-MFN (3 seeds)', None, PUBLISHED_EVAL['permix_mfn'], 'pub', None),
        ('ours · C1ᵀ (1 net, 8 fresh)', fl(r_c1t['eval_Amean']), c1t_pid, 'ours_fs', None),
        ('ours · GS12f (12 nets, fresh)', gs12f_e, gs12f_pid, 'ours_fs', None),
    ]
    external = [
        ('ours · X1f* (GS12f + 3 BEATs)', x1f_e, x1f_pid, 'ours_ext', None),
        ('PerMix · BEATs* (3 seeds)', None, PUBLISHED_EVAL['permix_beats'], 'pub', None),
        ('AdaBEAM* (5 trials)', None, PUBLISHED_EVAL['adabeam'], 'pub_ink', PUBLISHED_EVAL['adabeam_sd']),
    ]
    all_rows = from_scratch + external
    y = np.arange(len(all_rows))[::-1].astype(float)
    y[:len(from_scratch)] += 0.95  # gap for track divider

    for yi, (lab, pooled, perid, kind, sd_val) in zip(y, all_rows):
        if kind == 'ours_fs':
            axR.plot([pooled, perid], [yi, yi], color=ORANGE, lw=1.8, zorder=2)
            axR.scatter(pooled, yi, facecolor=SURFACE, edgecolor=ORANGE, lw=1.4, s=42, zorder=3)
            axR.scatter(perid, yi, color=ORANGE, s=44, zorder=4)
            if abs(pooled - perid) < 0.06:
                axR.text(max(pooled, perid) + 0.07, yi, f'{perid:.2f} (pooled {pooled:.2f})',
                         va='center', ha='left', fontsize=7.4, color=INK)
            else:
                axR.text(perid - 0.07, yi, f'{perid:.2f}', va='center', ha='right',
                         fontsize=7.5, color=INK, fontweight='bold')
                axR.text(pooled + 0.07, yi, f'{pooled:.2f}', va='center', ha='left',
                         fontsize=7.2, color=MUTED)
        elif kind == 'ours_ext':
            axR.plot([pooled, perid], [yi, yi], color=GREEN, lw=1.8, zorder=2)
            axR.scatter(pooled, yi, facecolor=SURFACE, edgecolor=GREEN, lw=1.4, marker='D', s=42, zorder=3)
            axR.scatter(perid, yi, color=GREEN, marker='D', s=44, zorder=4)
            axR.text(perid - 0.08, yi, f'{perid:.2f}', va='center', ha='right',
                     fontsize=7.5, color=INK, fontweight='bold')
            axR.text(pooled + 0.08, yi, f'{pooled:.2f}', va='center', ha='left',
                     fontsize=7.2, color=MUTED)
        else:
            col = MUTED if kind == 'pub_muted' else (INK if kind == 'pub_ink' else INK_2)
            if sd_val is not None:
                axR.errorbar(perid, yi, xerr=sd_val, fmt='s', color=col, markersize=5.2,
                             elinewidth=1.2, capsize=2.5, zorder=3)
                axR.text(perid + sd_val + 0.07, yi, f'{perid:.1f} ± {sd_val:.1f}',
                         va='center', ha='left', fontsize=7.4, color=INK)
            else:
                axR.scatter(perid, yi, color=col, marker='s', s=36, zorder=3)
                axR.text(perid + 0.07, yi, f'{perid:.2f}', va='center', ha='left', fontsize=7.4, color=INK_2)

    yd = (y[len(from_scratch) - 1] + y[len(from_scratch)]) / 2.0
    axR.axhline(yd, color=MUTED, lw=0.8)
    axR.text(0.015, yd + 0.08, 'above: from scratch', transform=axR.get_yaxis_transform(),
             fontsize=7.3, color=INK_2, ha='left', va='bottom')
    axR.text(0.015, yd - 0.10, 'below: external pretraining (BEATs*)', transform=axR.get_yaxis_transform(),
             fontsize=7.3, color=INK_2, ha='left', va='top')

    axR.set_yticks(y)
    axR.set_yticklabels([r[0] for r in all_rows], fontsize=8.2)
    for t, r in zip(axR.get_yticklabels(), all_rows):
        if r[0].startswith('ours ·'):
            t.set_fontweight('bold')
    axR.set_xlim(92.95, 97.10)
    axR.set_ylim(y[-1] - 0.65, y[0] + 0.65)
    axR.set_xlabel('eval Amean (%)')
    axR.grid(axis='x', zorder=0)
    axR.set_axisbelow(True)
    axR.set_title('Pooled → per-ID shift & published DCASE 2020 landscape', fontsize=9.2, loc='left', color=INK_2)

    # Compact legend below right panel
    axR.scatter([], [], facecolor=SURFACE, edgecolor=INK_2, lw=1.3, s=36, label='ours (pooled)')
    axR.scatter([], [], color=INK_2, s=38, label='ours (per-ID)')
    axR.scatter([], [], color=INK_2, marker='s', s=34, label='published (per-ID; † unstated)')
    axR.legend(loc='upper center', bbox_to_anchor=(0.48, -0.15), ncol=3, fontsize=7.3,
               columnspacing=0.9, handletextpad=0.35)

    fig.suptitle(
        f"G8f ties GS12f at 2/3 cost ({g8f_e:.2f} vs {gs12f_e:.2f}); on per-ID eval Phase 2 leads from scratch "
        f"({gs12f_pid:.2f}) but trails BEATs* literature ({PUBLISHED_EVAL['permix_beats']:.2f}–{PUBLISHED_EVAL['adabeam']:.1f})",
        fontsize=10.0, x=0.01, y=1.01, ha='left', fontweight='bold',
    )
    save(fig, 'fig5_cost_and_literature.png')


if __name__ == '__main__':
    fig1_progression()
    fig2_machines()
    fig3_fresh()
    fig4_machines_fresh()
    fig5_cost_and_literature()
