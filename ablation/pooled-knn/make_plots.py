"""Figures for ablation/pooled-knn. Reads scores/ only; skips a figure whose inputs are missing.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Colour = score family (fig1, fig2, fig4, fig5): S1′ (reference) achromatic; time-mean pooled kNN
blue; time-max pooled kNN orange; the chosen rule C1 green (direct dark-ink labels, since green
is below 3:1 on the surface). In dev-vs-eval plots (fig3, fig6): dev blue, eval orange.
"""
import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
FEAT = {'C1': 'Gmean', 'C2': 'Gmax', 'C3': 'Gmm', 'C4': 'Bmean', 'C5': 'Bmax', 'C6': 'All'}
LABEL = {'Gmean': 'global time-mean', 'Gmax': 'global time-max', 'Gmm': 'global mean+max',
         'Bmean': 'per-band time-mean', 'Bmax': 'per-band time-max', 'All': 'all four'}
TICK = {'Gmean': 'global\nmean', 'Gmax': 'global\nmax', 'Gmm': 'global\nmean+max',
        'Bmean': 'per-band\nmean', 'Bmax': 'per-band\nmax', 'All': 'all four'}
# mean-pooled family blue, max-pooled orange, mixtures achromatic
FCOL = {'Gmean': BLUE, 'Bmean': BLUE, 'Gmax': ORANGE, 'Bmax': ORANGE, 'Gmm': INK_2, 'All': INK_2}
SEL, CONF = (2040, 2041, 2042, 2043), (2044, 2045, 2046, 2047)
ALL_SEEDS = SEL + CONF
PAPER_DEV_AMEAN = (95.71 + 90.23) / 2.0  # 92.97 (OS-SCL paper dev AUC 95.71, pAUC 90.23)
PAPER_EVAL_AMEAN = 93.22                 # OS-SCL paper eval Amean

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(v, prec=2):
    """Format signed delta with unicode minus (−)."""
    if v < 0:
        return f'\u2212{abs(v):.{prec}f}'
    return f'+{v:.{prec}f}'


def read(name):
    p = os.path.join(SCORES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        return list(csv.DictReader(f)) if name.endswith('.csv') else json.load(f)


def read_rel(rel_path):
    p = os.path.normpath(os.path.join(HERE, rel_path))
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        return list(csv.DictReader(f)) if p.endswith('.csv') else json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def metric(rows, system, ds, rule, machine='overall', k='Amean'):
    for r in rows:
        if r['system'] == system and r['dataset'] == ds and r['rule'] == rule and r['machine'] == machine:
            return float(r[k])
    return None


def fig1():
    """Selection: each candidate's dev Δ vs S1′ on the 4 selection seeds."""
    rows, sel = read('select_metrics.csv'), read('select.json')
    if not rows or not sel:
        print('skip fig1_selection.png (missing select_metrics.csv or select.json)')
        return
    ch = sel['chosen']
    assert ch == 'C1', f'expected chosen C1, got {ch}'
    assert sel['candidates'][ch]['d_Amean'] > 0
    assert all(sel['candidates'][c]['d_Amean'] < 0 for c in ('C2', 'C3', 'C5', 'C6'))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axes[0]
    cands = list(FEAT)
    all_d = []
    for j, c in enumerate(cands):
        d = [metric(rows, f'SCLTFSTgramMFN_ao_nogain_s{s}', 'dev', c)
             - metric(rows, f'SCLTFSTgramMFN_ao_nogain_s{s}', 'dev', 'S1p')
             for s in SEL]
        all_d.extend(d)
        col = FCOL[FEAT[c]]
        ax.scatter([j] * len(d), d, s=18, color=col, alpha=0.55, lw=0)
        ax.plot([j - 0.25, j + 0.25], [np.mean(d)] * 2, color=col, lw=2.3)
        ax.text(j, max(d) + 0.025, fmt_signed(np.mean(d)), ha='center', va='bottom', fontsize=8,
                color=INK, fontweight='bold' if c == ch else 'normal')
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(cands)))
    ax.set_xticklabels([f'{c}\n{TICK[FEAT[c]]}' for c in cands], fontsize=7.8)
    ax.set_ylim(min(all_d) - 0.04, max(all_d) + 0.085)
    ax.set_ylabel('dev Amean − S1′ (points)')
    ax.grid(axis='y')
    ax.set_title('Candidate rule − S1′ (dots = seeds, bar = mean)', loc='left', fontsize=9.5)
    fig.suptitle(f'Selection on seeds 2040–43 dev: {ch} (S1′ + {LABEL[FEAT[ch]]} kNN) wins at '
                 f'{fmt_signed(sel["candidates"][ch]["d_Amean"])} Amean; every max-pooled term loses',
                 x=0.01, ha='left', fontsize=10)

    ax = axes[1]
    st = sel['standalone_dev_mean']
    names = ['S0', 'zKp', 'Gmean', 'Gmax', 'Gmm', 'Bmean', 'Bmax', 'All']
    lab = {'S0': 'R0 (eval.py)', 'zKp': "K′ (128-d kNN)"} | {k: LABEL[k] for k in LABEL}
    col = {'S0': INK_2, 'zKp': INK_2} | FCOL
    y = np.arange(len(names))[::-1]
    v = [st[n]['AUC'] for n in names]
    ax.barh(y, v, color=[col[n] for n in names], height=0.6)
    for yy, vv in zip(y, v):
        ax.text(vv + 0.22, yy, f'{vv:.1f}', va='center', fontsize=8, color=INK)
    ax.axvline(st['S1p']['AUC'], color=INK, lw=0.9, ls=':')
    ax.text(st['S1p']['AUC'] + 0.18, y[0] + 0.42, f'S1′ ({st["S1p"]["AUC"]:.1f})',
            fontsize=8, ha='left', va='bottom', color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lab[n] for n in names])
    ax.set_ylim(-0.6, len(names) - 0.05)
    ax.set_xlim(min(v) - 3.0, 100.2)
    ax.set_xlabel('standalone dev AUC (4-seed mean)')
    ax.set_title('Standalone: each pooled kNN alone is 1–6 AUC below K′', loc='left', fontsize=9.5)
    fig.tight_layout()
    save(fig, 'fig1_selection.png')


def fig2():
    """Confirmation: chosen − S1′ with paired bootstrap CI, single models and G8 ensemble."""
    c, rows = read('confirm.json'), read('confirm_metrics.csv')
    if not c or not rows:
        print('skip fig2_confirm.png (missing confirm.json or confirm_metrics.csv)')
        return
    ch = c['chosen']
    assert c['D1']['adopt'] is True
    assert c['confirm_dev']['ci']['Amean'][0] > 0 and c['eval8']['ci']['Amean'][0] > 0

    cells = [('confirm dev\n(2044–47)', c['confirm_dev'], 'dev', CONF),
             ('eval\n(8 seeds)', c['eval8'], 'eval', ALL_SEEDS),
             ('G8 ensemble\ndev', c['ensemble_dev'], None, None),
             ('G8 ensemble\neval', c['ensemble_eval'], None, None)]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), sharey=True)
    for ax, k in zip(axes, ('AUC', 'pAUC', 'Amean')):
        for j, (name, d, ds, seeds) in enumerate(cells):
            col = GREEN if j < 2 else INK_2
            lo, hi = d['ci'][k]
            ax.plot([j, j], [lo, hi], color=col, lw=2.1, solid_capstyle='butt')
            ax.scatter([j], [d[k]], color=col, s=32, zorder=3)
            ax.text(j + 0.13, d[k], fmt_signed(d[k]), va='center', fontsize=8, color=INK,
                    fontweight='bold' if (k == 'Amean' and j < 2) else 'normal')
            if seeds:
                pts = [metric(rows, f'SCLTFSTgramMFN_ao_nogain_s{s}', ds, ch, k=k)
                       - metric(rows, f'SCLTFSTgramMFN_ao_nogain_s{s}', ds, 'S1p', k=k) for s in seeds]
                ax.scatter([j - 0.18] * len(pts), pts, color=col, s=10, alpha=0.5, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-0.45, 3.72)
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels([x[0] for x in cells], fontsize=7.6)
        ax.set_title(k, loc='left', fontsize=9.5)
        ax.grid(axis='y')
    axes[0].set_ylabel(f'{ch} − S1′ (points)\nbar = paired 95% clip-bootstrap')
    dev_d = c['confirm_dev']['Amean']
    ev_d = c['eval8']['Amean']
    conf_seeds = c['confirm_dev']['per_seed_Amean'] + c['eval8']['per_seed_Amean']
    n_pos = sum(1 for x in conf_seeds if x > 0)
    assert n_pos == len(conf_seeds) == 12
    fig.suptitle(f'{ch} = S1′ + z{FEAT[ch]} passes D1: confirm dev {fmt_signed(dev_d)}, eval '
                 f'{fmt_signed(ev_d)} Amean ({n_pos}/{len(conf_seeds)} seeds positive); G8 ensemble near zero',
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    save(fig, 'fig2_confirm.png')


def fig3():
    """Per machine Δ AUC, chosen − S1′, 8-seed mean, dev and eval."""
    c = read('confirm.json')
    if not c:
        print('skip fig3_per_machine.png (missing confirm.json)')
        return
    ch = c['chosen']
    pm = c['per_machine_dAUC']
    assert pm['eval']['ToyConveyor'] > 0.5 and pm['eval']['ToyCar'] > 0.5 and pm['eval']['valve'] < -0.2

    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    x = np.arange(len(MACH))
    all_v = []
    for off, ds, col in ((-0.18, 'dev', BLUE), (0.18, 'eval', ORANGE)):
        v = [pm[ds][m] for m in MACH]
        all_v.extend(v)
        ax.bar(x + off, v, width=0.34, color=col, label=ds)
        for xx, vv in zip(x + off, v):
            ax.text(xx, vv + (0.03 if vv >= 0 else -0.035), fmt_signed(vv), ha='center',
                    va='bottom' if vv >= 0 else 'top', fontsize=7.5, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(MACH)
    ax.set_ylim(min(all_v) - 0.16, max(all_v) + 0.18)
    ax.set_ylabel(f'{ch} − S1′ AUC (points, 8 seeds)')
    ax.legend(loc='upper left', ncol=2)
    ax.grid(axis='y')
    gain = sorted(MACH, key=lambda m: -(pm['dev'][m] + pm['eval'][m]))[:2]
    worst = min(MACH, key=lambda m: min(pm['dev'][m], pm['eval'][m]))
    wd = min(pm['dev'][worst], pm['eval'][worst])
    wset = 'eval' if pm['eval'][worst] <= pm['dev'][worst] else 'dev'
    ax.set_title(f'The gain is {gain[0]} and {gain[1]} on both sets; {worst} loses '
                 f'{abs(wd):.2f} on {wset}', loc='left', fontsize=9.5)
    fig.tight_layout()
    save(fig, 'fig3_per_machine.png')


def fig4():
    """ToyCar diagnostic: penalty and AUC vs circular roll."""
    d, sel = read('diag.json'), read('select.json')
    if not d or not sel:
        print('skip fig4_toycar_roll.png (missing diag.json or select.json)')
        return
    ch = sel['chosen']
    assert d['dev']['Gmean']['headline_penalty_sd'] < 1.0 and d['eval']['Gmean']['headline_penalty_sd'] < 1.0
    assert d['dev']['S1p']['headline_penalty_sd'] > 20.0 and d['eval']['S1p']['headline_penalty_sd'] > 20.0

    series = [('S1p', 'S1′', INK_2, '-'), ('Gmean', 'zGmean (time-mean)', BLUE, '-'),
              ('Gmax', 'zGmax (time-max)', ORANGE, '-')]
    if ch not in ('Gmean', 'Gmax'):
        series.append((ch, f'{ch} = S1′ + z{FEAT[ch]}', GREEN, '--'))
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.0), sharex=True)
    k = np.arange(8)
    for j, ds in enumerate(('dev', 'eval')):
        for nm, lab, col, ls in series:
            axes[0, j].plot(k, d[ds][nm]['penalty_by_k'], color=col, ls=ls, marker='o', ms=3.2, lw=1.7, label=lab)
            axes[1, j].plot(k, d[ds][nm]['AUC_by_k'], color=col, ls=ls, marker='o', ms=3.2, lw=1.7, label=lab)
        axes[0, j].axhline(0, color=MUTED, lw=0.8)
        axes[0, j].axhline(1, color=MUTED, lw=0.8, ls=':')
        axes[0, j].axvspan(2.5, 5.5, color=GRID, alpha=0.5, lw=0)
        s1 = d[ds]['S1p']['headline_penalty_sd']
        g = d[ds]['Gmax']['headline_penalty_sd']
        gm = d[ds]['Gmean']['headline_penalty_sd']
        axes[0, j].set_title(f'{ds}: k=3–5 penalty S1′ {s1:.1f} sd, time-max {g:.1f}, time-mean {gm:.2f}',
                             loc='left', fontsize=9.5)
        if ch not in ('Gmean', 'Gmax'):
            v = d[ds][ch]['penalty_by_k'][4]
            axes[0, j].annotate(ch, (4, v), xytext=(4.25, v * 0.80), color=INK, fontsize=8.2, fontweight='bold')
        axes[1, j].set_xlabel('circular roll (k / 8 of the clip)')
        for a in axes[:, j]:
            a.grid(axis='y')
    axes[0, 0].set_ylabel('rise of normal ToyCar scores\n(sd of the unrolled score)')
    axes[1, 0].set_ylabel('ToyCar AUC, all clips rolled')
    axes[0, 0].legend(loc='upper left', fontsize=8)
    fig.suptitle('ToyCar under circular rolls: the time-mean pooled map is roll-invariant; '
                 'the position dependence enters at linear7', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    save(fig, 'fig4_toycar_roll.png')


def fig5():
    """Explanatory/diagnostic: ToyCar per-ID complementarity + largest per-ID C1 − S1′ movers."""
    tc_rows = read('toycar_perid.csv')
    pid_rows = read('confirm_perid.csv')
    if not tc_rows or not pid_rows:
        print('skip fig5_perid_complementarity.png (missing toycar_perid.csv or confirm_perid.csv)')
        return

    # Left panel data: ToyCar per-ID 8-seed mean AUC
    tc = {(r['dataset'], r['id'], r['rule']): float(r['AUC_mean8']) for r in tc_rows}
    tc_order = [
        ('dev', 'id_01'), ('dev', 'id_02'), ('dev', 'id_03'), ('dev', 'id_04'),
        ('eval', 'id_05'), ('eval', 'id_06'), ('eval', 'id_07'),
    ]
    assert tc[('eval', 'id_05', 'Gmean')] > tc[('eval', 'id_05', 'S1p')]
    assert tc[('eval', 'id_05', 'C1')] > tc[('eval', 'id_05', 'Gmean')]
    assert tc[('dev', 'id_01', 'C1')] > tc[('dev', 'id_01', 'Gmean')] > tc[('dev', 'id_01', 'S1p')]
    assert tc[('dev', 'id_03', 'S1p')] - tc[('dev', 'id_03', 'Gmean')] > 10.0
    assert abs(tc[('dev', 'id_03', 'C1')] - tc[('dev', 'id_03', 'S1p')]) < 0.1

    # Right panel data: per-ID C1 - S1p across the 8 ao_nogain seeds
    seed_sys = [f'SCLTFSTgramMFN_ao_nogain_s{s}' for s in ALL_SEEDS]
    by_id = defaultdict(dict)
    for r in pid_rows:
        if r['system'] in seed_sys and r['rule'] in ('S1p', 'C1'):
            by_id[(r['dataset'], r['machine'], r['id'], r['system'])][r['rule']] = float(r['AUC'])

    all_ids = sorted({(d, m, i) for (d, m, i, _) in by_id})
    stats = []
    for ds, m, i in all_ids:
        diffs = [by_id[(ds, m, i, s)]['C1'] - by_id[(ds, m, i, s)]['S1p'] for s in seed_sys]
        pos = sum(1 for x in diffs if x > 0)
        stats.append({'ds': ds, 'm': m, 'id': i, 'mean': float(np.mean(diffs)), 'pos': pos, 'diffs': diffs})

    movers = [s for s in sorted(stats, key=lambda x: -x['mean']) if abs(s['mean']) >= 0.15]
    others = [s for s in stats if abs(s['mean']) < 0.15]
    max_other = max(abs(s['mean']) for s in others)
    valve05 = [s for s in stats if s['ds'] == 'eval' and s['m'] == 'valve' and s['id'] == 'id_05'][0]
    assert valve05['mean'] < -0.45 and valve05['pos'] == 0
    assert len(movers) >= 10

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={'width_ratios': [1.05, 1.15]})

    # --- Left panel: ToyCar per-ID complementarity ---
    ax = axes[0]
    # Vertical coordinates top-to-bottom, with a small visual gap between dev and eval
    ys = [6.4, 5.4, 4.4, 3.4, 2.0, 1.0, 0.0]
    ax.axhline(2.7, color=GRID, lw=1.0, ls='--')
    for y, (ds, i) in zip(ys, tc_order):
        s1 = tc[(ds, i, 'S1p')]
        gm = tc[(ds, i, 'Gmean')]
        c1 = tc[(ds, i, 'C1')]
        ax.plot([min(s1, gm, c1), max(s1, gm, c1)], [y, y], color='#c9c8c3', lw=1.7, zorder=1)
        ax.scatter([s1], [y], color=INK_2, marker='o', s=38, zorder=3,
                   label='S1′' if (ds, i) == ('dev', 'id_01') else None)
        ax.scatter([gm], [y], color=BLUE, marker='D', s=32, zorder=3,
                   label='zGmean (position-free)' if (ds, i) == ('dev', 'id_01') else None)
        ax.scatter([c1], [y], color=GREEN, marker='o', s=50, edgecolors=SURFACE, linewidths=0.7, zorder=4,
                   label='C1 = S1′ + zGmean' if (ds, i) == ('dev', 'id_01') else None)

        delta = c1 - s1
        if (ds, i) == ('dev', 'id_01'):
            ax.text(s1 - 0.35, y, f'{s1:.1f}', ha='right', va='center', fontsize=7.6, color=INK_2)
            ax.text(c1 + 0.38, y, f'{c1:.1f} ({fmt_signed(delta)})', ha='left', va='center',
                    fontsize=7.8, color=INK, fontweight='bold')
        elif (ds, i) == ('eval', 'id_05'):
            ax.text(s1 - 0.35, y, f'{s1:.1f}', ha='right', va='center', fontsize=7.6, color=INK_2)
            ax.text(c1 + 0.38, y, f'{c1:.1f} ({fmt_signed(delta)})', ha='left', va='center',
                    fontsize=7.8, color=INK, fontweight='bold')
        elif (ds, i) == ('dev', 'id_03'):
            ax.text(gm - 0.35, y, f'zGmean {gm:.1f}', ha='right', va='center', fontsize=7.5, color=INK_2)
            ax.text(100.55, y, f'{c1:.1f} ({fmt_signed(delta)})', ha='left', va='center',
                    fontsize=7.6, color=INK)
        else:
            ax.text(100.55, y, f'{c1:.1f} ({fmt_signed(delta)})', ha='left', va='center',
                    fontsize=7.6, color=INK_2)

    ax.set_yticks(ys)
    ax.set_yticklabels([f'{ds} · {i}' for ds, i in tc_order], fontsize=8.3)
    ax.set_xlim(81.5, 105.6)
    ax.set_xticks([85, 90, 95, 100])
    ax.set_ylim(-0.7, 7.1)
    ax.set_xlabel('ToyCar 8-seed mean AUC (unrolled, k = 0)')
    ax.grid(axis='x')
    ax.legend(loc='lower left', fontsize=8.0, handletextpad=0.4)
    ax.set_title('ToyCar per-ID: zGmean lifts weak IDs without hurting id_03', loc='left', fontsize=9.5)

    # --- Right panel: largest per-ID C1 - S1p movers ---
    ax = axes[1]
    ry = np.arange(len(movers))[::-1]
    vals = [s['mean'] for s in movers]
    cols = [GREEN if v >= 0 else ORANGE for v in vals]
    ax.barh(ry, vals, color=cols, height=0.64, zorder=2)
    ax.axvline(0, color=MUTED, lw=0.85, zorder=3)

    key_highlights = {
        ('eval', 'ToyCar', 'id_05'), ('dev', 'ToyCar', 'id_01'),
        ('eval', 'ToyConveyor', 'id_06'), ('eval', 'ToyConveyor', 'id_05'),
        ('eval', 'valve', 'id_05'),
    }
    for y, s in zip(ry, movers):
        v = s['mean']
        is_key = (s['ds'], s['m'], s['id']) in key_highlights
        txt = f'{fmt_signed(v)}  ({s["pos"]}/8)'
        if v >= 0:
            ax.text(v + 0.06, y, txt, ha='left', va='center', fontsize=7.7, color=INK,
                    fontweight='bold' if is_key else 'normal')
        else:
            ax.text(v - 0.06, y, txt, ha='right', va='center', fontsize=7.7, color=INK,
                    fontweight='bold' if is_key else 'normal')

    ax.set_yticks(ry)
    ax.set_yticklabels([f'{s["ds"]} · {s["m"]} {s["id"]}' for s in movers], fontsize=8.0)
    ax.set_xlim(min(vals) - 0.85, max(vals) + 0.95)
    ax.set_xlabel('C1 − S1′ AUC (points, 8-seed mean; k/8 seeds positive)')
    ax.grid(axis='x')
    ax.set_title(f'Largest per-ID movers (|Δ| ≥ 0.15; {len(others)} other IDs within ±{max_other:.2f})',
                 loc='left', fontsize=9.5)

    tc5_d = tc[('eval', 'id_05', 'C1')] - tc[('eval', 'id_05', 'S1p')]
    tc1_d = tc[('dev', 'id_01', 'C1')] - tc[('dev', 'id_01', 'S1p')]
    fig.suptitle(f'Per-ID complementarity: C1 lifts weak ToyCar/ToyConveyor IDs (eval id_05 {fmt_signed(tc5_d)}, '
                 f'dev id_01 {fmt_signed(tc1_d)}, 8/8); eval valve id_05 ({fmt_signed(valve05["mean"])}, 0/8) is the sole large loss',
                 x=0.01, ha='left', fontsize=9.8)
    fig.tight_layout()
    save(fig, 'fig5_perid_complementarity.png')


def fig6():
    """Headline + cross-study: 8-seed ao_nogain single-model rule ladder R0 → S1′ → S1′ᵀ → C1."""
    cm = read('confirm_metrics.csv')
    tta_dev = read_rel('../tta/scores/dev_runs.csv')
    tta_eval = read_rel('../tta/scores/eval_runs.csv')
    if not cm or not tta_dev or not tta_eval:
        print('skip fig6_single_rule_progression.png (missing confirm_metrics.csv or ../tta/scores/{dev,eval}_runs.csv)')
        return

    seed_sys = [f'SCLTFSTgramMFN_ao_nogain_s{s}' for s in ALL_SEEDS]

    def get_series(ds, tta_rows):
        r0 = [metric(cm, s, ds, 'S0', 'overall', 'Amean') for s in seed_sys]
        s1 = [metric(cm, s, ds, 'S1p', 'overall', 'Amean') for s in seed_sys]
        c1 = [metric(cm, s, ds, 'C1', 'overall', 'Amean') for s in seed_sys]
        tta_map = {r['run']: float(r['mean_AUC_pAUC'])
                   for r in tta_rows
                   if r['run'] in seed_sys and r['version'] == 'Ts'
                   and r['rule'] == 'S1p' and r['scope'] == 'overall'}
        s1t = [tta_map[s] for s in seed_sys]
        assert len(r0) == len(s1) == len(s1t) == len(c1) == 8
        assert all(x is not None for x in r0 + s1 + s1t + c1)
        return [r0, s1, s1t, c1]

    dev_s = get_series('dev', tta_dev)
    ev_s = get_series('eval', tta_eval)

    dev_m = [float(np.mean(x)) for x in dev_s]
    ev_m = [float(np.mean(x)) for x in ev_s]
    assert dev_m[0] < dev_m[1] < dev_m[2] < dev_m[3]
    assert ev_m[0] < ev_m[1] < ev_m[2] < ev_m[3]
    ev_beats_tta = sum(1 for a, b in zip(ev_s[3], ev_s[2]) if a > b)
    dev_beats_tta = sum(1 for a, b in zip(dev_s[3], dev_s[2]) if a > b)
    assert ev_beats_tta == 8

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True)
    x = np.arange(4)
    jitter = np.linspace(-0.13, 0.13, len(seed_sys))
    xlabels = ['R0\n(CE only)', 'S1′\n(+ 128-d kNN)', 'S1′ᵀ\n(±1% TTA,\n../tta)', 'C1\n(+ zGmean,\nno TTA)']

    panels = [
        (axes[0], 'dev', dev_s, dev_m, BLUE, PAPER_DEV_AMEAN,
         f'dev (8 seeds): C1 {dev_m[3]:.2f} ({fmt_signed(dev_m[3] - dev_m[0])} vs R0; {dev_beats_tta}/8 > S1′ᵀ)'),
        (axes[1], 'eval', ev_s, ev_m, ORANGE, PAPER_EVAL_AMEAN,
         f'eval (8 seeds): C1 {ev_m[3]:.2f} ({fmt_signed(ev_m[3] - ev_m[0])} vs R0; {ev_beats_tta}/8 > S1′ᵀ)'),
    ]

    all_pts = [v for grp in (dev_s + ev_s) for v in grp] + [PAPER_DEV_AMEAN, PAPER_EVAL_AMEAN]
    ylo, yhi = min(all_pts) - 0.25, max(all_pts) + 0.38

    for ax, ds, series, means, col, paper, title in panels:
        # Paper reference line (achromatic)
        ax.axhline(paper, color=INK_2, lw=1.0, ls='--', zorder=1)
        ax.text(3.38, paper - 0.04, f'OS-SCL paper {ds} ({paper:.2f})',
                ha='right', va='top', fontsize=7.6, color=INK_2)
        # S1′ horizontal dotted guide so both S1′ᵀ and C1 gains over S1′ read directly
        ax.axhline(means[1], color=MUTED, lw=0.75, ls=':', zorder=1)

        # Ladder curve across means
        ax.plot(x, means, color=col, lw=1.9, zorder=3)
        for j, (pts, m) in enumerate(zip(series, means)):
            ax.scatter(np.full(len(pts), j) + jitter, pts, s=16, color=col, alpha=0.38, lw=0, zorder=2)
            ax.scatter([j], [m], s=52, color=col, edgecolors=SURFACE, linewidths=0.8, zorder=4)
            y_txt = max(pts) + 0.07
            lbl = f'{m:.2f}'
            if j == 1:
                lbl += f'\n({fmt_signed(m - means[0])})'
            elif j in (2, 3):
                lbl += f'\n({fmt_signed(m - means[1])} vs S1′)'
            ax.text(j, y_txt, lbl, ha='center', va='bottom', fontsize=7.7, color=INK,
                    fontweight='bold' if j == 3 else 'normal')

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.0)
        ax.set_xlim(-0.48, 3.48)
        ax.set_ylim(ylo, yhi)
        ax.grid(axis='y')
        ax.set_title(title, loc='left', fontsize=9.3)

    axes[0].set_ylabel('Amean = mean(AUC, pAUC)  (dots = 8 seeds)')
    fig.suptitle(f'Single-model rule progression on 8 ao_nogain nets: C1 ({dev_m[3]:.2f} dev / {ev_m[3]:.2f} eval) '
                 f'beats ±1% TTA (S1′ᵀ, ../tta) without TTA',
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    save(fig, 'fig6_single_rule_progression.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
