"""Figures for synthesis/single-final. Reads scores/ only; skips a figure whose inputs are missing.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Palette (max 3 categorical slots + achromatic baselines):
  - fig1-3 (rule comparison): C1 incumbent achromatic (INK_2), S1′ reference light achromatic,
    C1ᵀ candidate blue, S1′ᵀ orange.
  - fig4-5 (dev vs eval diagnostics): dev blue, eval orange, pooled d_pAUC green (dark-ink labelled),
    pooled d_AUC dark ink.
"""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
FRESH_FILES = [
    os.path.join(HERE, '..', 'fresh-confirm', 'scores', 'single.csv'),
    os.path.join(HERE, '..', 'ensemble-g8', 'scores', 'single.csv'),
]
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
MACH_DIAG = ['ToyConveyor', 'ToyCar', 'pump', 'slider', 'fan', 'valve']
SEL, CONF = (2040, 2041, 2042, 2043), (2044, 2045, 2046, 2047)
ALL8 = SEL + CONF
COL = {'S1p': '#b9b8b3', 'C1': INK_2, 'S1pT': ORANGE, 'C1T': BLUE}
NAME = {'S1p': 'S1′', 'C1': 'C1', 'S1pT': 'S1′ᵀ', 'C1T': 'C1ᵀ'}
PAPER = {'dev': (95.71 + 90.23) / 2, 'eval': 93.22}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'axes.axisbelow': True,
    'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def sfmt(v, spec='+.2f'):
    """Format signed numbers with unicode minus (−)."""
    return format(v, spec).replace('-', '−')


def read(name):
    p = name if os.path.isabs(name) else os.path.join(SCORES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        return list(csv.DictReader(f)) if p.endswith('.csv') else json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + name)


def table(*names):
    """{(seed, ds, rule, machine): row} over the given metrics files (later files win)."""
    out = {}
    for n in names:
        for r in read(n) or []:
            s = int(r['system'].rsplit('_s', 1)[1])
            out[(s, r['dataset'], r['rule'], r['machine'])] = {
                k: float(r[k]) for k in ('AUC', 'pAUC', 'mAUC', 'Amean')
            }
    return out


def fig1():
    """Per-seed and bootstrap Δ Amean, C1ᵀ − C1 (and S1′ᵀ − C1), by stage."""
    A, B, E = read('stageA.json'), read('stageB.json'), read('eval.json')
    T = table('metrics_stageA.csv', 'metrics_stageB.csv', 'metrics_eval.csv')
    cells = []
    if A:
        cells.append(('stage A dev\n2040–43', A['sel_dev'], 'dev', SEL))
    if B:
        cells.append(('stage B dev\n2044–47', B['conf_dev'], 'dev', CONF))
        cells.append(('dev\n8 seeds', B['dev8'], 'dev', ALL8))
    if E:
        cells.append(('eval\n8 seeds', E['eval8'], 'eval', ALL8))
    if not cells:
        return print('skip fig1 (no stage JSONs)')
    if B:
        assert B['dev8']['d_Amean'] > 0 and B['dev8']['n_pos_Amean'] == 8
    if E:
        assert E['eval8']['d_Amean'] >= 0 and E['D1']['adopt_C1T']

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for j, (name, d, ds, seeds) in enumerate(cells):
        lo, hi = d['ci95']['Amean']
        ax.plot([j, j], [lo, hi], color=BLUE, lw=2.2, solid_capstyle='butt')
        ax.scatter([j], [d['d_Amean']], color=BLUE, s=34, zorder=3)
        ax.text(j + 0.11, d['d_Amean'],
                f'{sfmt(d["d_Amean"], "+.3f")}\n{d["n_pos_Amean"]}/{d["n"]} > 0',
                va='center', fontsize=8)
        pts = [T[(s, ds, 'C1T', 'overall')]['Amean'] - T[(s, ds, 'C1', 'overall')]['Amean'] for s in seeds]
        ax.scatter([j - 0.16] * len(pts), pts, color=BLUE, s=13, alpha=0.5, lw=0)
        sp = [T[(s, ds, 'S1pT', 'overall')]['Amean'] - T[(s, ds, 'C1', 'overall')]['Amean'] for s in seeds]
        ax.scatter([j - 0.30], [np.mean(sp)], marker='_', s=120, color=ORANGE, lw=2.2)

    ax.legend(handles=[
        Line2D([], [], color=BLUE, marker='o', lw=2.2, label='C1ᵀ − C1: mean, 95% CI, seeds'),
        Line2D([], [], color=ORANGE, lw=2.2, label='S1′ᵀ − C1: seed mean'),
    ], loc='upper right', fontsize=7.8, handlelength=2.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c[0] for c in cells], fontsize=8.2)
    ax.set_xlim(-0.55, len(cells) - 0.1)
    ax.set_ylabel('C1ᵀ − C1, Amean (points)\nbar = paired 95% clip-bootstrap; dots = seeds')
    ax.grid(axis='y')
    if E and B:
        v = 'adopted' if E['D1']['adopt_C1T'] else 'not adopted, C1 stays'
        title = (f'C1ᵀ vs C1: dev {sfmt(B["dev8"]["d_Amean"])} ({B["dev8"]["n_pos_Amean"]}/8), '
                 f'eval {sfmt(E["eval8"]["d_Amean"])} ({E["eval8"]["n_pos_Amean"]}/8) Amean; C1ᵀ {v}')
    else:
        title = 'C1ᵀ − C1 by stage (eval not yet scored)'
    ax.set_title(title, loc='left', fontsize=10, pad=8)
    fig.tight_layout()
    save(fig, 'fig1_delta.png')


def fig2():
    """Per-machine Δ AUC, C1ᵀ − C1, dev and eval 8-seed."""
    B, E = read('stageB.json'), read('eval.json')
    cells = [(n, d) for n, d in (('dev', B and B['dev8']), ('eval', E and E['eval8'])) if d]
    if not cells:
        return print('skip fig2 (no stageB/eval JSON)')
    T = table('metrics_stageB.csv', 'metrics_eval.csv')
    if B:
        pm_dev = B['dev8']['per_machine_dAUC']
        assert max(pm_dev, key=pm_dev.get) == 'ToyConveyor'
    if E:
        assert E['eval8']['per_machine_dAUC']['valve'] < -0.05

    fig, axes = plt.subplots(1, len(cells), figsize=(5.1 * len(cells), 3.7), sharey=True, squeeze=False)
    for ax, (ds, d) in zip(axes[0], cells):
        x = np.arange(len(MACH))
        v = [d['per_machine_dAUC'][m] for m in MACH]
        ax.bar(x, v, color=BLUE, width=0.54, zorder=2)
        for m_i, m in enumerate(MACH):
            pts = [T[(s, ds, 'C1T', m)]['AUC'] - T[(s, ds, 'C1', m)]['AUC'] for s in ALL8]
            ax.scatter([m_i + 0.35] * len(pts), pts, color=INK_2, s=8, alpha=0.6, lw=0, zorder=3)
            ax.text(m_i, v[m_i] + (0.02 if v[m_i] >= 0 else -0.02), sfmt(v[m_i]),
                    ha='center', va='bottom' if v[m_i] >= 0 else 'top', fontsize=8)
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(MACH, fontsize=8.2)
        ax.set_ylim(-0.42, 0.43)
        ax.set_title(f'{ds}, 8 seeds (bar = mean, dots = seeds)', loc='left', fontsize=9.5)
        ax.grid(axis='y')
    axes[0][0].set_ylabel('C1ᵀ − C1, AUC (points)')
    pm = {ds: d['per_machine_dAUC'] for ds, d in cells}
    neg = [f'{ds} {m} {sfmt(v)}' for ds, p in pm.items() for m, v in p.items() if v < -0.05]
    # [review 2026-11-09] eval ToyCar/ToyConveyor moves (+0.10 / +0.09, 1/8 & 2/8 negative) sit within seed noise
    fig.suptitle('TTA on C1: dev gains on ToyConveyor and ToyCar; eval is flat within seed noise'
                 + ('; only loss: ' + ', '.join(neg) if neg else ''),
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    save(fig, 'fig2_per_machine.png')


def fig3():
    """Absolute 8-seed Amean of S1′, S1′ᵀ, C1, C1ᵀ on dev and eval, against the paper."""
    chk, B, E = read('repro_check.json'), read('stageB.json'), read('eval.json')
    if not chk:
        return print('skip fig3 (no repro_check.json)')
    T = table('metrics_check.csv', 'metrics_stageB.csv', 'metrics_eval.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for ax, ds in zip(axes, ('dev', 'eval')):
        rules = ['S1p', 'S1pT', 'C1'] + (['C1T'] if (B if ds == 'dev' else E) else [])
        means = {}
        for j, r in enumerate(rules):
            pts = [T[(s, ds, r, 'overall')]['Amean'] for s in ALL8 if (s, ds, r, 'overall') in T]
            ax.scatter([j] * len(pts), pts, color=COL[r], s=14, alpha=0.55, lw=0, zorder=2)
            mu = float(np.mean(pts))
            means[r] = mu
            ax.plot([j - 0.24, j + 0.24], [mu, mu], color=COL[r], lw=2.5, zorder=3)
            ax.text(j + 0.28, mu, f'{mu:.2f}', va='center', fontsize=8.2)
        assert all(mu > PAPER[ds] for mu in means.values())
        ax.axhline(PAPER[ds], color=MUTED, lw=0.9, ls='--', zorder=1)
        lbl = f'paper (AUC+pAUC)/2 {PAPER[ds]:.2f}' if ds == 'dev' else f'paper {PAPER[ds]:.2f}'
        ax.annotate(lbl, xy=(len(rules) - 0.3, PAPER[ds]), xytext=(0, 3),
                    textcoords='offset points', fontsize=7.6, color=INK_2, va='bottom', ha='right')
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels([NAME[r] for r in rules])
        ax.set_xlim(-0.5, len(rules) - 0.15)
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(min(ylo, PAPER[ds] - 0.08), yhi + 0.06)
        ax.set_title(f'{ds}: Amean, 8 seeds (bar = mean)', loc='left', fontsize=9.5)
        ax.grid(axis='y')
    axes[0].set_ylabel('Amean = mean(AUC, pAUC) (points)')
    fig.suptitle("One ao_nogain network under each single-model rule: every rule's 8-seed mean exceeds the paper on both sets",
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    save(fig, 'fig3_absolute.png')


def fig4_perid_calibration():
    """Explanatory/diagnostic: per-ID dAUC (41 IDs, n_pos/8) vs pooled machine dAUC & dpAUC,
    exposing the eval valve cross-ID calibration paradox and concentration in weak IDs."""
    perid = read('perid_delta.csv')
    summ = read('summary.csv')
    if not perid or not summ:
        return print('skip fig4 (missing perid_delta.csv or summary.csv)')

    assert len(perid) == 41, f'expected 41 IDs, got {len(perid)}'
    pooled = {(r['dataset'], r['machine']): (float(r['d_AUC_vs_C1']), float(r['d_pAUC_vs_C1']))
              for r in summ if r['rule'] == 'C1T' and r['machine'] != 'overall'}

    # Assertions backing the figure's claims
    ev_valve_ids = [r for r in perid if r['dataset'] == 'eval' and r['machine'] == 'valve']
    assert all(float(r['dAUC']) >= 0.0 for r in ev_valve_ids), 'expected all eval valve IDs >= 0'
    ev_v_auc, ev_v_pauc = pooled[('eval', 'valve')]
    assert ev_v_auc < -0.05 and ev_v_pauc < -0.30, 'expected eval valve pooled drop'
    tc_ids = [r for r in perid if r['machine'] == 'ToyConveyor']
    assert len(tc_ids) == 6 and all(float(r['dAUC']) > 0.0 for r in tc_ids), 'expected all 6 ToyConveyor IDs > 0'
    weak = [float(r['dAUC']) for r in perid if float(r['C1_AUC_mean8']) < 97.0]
    strong = [float(r['dAUC']) for r in perid if float(r['C1_AUC_mean8']) >= 97.0]
    assert np.mean(weak) > 5 * np.mean(strong), 'expected gains concentrated in weak IDs'

    fig = plt.figure(figsize=(10.6, 7.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.12)
    ax_dev = fig.add_subplot(gs[0, 0])
    ax_ev = fig.add_subplot(gs[0, 1], sharey=ax_dev)
    ax_sc = fig.add_subplot(gs[1, :])

    ds_col = {'dev': BLUE, 'eval': ORANGE}
    y_pos = {m: len(MACH_DIAG) - 1 - i for i, m in enumerate(MACH_DIAG)}

    # --- Top panels: per-ID dAUC vs pooled machine dAUC & dpAUC ---
    for ax, ds in ((ax_dev, 'dev'), (ax_ev, 'eval')):
        c = ds_col[ds]
        ax.axvline(0, color=MUTED, lw=0.9, zorder=1)
        if ds == 'eval':
            yv = y_pos['valve']
            ax.axhspan(yv - 0.44, yv + 0.44, color='#fae7de', alpha=0.65, zorder=0)

        for m in MACH_DIAG:
            y = y_pos[m]
            ax.axhline(y, color=GRID, lw=0.7, zorder=0)
            p_auc, p_pauc = pooled[(ds, m)]
            # Pooled markers sit slightly below the machine guide line
            yp = y - 0.19
            ax.plot([p_auc, p_pauc], [yp, yp], color=MUTED, lw=1.0, zorder=2)
            ax.scatter([p_auc], [yp], marker='s', s=32, color=INK, zorder=4)
            ax.scatter([p_pauc], [yp], marker='D', s=34, facecolor=GREEN, edgecolor=INK, lw=0.7, zorder=4)

            # Per-ID dots sit slightly above the machine guide line; spread near-ties vertically
            rows = sorted([r for r in perid if r['dataset'] == ds and r['machine'] == m],
                          key=lambda r: float(r['dAUC']))
            ys = np.linspace(y + 0.08, y + 0.25, len(rows)) if len(rows) > 1 else [y + 0.16]
            for yi, r in zip(ys, rows):
                d = float(r['dAUC'])
                npos = int(r['n_pos'])
                fc = c if npos >= 6 else SURFACE
                ax.scatter([d], [yi], marker='o', s=34, facecolor=fc, edgecolor=c, lw=1.35, zorder=5)

        ax.set_xlim(-0.45, 0.48)
        ax.set_ylim(-0.62, len(MACH_DIAG) - 0.30)
        ax.set_yticks([y_pos[m] for m in MACH_DIAG])
        if ds == 'dev':
            ax.set_yticklabels(MACH_DIAG, fontsize=8.8)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_xlabel('C1ᵀ − C1 (points)', fontsize=8.5)
        ax.grid(axis='x')
        n_ids = sum(1 for r in perid if r['dataset'] == ds)
        ax.set_title(f'{"a" if ds == "dev" else "b"}) {ds} ({n_ids} IDs): per-ID dAUC vs pooled machine Δ',
                     loc='left', fontsize=9.3, pad=6)

    # Focused direct annotations on top panels
    ax_dev.annotate('id_01\n+0.31 (8/8)', xy=(0.307, y_pos['ToyCar'] + 0.25),
                    xytext=(6, -2), textcoords='offset points', ha='left', va='center', fontsize=7.3, color=INK)
    ax_dev.annotate('3/3 IDs +0.11..+0.23\n(5–7/8)', xy=(0.229, y_pos['ToyConveyor'] + 0.25),
                    xytext=(6, 1), textcoords='offset points', ha='left', va='center', fontsize=7.1, color=INK_2)
    ax_dev.annotate('pooled dpAUC +0.33', xy=(0.334, y_pos['slider'] - 0.19),
                    xytext=(-8, -14), textcoords='offset points', ha='right', va='top', fontsize=7.3, color=INK,
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    ax_dev.annotate('id_00, id_02\n+0.14, +0.12', xy=(0.140, y_pos['pump'] + 0.25),
                    xytext=(7, -1), textcoords='offset points', ha='left', va='center', fontsize=7.2, color=INK_2)

    ax_ev.annotate('id_05 +0.25\n(7/8)', xy=(0.245, y_pos['ToyCar'] + 0.25),
                   xytext=(6, -2), textcoords='offset points', ha='left', va='center', fontsize=7.3, color=INK)
    ax_ev.annotate('3/3 IDs +0.09..+0.12 (6–7/8)', xy=(0.124, y_pos['ToyConveyor'] + 0.25),
                   xytext=(6, 4), textcoords='offset points', ha='left', va='center', fontsize=7.1, color=INK_2)
    # Calibration paradox callout on eval valve
    yv = y_pos['valve']
    ax_ev.annotate('id_01, id_03: 0.00\nid_05: +0.06 (5/8)',
                   xy=(0.061, yv + 0.24), xytext=(0.13, yv + 0.18),
                   ha='left', va='center', fontsize=7.3, color=INK,
                   arrowprops=dict(arrowstyle='-', color=INK_2, lw=0.7))
    ax_ev.annotate(f'pooled: {sfmt(ev_v_auc)} AUC,\n{sfmt(ev_v_pauc)} pAUC\n(calibration loss)',
                   xy=(ev_v_pauc, yv - 0.19), xytext=(-0.43, yv + 0.56),
                   ha='left', va='bottom', fontsize=7.3, fontweight='bold', color=INK,
                   arrowprops=dict(arrowstyle='->', color=INK, lw=0.9, connectionstyle='arc3,rad=0.14'))

    # Shared legend for top & bottom panels (100% unambiguous)
    top_handles = [
        Line2D([], [], marker='o', ls='none', markersize=6, markerfacecolor=BLUE, markeredgecolor=BLUE,
               label='dev per-ID'),
        Line2D([], [], marker='o', ls='none', markersize=6, markerfacecolor=ORANGE, markeredgecolor=ORANGE,
               label='eval per-ID'),
        Line2D([], [], marker='o', ls='none', markersize=6, markerfacecolor=SURFACE, markeredgecolor=INK_2,
               markeredgewidth=1.3, label='hollow ≤5/8 (filled ≥6/8)'),
        Line2D([], [], marker='s', ls='none', markersize=5.5, color=INK, label='pooled dAUC'),
        Line2D([], [], marker='D', ls='none', markersize=5.8, markerfacecolor=GREEN, markeredgecolor=INK,
               markeredgewidth=0.7, label='pooled dpAUC'),
    ]
    fig.legend(handles=top_handles, loc='upper center', bbox_to_anchor=(0.5, 0.946),
               ncol=5, fontsize=7.7, columnspacing=1.0, handletextpad=0.35)

    # --- Bottom panel: per-ID dAUC vs baseline C1 AUC (all 41 IDs) ---
    ax_sc.axhline(0, color=MUTED, lw=0.9, zorder=1)
    ax_sc.axvline(97.0, color=MUTED, lw=0.8, ls='--', zorder=1)
    ax_sc.axvspan(80.0, 97.0, color='#f3f2ee', alpha=0.75, zorder=0)

    for r in perid:
        ds = r['dataset']
        c = ds_col[ds]
        x = float(r['C1_AUC_mean8'])
        y = float(r['dAUC'])
        npos = int(r['n_pos'])
        fc = c if npos >= 6 else SURFACE
        ax_sc.scatter([x], [y], marker='o', s=40 if npos >= 6 else 36,
                      facecolor=fc, edgecolor=c, lw=1.4, zorder=3)

    # Direct labels for the weak-ID cluster (hand-tuned offsets for zero overlap)
    labels_sc = {
        ('dev', 'ToyCar', 'id_01'):       ('dev ToyCar id_01 (+0.31, 8/8)', (-7, 3), 'right', 'bottom'),
        ('eval', 'ToyCar', 'id_05'):      ('eval ToyCar id_05 (+0.25, 7/8)', (6, 4), 'left', 'bottom'),
        ('dev', 'ToyConveyor', 'id_02'):  ('dev ToyConv id_02 (+0.23, 6/8)', (6, 3), 'left', 'bottom'),
        ('dev', 'ToyConveyor', 'id_03'):  ('dev ToyConv id_03 (+0.21, 7/8)', (6, 4), 'left', 'bottom'),
        ('dev', 'pump', 'id_00'):         ('dev pump id_00 (+0.14, 6/8)', (-6, 8), 'right', 'bottom'),
        ('eval', 'ToyConveyor', 'id_04'): ('eval ToyConv id_04 (+0.12, 7/8)', (6, 8), 'left', 'bottom'),
        ('dev', 'pump', 'id_02'):         ('dev pump id_02 (+0.12)', (6, -12), 'left', 'top'),
        ('eval', 'ToyConveyor', 'id_06'): ('eval ToyConv id_06 (+0.12, 6/8)', (-6, 5), 'right', 'bottom'),
        ('dev', 'ToyConveyor', 'id_01'):  ('dev ToyConv id_01 (+0.11, 5/8)', (0, -18), 'center', 'top'),
        ('eval', 'ToyConveyor', 'id_05'): ('eval ToyConv id_05 (+0.09, 6/8)', (0, -16), 'center', 'top'),
        ('eval', 'valve', 'id_05'):       ('eval valve id_05\n(+0.06, 5/8; pooled ↓)', (7, -2), 'left', 'top'),
        ('eval', 'pump', 'id_03'):        ('eval pump id_03 (−0.04, 4/8)', (6, -1), 'left', 'center'),
    }
    for r in perid:
        key = (r['dataset'], r['machine'], r['id'])
        if key in labels_sc:
            txt, offset, ha, va = labels_sc[key]
            x, y = float(r['C1_AUC_mean8']), float(r['dAUC'])
            ax_sc.annotate(txt, xy=(x, y), xytext=offset, textcoords='offset points',
                           ha=ha, va=va, fontsize=7.4, color=INK,
                           arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6) if abs(offset[1]) >= 8 else None)

    n_weak_pos = sum(1 for v in weak if v > 0)
    ax_sc.text(80.4, 0.325,
               f'weak IDs (C1 < 97%): {n_weak_pos}/{len(weak)} gain, mean {sfmt(np.mean(weak))}',
               fontsize=8.0, color=INK, va='top', ha='left')
    ax_sc.text(97.3, 0.325,
               f'near-ceiling (≥97%): {len(strong)} IDs, mean {sfmt(np.mean(strong))}',
               fontsize=8.0, color=INK_2, va='top', ha='left')

    ax_sc.set_xlim(80.0, 100.8)
    ax_sc.set_ylim(-0.075, 0.355)
    ax_sc.set_xlabel('Baseline C1 per-ID AUC, 8-seed mean (%)', fontsize=8.5)
    ax_sc.set_ylabel('Per-ID Δ AUC, C1ᵀ − C1 (pts)', fontsize=8.5)
    ax_sc.grid(True)
    ax_sc.set_title('c) All 41 machine IDs: per-ID gains concentrate in weak IDs (baseline C1 AUC < 97%)',
                    loc='left', fontsize=9.3, pad=6)

    fig.suptitle(
        f'Per-ID vs pooled C1ᵀ − C1: weak IDs gain {sfmt(np.mean(weak))} AUC; '
        f'eval valve drops pooled ({sfmt(ev_v_auc)} AUC, {sfmt(ev_v_pauc)} pAUC) despite 3/3 IDs ≥ 0',
        x=0.01, y=0.985, ha='left', fontsize=10.2,
    )
    save(fig, 'fig4_perid_calibration.png')


def load_fresh_nogain():
    """Load fresh-seed (2060+) ao_nogain C1 / C1T rows from cross-study committed scores."""
    out = {}
    for p in FRESH_FILES:
        rows = read(p)
        if not rows:
            continue
        for r in rows:
            if '_nogain_s' not in r['run'] or r['rule'] not in ('C1', 'C1T'):
                continue
            s = int(r['run'].rsplit('_s', 1)[1])
            out[(s, r['dataset'], r['rule'])] = {k: float(r[k]) for k in ('AUC', 'pAUC', 'Amean')}
    seeds = sorted({s for (s, ds, rule) in out if rule == 'C1T'
                    and (s, 'dev', 'C1') in out and (s, 'dev', 'C1T') in out
                    and (s, 'eval', 'C1') in out and (s, 'eval', 'C1T') in out})
    return out, seeds


def fig5_additivity_and_fresh():
    """Explanatory + cross-study:
    Left: 2x2 additivity of TTA on S1′ vs on C1 (seen seeds 2040-47, dev & eval).
    Right: paired per-seed C1ᵀ − C1 on seen (2040-47) vs fresh (2060-67) seeds."""
    T = table('metrics_check.csv', 'metrics_stageB.csv', 'metrics_eval.csv')
    needed = [(s, ds, r, 'overall') for s in ALL8 for ds in ('dev', 'eval') for r in ('S1p', 'S1pT', 'C1', 'C1T')]
    if not all(k in T for k in needed):
        return print('skip fig5 (missing metrics_{check,stageB,eval}.csv)')

    # Compute 2x2 additivity deltas on seen seeds 2040-47
    d_s1 = {ds: [T[(s, ds, 'S1pT', 'overall')]['Amean'] - T[(s, ds, 'S1p', 'overall')]['Amean'] for s in ALL8]
            for ds in ('dev', 'eval')}
    d_c1 = {ds: [T[(s, ds, 'C1T', 'overall')]['Amean'] - T[(s, ds, 'C1', 'overall')]['Amean'] for s in ALL8]
            for ds in ('dev', 'eval')}

    # Assertions for Panel A
    assert np.mean(d_s1['dev']) > 0 and np.mean(d_c1['dev']) > 0
    assert abs(np.mean(d_c1['dev']) - np.mean(d_s1['dev'])) < 0.03, 'zGmean should not dilute TTA on dev'
    assert np.mean(d_s1['eval']) < np.mean(d_s1['dev']) and np.mean(d_c1['eval']) < np.mean(d_c1['dev'])

    # Load cross-study fresh seeds (gracefully optional)
    F, fseeds = load_fresh_nogain()
    has_fresh = len(fseeds) > 0
    if not has_fresh:
        print('note fig5: fresh-confirm/ensemble-g8 single.csv missing; plotting additivity panel only')

    if has_fresh:
        f_c1 = {ds: [F[(s, ds, 'C1T')]['Amean'] - F[(s, ds, 'C1')]['Amean'] for s in fseeds]
                for ds in ('dev', 'eval')}
        assert np.mean(f_c1['dev']) > 0 and sum(v > 0 for v in f_c1['dev']) == len(fseeds)
        assert np.mean(f_c1['eval']) > 0
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    else:
        fig, axL = plt.subplots(1, 1, figsize=(5.6, 4.3))
        axR = None

    ds_col = {'dev': BLUE, 'eval': ORANGE}

    # --- Left panel: 2x2 additivity ---
    x_pairs = {'dev': (0.0, 1.0), 'eval': (2.35, 3.35)}
    axL.axhline(0, color=MUTED, lw=0.9, zorder=1)
    for ds in ('dev', 'eval'):
        x0, x1 = x_pairs[ds]
        c = ds_col[ds]
        v0, v1 = d_s1[ds], d_c1[ds]
        for a, b in zip(v0, v1):
            axL.plot([x0, x1], [a, b], color=c, alpha=0.30, lw=0.95, zorder=2)
        axL.scatter([x0] * len(v0), v0, color=c, s=18, alpha=0.55, lw=0, zorder=3)
        axL.scatter([x1] * len(v1), v1, color=c, s=18, alpha=0.55, lw=0, zorder=3)

        m0, m1 = float(np.mean(v0)), float(np.mean(v1))
        p0, p1 = sum(v > 0 for v in v0), sum(v > 0 for v in v1)
        axL.plot([x0, x1], [m0, m1], color=c, lw=2.6, zorder=4)
        axL.scatter([x0, x1], [m0, m1], color=c, edgecolor=SURFACE, lw=0.8, s=56, zorder=5)

        axL.annotate(f'{sfmt(m0, "+.3f")}\n{p0}/8', xy=(x0, m0), xytext=(-9, 0),
                     textcoords='offset points', ha='right', va='center', fontsize=8.0, color=INK)
        axL.annotate(f'{sfmt(m1, "+.3f")}\n{p1}/8', xy=(x1, m1), xytext=(9, 0),
                     textcoords='offset points', ha='left', va='center', fontsize=8.0, color=INK)

        # Interaction annotation cleanly below each bundle
        inter = m1 - m0
        y_int = 0.016 if ds == 'dev' else -0.098
        note = 'no dilution' if ds == 'dev' else 'both shrink'
        axL.text((x0 + x1) / 2, y_int, f'interaction {sfmt(inter, "+.3f")} ({note})',
                 ha='center', va='bottom', fontsize=7.5, color=INK_2)

    axL.set_xticks([0.0, 1.0, 2.35, 3.35])
    axL.set_xticklabels(['S1′ᵀ − S1′\n(no zGmean)', 'C1ᵀ − C1\n(+ zGmean)',
                         'S1′ᵀ − S1′\n(no zGmean)', 'C1ᵀ − C1\n(+ zGmean)'], fontsize=8.0)
    axL.set_xlim(-0.72, 4.08)
    axL.set_ylim(-0.115, 0.270)
    axL.set_ylabel('Paired TTA Δ Amean (points, 8 seeds)')
    axL.grid(axis='y')
    axL.text(0.5, 0.258, 'dev (2040–47)', ha='center', va='top', fontsize=8.6, fontweight='bold', color=BLUE)
    axL.text(2.85, 0.258, 'eval (2040–47)', ha='center', va='top', fontsize=8.6, fontweight='bold', color=ORANGE)
    axL.set_title('a) 2×2 additivity: TTA on S1′ vs on C1 (seen seeds)', loc='left', fontsize=9.3, pad=6)

    # --- Right panel: seen (2040-47) vs fresh (2060-67) seeds ---
    if has_fresh and axR is not None:
        axR.axhline(0, color=MUTED, lw=0.9, zorder=1)
        f_rng = f'{fseeds[0]}–{str(fseeds[-1])[-2:]}'
        nf = len(fseeds)
        for ds in ('dev', 'eval'):
            x0, x1 = x_pairs[ds]
            c = ds_col[ds]
            vs, vf = d_c1[ds], f_c1[ds]
            # Subtle deterministic horizontal jitter so clustered seed dots stay distinct
            js = np.linspace(-0.07, 0.07, len(vs))
            jf = np.linspace(-0.07, 0.07, len(vf))
            axR.scatter(x0 + js, sorted(vs), color=c, s=22, alpha=0.55, lw=0, zorder=3)
            axR.scatter(x1 + jf, sorted(vf), color=c, s=22, alpha=0.55, lw=0, zorder=3)

            ms, mf = float(np.mean(vs)), float(np.mean(vf))
            ps, pf = sum(v > 0 for v in vs), sum(v > 0 for v in vf)
            axR.plot([x0, x1], [ms, mf], color=c, ls='--', lw=1.4, alpha=0.8, zorder=3)
            axR.plot([x0 - 0.17, x0 + 0.17], [ms, ms], color=c, lw=2.6, zorder=4)
            axR.plot([x1 - 0.17, x1 + 0.17], [mf, mf], color=c, lw=2.6, zorder=4)

            axR.annotate(f'{sfmt(ms, "+.3f")}\n{ps}/8', xy=(x0 - 0.19, ms), xytext=(-3, 0),
                         textcoords='offset points', ha='right', va='center', fontsize=8.0, color=INK)
            axR.annotate(f'{sfmt(mf, "+.3f")}\n{pf}/{nf}', xy=(x1 + 0.19, mf), xytext=(3, 0),
                         textcoords='offset points', ha='left', va='center', fontsize=8.0, color=INK)

        axR.set_xticks([0.0, 1.0, 2.35, 3.35])
        axR.set_xticklabels([f'seen\n2040–47', f'fresh\n{f_rng}',
                             f'seen\n2040–47', f'fresh\n{f_rng}'], fontsize=8.0)
        axR.set_xlim(-0.72, 4.08)
        axR.grid(axis='y')
        axR.text(0.5, 0.258, 'dev (C1ᵀ − C1)', ha='center', va='top', fontsize=8.6, fontweight='bold', color=BLUE)
        axR.text(2.85, 0.258, 'eval (C1ᵀ − C1)', ha='center', va='top', fontsize=8.6, fontweight='bold', color=ORANGE)
        axR.text(2.85, -0.098, 'fresh seeds confirm small positive eval edge',
                 ha='center', va='bottom', fontsize=7.5, color=INK_2)
        axR.set_title(f'b) Fresh-seed check: seen vs fresh ({nf} seeds, cross-study)',
                      loc='left', fontsize=9.3, pad=6)

        title = (f'TTA adds to C1 on dev ({sfmt(np.mean(d_c1["dev"]))} vs {sfmt(np.mean(d_s1["dev"]))} on S1′) '
                 f'and replicates on fresh seeds ({sfmt(np.mean(f_c1["dev"]))} dev, {sfmt(np.mean(f_c1["eval"]))} eval)')
    else:
        title = (f'TTA adds to C1 on dev ({sfmt(np.mean(d_c1["dev"]))} vs {sfmt(np.mean(d_s1["dev"]))} on S1′); '
                 f'both shrink on eval ({sfmt(np.mean(d_c1["eval"]))} vs {sfmt(np.mean(d_s1["eval"]))})')

    fig.suptitle(title, x=0.01, ha='left', fontsize=10.1)
    fig.tight_layout()
    save(fig, 'fig5_additivity_and_fresh.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4_perid_calibration, fig5_additivity_and_fresh):
        try:
            f()
        except (KeyError, TypeError, ValueError) as e:     # degrade gracefully on partial scores/
            print(f'skipped {f.__name__}: {e!r}')
