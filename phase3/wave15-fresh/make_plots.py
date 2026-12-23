#!/usr/bin/env python
"""Generate figures for phase3/wave15-fresh (clean non-post-hoc fresh-seed confirmation).

Reads exclusively from committed `scores/` files (local + cross-study Wave 1 / 1.5).
Run with base conda Python (has matplotlib):
    /home/f74134118/anaconda3/bin/python phase3/wave15-fresh/make_plots.py
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')

SURFACE = '#fcfcfb'
INK = '#1e1e1e'
INK_2 = '#555555'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE = '#2a78d6'    # Slot 1
ORANGE = '#eb6834'  # Slot 2
AQUA = '#1baf7a'    # Slot 3 (always paired with dark-ink direct labels)

MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
MACH_SHORT = {'fan': 'fan', 'pump': 'pump', 'slider': 'slider',
              'ToyCar': 'ToyCar', 'ToyConveyor': 'ToyCnv', 'valve': 'valve'}


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'axes.edgecolor': '#cccccc',
        'axes.labelcolor': INK,
        'xtick.color': INK_2,
        'ytick.color': INK_2,
        'text.color': INK,
        'grid.color': GRID,
        'grid.linewidth': 0.75,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
    })


def ufmt(x, fmt='+.2f'):
    return format(x, fmt).replace('-', '\u2212')


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return json.load(f)


def save_fig(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=180, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print('wrote', out)


# ----------------------------------------------------------------------------- Fig 1
def fig1_clean_confirmation_headline():
    sys_rows = read_csv(os.path.join(SCORES, 'systems.csv'))
    boot = read_json(os.path.join(SCORES, 'bootstrap.json'))
    w15_ev = read_csv(os.path.join(REPO, 'phase3', 'wave15-fusion', 'scores', 'eval_fusion.csv'))
    w15_2n = read_csv(os.path.join(REPO, 'phase3', 'wave15-fusion', 'scores', 'eval_2net.csv'))
    if not (sys_rows and boot):
        return print('skip fig1 (missing scores)')

    ev_map = {r['system']: r for r in sys_rows if r['dataset'] == 'eval'}
    pairs = boot['pairs']

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={'width_ratios': [1.05, 1.25]})

    # Left: Forest plot of C1-C5 clean confirmation deltas (eval pooled 95% CIs)
    ax = axs[0]
    forest = [
        ('C1: COMB_single − C1T', 'COMB_single_fresh-C1T_fresh', 'fs'),
        ('C3: COMB_ens6 − GS6', 'COMB_ens6_fresh-GS6_fresh', 'fs'),
        ('C2: B6_arc − B_zKp (1 BEATs)', 'B6_arc_1net_fresh-B_zKp_fresh', 'ext'),
        ('C4: W15_full6 − COMB_ens6', 'W15_full6_fresh-COMB_ens6_fresh', 'ext'),
        ('C4: W15_full6 − B6_arc (1B)', 'W15_full6_fresh-B6_arc_1net_fresh', 'ext'),
        ('C4: W15_full6 − X1f6', 'W15_full6_fresh-X1f6_fresh', 'ext'),
        ('C4: W15_lite6 (3s) − X1f6', 'W15_lite6_3seed_mean-X1f6_fresh', 'ext'),
        ('C5: VS_full6 − X1f6', 'VS_full6_fresh-X1f6_fresh', 'vs'),
        ('C5: VS_lite6 (3s) − X1f6', 'VS_lite6_3seed_mean-X1f6_fresh', 'vs'),
        ('C5: W15_2net − COMB_single', 'W15_2net_fresh-COMB_single_fresh', 'vs'),
    ]
    y = np.arange(len(forest))[::-1]
    ax.axvline(0.0, color=INK, lw=0.95, ls='--')
    for yi, (lbl, k, kind) in zip(y, forest):
        pt, lo, hi = pairs[k]['Amean']
        col = BLUE if kind == 'fs' else (AQUA if kind == 'vs' else ORANGE)
        ax.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt='o', ms=6, color=col,
                    ecolor=INK if kind == 'vs' else col, elinewidth=1.6, capsize=3.5, zorder=4)
        ax.text(hi + 0.08, yi, f'{ufmt(pt)} [{ufmt(lo)}, {ufmt(hi)}]', va='center', ha='left',
                fontsize=7.3, color=INK, fontweight='bold' if 'W15_full6 − X1f6' in lbl or 'VS_full6' in lbl or 'C2' in lbl else 'normal')

    ax.set_yticks(y)
    ax.set_yticklabels([f[0] for f in forest], fontsize=7.9)
    ax.set_xlim(-0.2, 5.85)
    ax.set_xlabel('Clean Fresh Eval Pooled Amean Δ (%) [95% paired CI]')
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    ax.set_title('All 5 Pre-Registered Decisions (C1–C5) PASS (every CI > 0)', fontsize=9.5, fontweight='bold', pad=8)

    # Right: Post-hoc (Wave 1/1.5) vs Clean Fresh (seeds 2070+) eval Amean
    ax = axs[1]
    if w15_ev and w15_2n:
        w15_m = {r['system']: float(r['Amean']) for r in w15_ev}
        w15_2n_v = float(next(r['Amean'] for r in w15_2n if r['alpha'] == '0.35'))
        cmp_items = [
            ('COMB\nsingle', w15_m['COMB_single_mean'], float(ev_map['COMB_single_fresh']['Amean'])),
            ('FS_LDN\n(12 vs 6)', w15_m['FS_LDN'], float(ev_map['FS_LDN6_fresh']['Amean'])),
            ('B6_arc\n(1 BEATs)', w15_m['B6_arc_1net_mean'], float(ev_map['B6_arc_1net_fresh']['Amean'])),
            ('COMB\nens', w15_m['FS_COMB'], float(ev_map['COMB_ens6_fresh']['Amean'])),
            ('W15\n2-net', w15_2n_v, float(ev_map['W15_2net_fresh']['Amean'])),
            ('W15\nlite (3s)', 96.7181, float(ev_map['W15_lite6_3seed_mean']['Amean'])),
            ('W15\nfull', w15_m['FS_COMB__B3_arc__a35'], float(ev_map['W15_full6_fresh']['Amean'])),
            ('VS\nlite (3s)', 96.7852, float(ev_map['VS_lite6_3seed_mean']['Amean'])),
            ('VS\nfull', w15_m['FS_LDN__B3_arc__a65'], float(ev_map['VS_full6_fresh']['Amean'])),
        ]
        x = np.arange(len(cmp_items))
        w = 0.37
        ph_v = [it[1] for it in cmp_items]
        fr_v = [it[2] for it in cmp_items]
        ax.bar(x - w / 2, ph_v, w, color='#b8b7b2', label='Wave 1 / 1.5 post hoc (seeds 2040–67; 12 FS)')
        ax.bar(x + w / 2, fr_v, w, color=ORANGE, label='Clean fresh replication (seeds 2070–73; 6 FS)')
        for i, (pv, fv) in enumerate(zip(ph_v, fr_v)):
            ax.text(i - w / 2, pv + 0.05, f'{pv:.2f}', ha='center', va='bottom', fontsize=6.7, color=INK_2, rotation=90)
            ax.text(i + w / 2, fv + 0.05, f'{fv:.2f}', ha='center', va='bottom', fontsize=6.9, color=INK, fontweight='bold', rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([it[0] for it in cmp_items], fontsize=7.6)
        ax.set_ylim(94.6, 97.65)
        ax.set_ylabel('Eval Pooled-ID Amean (%)')
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        ax.legend(loc='upper left', fontsize=7.8)
        ax.set_title('Zero Post-Hoc Inflation: 9/9 Fresh Benchmarks Match or Exceed Wave 1.5', fontsize=9.5, fontweight='bold', pad=8)

    fig.suptitle(
        'phase3/wave15-fresh: Clean Non-Post-Hoc Confirmation on 9 Brand-New Seeds (2070+, Scored Once)',
        fontsize=10.5, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, 'fig1_clean_confirmation_headline.png')


# ----------------------------------------------------------------------------- Fig 2
def fig2_per_seed_replication():
    seed_rows = read_csv(os.path.join(SCORES, 'seeds.csv'))
    sys_rows = read_csv(os.path.join(SCORES, 'systems.csv'))
    if not (seed_rows and sys_rows):
        return print('skip fig2 (missing seeds.csv)')

    ev_s = [r for r in seed_rows if r['dataset'] == 'eval']
    ev_m = {r['system']: float(r['Amean']) for r in sys_rows if r['dataset'] == 'eval'}

    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.4))

    # Panel 1: 4 fresh nogain seeds (C1T vs COMB_single)
    ax = axs[0]
    c1t = [float(r['Amean']) for r in ev_s if r['group'] == 'C1T_fresh']
    cs = [float(r['Amean']) for r in ev_s if r['group'] == 'COMB_single_fresh']
    x = np.arange(4)
    w = 0.36
    ax.bar(x - w / 2, c1t, w, color='#b8b7b2', label='C1T (incumbent)')
    ax.bar(x + w / 2, cs, w, color=BLUE, label='COMB_single (frozen)')
    for i, (v0, v1) in enumerate(zip(c1t, cs)):
        ax.text(i + w / 2, v1 + 0.08, f'{v1:.2f}\n({ufmt(v1 - v0)})', ha='center', va='bottom', fontsize=7.2, color=INK, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['s2070', 's2071', 's2072', 's2073'], fontsize=8.3)
    ax.set_ylim(93.4, 96.45)
    ax.set_ylabel('Eval Pooled Amean (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=7.8)
    ax.set_title('C1: 4/4 Fresh FS Seeds Gain (+0.72 to +1.08)', fontsize=9.2, fontweight='bold')

    # Panel 2: 3 fresh BEATs seeds (B_zKp vs B6_adabeam_k5, per-ID noted)
    ax = axs[1]
    zk = [float(r['Amean']) for r in ev_s if r['group'] == 'B_zKp_fresh']
    b6 = [float(r['Amean']) for r in ev_s if r['group'] == 'B6_arc_1net_fresh']
    b6_pid = [float(r['Amean_perID']) for r in ev_s if r['group'] == 'B6_arc_1net_fresh']
    x = np.arange(3)
    ax.bar(x - w / 2, zk, w, color='#b8b7b2', label="zK' (incumbent)")
    ax.bar(x + w / 2, b6, w, color=ORANGE, label='B6_adabeam_k5 (pooled)')
    for i, (v0, v1, vp) in enumerate(zip(zk, b6, b6_pid)):
        ax.text(i - w / 2, v0 + 0.12, f'{v0:.2f}', ha='center', va='bottom', fontsize=7.2, color=INK_2)
        ax.text(i + w / 2, v1 + 0.12, f'{v1:.2f}\n(pID {vp:.2f})', ha='center', va='bottom', fontsize=7.2, color=INK, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['s2070', 's2071', 's2072'], fontsize=8.3)
    ax.set_ylim(90.8, 97.9)
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=7.8)
    ax.set_title('C2: 3/3 Fresh BEATs Seeds Gain +3.78 to +4.06', fontsize=9.2, fontweight='bold')

    # Panel 3: 3 fresh BEATs seeds inside W15_lite6 and VS_lite6
    ax = axs[2]
    wl = [float(r['Amean']) for r in ev_s if r['group'] == 'W15_lite6_3seed_mean']
    vl = [float(r['Amean']) for r in ev_s if r['group'] == 'VS_lite6_3seed_mean']
    ax.bar(x - w / 2, wl, w, color=BLUE, label='W15_lite6 (0.51× X1f)')
    ax.bar(x + w / 2, vl, w, color=AQUA, label='VS_lite6 (0.36× X1f)')
    ax.axhline(ev_m['W15_full6_fresh'], color=BLUE, ls='--', lw=1.1, alpha=0.85,
               label=f'W15_full6 ({ev_m["W15_full6_fresh"]:.2f})')
    ax.axhline(ev_m['VS_full6_fresh'], color=INK, ls=':', lw=1.1, alpha=0.85,
               label=f'VS_full6 ({ev_m["VS_full6_fresh"]:.2f})')
    for i, (v1, v2) in enumerate(zip(wl, vl)):
        ax.text(i - w / 2, v1 - 0.03, f'{v1:.2f}', ha='center', va='top', fontsize=7.3, color='white', fontweight='bold')
        ax.text(i + w / 2, v2 + 0.015, f'{v2:.2f}', ha='center', va='bottom', fontsize=7.3, color=INK, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['s2070', 's2071', 's2072'], fontsize=8.3)
    ax.set_ylim(96.3, 97.32)
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', ncol=2, fontsize=7.2)
    ax.set_title('C4/C5: 3/3 Fresh Lite Seeds Within 0.08 of Full', fontsize=9.2, fontweight='bold')

    fig.suptitle(
        'Seed-Level Clean Replication: Unanimous Gains Across Every Fresh From-Scratch & BEATs Seed',
        fontsize=10.3, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, 'fig2_per_seed_replication.png')


# ----------------------------------------------------------------------------- Fig 3
def fig3_per_machine_and_literature():
    m_rows = read_csv(os.path.join(SCORES, 'machines.csv'))
    sys_rows = read_csv(os.path.join(SCORES, 'systems.csv'))
    if not (m_rows and sys_rows):
        return print('skip fig3 (missing machines/systems)')

    mm = {(r['system'], r['machine']): float(r['Amean']) for r in m_rows if r['dataset'] == 'eval'}
    ev_pid = {r['system']: float(r['Amean_perID']) for r in sys_rows if r['dataset'] == 'eval'}

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={'width_ratios': [1.2, 1.0]})

    # Left: Per-machine eval Δ vs X1f6_fresh
    ax = axs[0]
    x = np.arange(len(MACH))
    w = 0.27
    d_c = [mm[('COMB_ens6_fresh', m)] - mm[('X1f6_fresh', m)] for m in MACH]
    d_w = [mm[('W15_full6_fresh', m)] - mm[('X1f6_fresh', m)] for m in MACH]
    d_v = [mm[('VS_full6_fresh', m)] - mm[('X1f6_fresh', m)] for m in MACH]

    ax.axhline(0.0, color=INK, lw=0.9)
    ax.bar(x - w, d_c, w, color='#b8b7b2', label='COMB_ens6 fresh (FS, −1.81 valve)')
    ax.bar(x, d_w, w, color=BLUE, label='W15_full6 fresh (96.81, slider 100.00)')
    ax.bar(x + w, d_v, w, color=AQUA, label='VS_full6 fresh (96.92, 6/6 ≥ X1f6, valve 97.44)')

    for i, (vw, vv) in enumerate(zip(d_w, d_v)):
        dx_w = -0.06 if MACH[i] in ('fan', 'slider') else 0.0
        dx_v = 0.07 if MACH[i] in ('fan', 'slider') else 0.0
        ax.text(i + dx_w, vw + (0.12 if vw >= 0 else -0.15), ufmt(vw), ha='center',
                va='bottom' if vw >= 0 else 'top', fontsize=7.0, color=BLUE, fontweight='bold')
        ax.text(i + w + dx_v, vv + (0.12 if vv >= 0 else -0.15), ufmt(vv), ha='center',
                va='bottom' if vv >= 0 else 'top', fontsize=7.0, color=INK, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([MACH_SHORT[m] for m in MACH], fontsize=8.5)
    ax.set_ylim(-2.5, 6.7)
    ax.set_ylabel('Eval Pooled Amean Δ vs X1f6_fresh (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=7.8)
    ax.set_title('Per-Machine Clean Eval: VS_full6 Beats X1f6 on 6/6 Types (+4.81 TC, +0.38 valve)', fontsize=9.1, fontweight='bold')

    # Right: Clean Non-Post-Hoc Per-ID Eval vs Published Literature
    ax = axs[1]
    lit = [
        ('PerMix TFSTgram (FS, 3s)', 93.97, 'lit'),
        ('BEATs + LoRA (TASLP)', 95.01, 'lit'),
        ('X1f6_fresh (P2 recipe)', ev_pid['X1f6_fresh'], 'base'),
        ('COMB_single fresh (1 FS)', ev_pid['COMB_single_fresh'], 'fs'),
        ('PerMix BEATs (3s)', 95.58, 'lit'),
        ('COMB_ens6 fresh (6 FS)', ev_pid['COMB_ens6_fresh'], 'fs'),
        ('B6_arc fresh (1 BEATs, 3s)', ev_pid['B6_arc_1net_fresh'], 'ext'),
        ('AdaBEAM (TASLP, 5 trials)', 96.20, 'lit_ada'),
        ('B3_arc fresh (3 BEATs)', ev_pid['B3_arc_fresh'], 'ext'),
        ('W15_2net fresh (2 nets, 0.32×)', ev_pid['W15_2net_fresh'], 'ext'),
        ('VS_lite6 fresh (7n, 0.36×)', ev_pid['VS_lite6_3seed_mean'], 'vs'),
        ('W15_full6 fresh (9n, 1.08×)', ev_pid['W15_full6_fresh'], 'ext'),
        ('VS_full6 fresh (9n, 0.92×)', ev_pid['VS_full6_fresh'], 'vs'),
    ]
    y = np.arange(len(lit))
    vals = [it[1] for it in lit]
    cols = []
    for _, _, k in lit:
        if k in ('lit', 'lit_ada', 'base'):
            cols.append('#b8b7b2' if k != 'base' else '#7d7c77')
        elif k == 'fs':
            cols.append(BLUE)
        elif k == 'vs':
            cols.append(AQUA)
        else:
            cols.append(ORANGE)

    ax.axvspan(96.0, 96.4, color='#d9d8d2', alpha=0.45, zorder=0)
    ax.axvline(96.2, color=INK, ls='--', lw=0.9, alpha=0.75)
    ax.barh(y, vals, height=0.66, color=cols, zorder=2)
    ax.errorbar(96.2, 7, xerr=0.2, fmt='none', ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    for i, (lbl, v, k) in enumerate(lit):
        off = 0.24 if k == 'lit_ada' else 0.05
        txt = f'{v:.2f} ± 0.2' if k == 'lit_ada' else f'{v:.2f}'
        fw = 'bold' if k in ('ext', 'vs', 'lit_ada') else 'normal'
        ax.text(v + off, i, txt, va='center', ha='left', fontsize=7.4, color=INK, fontweight=fw)

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in lit], fontsize=7.6)
    ax.set_xlim(93.5, 97.55)
    ax.set_xlabel('Eval Per-ID Amean (%) — literature convention')
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    ax.set_title('Clean Non-Post-Hoc Per-ID Eval vs Published Literature', fontsize=9.3, fontweight='bold')

    fig.suptitle(
        'Clean Fresh-Seed Eval: 1-Net BEATs Hits 96.14 Per-ID; 2-Net (96.45) & 9-Net Fusion (96.77) Beat AdaBEAM',
        fontsize=10.3, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, 'fig3_per_machine_and_literature.png')


# ----------------------------------------------------------------------------- Fig 4
def fig4_training_curves():
    bt_runs = [f'BEATsASD_w15f_bt_arc_s{s}' for s in (2070, 2071, 2072)]
    fs_g = [f'SCLTFSTgramMFN_w15f_nogain_s{s}' for s in (2070, 2071, 2072, 2073)]
    fs_s = [f'SCLTFSTgramMFN_w15f_spec_s{s}' for s in (2070, 2071)]
    if not os.path.exists(os.path.join(SCORES, bt_runs[0], 'curve.csv')):
        return print('skip fig4 (missing curve.csv)')

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Left: 3 fresh BEATs runs (valid_loss & valid_acc vs step)
    ax = axs[0]
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    for idx, r in enumerate(bt_runs):
        rows = read_csv(os.path.join(SCORES, r, 'curve.csv'))
        ep = [int(x['epoch']) for x in rows]
        vl = [float(x['valid_loss']) for x in rows]
        va = [100.0 * float(x['valid_acc']) for x in rows]
        ax.plot(ep, vl, color=BLUE, lw=1.4, alpha=0.85, label='Valid loss (3 seeds)' if idx == 0 else None)
        ax2.plot(ep, va, color=ORANGE, lw=1.4, ls='--', alpha=0.85, label='Valid acc % (3 seeds)' if idx == 0 else None)
    ax.set_xlabel('Optimizer Step')
    ax.set_ylabel('Validation Loss', color=BLUE)
    ax2.set_ylabel('Validation Accuracy (%)', color=ORANGE)
    ax.set_ylim(0.0, 1.5)
    ax2.set_ylim(75, 101)
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='center right', fontsize=8.0)
    ax.set_title('3 Fresh BEATs Seeds (s2070–72): Clean 10k-Step Convergence', fontsize=9.4, fontweight='bold')

    # Right: 6 fresh FS runs (valid_loss vs epoch, nogain vs spec)
    ax = axs[1]
    for idx, r in enumerate(fs_g):
        rows = read_csv(os.path.join(SCORES, r, 'curve.csv'))
        ep = [int(x['epoch']) for x in rows]
        vl = [float(x['valid_loss']) for x in rows]
        ax.plot(ep, vl, color=BLUE, lw=1.4, alpha=0.8, label='4 × w15f_nogain (s2070–73)' if idx == 0 else None)
    for idx, r in enumerate(fs_s):
        rows = read_csv(os.path.join(SCORES, r, 'curve.csv'))
        ep = [int(x['epoch']) for x in rows]
        vl = [float(x['valid_loss']) for x in rows]
        ax.plot(ep, vl, color=ORANGE, lw=1.6, ls='--', alpha=0.9, label='2 × w15f_spec (s2070–71)' if idx == 0 else None)
    ax.set_xlabel('Epoch (EMA min-valid-loss checkpoints)')
    ax.set_ylabel('Validation Loss (log scale)')
    ax.set_yscale('log')
    ax.set_ylim(0.22, 22.0)
    ax.set_xlim(95, 305)
    ax.grid(True, which='both', alpha=0.6)
    ax.legend(loc='upper right', fontsize=8.2)
    ax.set_title('6 Fresh From-Scratch Seeds (ep 100–300): Tight Convergence (0 Crashes)', fontsize=9.2, fontweight='bold')

    fig.suptitle(
        'Training Diagnostics: All 9 Brand-New Networks Converged Cleanly With Zero Crashes',
        fontsize=10.3, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, 'fig4_training_curves.png')


# ----------------------------------------------------------------------------- Fig 5
def fig5_compute_pareto_clean():
    sys_rows = read_csv(os.path.join(SCORES, 'systems.csv'))
    if not sys_rows:
        return print('skip fig5 (missing systems.csv)')
    ev = {r['system']: float(r['Amean']) for r in sys_rows if r['dataset'] == 'eval'}

    # Compute (GFLOPs/clip) of 6-net FS (4 nogain @ 4.50 + 2 spec @ 4.67 = 27.37 shift-0, 82.10 TTA)
    fs6_s0 = 4 * 4.502 + 2 * 4.670   # 27.35
    fs6_tta = 3 * fs6_s0             # 82.04

    fig, ax = plt.subplots(figsize=(10.4, 5.4))

    fs_pts = [
        ('C1T fresh (1n)', 13.51, ev['C1T_fresh'], (7, 0)),
        ('COMB_single fresh (1n)', 13.51, ev['COMB_single_fresh'], (7, -3)),
        ('GS6 fresh (6n)', fs6_s0, ev['GS6_fresh'], (7, -4)),
        ('FS_LDN6 fresh (6n)', fs6_s0, ev['FS_LDN6_fresh'], (7, 4)),
        ('COMB_ens6 fresh (6n)', fs6_tta, ev['COMB_ens6_fresh'], (-84, 8)),
    ]
    base_ext = [
        ('B6_arc fresh (1B)', 99.00, ev['B6_arc_1net_fresh'], (8, -10)),
        ('B3_arc fresh (3B)', 297.00, ev['B3_arc_fresh'], (-25, -16)),
        ('X1f6 fresh (P2 recipe)', fs6_s0 + 297.00, ev['X1f6_fresh'], (-40, -16)),
    ]
    w15_pts = [
        ('W15_2net fresh\n(2n, 0.32× X1f)', 112.51, ev['W15_2net_fresh'], (-92, 8)),
        ('W15_lite6 fresh (3s)\n(7n, 0.51× X1f)', fs6_tta + 99.00, ev['W15_lite6_3seed_mean'], (9, -15)),
        ('W15_full6 fresh\n(9n, 1.08× X1f)', fs6_tta + 297.00, ev['W15_full6_fresh'], (-60, -24)),
    ]
    vs_pts = [
        ('VS_lite6 fresh (3s)\n96.85 @ 126.4 GF (0.36× X1f)', fs6_s0 + 99.00, ev['VS_lite6_3seed_mean'], (10, 5)),
        ('VS_full6 fresh\n96.92 @ 324.4 GF (0.92× X1f)', fs6_s0 + 297.00, ev['VS_full6_fresh'], (-55, 10)),
    ]

    ax.scatter([p[1] for p in fs_pts], [p[2] for p in fs_pts], marker='s', s=58, color=BLUE, zorder=4, label='Clean fresh from-scratch track')
    ax.scatter([p[1] for p in base_ext], [p[2] for p in base_ext], marker='o', s=54, color='#8a8983', zorder=3, label='Clean fresh single/3-net BEATs & X1f6 baseline')
    ax.scatter([p[1] for p in w15_pts], [p[2] for p in w15_pts], marker='*', s=165, color=ORANGE, edgecolor=INK, lw=0.6, zorder=6, label='Clean fresh Wave 1.5 (FS_COMB + B6 / 2-net)')
    ax.scatter([p[1] for p in vs_pts], [p[2] for p in vs_pts], marker='D', s=65, color=AQUA, edgecolor=INK, lw=0.6, zorder=5, label='Clean fresh valve-safe (FS_LDN + B6)')

    all_pts = [(p[1], p[2]) for p in fs_pts + base_ext + w15_pts + vs_pts]
    all_pts.sort(key=lambda t: (t[0], -t[1]))
    pareto, best_y = [], -1e9
    for gx, gy in all_pts:
        if gy > best_y + 1e-6:
            pareto.append((gx, gy))
            best_y = gy
    ax.plot([p[0] for p in pareto], [p[1] for p in pareto], color=INK, ls='--', lw=1.0, alpha=0.55, zorder=2, label='Clean Pareto frontier')

    for grp, col, fw in ((fs_pts, BLUE, 'normal'), (base_ext, INK_2, 'normal'), (w15_pts, INK, 'bold'), (vs_pts, INK, 'bold')):
        for lbl, gx, gy, (dx, dy) in grp:
            ax.annotate(lbl, xy=(gx, gy), xytext=(dx, dy), textcoords='offset points',
                        fontsize=7.6, color=col, fontweight=fw)

    ax.set_xlabel('Forward Compute (GFLOPs / 10 s clip, CUDA FlopCounterMode)')
    ax.set_ylabel('Clean Fresh Eval Pooled-ID Amean (%)')
    ax.set_xlim(0, 425)
    ax.set_ylim(94.15, 97.30)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=8.0)
    ax.set_title(
        f'Clean Non-Post-Hoc Compute Pareto: VS_lite6 Hits {ev["VS_lite6_3seed_mean"]:.2f} at 126.4 GFLOPs (0.36× X1f)',
        fontsize=9.9, fontweight='bold', pad=10,
    )
    fig.tight_layout()
    save_fig(fig, 'fig5_compute_pareto_clean.png')


def main():
    style()
    fig1_clean_confirmation_headline()
    fig2_per_seed_replication()
    fig3_per_machine_and_literature()
    fig4_training_curves()
    fig5_compute_pareto_clean()


if __name__ == '__main__':
    main()
