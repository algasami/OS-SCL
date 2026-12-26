#!/usr/bin/env python3
"""Generate comprehensive Stage A+B figures for phase3/mfn-v2b.

Reads exclusively from committed scores/ files (local phase3/mfn-v2b/scores/
and cross-study synthesis/final/scores/ & phase3/wave15-fresh/scores/).
Run with base conda Python:
    /home/f74134118/anaconda3/bin/python phase3/mfn-v2b/make_plots.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
REPO_DIR = STUDY_DIR.parent.parent
SCORES_DIR = STUDY_DIR / 'scores'
PLOTS_DIR = STUDY_DIR / 'plots'
W15F_SCORES = STUDY_DIR.parent / 'wave15-fresh' / 'scores'
SYN_FINAL_SCORES = REPO_DIR / 'synthesis' / 'final' / 'scores'

# OS-SCL 3-slot visual standard (plot-study skill)
BG = '#fcfcfb'
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'

C_B0 = '#3a3a3a'       # achromatic baseline
C_B0_LIGHT = '#8a8983'
C_BLUE = '#2a78d6'     # Slot 1: M1_final / from-scratch frontier
C_ORANGE = '#eb6834'   # Slot 2: eval / external frontier
C_AQUA = '#1baf7a'     # Slot 3: M1_slowema (always direct-labeled in dark ink)

SEEDS = [2070, 2071, 2072]
MACHINES = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'figure.facecolor': BG,
    'axes.facecolor': BG,
    'savefig.facecolor': BG,
    'axes.edgecolor': '#bdbcb8',
    'axes.linewidth': 0.8,
    'axes.labelcolor': INK2,
    'xtick.color': INK2,
    'ytick.color': INK2,
    'text.color': INK,
    'grid.color': GRID,
    'grid.linewidth': 0.75,
    'legend.frameon': False,
})


def fmt_delta(v: float, digits: int = 2) -> str:
    sign = '+' if v > 0 else ('\u2212' if v < 0 else '')
    return f'{sign}{abs(v):.{digits}f}'


def style_ax(ax, grid_axis: str = 'y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle='-', zorder=0)
    ax.set_axisbelow(True)


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fig1_headline_dev_eval():
    dev_p = SCORES_DIR / 'dev_arms.csv'
    ev_p = SCORES_DIR / 'eval_arms.csv'
    ev_s = SCORES_DIR / 'eval_seeds.csv'
    dec_p = SCORES_DIR / 'decisions.json'
    if not all(p.exists() for p in (dev_p, ev_p, ev_s, dec_p)):
        print('skip fig1_headline_dev_eval (missing score files)')
        return

    dev_map = {(r['arm'], r['metric']): r for r in load_csv(dev_p)}
    ev_map = {(r['arm'], r['metric']): r for r in load_csv(ev_p)}
    ev_seeds = {(r['arm'], r['seed_run'], r['rule']): r for r in load_csv(ev_s)}
    dec = json.load(open(dec_p, encoding='utf-8'))

    # Data-backed assertions
    d1_val = float(ev_map[('M1_slowema', 'COMB_single')]['Amean'])
    b0_val = float(ev_map[('B0', 'COMB_single')]['Amean'])
    ens_val = float(ev_map[('M1_slowema', 'COMB_ens3')]['Amean'])
    assert dec['D1_single']['pass_'] is True and dec['D2_ensemble']['pass_'] is True
    assert d1_val - b0_val > 0.50 and ens_val > 96.40

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={'width_ratios': [1.45, 1.0]})

    # --- Panel A: Eval pooled Amean across from-scratch rules (with dev diamonds) ---
    metrics = ['R0', 'C1T', 'COMB_single', 'FS_LDN3', 'COMB_ens3']
    mlabs = ['R0\n(single)', 'C1\u1d40\n(single)', 'COMB_single*\n(1 net)', 'FS_LDN3\n(3 nets)', 'COMB_ens3\n(3 nets)']
    arms = [
        ('B0', 'B0 (incumbent)', C_B0),
        ('M1_final', 'M1_final (\u03b1=0.9995)', C_BLUE),
        ('M1_slowema', 'M1_slowema (\u03b1=0.9999, pick)', C_AQUA),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    offs = [-w, 0.0, w]

    for (arm, lbl, col), off in zip(arms, offs):
        ev_vals = [float(ev_map[(arm, m)]['Amean']) for m in metrics]
        dv_vals = [float(dev_map[(arm, m)]['Amean']) for m in metrics]
        bars = ax1.bar(x + off, ev_vals, width=w * 0.9, color=col,
                       alpha=0.88 if arm != 'B0' else 0.76, label=lbl, zorder=3)
        ax1.scatter(x + off, dv_vals, s=24, facecolors=BG, edgecolors=INK,
                    marker='D', linewidths=0.85, zorder=5,
                    label='Dev Amean (hollow \u25c7)' if arm == 'B0' else None)
        for idx, (b, v) in enumerate(zip(bars, ev_vals)):
            if metrics[idx] in ('COMB_single', 'FS_LDN3', 'COMB_ens3') and arm in ('B0', 'M1_slowema'):
                ax1.text(b.get_x() + b.get_width() / 2, max(v, dv_vals[idx]) + 0.09,
                         f'{v:.2f}', ha='center', va='bottom', fontsize=7.4, color=INK,
                         fontweight='bold' if arm == 'M1_slowema' else 'normal',
                         bbox=dict(fc=BG, ec='none', pad=0.5))

    ax1.axhline(96.2, color=MUTED, linestyle='--', lw=1.0, zorder=2)
    ax1.text(0.02, 96.26, 'Published AdaBEAM (BEATs, 96.2 per-ID)', fontsize=7.5, color=INK2, style='italic')

    ax1.set_xticks(x)
    ax1.set_xticklabels(mlabs, fontsize=8.4)
    ax1.set_ylim(92.8, 97.0)
    ax1.set_ylabel('Amean (%) — bars = eval, \u25c7 = dev')
    ax1.set_title('A. From-scratch track: M1_slowema beats B0 everywhere', fontsize=10, fontweight='bold', loc='left', pad=8)
    style_ax(ax1, 'y')
    ax1.legend(loc='upper left', ncol=2, fontsize=7.8, columnspacing=1.0)

    # --- Panel B: Paired seed-by-seed eval COMB_single ---
    sx = np.arange(len(SEEDS))
    seed_offs = {'B0': -0.20, 'M1_final': 0.0, 'M1_slowema': 0.20}
    prefs = {'B0': 'w15f_nogain', 'M1_final': 'mfnv2b_m1f', 'M1_slowema': 'mfnv2b_m1s'}
    markers = {'B0': 'o', 'M1_final': 's', 'M1_slowema': 'D'}

    for arm, lbl, col in arms:
        ys = [float(ev_seeds[(arm, f'SCLTFSTgramMFN_{prefs[arm]}_s{s}', 'COMB_single')]['Amean']) for s in SEEDS]
        xs = sx + seed_offs[arm]
        ax2.scatter(xs, ys, s=64, color=col, marker=markers[arm], edgecolor=INK, linewidth=0.5, zorder=4, label=lbl)
        if arm == 'M1_slowema':
            for xi, yi, s in zip(xs, ys, SEEDS):
                b0_s = float(ev_seeds[('B0', f'SCLTFSTgramMFN_w15f_nogain_s{s}', 'COMB_single')]['Amean'])
                ax2.text(xi, yi + 0.06, f'{yi:.2f}\n({fmt_delta(yi - b0_s)})',
                         ha='center', va='bottom', fontsize=7.4, color=INK, fontweight='bold')
        elif arm == 'B0':
            for xi, yi in zip(xs, ys):
                ax2.text(xi, yi - 0.07, f'{yi:.2f}', ha='center', va='top', fontsize=7.2, color=INK2)

    ci = dec['D1_single']['ci_Amean']
    ci_pid = dec['D1_single']['ci_Amean_perID']
    box = (f'D1 PASS (3/3 seeds positive)\n'
           f'Eval pooled \u0394: {fmt_delta(ci[0])} [{fmt_delta(ci[1])}, {fmt_delta(ci[2])}]\n'
           f'Eval per-ID \u0394: {fmt_delta(ci_pid[0])} [{fmt_delta(ci_pid[1])}, {fmt_delta(ci_pid[2])}]')
    ax2.text(0.03, 0.96, box, transform=ax2.transAxes, va='top', ha='left', fontsize=7.7, color=INK,
             bbox=dict(boxstyle='round,pad=0.32', fc='#edf8f3', ec=C_AQUA, lw=0.9))

    ax2.axhline(b0_val, color=C_B0_LIGHT, linestyle=':', lw=0.9, zorder=2)
    ax2.axhline(d1_val, color=C_AQUA, linestyle='--', lw=0.9, zorder=2)
    ax2.set_xticks(sx)
    ax2.set_xticklabels([f'seed {s}' for s in SEEDS], fontsize=8.8)
    ax2.set_xlim(-0.48, 2.48)
    ax2.set_ylim(94.95, 96.62)
    ax2.set_ylabel('Eval pooled COMB_single Amean (%)')
    ax2.set_title('B. Paired eval COMB_single (3/3 seeds positive)', fontsize=10, fontweight='bold', loc='left', pad=8)
    style_ax(ax2, 'y')

    fig.suptitle(
        f'D1 & D2 PASS: M1_slowema lifts single net to {d1_val:.2f} ({fmt_delta(d1_val - b0_val)}) & 3-net COMB_ens3 to {ens_val:.2f} eval',
        fontsize=11.0, fontweight='bold', y=1.02, color=INK
    )
    fig.text(0.5, -0.02,
             '*Primary from-scratch metric (clean non-post-hoc seeds 2070\u201372; 2,000-draw paired clip bootstrap). 3-net COMB_ens3 (96.37 per-ID) exceeds AdaBEAM with zero pretraining.',
             ha='center', fontsize=7.9, color=INK2)
    fig.tight_layout()
    out = PLOTS_DIR / 'fig1_headline_dev_eval.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def fig2_per_machine_and_training():
    boot_p = SCORES_DIR / 'bootstrap.json'
    dev_p = SCORES_DIR / 'dev_arms.csv'
    if not (boot_p.exists() and dev_p.exists()):
        print('skip fig2_per_machine_and_training (missing bootstrap.json or dev_arms.csv)')
        return

    boot = json.load(open(boot_p, encoding='utf-8'))['pairs']
    b0_dev_r0 = float([r['Amean'] for r in load_csv(dev_p) if r['arm'] == 'B0' and r['metric'] == 'R0'][0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={'width_ratios': [1.25, 1.05]})

    # --- Panel A: Eval per-machine deltas with 95% bootstrap CIs ---
    y = np.arange(len(MACHINES))
    h = 0.26
    series = [
        ('M1_final_COMB_single-B0_COMB_single', 'M1_final COMB_single', C_BLUE, -h, 0.85),
        ('M1_slowema_COMB_single-B0_COMB_single', 'M1_slowema COMB_single', C_AQUA, 0.0, 0.90),
        ('M1_slowema_COMB_ens3-B0_COMB_ens3', 'M1_slowema COMB_ens3', C_ORANGE, h, 0.85),
    ]
    for key, lbl, col, off, alp in series:
        pm = boot[key]['per_machine']
        pts = [pm[m][0] for m in MACHINES]
        lo = [pm[m][0] - pm[m][1] for m in MACHINES]
        hi = [pm[m][2] - pm[m][0] for m in MACHINES]
        ax1.barh(y + off, pts, height=h * 0.88, color=col, alpha=alp, label=lbl, zorder=3)
        ax1.errorbar(pts, y + off, xerr=[lo, hi], fmt='none', ecolor=INK, elinewidth=0.9, capsize=2.2, zorder=4)
        if 'M1_slowema_COMB_single' in key:
            for i, (pt, hi_v, lo_v) in enumerate(zip(pts, hi, lo)):
                if pt >= 0:
                    ax1.text(pt + hi_v + 0.08, i + off, fmt_delta(pt), ha='left', va='center',
                             fontsize=7.5, color=INK, fontweight='bold')
                else:
                    ax1.text(pt - lo_v - 0.08, i + off, fmt_delta(pt), ha='right', va='center',
                             fontsize=7.5, color=INK, fontweight='bold')

    ax1.axvline(0.0, color=INK, lw=0.9, zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(MACHINES, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-1.45, 4.35)
    ax1.set_xlabel('Eval pooled Amean \u0394 vs B0 (pts, 95% paired clip bootstrap CI)')
    ax1.set_title('A. Eval per-machine \u0394: ToyConveyor +2.39, zero pump drop', fontsize=9.8, fontweight='bold', loc='left', pad=8)
    style_ax(ax1, 'x')
    ax1.legend(loc='lower right', fontsize=7.8)

    # --- Panel B: 300-epoch probe.csv dev R0 trajectory (M1_slowema vs M1_final) ---
    for pref, lbl, col in [('m1f', 'M1_final (\u03b1=0.9995, 3-seed mean)', C_BLUE),
                           ('m1s', 'M1_slowema (\u03b1=0.9999, 3-seed mean)', C_AQUA)]:
        mat = []
        eps = None
        for s in SEEDS:
            pp = SCORES_DIR / f'SCLTFSTgramMFN_mfnv2b_{pref}_s{s}' / 'probe.csv'
            if not pp.exists():
                continue
            rows = load_csv(pp)
            eps = np.array([int(r['epoch']) for r in rows])
            ams = np.array([(float(r['AUC']) + float(r['pAUC'])) * 50.0 for r in rows])
            mat.append(ams)
            ax2.plot(eps, ams, color=col, lw=0.9, alpha=0.28, zorder=2)
        if mat and eps is not None:
            mean_am = np.mean(mat, axis=0)
            ax2.plot(eps, mean_am, color=col, lw=2.2, label=lbl, zorder=4)
            ax2.scatter([eps[-1]], [mean_am[-1]], color=col, edgecolor=INK, s=75, marker='*', zorder=6)
            dy = 0.24 if pref == 'm1s' else -0.56
            ax2.text(eps[-1] - 4, mean_am[-1] + dy, f'ep299: {mean_am[-1]:.2f}',
                     ha='right', va='center', fontsize=7.8, color=INK, fontweight='bold',
                     bbox=dict(fc=BG, ec='none', pad=0.5))

    ax2.axhline(b0_dev_r0, color=C_B0, linestyle='--', lw=1.1, label=f'B0 final dev R0 ({b0_dev_r0:.2f})', zorder=3)
    ax2.axvspan(60, 78, color='#f7ece7', alpha=0.7, zorder=1)
    ax2.text(69, 86.2, 'Old ep 64\u201374\ntrap bypassed', ha='center', va='bottom',
             fontsize=7.3, color='#9a3b14', style='italic')

    ax2.set_xlim(0, 310)
    ax2.set_ylim(85.8, 94.9)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Dev R0 Amean (%) from probe.csv')
    ax2.set_title('B. --save_final 1 captures full 300-ep gain (M1_slowema leads)', fontsize=9.8, fontweight='bold', loc='left', pad=8)
    style_ax(ax2, 'y')
    ax2.legend(loc='lower right', fontsize=7.6)

    tc_d = boot['M1_slowema_COMB_single-B0_COMB_single']['per_machine']['ToyConveyor'][0]
    vlv_d = boot['M1_slowema_COMB_ens3-B0_COMB_ens3']['per_machine']['valve'][0]
    fig.suptitle(
        f'Mechanism: M1_slowema lifts eval ToyConveyor ({fmt_delta(tc_d)}), ToyCar (+0.58), valve ({fmt_delta(vlv_d)} ens) & pump (+0.23)',
        fontsize=10.8, fontweight='bold', y=1.02, color=INK
    )
    fig.tight_layout()
    out = PLOTS_DIR / 'fig2_per_machine_and_training.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def fig3_cross_study_frontier():
    ev_p = SCORES_DIR / 'eval_arms.csv'
    w15f_p = W15F_SCORES / 'systems.csv'
    if not ev_p.exists():
        print('skip fig3_cross_study_frontier (missing eval_arms.csv)')
        return

    ev_map = {(r['arm'], r['metric']): float(r['Amean']) for r in load_csv(ev_p)}
    w15f_map = {r['system']: float(r['Amean']) for r in load_csv(w15f_p) if r['dataset'] == 'eval'} if w15f_p.exists() else {}
    syn_map = {}
    if (SYN_FINAL_SCORES / 'summary.csv').exists():
        for r in load_csv(SYN_FINAL_SCORES / 'summary.csv'):
            if r.get('dataset') == 'eval' and 'system' in r and 'Amean' in r:
                syn_map[r['system']] = float(r['Amean'])

    # Points: (label, flops, eval_amean, track, highlight, xy_offset, ha)
    # Exact FLOPs from phase3/beats-router/scores/cost.json: 1 FS = 4.503 (3 TTA = 13.51), 1 BEATs = 99.00
    pts = [
        ('B0 C1\u1d40 (1 net)', 13.51, ev_map[('B0', 'C1T')], 'fs', False, (8, -6), 'left'),
        ('B0 COMB_single (1 net)', 13.51, ev_map[('B0', 'COMB_single')], 'fs', False, (8, -4), 'left'),
        ('M1_slowema COMB_single\n(1 net, 1.38M)', 13.51, ev_map[('M1_slowema', 'COMB_single')], 'fs', True, (10, -8), 'left'),
        ('M1_slowema FS_LDN3\n(3 nets, shift-0)', 13.51, ev_map[('M1_slowema', 'FS_LDN3')], 'fs', True, (10, 12), 'left'),
        ('B0 COMB_ens3 (3 nets)', 40.53, ev_map[('B0', 'COMB_ens3')], 'fs', False, (8, -11), 'left'),
        ('M1_slowema COMB_ens3\n(3 nets, 4.15M)', 40.53, ev_map[('M1_slowema', 'COMB_ens3')], 'fs', True, (-8, 12), 'right'),
        ('B0 W15_2net (2 nets)', 112.51, ev_map[('B0', 'EXT_W15_2net')], 'ext', False, (8, -8), 'left'),
        ('M1_slowema W15_2net\n(1 FS + 1 BEATs)', 112.51, ev_map[('M1_slowema', 'EXT_W15_2net')], 'ext', True, (-10, -3), 'right'),
        ('M1_slowema VS_lite3\n(3 FS + 1 BEATs)', 112.51, ev_map[('M1_slowema', 'EXT_VS_lite3')], 'ext', True, (-10, 11), 'right'),
        ('B0 VS_full3 (6 nets)', 310.51, ev_map[('B0', 'EXT_VS_full3')], 'ext', False, (0, -14), 'center'),
        ('M1_slowema VS_full3\n(3 FS + 3 BEATs)', 310.51, ev_map[('M1_slowema', 'EXT_VS_full3')], 'ext', True, (-10, 11), 'right'),
    ]
    if 'COMB_ens6_fresh' in w15f_map:
        pts.append(('W15-fresh COMB_ens6 (6 nets)', 82.04, w15f_map['COMB_ens6_fresh'], 'fs', False, (8, -10), 'left'))
    if 'X1f' in syn_map:
        pts.append(('Phase-2 X1f (15 nets)', 351.72, syn_map['X1f'], 'ext', False, (-8, -11), 'right'))

    fig, ax = plt.subplots(figsize=(10.8, 5.2))

    # Draw Pareto connecting arrows from B0 -> M1_slowema
    for m_fs, fl in [('COMB_single', 13.51), ('COMB_ens3', 40.53)]:
        ax.annotate('', xy=(fl, ev_map[('M1_slowema', m_fs)]), xytext=(fl, ev_map[('B0', m_fs)]),
                    arrowprops=dict(arrowstyle='->', color=C_AQUA, lw=1.6, shrinkA=5, shrinkB=5), zorder=3)
    for m_ex, fl in [('EXT_W15_2net', 112.51), ('EXT_VS_full3', 310.51)]:
        ax.annotate('', xy=(fl, ev_map[('M1_slowema', m_ex)]), xytext=(fl, ev_map[('B0', m_ex)]),
                    arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.6, shrinkA=5, shrinkB=5), zorder=3)

    # Track legend proxies
    ax.scatter([], [], s=48, color=C_B0_LIGHT, marker='o', label='Incumbent B0 / prior wave (clean)')
    ax.scatter([], [], s=80, color=C_AQUA, edgecolor=INK, marker='D', label='Wave 2 M1_slowema — FROM SCRATCH (0 pretraining)')
    ax.scatter([], [], s=80, color=C_ORANGE, edgecolor=INK, marker='s', label='Wave 2 M1_slowema — WITH EXTERNAL PRETRAINING (desc.)')

    for lbl, fl, val, trk, hi, (dx, dy), ha in pts:
        if not hi:
            ax.scatter([fl], [val], s=42, color=C_B0_LIGHT if trk == 'fs' else '#a89f9a',
                       marker='o' if trk == 'fs' else '^', edgecolor=BG, lw=0.6, zorder=4)
            ax.annotate(f'{lbl} ({val:.2f})', xy=(fl, val), xytext=(dx, dy), textcoords='offset points',
                        fontsize=7.3, color=INK2, ha=ha, va='center')
        else:
            col = C_AQUA if trk == 'fs' else C_ORANGE
            mk = 'D' if trk == 'fs' else 's'
            ax.scatter([fl], [val], s=84, color=col, marker=mk, edgecolor=INK, lw=0.8, zorder=5)
            ax.annotate(f'{lbl}: {val:.2f}', xy=(fl, val), xytext=(dx, dy), textcoords='offset points',
                        fontsize=7.8, color=INK, fontweight='bold', ha=ha, va='center')

    ax.axhline(96.2, color=MUTED, linestyle='--', lw=0.9, zorder=1)
    ax.text(450, 96.24, 'Published AdaBEAM (BEATs, 96.2 per-ID)', fontsize=7.5, color=INK2, style='italic', ha='right')
    ax.axhline(97.0, color='#d8c8be', linestyle=':', lw=0.9, zorder=1)
    ax.text(10.5, 97.04, '97.0 eval milestone', fontsize=7.4, color='#8c4a27', style='italic')

    ax.set_xscale('log')
    ax.set_xlim(9.5, 470)
    ax.set_xticks([10, 13.5, 40.5, 100, 112.5, 310.5])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    ax.set_ylim(94.15, 97.45)
    ax.set_xlabel('Forward compute (GFLOPs / 10 s clip, log scale)')
    ax.set_ylabel('Clean Eval pooled Amean (%)')
    ax.set_title(
        f'Wave-2 Pareto jump: 3-net from-scratch hits {ev_map[("M1_slowema", "COMB_ens3")]:.2f} (40.5 GFLOPs); +BEATs breaks 97.0 ({ev_map[("M1_slowema", "EXT_VS_lite3")]:.2f} / {ev_map[("M1_slowema", "EXT_VS_full3")]:.2f})',
        fontsize=10.3, fontweight='bold', loc='left', pad=10, color=INK
    )
    style_ax(ax, 'both')
    ax.legend(loc='lower right', fontsize=8.0)

    fig.tight_layout()
    out = PLOTS_DIR / 'fig3_cross_study_frontier.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig1_headline_dev_eval()
    fig2_per_machine_and_training()
    fig3_cross_study_frontier()


if __name__ == '__main__':
    main()
