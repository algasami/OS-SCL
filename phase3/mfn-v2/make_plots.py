#!/usr/bin/env python3
"""Generate comprehensive Stage A (dev-only) figures for phase3/mfn-v2.

Reads exclusively from committed scores/ files (local phase3/mfn-v2/scores/
and cross-study phase3/wave15-fresh/scores/). Run with base conda Python:
    /home/f74134118/anaconda3/bin/python phase3/mfn-v2/make_plots.py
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
SCORES_DIR = STUDY_DIR / 'scores'
PLOTS_DIR = STUDY_DIR / 'plots'
W15F_SCORES = STUDY_DIR.parent / 'wave15-fresh' / 'scores'

# OS-SCL 3-slot visual standard (plot-study skill)
BG = '#fcfcfb'
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'

C_B0 = '#3a3a3a'       # achromatic incumbent baseline
C_B0_LIGHT = '#8a8983'
C_M1 = '#2a78d6'       # Slot 1: Blue (M1_bugfix)
C_M2 = '#eb6834'       # Slot 2: Orange (M2_bugfix_aug)
C_M3 = '#1baf7a'       # Slot 3: Aqua (M3_bugfix_sub16 — direct labels in dark ink)

ARM_STYLE = {
    'B0':              dict(label='B0 (incumbent)', color=C_B0, marker='o'),
    'M1_bugfix':       dict(label='M1 (bugfix)',    color=C_M1, marker='s'),
    'M2_bugfix_aug':   dict(label='M2 (+aug_v2)',   color=C_M2, marker='^'),
    'M3_bugfix_sub16': dict(label='M3 (+sub16/BN)', color=C_M3, marker='D'),
}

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
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def get_saved_epoch(run_dir: Path) -> tuple[int, float]:
    """Return (last_saved_epoch, min_valid_loss) from curve.csv."""
    curve_path = run_dir / 'curve.csv'
    if not curve_path.exists():
        return -1, float('nan')
    rows = load_csv(curve_path)
    if not rows:
        return -1, float('nan')
    return int(rows[-1]['epoch']), float(rows[-1]['valid_loss'])


def fig1_dev_arm_comparison():
    arms_p = SCORES_DIR / 'dev_arms.csv'
    seeds_p = SCORES_DIR / 'dev_seeds.csv'
    if not (arms_p.exists() and seeds_p.exists()):
        print('skip fig1_dev_arm_comparison (missing dev_arms.csv or dev_seeds.csv)')
        return

    arms_rows = load_csv(arms_p)
    seeds_rows = load_csv(seeds_p)

    arms_map = {(r['arm'], r['metric']): r for r in arms_rows}
    seeds_map = {(r['arm'], r['seed_run'], r['rule']): r for r in seeds_rows}

    # Verify key data-backed claims
    b0_comb = float(arms_map[('B0', 'COMB_single')]['Amean'])
    m1_s2072_comb = float(seeds_map[('M1_bugfix', 'SCLTFSTgramMFN_mfnv2_m1_s2072', 'COMB_single')]['Amean'])
    b0_s2072_comb = float(seeds_map[('B0', 'SCLTFSTgramMFN_w15f_nogain_s2072', 'COMB_single')]['Amean'])
    assert m1_s2072_comb - b0_s2072_comb > 0.45, 'Expected M1_s2072 to beat B0_s2072 by > +0.45'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={'width_ratios': [1.35, 1.0]})

    # --- Panel A: From-scratch metrics across arms ---
    metrics = ['R0', 'C1T', 'C1T_ldn', 'COMB_single', 'FS_LDN3', 'COMB_ens3']
    mlabs = ['R0\n(single)', 'C1\u1d40\n(single)', 'C1\u1d40+LDN\n(single)',
             'COMB\nsingle*', 'FS_LDN3\n(3-net)', 'COMB_ens3\n(3-net)']
    arm_order = ['B0', 'M1_bugfix', 'M2_bugfix_aug', 'M3_bugfix_sub16']

    x = np.arange(len(metrics))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for arm, off in zip(arm_order, offsets):
        st = ARM_STYLE[arm]
        vals = [float(arms_map[(arm, m)]['Amean']) for m in metrics]
        bars = ax1.bar(x + off, vals, width=w * 0.92, color=st['color'],
                       alpha=0.88 if arm != 'B0' else 0.78, label=st['label'], zorder=3)
        for idx, (b, v) in enumerate(zip(bars, vals)):
            if m_flag := (metrics[idx] in ('COMB_single', 'COMB_ens3', 'C1T_ldn') and arm in ('B0', 'M3_bugfix_sub16')):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f'{v:.2f}',
                         ha='center', va='bottom', fontsize=6.8, color=INK, fontweight='bold' if metrics[idx] == 'COMB_single' else 'normal')

    ax1.set_xticks(x)
    ax1.set_xticklabels(mlabs, fontsize=8.5)
    ax1.set_ylim(89.2, 97.1)
    ax1.set_ylabel('Dev pooled Amean (%)')
    ax1.set_title('A. Saved-checkpoint dev means (Stage A stop = true)', fontsize=10, fontweight='bold', loc='left', pad=8)
    style_ax(ax1, 'y')
    ax1.legend(loc='upper left', ncol=2, fontsize=8, columnspacing=1.0, handlelength=1.4)

    # --- Panel B: Seed-by-seed COMB_single annotated with saved epoch ---
    sx = np.arange(len(SEEDS))
    seed_offsets = {'B0': -0.24, 'M1_bugfix': -0.08, 'M2_bugfix_aug': 0.08, 'M3_bugfix_sub16': 0.24}
    prefix_map = {
        'B0': ('w15f_nogain', W15F_SCORES),
        'M1_bugfix': ('mfnv2_m1', SCORES_DIR),
        'M2_bugfix_aug': ('mfnv2_m2', SCORES_DIR),
        'M3_bugfix_sub16': ('mfnv2_m3', SCORES_DIR),
    }

    for arm in arm_order:
        st = ARM_STYLE[arm]
        pref, sdir = prefix_map[arm]
        ys = []
        eps = []
        for s in SEEDS:
            run = f'SCLTFSTgramMFN_{pref}_s{s}'
            ys.append(float(seeds_map[(arm, run, 'COMB_single')]['Amean']))
            ep, _ = get_saved_epoch(sdir / run)
            eps.append(ep)
        xs = sx + seed_offsets[arm]
        ax2.scatter(xs, ys, s=54, color=st['color'], marker=st['marker'],
                    edgecolor=BG, linewidth=0.6, zorder=4, label=st['label'])
        for xi, yi, ep in zip(xs, ys, eps):
            if arm == 'M1_bugfix':
                if ep > 150:
                    ax2.text(xi + 0.08, yi + 0.02, f'ep{ep}\n({yi:.2f})', ha='left', va='center',
                             fontsize=7.3, color=INK, fontweight='bold')
                else:
                    ax2.text(xi, yi - 0.10, f'ep{ep}', ha='center', va='top', fontsize=7.2, color=INK)
            elif arm == 'M2_bugfix_aug' and ep > 0:
                ax2.text(xi + 0.05, yi - 0.02, f'ep{ep}', ha='left', va='top', fontsize=6.8, color=INK2)
            elif arm == 'M3_bugfix_sub16' and ep > 0:
                ax2.text(xi + 0.04, yi + 0.07, f'ep{ep}', ha='left', va='bottom', fontsize=6.8, color=INK2)

    # Highlight M1_s2072 breakthrough cleanly to the left
    ax2.annotate(f'Only late-saved M1\n{fmt_delta(m1_s2072_comb - b0_s2072_comb)} vs B0_s2072',
                 xy=(2 + seed_offsets['M1_bugfix'] - 0.04, m1_s2072_comb),
                 xytext=(0.15, 96.18),
                 arrowprops=dict(arrowstyle='->', color=C_M1, lw=1.1, connectionstyle='arc3,rad=-0.10'),
                 fontsize=7.8, fontweight='bold', color=INK,
                 bbox=dict(boxstyle='round,pad=0.3', fc='#eef4fc', ec=C_M1, lw=0.8))

    # Shaded early-save trap region with non-overlapping label at top-left
    ax2.axhspan(93.10, 94.60, color='#f7ece7', alpha=0.55, zorder=1)
    ax2.text(-0.42, 94.46, 'Early-save trap (ep 64\u201374 checkpoints)', fontsize=7.5, color='#9a3b14', style='italic', va='top')

    ax2.axhline(b0_comb, color=C_B0_LIGHT, linestyle='--', linewidth=0.9, zorder=2)
    ax2.text(-0.42, b0_comb + 0.05, f'B0 mean {b0_comb:.2f}', ha='left', va='bottom', fontsize=7.3, color=INK2)

    ax2.set_xticks(sx)
    ax2.set_xticklabels([f'seed {s}' for s in SEEDS], fontsize=8.8)
    ax2.set_xlim(-0.48, 2.55)
    ax2.set_ylim(93.10, 96.65)
    ax2.set_ylabel('Dev pooled COMB_single Amean (%)')
    ax2.set_title('B. Per-seed COMB_single & saved epoch', fontsize=10, fontweight='bold', loc='left', pad=8)
    style_ax(ax2, 'y')

    fig.suptitle(
        f'Stage A stops on saved checkpoints (B0 {b0_comb:.2f} best), but late-saved M1_s2072 hits {m1_s2072_comb:.2f} ({fmt_delta(m1_s2072_comb - b0_s2072_comb)})',
        fontsize=11.2, fontweight='bold', y=1.02, color=INK
    )
    fig.text(0.5, -0.02,
             '*Primary selection metric (dev only; eval not scored). M3 beats B0 on C1\u1d40+LDN (+0.11 pooled / +0.19 per-ID) and COMB_single per-ID (+0.03).',
             ha='center', fontsize=8.0, color=INK2)
    fig.tight_layout()
    out = PLOTS_DIR / 'fig1_dev_arm_comparison.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def fig2_early_save_trap():
    # Check required probe.csv files
    arms = [
        ('M1_bugfix', 'm1', C_M1, 'M1 (--ema_fix --mixup_wavmel)'),
        ('M2_bugfix_aug', 'm2', C_M2, 'M2 (+ --aug_v2)'),
        ('M3_bugfix_sub16', 'm3', C_M3, 'M3 (+ --arc_sub 16 --ht wide)'),
    ]
    for _, pref, _, _ in arms:
        for s in SEEDS:
            if not (SCORES_DIR / f'SCLTFSTgramMFN_mfnv2_{pref}_s{s}' / 'probe.csv').exists():
                print(f'skip fig2_early_save_trap (missing probe.csv for {pref}_s{s})')
                return

    # Load B0 R0 reference from dev_arms.csv and B0 curve.csv if available
    arms_rows = load_csv(SCORES_DIR / 'dev_arms.csv')
    b0_r0 = float([r['Amean'] for r in arms_rows if r['arm'] == 'B0' and r['metric'] == 'R0'][0])

    b0_curves = []
    for s in SEEDS:
        cp = W15F_SCORES / f'SCLTFSTgramMFN_w15f_nogain_s{s}' / 'curve.csv'
        if cp.exists():
            rows = load_csv(cp)
            b0_curves.append(([int(r['epoch']) for r in rows], [float(r['valid_loss']) for r in rows]))

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.4), sharex=True)
    seed_ls = {2070: '-', 2071: '--', 2072: ':'}
    seed_alpha = {2070: 0.95, 2071: 0.80, 2072: 0.95}

    m1_end_r0 = []
    m1_saved_r0 = []

    for col, (arm, pref, color, title) in enumerate(arms):
        ax_vl = axes[0, col]
        ax_r0 = axes[1, col]

        # Plot B0 valid_loss trajectories faintly for contrast
        for idx_b, (b_ep, b_vl) in enumerate(b0_curves):
            ax_vl.plot(b_ep, b_vl, color=C_B0_LIGHT, lw=1.0, alpha=0.45,
                       label='B0 (saved ep 294\u2013299)' if idx_b == 0 else None, zorder=1)

        ax_r0.axhline(b0_r0, color=C_B0, linestyle='--', lw=1.1, alpha=0.85,
                      label=f'B0 final R0 ({b0_r0:.2f})', zorder=2)

        end_vals = []
        sv_vals = []
        for s in SEEDS:
            rdir = SCORES_DIR / f'SCLTFSTgramMFN_mfnv2_{pref}_s{s}'
            prows = load_csv(rdir / 'probe.csv')
            sv_ep, sv_vl = get_saved_epoch(rdir)

            eps = np.array([int(r['epoch']) for r in prows])
            vls = np.array([float(r['valid_loss']) for r in prows])
            ams = np.array([(float(r['AUC']) + float(r['pAUC'])) * 50.0 for r in prows])

            # Nearest probe point to saved_ep
            idx_sv = int(np.argmin(np.abs(eps - sv_ep)))
            sv_am = ams[idx_sv]
            end_am = ams[-1]
            end_vals.append(end_am)
            sv_vals.append(sv_am)

            if arm == 'M1_bugfix':
                m1_end_r0.append(end_am)
                m1_saved_r0.append(sv_am)

            ax_vl.plot(eps, vls, color=color, linestyle=seed_ls[s], lw=1.5,
                       alpha=seed_alpha[s], label=f's{s} (saved ep{sv_ep})', zorder=3)
            ax_vl.scatter([sv_ep], [sv_vl], color=color, edgecolor=INK, s=58, marker='*', zorder=5)
            ax_vl.axvline(sv_ep, color=color, linestyle=':', lw=0.75, alpha=0.45, zorder=2)

            ax_r0.plot(eps, ams, color=color, linestyle=seed_ls[s], lw=1.5,
                       alpha=seed_alpha[s], zorder=3)
            ax_r0.scatter([eps[idx_sv]], [sv_am], color=color, edgecolor=INK, s=62, marker='*', zorder=5)
            ax_r0.scatter([eps[-1]], [end_am], facecolors=BG, edgecolors=color, s=36, lw=1.4, zorder=5)
            ax_r0.axvline(sv_ep, color=color, linestyle=':', lw=0.75, alpha=0.45, zorder=2)

        mean_sv = float(np.mean(sv_vals))
        mean_end = float(np.mean(end_vals))
        lost = mean_end - mean_sv

        ax_vl.set_title(title, fontsize=9.8, fontweight='bold', color=INK, loc='left', pad=6)
        ax_vl.set_ylim(0.24, 0.72)
        style_ax(ax_vl, 'y')
        ax_vl.legend(loc='upper right', fontsize=7.3)

        ax_r0.set_ylim(84.5, 95.3)
        ax_r0.set_xlabel('Epoch')
        style_ax(ax_r0, 'y')
        if col == 0:
            ax_r0.legend(loc='lower right', fontsize=7.6)

        # Callout box summarizing saved vs ep299
        box_txt = f'Saved R0: {mean_sv:.2f}\nEp 299 R0: {mean_end:.2f}\nGap: {fmt_delta(lost)}'
        ax_r0.text(0.03, 0.06, box_txt, transform=ax_r0.transAxes, fontsize=7.8,
                   color=INK, fontweight='bold' if col == 0 else 'normal',
                   bbox=dict(boxstyle='round,pad=0.3', fc=BG, ec='#c8c7c2', lw=0.8))

        if col == 0:
            ax_vl.set_ylabel('Validation loss (EMA net)')
            ax_r0.set_ylabel('Dev R0 Amean (%) from probe.csv')
            ax_vl.annotate('LR-peak val_loss\nbump (ep 80\u2013100)',
                           xy=(99, 0.458), xytext=(72, 0.565),
                           arrowprops=dict(arrowstyle='->', color=INK2, lw=0.9),
                           fontsize=7.3, color=INK2,
                           bbox=dict(boxstyle='round,pad=0.22', fc=BG, ec='#d6d5d0', lw=0.6))

    m1_end_mean = float(np.mean(m1_end_r0))
    m1_sv_mean = float(np.mean(m1_saved_r0))
    assert m1_end_mean > b0_r0 + 0.30, 'Expected M1 ep299 R0 to beat B0 R0'

    fig.suptitle(
        f'Early-save trap: min_val_loss locks M1 at ep 64\u201374 ({m1_sv_mean:.2f}), throwing away ep-299 R0 = {m1_end_mean:.2f} ({fmt_delta(m1_end_mean - b0_r0)} vs B0)',
        fontsize=11.0, fontweight='bold', y=1.01, color=INK
    )
    fig.text(0.5, -0.015,
             'Stars (\u2605) mark the saved model.pth epoch (argmin valid_loss); open circles (\u25cb) mark epoch 299. Legacy B0 falls monotonically to ep 294\u2013299.',
             ha='center', fontsize=8.0, color=INK2)
    fig.tight_layout()
    out = PLOTS_DIR / 'fig2_early_save_trap.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def fig3_per_machine_and_downstream():
    mach_p = SCORES_DIR / 'dev_machines.csv'
    arms_p = SCORES_DIR / 'dev_arms.csv'
    if not (mach_p.exists() and arms_p.exists()):
        print('skip fig3_per_machine_and_downstream (missing dev_machines.csv or dev_arms.csv)')
        return

    mach_rows = load_csv(mach_p)
    arms_rows = load_csv(arms_p)

    mach_map = {(r['arm'], r['metric'], r['machine']): float(r['Amean']) for r in mach_rows}
    arms_map = {(r['arm'], r['metric']): r for r in arms_rows}

    # Compute M1 ep-299 per-machine R0 from probe.csv
    m1_e299_mach = {}
    for m in MACHINES:
        vals = []
        for s in SEEDS:
            pp = SCORES_DIR / f'SCLTFSTgramMFN_mfnv2_m1_s{s}' / 'probe.csv'
            if pp.exists():
                last = load_csv(pp)[-1]
                vals.append((float(last[f'{m}_AUC']) + float(last[f'{m}_pAUC'])) * 50.0)
        m1_e299_mach[m] = float(np.mean(vals)) if vals else float('nan')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={'width_ratios': [1.45, 1.0]})

    # --- Panel A: Per-machine delta vs B0 ---
    y = np.arange(len(MACHINES))
    h = 0.25

    d_m1_e299 = [m1_e299_mach[m] - mach_map[('B0', 'R0', m)] for m in MACHINES]
    d_m3_comb = [mach_map[('M3_bugfix_sub16', 'COMB_single', m)] - mach_map[('B0', 'COMB_single', m)] for m in MACHINES]
    d_m3_ens3 = [mach_map[('M3_bugfix_sub16', 'COMB_ens3', m)] - mach_map[('B0', 'COMB_ens3', m)] for m in MACHINES]

    ax1.barh(y - h, d_m1_e299, height=h * 0.9, color=C_M1, alpha=0.88, label='M1 @ ep 299 vs B0 (R0 probe)', zorder=3)
    ax1.barh(y,     d_m3_comb, height=h * 0.9, color=C_M3, alpha=0.88, label='M3 vs B0 (COMB_single)', zorder=3)
    ax1.barh(y + h, d_m3_ens3, height=h * 0.9, color=C_M3, alpha=0.45, hatch='///', edgecolor=INK2, lw=0.5,
             label='M3 vs B0 (COMB_ens3)', zorder=3)

    ax1.axvline(0.0, color=INK, lw=0.9, zorder=4)
    for i, (v1, v2) in enumerate(zip(d_m1_e299, d_m3_comb)):
        ax1.text(v1 + (0.08 if v1 >= 0 else -0.08), i - h, fmt_delta(v1),
                 ha='left' if v1 >= 0 else 'right', va='center', fontsize=7.4, color=INK)
        ax1.text(v2 + (0.08 if v2 >= 0 else -0.08), i, fmt_delta(v2),
                 ha='left' if v2 >= 0 else 'right', va='center', fontsize=7.4, color=INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels(MACHINES, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-4.4, 3.0)
    ax1.set_xlabel('Dev Amean \u0394 vs paired B0 (percentage points)')
    ax1.set_title('A. Per-machine mechanism: 5/6 machines gain, pump drags', fontsize=9.8, fontweight='bold', loc='left', pad=8)
    style_ax(ax1, 'x')
    ax1.legend(loc='lower left', fontsize=7.6)

    # --- Panel B: Downstream external-track diagnostic (WITH EXTERNAL PRETRAINING) ---
    ext_metrics = ['EXT_W15_2net', 'EXT_VS_lite3', 'EXT_VS_full3']
    ext_labs = ['W15_2net\n(1 FS + 1 BEATs)', 'VS_lite3\n(3 FS + 1 BEATs)', 'VS_full3\n(3 FS + 3 BEATs)']
    ex = np.arange(len(ext_metrics))
    ew = 0.24
    for arm, off in [('M1_bugfix', -ew), ('M2_bugfix_aug', 0.0), ('M3_bugfix_sub16', ew)]:
        st = ARM_STYLE[arm]
        ds = [float(arms_map[(arm, m)]['d_vs_B0']) for m in ext_metrics]
        bars = ax2.bar(ex + off, ds, width=ew * 0.9, color=st['color'], alpha=0.88, label=st['label'], zorder=3)
        for b, d in zip(bars, ds):
            va = 'bottom' if d >= 0 else 'top'
            dy = 0.02 if d >= 0 else -0.025
            ax2.text(b.get_x() + b.get_width() / 2, d + dy, fmt_delta(d),
                     ha='center', va=va, fontsize=7.5, color=INK,
                     fontweight='bold' if d > 0.10 else 'normal')

    ax2.axhline(0.0, color=INK, lw=0.9, zorder=4)
    ax2.set_xticks(ex)
    ax2.set_xticklabels(ext_labs, fontsize=8.3)
    ax2.set_ylim(-0.88, 0.30)
    ax2.set_ylabel('Dev pooled Amean \u0394 vs B0 fusion (pts)')
    ax2.set_title('B. External-track fusion diagnostic (descriptive)', fontsize=9.8, fontweight='bold', loc='left', pad=8)
    style_ax(ax2, 'y')
    ax2.legend(loc='lower right', fontsize=7.6)
    ax2.text(0.02, 0.93, 'WITH EXTERNAL PRETRAINING (paired w15f_bt_arc_s2070\u201372)',
             transform=ax2.transAxes, fontsize=7.2, color=INK2, style='italic')

    m1_tc = d_m1_e299[MACHINES.index('ToyConveyor')]
    m1_pmp = d_m1_e299[MACHINES.index('pump')]
    m1_vs = float(arms_map[('M1_bugfix', 'EXT_VS_full3')]['d_vs_B0'])
    m3_vs = float(arms_map[('M3_bugfix_sub16', 'EXT_VS_full3')]['d_vs_B0'])

    fig.suptitle(
        f'M1@299 lifts ToyConveyor ({fmt_delta(m1_tc)}) & 4 more types while pump drops ({fmt_delta(m1_pmp)}); M1/M3 lift VS_full3 ({fmt_delta(m1_vs)}/{fmt_delta(m3_vs)})',
        fontsize=10.6, fontweight='bold', y=1.02, color=INK
    )
    fig.tight_layout()
    out = PLOTS_DIR / 'fig3_per_machine_and_downstream.png'
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}')


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig1_dev_arm_comparison()
    fig2_early_save_trap()
    fig3_per_machine_and_downstream()


if __name__ == '__main__':
    main()
