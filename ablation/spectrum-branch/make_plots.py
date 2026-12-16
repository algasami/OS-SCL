"""Figures for ablation/spectrum-branch. Reads scores/ only (via scores_path); skips what is missing.

    /home/f74134118/anaconda3/bin/python ablation/spectrum-branch/make_plots.py

Run with base's python (matplotlib lives there).
Palette (3 categorical slots + achromatic baselines/gates):
  Slot 1 (Blue  #2a78d6): sb_spec (spectrum branch) / R0 paired delta in fig4.
  Slot 2 (Orange #eb6834): S1' paired delta in fig4.
  Slot 3 (Aqua  #1baf7a): ao_nogain (kept from ../aug-ops; always paired with dark-ink labels).
  Achromatic (#0b0b0b / #52514e / #8a8983): zero lines, paper baseline, D1 gates, P7 band/floor, MFN half.
SB_ARM=<desc prefix> substitutes another arm for sb_spec (rendering checks only).
"""
import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
sys.path.insert(0, os.path.join(HERE, '..'))
from scores_path import scores_csv, scores_dir  # noqa: E402

PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)
SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
SEEDS = [int(s) for s in os.environ.get('SB_SEEDS', '2040 2041 2042 2043').split()]
SB = os.environ.get('SB_ARM', 'sb_spec')
ARMS = [('ao_nogain', 'ao_nogain', AQUA), (SB, 'spectrum branch' if SB == 'sb_spec' else SB, BLUE)]
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
PAPER_PUMP = 96.25
D1_PUMP = 0.40       # README D1(a): dev pump AUC delta >= +0.40
D1_EVAL_MEAN = -0.20  # README D1(c): eval mean(AUC, pAUC) delta >= -0.20

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'legend.frameon': False,
})


def fmt_signed(v, decimals=2):
    return f'{v:+.{decimals}f}'.replace('-', '−')


def name(arm, s):
    return f'SCLTFSTgramMFN_{arm}_s{s}'


def load(arm, s, ds):
    """{(machine, id): AUC} in points, machine rows under id 'ALL'; None if missing."""
    try:
        p = scores_csv(name(arm, s), ds)
    except FileNotFoundError:
        return None
    if not os.path.exists(p):
        return None
    return {(r['machine'], r['id']): 100 * float(r['AUC']) for r in csv.DictReader(open(p))}


def paired(ds):
    """[(seed, sb, nogain)] for seeds where both are scored."""
    out = []
    for s in SEEDS:
        a, b = load(SB, s, ds), load('ao_nogain', s, ds)
        if a and b:
            out.append((s, a, b))
    return out


def save(fig, fn):
    fig.savefig(os.path.join(PLOTS, fn), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + fn)


def fig1_machines():
    """Seed-paired delta AUC per machine, dev and eval."""
    data = {ds: paired(ds) for ds in ('dev', 'eval')}
    if not any(data.values()):
        print('skip fig1 (no paired runs)')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6), sharey=True, gridspec_kw={'wspace': 0.14})
    means = {}
    for ax, ds in zip(axes, ('dev', 'eval')):
        pairs = data[ds]
        ax.set_axisbelow(True)
        ax.grid(axis='y')
        ax.axhline(0, color=INK_2, lw=0.9, zorder=1.8)
        if not pairs:
            ax.set_title(f'{ds}: not scored')
            continue
        for i, mac in enumerate(MACH):
            d = np.array([a[(mac, 'ALL')] - b[(mac, 'ALL')] for _, a, b in pairs])
            means[(ds, mac)] = d
            ax.scatter(np.full(len(d), i) + np.linspace(-0.08, 0.08, len(d)), d, s=18, color=ARMS[1][2],
                       alpha=0.55, edgecolor='none', zorder=2)
            ax.plot([i - 0.19, i + 0.19], [d.mean()] * 2, color=ARMS[1][2], lw=2.4, zorder=3)
            ax.annotate(fmt_signed(d.mean(), 2), (i + 0.23, d.mean()), va='center', fontsize=7.5, color=INK,
                        bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.6, alpha=0.85), zorder=4)
        ax.set_xlim(-0.5, len(MACH) - 0.15)
        ax.set_xticks(range(len(MACH)), MACH, rotation=18, ha='right')
        ax.set_title(f'{ds} (n={len(pairs)} seed pairs)')
    axes[0].set_ylabel(f'Δ AUC, {ARMS[1][1]} − ao_nogain (points)')
    if SB == 'sb_spec' and ('dev', 'pump') in means and ('eval', 'ToyCar') in means:
        dev_neg = sum(means[('dev', m)].mean() < 0 for m in MACH)
        ev_tc = means[('eval', 'ToyCar')]
        n_tc_neg = int((ev_tc < 0).sum())
        assert dev_neg >= 5 and ev_tc.mean() < -1.0 and n_tc_neg == len(ev_tc)
        title = (f'Under R0, the spectrum branch lowers {dev_neg}/6 dev machines '
                 f'(pump {fmt_signed(means[("dev", "pump")].mean(), 2)}) and eval ToyCar '
                 f'{fmt_signed(ev_tc.mean(), 2)} on {n_tc_neg}/{len(ev_tc)} seeds')
    else:
        title = f'Paired Δ AUC per machine under R0 ({ARMS[1][1]} − ao_nogain; dots: seeds, bar: mean)'
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.3, fontweight='bold', y=1.03)
    save(fig, 'fig1_machines.png')


def fig2_pump():
    """Pump per ID, both arms, seeds and means; the paper's machine-level dev pump AUC."""
    ids = {'dev': ['id_00', 'id_02', 'id_04', 'id_06'], 'eval': ['id_01', 'id_03', 'id_05']}
    data = {ds: paired(ds) for ds in ('dev', 'eval')}
    if not any(data.values()):
        print('skip fig2 (no paired runs)')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={'width_ratios': [5, 4], 'wspace': 0.18})
    dev_id02_d = None
    dev_all_d = None
    for ax, ds in zip(axes, ('dev', 'eval')):
        pairs = data[ds]
        ax.grid(axis='y')
        if not pairs:
            ax.set_title(f'{ds}: not scored')
            continue
        cols = ['ALL'] + ids[ds]
        for j, (arm, label, c) in enumerate(ARMS):
            k = 2 if arm == 'ao_nogain' else 1   # index into (seed, sb, nogain)
            for i, col in enumerate(cols):
                v = np.array([p[k][('pump', col)] for p in pairs])
                x = i + (j - 0.5) * 0.40
                ax.scatter(np.full(len(v), x) + np.linspace(-0.06, 0.06, len(v)), v, s=15, color=c,
                           alpha=0.55, edgecolor='none', zorder=2)
                ax.plot([x - 0.14, x + 0.14], [v.mean()] * 2, color=c, lw=2.4, zorder=3,
                        label=label if i == 0 else None)
                # Place label below the mean bar if a seed dot sits immediately above it, else above.
                close_above = np.any((v > v.mean() + 0.12) & (v < v.mean() + 0.95))
                close_below = np.any((v < v.mean() - 0.12) & (v > v.mean() - 0.95))
                if close_above and not close_below and v.mean() < 99.0:
                    dy, va = -6, 'top'
                else:
                    dy, va = 5, 'bottom'
                dx = -2 if (j == 0 and v.mean() > 99.5) else (2 if (j == 1 and v.mean() > 99.5) else 0)
                ax.annotate(f'{v.mean():.1f}', (x, v.mean()), xytext=(dx, dy), textcoords='offset points',
                            ha='center', va=va, fontsize=7.2, color=INK,
                            bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.4, alpha=0.8), zorder=4)
        if ds == 'dev':
            dev_id02_d = np.array([p[1][('pump', 'id_02')] - p[2][('pump', 'id_02')] for p in pairs])
            dev_all_d = np.array([p[1][('pump', 'ALL')] - p[2][('pump', 'ALL')] for p in pairs])
            ax.axhline(PAPER_PUMP, color=MUTED, lw=0.95, ls=(0, (4, 3)), zorder=1)
            ax.annotate(f'paper, pump overall {PAPER_PUMP}', (2.0, PAPER_PUMP), ha='center',
                        va='bottom', xytext=(0, 3), textcoords='offset points', fontsize=7.5, color=INK_2,
                        bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.6, alpha=0.85), zorder=3)
            ax.set_ylim(89.5, 101.2)
        else:
            ax.set_ylim(88.3, 101.2)
        ax.set_xlim(-0.55, len(cols) - 0.45)
        ax.set_xticks(range(len(cols)), ['pump overall' if c == 'ALL' else c for c in cols])
        ax.set_title(f'{ds} pump AUC by ID')
    axes[0].set_ylabel('AUC (points)')
    axes[0].legend(loc='lower left', fontsize=8.2)
    if SB == 'sb_spec' and dev_id02_d is not None:
        n_pos = int((dev_id02_d > 0).sum())
        assert dev_id02_d.mean() > 2.5 and n_pos == len(dev_id02_d) and dev_all_d.mean() < 0
        title = (f'Pump: the branch lifts dev id_02 by {fmt_signed(dev_id02_d.mean(), 1)} '
                 f'({n_pos}/{len(dev_id02_d)} seeds) but costs id_00 & id_06, '
                 f'so overall drops {fmt_signed(dev_all_d.mean(), 2)}')
    else:
        title = 'Pump AUC by ID, dev and eval (dots: seeds, bar: mean)'
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.3, fontweight='bold', y=1.03)
    save(fig, 'fig2_pump.png')


def fig3_probe():
    """Dev-test probe over training, mean over seeds: pump AUC and overall AUC."""
    curves = {}
    for arm, _, _ in ARMS:
        rows = []
        for s in SEEDS:
            try:
                p = os.path.join(scores_dir(name(arm, s)), 'probe.csv')
            except FileNotFoundError:
                continue
            if os.path.exists(p):
                rows.append({int(r['epoch']): r for r in csv.DictReader(open(p))})
        if rows:
            curves[arm] = rows
    if len(curves) < 2:
        print('skip fig3 (probe logs missing for an arm)')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5), sharex=True, gridspec_kw={'wspace': 0.24})
    end_vals = {}
    early_lead = {}
    n_seeds = min(len(curves[a]) for a, _, _ in ARMS)
    for ax, key, title in zip(axes, ('pump_AUC', 'AUC'), ('dev pump AUC', 'dev AUC, all machines')):
        ax.grid(axis='y')
        ends = []
        arm_y = {}
        for arm, label, c in ARMS:
            rows = curves[arm]
            ep = sorted(set.intersection(*(set(r) for r in rows)))
            ep_arr = np.array(ep) + 1
            y = np.array([[100 * float(r[e][key]) for e in ep] for r in rows]).mean(0)
            arm_y[arm] = (ep_arr, y)
            ax.plot(ep_arr, y, color=c, lw=1.75)
            short = 'ao_nogain' if arm == 'ao_nogain' else ('sb_spec' if arm == 'sb_spec' else arm)
            ends.append((y[-1], ep_arr[-1], f'{short}  {y[-1]:.2f}', c))
            end_vals[(key, arm)] = y[-1]
        # Verify early lead around epoch ~140 (nearest probed epoch)
        ep0, y0 = arm_y['ao_nogain']
        ep1, y1 = arm_y[SB]
        common = np.intersect1d(ep0, ep1)
        idx_early = int(np.argmin(np.abs(common - 140)))
        e_early = common[idx_early]
        early_lead[key] = float(y1[ep1 == e_early][0] - y0[ep0 == e_early][0])
        ends.sort()
        for i, (yv, x, text, c) in enumerate(ends):
            dy = (i - (len(ends) - 1) / 2) * 12
            ax.annotate(text, (x, yv), xytext=(5, dy), textcoords='offset points',
                        va='center', fontsize=8, color=INK if c == AQUA else c, fontweight='bold')
        ax.set_ylim(80 if key == 'pump_AUC' else 85, 100)
        ax.set_xlim(100, 385)
        ax.set_title(title)
        ax.set_xlabel('epoch')
    axes[0].set_ylabel(f'EMA-net probe AUC (points), {n_seeds}-seed mean')
    if SB == 'sb_spec':
        assert early_lead['pump_AUC'] > 0.5 and early_lead['AUC'] > 1.0
        dp_end = end_vals[('pump_AUC', SB)] - end_vals[('pump_AUC', 'ao_nogain')]
        da_end = end_vals[('AUC', SB)] - end_vals[('AUC', 'ao_nogain')]
        assert dp_end < -0.5 and da_end < -0.1
        title = (f'The branch learns faster early (ep ~140: {fmt_signed(early_lead["AUC"], 1)} all) '
                 f'but plateaus lower ({fmt_signed(dp_end, 2)} pump, {fmt_signed(da_end, 2)} all)')
    else:
        title = 'Dev-test probe over training (diagnostic, not used for selection)'
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.3, fontweight='bold', y=1.03)
    save(fig, 'fig3_probe.png')


def fig4_r0_vs_s1p_d1():
    """R0 vs S1' paired delta (sb_spec - ao_nogain) per machine + overall AUC & Amean, with D1 gates."""
    s1p_path = os.path.join(SCORES, 's1p.csv')
    if not os.path.exists(s1p_path):
        print('skip fig4 (missing scores/s1p.csv)')
        return
    idx = {}
    with open(s1p_path, encoding='UTF-8') as f:
        for r in csv.DictReader(f):
            auc, pauc = float(r['AUC']), float(r['pAUC'])
            idx[(r['run'], r['rule'], r['dataset'], r['machine'])] = (auc, 0.5 * (auc + pauc))

    # Cross-check S0 against committed eval_{dev,eval}.csv via scores_path where present
    max_diff = 0.0
    for ds in ('dev', 'eval'):
        for s in SEEDS:
            for arm in (SB, 'ao_nogain'):
                ev = load(arm, s, ds)
                k = (name(arm, s), 'S0', ds, 'ALL')
                if ev and k in idx:
                    max_diff = max(max_diff, abs(ev[('ALL', 'ALL')] - idx[k][0]))
    assert max_diff < 5e-2, f's1p.csv S0 disagrees with eval.csv by {max_diff:.4f} pts'

    # Rows top-to-bottom: 6 machines (AUC), separator gap, overall AUC, overall Amean
    spec = [(m, 0, m) for m in MACH] + [('ALL', 0, 'overall AUC'), ('ALL', 1, 'overall Amean')]
    # y coordinates (top-to-bottom with extra gap between machines and overall summary rows)
    y_pos = np.array([7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.15, 0.15])
    sep_y = 1.82

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharey=True, gridspec_kw={'wspace': 0.10})
    stats = {}
    for ax, ds in zip(axes, ('dev', 'eval')):
        ax.axvline(0, color=INK, lw=0.85, zorder=2)
        ax.axhline(sep_y, color=GRID, lw=1.0, ls='--', zorder=1)
        ax.grid(axis='x', zorder=0)

        for row_i, (mac, m_idx, _lab) in enumerate(spec):
            yc = y_pos[row_i]
            d_rule = {}
            for r_j, (rule, r_lab, col, y_off) in enumerate([
                ('S0', 'R0 (ArcFace CE)', BLUE, +0.18),
                ('S1p', 'S1′ (kNN + CE)', ORANGE, -0.18),
            ]):
                vals = []
                for s in SEEDS:
                    ka = (name(SB, s), rule, ds, mac)
                    kb = (name('ao_nogain', s), rule, ds, mac)
                    if ka in idx and kb in idx:
                        vals.append(idx[ka][m_idx] - idx[kb][m_idx])
                d = np.array(vals)
                d_rule[rule] = d
                stats[(ds, mac, m_idx, rule)] = d
                mean_v = d.mean()
                y_sub = yc + y_off
                ax.barh(y_sub, mean_v, height=0.26, color=col, alpha=0.22, edgecolor='none', zorder=2)
                ax.plot([mean_v, mean_v], [y_sub - 0.13, y_sub + 0.13], color=col, lw=2.3, zorder=4,
                        label=r_lab if (ds == 'dev' and row_i == 0) else None)
                jitter = np.linspace(-0.055, 0.055, len(d))
                ax.scatter(d, np.full(len(d), y_sub) + jitter, s=16, color=col, alpha=0.78,
                           edgecolor=SURFACE, linewidth=0.35, zorder=5)

            # Right-aligned numeric readout per row: "R0 -> S1'"
            r0_m, s1_m = d_rule['S0'].mean(), d_rule['S1p'].mean()
            bold = (ds == 'dev' and mac in ('pump', 'ALL')) or (ds == 'eval' and mac in ('ToyCar', 'ALL'))
            txt = f'{fmt_signed(r0_m, 2)} → {fmt_signed(s1_m, 2)}'
            ax.text(4.40, yc, txt, va='center', ha='left', fontsize=7.8,
                    fontweight='bold' if bold else 'normal', color=INK if bold else INK_2)

        # Highlight D1 gate bars (achromatic, directly labeled)
        if ds == 'dev':
            yp = y_pos[MACH.index('pump')]
            ax.plot([D1_PUMP, D1_PUMP], [yp - 0.42, yp + 0.42], color=INK, lw=1.6, ls='--', zorder=6)
            ax.annotate(f'D1(a) {fmt_signed(D1_PUMP, 2)}', (D1_PUMP, yp + 0.43), xytext=(3, 2),
                        textcoords='offset points', ha='left', va='bottom', fontsize=7.6,
                        fontweight='bold', color=INK,
                        bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.5, alpha=0.85), zorder=7)
        else:
            ya = y_pos[-1]   # overall Amean
            ax.plot([D1_EVAL_MEAN, D1_EVAL_MEAN], [ya - 0.42, ya + 0.42], color=INK, lw=1.6, ls='--', zorder=6)
            ax.annotate(f'D1(c) {fmt_signed(D1_EVAL_MEAN, 2)}', (D1_EVAL_MEAN, ya + 0.43), xytext=(-4, 2),
                        textcoords='offset points', ha='right', va='bottom', fontsize=7.6,
                        fontweight='bold', color=INK,
                        bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.5, alpha=0.85), zorder=7)

        ax.text(4.40, y_pos[0] + 0.62, 'R0 → S1′', va='bottom', ha='left', fontsize=7.8,
                fontweight='bold', color=INK_2)
        ax.set_xlim(-3.2, 6.95)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3, 4])
        ax.set_ylim(-0.45, 8.45)
        ax.set_xlabel('paired Δ, sb_spec − ao_nogain (points)')
        ax.set_title(f'{ds} (n={len(SEEDS)} seed pairs)')

    # Bold key y-tick labels (pump, overall rows)
    axes[0].set_yticks(y_pos, [lab for _, _, lab in spec])
    for tick, (mac, _mi, _lab) in zip(axes[0].get_yticklabels(), spec):
        if mac in ('pump', 'ALL'):
            tick.set_fontweight('bold')
            tick.set_color(INK)
    axes[0].legend(loc='upper left', bbox_to_anchor=(0.0, 1.02), ncol=2, fontsize=8.3,
                   handlelength=1.4, columnspacing=1.2)

    # Data-backed assertions & title
    dev_pump_r0 = stats[('dev', 'pump', 0, 'S0')].mean()
    dev_pump_s1 = stats[('dev', 'pump', 0, 'S1p')].mean()
    dev_all_r0 = stats[('dev', 'ALL', 0, 'S0')].mean()
    dev_all_s1 = stats[('dev', 'ALL', 0, 'S1p')].mean()
    ev_tc_r0 = stats[('eval', 'ToyCar', 0, 'S0')].mean()
    ev_tc_s1 = stats[('eval', 'ToyCar', 0, 'S1p')].mean()
    ev_am_r0 = stats[('eval', 'ALL', 1, 'S0')].mean()
    ev_am_s1 = stats[('eval', 'ALL', 1, 'S1p')].mean()
    if SB == 'sb_spec':
        assert dev_pump_r0 < 0 < dev_pump_s1 < D1_PUMP
        assert dev_all_r0 < 0 < dev_all_s1
        assert ev_tc_r0 < -1.0 and ev_tc_s1 > 0
        assert ev_am_r0 < D1_EVAL_MEAN and ev_am_s1 < D1_EVAL_MEAN
        for ds in ('dev', 'eval'):
            for mac in ('valve', 'slider'):
                assert stats[(ds, mac, 0, 'S0')].mean() < 0
                assert stats[(ds, mac, 0, 'S1p')].mean() < 0

    title = (f'S1′ recovers dev pump ({fmt_signed(dev_pump_r0)} → {fmt_signed(dev_pump_s1)}), '
             f'dev AUC ({fmt_signed(dev_all_r0)} → {fmt_signed(dev_all_s1)}) & eval ToyCar '
             f'({fmt_signed(ev_tc_r0)} → {fmt_signed(ev_tc_s1)}), '
             f'but D1 still fails & valve/slider drop')
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.1, fontweight='bold', y=1.01)
    save(fig, 'fig4_r0_vs_s1p_d1.png')


def fig5_head_share():
    """P7 diagnostic: head first-layer variance share from SpecNet, paired with pre-head L2 norms."""
    hs_path = os.path.join(SCORES, 'head_share.csv')
    if not os.path.exists(hs_path):
        print('skip fig5 (missing scores/head_share.csv)')
        return
    rows = list(csv.DictReader(open(hs_path, encoding='UTF-8')))
    # Filter to current SB arm seeds if present
    prefix = f'SCLTFSTgramMFN_{SB}_s'
    rows = [r for r in rows if r['run'].startswith(prefix)]
    if not rows:
        print(f'skip fig5 (no rows for {SB} in scores/head_share.csv)')
        return
    rows.sort(key=lambda r: r['run'])
    labels = ['s' + r['run'].rsplit('_s', 1)[-1] for r in rows]
    shares = np.array([float(r['spec_var_share']) for r in rows])
    n_mfn = np.array([float(r['norm_mfn']) for r in rows])
    n_spec = np.array([float(r['norm_spec']) for r in rows])
    clips = int(rows[0]['clips'])

    mean_sh, sd_sh = shares.mean(), shares.std(ddof=1) if len(shares) > 1 else 0.0
    mean_mfn, mean_spec = n_mfn.mean(), n_spec.mean()
    if SB == 'sb_spec':
        assert 0.15 <= mean_sh <= 0.50, f'P7 mean share {mean_sh:.4f} outside [0.15, 0.50]'
        assert np.all(shares > 0.05), 'a seed fell below the 0.05 ignored floor'
        assert mean_spec < mean_mfn

    x_seeds = np.arange(len(rows), dtype=float)
    x_mean = len(rows) + 0.45
    x_all = np.append(x_seeds, x_mean)
    tick_labs = labels + ['mean']

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={'wspace': 0.24})

    # Left panel: spec_var_share vs P7 band [0.15, 0.50] and 0.05 ignored floor
    ax = axes[0]
    ax.set_axisbelow(True)
    ax.axhspan(0.15, 0.50, color=GRID, alpha=0.65, zorder=0)
    ax.axhspan(0.0, 0.05, color=MUTED, alpha=0.14, zorder=0)
    ax.axhline(0.30, color=MUTED, lw=0.95, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0.05, color=INK, lw=1.1, ls='--', zorder=2)
    ax.axvline(len(rows) - 0.28, color=GRID, lw=1.0, ls='--', zorder=1)
    ax.grid(axis='y', zorder=0)

    # Seed lollipops (thin stems + crisp dots) keep the [0.05, 0.15] zone completely unobstructed
    ax.vlines(x_seeds, 0.0, shares, color=BLUE, lw=1.6, alpha=0.45, zorder=2)
    ax.scatter(x_seeds, shares, s=46, color=BLUE, edgecolor=SURFACE, linewidth=0.6, zorder=4)
    for x, v in zip(x_seeds, shares):
        ax.annotate(f'{v:.3f}', (x, v), xytext=(0, 7), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7.8, color=INK)

    # Mean summary marker + SD whisker + bold horizontal cap
    ax.vlines(x_mean, 0.0, mean_sh, color=BLUE, lw=2.2, alpha=0.75, zorder=3)
    ax.plot([x_mean - 0.22, x_mean + 0.22], [mean_sh, mean_sh], color=BLUE, lw=2.8, zorder=4)
    if len(shares) > 1:
        ax.errorbar(x_mean, mean_sh, yerr=sd_sh, color=INK, lw=1.2, capsize=3.5, zorder=5)
    ax.annotate(f'{mean_sh:.3f}', (x_mean, mean_sh + sd_sh), xytext=(0, 6), textcoords='offset points',
                ha='center', va='bottom', fontsize=8.2, fontweight='bold', color=INK)

    ax.text(x_mean + 0.34, 0.485, 'P7 predicted band [0.15, 0.50]', ha='right', va='top',
            fontsize=7.6, color=INK_2)
    ax.text(x_mean + 0.34, 0.308, 'P7 central 0.30', ha='right', va='bottom',
            fontsize=7.4, color=MUTED)
    ax.text(x_mean + 0.34, 0.062, 'ignored floor (0.05)', ha='right', va='bottom',
            fontsize=7.6, fontweight='bold', color=INK,
            bbox=dict(facecolor=SURFACE, edgecolor='none', pad=1.0, alpha=0.92), zorder=5)

    ax.set_xlim(-0.55, x_mean + 0.45)
    ax.set_ylim(0.0, 0.54)
    ax.set_xticks(x_all, tick_labs)
    axes[0].get_xticklabels()[-1].set_fontweight('bold')
    axes[0].get_xticklabels()[-1].set_color(INK)
    ax.set_ylabel('var(z_spec) / (var(z_mel) + var(z_spec))')
    ax.set_title(f'head first-layer variance share ({clips} dev-test clips)')

    # Right panel: norm_mfn vs norm_spec
    ax = axes[1]
    ax.set_axisbelow(True)
    ax.axvline(len(rows) - 0.28, color=GRID, lw=1.0, ls='--', zorder=1)
    ax.grid(axis='y', zorder=0)
    w = 0.33
    mfn_vals = np.append(n_mfn, mean_mfn)
    spec_vals = np.append(n_spec, mean_spec)

    # Seed bars (lighter) and mean bar (solid)
    ax.bar(x_seeds - w / 2, n_mfn, width=w, color=INK_2, alpha=0.45, edgecolor=INK_2, lw=1.0, zorder=2,
           label='MobileFaceNet half (e_mfn)')
    ax.bar(x_seeds + w / 2, n_spec, width=w, color=BLUE, alpha=0.35, edgecolor=BLUE, lw=1.0, zorder=2,
           label='SpecNet half (e_spec)')
    ax.bar(x_mean - w / 2, mean_mfn, width=w, color=INK_2, alpha=0.90, edgecolor=INK_2, lw=1.0, zorder=3)
    ax.bar(x_mean + w / 2, mean_spec, width=w, color=BLUE, alpha=0.88, edgecolor=BLUE, lw=1.0, zorder=3)

    for i, (x, vm, vs) in enumerate(zip(x_all, mfn_vals, spec_vals)):
        fw = 'bold' if i == len(x_all) - 1 else 'normal'
        ax.annotate(f'{vm:.2f}', (x - w / 2, vm), xytext=(0, 4), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7.3, fontweight=fw, color=INK)
        ax.annotate(f'{vs:.2f}', (x + w / 2, vs), xytext=(0, 4), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7.3, fontweight=fw, color=INK)

    ax.set_xlim(-0.55, x_mean + 0.50)
    ax.set_ylim(0.0, 10.3)
    ax.set_xticks(x_all, tick_labs)
    axes[1].get_xticklabels()[-1].set_fontweight('bold')
    axes[1].get_xticklabels()[-1].set_color(INK)
    ax.set_ylabel('mean L2 norm of 128-d pre-head half')
    ax.set_title(f'pre-head embedding norms (‖e_spec‖/‖e_mfn‖ = {mean_spec / mean_mfn:.2f})')
    ax.legend(loc='upper right', fontsize=8.0)

    title = (f'P7 holds: SpecNet supplies {100 * mean_sh:.1f}% of head variance '
             f'(mean {mean_sh:.2f} vs 0.05 floor; ‖e_spec‖ {mean_spec:.2f} vs ‖e_mfn‖ {mean_mfn:.2f}), '
             f'so the D1 null is informative')
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.1, fontweight='bold', y=1.03)
    save(fig, 'fig5_head_share.png')


if __name__ == '__main__':
    fig1_machines()
    fig2_pump()
    fig3_probe()
    fig4_r0_vs_s1p_d1()
    fig5_head_share()
