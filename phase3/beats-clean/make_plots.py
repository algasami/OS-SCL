"""Figures for phase3/beats-clean. Reads committed scores/ only; skips missing external inputs.

Run with /home/f74134118/anaconda3/bin/python phase3/beats-clean/make_plots.py (matplotlib lives in base).

Colour slots (consistent across all 5 figures):
  - Achromatic (#8a8983 / #52514e / #0b0b0b): baselines / incumbents (bt_arc, GS12f, X1f)
  - Slot 1 Blue   (#2a78d6): bt_clean / zK' (X1f_clean, X1f_clean_lite)
  - Slot 2 Orange (#eb6834): S0 (R0 CE) in single-model diagnostics; S1' in ensembles; R* router
  - Slot 3 Aqua   (#1baf7a): C1b (single & ensemble); X1f-lite (1 bt_arc); always paired with dark-ink labels
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')

BT_OLD_SCORES = os.path.join(REPO, 'ablation', 'beats', 'scores')
COUNT_SCORES = os.path.join(REPO, 'phase3', 'beats-count', 'scores')
ROUTER_SCORES = os.path.join(REPO, 'phase3', 'beats-router', 'scores')

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e4e3df'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
AQUA = '#1baf7a'

MACHINES = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
MACH_SHORT = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConv.', 'valve']
SEEDS = (2040, 2041, 2042)


def style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'axes.unicode_minus': True,
        'text.color': INK,
        'axes.labelcolor': INK_2,
        'axes.edgecolor': GRID,
        'axes.linewidth': 0.8,
        'xtick.color': INK_2,
        'ytick.color': INK_2,
        'grid.color': GRID,
        'grid.linewidth': 0.75,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
    })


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


def fmt_signed(val, ndp=2):
    if abs(val) < 0.5 * (10 ** (-ndp)):
        return f'{0.0:.{ndp}f}'
    if val < 0:
        return f'\u2212{abs(val):.{ndp}f}'
    return f'+{val:.{ndp}f}'


def fmt_ci(triple, ndp=2):
    m, lo, hi = triple
    return f'{fmt_signed(m, ndp)} [{fmt_signed(lo, ndp)}, {fmt_signed(hi, ndp)}]'


def save(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=170, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print('wrote', os.path.relpath(out, REPO))


def load_bt_arc_singles():
    """Load per-seed and mean bt_arc single-model rows from ablation/beats/scores/."""
    out = {}
    for ds in ('dev', 'eval'):
        rows = read_csv(os.path.join(BT_OLD_SCORES, f'single_{ds}.csv'))
        if rows:
            out[ds] = rows
    return out


def fig1_single_compare():
    rows = read_csv(os.path.join(SCORES, 'singles.csv'))
    if not rows:
        return print('skip fig1 (no scores/singles.csv)')
    rules = [('S0', 'R0 (CE)'), ('K', 'K (1-NN)'), ('zKp', "zK'"), ('S1p', "S1'"), ('C1b', 'C1b')]
    old_data = load_bt_arc_singles()
    has_old = all(ds in old_data for ds in ('dev', 'eval'))
    if not has_old:
        print('note fig1 (missing ablation/beats/scores/single_{dev,eval}.csv; plotting bt_clean only)')

    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    x = np.arange(len(rules))
    w = 0.36
    jitter = np.array([-0.08, 0.0, 0.08])

    summary = {}
    for ax, ds in zip(axs, ('dev', 'eval')):
        new_seeds = [
            [float(r['Amean']) for r in rows
             if r['dataset'] == ds and r['rule'] == rk and r['machine'] == 'all']
            for rk, _ in rules
        ]
        new_means = [float(np.mean(v)) for v in new_seeds]
        summary[ds] = {'new': {rk: m for (rk, _), m in zip(rules, new_means)}}

        if has_old:
            old_seeds = [
                [float(r['Amean']) for r in old_data[ds]
                 if r['run'] != 'mean' and r['rule'] == rk]
                for rk, _ in rules
            ]
            old_means = [float(np.mean(v)) for v in old_seeds]
            summary[ds]['old'] = {rk: m for (rk, _), m in zip(rules, old_means)}

            ax.bar(x - w / 2, old_means, w, color=MUTED, alpha=0.88,
                   label='bt_arc (10k steps, lr 1e\u22124)', zorder=2)
            ax.bar(x + w / 2, new_means, w, color=BLUE, alpha=0.90,
                   label='bt_clean (2k steps, bb 1e\u22125 / head 1e\u22124)', zorder=2)

            for i, (ov, oseed, nv, nseed) in enumerate(zip(old_means, old_seeds, new_means, new_seeds)):
                # Overlay individual seed dots
                if len(oseed) == len(jitter):
                    ax.scatter(np.full(len(oseed), i - w / 2) + jitter, oseed,
                               s=22, color=INK_2, edgecolor=SURFACE, linewidth=0.7, zorder=4)
                if len(nseed) == len(jitter):
                    ax.scatter(np.full(len(nseed), i + w / 2) + jitter, nseed,
                               s=22, color='#174b8c', edgecolor=SURFACE, linewidth=0.7, zorder=4)
                # Direct bar mean labels placed above max(bar, max seed dot)
                o_top = max([ov] + oseed)
                n_top = max([nv] + nseed)
                ax.text(i - w / 2, o_top + 0.55, f'{ov:.1f}', ha='center', va='bottom',
                        fontsize=7.8, color=INK_2)
                ax.text(i + w / 2, n_top + 0.55, f'{nv:.1f}', ha='center', va='bottom',
                        fontsize=7.8, color=BLUE, fontweight='bold')
        else:
            ax.bar(x, new_means, width=0.52, color=BLUE, alpha=0.90,
                   label='bt_clean (2k steps, bb 1e\u22125 / head 1e\u22124)', zorder=2)
            for i, (nv, nseed) in enumerate(zip(new_means, new_seeds)):
                if len(nseed) == len(jitter):
                    ax.scatter(np.full(len(nseed), i) + jitter, nseed,
                               s=22, color='#174b8c', edgecolor=SURFACE, linewidth=0.7, zorder=4)
                n_top = max([nv] + nseed)
                ax.text(i, n_top + 0.55, f'{nv:.1f}', ha='center', va='bottom',
                        fontsize=8, color=BLUE, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in rules], fontsize=8.5)
        ax.set_ylim(71, 98.5)
        ax.set_title(f'{ds} set (3-seed mean bars + individual seed dots)', loc='left',
                     fontsize=9.5, color=INK_2, pad=8)
        ax.grid(axis='y')
        ax.set_axisbelow(True)

    axs[0].set_ylabel('Single BEATs pooled Amean (%)')
    axs[0].legend(loc='upper left', fontsize=8)

    if has_old:
        d_s0_dev = summary['dev']['new']['S0'] - summary['dev']['old']['S0']
        d_s0_ev = summary['eval']['new']['S0'] - summary['eval']['old']['S0']
        d_zkp_dev = summary['dev']['new']['zKp'] - summary['dev']['old']['zKp']
        d_zkp_ev = summary['eval']['new']['zKp'] - summary['eval']['old']['zKp']
        assert d_s0_ev > 10.0 and d_zkp_ev < 0.0
        title = (f"Gentle BEATs fine-tune rescues R0 ({fmt_signed(d_s0_dev, 1)} dev / "
                 f"{fmt_signed(d_s0_ev, 1)} eval) but trails bt_arc on zK' "
                 f"({fmt_signed(d_zkp_dev, 2)} / {fmt_signed(d_zkp_ev, 2)})")
    else:
        title = "Single BEATs (bt_clean) pooled Amean across all 5 scoring rules"
    fig.suptitle(title, x=0.015, y=1.02, ha='left', fontsize=10.5, fontweight='bold', color=INK)
    fig.tight_layout()
    save(fig, 'fig1_single_rules.png')


def fig2_ensembles():
    rows = read_csv(os.path.join(SCORES, 'systems.csv'))
    dec = read_json(os.path.join(SCORES, 'decisions.json'))
    boot = read_json(os.path.join(SCORES, 'bootstrap.json'))
    if not rows or not dec:
        return print('skip fig2 (no scores/systems.csv or decisions.json)')

    best_lite = dec['picked']['best_lite']
    order = [
        ('GS12f', 'GS12f\n(no BEATs)', MUTED, 0.88, None),
        ('X1f', "X1f\n(bt_arc zK')", INK, 0.90, None),
        ('X1f_clean', "X1f_clean*\n(bt_clean zK')", BLUE, 0.92, None),
        ('X1f_clean_S1p', "X1f_clean\n(S1')", ORANGE, 0.90, None),
        ('X1f_clean_C1b', 'X1f_clean\n(C1b, desc.)', AQUA, 0.90, None),
        (best_lite, 'X1f_clean_lite\n(1 bt_clean)', BLUE, 0.55, '///'),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.1), sharey=True)
    x = np.arange(len(order))
    eval_map = {}
    for ax, ds in zip(axs, ('dev', 'eval')):
        vals = [
            next(float(r['Amean']) for r in rows
                 if r['system'] == k and r['dataset'] == ds and r['machine'] == 'all')
            for k, _, _, _, _ in order
        ]
        if ds == 'eval':
            eval_map = {k: v for (k, _, _, _, _), v in zip(order, vals)}

        for i, ((k, _, col, alp, hatch), v) in enumerate(zip(order, vals)):
            ax.bar(i, v, width=0.58, color=col, alpha=alp,
                   edgecolor=BLUE if hatch else 'none', hatch=hatch, linewidth=0.9, zorder=2)
            # Dark-ink labels for aqua and low-contrast muted bars
            txt_col = INK if col in (AQUA, INK, MUTED) else col
            ax.text(i, v + 0.022, f'{v:.2f}', ha='center', va='bottom', fontsize=8.2,
                    color=txt_col, fontweight='bold' if i in (1, 2) else 'normal')

        x1f_v = vals[1]
        ax.axhline(x1f_v, color=INK, ls='--', lw=0.95, alpha=0.65, zorder=3)
        ax.text(len(order) - 0.52, x1f_v + 0.015, 'X1f', ha='right', va='bottom',
                fontsize=7.5, color=INK_2, style='italic')

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _, _, _ in order], fontsize=8)
        ax.set_ylim(94.85, 95.70)
        ax.set_title(f'{ds} set (pooled Amean)', loc='left', fontsize=9.5, color=INK_2, pad=8)
        ax.grid(axis='y')
        ax.set_axisbelow(True)

    axs[0].set_ylabel('Ensemble pooled Amean (%)')

    if boot and 'eval' in boot and 'X1f_clean-X1f' in boot['eval']:
        ci = boot['eval']['X1f_clean-X1f']['mean_AUC_pAUC']
        assert ci[2] < 0.0
        title = f'Dev-picked X1f_clean* loses {fmt_ci(ci, 2)} eval vs X1f; X1f stays incumbent'
    else:
        d_ev = eval_map['X1f_clean'] - eval_map['X1f']
        title = f'Dev-picked X1f_clean* loses {fmt_signed(d_ev, 2)} eval vs X1f; X1f stays incumbent'
    fig.suptitle(title, x=0.015, y=1.02, ha='left', fontsize=10.5, fontweight='bold', color=INK)
    fig.tight_layout()
    save(fig, 'fig2_ensembles.png')


def load_curves(base_dir, prefix):
    curves = {}
    for s in SEEDS:
        p = os.path.join(base_dir, f'{prefix}{s}', 'curve.csv')
        rows = read_csv(p)
        if rows:
            curves[s] = {
                'step': np.array([int(r['epoch']) for r in rows], dtype=float),
                'vloss': np.array([float(r['valid_loss']) for r in rows], dtype=float),
                'vacc': np.array([100.0 * float(r['valid_acc']) for r in rows], dtype=float),
            }
    return curves


def fig3_training_curves():
    clean_c = load_curves(SCORES, 'BEATsASD_bt_clean_s')
    arc_c = load_curves(BT_OLD_SCORES, 'BEATsASD_bt_arc_s')
    if not clean_c:
        return print('skip fig3 (no bt_clean curve.csv files)')
    if not arc_c:
        print('note fig3 (missing ablation/beats curve.csv files; plotting bt_clean only)')

    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    ax_l, ax_a = axs

    # Plot bt_arc first (achromatic baseline), then bt_clean (Slot 1 Blue)
    if arc_c:
        steps_a = next(iter(arc_c.values()))['step']
        vloss_a = np.vstack([c['vloss'] for c in arc_c.values()])
        vacc_a = np.vstack([c['vacc'] for c in arc_c.values()])
        for c in arc_c.values():
            ax_l.plot(c['step'] / 1000.0, c['vloss'], color=MUTED, lw=0.95, alpha=0.50, zorder=2)
            ax_a.plot(c['step'] / 1000.0, c['vacc'], color=MUTED, lw=0.95, alpha=0.50, zorder=2)
        ax_l.plot(steps_a / 1000.0, vloss_a.mean(axis=0), color=INK_2, lw=2.1,
                  label='bt_arc (10k steps, lr 1e\u22124; 3 seeds + mean)', zorder=3)
        ax_a.plot(steps_a / 1000.0, vacc_a.mean(axis=0), color=INK_2, lw=2.1,
                  label='bt_arc (10k steps, lr 1e\u22124)', zorder=3)

    steps_c = next(iter(clean_c.values()))['step']
    vloss_c = np.vstack([c['vloss'] for c in clean_c.values()])
    vacc_c = np.vstack([c['vacc'] for c in clean_c.values()])
    for c in clean_c.values():
        ax_l.plot(c['step'] / 1000.0, c['vloss'], color=BLUE, lw=1.0, alpha=0.45, zorder=4)
        ax_a.plot(c['step'] / 1000.0, c['vacc'], color=BLUE, lw=1.0, alpha=0.45, zorder=4)
    ax_l.plot(steps_c / 1000.0, vloss_c.mean(axis=0), color=BLUE, lw=2.2,
              label='bt_clean (2k steps, bb 1e\u22125 / head 1e\u22124)', zorder=5)
    ax_a.plot(steps_c / 1000.0, vacc_c.mean(axis=0), color=BLUE, lw=2.2,
              label='bt_clean (2k steps, bb 1e\u22125 / head 1e\u22124)', zorder=5)

    # Mark 2k horizon on both panels
    for ax in axs:
        ax.axvline(2.0, color=BLUE, ls=':', lw=1.0, alpha=0.65, zorder=1)
        ax.set_xlabel('Optimizer step (thousands)')
        ax.set_xlim(0, 10.3 if arc_c else 2.2)
        ax.grid(True, which='major')
        ax.set_axisbelow(True)

    # Left panel: log valid_loss + annotations
    ax_l.set_yscale('log')
    ax_l.set_ylim(8e-5, 10.0)
    ax_l.set_ylabel('Validation ArcFace CE loss (log scale)')
    ax_l.set_title('Validation loss (3 seeds + mean)', loc='left', fontsize=9.5, color=INK_2, pad=8)
    ax_l.legend(loc='upper right', fontsize=8)

    end_c_loss = float(vloss_c[:, -1].mean())
    ax_l.annotate(f'bt_clean end\n(2k: {end_c_loss:.3f})',
                  xy=(2.0, end_c_loss), xytext=(2.8, 0.42),
                  fontsize=8, color=BLUE, fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.0))

    if arc_c:
        # Highlight lowest valid_loss hit by bt_arc (s2040 at step 6500 = 0.00014)
        min_idx = np.unravel_index(np.argmin(vloss_a), vloss_a.shape)
        min_step = float(steps_a[min_idx[1]])
        min_loss = float(vloss_a[min_idx])
        ax_l.scatter([min_step / 1000.0], [min_loss], s=32, color=ORANGE,
                     edgecolor=SURFACE, linewidth=0.8, zorder=6)
        ax_l.annotate(f'bt_arc collapse\n(step {int(min_step)}: {min_loss:.5f})',
                      xy=(min_step / 1000.0, min_loss), xytext=(4.0, 2.2e-4),
                      fontsize=8, color=INK, fontweight='bold',
                      arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.1))

    # Right panel: valid_acc (%) with zoomed inset on 95-100.2%
    ax_a.set_ylim(34, 102)
    ax_a.set_ylabel('Validation 41-class ID accuracy (%)')
    ax_a.set_title('Validation accuracy (with 95\u2013100% zoom)', loc='left', fontsize=9.5, color=INK_2, pad=8)
    ax_a.axhline(100.0, color=INK, ls='--', lw=0.75, alpha=0.45)

    end_c_acc = float(vacc_c[:, -1].mean())
    ax_a.text(1.86, 44, '2k\nhorizon', fontsize=7.6, color=BLUE, ha='right', va='bottom')

    ins = ax_a.inset_axes([0.36, 0.14, 0.61, 0.56])
    ins.set_facecolor(SURFACE)
    for sp in ('top', 'right'):
        ins.spines[sp].set_visible(False)
    for sp in ('bottom', 'left'):
        ins.spines[sp].set_color('#c8c7c2')
        ins.spines[sp].set_linewidth(0.8)
    if arc_c:
        for c in arc_c.values():
            ins.plot(c['step'] / 1000.0, c['vacc'], color=MUTED, lw=0.85, alpha=0.50)
        ins.plot(steps_a / 1000.0, vacc_a.mean(axis=0), color=INK_2, lw=1.8)
    for c in clean_c.values():
        ins.plot(c['step'] / 1000.0, c['vacc'], color=BLUE, lw=0.9, alpha=0.45)
    ins.plot(steps_c / 1000.0, vacc_c.mean(axis=0), color=BLUE, lw=1.9)
    ins.axvline(2.0, color=BLUE, ls=':', lw=0.9, alpha=0.65)
    ins.axhline(100.0, color=INK, ls='--', lw=0.7, alpha=0.45)
    ins.set_xlim(0.5, 10.3 if arc_c else 2.2)
    ins.set_ylim(95.0, 100.35)
    ins.set_yticks([95, 97, 99, 100])
    ins.tick_params(labelsize=7.5)
    ins.grid(True, color=GRID, linewidth=0.6)
    ins.set_axisbelow(True)
    ins.annotate(f'bt_clean: {end_c_acc:.1f}%', xy=(2.0, end_c_acc), xytext=(2.7, 96.4),
                 fontsize=7.5, color=BLUE, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=BLUE, lw=0.9))
    if arc_c:
        end_a_acc = float(vacc_a[:, -1].mean())
        ins.annotate(f'bt_arc: {end_a_acc:.2f}% (hits 100%)',
                     xy=(6.5, 100.0), xytext=(4.3, 97.7),
                     fontsize=7.5, color=INK,
                     arrowprops=dict(arrowstyle='->', color=INK_2, lw=0.9))

    if arc_c:
        assert min_loss < 1e-3 and end_c_loss > 0.05
        title = (f'bt_arc over-trains to {min_loss:.5f} valid loss / 100% ID acc; '
                 f'bt_clean converges cleanly by step 2k ({end_c_loss:.3f} / {end_c_acc:.1f}%)')
    else:
        title = f'bt_clean converges cleanly over 2k steps ({end_c_loss:.3f} valid loss / {end_c_acc:.1f}% acc)'
    fig.suptitle(title, x=0.015, y=1.02, ha='left', fontsize=10.3, fontweight='bold', color=INK)
    fig.tight_layout()
    save(fig, 'fig3_training_curves.png')


def fig4_machine_breakdown():
    clean_s = read_csv(os.path.join(SCORES, 'singles.csv'))
    old_e = read_csv(os.path.join(BT_OLD_SCORES, 'single_eval.csv'))
    sys_rows = read_csv(os.path.join(SCORES, 'systems.csv'))
    if not sys_rows and (not clean_s or not old_e):
        return print('skip fig4 (missing singles.csv / single_eval.csv / systems.csv)')

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 4.6))
    ax_l, ax_r = axs
    x = np.arange(len(MACHINES))
    w = 0.27

    # Left panel: single BEATs eval Δ Amean (bt_clean − bt_arc) per machine for S0, zKp, C1b
    has_left = bool(clean_s and old_e)
    zkp_deltas = {}
    if has_left:
        single_spec = [
            ('S0', 'R0 (CE)', ORANGE),
            ('zKp', "zK'", BLUE),
            ('C1b', 'C1b', AQUA),
        ]
        for idx, (rk, lbl, col) in enumerate(single_spec):
            old_m = next(r for r in old_e if r['run'] == 'mean' and r['rule'] == rk)
            deltas = []
            for m in MACHINES:
                ov = float(old_m[m])
                nv = float(np.mean([float(r['Amean']) for r in clean_s
                                    if r['dataset'] == 'eval' and r['rule'] == rk and r['machine'] == m]))
                deltas.append(nv - ov)
            if rk == 'zKp':
                zkp_deltas = dict(zip(MACHINES, deltas))
            pos = x + (idx - 1) * w
            ax_l.bar(pos, deltas, w, color=col, alpha=0.90, label=lbl, zorder=2)
            txt_col = INK if col == AQUA else col
            for xi, m_name, dv in zip(pos, MACHINES, deltas):
                va = 'bottom' if dv >= -0.05 else 'top'
                off = 0.45 if dv >= -0.05 else -0.45
                dx = -0.02 if (rk == 'zKp' and dv < 0) else (0.04 if (rk == 'C1b' and dv < 0) else 0.0)
                ax_l.text(xi + dx, dv + off, fmt_signed(dv, 1), ha='center', va=va,
                          fontsize=6.9, color=txt_col,
                          fontweight='bold' if (rk == 'zKp' and m_name == 'ToyConveyor') else 'normal')

        ax_l.axhline(0.0, color=INK, lw=0.95, zorder=3)
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(MACH_SHORT, fontsize=8.5)
        ax_l.set_ylim(-5.2, 24.0)
        ax_l.set_ylabel('Eval \u0394 Amean (pts)')
        ax_l.set_title('Single BEATs: bt_clean \u2212 bt_arc (3-seed mean)',
                       loc='left', fontsize=9.5, color=INK_2, pad=8)
        ax_l.legend(loc='upper left', fontsize=8, ncol=3)
        ax_l.grid(axis='y')
        ax_l.set_axisbelow(True)
    else:
        ax_l.text(0.5, 0.5, 'Missing single_eval.csv or singles.csv',
                  transform=ax_l.transAxes, ha='center', va='center', color=INK_2)

    # Right panel: ensemble eval Δ Amean (system − X1f) per machine
    has_right = bool(sys_rows)
    x1f_clean_deltas = {}
    c1b_deltas = {}
    if has_right:
        x1f = {r['machine']: float(r['Amean']) for r in sys_rows
               if r['dataset'] == 'eval' and r['system'] == 'X1f'}
        ens_spec = [
            ('X1f_clean', "X1f_clean (zK')", BLUE),
            ('X1f_clean_S1p', "X1f_clean (S1')", ORANGE),
            ('X1f_clean_C1b', 'X1f_clean (C1b, desc.)', AQUA),
        ]
        for idx, (sys_k, lbl, col) in enumerate(ens_spec):
            deltas = [
                next(float(r['Amean']) for r in sys_rows
                     if r['dataset'] == 'eval' and r['system'] == sys_k and r['machine'] == m) - x1f[m]
                for m in MACHINES
            ]
            if sys_k == 'X1f_clean':
                x1f_clean_deltas = dict(zip(MACHINES, deltas))
            elif sys_k == 'X1f_clean_C1b':
                c1b_deltas = dict(zip(MACHINES, deltas))
            pos = x + (idx - 1) * w
            ax_r.bar(pos, deltas, w, color=col, alpha=0.90, label=lbl, zorder=2)
            txt_col = INK if col == AQUA else col
            for xi, m_name, dv in zip(pos, MACHINES, deltas):
                # Treat -0.0001 (displays as 0.00) as non-negative so it sits cleanly above zero
                is_pos = dv >= -0.005
                va = 'bottom' if is_pos else 'top'
                off = 0.028 if is_pos else -0.032
                dx = 0.0
                if m_name == 'pump' and sys_k == 'X1f_clean_C1b':
                    dx = 0.06
                elif m_name == 'pump' and sys_k == 'X1f_clean_S1p':
                    dx = -0.02
                elif m_name == 'slider' and sys_k == 'X1f_clean_C1b':
                    dx = 0.04
                elif m_name == 'valve' and sys_k == 'X1f_clean_C1b':
                    dx = 0.05
                ax_r.text(xi + dx, dv + off, fmt_signed(dv, 2), ha='center', va=va,
                          fontsize=6.7, color=txt_col,
                          fontweight='bold' if abs(dv) >= 0.22 else 'normal')

        ax_r.axhline(0.0, color=INK, lw=0.95, zorder=3)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(MACH_SHORT, fontsize=8.5)
        ax_r.set_ylim(-1.22, 0.48)
        ax_r.set_ylabel('Eval \u0394 Amean vs X1f (pts)')
        ax_r.set_title('Ensemble: system \u2212 X1f (pooled eval)',
                       loc='left', fontsize=9.5, color=INK_2, pad=8)
        ax_r.legend(loc='lower left', fontsize=7.8, ncol=1)
        ax_r.grid(axis='y')
        ax_r.set_axisbelow(True)
    else:
        ax_r.text(0.5, 0.5, 'Missing systems.csv',
                  transform=ax_r.transAxes, ha='center', va='center', color=INK_2)

    if has_left and has_right:
        assert zkp_deltas['ToyConveyor'] > 3.0 and x1f_clean_deltas['ToyCar'] < -0.8
        title = (f"Eval per-machine \u0394: zK' only beats bt_arc on ToyConveyor "
                 f"({fmt_signed(zkp_deltas['ToyConveyor'], 1)}); ToyCar ({fmt_signed(x1f_clean_deltas['ToyCar'], 2)}) "
                 f"& slider ({fmt_signed(x1f_clean_deltas['slider'], 2)}) drive X1f_clean's loss")
    else:
        title = 'Per-machine eval \u0394 Amean breakdown (single BEATs and ensembles)'
    fig.suptitle(title, x=0.015, y=1.02, ha='left', fontsize=10.1, fontweight='bold', color=INK)
    fig.tight_layout()
    save(fig, 'fig4_machine_breakdown.png')


def fig5_metric_cis_and_lite_compare():
    boot = read_json(os.path.join(SCORES, 'bootstrap.json'))
    if not boot or 'eval' not in boot or 'X1f_clean-X1f' not in boot['eval']:
        return print('skip fig5 (no scores/bootstrap.json)')

    count_boot = read_json(os.path.join(COUNT_SCORES, 'bootstrap.json'))
    router_boot = read_json(os.path.join(ROUTER_SCORES, 'bootstrap.json'))

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.1))
    ax_l, ax_r = axs

    # Panel (a): metric breakdown for X1f_clean − X1f on eval
    pair = boot['eval']['X1f_clean-X1f']
    metrics = [
        ('AUC', 'AUC', BLUE, False),
        ('pAUC', 'pAUC (FPR \u2264 0.1)', ORANGE, True),
        ('mAUC', 'mAUC (min-ID)', BLUE, False),
        ('mean_AUC_pAUC', 'Amean (headline)', BLUE, True),
    ]
    lbl_bbox = dict(facecolor=SURFACE, edgecolor='none', pad=1.2, alpha=0.92)
    y_l = np.arange(len(metrics))[::-1]
    for yi, (mk, lbl, col, is_bold) in zip(y_l, metrics):
        m, lo, hi = pair[mk]
        ax_l.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt='o', color=col,
                      ecolor=col, elinewidth=2.2, capsize=4, markersize=6.5, zorder=4)
        ax_l.text(m, yi + 0.22, fmt_ci((m, lo, hi), 2), ha='center', va='bottom',
                  fontsize=8.0, color=INK if col == AQUA else col,
                  fontweight='bold' if is_bold else 'normal', bbox=lbl_bbox, zorder=5)

    ratio = abs(pair['pAUC'][0] / pair['AUC'][0])
    assert ratio > 3.0
    ax_l.axvline(0.0, color=INK, ls='--', lw=1.0, alpha=0.75, zorder=2)
    ax_l.set_yticks(y_l)
    ax_l.set_yticklabels([lbl for _, lbl, _, _ in metrics], fontsize=8.5)
    ax_l.set_ylim(-0.6, len(metrics) - 0.12)
    ax_l.set_xlim(-0.64, 0.10)
    ax_l.set_xlabel('Eval \u0394 (X1f_clean \u2212 X1f, pts; 95% paired CI)')
    ax_l.set_title(f'(a) Metric decomposition: pAUC carries {ratio:.1f}\u00d7 the AUC drop',
                   loc='left', fontsize=9.5, color=INK_2, pad=8)
    ax_l.grid(axis='x')
    ax_l.set_axisbelow(True)

    # Panel (b): cross-study BEATs alternatives vs incumbent X1f (eval Amean)
    comp = [
        ('X1f_clean (3 bt_clean)\nthis study', pair['mean_AUC_pAUC'], BLUE, 'o'),
    ]
    if 'X1f_clean_lite_B0-X1f' in boot['eval']:
        comp.append(('X1f_clean_lite (1 bt_clean)\nthis study',
                     boot['eval']['X1f_clean_lite_B0-X1f']['mean_AUC_pAUC'], BLUE, 's'))
    if count_boot and 'pairs' in count_boot and 'B0_block-X1f' in count_boot['pairs'].get('eval', {}):
        comp.append(('X1f-lite (1 bt_arc)\nbeats-count',
                     count_boot['pairs']['eval']['B0_block-X1f']['mean_AUC_pAUC'], AQUA, 'D'))
    else:
        print('note fig5 (skipping beats-count X1f-lite; bootstrap.json missing)')
    if router_boot and 'pairs' in router_boot and 'Rstar-X1f' in router_boot['pairs'].get('eval', {}):
        comp.append(('R* (per-machine router)\nbeats-router',
                     router_boot['pairs']['eval']['Rstar-X1f']['mean_AUC_pAUC'], ORANGE, '^'))
    else:
        print('note fig5 (skipping beats-router R*; bootstrap.json missing)')

    y_r = np.arange(len(comp))[::-1]
    for yi, (lbl, ci, col, mk) in zip(y_r, comp):
        m, lo, hi = ci
        mfc = SURFACE if mk == 's' else col
        ax_r.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt=mk, color=col,
                      markerfacecolor=mfc, markeredgewidth=1.6,
                      ecolor=col, elinewidth=2.2, capsize=4, markersize=6.5, zorder=4)
        txt_col = INK if col == AQUA else col
        ax_r.text(m, yi + 0.22, fmt_ci(ci, 2), ha='center', va='bottom',
                  fontsize=8.0, color=txt_col, fontweight='bold', bbox=lbl_bbox, zorder=5)

    ax_r.axvline(0.0, color=INK, ls='--', lw=1.0, alpha=0.75, zorder=2)
    ax_r.text(0.008, -0.45, 'X1f parity', fontsize=7.6, color=INK_2, style='italic', ha='left')
    ax_r.set_yticks(y_r)
    ax_r.set_yticklabels([lbl for lbl, _, _, _ in comp], fontsize=8.3)
    ax_r.set_ylim(-0.6, len(comp) - 0.12)
    ax_r.set_xlim(-0.39, 0.10)
    ax_r.set_xlabel('Eval \u0394 Amean vs X1f (pts; 95% paired CI)')
    ax_r.set_title('(b) Phase-3 BEATs alternatives vs incumbent X1f',
                   loc='left', fontsize=9.5, color=INK_2, pad=8)
    ax_r.grid(axis='x')
    ax_r.set_axisbelow(True)

    title = (f'Paired 95% eval CIs: pAUC ({fmt_signed(pair["pAUC"][0], 2)}) drives '
             f'X1f_clean\u2019s drop; only 1-bt_arc X1f-lite overlaps X1f parity')
    fig.suptitle(title, x=0.015, y=1.02, ha='left', fontsize=10.2, fontweight='bold', color=INK)
    fig.tight_layout()
    save(fig, 'fig5_metric_cis_and_lite_compare.png')


if __name__ == '__main__':
    style()
    fig1_single_compare()
    fig2_ensembles()
    fig3_training_curves()
    fig4_machine_breakdown()
    fig5_metric_cis_and_lite_compare()
