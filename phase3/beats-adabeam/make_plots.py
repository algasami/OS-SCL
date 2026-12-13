"""Figures for phase3/beats-adabeam. Reads committed scores/ only."""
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
MUTED = '#888888'
GRID = '#e4e3df'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
AQUA = '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'figure.facecolor': SURFACE,
        'axes.facecolor': SURFACE,
        'axes.edgecolor': '#cccccc',
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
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


def save(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=180, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print('wrote', out)


def lookup_backend(rows, fam, layer, rule, ds, machine='all'):
    member = 'BEATs_iter3_frozen' if fam == 'frozen' else 'mean'
    for r in rows:
        if (r['family'] == fam and r['layer'] == layer and r['rule'] == rule
                and r['member'] == member and r['dataset'] == ds and r['machine'] == machine):
            return {k: float(r[k]) for k in ('AUC', 'pAUC', 'mAUC', 'Amean', 'AUC_perID', 'pAUC_perID', 'Amean_perID')}
    raise KeyError((fam, layer, rule, ds, machine))


def lookup_ens(rows, sysname, ds, machine='all'):
    for r in rows:
        if r['system'] == sysname and r['dataset'] == ds and r['machine'] == machine:
            return {k: float(r[k]) for k in ('AUC', 'pAUC', 'mAUC', 'Amean', 'AUC_perID', 'pAUC_perID', 'Amean_perID')}
    raise KeyError((sysname, ds, machine))


def fig1_headline():
    b_rows = read_csv(os.path.join(SCORES, 'backends.csv'))
    e_rows = read_csv(os.path.join(SCORES, 'ensembles.csv'))
    dec = read_json(os.path.join(SCORES, 'decisions.json'))
    boot = read_json(os.path.join(SCORES, 'bootstrap.json'))
    if not (b_rows and e_rows and dec and boot):
        return print('skip fig1 (missing Stage B scores)')

    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={'width_ratios': [1.05, 1.15]})

    # Left: Single BEATs headline (dev vs eval pooled Amean, stacked per-ID label inside eval bar)
    ax = axs[0]
    singles = [
        ('frozen\nL12 B6\n(0 train)', ('frozen', 'L12', 'B6_adabeam_k5')),
        ('bt_clean\nzK\' (ref)', ('bt_clean', 'L12', 'zKp_ref')),
        ('bt_arc\nzK\' (ref)', ('bt_arc', 'L12', 'zKp_ref')),
        ('bt_clean\nL12 B6', ('bt_clean', 'L12', 'B6_adabeam_k5')),
        ('bt_arc*\nLmulti B6', ('bt_arc', 'Lmulti', 'B6_adabeam_k5')),
    ]
    x = np.arange(len(singles))
    w = 0.37
    d_vals = [lookup_backend(b_rows, *k, 'dev')['Amean'] for _, k in singles]
    e_vals = [lookup_backend(b_rows, *k, 'eval')['Amean'] for _, k in singles]
    e_pids = [lookup_backend(b_rows, *k, 'eval')['Amean_perID'] for _, k in singles]

    ax.bar(x - w / 2, d_vals, w, color=BLUE, label='dev (pooled)')
    ax.bar(x + w / 2, e_vals, w, color=ORANGE, label='eval (pooled; inside: per-ID)')
    x1f_ev = lookup_ens(e_rows, 'E0_X1f', 'eval')['Amean']
    ax.axhline(x1f_ev, color=INK, ls='--', lw=0.95, alpha=0.65)
    ax.text(-0.38, x1f_ev + 0.25, f'X1f 15-net eval ({x1f_ev:.2f})', fontsize=7.8, color=INK)

    for i, (dv, ev, ep) in enumerate(zip(d_vals, e_vals, e_pids)):
        ax.text(i - w / 2, dv + 0.22, f'{dv:.2f}', ha='center', va='bottom', fontsize=7.6, color=BLUE)
        ax.text(i + w / 2, ev + 0.22, f'{ev:.2f}', ha='center', va='bottom', fontsize=7.8,
                color=ORANGE, fontweight='bold' if i == 4 else 'normal')
        ax.text(i + w / 2, ev - 0.45, f'per-ID\n{ep:.2f}', ha='center', va='top', fontsize=6.6,
                color='white', fontweight='bold', linespacing=1.05)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in singles], fontsize=8.2)
    ax.set_ylim(84.5, 98.4)
    ax.set_ylabel('Amean (%)')
    ax.set_title('Single BEATs: D1 passes (+3.60 [+3.17, +4.02] eval)', loc='left', fontsize=9.3, color=INK_2)
    ax.legend(loc='upper left', fontsize=7.9)
    ax.grid(axis='y')
    ax.set_axisbelow(True)

    # Right: Ensemble eval & dev comparison
    ax = axs[1]
    ens_order = [
        ('GS12f', 'GS12f\n(0 B)'),
        ('E3_frozen_adabeam', 'E3 frozen\n(1 B, 0 tr)'),
        ('E5_hybrid_lite', 'E5 lite\n(2 B)'),
        ('E0_X1f', 'E0 X1f\n(3 B, ref)'),
        ('E4_hybrid_arc_frozen', 'E4 hybrid\n(4 B)'),
        ('E1_arc_adabeam', 'E1 arc*\n(3 B)'),
        ('E2_clean_adabeam', 'E2 clean\n(3 B, desc)'),
    ]
    xe = np.arange(len(ens_order))
    ed = [lookup_ens(e_rows, k, 'dev')['Amean'] for k, _ in ens_order]
    ee = [lookup_ens(e_rows, k, 'eval')['Amean'] for k, _ in ens_order]
    ax.bar(xe - w / 2, ed, w, color=BLUE, label='dev (pooled)')
    ax.bar(xe + w / 2, ee, w, color=ORANGE, label='eval (pooled)')
    ax.axhline(x1f_ev, color=INK, ls='--', lw=0.95, alpha=0.65, zorder=2)

    lbl_bg = dict(facecolor=SURFACE, edgecolor='none', pad=0.6, alpha=0.85)
    for i, (k, _) in enumerate(ens_order):
        ax.text(i - w / 2, ed[i] + 0.028, f'{ed[i]:.2f}', ha='center', va='bottom', fontsize=7.2,
                color=BLUE, bbox=lbl_bg if abs(ed[i] - x1f_ev) < 0.08 else None, zorder=4)
        ax.text(i + w / 2, ee[i] + 0.028, f'{ee[i]:.2f}', ha='center', va='bottom', fontsize=7.4,
                color=ORANGE, fontweight='bold' if k == 'E1_arc_adabeam' else 'normal',
                bbox=lbl_bg if abs(ee[i] - x1f_ev) < 0.06 else None, zorder=4)

    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, lbl in ens_order], fontsize=7.8)
    ax.set_ylim(94.85, 96.05)
    ax.set_ylabel('Amean (%)')
    ax.set_title('Ensembles: D2 passes (E1 +0.20 [+0.11, +0.29] eval vs X1f)', loc='left', fontsize=9.3, color=INK_2)
    ax.legend(loc='upper left', fontsize=7.9)
    ax.grid(axis='y')
    ax.set_axisbelow(True)

    d1_ev = dec['D1']['eval_Amean']
    d1_pid = dec['D1']['eval_Amean_perID']
    d2_ev = dec['D2']['eval_Amean']
    assert d1_ev > x1f_ev and d2_ev > x1f_ev
    fig.suptitle(
        f'AdaBEAM + multi-layer k=5 lifts single BEATs to {d1_ev:.2f} ({d1_pid:.2f} per-ID) and upgrades X1f to {d2_ev:.2f} eval',
        x=0.015, ha='left', fontsize=10.5, fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, 'fig1_headline_single_and_ens.png')


def fig2_layer_scan():
    l_rows = read_csv(os.path.join(SCORES, 'layers.csv'))
    if not l_rows:
        return print('skip fig2 (no layers.csv)')

    layers = ['L6', 'L8', 'L10', 'L12', 'Lmulti']
    x = np.arange(len(layers))
    fams = [
        ('bt_arc', 'bt_arc (10k, 3-seed)', BLUE, 'o'),
        ('bt_clean', 'bt_clean (2k, 3-seed)', ORANGE, 's'),
        ('frozen', 'frozen BEATs_iter3 (0 train)', AQUA, '^'),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2), sharey=True)
    for ax, ds in zip(axs, ('dev', 'eval')):
        for fam, label, col, mk in fams:
            mem = 'BEATs_iter3_frozen' if fam == 'frozen' else 'mean'
            vals = [
                next(float(r['Amean']) for r in l_rows
                     if r['family'] == fam and r['layer'] == lc and r['member'] == mem
                     and r['dataset'] == ds and r['machine'] == 'all')
                for lc in layers
            ]
            ax.plot(x, vals, marker=mk, lw=2.0, ms=6.2, color=col, label=label)
            for i, v in enumerate(vals):
                txt_col = INK if col == AQUA else col
                if fam == 'bt_arc':
                    dx, dy, va = 0.0, 0.45, 'bottom'
                elif fam == 'frozen':
                    dx, dy, va = 0.0, -0.55, 'top'
                else:  # bt_clean
                    if i == 0:
                        dx, dy, va = 0.22, -0.10, 'center'
                    elif i == 4 or (ds == 'eval' and i == 3):
                        dx, dy, va = 0.0, -0.55, 'top'
                    else:
                        dx, dy, va = 0.0, 0.45, 'bottom'
                ax.text(i + dx, v + dy, f'{v:.2f}', ha='left' if dx > 0 else 'center', va=va,
                        fontsize=7.6, color=txt_col, fontweight='bold' if (fam == 'bt_arc' and i == 4) else 'normal')
        ax.set_xticks(x)
        ax.set_xticklabels(layers, fontsize=8.8)
        ax.set_xlim(-0.35, 4.35)
        ax.set_ylim(81.8, 97.6)
        ax.set_title(f'{ds} set (BEAM mean + ratio LDN, pooled Amean)', loc='left', fontsize=9.3, color=INK_2)
        ax.grid(axis='y')
        ax.set_axisbelow(True)

    axs[0].set_ylabel('Single BEATs Amean (%)')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.985, 0.92), ncol=3, fontsize=8.2)
    fig.suptitle(
        'Part 1 layer scan: Lmulti peaks on bt_arc (94.33 dev / 95.55 eval; L10 > L12 on eval), while frozen & bt_clean peak at L12',
        x=0.015, ha='left', fontsize=10.1, fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    save(fig, 'fig2_layer_scan.png')


def fig3_backend_ablation():
    b_rows = read_csv(os.path.join(SCORES, 'backends.csv'))
    if not b_rows:
        return print('skip fig3 (no backends.csv)')

    rules = [
        ('B0_global', 'B0\nglob'),
        ('B1_global_ldn', 'B1\n+LDN'),
        ('B2_beam_mean', 'B2\nBEAM\nmean'),
        ('B3_beam_max', 'B3\nBEAM\nmax'),
        ('B4_dmm_mean', 'B4\nDMM\nmean'),
        ('B5_dmm_max', 'B5\nDMM\nmax'),
        ('B6_adabeam_k5', 'B6*\nDMM\nk=5'),
        ('B7_adabeam_diff', 'B7\ndiff\nLDN'),
        ('B8_adabeam_center', 'B8\ncenter'),
        ('B9_adabeam_plus_zKp', 'B9\n+zK\''),
    ]
    x = np.arange(len(rules))
    series = [
        ('bt_arc', 'Lmulti', 'bt_arc (Lmulti)', BLUE, 'o'),
        ('bt_clean', 'L12', 'bt_clean (L12)', ORANGE, 's'),
        ('frozen', 'L12', 'frozen (L12)', AQUA, '^'),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.5), sharey=True)
    for ax, ds in zip(axs, ('dev', 'eval')):
        zk_arc = lookup_backend(b_rows, 'bt_arc', 'L12', 'zKp_ref', ds)['Amean']
        ax.axhline(zk_arc, color=MUTED, ls='--', lw=1.0, zorder=1)
        ax.text(4.65 if ds == 'dev' else 4.0, zk_arc - 0.55 if ds == 'dev' else zk_arc - 0.65,
                f'bt_arc zK\' baseline ({zk_arc:.2f})', fontsize=7.6, color=INK_2, ha='center', va='top',
                bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.6, alpha=0.85))

        for fam, layer, lbl, col, mk in series:
            xs, ys = [], []
            for i, (rk, _) in enumerate(rules):
                if fam == 'frozen' and rk == 'B9_adabeam_plus_zKp':
                    continue
                xs.append(i)
                ys.append(lookup_backend(b_rows, fam, layer, rk, ds)['Amean'])
            ax.plot(xs, ys, marker=mk, lw=1.9, ms=5.8, color=col, label=lbl, zorder=3)
            for xi, yi in zip(xs, ys):
                if xi in (0, 2, 6, 8, 9):
                    txt_col = INK if col == AQUA else col
                    if fam == 'bt_arc':
                        if ds == 'eval' and xi == 9:
                            dy, va = -0.80, 'top'
                        else:
                            dy, va = 0.55, 'bottom'
                    elif fam == 'bt_clean':
                        if ds == 'eval' and xi == 9:
                            dy, va = 0.55, 'bottom'
                        elif xi in (0, 2, 6, 8, 9):
                            dy, va = -0.80, 'top'
                        else:
                            dy, va = 0.55, 'bottom'
                    else:
                        dy, va = (-0.80, 'top') if xi in (0, 8) else (0.55, 'bottom')
                    ax.text(xi, yi + dy, f'{yi:.1f}', ha='center', va=va, fontsize=7.4,
                            color=txt_col, fontweight='bold' if xi == 6 else 'normal')

        ax.axvspan(5.6, 6.4, color=GRID, alpha=0.55, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in rules], fontsize=7.7)
        ax.set_ylim(71.5, 98.5)
        ax.set_title(f'{ds} set (pooled Amean)', loc='left', fontsize=9.3, color=INK_2)
        ax.grid(axis='y')
        ax.set_axisbelow(True)

    axs[0].set_ylabel('Single BEATs Amean (%)')
    axs[0].legend(loc='lower right', fontsize=8.1)
    fig.suptitle(
        'Part 2 ablation: ratio LDN + sub-band BEAM + k=5 DMM (B6) wins 3/3 families; diff LDN, centering & +zK\' all hurt',
        x=0.015, ha='left', fontsize=10.2, fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, 'fig3_backend_ablation.png')


def fig4_per_machine():
    b_rows = read_csv(os.path.join(SCORES, 'backends.csv'))
    e_rows = read_csv(os.path.join(SCORES, 'ensembles.csv'))
    if not (b_rows and e_rows):
        return print('skip fig4 (missing Stage B CSVs)')

    x = np.arange(len(MACH))
    w = 0.27
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.4))

    # Left: Eval single BEATs by machine (zKp_ref vs frozen B6 vs bt_arc Lmulti B6)
    ax = axs[0]
    v_ref = [lookup_backend(b_rows, 'bt_arc', 'L12', 'zKp_ref', 'eval', m)['Amean'] for m in MACH]
    v_frz = [lookup_backend(b_rows, 'frozen', 'L12', 'B6_adabeam_k5', 'eval', m)['Amean'] for m in MACH]
    v_new = [lookup_backend(b_rows, 'bt_arc', 'Lmulti', 'B6_adabeam_k5', 'eval', m)['Amean'] for m in MACH]
    ax.bar(x - w, v_ref, w, color=MUTED, label='bt_arc zK\' (ref)')
    ax.bar(x, v_frz, w, color=AQUA, label='frozen L12 B6 (0 train)')
    ax.bar(x + w, v_new, w, color=BLUE, label='bt_arc Lmulti B6*')
    for i in range(len(MACH)):
        ax.text(i - w, v_ref[i] + 0.45, f'{v_ref[i]:.1f}', ha='center', va='bottom', fontsize=6.9, color=INK_2)
        ax.text(i, v_frz[i] + 0.45, f'{v_frz[i]:.1f}', ha='center', va='bottom', fontsize=6.9, color=INK)
        ax.text(i + w, v_new[i] + 0.45, f'{v_new[i]:.1f}', ha='center', va='bottom', fontsize=7.2,
                color=BLUE, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(MACH, fontsize=8.6)
    ax.set_ylim(70, 106.5)
    ax.set_ylabel('Eval Amean (%)')
    ax.set_title('Single BEATs eval by machine (6/6 improved; ToyConveyor +11.95)', loc='left', fontsize=9.1, color=INK_2)
    ax.legend(loc='upper center', ncol=3, fontsize=7.6, columnspacing=1.0, handletextpad=0.4)
    ax.grid(axis='y')
    ax.set_axisbelow(True)

    # Right: Ensemble delta E1_arc_adabeam - E0_X1f on dev & eval by machine
    ax = axs[1]
    w2 = 0.35
    dd = [lookup_ens(e_rows, 'E1_arc_adabeam', 'dev', m)['Amean']
          - lookup_ens(e_rows, 'E0_X1f', 'dev', m)['Amean'] for m in MACH]
    de = [lookup_ens(e_rows, 'E1_arc_adabeam', 'eval', m)['Amean']
          - lookup_ens(e_rows, 'E0_X1f', 'eval', m)['Amean'] for m in MACH]
    ax.bar(x - w2 / 2, dd, w2, color=BLUE, label='dev Δ')
    ax.bar(x + w2 / 2, de, w2, color=ORANGE, label='eval Δ')
    ax.axhline(0, color=INK, lw=0.9)
    for i in range(len(MACH)):
        ax.text(i - w2 / 2, dd[i] + (0.04 if dd[i] >= 0 else -0.05), ufmt(dd[i]),
                ha='center', va='bottom' if dd[i] >= 0 else 'top', fontsize=7.4, color=BLUE)
        ax.text(i + w2 / 2, de[i] + (0.04 if de[i] >= 0 else -0.05), ufmt(de[i]),
                ha='center', va='bottom' if de[i] >= 0 else 'top', fontsize=7.4, color=ORANGE,
                fontweight='bold' if MACH[i] == 'ToyConveyor' else 'normal')
    ax.set_xticks(x)
    ax.set_xticklabels(MACH, fontsize=8.6)
    ax.set_ylim(-0.55, 1.48)
    ax.set_ylabel('Δ Amean vs E0_X1f (pts)')
    ax.set_title('E1_arc_adabeam − E0_X1f by machine (ToyConveyor +1.12 / +1.15)', loc='left', fontsize=9.1, color=INK_2)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(axis='y')
    ax.set_axisbelow(True)

    fig.suptitle(
        'Per-machine breakdown: AdaBEAM breaks the ToyConveyor bottleneck on both single BEATs (+11.95) and X1f (+1.15)',
        x=0.015, ha='left', fontsize=10.2, fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, 'fig4_per_machine_breakdown.png')


def fig5_pareto_and_literature():
    b_rows = read_csv(os.path.join(SCORES, 'backends.csv'))
    e_rows = read_csv(os.path.join(SCORES, 'ensembles.csv'))
    if not (b_rows and e_rows):
        return print('skip fig5 (missing Stage B CSVs)')

    s_arc = lookup_backend(b_rows, 'bt_arc', 'Lmulti', 'B6_adabeam_k5', 'eval')
    s_clean = lookup_backend(b_rows, 'bt_clean', 'L12', 'B6_adabeam_k5', 'eval')
    s_zkp = lookup_backend(b_rows, 'bt_arc', 'L12', 'zKp_ref', 'eval')
    e_gs = lookup_ens(e_rows, 'GS12f', 'eval')
    e_x1f = lookup_ens(e_rows, 'E0_X1f', 'eval')
    e_e1 = lookup_ens(e_rows, 'E1_arc_adabeam', 'eval')
    e_e3 = lookup_ens(e_rows, 'E3_frozen_adabeam', 'eval')
    e_e5 = lookup_ens(e_rows, 'E5_hybrid_lite', 'eval')
    e_e4 = lookup_ens(e_rows, 'E4_hybrid_arc_frozen', 'eval')

    fig, axs = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={'width_ratios': [1.12, 1.05]})

    # Left: Accuracy vs Compute (GFLOPs/clip, eval pooled Amean) with non-overlapping leader callouts
    ax = axs[0]
    pf_x = [13.51, 54.73, 99.00]
    pf_y = [94.37, e_gs['Amean'], s_arc['Amean']]
    ax.plot(pf_x, pf_y, color=BLUE, ls=':', lw=1.4, alpha=0.8, zorder=1)

    pts = [
        # (gf, yv, label, col, mk, tx, ty, ha)
        (13.51, 94.37, f'C1ᵀ (1 FS, 94.37)', MUTED, 's', 28, 94.15, 'left'),
        (54.73, e_gs['Amean'], f'GS12f (12 FS, {e_gs["Amean"]:.2f})', MUTED, 'D', 70, 94.75, 'left'),
        (99.00, s_zkp['Amean'], f'bt_arc zK\' (1 B, {s_zkp["Amean"]:.2f})', MUTED, 'o', 115, 92.22, 'left'),
        (99.00, s_clean['Amean'], f'bt_clean L12 B6 (1 B, {s_clean["Amean"]:.2f})', ORANGE, 's', 135, 95.88, 'left'),
        (99.00, s_arc['Amean'], f'bt_arc Lmulti B6* (1 B, {s_arc["Amean"]:.2f})', BLUE, '*', 125, 96.24, 'left'),
        (153.73, e_e3['Amean'], f'E3 frozen (1 B, 0 tr, {e_e3["Amean"]:.2f})', AQUA, '^', 168, 94.28, 'left'),
        (252.73, e_e5['Amean'], f'E5 lite (2 B, {e_e5["Amean"]:.2f})', AQUA, 'v', 252, 94.68, 'center'),
        (351.72, e_x1f['Amean'], f'E0 X1f (15 nets, {e_x1f["Amean"]:.2f})', INK, 'o', 352, 93.85, 'center'),
        (351.72, e_e1['Amean'], f'E1 arc_adabeam* (15 nets, {e_e1["Amean"]:.2f})', BLUE, 'D', 470, 96.18, 'right'),
        (450.72, e_e4['Amean'], f'E4 hybrid (16 nets, {e_e4["Amean"]:.2f})', ORANGE, '^', 470, 94.88, 'right'),
    ]
    arrow = dict(arrowstyle='-', color='#aaaaaa', lw=0.75, shrinkA=2, shrinkB=4)
    for gf, yv, lbl, col, mk, tx, ty, ha in pts:
        ms = 12 if mk == '*' else 7
        ax.scatter([gf], [yv], color=col, marker=mk, s=ms ** 2, zorder=4, edgecolors='white', linewidths=0.5)
        tcol = INK if col in (AQUA, MUTED) else col
        ax.annotate(lbl, xy=(gf, yv), xytext=(tx, ty), textcoords='data',
                    fontsize=7.4, color=tcol, ha=ha, va='center',
                    fontweight='bold' if '*' in lbl else 'normal',
                    arrowprops=arrow if abs(tx - gf) > 18 or abs(ty - yv) > 0.18 else None)

    ax.set_xlim(-5, 480)
    ax.set_ylim(91.9, 96.55)
    ax.set_xlabel('Forward compute (GFLOPs / 10 s clip)')
    ax.set_ylabel('Eval pooled Amean (%)')
    ax.set_title('Compute Pareto: 1 BEATs AdaBEAM net (99 GF) dominates 15-net ensembles', loc='left', fontsize=9.0, color=INK_2)
    ax.grid(True)
    ax.set_axisbelow(True)

    # Right: Per-ID eval Amean vs published external-pretraining literature (RESULTS.md)
    ax = axs[1]
    lit = [
        ('AnoPatch (BEATs FT)', 94.28, MUTED),
        ('ours: C1ᵀ (from scratch)', 94.39, MUTED),
        ('ours: GS12f (from scratch)', 94.80, MUTED),
        ('BEATs + multi-branch LoRA', 95.01, MUTED),
        ('ours: X1f (15 nets, inc.)', e_x1f['Amean_perID'], INK),
        ('ours: E1_arc_adabeam* (15 nets)', e_e1['Amean_perID'], BLUE),
        ('PerMix-BEATs (3 seeds)', 95.58, MUTED),
        ('ours: bt_clean L12 B6 (1 net)', s_clean['Amean_perID'], ORANGE),
        ('ours: bt_arc Lmulti B6* (1 net)', s_arc['Amean_perID'], BLUE),
        ('AdaBEAM (TASLP, 5 trials)', 96.20, INK),
    ]
    y = np.arange(len(lit))
    vals = [v for _, v, _ in lit]
    cols = [c for _, _, c in lit]
    ax.barh(y, vals, height=0.62, color=cols, alpha=0.9)
    for i, (lbl, v, c) in enumerate(lit):
        ax.text(v + 0.04, i, f'{v:.2f}', va='center', ha='left', fontsize=7.8,
                color=INK if c == MUTED else c, fontweight='bold' if '*' in lbl or 'AdaBEAM' in lbl else 'normal')
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for lbl, _, _ in lit], fontsize=8.0)
    ax.set_xlim(93.8, 96.65)
    ax.set_xlabel('Eval per-ID Amean (%, literature convention)')
    ax.set_title('Per-ID eval vs published BEATs systems (DCASE 2020)', loc='left', fontsize=9.0, color=INK_2)
    ax.grid(axis='x')
    ax.set_axisbelow(True)

    fig.suptitle(
        f'Single bt_arc Lmulti B6 hits {s_arc["Amean_perID"]:.2f} per-ID eval (beating PerMix-BEATs 95.58 & X1f 95.35 at 28% FLOPs)',
        x=0.015, ha='left', fontsize=10.2, fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, 'fig5_pareto_and_literature.png')


if __name__ == '__main__':
    style()
    fig1_headline()
    fig2_layer_scan()
    fig3_backend_ablation()
    fig4_per_machine()
    fig5_pareto_and_literature()
