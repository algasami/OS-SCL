"""Figures for ablation/mixed-ensemble. Reads scores/ only; skips a figure whose inputs are missing.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Palette (max 3 categorical slots + achromatic baselines):
  fig1/fig2/fig3/fig5: `aug` only = blue, mixed types = orange, plain/old baselines = achromatic
                       (dark grey fast-recipe plain, light grey old-recipe).
  fig4 (dev vs eval): dev = blue, eval = orange, E2′[relu8] baseline = achromatic zero line.
"""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#eb6834'
PAPER = {'dev_AUC': 95.71, 'dev_pAUC': 90.23, 'dev_mAUC': 91.23,
         'dev_mean_AUC_pAUC': (95.71 + 90.23) / 2, 'eval_mean_AUC_pAUC': 93.22}
KIND = {'P4': INK_2, 'A8': BLUE, 'PA12': ORANGE, 'F20': ORANGE, 'ALL32': ORANGE, 'N4': MUTED, 'relu8': MUTED,
        'hom4_plain': INK_2, 'hom4_aug': BLUE, 'hom4_old': MUTED, 'mix4_PAGE': ORANGE, 'mix4_PGE+P': ORANGE,
        'hom8_aug': BLUE, 'hom8_old': MUTED, 'mix8_PAGE': ORANGE}
LABEL = {'P4': 'P4  plain ×4', 'A8': 'A8  aug ×8', 'PA12': 'PA12  plain+aug', 'F20': 'F20  all fast-recipe',
         'ALL32': 'ALL32  everything', 'N4': 'N4  old ×4 (adopted)', 'relu8': 'relu8  old ×8 (bar)'}
SYSTEMS = ['P4', 'A8', 'PA12', 'F20', 'ALL32', 'N4', 'relu8']
CANDIDATES = ['P4', 'A8', 'PA12', 'F20', 'ALL32']
FAMILIES = [('hom4_plain', 'plain'), ('hom4_old', 'old'), ('hom4_aug', 'aug'), ('mix4_PGE+P', 'mix, no aug'),
            ('mix4_PAGE', 'mix P+A+G+E'), ('hom8_old', 'old'), ('hom8_aug', 'aug'), ('mix8_PAGE', 'mix P+A+G+E')]
WEAK = ['ToyCar', 'ToyConveyor', 'pump']

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(v, decimals=2):
    return f'{v:+.{decimals}f}'.replace('-', '−')


def read(name):
    p = os.path.join(SCORES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def read_json(name):
    p = os.path.join(SCORES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        return json.load(f)


def systems(ds):
    r = read(f'systems_{ds}.csv')
    if not r:
        return None
    out = {}
    for x in r:
        d = out.setdefault(x['system'], {})
        if x['scope'] == 'overall':
            d.update({k: float(x[k]) for k in ('AUC', 'pAUC', 'mAUC', 'mean_AUC_pAUC')})
        else:
            d[x['scope']] = float(x['AUC'])
    return out


def families(ds):
    r = read(f'combos_{ds}.csv')
    if not r:
        return None
    out = {}
    for x in r:
        out.setdefault(x['family'], {})[(x['scope'], x['metric'])] = (float(x['mean']), float(x['p05']),
                                                                      float(x['p95']))
    return out


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + name)


# ------------------------------------------------- fig1: the dev ranking against the eval ranking
def fig1_ladder():
    s = {ds: systems(ds) for ds in ('dev', 'eval')}
    if not all(s.values()):
        print('skip fig1_ladder: needs systems_dev.csv and systems_eval.csv')
        return
    boot = read_json('bootstrap_eval.json') or {}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    y = np.arange(len(SYSTEMS))[::-1]
    for ax, ds in zip(axes, ('dev', 'eval')):
        bar = s[ds]['relu8']['mean_AUC_pAUC']
        ax.axvline(bar, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for yi, n in zip(y, SYSTEMS):
            v = s[ds][n]['mean_AUC_pAUC']
            ax.plot([bar, v], [yi, yi], color=KIND[n], lw=1.2, alpha=0.5, zorder=2)
            ax.scatter([v], [yi], s=50, color=KIND[n], edgecolor=SURFACE, lw=1.2, zorder=3)
            txt = f'{v:.2f}' + (f'  ({fmt_signed(v - bar)})' if n != 'relu8' else '')
            if ds == 'eval' and n in boot:
                lo, hi = boot[n]['mean_AUC_pAUC'][1:]
                txt += f' [{fmt_signed(lo)}, {fmt_signed(hi)}]'
            ax.annotate(txt, (max(v, bar), yi), xytext=(8, 0), textcoords='offset points', va='center',
                        fontsize=7.5, color=INK)
        ax.set_title(f'{ds} set: mean(AUC, pAUC), E2′', loc='left', fontsize=9.5)
        ax.grid(axis='x')
        lo = min(s[ds][n]['mean_AUC_pAUC'] for n in SYSTEMS)
        hi = max(s[ds][n]['mean_AUC_pAUC'] for n in SYSTEMS)
        ax.set_xlim(lo - 0.15, hi + 0.78)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[n] for n in SYSTEMS])
    a8_dev = s['dev']['A8']['mean_AUC_pAUC'] - s['dev']['relu8']['mean_AUC_pAUC']
    a8_eval = s['eval']['A8']['mean_AUC_pAUC'] - s['eval']['relu8']['mean_AUC_pAUC']
    best = max(SYSTEMS, key=lambda n: s['eval'][n]['mean_AUC_pAUC'])
    assert a8_dev > 1.0 and a8_eval > 0.25 and best == 'F20'
    fig.suptitle(f'The dev pick A8 leads relu8 by {fmt_signed(a8_dev)} '
                 f'on dev and {fmt_signed(a8_eval)} on eval; best on eval: {best}', x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.03, 'Dashed = E2′[relu8], the bar. Eval brackets: paired clip-bootstrap 95% vs relu8. '
             'Blue = aug only, orange = mixed types, grey = one plain type (dark: fast recipe, light: old).',
             fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig1_ladder.png')


# ------------------------------------------------- fig2: size-matched families
def fig2_families():
    f = {ds: families(ds) for ds in ('dev', 'eval')}
    if not all(f.values()):
        print('skip fig2_families: needs combos_dev.csv and combos_eval.csv')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.array([0, 1, 2, 3, 4, 5.6, 6.6, 7.6])
    for ax, ds in zip(axes, ('dev', 'eval')):
        for xi, (fam, lab) in zip(x, FAMILIES):
            m, lo, hi = f[ds][fam][('overall', 'mean_AUC_pAUC')]
            ax.plot([xi, xi], [lo, hi], color=KIND[fam], lw=1.4, zorder=2)
            ax.scatter([xi], [m], s=46, color=KIND[fam], edgecolor=SURFACE, lw=1.2, zorder=3)
            ax.annotate(f'{m:.2f}', (xi, hi), xytext=(0, 4), textcoords='offset points', ha='center',
                        fontsize=7.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in FAMILIES], rotation=35, ha='right')
        ax.axvline(4.8, color=GRID, lw=0.8)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.12 * (ymax - ymin))
        top = ax.get_ylim()[1]
        ax.text(2, top, '4 members', ha='center', va='top', fontsize=8, color=INK_2)
        ax.text(6.6, top, '8 members', ha='center', va='top', fontsize=8, color=INK_2)
        ax.grid(axis='y')
        ax.set_title(f'{ds} set', loc='left', fontsize=9.5)
    axes[0].set_ylabel('mean(AUC, pAUC), E2′ (%)')
    d4 = f['eval']['mix4_PAGE'][('overall', 'mean_AUC_pAUC')][0] - max(
        f['eval']['hom4_aug'][('overall', 'mean_AUC_pAUC')][0], f['eval']['hom4_plain'][('overall', 'mean_AUC_pAUC')][0])
    d8 = f['eval']['mix8_PAGE'][('overall', 'mean_AUC_pAUC')][0] - f['eval']['hom8_aug'][('overall', 'mean_AUC_pAUC')][0]
    assert d4 < 0.20 and d8 < 0.20
    fig.suptitle(f'Same size, mixed vs one type: on eval, mixing is {fmt_signed(d4)} at 4 members and {fmt_signed(d8)} at 8 '
                 f'(D1 needs +0.20)', x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.08, 'Dot = mean over member combinations; line = 5–95% across combinations (which models '
             'were picked), not test-set noise.', fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig2_families.png')


# ------------------------------------------------- fig3: the weak categories
def fig3_weak():
    s = {ds: systems(ds) for ds in ('dev', 'eval')}
    if not all(s.values()):
        print('skip fig3_weak: needs systems_dev.csv and systems_eval.csv')
        return
    show = ['P4', 'A8', 'F20', 'ALL32', 'relu8']
    fig, axes = plt.subplots(1, len(WEAK), figsize=(10.5, 3.6))
    w = 0.16
    for ax, m in zip(axes, WEAK):
        for i, n in enumerate(show):
            vals = [s['dev'][n][m], s['eval'][n][m]]
            xs = np.arange(2) + (i - (len(show) - 1) / 2) * w
            # F20 and ALL32 are both mixed (orange): ALL32 is drawn hollow-hatched to tell them apart
            hollow = n == 'ALL32'
            ax.bar(xs, vals, width=w - 0.02, color=SURFACE if hollow else KIND[n], edgecolor=KIND[n],
                   hatch='////' if hollow else None, lw=1.0, alpha=0.55 if n == 'relu8' else 1.0,
                   label=LABEL[n].split('  ')[0], zorder=2)
        allv = [s[ds][n][m] for ds in ('dev', 'eval') for n in show]
        ax.set_ylim(min(allv) - 1.0, max(allv) + 0.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['dev', 'eval'])
        ax.grid(axis='y')
        ax.set_title(m, loc='left', fontsize=9.5)
    axes[0].set_ylabel('machine AUC, E2′ (%)')
    axes[-1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=8)
    assert s['eval']['A8']['ToyConveyor'] > s['eval']['F20']['ToyConveyor']
    assert s['eval']['A8']['ToyCar'] < s['eval']['relu8']['ToyCar'] < s['eval']['F20']['ToyCar']
    fig.suptitle('aug-only A8 is best on ToyConveyor but worst on eval ToyCar; mixing repairs ToyCar; '
                 'eval pump barely moves', x=0.02, ha='left', fontsize=10.5)
    fig.tight_layout()
    save(fig, 'fig3_weak.png')


# ------------------------------------------------- fig4: paired-bootstrap metric decomposition
def fig4_metric_decomposition():
    s = {ds: systems(ds) for ds in ('dev', 'eval')}
    b = {ds: read_json(f'bootstrap_{ds}.json') for ds in ('dev', 'eval')}
    if not all(s.values()) or not all(b.values()):
        print('skip fig4_metric_decomposition: needs systems_{dev,eval}.csv and bootstrap_{dev,eval}.json')
        return

    metrics = [
        ('AUC', 'AUC'),
        ('pAUC', 'pAUC'),
        ('mAUC', 'mAUC'),
        ('mean_AUC_pAUC', 'mean(AUC, pAUC)'),
    ]
    row_labels = {
        'P4': 'P4  plain ×4',
        'A8': 'A8  aug ×8 (dev pick)',
        'PA12': 'PA12  plain+aug',
        'F20': 'F20  all fast (best eval)',
        'ALL32': 'ALL32  all 32',
    }

    # Assertions backing the headline claim
    assert b['eval']['A8']['AUC'][1] < 0 < b['eval']['A8']['AUC'][2]
    assert b['eval']['A8']['mAUC'][1] < 0 < b['eval']['A8']['mAUC'][2]
    assert b['eval']['A8']['pAUC'][1] > 0 and b['eval']['A8']['mean_AUC_pAUC'][1] > 0
    assert all(b['eval']['F20'][m][1] > 0 for m, _ in metrics)

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 4.2), sharey=True)
    y = np.arange(len(CANDIDATES))[::-1].astype(float)
    dodge = {'dev': 0.16, 'eval': -0.16}
    col = {'dev': BLUE, 'eval': ORANGE}

    for ax, (mkey, mtitle) in zip(axes, metrics):
        ax.axvline(0.0, color=INK_2, lw=0.95, ls=(0, (4, 3)), zorder=1)
        for yi in y[:-1]:
            ax.axhline(yi - 0.5, color=GRID, lw=0.6, zorder=0)
        # Subtle shading on A8 (dev pick) row to anchor eye across the 4 panels
        ax.axhspan(y[1] - 0.48, y[1] + 0.48, color='#f2f1ed', zorder=0)

        xmins, xmaxs = [0.0], [0.0]
        has_left_lbl = False
        for yi, sys_name in zip(y, CANDIDATES):
            for ds in ('dev', 'eval'):
                mean, lo, hi = b[ds][sys_name][mkey]
                xmins.append(lo)
                xmaxs.append(hi)
                yp = yi + dodge[ds]
                straddles = lo <= 0.0 <= hi
                ax.plot([lo, hi], [yp, yp], color=col[ds], lw=1.6, zorder=2)
                ax.scatter([mean], [yp], s=38,
                           facecolor=SURFACE if straddles else col[ds],
                           edgecolor=col[ds], lw=1.4, zorder=3)
                # Place labels on the outer side of negative-only CIs so text never crosses x=0
                on_left = hi < 0.0
                if on_left:
                    has_left_lbl = True
                ax.annotate(fmt_signed(mean), (lo if on_left else hi, yp),
                            xytext=(-5 if on_left else 5, 0),
                            textcoords='offset points', va='center',
                            ha='right' if on_left else 'left',
                            fontsize=7.3, color=INK if not straddles else INK_2,
                            fontweight='bold' if (sys_name in ('A8', 'F20') and ds == 'eval') else 'normal')

        span = max(xmaxs) - min(xmins)
        left_pad = 0.34 * span if has_left_lbl else 0.10 * span
        ax.set_xlim(min(xmins) - left_pad, max(xmaxs) + 0.34 * span)
        ax.set_ylim(-0.55, len(CANDIDATES) - 0.45)
        ax.grid(axis='x')
        ax.set_xlabel('Δ vs relu8 (pp)', fontsize=8.3)

        # Panel title + relu8 baseline & paper reference gap
        r_dev = s['dev']['relu8'][mkey]
        r_eval = s['eval']['relu8'][mkey]
        p_dev_gap = r_dev - PAPER[f'dev_{mkey}']
        if mkey == 'mean_AUC_pAUC':
            p_eval_gap = r_eval - PAPER['eval_mean_AUC_pAUC']
            sub = f'relu8 {r_dev:.2f}/{r_eval:.2f} ({fmt_signed(p_dev_gap)}/{fmt_signed(p_eval_gap)} vs paper)'
        else:
            sub = f'relu8 {r_dev:.2f} dev / {r_eval:.2f} eval (dev {fmt_signed(p_dev_gap)} vs paper)'
        ax.set_title(f'{mtitle}\n', loc='left', fontsize=9.8, fontweight='bold', pad=8)
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, ha='left', va='bottom', fontsize=7.0, color=INK_2)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([row_labels[n] for n in CANDIDATES])

    # Shared legend just below suptitle
    handles = [
        mlines.Line2D([], [], color=BLUE, marker='o', markersize=5.5, lw=1.6, label='dev (95% CI clears 0)'),
        mlines.Line2D([], [], color=ORANGE, marker='o', markersize=5.5, lw=1.6, label='eval (95% CI clears 0)'),
        mlines.Line2D([], [], color=INK_2, marker='o', markersize=5.5, markerfacecolor=SURFACE,
                      markeredgewidth=1.4, lw=1.4, label='hollow = 95% CI straddles 0'),
    ]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.99, 0.96), ncol=3, fontsize=8.0, handletextpad=0.5)

    a8_mean = b['eval']['A8']['mean_AUC_pAUC'][0]
    a8_pauc = b['eval']['A8']['pAUC'][0]
    a8_auc = b['eval']['A8']['AUC'][0]
    a8_mauc = b['eval']['A8']['mAUC'][0]
    fig.suptitle(
        f'A8 eval win ({fmt_signed(a8_mean)}) is carried by pAUC ({fmt_signed(a8_pauc)}) while '
        f'AUC ({fmt_signed(a8_auc)}) & mAUC ({fmt_signed(a8_mauc)}) straddle 0; F20 clears 0 on all 4 metrics',
        x=0.015, y=1.02, ha='left', fontsize=10.3,
    )
    fig.text(
        0.015, -0.05,
        'Paired clip-bootstrap Δ vs E2′[relu8] (2000 stratified resamples, 95% CI). Paper single-model refs: '
        f'dev {PAPER["dev_AUC"]:.2f} / {PAPER["dev_pAUC"]:.2f} / {PAPER["dev_mAUC"]:.2f} '
        f'(mean {PAPER["dev_mean_AUC_pAUC"]:.2f}); eval mean {PAPER["eval_mean_AUC_pAUC"]:.2f} '
        '(eval AUC/pAUC/mAUC not separately reported). Shaded row = dev pick A8.',
        fontsize=7.3, color=INK_2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, 'fig4_metric_decomposition.png')


# ------------------------------------------------- fig5: eval ToyConveyor vs ToyCar trade-off
def fig5_toycar_toyconveyor_trade():
    s_eval = systems('eval')
    f_eval = families('eval')
    if not s_eval or not f_eval:
        print('skip fig5_toycar_toyconveyor_trade: needs systems_eval.csv and combos_eval.csv')
        return

    # Extract n=8 families ordered by aug share: 0% -> 25% -> 100%
    n8_order = [
        ('hom8_old', 0),
        ('mix8_PAGE', 25),
        ('hom8_aug', 100),
    ]
    n8_pts = {}
    for fam, pct in n8_order:
        car_m, car_lo, car_hi = f_eval[fam][('ToyCar', 'AUC')]
        conv_m, conv_lo, conv_hi = f_eval[fam][('ToyConveyor', 'AUC')]
        mean_m = f_eval[fam][('overall', 'mean_AUC_pAUC')][0]
        n8_pts[fam] = (car_m, conv_m, car_lo, car_hi, conv_lo, conv_hi, mean_m, pct)

    d_car = n8_pts['mix8_PAGE'][0] - n8_pts['hom8_aug'][0]
    d_conv = n8_pts['mix8_PAGE'][1] - n8_pts['hom8_aug'][1]
    d_mean = n8_pts['mix8_PAGE'][6] - n8_pts['hom8_aug'][6]
    assert d_car > 1.5 and d_conv < -1.0 and abs(d_mean) < 0.1
    assert s_eval['F20']['ToyCar'] > s_eval['relu8']['ToyCar']
    assert s_eval['F20']['ToyConveyor'] > s_eval['relu8']['ToyConveyor']
    assert s_eval['A8']['ToyCar'] < s_eval['relu8']['ToyCar']
    assert s_eval['A8']['ToyConveyor'] > s_eval['relu8']['ToyConveyor']

    fig, ax = plt.subplots(figsize=(8.6, 5.4))

    # Reference crosshairs at relu8 (= hom8_old, the bar)
    rx, ry = s_eval['relu8']['ToyCar'], s_eval['relu8']['ToyConveyor']
    ax.axvline(rx, color=MUTED, lw=0.85, ls=(0, (3, 3)), alpha=0.65, zorder=1)
    ax.axhline(ry, color=MUTED, lw=0.85, ls=(0, (3, 3)), alpha=0.65, zorder=1)

    # Diagonal iso-sum contours (ToyCar + ToyConveyor = const, slope -1)
    xs_line = np.linspace(95.6, 98.7, 100)
    for c_sum in (184.0, 185.0, 186.0):
        ax.plot(xs_line, c_sum - xs_line, color=GRID, lw=0.9, ls=':', zorder=0)
    ax.text(97.02, 186.0 - 97.02 + 0.06, 'equal sum (slope −1)', fontsize=7.0, color=MUTED,
            ha='center', va='bottom', rotation=-29)

    # Size-matched n=8 trajectory ordered by aug share (0% -> 25% -> 100%)
    tx = [n8_pts[fam][0] for fam, _ in n8_order]
    ty = [n8_pts[fam][1] for fam, _ in n8_order]
    ax.plot(tx, ty, color=INK_2, lw=1.25, ls='--', alpha=0.75, zorder=2)

    # Orthogonal trade-off decomposition between hom8_aug (A8) and mix8_PAGE
    ax_x, ax_y = n8_pts['hom8_aug'][0], n8_pts['hom8_aug'][1]
    mx_x, mx_y = n8_pts['mix8_PAGE'][0], n8_pts['mix8_PAGE'][1]
    ax.annotate('', xy=(ax_x, mx_y), xytext=(ax_x, ax_y - 0.07),
                arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.3, shrinkA=0, shrinkB=2), zorder=3)
    ax.annotate('', xy=(mx_x, mx_y), xytext=(ax_x, mx_y),
                arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.3, shrinkA=2, shrinkB=7), zorder=3)
    ax.text(ax_x + 0.05, (ax_y + mx_y) / 2, f'{fmt_signed(d_conv)} ToyConveyor',
            fontsize=8.0, color=INK, fontweight='bold', va='center', ha='left')
    ax.text((ax_x + mx_x) / 2, mx_y - 0.09, f'{fmt_signed(d_car)} ToyCar',
            fontsize=8.0, color=INK, fontweight='bold', va='top', ha='center')
    ax.text(ax_x + 0.06, mx_y - 0.40,
            f'n=8 mix vs aug trade:\n{fmt_signed(d_car)} ToyCar / {fmt_signed(d_conv)} ToyConveyor\n'
            f'→ {fmt_signed(d_mean)} eval mean(AUC, pAUC)',
            fontsize=7.6, color=INK_2, va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.35', facecolor=SURFACE, edgecolor=GRID, lw=0.8))

    # Plot size-matched n=8 families as diamonds (with neutral 5-95% combo spread for mix8_PAGE)
    for fam, pct in n8_order:
        cx, cy, xlo, xhi, ylo, yhi, _, _ = n8_pts[fam]
        if xhi > xlo or yhi > ylo:
            ax.plot([xlo, xhi], [cy, cy], color=INK_2, lw=1.25, alpha=0.55, zorder=4)
            ax.plot([cx, cx], [ylo, yhi], color=INK_2, lw=1.25, alpha=0.55, zorder=4)
            # Small end caps on combo spread bars
            ax.plot([xlo, xlo], [cy - 0.03, cy + 0.03], color=INK_2, lw=1.0, alpha=0.55, zorder=4)
            ax.plot([xhi, xhi], [cy - 0.03, cy + 0.03], color=INK_2, lw=1.0, alpha=0.55, zorder=4)
            ax.plot([cx - 0.02, cx + 0.02], [ylo, ylo], color=INK_2, lw=1.0, alpha=0.55, zorder=4)
            ax.plot([cx - 0.02, cx + 0.02], [yhi, yhi], color=INK_2, lw=1.0, alpha=0.55, zorder=4)
        ax.scatter([cx], [cy], s=74, marker='D', color=KIND[fam], edgecolor=SURFACE, lw=1.3, zorder=6)

    # Plot remaining fixed systems as circles (ALL32 hollow to separate from mix8_PAGE & match fig3)
    fixed_only = [('P4', 0), ('ALL32', 25), ('F20', 40), ('PA12', 67)]
    for sys_name, _ in fixed_only:
        cx, cy = s_eval[sys_name]['ToyCar'], s_eval[sys_name]['ToyConveyor']
        hollow = sys_name == 'ALL32'
        ax.scatter([cx], [cy], s=68, marker='o',
                   facecolor=SURFACE if hollow else KIND[sys_name],
                   edgecolor=KIND[sys_name] if hollow else SURFACE,
                   lw=1.7 if hollow else 1.2, zorder=5)

    # Direct labels carefully placed to avoid every collision & crosshair
    ann_specs = [
        ('A8 = hom8_aug\n100% aug · n=8 · 94.78',
         (ax_x, ax_y), (ax_x + 0.11, ax_y + 0.14), 'left', 'center', False),
        ('PA12 (67% aug)\nn=12 · 94.82',
         (s_eval['PA12']['ToyCar'], s_eval['PA12']['ToyConveyor']),
         (97.10, 88.50), 'right', 'center', True),
        ('F20 (40% aug, best eval)\nn=20 · 94.96',
         (s_eval['F20']['ToyCar'], s_eval['F20']['ToyConveyor']),
         (97.92, 88.45), 'left', 'center', True),
        ('ALL32 (25% aug)\nn=32 · 94.90',
         (s_eval['ALL32']['ToyCar'], s_eval['ALL32']['ToyConveyor']),
         (97.96, 87.92), 'left', 'center', True),
        ('mix8_PAGE (25% aug, n=8)\ncombo mean · 94.82',
         (mx_x, mx_y), (97.96, 87.34), 'left', 'center', True),
        ('relu8 = hom8_old (bar)\n0% aug · n=8 · 94.46',
         (rx, ry), (97.68, 86.56), 'left', 'top', False),
        ('P4 (0% aug)\nn=4 · 94.12',
         (s_eval['P4']['ToyCar'], s_eval['P4']['ToyConveyor']),
         (97.72, 85.93), 'left', 'center', False),
    ]
    for txt, xy, xytext, ha, va, arrow in ann_specs:
        props = dict(arrowstyle='-', color=MUTED, lw=0.75, shrinkA=2, shrinkB=5) if arrow else None
        ax.annotate(txt, xy=xy, xytext=xytext, ha=ha, va=va, fontsize=7.6, color=INK,
                    arrowprops=props, zorder=7)

    # Quadrant cue in upper right
    ax.text(98.60, 89.26, 'beats relu8 on both ↑→', fontsize=7.5, color=INK_2, ha='right', va='top')

    ax.set_xlim(95.72, 98.68)
    ax.set_ylim(85.62, 89.38)
    ax.set_xlabel('eval ToyCar AUC, E2′ (%)', fontsize=9.0)
    ax.set_ylabel('eval ToyConveyor AUC, E2′ (%)', fontsize=9.0)
    ax.grid(True)

    handles = [
        mlines.Line2D([], [], color=INK_2, marker='D', markersize=6, ls='--', lw=1.2,
                      label='n=8 family trajectory (0% → 25% → 100% aug)'),
        mlines.Line2D([], [], color=ORANGE, marker='o', markersize=6, ls='None', label='fixed mixed system (hollow = ALL32)'),
        mlines.Line2D([], [], color=BLUE, marker='D', markersize=6, ls='None', label='aug only (100% aug)'),
        mlines.Line2D([], [], color=MUTED, marker='D', markersize=6, ls='None', label='0% aug plain / old baseline'),
    ]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.01, 0.01), fontsize=7.6, handletextpad=0.5)

    fig.suptitle(
        f'Eval ToyCar vs ToyConveyor: mixing trades {fmt_signed(d_car, 1)} ToyCar for '
        f'{fmt_signed(d_conv, 1)} ToyConveyor, cancelling to {fmt_signed(d_mean)} overall',
        x=0.02, y=0.99, ha='left', fontsize=10.3,
    )
    fig.text(
        0.02, -0.06,
        'Eval E2′ machine AUC. Crossbars on mix8_PAGE show 5–95% spread across 1000 member combinations.\n'
        'Dashed crosshairs = E2′[relu8] bar; dotted diagonals = equal ToyCar + ToyConveyor sum; '
        'labels append eval mean(AUC, pAUC).',
        fontsize=7.3, color=INK_2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, 'fig5_toycar_toyconveyor_trade.png')


if __name__ == '__main__':
    fig1_ladder()
    fig2_families()
    fig3_weak()
    fig4_metric_decomposition()
    fig5_toycar_toyconveyor_trade()
