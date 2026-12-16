"""Figures for ablation/timepool-head. Reads scores/ only; skips a figure whose inputs are missing.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Palette (max 3 categorical slots + achromatic baselines):
  fig1-5: ao_nogain (reference) achromatic (#8a8983), tp blue (#2a78d6).
  fig6:   dev blue (#2a78d6), eval orange (#eb6834); P9 reference achromatic.
Titles are written directly from the loaded scores/ numbers with key assertions.
"""
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from scores_path import scores_dir  # noqa: E402

SCORES = os.environ.get('TP_OUT', os.path.join(HERE, 'scores'))     # TP_OUT: tests only
PLOTS = os.environ.get('TP_PLOTS', os.path.join(HERE, 'plots'))
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
COL = {'ao': MUTED, 'tp': BLUE}
DS_COL = {'dev': BLUE, 'eval': ORANGE}
LAB = {'ao': 'ao_nogain', 'tp': 'tp (time-tied linear7)'}
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
RULES = ('R0', 'S1p', 'C1')
RLAB = {'R0': 'R0', 'S1p': 'S1′', 'C1': 'C1 (primary)'}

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


def summary():
    """The summary json with the most seeds (TP_SEEDS of all 8 seeds after stage 2, else stage 1)."""
    files = sorted(glob.glob(os.path.join(SCORES, 'summary_*.json')), key=lambda p: (-p.count('_'), p))
    return json.load(open(files[0])) if files else None


def rows(name):
    p = os.path.join(SCORES, name)
    return list(csv.DictReader(open(p, encoding='UTF-8'))) if os.path.exists(p) else None


def save(fig, fn):
    fig.savefig(os.path.join(PLOTS, fn), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + fn)


def dots(ax, x, d, c, w=0.22, label_side='right'):
    d = np.asarray(d, dtype=float)
    ax.scatter(np.full(len(d), x) + np.linspace(-w / 3, w / 3, len(d)), d, s=16, color=c, alpha=0.55,
               edgecolor='none', zorder=2)
    m = float(d.mean())
    ax.plot([x - w, x + w], [m, m], color=c, lw=2.4, zorder=3)
    if label_side == 'right':
        ax.annotate(fmt_signed(m), (x + w + 0.03, m), va='center', ha='left', fontsize=7.5, color=INK,
                    bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.4, alpha=0.85), zorder=4)
    elif label_side == 'left':
        ax.annotate(fmt_signed(m), (x - w - 0.03, m), va='center', ha='right', fontsize=7.5, color=INK,
                    bbox=dict(facecolor=SURFACE, edgecolor='none', pad=0.4, alpha=0.85), zorder=4)
    return m


def fig1_rules(S):
    """Paired Δ Amean (tp − ao_nogain) under R0, S1′, C1; dev and eval."""
    c = S['rules']['C1']
    r0 = S['rules']['R0']
    assert c['dev|overall|Amean']['d'] < 0, 'expected negative dev C1 Amean delta'
    assert r0['dev|overall|Amean']['d'] < c['dev|overall|Amean']['d'], 'expected R0 to lose more than C1 on dev'
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for ax, ds in zip(axes, ('dev', 'eval')):
        ax.axhline(0, color=INK_2, lw=0.8, zorder=1)
        ax.grid(axis='y')
        for i, r in enumerate(RULES):
            dots(ax, i, S['rules'][r][f'{ds}|overall|Amean']['d_per_seed'], BLUE)
        ax.set_xticks(range(len(RULES)), [RLAB[r] for r in RULES])
        ax.set_xlim(-0.5, len(RULES) - 0.15)
        ax.set_title(f'{ds}, mean(AUC, pAUC)')
    axes[0].set_ylabel('tp − ao_nogain (points)')
    fig.suptitle(f'Tying linear7 over time: C1 Amean {fmt_signed(c["dev|overall|Amean"]["d"])} dev, '
                 f'{fmt_signed(c["eval|overall|Amean"]["d"])} eval, D1 fails; R0 loses most '
                 f'(n={len(S["seeds"])} seed pairs; dots: seeds, bar: mean)',
                 x=0.01, ha='left', fontsize=10.2, fontweight='bold', y=1.03)
    save(fig, 'fig1_rules.png')


def fig2_machines(S):
    """Paired Δ AUC per machine under C1, dev and eval."""
    c = S['rules']['C1']
    assert c['dev|ToyConveyor|AUC']['d'] < -1.0, 'expected dev ToyConveyor AUC to fail D1(d)'
    assert c['dev|ToyCar|AUC']['d'] < 0 and c['eval|ToyCar|AUC']['d'] < 0
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), sharey=True)
    for ax, ds in zip(axes, ('dev', 'eval')):
        ax.axhline(0, color=INK_2, lw=0.8, zorder=1)
        ax.grid(axis='y')
        for i, m in enumerate(MACH):
            dots(ax, i, S['rules']['C1'][f'{ds}|{m}|AUC']['d_per_seed'], BLUE, w=0.2)
        ax.set_xticks(range(len(MACH)), MACH, rotation=20)
        ax.set_xlim(-0.5, len(MACH) - 0.1)
        ax.set_title(f'{ds}, C1')
    axes[0].set_ylabel('AUC, tp − ao_nogain (points)')
    fig.suptitle(f'Per machine under C1: ToyConveyor {fmt_signed(c["dev|ToyConveyor|AUC"]["d"])} dev fails D1(d); '
                 f'ToyCar {fmt_signed(c["dev|ToyCar|AUC"]["d"])} / {fmt_signed(c["eval|ToyCar|AUC"]["d"])}; '
                 f'non-Toy Amean {fmt_signed(c["dev|nontoy|Amean"]["d"])} / {fmt_signed(c["eval|nontoy|Amean"]["d"])}',
                 x=0.01, ha='left', fontsize=10.2, fontweight='bold', y=1.03)
    save(fig, 'fig2_machines.png')


def fig3_toy_ids(S):
    """ToyCar and ToyConveyor per-ID AUC, both arms, under S1′ and C1 (seed means)."""
    c = S['rules']['C1']
    assert c['dev|ToyCar id_03|AUC']['tp'] < c['dev|ToyCar id_03|AUC']['ao']
    assert c['eval|ToyCar id_05|AUC']['tp'] < c['eval|ToyCar id_05|AUC']['ao']
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.2), gridspec_kw={'width_ratios': [7, 6]})
    for row, mach in enumerate(('ToyCar', 'ToyConveyor')):
        for ax, ds in zip(axes[row], ('dev', 'eval')):
            ax.grid(axis='y')
            keys = sorted(k for k in S['rules']['C1'] if k.startswith(f'{ds}|{mach} id_'))
            ids = [k.split('|')[1].split()[1] for k in keys]
            for j, (rule, arm) in enumerate([(r, a) for r in ('S1p', 'C1') for a in ('ao', 'tp')]):
                x = np.arange(len(ids)) + (j - 1.5) * 0.19
                v = [S['rules'][rule][k][arm] for k in keys]
                ax.bar(x, v, width=0.17, color=COL[arm], alpha=0.45 if rule == 'S1p' else 1.0,
                       label=f'{LAB[arm]}, {RLAB[rule]}' if row == 0 and ds == 'dev' else None)
            lo = min(min(S['rules'][r][k][a] for k in keys) for r in ('S1p', 'C1') for a in ('ao', 'tp'))
            ax.set_ylim(max(50, np.floor(lo / 5) * 5 - 5), 100.5)
            ax.set_xticks(range(len(ids)), ids)
            ax.set_title(f'{ds} {mach} AUC by ID')
    axes[0][0].set_ylabel('AUC (points), seed mean')
    axes[1][0].set_ylabel('AUC (points), seed mean')
    fig.legend(loc='upper left', bbox_to_anchor=(0.01, 0.965), fontsize=8, ncol=4)
    fig.suptitle(f'ToyCar under C1: dev id_03 {c["dev|ToyCar id_03|AUC"]["ao"]:.1f} → {c["dev|ToyCar id_03|AUC"]["tp"]:.1f}, '
                 f'eval id_05 {c["eval|ToyCar id_05|AUC"]["ao"]:.1f} → {c["eval|ToyCar id_05|AUC"]["tp"]:.1f} '
                 '(pale: S1′, solid: C1)', x=0.01, ha='left', fontsize=10.5, fontweight='bold', y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'fig3_toy_ids.png')


def fig4_roll():
    p = os.path.join(SCORES, 'diag.json')
    if not os.path.exists(p):
        print('skip fig4: no diag.json')
        return
    D = json.load(open(p))
    t = {ds: D[ds]['tp|S1p']['headline_penalty_sd'] for ds in ('dev', 'eval')}
    a = {ds: D[ds]['ao|S1p']['headline_penalty_sd'] for ds in ('dev', 'eval')}
    assert t['dev'] < a['dev'] / 10 and t['eval'] < a['eval'] / 10
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), sharex=True)
    k = np.arange(8) / 8 * 100
    for col, ds in enumerate(('dev', 'eval')):
        o = D[ds]
        for row, (key, ylab) in enumerate((('penalty_by_k', 'normal-clip penalty (sd of unrolled score)'),
                                           ('AUC_by_k', 'ToyCar AUC (points)'))):
            ax = axes[row][col]
            ax.grid(axis='y')
            for arm, nm, ls in (('ao', 'S1p', '-'), ('tp', 'S1p', '-'), ('tp', 'Gmean', ':')):
                y = o[f'{arm}|{nm}'][key]
                ax.plot(k, y, color=COL[arm], lw=1.8, ls=ls, marker='o', ms=3)
                # tp's two curves sit close: label them at different rolls, on the side away from the other
                i = 4 if arm == 'ao' else (2 if nm == 'S1p' else 6)
                other = o['tp|Gmean' if nm == 'S1p' else 'tp|S1p'][key][i]
                if arm == 'ao':
                    dy = 7 if row == 0 else 8
                else:
                    dy = 7 if y[i] >= other else -12
                ax.annotate(f'{LAB[arm].split(" ")[0]} {"S1′" if nm == "S1p" else "zGmean"}', (k[i], y[i]),
                            xytext=(0, dy), textcoords='offset points', ha='center',
                            fontsize=7.5, color=INK if arm == 'tp' else INK_2)
            if row == 0:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.10 * (hi - lo))
            else:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo - 0.03 * (hi - lo), min(101.0, hi + 0.04 * (hi - lo)))
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 1:
                ax.set_xlabel('circular roll (% of the clip)')
            ax.set_title(f'{ds} ToyCar')
    fig.suptitle(f'ToyCar under circular rolls: S1′ penalty at 37.5–62.5% is {t["dev"]:.2f} / {t["eval"]:.2f} sd for tp '
                 f'vs {a["dev"]:.1f} / {a["eval"]:.1f} for ao_nogain (dev / eval)',
                 x=0.01, ha='left', fontsize=10.3, fontweight='bold', y=1.0)
    fig.tight_layout()
    save(fig, 'fig4_toycar_roll.png')


def fig5_probe(seeds):
    curves = {}
    for arm, fmt in (('ao', 'SCLTFSTgramMFN_ao_nogain_s{}'), ('tp', 'SCLTFSTgramMFN_tp_s{}')):
        got = []
        for s in seeds:
            try:
                p = os.path.join(scores_dir(fmt.format(s)), 'probe.csv')
            except FileNotFoundError:
                continue
            if os.path.exists(p):
                got.append({int(r['epoch']): r for r in csv.DictReader(open(p))})
        if got:
            curves[arm] = got
    if len(curves) < 2:
        print('skip fig5: probe logs missing for an arm')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.3), sharex=True)
    ends = {}
    for ax, key, title in zip(axes, ('AUC', 'ToyCar_AUC'), ('dev AUC, all machines', 'dev ToyCar AUC')):
        ax.grid(axis='y')
        for arm in ('ao', 'tp'):
            got = curves[arm]
            ep = sorted(set.intersection(*(set(r) for r in got)))
            y = np.array([[100 * float(r[e][key]) for e in ep] for r in got]).mean(0)
            ax.plot(np.array(ep) + 1, y, color=COL[arm], lw=1.6)
            ends[(key, arm)] = (ep[-1] + 1, y[-1])
        hi = max(('ao', 'tp'), key=lambda a: ends[(key, a)][1])
        for arm in ('ao', 'tp'):
            x, v = ends[(key, arm)]
            ax.annotate(f'{LAB[arm].split(" ")[0]} {v:.2f}', (x, v), xytext=(4, 6 if arm == hi else -6),
                        textcoords='offset points', va='center', fontsize=7.5, color=INK if arm == 'tp' else INK_2)
        ends = {k2: (v2 if not isinstance(v2, tuple) else v2[1]) for k2, v2 in ends.items()}
        ax.set_ylim(85, 100)
        ax.set_xlim(100, 345)
        ax.set_title(title)
        ax.set_xlabel('epoch')
    assert ends[('AUC', 'tp')] < ends[('AUC', 'ao')], 'expected tp probe AUC below ao_nogain'
    axes[0].set_ylabel('EMA-net R0 probe AUC (points), seed mean')
    fig.suptitle(f'Dev-test R0 probe: tp trails ao_nogain from epoch 130 on (final {ends[("AUC", "tp")]:.2f} vs '
                 f'{ends[("AUC", "ao")]:.2f}); ToyCar ends level ({ends[("ToyCar_AUC", "tp")]:.2f} vs '
                 f'{ends[("ToyCar_AUC", "ao")]:.2f}); diagnostic only', x=0.01, ha='left',
                 fontsize=10.3, fontweight='bold', y=1.03)
    save(fig, 'fig5_probe.png')


def fig6_component_decomposition(S):
    """Explanatory/diagnostic: score-component Δ Amean (left) and P9 C1 − S1′ test (right)."""
    M = rows('metrics.csv')
    if S is None or M is None:
        print('skip fig6: missing summary_*.json or metrics.csv')
        return
    need_rules = ('zR0p', 'zKp', 'Gmean', 'R0', 'S1p', 'C1')
    if not all(r in S.get('rules', {}) for r in need_rules):
        print('skip fig6: missing component rules in summary')
        return

    seeds = S['seeds']
    n = len(seeds)
    by_key = {(r['arm'], int(r['seed']), r['dataset'], r['rule'], r['machine']): float(r['Amean']) for r in M}

    # Verify central claims from data before plotting
    zr0_dev = S['rules']['zR0p']['dev|overall|Amean']
    zr0_eval = S['rules']['zR0p']['eval|overall|Amean']
    zk_dev = S['rules']['zKp']['dev|overall|Amean']
    zk_eval = S['rules']['zKp']['eval|overall|Amean']
    assert zr0_dev['d'] < 0 and zr0_eval['d'] < 0, 'expected zR0p to lose on dev and eval'
    assert zk_dev['d'] > 0 and zk_dev['n_pos'] == n, 'expected zKp positive on all dev seeds'
    assert zk_eval['d'] > 0, 'expected zKp positive on eval'

    c1_s1 = {}
    for ds in ('dev', 'eval'):
        for arm in ('ao', 'tp'):
            c1_s1[(arm, ds)] = np.array([
                by_key[(arm, s, ds, 'C1', 'overall')] - by_key[(arm, s, ds, 'S1p', 'overall')]
                for s in seeds
            ])
    tp_dev_gain = float(c1_s1[('tp', 'dev')].mean())
    ao_dev_gain = float(c1_s1[('ao', 'dev')].mean())
    tp_eval_gain = float(c1_s1[('tp', 'eval')].mean())
    ao_eval_gain = float(c1_s1[('ao', 'eval')].mean())
    assert tp_dev_gain >= ao_dev_gain and tp_eval_gain >= ao_eval_gain, 'expected P9 refuted on both sets'

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(12.4, 4.35), gridspec_kw={'width_ratios': [1.85, 1.0], 'wspace': 0.24}
    )

    # --- Left panel: paired tp - ao_nogain Δ Amean by component and composite ---
    comp_items = [('zR0p', 'zR0′'), ('zKp', 'zK′'), ('Gmean', 'Gmean')]
    rule_items = [('R0', 'R0'), ('S1p', 'S1′'), ('C1', 'C1')]
    step = 1.88
    gap = 0.65
    xs_comp = [i * step for i in range(len(comp_items))]
    xs_rule = [xs_comp[-1] + step + gap + i * step for i in range(len(rule_items))]
    all_items = list(zip(xs_comp, comp_items)) + list(zip(xs_rule, rule_items))

    axL.axhline(0, color=INK_2, lw=0.85, zorder=1)
    axL.grid(axis='y')
    div_x = 0.5 * (xs_comp[-1] + xs_rule[0])
    axL.axvline(div_x, color=MUTED, lw=0.85, ls='--', alpha=0.65, zorder=1)

    dx = 0.19
    bar_w = 0.115
    for x0, (key, _lab) in all_items:
        for ds, side, sgn in (('dev', 'left', -1), ('eval', 'right', +1)):
            vals = S['rules'][key][f'{ds}|overall|Amean']['d_per_seed']
            dots(axL, x0 + sgn * dx, vals, DS_COL[ds], w=bar_w, label_side=side)

    # Highlight 4/4 positive dev seeds on zK′
    zk_x_dev = xs_comp[1] - dx
    zk_top = max(zk_dev['d_per_seed'])
    axL.annotate(f'{zk_dev["n_pos"]}/{n} > 0', (zk_x_dev, zk_top),
                 xytext=(0, 7), textcoords='offset points', ha='center', va='bottom',
                 fontsize=7.5, fontweight='bold', color=INK)

    axL.set_xticks([x for x, _ in all_items], [lab for _, (_, lab) in all_items])
    axL.set_xlim(xs_comp[0] - 0.88, xs_rule[-1] + 0.88)
    axL.set_ylim(-1.62, 1.48)
    axL.set_ylabel('Amean, tp − ao_nogain (points)')
    axL.set_title('Paired Δ Amean: score components vs composites', pad=10)

    # Group headers inside top of left panel
    axL.text(np.mean(xs_comp), 1.38, 'Score components', ha='center', va='top',
             fontsize=8.3, color=INK_2, fontweight='bold')
    axL.text(np.mean(xs_rule), 1.38, 'Composites', ha='center', va='top',
             fontsize=8.3, color=INK_2, fontweight='bold')

    # Legend in upper-left / clear area of left panel
    handles = [
        plt.Line2D([0], [0], color=BLUE, lw=2.4, marker='o', ms=4.5, label='dev (n=4 seeds)'),
        plt.Line2D([0], [0], color=ORANGE, lw=2.4, marker='o', ms=4.5, label='eval (n=4 seeds)'),
    ]
    axL.legend(handles=handles, loc='lower left', fontsize=8.0, handlelength=1.8, ncol=2)

    # --- Right panel: P9 test (within-arm C1 - S1' Amean gain) ---
    axR.axhline(0, color=INK_2, lw=0.85, zorder=1)
    axR.grid(axis='y')
    rx = [0.0, 0.72, 1.78, 2.50]
    r_specs = [
        (rx[0], 'ao', 'dev', 'left'),
        (rx[1], 'tp', 'dev', 'right'),
        (rx[2], 'ao', 'eval', 'left'),
        (rx[3], 'tp', 'eval', 'right'),
    ]
    axR.axvline(0.5 * (rx[1] + rx[2]), color=MUTED, lw=0.85, ls='--', alpha=0.65, zorder=1)

    for x0, arm, ds, side in r_specs:
        dots(axR, x0, c1_s1[(arm, ds)], DS_COL[ds], w=0.14, label_side=side)

    # Achromatic P9 prediction marker (+0.04 for tp dev)
    p9_pred = 0.04
    axR.plot([rx[1] - 0.18, rx[1] + 0.18], [p9_pred, p9_pred], color=INK_2, lw=1.2, ls=':', zorder=3)
    axR.annotate('P9 pred\n(+0.04)', (rx[1] + 0.20, p9_pred), va='center', ha='left',
                 fontsize=7.2, color=INK_2)

    axR.set_xticks(rx, ['ao_nogain', 'tp', 'ao_nogain', 'tp'])
    axR.set_xlim(-0.62, 3.16)
    axR.set_ylim(-0.02, 0.42)
    axR.set_ylabel('within-arm C1 − S1′ Amean (points)')
    axR.set_title('P9 test: gain from adding zGmean', pad=10)
    axR.text(0.5 * (rx[0] + rx[1]), 0.398, 'dev', ha='center', va='top',
             fontsize=8.3, color=INK_2, fontweight='bold')
    axR.text(0.5 * (rx[2] + rx[3]), 0.398, 'eval', ha='center', va='top',
             fontsize=8.3, color=INK_2, fontweight='bold')

    fig.suptitle(
        f'Mechanism & P9: time-tying hurts zR0′ ({fmt_signed(zr0_dev["d"])} / {fmt_signed(zr0_eval["d"])}) '
        f'but lifts zK′ ({fmt_signed(zk_dev["d"])} dev {zk_dev["n_pos"]}/{n} / {fmt_signed(zk_eval["d"])} eval); '
        f'zGmean still adds {fmt_signed(tp_dev_gain)} / {fmt_signed(tp_eval_gain)} on tp',
        x=0.01, ha='left', fontsize=10.2, fontweight='bold', y=1.02,
    )
    save(fig, 'fig6_component_decomposition.png')


if __name__ == '__main__':
    S = summary()
    if S is None:
        print('skip fig1-3,6: no summary_*.json')
    else:
        fig1_rules(S)
        fig2_machines(S)
        fig3_toy_ids(S)
    fig4_roll()
    fig5_probe(S['seeds'] if S else (2040, 2041, 2042, 2043))
    fig6_component_decomposition(S)
