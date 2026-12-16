"""Figures for ablation/permix. Reads scores/ only (via scores_path); skips what is missing.

    /home/f74134118/anaconda3/bin/python ablation/permix/make_plots.py

Run with base's python (matplotlib lives there). `ao_nogain` keeps its colour from
../aug-ops (#1baf7a, aqua: direct labels in dark ink); `pm` takes the first categorical slot.
Titles are computed from the data, so they state only what the scored runs show.
PM_ARM=<desc prefix> and PM_S1P=<s1p.csv> substitute another arm (rendering checks only).
"""
import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from scores_path import scores_csv, scores_dir  # noqa: E402

PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)
SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
SHADE = '#f0efe9'
SEEDS = [int(s) for s in os.environ.get('PM_SEEDS', '2040 2041 2042 2043').split()]
PM = os.environ.get('PM_ARM', 'pm')
S1P = os.environ.get('PM_S1P', os.path.join(HERE, 'scores', 's1p.csv'))
ARMS = [('ao_nogain', 'ao_nogain', '#1baf7a'), (PM, 'PerMix' if PM == 'pm' else PM, '#2a78d6')]
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
# PerMix paper, TFSTgram-MFN, kNN scoring, 3 seeds (Table 3)
PAPER_PM = {('dev', 'AUC'): 95.89, ('dev', 'pAUC'): 90.98, ('eval', 'AUC'): 96.45, ('eval', 'pAUC'): 91.49}
RULES = [('S1p', 'S1′ (primary)'), ('R0', 'R0 (guard)')]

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


def fmt_signed(val, prec=2):
    """Format signed delta with unicode minus (−)."""
    return f'{val:+.{prec}f}'.replace('-', '−')


def label_color(c):
    """Keep aqua direct labels in dark ink (>7:1 contrast on #fcfcfb)."""
    return INK if c == '#1baf7a' else c


def name(arm, s):
    return f'SCLTFSTgramMFN_{arm}_s{s}'


def load_r0(arm, s, ds):
    """{machine | 'ALL': (AUC, pAUC)} in points; None if missing."""
    try:
        p = scores_csv(name(arm, s), ds)
    except FileNotFoundError:
        return None
    if not os.path.exists(p):
        return None
    out = {}
    for r in csv.DictReader(open(p)):
        if r['scope'] in ('machine', 'overall'):
            out[r['machine'] if r['scope'] == 'machine' else 'ALL'] = (100 * float(r['AUC']), 100 * float(r['pAUC']))
    return out


_S1P = None


def load_s1p(arm, s, ds, rule='S1p'):
    global _S1P
    if _S1P is None:
        _S1P = {}
        if os.path.exists(S1P):
            for r in csv.DictReader(open(S1P)):
                if r.get('id', 'ALL') == 'ALL':
                    _S1P.setdefault((r['run'], r['rule'], r['dataset']), {})[r['machine']] = (
                        float(r['AUC']), float(r['pAUC']))
    return _S1P.get((name(arm, s), rule, ds))


def load(arm, s, ds, rule):
    return load_r0(arm, s, ds) if rule == 'R0' else load_s1p(arm, s, ds, rule)


def paired(ds, rule):
    out = []
    for s in SEEDS:
        a, b = load(PM, s, ds, rule), load('ao_nogain', s, ds, rule)
        if a and b:
            out.append((s, a, b))
    return out


def load_curve_probe(arm):
    """Load per-seed (curve_rows, probe_by_epoch) for an arm; empty list if unavailable."""
    out = []
    for s in SEEDS:
        try:
            d = scores_dir(name(arm, s))
        except FileNotFoundError:
            continue
        cp, pp = os.path.join(d, 'curve.csv'), os.path.join(d, 'probe.csv')
        if os.path.exists(cp) and os.path.exists(pp):
            c_rows = list(csv.DictReader(open(cp)))
            p_rows = {int(r['epoch']) + 1: r for r in csv.DictReader(open(pp))}
            if c_rows and p_rows:
                out.append((s, c_rows, p_rows))
    return out


def save(fig, fn):
    fig.savefig(os.path.join(PLOTS, fn), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + fn)


def fig1_machines():
    """Seed-paired delta AUC per machine, dev and eval, under S1′ and R0."""
    data = {(rule, ds): paired(ds, rule) for rule, _ in RULES for ds in ('dev', 'eval')}
    if not any(data.values()):
        print('skip fig1: no paired runs')
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.3), sharey=True)
    for row, (rule, rlabel) in enumerate(RULES):
        for col, ds in enumerate(('dev', 'eval')):
            ax, pairs = axes[row, col], data[(rule, ds)]
            ax.axhline(0, color=INK_2, lw=0.8)
            ax.grid(axis='y')
            if not pairs:
                ax.set_title(f'{rlabel}, {ds}: not scored')
                continue
            for i, mac in enumerate(MACH + ['ALL']):
                d = np.array([a[mac][0] - b[mac][0] for _, a, b in pairs])
                ax.scatter(np.full(len(d), i) + np.linspace(-0.1, 0.1, len(d)), d, s=16, color=ARMS[1][2],
                           alpha=0.5, edgecolor='none', zorder=2)
                ax.plot([i - 0.25, i + 0.25], [d.mean()] * 2, color=ARMS[1][2], lw=2.4, zorder=3)
                ax.annotate(fmt_signed(d.mean()), (i + 0.28, d.mean()), va='center', fontsize=7.5, color=INK)
            ax.axvline(len(MACH) - 0.5, color=GRID, lw=0.8)
            ax.set_xlim(-0.55, len(MACH) + 0.85)
            ax.set_xticks(range(len(MACH) + 1), MACH + ['all'], rotation=20)
            ax.set_title(f'{rlabel}, {ds} (n={len(pairs)} seed pairs)')
        axes[row, 0].set_ylabel(f'AUC, {ARMS[1][1]} − ao_nogain (points)')
    tc = data[('S1p', 'dev')] or data[('R0', 'dev')]
    rule = 'S1′' if data[('S1p', 'dev')] else 'R0'
    if tc:
        d_all = float(np.mean([a['ALL'][0] - b['ALL'][0] for _, a, b in tc]))
        d_tc = float(np.mean([a['ToyConveyor'][0] - b['ToyConveyor'][0] for _, a, b in tc]))
        if PM == 'pm':
            assert d_all < 0 and d_tc < 0, f'Expected negative PerMix dev deltas, got {d_all:.2f}, {d_tc:.2f}'
        title = (f'{ARMS[1][1]} − ao_nogain under {rule}: dev AUC {fmt_signed(d_all)}, '
                 f'dev ToyConveyor {fmt_signed(d_tc)} (dots: seeds, bar: mean)')
        fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, fontweight='bold', y=1.01)
    fig.tight_layout()
    save(fig, 'fig1_machines.png')


def fig2_overall():
    """Overall AUC and pAUC, both arms, per rule, with the PerMix paper's reported numbers."""
    cells = [(ds, k) for ds in ('dev', 'eval') for k in ('AUC', 'pAUC')]
    rules = [('S1p', 'S1′'), ('R0', 'R0'), ('K', 'K (paper rule)')]
    have = {r: paired('dev', r) for r, _ in rules}
    if not any(have.values()):
        print('skip fig2: no paired runs')
        return
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.7))
    # Clear x-placement for the dashed "PerMix paper" label in each panel
    paper_pos = {
        ('dev', 'AUC'): (2.55, 'right', 'bottom', (0, 3)),
        ('dev', 'pAUC'): (-0.55, 'left', 'bottom', (0, 3)),
        ('eval', 'AUC'): (1.00, 'center', 'bottom', (0, 3)),
        ('eval', 'pAUC'): (2.55, 'right', 'bottom', (0, 3)),
    }
    for ax, (ds, k) in zip(axes, cells):
        j = 0 if k == 'AUC' else 1
        ax.grid(axis='y')
        all_vals = [PAPER_PM[(ds, k)]]
        for ri, (rule, _) in enumerate(rules):
            pairs = paired(ds, rule)
            if not pairs:
                continue
            for ai, (arm, label, c) in enumerate(ARMS):
                v = np.array([p[2 if arm == 'ao_nogain' else 1]['ALL'][j] for p in pairs])
                all_vals.extend(v.tolist())
                x = ri + (ai - 0.5) * 0.34
                ax.scatter(np.full(len(v), x) + np.linspace(-0.05, 0.05, len(v)), v, s=12, color=c, alpha=0.5,
                           edgecolor='none', zorder=2)
                ax.plot([x - 0.13, x + 0.13], [v.mean()] * 2, color=c, lw=2.4, zorder=3,
                        label=label if ri == 0 else None)
                # Place value label below bar only if bar sits just underneath the paper dashed line
                near_below_paper = 0 < (PAPER_PM[(ds, k)] - v.mean()) < 0.18
                dy, va = (-5, 'top') if near_below_paper else (5, 'bottom')
                ax.annotate(f'{v.mean():.2f}', (x, v.mean()), xytext=(0, dy), textcoords='offset points',
                            ha='center', va=va, fontsize=6.8, color=INK,
                            bbox=dict(facecolor=SURFACE, edgecolor='none', alpha=0.75, pad=0.6))
        y_lo, y_hi = min(all_vals), max(all_vals)
        span = max(y_hi - y_lo, 1.0)
        ax.set_ylim(y_lo - 0.10 * span, y_hi + 0.14 * span)
        ax.axhline(PAPER_PM[(ds, k)], color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        px, ha, va, off = paper_pos[(ds, k)]
        ax.annotate(f'PerMix paper {PAPER_PM[(ds, k)]}', (px, PAPER_PM[(ds, k)]), xytext=off,
                    textcoords='offset points', ha=ha, va=va, fontsize=7, color=INK_2)
        ax.set_xticks(range(len(rules)), [r[1] for r in rules], fontsize=7.5)
        ax.set_xlim(-0.6, 2.6)
        ax.set_title(f'{ds} {k}')
    axes[0].set_ylabel('points (seeds and 4-seed mean)')
    axes[0].legend(loc='lower left', fontsize=8)
    RULE_NAME = {'K': "K (the paper's kNN rule)", 'S1p': 'S1′', 'R0': 'R0'}
    rule = 'K' if have.get('K') else ('S1p' if have['S1p'] else 'R0')
    gap = float(np.mean([p[1]['ALL'][0] for p in have[rule]]) - PAPER_PM[('dev', 'AUC')])
    if PM == 'pm':
        for r, _ in rules:
            if have[r]:
                assert np.mean([p[1]['ALL'][0] for p in have[r]]) < np.mean([p[2]['ALL'][0] for p in have[r]])
        assert gap < 0, f'Expected PerMix below paper dev AUC, got {gap:+.2f}'
    fig.suptitle(f'{ARMS[1][1]} is below ao_nogain under every rule; its dev AUC under '
                 f'{RULE_NAME[rule]} is {fmt_signed(gap)} vs the paper: not reproduced',
                 x=0.01, ha='left', fontsize=10.5, fontweight='bold', y=1.03)
    fig.tight_layout()
    save(fig, 'fig2_overall.png')


def fig3_probe():
    """Dev-test probe (R0) over training, mean over seeds: overall, ToyCar, ToyConveyor."""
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
        print('skip fig3: probe logs missing for an arm')
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.5), sharex=True,
                             gridspec_kw={'wspace': 0.56})
    finals = {}
    for ax, key, title in zip(axes, ('AUC', 'ToyCar_AUC', 'ToyConveyor_AUC'),
                              ('dev AUC, all machines', 'dev ToyCar AUC', 'dev ToyConveyor AUC')):
        ax.grid(axis='y')
        ends = []
        for arm, label, c in ARMS:
            rows = curves[arm]
            ep = sorted(set.intersection(*(set(r) for r in rows)))
            y = np.array([[100 * float(r[e][key]) for e in ep] for r in rows]).mean(0)
            ax.plot(np.array(ep) + 1, y, color=c, lw=1.7)
            ends.append((y[-1], ep[-1] + 1, f'{label} {y[-1]:.2f}', c))
            finals[(arm, key)] = float(y[-1])
        ends.sort()
        # Keep adjacent end labels separated cleanly without colliding with the next subplot
        sep = 12 if abs(ends[1][0] - ends[0][0]) < 1.2 else 5
        for i, (yv, x, text, c) in enumerate(ends):
            dy = (i - (len(ends) - 1) / 2) * sep
            ax.annotate(text, (x, yv), xytext=(4, dy), textcoords='offset points',
                        va='center', fontsize=7.6, color=label_color(c))
        ax.set_ylim({'AUC': 85, 'ToyCar_AUC': 85, 'ToyConveyor_AUC': 70}[key], 100)
        ax.set_xlim(0, 300)
        ax.set_title(title)
        ax.set_xlabel('epoch')
    n_seeds = min(len(curves[ARMS[0][0]]), len(curves[ARMS[1][0]]))
    axes[0].set_ylabel(f'EMA probe AUC, R0 (pts, n={n_seeds} mean)')
    d = finals[(PM, 'AUC')] - finals[('ao_nogain', 'AUC')]
    if PM == 'pm':
        assert d < 0, f'Expected PerMix probe AUC below ao_nogain, got {d:+.2f}'
    fig.suptitle(f'Dev-test probe over training (R0, diagnostic only): {ARMS[1][1]} ends '
                 f'{fmt_signed(d)} on all machines',
                 x=0.01, ha='left', fontsize=10.5, fontweight='bold', y=1.05)
    save(fig, 'fig3_probe.png')


def fig4_proxy_vs_detection():
    """Paired training dynamics: proxy EMA valid CE vs dev-test probe AUC (P8 mechanism)."""
    loaded = {arm: load_curve_probe(arm) for arm, _, _ in ARMS}
    if any(len(loaded[arm]) == 0 for arm, _, _ in ARMS):
        print('skip fig4: curve or probe logs missing for an arm')
        return

    ep_grid = np.arange(1, 301)
    stats = {}
    for arm, label, c in ARMS:
        runs = loaded[arm]
        # Running-minimum valid CE from curve.csv (exact criterion tracked by checkpoint selection)
        vl_mat, traces_vl, sel_eps, sel_vls, sel_vas = [], [], [], [], []
        for _, c_rows, _ in runs:
            by_e = [(int(r['epoch']) + 1, float(r['valid_loss']), 100.0 * float(r['valid_acc'])) for r in c_rows]
            sel_eps.append(by_e[-1][0])
            sel_vls.append(by_e[-1][1])
            sel_vas.append(by_e[-1][2])
            # Per-seed running-min curve up to its own final saved epoch
            vals = []
            j = 0
            for e in ep_grid:
                while j + 1 < len(by_e) and by_e[j + 1][0] <= e:
                    j += 1
                vals.append(by_e[j][1])
            vl_mat.append(vals)
            traces_vl.append((ep_grid[ep_grid <= by_e[-1][0]], np.array(vals)[ep_grid <= by_e[-1][0]]))
        vl_mean = np.mean(vl_mat, axis=0)

        p_ep = np.array(sorted(set.intersection(*(set(p) for _, _, p in runs))))
        all_mat = np.array([[100.0 * float(p[e]['AUC']) for e in p_ep] for _, _, p in runs])
        tc_mat = np.array([[100.0 * float(p[e]['ToyConveyor_AUC']) for e in p_ep] for _, _, p in runs])
        all_mean, tc_mean = all_mat.mean(0), tc_mat.mean(0)
        mean_sel_ep = float(np.mean(sel_eps))
        pk_i = int(np.argmax(tc_mean))
        stats[arm] = {
            'label': label, 'color': c, 'n': len(runs),
            'vl_mean': vl_mean, 'traces_vl': traces_vl,
            'sel_eps': sel_eps, 'sel_vls': sel_vls, 'sel_vas': sel_vas,
            'mean_sel_ep': mean_sel_ep, 'mean_sel_vl': float(np.mean(sel_vls)),
            'mean_sel_va': float(np.mean(sel_vas)),
            'p_ep': p_ep, 'all_mat': all_mat, 'tc_mat': tc_mat,
            'all_mean': all_mean, 'tc_mean': tc_mean,
            'all_sel': float(np.interp(mean_sel_ep, p_ep, all_mean)),
            'tc_sel': float(np.interp(mean_sel_ep, p_ep, tc_mean)),
            'tc_pk_ep': int(p_ep[pk_i]), 'tc_pk_val': float(tc_mean[pk_i]),
        }

    ao, pm = stats['ao_nogain'], stats[PM]
    ce_ratio = ao['mean_sel_vl'] / pm['mean_sel_vl']
    tc_drop = pm['tc_sel'] - pm['tc_pk_val']
    pm_vl_at_pk = float(pm['vl_mean'][pm['tc_pk_ep'] - 1])
    ce_post_pk_ratio = pm_vl_at_pk / pm['mean_sel_vl']
    if PM == 'pm':
        assert ce_ratio > 2.5, f'Expected PerMix valid CE >2.5x lower, got {ce_ratio:.2f}x'
        assert pm['mean_sel_va'] > ao['mean_sel_va'], 'Expected higher valid acc for PerMix'
        assert tc_drop < -3.0, f'Expected ToyConveyor decay after peak, got {tc_drop:+.2f}'
        assert pm['all_sel'] < ao['all_sel'], 'Expected lower overall probe AUC for PerMix'

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={'wspace': 0.25})
    ep_min, ep_max = 100, 304
    pk_ep = pm['tc_pk_ep']

    # Shared post-peak shading linking left (CE keeps dropping) and right (ToyConveyor decays)
    for ax in (ax_l, ax_r):
        ax.axvspan(pk_ep, 300, color=SHADE, alpha=0.8, zorder=0)
        ax.axvline(pk_ep, color=MUTED, lw=0.9, ls=':', zorder=1)
        ax.set_xlim(ep_min, ep_max)
        ax.set_xticks([100, 150, 200, 250, 300])
        ax.set_xlabel('epoch (100–300; EMA warmup before ep 100)')
        ax.grid(axis='y')

    # --- Left panel: EMA valid CE (log scale) from curve.csv ---
    for arm_key in ('ao_nogain', PM):
        st = stats[arm_key]
        c = st['color']
        for ex, vy in st['traces_vl']:
            m = ex >= ep_min
            ax_l.plot(ex[m], vy[m], color=c, lw=0.85, alpha=0.28, zorder=2)
        m_mean = ep_grid >= ep_min
        ax_l.plot(ep_grid[m_mean], st['vl_mean'][m_mean], color=c, lw=2.1, zorder=3)
        sel_y = float(np.interp(st['mean_sel_ep'], ep_grid, st['vl_mean']))
        ax_l.scatter([st['mean_sel_ep']], [sel_y], s=44, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=5)

    ax_l.set_yscale('log')
    ax_l.set_ylim(0.05, 22)
    ticks = [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
    ax_l.yaxis.set_major_locator(FixedLocator(ticks))
    ax_l.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax_l.minorticks_off()
    ax_l.set_ylabel('EMA running-min valid CE (log scale)')
    ax_l.set_title(f'Proxy objective: EMA valid CE (n={min(ao["n"], pm["n"])} seeds)')

    # Left annotations (direct labels; aqua in dark ink)
    ax_l.annotate(
        f'ao_nogain: CE {ao["mean_sel_vl"]:.3f} ({ao["mean_sel_va"]:.1f}% acc)\n'
        f'range {min(ao["sel_vls"]):.2f}–{max(ao["sel_vls"]):.2f}, mean sel. ep {ao["mean_sel_ep"]:.0f}',
        xy=(ao['mean_sel_ep'], ao['mean_sel_vl']), xytext=(188, 1.25),
        ha='left', va='bottom', fontsize=7.6, color=INK,
        arrowprops=dict(arrowstyle='->', color=INK_2, lw=0.8, connectionstyle='arc3,rad=-0.12'),
    )
    ax_l.annotate(
        f'{pm["label"]}: CE {pm["mean_sel_vl"]:.3f} ({pm["mean_sel_va"]:.1f}% acc)\n'
        f'{ce_ratio:.1f}× lower ({min(pm["sel_vls"]):.3f}–{max(pm["sel_vls"]):.3f}), sel. ep {pm["mean_sel_ep"]:.0f}',
        xy=(pm['mean_sel_ep'], pm['mean_sel_vl']), xytext=(105, 0.088),
        ha='left', va='center', fontsize=7.6, color=pm['color'], fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=pm['color'], lw=0.9, connectionstyle='arc3,rad=0.10'),
    )
    ax_l.text(pk_ep + 4, 14.5,
              f'ep {pk_ep} → 300: {pm["label"]} valid CE\nfalls another {ce_post_pk_ratio:.1f}× '
              f'({pm_vl_at_pk:.2f} → {pm["mean_sel_vl"]:.3f})\nso min-CE keeps advancing',
              fontsize=7.3, color=INK_2, va='top', ha='left')

    # --- Right panel: dev-test probe AUC (overall + ToyConveyor) from probe.csv ---
    for arm_key in ('ao_nogain', PM):
        st = stats[arm_key]
        c, pe = st['color'], st['p_ep']
        m = pe >= ep_min
        for i in range(st['n']):
            ax_r.plot(pe[m], st['all_mat'][i, m], color=c, lw=0.8, alpha=0.22, ls='-', zorder=2)
            ax_r.plot(pe[m], st['tc_mat'][i, m], color=c, lw=0.8, alpha=0.22, ls='--', zorder=2)
        ax_r.plot(pe[m], st['all_mean'][m], color=c, lw=2.1, ls='-', zorder=3)
        ax_r.plot(pe[m], st['tc_mean'][m], color=c, lw=2.0, ls='--', zorder=3)
        ax_r.scatter([st['mean_sel_ep'], st['mean_sel_ep']], [st['all_sel'], st['tc_sel']],
                     s=44, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=5)

    # Highlight PerMix ToyConveyor peak at ~ep 200
    ax_r.scatter([pk_ep], [pm['tc_pk_val']], s=46, facecolor=SURFACE, edgecolor=pm['color'],
                 linewidth=1.6, zorder=6)

    ax_r.set_ylim(64, 100)
    ax_r.set_ylabel('dev-test probe AUC, R0 (points)')
    ax_r.set_title('Detection: dev overall & ToyConveyor probe AUC')

    # Direct labels inside/near right end (clean separation, dark ink for aqua)
    ax_r.annotate(f'ao_nogain all {ao["all_sel"]:.2f}',
                  xy=(ao['mean_sel_ep'], ao['all_sel']), xytext=(228, 97.6),
                  fontsize=7.5, color=INK, va='bottom', ha='left',
                  arrowprops=dict(arrowstyle='-', color=INK_2, lw=0.6))
    ax_r.annotate(f'{pm["label"]} all {pm["all_sel"]:.2f}',
                  xy=(pm['mean_sel_ep'], pm['all_sel']), xytext=(233, 90.0),
                  fontsize=7.5, color=pm['color'], fontweight='bold', va='top', ha='left',
                  arrowprops=dict(arrowstyle='-', color=pm['color'], lw=0.6))
    ax_r.annotate(f'ao_nogain TC {ao["tc_sel"]:.2f}',
                  xy=(ao['mean_sel_ep'], ao['tc_sel']), xytext=(228, 86.8),
                  fontsize=7.5, color=INK, va='bottom', ha='left')
    ax_r.annotate(
        f'{pm["label"]} TC peaks ep {pk_ep} ({pm["tc_pk_val"]:.1f})\n'
        f'then decays {fmt_signed(tc_drop, 1)} pts → {pm["tc_sel"]:.1f}',
        xy=(pk_ep, pm['tc_pk_val']), xytext=(206, 70.5),
        fontsize=7.4, color=pm['color'], fontweight='bold', va='top', ha='left',
        arrowprops=dict(arrowstyle='->', color=pm['color'], lw=0.9, connectionstyle='arc3,rad=-0.15'),
    )

    # Compact legend explaining line style & selected-checkpoint marker
    handles = [
        Line2D([0], [0], color=INK_2, lw=1.9, ls='-', label='overall dev AUC'),
        Line2D([0], [0], color=INK_2, lw=1.8, ls='--', label='ToyConveyor AUC'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=INK_2, markeredgecolor=SURFACE,
               ms=6.5, label='mean selected ckpt'),
        Line2D([0], [0], color=INK_2, lw=0.8, alpha=0.35, label='per-seed traces'),
    ]
    ax_r.legend(handles=handles, loc='lower left', fontsize=7.4, handlelength=2.1, borderaxespad=0.5)

    fig.suptitle(
        f'Better proxy classifier, worse detector: {pm["label"]} cuts valid CE {ce_ratio:.1f}× '
        f'({pm["mean_sel_va"]:.1f}% acc) while ToyConveyor decays {fmt_signed(tc_drop, 1)} pts after ep {pk_ep}',
        x=0.01, ha='left', fontsize=10.2, fontweight='bold', y=1.02,
    )
    save(fig, 'fig4_proxy_vs_detection.png')


if __name__ == '__main__':
    fig1_machines()
    fig2_overall()
    fig3_probe()
    fig4_proxy_vs_detection()
