"""Figures for ablation/nogain-ensemble. Reads scores/ (plus ../aug-ops/scores/s1p.csv) only; skips missing inputs.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Palette (max 3 categorical slots + achromatic references):
  fig1–fig3: nogain = green (#1baf7a, dark-ink labelled), aug = blue (#2a78d6), mixed = orange (#eb6834),
             references (F20, relu8) = achromatic.
  fig4:      dev = blue (#2a78d6), eval = orange (#eb6834), other ToyCar IDs / baselines = achromatic.
"""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, 'scores')
AUG_OPS_S1P = os.path.join(HERE, '..', 'aug-ops', 'scores', 's1p.csv')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
SYSTEMS = ['G8', 'GA16', 'F20g', 'A8', 'F20', 'relu8']
KIND = {'G8': GREEN, 'GA16': ORANGE, 'F20g': ORANGE, 'A8': BLUE, 'F20': INK_2, 'relu8': MUTED,
        'hom4_nogain': GREEN, 'hom4_aug': BLUE}
LABEL = {'G8': 'G8  nogain ×8', 'GA16': 'GA16  nogain + aug', 'F20g': 'F20g  plain/gate/eca + nogain',
         'A8': 'A8  aug ×8 (bar)', 'F20': 'F20  plain/gate/eca + aug', 'relu8': 'relu8  old ×8'}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(v, digits=2, zero_unsigned=False):
    s = f'{v:+.{digits}f}'
    if zero_unsigned and float(s) == 0.0:
        return f'{0.0:.{digits}f}'
    return s.replace('-', '−')


def read(name):
    p = os.path.join(SCORES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def read_path(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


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
        out.setdefault(x['family'], {})[(x['scope'], x['metric'])] = (
            float(x['mean']), float(x['p05']), float(x['p95']), float(x['frac_pos']) if x['frac_pos'] else None)
    return out


def perid(ds):
    r = read(f'perid_{ds}.csv')
    if not r:
        return None
    out = {}
    for x in r:
        out.setdefault(x['system'], {})[(x['machine'], x['id'])] = float(x['AUC'])
    return out


def boot(ds):
    p = os.path.join(SCORES, f'bootstrap_{ds}.json')
    return json.load(open(p)) if os.path.exists(p) else None


def single_s1p():
    rows = read_path(AUG_OPS_S1P)
    if not rows:
        return None
    out = {}
    for ds in ('dev', 'eval'):
        g = {r['run'].rsplit('_s', 1)[1]: float(r['mean_AUC_pAUC'])
             for r in rows if r['rule'] == 'S1p' and r['dataset'] == ds and 'ao_nogain_s' in r['run']}
        a = {r['run'].rsplit('_s', 1)[1]: float(r['mean_AUC_pAUC'])
             for r in rows if r['rule'] == 'S1p' and r['dataset'] == ds and 'la_aug_s' in r['run']}
        seeds = sorted(set(g) & set(a))
        if seeds:
            diffs = np.array([g[s] - a[s] for s in seeds], dtype=float)
            out[ds] = (float(diffs.mean()), float(np.percentile(diffs, 5)),
                       float(np.percentile(diffs, 95)), diffs)
    return out if out else None


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote plots/' + name)


def present(fn):
    return [ds for ds in ('dev', 'eval') if fn(ds)]


# ------------------------------------------------- fig1: every system against A8, dev and eval
def fig1_ladder():
    dss = present(systems)
    if not dss:
        print('skip fig1_ladder: no systems_*.csv')
        return
    s = {ds: systems(ds) for ds in dss}
    b = {ds: boot(ds) for ds in dss}
    if 'dev' in dss and b['dev']:
        assert s['dev']['G8']['mean_AUC_pAUC'] > s['dev']['A8']['mean_AUC_pAUC']
        assert b['dev']['G8']['mean_AUC_pAUC'][1] > 0
    if 'eval' in dss and b['eval']:
        lo_e, hi_e = b['eval']['G8']['mean_AUC_pAUC'][1:]
        assert lo_e <= 0 < hi_e, 'expected G8 eval paired 95% CI to include 0'
    fig, axes = plt.subplots(1, len(dss), figsize=(5.5 * len(dss), 3.7), sharey=True, squeeze=False)
    y = np.arange(len(SYSTEMS))[::-1]
    for ax, ds in zip(axes[0], dss):
        bar = s[ds]['A8']['mean_AUC_pAUC']
        ax.axvline(bar, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for yi, n in zip(y, SYSTEMS):
            v = s[ds][n]['mean_AUC_pAUC']
            ax.plot([bar, v], [yi, yi], color=KIND[n], lw=1.2, alpha=0.5, zorder=2)
            ax.scatter([v], [yi], s=50, color=KIND[n], edgecolor=SURFACE, lw=1.2, zorder=3)
            txt = f'{v:.2f}' + (f'  ({fmt_signed(v - bar)})' if n != 'A8' else '')
            if b[ds] and n in b[ds]:
                lo, hi = b[ds][n]['mean_AUC_pAUC'][1:]
                txt += f' [{fmt_signed(lo)}, {fmt_signed(hi)}]'
            ax.annotate(txt, (max(v, bar), yi), xytext=(8, 0), textcoords='offset points', va='center',
                        fontsize=7.5, color=INK)
        lo = min(s[ds][n]['mean_AUC_pAUC'] for n in SYSTEMS)
        hi = max(s[ds][n]['mean_AUC_pAUC'] for n in SYSTEMS)
        ax.set_xlim(lo - 0.15, hi + 1.05)
        ax.grid(axis='x')
        ax.set_title(f'{ds} set: mean(AUC, pAUC), E2′', loc='left', fontsize=9.5)
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels([LABEL[n] for n in SYSTEMS])
    parts = [f'{ds} {fmt_signed(s[ds]["G8"]["mean_AUC_pAUC"] - s[ds]["A8"]["mean_AUC_pAUC"])}' for ds in dss]
    if 'eval' in dss and b['eval']:
        lo, hi = b['eval']['G8']['mean_AUC_pAUC'][1:]
        parts[-1] += f' [{fmt_signed(lo)}, {fmt_signed(hi)}]' + (' — interval includes 0, D1 fails' if lo <= 0 else
                                                                ' — interval above 0')
    fig.suptitle('G8 − A8 on mean(AUC, pAUC): ' + ', '.join(parts), x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.03, 'Dashed = E2′[A8], the bar. Brackets: paired clip-bootstrap 95% vs A8 (2000 resamples). '
             'Green = nogain only, blue = aug only, orange = mixed, grey = references.',
             fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig1_ladder.png')


# ------------------------------------------------- fig2: 4-member families, seed-paired
def fig2_paired():
    dss = present(families)
    if not dss:
        print('skip fig2_paired: no combos_*.csv')
        return
    f = {ds: families(ds) for ds in dss}
    if 'dev' in dss:
        assert f['dev']['paired4'][('overall', 'mean_AUC_pAUC')][3] > 0.9
    if 'eval' in dss:
        assert 0 < f['eval']['paired4'][('overall', 'mean_AUC_pAUC')][0] < 0.10
        assert f['eval']['paired4'][('overall', 'mean_AUC_pAUC')][3] < 0.80
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    for j, ds in enumerate(dss):
        for k, fam in enumerate(('hom4_aug', 'hom4_nogain')):
            m, lo, hi, _ = f[ds][fam][('overall', 'mean_AUC_pAUC')]
            x = j * 1.2 + k * 0.45
            ax.plot([x, x], [lo, hi], color=KIND[fam], lw=1.4, zorder=2)
            ax.scatter([x], [m], s=46, color=KIND[fam], edgecolor=SURFACE, lw=1.2, zorder=3)
            ax.annotate(f'{fam[5:]} {m:.2f}', (x, hi), xytext=(0, 4), textcoords='offset points', ha='center',
                        fontsize=7.5, color=INK)
    ax.set_xticks([j * 1.2 + 0.225 for j in range(len(dss))])
    ax.set_xticklabels(dss)
    ax.set_xlim(-0.4, len(dss) * 1.2 - 0.3)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.1 * (ymax - ymin))
    ax.set_ylabel('mean(AUC, pAUC), E2′ (%)')
    ax.grid(axis='y')
    ax.set_title('4-member ensembles, all 70 seed subsets', loc='left', fontsize=9.5)

    ax = axes[1]
    keys = [('overall', 'AUC', 'AUC'), ('overall', 'pAUC', 'pAUC'), ('overall', 'mAUC', 'mAUC'),
            ('overall', 'mean_AUC_pAUC', 'mean')]
    w = 0.36
    for j, ds in enumerate(dss):
        for i, (scope, key, lab) in enumerate(keys):
            m, lo, hi, pos = f[ds]['paired4'][(scope, key)]
            x = i + (j - (len(dss) - 1) / 2) * w
            c = INK_2 if ds == 'dev' else INK
            ax.plot([x, x], [lo, hi], color=c, lw=1.4, alpha=0.6 if ds == 'dev' else 1, zorder=2)
            ax.scatter([x], [m], s=40, color=SURFACE if ds == 'dev' else c, edgecolor=c, lw=1.3, zorder=3)
            ax.annotate(f'{fmt_signed(m)}\n{100 * pos:.0f}%>0', (x, hi), xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=6.8, color=INK)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k[2] for k in keys])
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.25 * (ymax - ymin))
    ax.grid(axis='y')
    ax.set_ylabel('nogain − aug, same 4 seeds (points)')
    ax.set_title('paired Δ: hollow = dev, filled = eval', loc='left', fontsize=9.5)
    parts = [f'{ds} {fmt_signed(f[ds]["paired4"][("overall", "mean_AUC_pAUC")][0])} '
             f'({100 * f[ds]["paired4"][("overall", "mean_AUC_pAUC")][3]:.0f}% of subsets > 0)' for ds in dss]
    fig.suptitle('Seed-paired 4-member ensembles, nogain − aug on mean(AUC, pAUC): ' + ', '.join(parts),
                 x=0.02, ha='left', fontsize=10.5)
    fig.text(0.02, -0.04, 'Dot = mean over the 70 four-seed subsets of 2040–2047; line = 5–95% across subsets '
             '(model-choice noise, not test-set noise).', fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, 'fig2_paired.png')


# ------------------------------------------------- fig3: per machine, against A8
def fig3_machines():
    dss = present(systems)
    if not dss:
        print('skip fig3_machines: no systems_*.csv')
        return
    s = {ds: systems(ds) for ds in dss}
    for ds in dss:
        assert s[ds]['G8']['ToyConveyor'] - s[ds]['A8']['ToyConveyor'] > 0.5
    if 'eval' in dss:
        assert abs(s['eval']['G8']['ToyCar'] - s['eval']['A8']['ToyCar']) < 0.1
        assert s['eval']['F20g']['ToyCar'] - s['eval']['A8']['ToyCar'] > 1.5
    show = ['G8', 'GA16', 'F20g', 'F20']
    fig, axes = plt.subplots(1, len(dss), figsize=(5.4 * len(dss), 3.6), sharey=True, squeeze=False)
    w = 0.19
    for ax, ds in zip(axes[0], dss):
        for i, n in enumerate(show):
            d = [s[ds][n][m] - s[ds]['A8'][m] for m in MACH]
            xs = np.arange(len(MACH)) + (i - (len(show) - 1) / 2) * w
            hollow = n == 'GA16'   # GA16 and F20g are both mixed (orange): GA16 drawn hatched
            ax.bar(xs, d, width=w - 0.02, color=SURFACE if hollow else KIND[n], edgecolor=KIND[n],
                   hatch='////' if hollow else None, lw=1.0, label=n, zorder=2)
            if n == 'G8':
                for x, v in zip(xs, d):
                    ax.annotate(fmt_signed(v, digits=1, zero_unsigned=True), (x, v),
                                xytext=(0, 2 if v >= 0 else -9), textcoords='offset points',
                                ha='center', fontsize=6.5, color=INK)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(range(len(MACH)))
        ax.set_xticklabels(MACH, rotation=20)
        ax.grid(axis='y')
        ax.set_title(f'{ds} set: machine AUC − A8', loc='left', fontsize=9.5)
    axes[0][0].set_ylabel('Δ AUC vs E2′[A8] (points)')
    axes[0][-1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ds = dss[-1]
    tc = s[ds]['G8']['ToyCar'] - s[ds]['A8']['ToyCar']
    tv = s[ds]['G8']['ToyConveyor'] - s[ds]['A8']['ToyConveyor']
    f20g_tc = s[ds]['F20g']['ToyCar'] - s[ds]['A8']['ToyCar']
    fig.suptitle(f'Per machine vs A8 ({ds}): G8 ToyCar {fmt_signed(tc)}, ToyConveyor {fmt_signed(tv)}; '
                 f'F20g ToyCar {fmt_signed(f20g_tc)}',
                 x=0.02, ha='left', fontsize=10.5)
    fig.tight_layout()
    save(fig, 'fig3_machines.png')


# ------------------------------------------------- fig4: ToyCar per-ID tradeoff & n=1,4,8 scaling
def fig4_toycar_ids_and_scaling():
    pd_dev, pd_eval = perid('dev'), perid('eval')
    s_dev, s_eval = systems('dev'), systems('eval')
    f_dev, f_eval = families('dev'), families('eval')
    if not (pd_dev and pd_eval and s_dev and s_eval and f_dev and f_eval):
        print('skip fig4_toycar_ids_and_scaling: missing perid/systems/combos CSVs')
        return
    b_dev, b_eval = boot('dev'), boot('eval')
    s1 = single_s1p()
    if s1 is None:
        print('note fig4_toycar_ids_and_scaling: ../aug-ops/scores/s1p.csv missing; plotting n=4,8 only')

    # Data-backed assertions for Q2/B3 and scaling
    d_dev_id01 = pd_dev['G8'][('ToyCar', 'id_01')] - pd_dev['A8'][('ToyCar', 'id_01')]
    d_eval_id05 = pd_eval['G8'][('ToyCar', 'id_05')] - pd_eval['A8'][('ToyCar', 'id_05')]
    f20g_id05 = pd_eval['F20g'][('ToyCar', 'id_05')]
    f20_id05 = pd_eval['F20'][('ToyCar', 'id_05')]
    assert d_dev_id01 < -0.8, f'expected G8 dev ToyCar id_01 give-back, got {d_dev_id01}'
    assert abs(d_eval_id05) < 0.1, f'expected no mirror gain on eval id_05, got {d_eval_id05}'
    assert f20g_id05 > 92.0 and f20_id05 > 92.0, 'expected mixed ensembles to repair eval id_05 above 92'
    other_dev_ids = ('id_02', 'id_03', 'id_04')
    other_eval_ids = ('id_06', 'id_07')
    other_vals = ([pd_dev[sys][('ToyCar', i)] for sys in SYSTEMS for i in other_dev_ids] +
                  [pd_eval[sys][('ToyCar', i)] for sys in SYSTEMS for i in other_eval_ids])
    assert min(other_vals) > 98.5, 'expected all non-id_01/id_05 ToyCar IDs near ceiling'

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.4, 4.2),
                                     gridspec_kw={'width_ratios': [1.26, 1.0], 'wspace': 0.28})

    # ---------- Left panel: ToyCar dev id_01 vs eval id_05 (plus ceiling cluster of other 5 IDs)
    order = ['A8', 'GA16', 'G8', 'F20g', 'F20', 'relu8']
    short_lab = {
        'A8': 'A8  (bar)',
        'GA16': 'GA16',
        'G8': 'G8',
        'F20g': 'F20g',
        'F20': 'F20',
        'relu8': 'relu8',
    }
    ys = np.array([5.35, 4.35, 3.35, 2.0, 1.0, 0.0])

    # Subtle shaded band for the remaining 5 ToyCar IDs near ceiling
    other_lo, other_hi = min(other_vals), max(other_vals)
    ax_l.axvspan(other_lo - 0.12, 100.15, color=GRID, alpha=0.45, zorder=0)

    # A8 vertical references for dev id_01 and eval id_05
    a8_dev = pd_dev['A8'][('ToyCar', 'id_01')]
    a8_eval = pd_eval['A8'][('ToyCar', 'id_05')]
    ax_l.axvline(a8_dev, color=BLUE, lw=0.85, ls=(0, (4, 3)), alpha=0.45, zorder=1)
    ax_l.axvline(a8_eval, color=ORANGE, lw=0.85, ls=(0, (4, 3)), alpha=0.45, zorder=1)
    ax_l.axhline(2.675, color=GRID, lw=0.9, ls='--', zorder=1)

    for yi, sys in zip(ys, order):
        v_dev = pd_dev[sys][('ToyCar', 'id_01')]
        v_eval = pd_eval[sys][('ToyCar', 'id_05')]
        ax_l.plot([v_dev, v_eval], [yi, yi], color=MUTED, lw=1.1, alpha=0.55, zorder=2)
        ax_l.scatter([v_dev], [yi], s=54, color=BLUE, edgecolor=SURFACE, lw=1.2, zorder=4,
                     label='dev id_01' if sys == 'A8' else None)
        ax_l.scatter([v_eval], [yi], s=54, color=ORANGE, edgecolor=SURFACE, lw=1.2, zorder=4,
                     label='eval id_05' if sys == 'A8' else None)
        # Remaining 5 ToyCar IDs on same row
        ov = ([pd_dev[sys][('ToyCar', i)] for i in other_dev_ids] +
              [pd_eval[sys][('ToyCar', i)] for i in other_eval_ids])
        ax_l.scatter(ov, [yi] * len(ov), s=15, color=MUTED, alpha=0.75, zorder=3,
                     label='other 5 IDs' if sys == 'A8' else None)

        # Direct value labels placed cleanly on outer sides to avoid any collision
        if v_eval < v_dev:
            # Shift-only block: eval on left, dev on right
            ev_txt = f'{v_eval:.2f}'
            dv_txt = f'{v_dev:.2f}' + (f' ({fmt_signed(d_dev_id01)})' if sys == 'G8' else '')
            ax_l.annotate(ev_txt, (v_eval, yi), xytext=(-6, 0), textcoords='offset points',
                          ha='right', va='center', fontsize=7.5, color=INK)
            ax_l.annotate(dv_txt, (v_dev, yi), xytext=(6, 0), textcoords='offset points',
                          ha='left', va='center', fontsize=7.5, color=INK)
        else:
            # Non-aug mixed block: dev on left, eval on right
            dv_txt = f'{v_dev:.2f}'
            ev_txt = f'{v_eval:.2f}' + (f' ({fmt_signed(v_eval - a8_eval)})' if sys == 'F20g' else '')
            ax_l.annotate(dv_txt, (v_dev, yi), xytext=(-6, 0), textcoords='offset points',
                          ha='right', va='center', fontsize=7.5, color=INK)
            ax_l.annotate(ev_txt, (v_eval, yi), xytext=(6, 0), textcoords='offset points',
                          ha='left', va='center', fontsize=7.5, color=INK)

    ax_l.text(84.1, 2.82, 'shift-only members', fontsize=7.2, color=INK_2, style='italic', va='bottom')
    ax_l.text(84.1, 2.50, 'with non-aug members', fontsize=7.2, color=INK_2, style='italic', va='top')
    ax_l.text(99.5, 5.82, f'other 5 IDs\n({other_lo:.1f}–100)', fontsize=7.0, color=INK_2,
              ha='center', va='bottom')

    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([short_lab[s] for s in order])
    ax_l.set_xlim(83.8, 100.7)
    ax_l.set_ylim(-0.6, 6.25)
    ax_l.set_xlabel('ToyCar per-ID AUC (%)')
    ax_l.grid(axis='x')
    ax_l.legend(loc='upper left', bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=7.5,
                handletextpad=0.3, columnspacing=0.9)
    ax_l.set_title('ToyCar IDs: G8 gives back dev id_01 with zero eval id_05 gain', loc='left', fontsize=9.2)

    # ---------- Right panel: nogain − aug Δ mean(AUC, pAUC) across n = 1, 4, 8
    ns = []
    if s1 and 'dev' in s1 and 'eval' in s1:
        ns.append(1)
    ns.extend([4, 8])

    series = {'dev': [], 'eval': []}
    for ds, f_ds, s_ds, b_ds in (('dev', f_dev, s_dev, b_dev), ('eval', f_eval, s_eval, b_eval)):
        for n in ns:
            if n == 1:
                m, lo, hi, pts = s1[ds]
                series[ds].append((n, m, lo, hi, pts))
            elif n == 4:
                m, lo, hi, _ = f_ds['paired4'][('overall', 'mean_AUC_pAUC')]
                series[ds].append((n, m, lo, hi, None))
            else:
                m = s_ds['G8']['mean_AUC_pAUC'] - s_ds['A8']['mean_AUC_pAUC']
                lo, hi = b_ds['G8']['mean_AUC_pAUC'][1:] if (b_ds and 'G8' in b_ds) else (m, m)
                series[ds].append((n, m, lo, hi, None))

    # Assertions on scaling trend
    for idx in range(len(ns)):
        assert series['dev'][idx][1] > series['eval'][idx][1], 'expected dev Δ > eval Δ at every n'
    assert series['eval'][-1][2] <= 0 < series['eval'][-1][3], 'expected n=8 eval 95% CI to include 0'

    xpos = np.arange(len(ns), dtype=float)
    dodge = {'dev': -0.13, 'eval': 0.13}
    col = {'dev': BLUE, 'eval': ORANGE}

    ax_r.axhline(0, color=INK_2, lw=0.85, zorder=1)
    for ds in ('dev', 'eval'):
        xs = xpos + dodge[ds]
        ms = [t[1] for t in series[ds]]
        ax_r.plot(xs, ms, color=col[ds], lw=1.35, alpha=0.65, zorder=2)
        for xi, (n, m, lo, hi, pts) in zip(xs, series[ds]):
            if pts is not None:
                rng = np.random.default_rng(0 if ds == 'dev' else 1)
                jit = rng.uniform(-0.035, 0.035, size=len(pts))
                ax_r.scatter(xi + jit, pts, s=14, color=col[ds], alpha=0.28, linewidths=0, zorder=2)
            if n == 8:
                ax_r.errorbar([xi], [m], yerr=[[m - lo], [hi - m]], fmt='none',
                              ecolor=col[ds], elinewidth=1.7, capsize=3.5, capthick=1.3, zorder=3)
            else:
                ax_r.plot([xi, xi], [lo, hi], color=col[ds], lw=1.4, alpha=0.85, zorder=3)
            ax_r.scatter([xi], [m], s=54, color=col[ds], edgecolor=SURFACE, lw=1.2, zorder=4,
                         label=ds if xi == xs[0] else None)
            # Direct value labels placed cleanly above upper error bar / dot
            if n == 8:
                lbl = f'{fmt_signed(m)}\n[{fmt_signed(lo)}, {fmt_signed(hi)}]'
            else:
                lbl = fmt_signed(m)
            offset_x = -4 if ds == 'dev' else 4
            ha = 'right' if ds == 'dev' else 'left'
            if n == 8:
                ax_r.annotate(lbl, (xi, hi if ds == 'dev' else lo),
                              xytext=(0, 5 if ds == 'dev' else -5), textcoords='offset points',
                              ha='center', va='bottom' if ds == 'dev' else 'top',
                              fontsize=7.1, color=INK)
            else:
                ax_r.annotate(lbl, (xi, m), xytext=(offset_x, 4 if ds == 'dev' else -4),
                              textcoords='offset points', ha=ha,
                              va='bottom' if ds == 'dev' else 'top', fontsize=7.5, color=INK)

    xlabels = {1: 'n = 1\n(8 seeds, 5–95%)', 4: 'n = 4\n(70 subsets, 5–95%)', 8: 'n = 8\n(G8−A8, 95% CI)'}
    ax_r.set_xticks(xpos)
    ax_r.set_xticklabels([xlabels[n] for n in ns], fontsize=8.0)
    ax_r.set_xlim(-0.48, len(ns) - 0.52)
    ymin, ymax = ax_r.get_ylim()
    ax_r.set_ylim(min(ymin, -0.68), max(ymax, 0.64))
    ax_r.set_ylabel('nogain − aug Δ mean(AUC, pAUC) (points)')
    ax_r.grid(axis='y')
    ax_r.legend(loc='upper right', fontsize=8)
    ax_r.set_title('Scaling n = 1 → 4 → 8: eval Δ stalls near +0.09', loc='left', fontsize=9.2)

    dev_n1 = f'{fmt_signed(series["dev"][0][1])} → ' if 1 in ns else ''
    eval_n1 = f'{fmt_signed(series["eval"][0][1])} → ' if 1 in ns else ''
    fig.suptitle(
        f'ToyCar id_01/id_05 failure mode (G8 {fmt_signed(d_dev_id01)} dev / {fmt_signed(d_eval_id05)} eval; '
        f'F20g {f20g_id05:.2f}) & ensemble scaling (eval {eval_n1}{fmt_signed(series["eval"][-1][1])}, '
        f'dev {dev_n1}{fmt_signed(series["dev"][-1][1])})',
        x=0.01, ha='left', fontsize=10.1,
    )
    fig.text(
        0.01, -0.04,
        'Left: dashed lines = A8 (dev id_01 94.35, eval id_05 86.81); grey dots = remaining 5 ToyCar IDs. '
        'Right: n = 1 (../aug-ops s1p.csv, faint dots = 8 paired seeds) & n = 4 show 5–95% seed/subset spread; '
        'n = 8 shows capped 95% paired clip-bootstrap CI.',
        fontsize=7.2, color=INK_2,
    )
    fig.tight_layout()
    save(fig, 'fig4_toycar_ids_and_scaling.png')


if __name__ == '__main__':
    fig1_ladder()
    fig2_paired()
    fig3_machines()
    fig4_toycar_ids_and_scaling()
