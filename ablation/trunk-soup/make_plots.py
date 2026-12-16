"""Figures for ablation/trunk-soup. Reads scores/ only (plus ../aug-ops/scores and
../nogain-ensemble/scores for independent ao_nogain seeds and hom4_nogain); skips a figure
(or cross-study comparator) whose inputs are missing.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Colour: forks are ao_nogain models, so green as in ../aug-ops and ../nogain-ensemble; the soup
(the new single network) orange; the fork score-ensemble (E1′ / E2′) blue; independent seeds,
hom4_nogain, and the trunk's own second half achromatic. Green is below 3:1 on the surface, so
green marks carry dark-ink direct labels.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from scores_path import scores_csv  # noqa: E402

SCORES = os.path.join(HERE, 'scores')
PLOTS = os.path.join(HERE, 'plots')
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
TRUNKS = (2050, 2051)
P = 'SCLTFSTgramMFN_ts_'
INDEP = [f'SCLTFSTgramMFN_ao_nogain_s{s}' for s in range(2040, 2048)]
DPI = 170

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_delta(v, prec=2):
    """Signed delta with unicode minus (−)."""
    return f'{v:+.{prec}f}'.replace('-', '−')


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def r0(run, ds, scope='overall', machine='ALL'):
    """eval.py CSV value(s) in points; None if missing."""
    try:
        rows = read(scores_csv(run, ds))
    except Exception:   # noqa: BLE001 -- scores_path raises when the run has no scores dir
        return None
    if not rows:
        return None
    for x in rows:
        if x['scope'] == scope and x['machine'] == machine:
            return {k: 100 * float(x[k]) for k in ('AUC', 'pAUC', 'mAUC')}
    return None


def forks(t):
    return [f'{P}fork_s{t}_f{f}' for f in (1, 2, 3, 4)]


def fig1():
    sysrows = read(os.path.join(SCORES, 'systems.csv'))
    e1 = {}
    if sysrows:
        for x in sysrows:
            if x['rule'] == 'E1p' and x['system'].startswith(f'{P}E1p4_'):
                e1[(int(x['system'][-4:]), x['dataset'])] = float(x['AUC'])
    if r0(f'{P}soup4_s2050', 'dev') is None:
        print('skip fig1 (no soup scores)')
        return
    dev_gains, ev_soups = [], []
    iv_eval = []
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=False)
    for ax, ds in zip(axes, ('dev', 'eval')):
        for xi, t in enumerate(TRUNKS):
            fv = [r0(r, ds)['AUC'] for r in forks(t)]
            mf = float(np.mean(fv))
            s4 = r0(f'{P}soup4_s{t}', ds)['AUC']
            if ds == 'dev':
                dev_gains.append(s4 - mf)
            else:
                ev_soups.append(s4)
            jit = np.linspace(-0.12, 0.12, len(fv))
            ax.scatter(xi + jit - 0.15, fv, s=22, color=GREEN, zorder=3, label='fork (alone)' if xi == 0 else None)
            ax.hlines(mf, xi - 0.32, xi + 0.02, color=GREEN, lw=1.6, zorder=2,
                      label='mean fork' if xi == 0 else None)
            ax.scatter([xi + 0.12], [s4], marker='D', s=46, color=ORANGE, zorder=4,
                       label='soup of 4 forks (one network)' if xi == 0 else None)
            ax.scatter([xi + 0.12], [r0(f'{P}soup5_s{t}', ds)['AUC']], marker='D', s=46, facecolor='none',
                       edgecolor=ORANGE, zorder=4, label='soup of 5 (+ trunk)' if xi == 0 else None)
            ax.scatter([xi + 0.26], [r0(f'{P}trunk_s{t}', ds)['AUC']], marker='x', s=36, color=INK_2, zorder=4,
                       label='trunk, own 2nd half' if xi == 0 else None)
            if (t, ds) in e1:
                ax.scatter([xi + 0.38], [e1[(t, ds)]], marker='s', s=36, color=BLUE, zorder=4,
                           label='E1′ over 4 forks (4 networks)' if xi == 0 else None)
            ax.text(xi - 0.15, min(fv) - 0.055, 'forks', color=INK_2, ha='center', va='top', fontsize=8)
        iv = [v['AUC'] for v in (r0(r, ds) for r in INDEP) if v]
        if iv:
            if ds == 'eval':
                iv_eval = iv
            ax.scatter(2 + np.linspace(-0.15, 0.15, len(iv)), iv, s=18, color=MUTED, zorder=3,
                       label='independent ao_nogain seed')
            ax.hlines(np.mean(iv), 1.78, 2.22, color=MUTED, lw=1.5)
        if ds == 'dev':
            ax.axhline(95.71, color=INK_2, lw=0.8, ls=':')
            ax.text(-0.5, 95.715, 'paper 95.71', color=INK_2, fontsize=8, va='bottom', ha='left')
        ax.set_xticks([0, 1, 2], ['trunk s2050', 'trunk s2051', 'independent\n8 seeds'])
        ax.set_xlim(-0.55, 2.5)
        ax.set_ylabel(f'{ds} AUC, R0 (points)')
        ax.grid(axis='y')
        ax.set_title(ds, loc='left', fontsize=10)
    assert all(g < 0.15 for g in dev_gains), f'unexpected dev soup gain: {dev_gains}'
    if iv_eval:
        ev_shift = float(np.mean(ev_soups) - np.mean(iv_eval))
        assert ev_shift > 0.5, f'expected lucky eval trunks, got {ev_shift:.2f}'
        ev_clause = f'both trunks sit {fmt_delta(ev_shift)} above indep. on eval'
    else:
        ev_clause = 'both trunks sit high on eval'
    axes[1].legend(loc='lower left', fontsize=7.5, ncol=1)
    fig.suptitle(
        f'R0: soup4 tracks E1′ but adds only {fmt_delta(dev_gains[0])}/{fmt_delta(dev_gains[1])} dev over mean fork; {ev_clause}',
        x=0.01, y=0.985, ha='left', fontsize=10.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(PLOTS, 'fig1_soup_vs_forks.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print('wrote fig1')


def fig2():
    if r0(f'{P}soup4_s2050', 'dev', 'machine', 'fan') is None:
        print('skip fig2')
        return
    deltas = {}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.85), sharey=True)
    w = 0.36
    for ax, ds in zip(axes, ('dev', 'eval')):
        for k, t in enumerate(TRUNKS):
            d = [r0(f'{P}soup4_s{t}', ds, 'machine', m)['AUC'] -
                 np.mean([r0(r, ds, 'machine', m)['AUC'] for r in forks(t)]) for m in MACH]
            deltas[(ds, t)] = dict(zip(MACH, d))
            ax.bar(np.arange(len(MACH)) + (k - 0.5) * w, d, w, color=ORANGE, alpha=1.0 if k == 0 else 0.45,
                   label=f'trunk s{t}')
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(range(len(MACH)), MACH, fontsize=8)
        ax.set_title(f'{ds}: soup of 4 − mean fork (AUC, R0)', loc='left', fontsize=10)
        ax.grid(axis='y')
    max_dev = max(max(deltas[('dev', t)].values()) for t in TRUNKS)
    max_eval = max(max(deltas[('eval', t)].values()) for t in TRUNKS)
    tc_e50 = deltas[('eval', 2050)]['ToyConveyor']
    car_e50 = deltas[('eval', 2050)]['ToyCar']
    tc_e51 = deltas[('eval', 2051)]['ToyConveyor']
    assert car_e50 > tc_e50 and tc_e51 < 0, 'P4 expected to fail on both trunks on eval'
    axes[0].set_ylabel('Δ AUC (points)')
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f'Per-machine soup4 − mean fork stays small (≤ +{max_dev:.2f} dev, ≤ +{max_eval:.2f} eval); '
        f'ToyConveyor drops {fmt_delta(tc_e51)} on s2051 eval (P4 fails)',
        x=0.01, y=0.98, ha='left', fontsize=10.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(PLOTS, 'fig2_machines.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print('wrote fig2')


def fig3():
    def probe(run):
        return read(os.path.join(SCORES, run, 'probe.csv'))
    if not probe(f'{P}trunk_s2050'):
        print('skip fig3')
        return
    tc_spreads, ov_spreads = [], []
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.1), sharex=True)
    for col, t in enumerate(TRUNKS):
        for row, key in enumerate(('AUC', 'ToyConveyor_AUC')):
            ax = axes[row, col]
            tr = probe(f'{P}trunk_s{t}')
            ep = [int(x['epoch']) for x in tr if int(x['epoch']) >= 100]
            ax.plot(ep, [100 * float(x[key]) for x in tr if int(x['epoch']) >= 100], color=INK_2, lw=1.6,
                    label='trunk (own 2nd half)')
            by_ep = {}
            for i, r in enumerate(forks(t)):
                pr = probe(r) or []
                ax.plot([int(x['epoch']) for x in pr], [100 * float(x[key]) for x in pr], color=GREEN, lw=0.95,
                        alpha=0.85, label='forks 1–4' if i == 0 else None)
                for x in pr:
                    e = int(x['epoch'])
                    if e >= 200:
                        by_ep.setdefault(e, []).append(100 * float(x[key]))
            sp = max((max(v) - min(v) for v in by_ep.values() if len(v) == 4), default=0.0)
            (ov_spreads if row == 0 else tc_spreads).append(sp)
            ax.axvline(150, color=MUTED, lw=0.8, ls='--')
            ax.set_title(f'trunk s{t}: dev {key.replace("_", " ")} (probe, EMA net)', loc='left', fontsize=9.5)
            ax.grid()
            if row == 1:
                ax.set_xlabel('epoch')
                lo = min(100 * float(x[key]) for x in tr if int(x['epoch']) >= 200)
                ax.set_ylim(lo - 3, None)
            else:
                ax.set_ylim(90, None)
    assert max(ov_spreads) < 0.5 and 1.2 <= min(tc_spreads) <= max(tc_spreads) <= 2.0, (ov_spreads, tc_spreads)
    axes[0, 0].legend(fontsize=8, loc='lower right')
    fig.suptitle(
        f'Forks track their trunk on dev AUC after epoch 150 (≤ {max(ov_spreads):.2f} spread); '
        f'they diverge only on ToyConveyor ({min(tc_spreads):.1f}–{max(tc_spreads):.1f} points)',
        x=0.01, y=0.99, ha='left', fontsize=10.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(PLOTS, 'fig3_probe_curves.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print('wrote fig3')


def fig4():
    sys_path = os.path.join(SCORES, 'systems.csv')
    sysrows = read(sys_path)
    if not sysrows:
        print('skip fig4 (missing scores/systems.csv)')
        return
    tbl = {(r['system'], r['rule'], r['dataset']): r for r in sysrows}

    def get_sys(name, rule, ds, col):
        return float(tbl[(name, rule, ds)][col])

    # Load trunk S1'/E2' metrics
    trunk_data = {}
    for t in TRUNKS:
        for ds, col in (('dev', 'AUC'), ('eval', 'mean_AUC_pAUC')):
            fvs = [get_sys(f'{P}fork_s{t}_f{i}', 'S1p', ds, col) for i in (1, 2, 3, 4)]
            mf = float(np.mean(fvs))
            s4 = get_sys(f'{P}soup4_s{t}', 'S1p', ds, col)
            e2 = get_sys(f'{P}E2p4_s{t}', 'E2p', ds, col)
            trunk_data[(t, ds)] = {'forks': fvs, 'mean': mf, 'soup4': s4, 'e2p4': e2}

    # Cross-study independent baseline (gracefully optional)
    cdev = read(os.path.join(HERE, '..', 'nogain-ensemble', 'scores', 'combos_dev.csv'))
    ceval = read(os.path.join(HERE, '..', 'nogain-ensemble', 'scores', 'combos_eval.csv'))
    s1p = read(os.path.join(HERE, '..', 'aug-ops', 'scores', 's1p.csv'))
    has_indep = bool(cdev and ceval and s1p)
    ind_dev_gap = ind_eval_gap = None
    if has_indep:
        ind_dev_s1p = [float(r['AUC']) for r in s1p
                       if r['run'].startswith('SCLTFSTgramMFN_ao_nogain_') and r['rule'] == 'S1p' and r['dataset'] == 'dev']
        ind_eval_s1p = [float(r['mean_AUC_pAUC']) for r in s1p
                        if r['run'].startswith('SCLTFSTgramMFN_ao_nogain_') and r['rule'] == 'S1p' and r['dataset'] == 'eval']
        hom_dev = [float(r['mean']) for r in cdev
                   if r['family'] == 'hom4_nogain' and r['scope'] == 'overall' and r['metric'] == 'AUC']
        hom_eval = [float(r['mean']) for r in ceval
                    if r['family'] == 'hom4_nogain' and r['scope'] == 'overall' and r['metric'] == 'mean_AUC_pAUC']
        if ind_dev_s1p and ind_eval_s1p and hom_dev and hom_eval:
            ind_dev_gap = hom_dev[0] - float(np.mean(ind_dev_s1p))
            ind_eval_gap = hom_eval[0] - float(np.mean(ind_eval_s1p))
        else:
            has_indep = False
            print('fig4 notice: incomplete cross-study rows, omitting hom4_nogain comparator')
    else:
        print('fig4 notice: missing cross-study CSVs (nogain-ensemble/aug-ops), omitting hom4_nogain comparator')

    dev_conn = {t: trunk_data[(t, 'dev')]['soup4'] - trunk_data[(t, 'dev')]['e2p4'] for t in TRUNKS}
    eval_conn = {t: trunk_data[(t, 'eval')]['soup4'] - trunk_data[(t, 'eval')]['e2p4'] for t in TRUNKS}
    max_dev_conn = max(abs(v) for v in dev_conn.values())
    max_eval_conn = max(abs(v) for v in eval_conn.values())
    assert max_dev_conn < 0.015, f'expected dev soup4≈E2p4 within 0.015, got {max_dev_conn:.4f}'
    assert max_eval_conn < 0.025, f'expected eval soup4≈E2p4 within 0.025, got {max_eval_conn:.4f}'

    fork_dev_gap = {t: trunk_data[(t, 'dev')]['e2p4'] - trunk_data[(t, 'dev')]['mean'] for t in TRUNKS}
    fork_eval_gap = {t: trunk_data[(t, 'eval')]['e2p4'] - trunk_data[(t, 'eval')]['mean'] for t in TRUNKS}

    fig = plt.figure(figsize=(11.4, 5.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], hspace=0.42, wspace=0.26)
    ax_dev = fig.add_subplot(gs[0, 0])
    ax_ev = fig.add_subplot(gs[1, 0], sharex=ax_dev)
    ax_p2 = fig.add_subplot(gs[:, 1])

    # Left panels: S1'/E2' connectivity (dev AUC top, eval mean(AUC, pAUC) bottom)
    for ax, ds, ylabel, title, ylim in (
        (ax_dev, 'dev', 'dev AUC (points)', 'A. Basin connectivity under S1′/E2′ — dev AUC', (96.22, 96.83)),
        (ax_ev, 'eval', 'eval mean(AUC, pAUC)', 'eval mean(AUC, pAUC)', (94.26, 94.81)),
    ):
        for xi, t in enumerate(TRUNKS):
            d = trunk_data[(t, ds)]
            jit = np.linspace(-0.07, 0.07, len(d['forks']))
            ax.scatter(xi - 0.24 + jit, d['forks'], s=18, color=GREEN, alpha=0.7, zorder=3,
                       label='fork (S1′)' if (xi == 0 and ds == 'dev') else None)
            ax.hlines(d['mean'], xi - 0.35, xi - 0.13, color=GREEN, lw=2.0, zorder=4,
                      label='mean fork (S1′)' if (xi == 0 and ds == 'dev') else None)
            ax.scatter([xi + 0.04], [d['soup4']], marker='D', s=52, color=ORANGE, zorder=5,
                       label='soup4 (S1′, 1 net)' if (xi == 0 and ds == 'dev') else None)
            ax.scatter([xi + 0.25], [d['e2p4']], marker='s', s=46, color=BLUE, zorder=5,
                       label='E2′ (4 forks)' if (xi == 0 and ds == 'dev') else None)
            ax.plot([xi + 0.04, xi + 0.25], [d['soup4'], d['e2p4']], color=INK_2, lw=0.9, ls=':', zorder=4)
            # Dark-ink direct value labels
            ax.text(xi - 0.24, min(d['forks']) - 0.025, f'mean {d["mean"]:.2f}', color=INK_2,
                    ha='center', va='top', fontsize=7.8)
            hi = max(d['soup4'], d['e2p4'])
            diff = d['soup4'] - d['e2p4']
            ax.text(xi + 0.145, hi + 0.032,
                    f'{d["soup4"]:.2f} vs {d["e2p4"]:.2f}\n(Δ {fmt_delta(diff)})',
                    color=INK, ha='center', va='bottom', fontsize=7.8, linespacing=1.15)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.52, 1.50)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', fontsize=9.8)
        ax.grid(axis='y')

    ax_ev.set_xticks([0, 1], ['trunk s2050', 'trunk s2051'])
    ax_dev.tick_params(labelbottom=False)
    ax_dev.legend(loc='upper left', fontsize=7.6, ncol=2, columnspacing=1.0, handletextpad=0.4)

    # Right panel: P2 diversity gap E2'(4) - mean single
    groups = ['trunk s2050\n(4 forks)', 'trunk s2051\n(4 forks)']
    dev_vals = [fork_dev_gap[t] for t in TRUNKS]
    ev_vals = [fork_eval_gap[t] for t in TRUNKS]
    if has_indep:
        groups.append('hom4_nogain\n(4 indep. seeds)')
        dev_vals.append(ind_dev_gap)
        ev_vals.append(ind_eval_gap)

    x = np.arange(len(groups))
    w = 0.34
    for i in range(len(groups)):
        is_indep = has_indep and i == 2
        c_dev = INK_2 if is_indep else BLUE
        c_ev_edge = INK_2 if is_indep else BLUE
        c_ev_face = '#b8b7b2' if is_indep else '#a5c6ef'
        ax_p2.bar(x[i] - w / 2, dev_vals[i], w, color=c_dev, edgecolor=c_dev, lw=0.9, zorder=3)
        ax_p2.bar(x[i] + w / 2, ev_vals[i], w, color=c_ev_face, edgecolor=c_ev_edge, lw=0.9,
                  hatch='///', zorder=3)
        if has_indep and not is_indep:
            pct_d = 100.0 * dev_vals[i] / ind_dev_gap
            pct_e = 100.0 * ev_vals[i] / ind_eval_gap
            lbl_d = f'{fmt_delta(dev_vals[i])}\n({pct_d:.0f}%)'
            lbl_e = f'{fmt_delta(ev_vals[i])}\n({pct_e:.0f}%)'
        else:
            lbl_d = fmt_delta(dev_vals[i])
            lbl_e = fmt_delta(ev_vals[i])
        ax_p2.text(x[i] - w / 2, dev_vals[i] + 0.018, lbl_d, color=INK, ha='center', va='bottom',
                   fontsize=8.2, linespacing=1.15)
        ax_p2.text(x[i] + w / 2, ev_vals[i] + 0.018, lbl_e, color=INK, ha='center', va='bottom',
                   fontsize=8.2, linespacing=1.15)

    if has_indep:
        p2_bar = 0.60 * ind_dev_gap
        assert all(fork_dev_gap[t] <= p2_bar for t in TRUNKS), 'P2 bound unexpectedly failed'
        pct_devs = [100.0 * fork_dev_gap[t] / ind_dev_gap for t in TRUNKS]
        assert all(p < 20.0 for p in pct_devs), f'unexpected fork diversity share: {pct_devs}'
        ax_p2.axhline(p2_bar, color=INK_2, lw=1.1, ls='--', zorder=2)
        ax_p2.text(-0.42, p2_bar + 0.018, f'P2 bound: 60% of indep. dev ({fmt_delta(p2_bar)})',
                   color=INK_2, ha='left', va='bottom', fontsize=8.2)
        ymax = max(ind_dev_gap, ind_eval_gap) + 0.14
    else:
        ymax = max(dev_vals + ev_vals) + 0.15

    ax_p2.set_ylim(0, ymax)
    ax_p2.set_xlim(-0.52, len(groups) - 0.48)
    ax_p2.set_xticks(x, groups, fontsize=8.5)
    ax_p2.set_ylabel('E2′(4) − mean single S1′ (points)')
    ax_p2.set_title('B. P2 diversity gap: forks vs independent seeds', loc='left', fontsize=9.8)
    ax_p2.grid(axis='y')
    handles = [
        Patch(facecolor=BLUE, edgecolor=BLUE, label='forks: dev AUC'),
        Patch(facecolor='#a5c6ef', edgecolor=BLUE, hatch='///', label='forks: eval mean(AUC, pAUC)'),
    ]
    if has_indep:
        handles += [
            Patch(facecolor=INK_2, edgecolor=INK_2, label='indep. seeds: dev AUC'),
            Patch(facecolor='#b8b7b2', edgecolor=INK_2, hatch='///', label='indep. seeds: eval mean(AUC, pAUC)'),
        ]
    ax_p2.legend(handles=handles, loc='upper left', fontsize=7.8)

    if has_indep:
        suptitle = (
            f'Under S1′/E2′, soup4 matches E2′(4 forks) within {max_dev_conn:.2f} dev ({max_eval_conn:.2f} eval), '
            f'but forks keep only {min(pct_devs):.0f}–{max(pct_devs):.0f}% of independent-seed diversity'
        )
    else:
        suptitle = (
            f'Under S1′/E2′, soup4 matches E2′(4 forks) within {max_dev_conn:.2f} dev ({max_eval_conn:.2f} eval), '
            f'adding only +{min(fork_dev_gap.values()):.2f}–{max(fork_dev_gap.values()):.2f} dev over mean fork'
        )
    fig.suptitle(suptitle, x=0.01, y=0.975, ha='left', fontsize=10.2)
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.07, right=0.98)
    fig.savefig(os.path.join(PLOTS, 'fig4_s1p_connectivity_and_diversity.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print('wrote fig4')


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
    fig4()
