"""Figures for ablation/beats (WITH EXTERNAL PRETRAINING). Reads scores/ (and pooled-knn's and
optional phase3/beats-clean's committed scores/) only; skips a figure whose inputs are missing.

Run with /home/f74134118/anaconda3/bin/python (matplotlib lives in base).
Colour conventions (at most 3 categorical slots; baselines/literature achromatic):
  - figs 1-2: our from-scratch MFN (C1 single) blue; BEATs orange; literature achromatic.
  - fig 3:    F1 aqua/green (with dark-ink direct labels); F2 dark neutral; F1k hatched aqua.
  - fig 4:    BEATs seeds in orange shades.
  - fig 5:    dev blue; eval orange (paired with seed marker shapes on 1-seed additions).
"""
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.environ.get('BT_SCORES', os.path.join(HERE, 'scores'))      # the smoke test points these at results/
PLOTS = os.environ.get('BT_PLOTS', os.path.join(HERE, 'plots'))
PKNN = os.path.join(HERE, '..', 'pooled-knn', 'scores', 'confirm_metrics.csv')
BEATS_CLEAN_DEC = os.path.join(HERE, '..', '..', 'phase3', 'beats-clean', 'scores', 'decisions.json')
IS_DEFAULT_SCORES = os.path.abspath(SCORES) == os.path.abspath(os.path.join(HERE, 'scores'))
os.makedirs(PLOTS, exist_ok=True)

SURFACE, INK, INK_2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
RULES = ['S0', 'K', 'zKp', 'S1p', 'C1b']
SEEDS = ('2040', '2041', '2042')
TICKS = ['fan', 'pump', 'slider', 'ToyCar', 'Toy-\nConveyor', 'valve', 'mean']
TAG = 'with external pretraining (BEATs_iter3)'
# AnoPatch (arXiv 2406.11364) Table 1, mean of AUC and pAUC per machine
ANOPATCH = {'dev': dict(fan=86.46, pump=93.10, slider=99.20, ToyCar=96.10, ToyConveyor=73.20, valve=97.53),
            'eval': dict(fan=95.56, pump=94.34, slider=99.77, ToyCar=96.00, ToyConveyor=83.74, valve=96.26)}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.unicode_minus': True,
    'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': GRID,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
})


def fmt_signed(val, ndp=2):
    if abs(val) < 0.5 * (10 ** (-ndp)):
        return f'{0.0:.{ndp}f}'
    if val < 0:
        return f'\u2212{abs(val):.{ndp}f}'
    return f'+{val:.{ndp}f}'


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f)) if path.endswith('.csv') else json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(PLOTS, name), dpi=170, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print('wrote', name)


def c1_machine(ds):
    rows = read(PKNN)
    if not rows:
        return None
    out = {}
    for m in MACH + ['overall']:
        v = [float(r['Amean']) for r in rows if r['rule'] == 'C1' and r['dataset'] == ds and r['machine'] == m
             and r['system'].startswith('SCLTFSTgramMFN_ao_nogain')]
        out[m] = np.mean(v)
    return out


def fig1():
    """Per-machine Amean: BEATs single model (selected rule) vs our C1 single model vs AnoPatch."""
    sel = read(os.path.join(SCORES, 'selection.json'))
    if not sel:
        print('skip fig1 (no scores/selection.json)')
        return
    rule = sel['rule']
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    drawn = False
    for ax, ds in zip(axes, ('dev', 'eval')):
        rows, c1 = read(os.path.join(SCORES, f'single_{ds}.csv')), c1_machine(ds)
        if not rows or not c1:
            ax.set_visible(False)
            continue
        drawn = True
        runs = [r for r in rows if r['rule'] == rule and r['run'] != 'mean']
        x = np.arange(len(MACH) + 1)
        bt = [[float(r[m]) for r in runs] for m in MACH] + [[float(r['Amean']) for r in runs]]
        ours = [c1[m] for m in MACH] + [c1['overall']]
        ano = [ANOPATCH[ds][m] for m in MACH] + [np.mean(list(ANOPATCH[ds].values()))]
        ax.bar(x - 0.2, ours, 0.38, color=BLUE, label='ours, C1 single (8 seeds)')
        ax.bar(x + 0.2, [np.mean(b) for b in bt], 0.38, color=ORANGE, label=f'BEATs, {rule} (n={len(runs)})')
        for j, b in enumerate(bt):
            ax.scatter([x[j] + 0.2] * len(b), b, s=9, color=INK, zorder=3, lw=0)
        ax.scatter(x, ano, marker='_', s=160, color=INK_2, zorder=4, label='AnoPatch (published)')
        ax.set_xticks(x, TICKS, fontsize=8)
        lo = min(min(min(b) for b in bt), min(ours), min(ano))
        ax.set_ylim(min(70, 5 * np.floor((lo - 2) / 5)), 100.5)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(f'{ds}: mean of AUC and pAUC per machine', fontsize=9, loc='left')
        ax.set_ylabel('Amean (%)')
    if not drawn:
        plt.close(fig)
        print('skip fig1 (missing single_{dev,eval}.csv or pooled-knn confirm_metrics.csv)')
        return
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    title = f'Single models \u2014 BEATs {TAG}'
    rows, c1 = read(os.path.join(SCORES, 'single_eval.csv')), c1_machine('eval')
    if rows and c1:
        mean = {r_['rule']: r_ for r_ in rows if r_['run'] == 'mean'}[rule]
        d = {m: float(mean[m]) - c1[m] for m in MACH}
        delta_all = float(mean['Amean']) - c1['overall']
        dec = read(os.path.join(SCORES, 'decisions.json'))
        if IS_DEFAULT_SCORES:
            assert delta_all < -1.0 and d['ToyCar'] > 1.0 and d['ToyConveyor'] < -2.0
        verdict = ('passes' if dec['D1']['pass'] else 'fails') if dec else 'not scored'
        win = [m for m in MACH if d[m] > 1]
        lose = [m for m in MACH if d[m] < -2]
        lose_txt = ', '.join(lose[:-1]) + ' and ' + lose[-1] if len(lose) > 1 else ''.join(lose)
        title = (f'BEATs single model: eval Amean {fmt_signed(delta_all)} vs our C1 '
                 f'(D1 {verdict}); ahead on {", ".join(win)}, behind on {lose_txt}\n{TAG}')
    fig.suptitle(title, fontsize=10, x=0.01, ha='left', y=1.04)
    save(fig, 'fig1_single_per_machine.png')


def fig2():
    """Every single rule, per seed, dev vs eval."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    drawn = False
    for ax, ds in zip(axes, ('dev', 'eval')):
        rows = read(os.path.join(SCORES, f'single_{ds}.csv'))
        if not rows:
            ax.set_visible(False)
            continue
        drawn = True
        for j, rule in enumerate(RULES):
            v = [float(r['Amean']) for r in rows if r['rule'] == rule and r['run'] != 'mean']
            ax.scatter([j] * len(v), v, s=16, color=ORANGE, alpha=0.6, lw=0)
            ax.plot([j - 0.25, j + 0.25], [np.mean(v)] * 2, color=ORANGE, lw=2.2)
            ax.text(j, max(v) + 0.18, f'{np.mean(v):.2f}', ha='center', va='bottom', fontsize=8, color=INK_2)
        c1 = c1_machine(ds)
        if c1:
            ax.axhline(c1['overall'], color=BLUE, lw=1.2, ls='--')
            ax.text(len(RULES) - 0.52, c1['overall'] + 0.18, f'ours C1 ({c1["overall"]:.2f})',
                    color=BLUE, ha='right', va='bottom', fontsize=8)
            lo_y, hi_y = ax.get_ylim()
            ax.set_ylim(lo_y, max(hi_y, c1['overall'] + 1.45))
        ax.set_xticks(range(len(RULES)), ['R0', 'kNN\n(AnoPatch)', 'z kNN', 'S1\u2032', 'C1b'])
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(f'{ds}: overall Amean by scoring rule', fontsize=9, loc='left')
    if drawn:
        axes[0].set_ylabel('Amean (%)')
        best = {}
        for ds in ('dev', 'eval'):
            rows = read(os.path.join(SCORES, f'single_{ds}.csv')) or []
            mean = {r['rule']: float(r['Amean']) for r in rows if r['run'] == 'mean'}
            best[ds] = max(mean, key=mean.get) if mean else '?'
            if IS_DEFAULT_SCORES and mean:
                assert best[ds] == 'zKp' and mean['S0'] < mean['K'] < mean['zKp']
        names = dict(S0='R0', K='kNN', zKp='z kNN', S1p='S1\u2032', C1b='C1b')
        same = best['dev'] == best['eval']
        lead = (f'{names[best["dev"]]} is the best BEATs rule on dev and eval' if same else
                f'best BEATs rule: {names[best["dev"]]} (dev), {names[best["eval"]]} (eval)')
        fig.suptitle(f'{lead}; every rule is below our C1, R0 far below\n{TAG}', fontsize=10, x=0.01, ha='left', y=1.04)
        save(fig, 'fig2_rules.png')
    else:
        plt.close(fig)
        print('skip fig2 (missing single_{dev,eval}.csv)')


def fig3():
    """Fusion with E2′[A8]: per-machine Δ Amean of F1 / F2 / F1k vs A8, dev and eval."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    drawn = False
    for ax, ds in zip(axes, ('dev', 'eval')):
        rows = read(os.path.join(SCORES, f'systems_{ds}.csv'))
        if not rows:
            ax.set_visible(False)
            continue
        drawn = True
        S = {r['system']: r for r in rows}
        x = np.arange(len(MACH) + 1)
        arms = [a for a in (('F1', dict(color=GREEN)), ('F2', dict(color=INK_2)),
                            ('F1k', dict(color=SURFACE, edgecolor=GREEN, hatch='/////', lw=0.8))) if a[0] in S]
        w = 0.8 / len(arms)
        labels = {'F1': 'F1 = E2\u2032[A8 + B3] (pre-registered pick)', 'F2': 'F2 = E2\u2032[A8] + 8/3 \u03a3S1\u2032[B3]',
                  'F1k': 'F1k = E2\u2032[A8] + \u03a3zK\u2032[B3] (secondary, CE-free)'}
        for k, (f, style) in enumerate(arms):
            d = [float(S[f][m]) - float(S['A8'][m]) for m in MACH] + [float(S[f]['Amean']) - float(S['A8']['Amean'])]
            xs = x + (k - (len(arms) - 1) / 2) * w
            ax.bar(xs, d, w, label=labels[f], **style)
            ax.text(xs[-1], d[-1] + (0.08 if d[-1] >= 0 else -0.08), fmt_signed(d[-1]), ha='center', rotation=90,
                    va='bottom' if d[-1] >= 0 else 'top', fontsize=7, color=INK_2)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, TICKS, fontsize=8)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(f'{ds}: \u0394 Amean vs E2\u2032[A8]', fontsize=9, loc='left')
    if drawn:
        axes[0].set_ylabel('\u0394 Amean vs E2\u2032[A8] (pts)')
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.06))
        title = f'Fusing BEATs into our best ensemble \u2014 {TAG}'
        dec, ev = read(os.path.join(SCORES, 'decisions.json')), read(os.path.join(SCORES, 'systems_eval.csv'))
        if dec and ev:
            S = {r['system']: r for r in ev}
            d2 = dec['D2']
            dm = {m: float(S[d2['fusion']][m]) - float(S['A8'][m]) for m in MACH}
            top = max(dm, key=dm.get)
            if IS_DEFAULT_SCORES:
                assert d2['pass'] and d2['eval_delta'] >= 0.20 and dm['ToyCar'] > 1.5
            title = (f'Adding BEATs to E2\u2032[A8]: {d2["fusion"]} eval {fmt_signed(d2["eval_delta"])} '
                     f'(95% CI {fmt_signed(d2["eval_ci95"][0])}..{fmt_signed(d2["eval_ci95"][1])}, D2 '
                     f'{"passes" if d2["pass"] else "fails"}); largest gain {top} {fmt_signed(dm[top])}\n{TAG}')
        fig.suptitle(title, fontsize=10, x=0.01, ha='left', y=1.04)
        save(fig, 'fig3_fusion.png')
    else:
        plt.close(fig)
        print('skip fig3 (missing systems_{dev,eval}.csv)')


def fig4():
    """Training curves: validation loss and accuracy per optimizer step."""
    runs = sorted(d for d in os.listdir(SCORES) if os.path.isdir(os.path.join(SCORES, d))) if os.path.isdir(SCORES) else []
    curves = {r: read(os.path.join(SCORES, r, 'curve.csv')) for r in runs}
    curves = {r: c for r, c in curves.items() if c}
    if not curves:
        print('skip fig4 (no curve.csv files)')
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    shades = [ORANGE, '#b24a1f', '#f3a27c']
    for (r, c), col in zip(curves.items(), shades):
        st = [int(x['epoch']) for x in c]
        axes[0].plot(st, [float(x['valid_loss']) for x in c], color=col, lw=1.4, label=r.split('_')[-1])
        axes[0].plot(st, [float(x['train_loss']) for x in c], color=col, lw=0.8, ls=':')
        axes[1].plot(st, [float(x['valid_acc']) for x in c], color=col, lw=1.4)
    axes[0].set_yscale('log')
    axes[0].set_ylabel('ArcFace CE loss (log)')
    axes[1].set_ylabel('Validation accuracy')
    axes[0].set_title('loss (solid valid, dotted train; ArcFace CE)', fontsize=9, loc='left')
    axes[1].set_title('validation accuracy (41 IDs)', fontsize=9, loc='left')
    for ax in axes:
        ax.set_xlabel('optimizer step')
        ax.yaxis.grid(True)
    axes[0].legend(fontsize=8)
    reach = [min((int(x['epoch']) for x in c if float(x['valid_acc']) >= 0.99), default=None) for c in curves.values()]
    if IS_DEFAULT_SCORES:
        assert None not in reach and max(reach) <= 2000
    lead = (f'validation accuracy first reaches 0.99 by step {max(reach)} in every seed' if None not in reach
            else 'BEATs fine-tuning curves')
    fig.suptitle(f'{lead}; final weights used (no early stopping)\n{TAG}', fontsize=10, x=0.01, ha='left', y=1.04)
    save(fig, 'fig4_curves.png')


def fig5():
    """D2 fusion checks & 1-seed incremental stability (F1 vs F2 vs CE-free F1k), plus optional Phase-3 note."""
    dec = read(os.path.join(SCORES, 'decisions.json'))
    dev_rows = read(os.path.join(SCORES, 'systems_dev.csv'))
    eval_rows = read(os.path.join(SCORES, 'systems_eval.csv'))
    if not dec or not dev_rows or not eval_rows:
        print('skip fig5 (missing decisions.json or systems_{dev,eval}.csv)')
        return

    s_dev = {r['system']: float(r['Amean']) for r in dev_rows}
    s_eval = {r['system']: float(r['Amean']) for r in eval_rows}
    arms = ('F1', 'F2', 'F1k')
    if not all(k in s_dev and k in s_eval for k in ('A8',) + arms):
        print('skip fig5 (missing A8/F1/F2/F1k rows in systems_{dev,eval}.csv)')
        return
    if 'D2' not in dec or 'secondary_F1k' not in dec:
        print('skip fig5 (missing D2 or secondary_F1k in decisions.json)')
        return

    dev_d = {k: s_dev[k] - s_dev['A8'] for k in arms}
    eval_d = {k: s_eval[k] - s_eval['A8'] for k in arms}
    eval_ci = {
        'F1': tuple(dec['D2']['eval_ci95']),
        'F2': None,
        'F1k': tuple(dec['secondary_F1k']['eval_ci95']),
    }

    one_seed_eval = {}
    for k in arms:
        vals = [s_eval[f'{k}[s{s}]'] - s_eval['A8'] for s in SEEDS if f'{k}[s{s}]' in s_eval]
        if len(vals) != len(SEEDS):
            print(f'skip fig5 (incomplete 1-seed eval rows for {k})')
            return
        one_seed_eval[k] = vals

    f1_ci_w = eval_ci['F1'][1] - eval_ci['F1'][0]
    f1k_ci_w = eval_ci['F1k'][1] - eval_ci['F1k'][0]
    if IS_DEFAULT_SCORES:
        assert eval_d['F1k'] > eval_d['F1'] >= 0.20
        assert dev_d['F1k'] > dev_d['F1'] >= -0.10 and dev_d['F2'] < 0.0
        assert f1k_ci_w < f1_ci_w
        assert all(b > a and b > c for a, c, b in zip(one_seed_eval['F1'], one_seed_eval['F2'], one_seed_eval['F1k']))
        assert (max(one_seed_eval['F1k']) - min(one_seed_eval['F1k'])) < (max(one_seed_eval['F1']) - min(one_seed_eval['F1']))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 4.45), gridspec_kw={'wspace': 0.24})

    # --- Left panel: overall dev & eval Δ Amean with paired 95% CIs and D2 gates ---
    x = np.arange(len(arms))
    off = 0.14
    ax_l.axhline(0.0, color=MUTED, lw=0.9, zorder=1)
    ax_l.axhline(0.20, color=ORANGE, ls='--', lw=1.0, alpha=0.8, zorder=1)
    ax_l.axhline(-0.10, color=BLUE, ls=':', lw=1.2, alpha=0.85, zorder=1)

    for i, k in enumerate(arms):
        dv, ev = dev_d[k], eval_d[k]
        ci = eval_ci[k]

        # dev (Slot 1 Blue)
        ax_l.scatter([i - off], [dv], s=46, color=BLUE, edgecolor=SURFACE, linewidth=0.8,
                     zorder=4, label='dev \u0394' if i == 0 else None)
        dev_above = (k == 'F1k')
        ax_l.text(i - off, dv + (0.034 if dev_above else -0.034), fmt_signed(dv),
                  ha='center', va='bottom' if dev_above else 'top',
                  fontsize=8.0, color=BLUE, fontweight='bold' if k == 'F1k' else 'normal')

        # eval (Slot 2 Orange)
        if ci is not None:
            lo, hi = ci
            ax_l.errorbar(i + off, ev, yerr=[[ev - lo], [hi - ev]], fmt='o', color=ORANGE,
                          ecolor=ORANGE, elinewidth=2.1, capsize=4, markersize=6.5,
                          markeredgecolor=SURFACE, markeredgewidth=0.7, zorder=5,
                          label='eval \u0394 (95% paired CI)' if i == 0 else None)
            ax_l.text(i + off, hi + 0.028,
                      f'{fmt_signed(ev)}\n[{fmt_signed(lo)}, {fmt_signed(hi)}]',
                      ha='center', va='bottom', fontsize=7.8, color=ORANGE, fontweight='bold')
        else:
            ax_l.scatter([i + off], [ev], s=48, facecolor=SURFACE, edgecolor=ORANGE, linewidth=1.8,
                         zorder=5, label='eval \u0394 (unpicked, no CI)')
            ax_l.text(i + off, ev + 0.034, f'{fmt_signed(ev)}\n(no CI)',
                      ha='center', va='bottom', fontsize=7.8, color=INK_2)

    ci_drop_pct = round(100.0 * (1.0 - f1k_ci_w / f1_ci_w))
    ax_l.text(0 + off + 0.09, eval_d['F1'], f'CI width\n{f1_ci_w:.2f}',
              ha='left', va='center', fontsize=7.4, color=INK_2)
    ax_l.text(2 + off + 0.09, eval_d['F1k'], f'CI width\n{f1k_ci_w:.2f}\n(\u2212{ci_drop_pct}%)',
              ha='left', va='center', fontsize=7.4, color=INK_2)

    ax_l.text(2.78, 0.184, 'D2 eval \u2265 +0.20', ha='right', va='top', fontsize=7.6, color=ORANGE)
    ax_l.text(2.78, -0.116, 'D2 dev \u2265 \u22120.10', ha='right', va='top', fontsize=7.6, color=BLUE)
    ax_l.set_xticks(x, ['F1\n(pick, S1\u2032)', 'F2\n(8/3 S1\u2032, unpicked)', 'F1k\n(secondary, zK\u2032)'], fontsize=8.3)
    ax_l.set_xlim(-0.52, 2.86)
    ax_l.set_ylim(-0.22, 0.90)
    ax_l.set_ylabel('\u0394 Amean vs E2\u2032[A8] (pts)')
    ax_l.set_title('Overall \u0394 Amean & D2 thresholds (3 BEATs nets)', fontsize=9.2, loc='left', color=INK_2, pad=7)
    ax_l.yaxis.grid(True)
    ax_l.set_axisbelow(True)
    ax_l.legend(loc='upper left', ncol=2, fontsize=7.6, handletextpad=0.45, columnspacing=1.0)

    # --- Right panel: 1-seed incremental additions on eval ---
    ax_r.axhline(0.0, color=INK_2, ls='--', lw=0.95, alpha=0.75, zorder=1)
    markers = ('o', 's', '^')
    seed_dx = (-0.08, 0.0, 0.08)

    for s_idx, (seed, mk, dx) in enumerate(zip(SEEDS, markers, seed_dx)):
        ys = [one_seed_eval[k][s_idx] for k in arms]
        xs = [i + dx for i in range(len(arms))]
        ax_r.plot(xs, ys, color=MUTED, lw=0.85, alpha=0.45, zorder=2)
        ax_r.scatter(xs, ys, s=44, marker=mk, color=ORANGE, edgecolor=SURFACE, linewidth=0.75,
                     zorder=4, label=f's{seed}')

    for i, k in enumerate(arms):
        vals = one_seed_eval[k]
        m_val = float(np.mean(vals))
        spread = max(vals) - min(vals)
        ax_r.plot([i - 0.22, i + 0.22], [m_val, m_val], color=ORANGE, lw=2.3, zorder=3,
                  label='3-seed mean' if i == 0 else None)
        ax_r.text(i, max(vals) + 0.014, f'mean {fmt_signed(m_val)}\nspread {spread:.2f}',
                  ha='center', va='bottom', fontsize=7.9,
                  color=ORANGE if k == 'F1k' else INK_2,
                  fontweight='bold' if k == 'F1k' else 'normal')

    ax_r.text(2.44, -0.009, 'D2 gate: \u0394 > 0 in \u2265 2/3 seeds (all 3/3 pass)',
              ha='right', va='top', fontsize=7.6, color=INK_2)
    ax_r.set_xticks(x, ['F1[1-seed]\n(S1\u2032)', 'F2[1-seed]\n(8/3 S1\u2032)', 'F1k[1-seed]\n(zK\u2032, CE-free)'], fontsize=8.3)
    ax_r.set_xlim(-0.50, 2.50)
    ax_r.set_ylim(-0.05, 0.37)
    ax_r.set_ylabel('1-seed eval \u0394 Amean vs E2\u2032[A8] (pts)')
    ax_r.set_title('1-seed incremental additions on eval (paired seeds)', fontsize=9.2, loc='left', color=INK_2, pad=7)
    ax_r.yaxis.grid(True)
    ax_r.set_axisbelow(True)
    ax_r.legend(loc='lower right', bbox_to_anchor=(0.99, 0.14), ncol=2, fontsize=7.8, handletextpad=0.4, columnspacing=0.9)

    # Optional cross-study follow-up note from phase3/beats-clean
    bc = read(BEATS_CLEAN_DEC)
    if bc and 'eval_ci_X1f_clean_vs_X1f' in bc and 'D2' in bc:
        bc_m, bc_lo, bc_hi = bc['eval_ci_X1f_clean_vs_X1f']
        bc_pass = bc['D2'].get('passed', False)
        if IS_DEFAULT_SCORES:
            assert bc_hi < 0.0 and not bc_pass
        verdict_txt = 'passes' if bc_pass else 'fails'
        note = (f'Cross-study follow-up (phase3/beats-clean): gentle 2k-step bt_clean avoids CE collapse, '
                f'yet X1f_clean trails bt_arc X1f by {fmt_signed(bc_m)} '
                f'[{fmt_signed(bc_lo)}, {fmt_signed(bc_hi)}] eval (D2 {verdict_txt}) '
                f'\u2014 F1k\u2019s CE-free zK\u2032 fusion on bt_arc stays stronger.')
        fig.text(0.5, -0.045, note, fontsize=7.9, color=INK_2, ha='center', va='top',
                 bbox=dict(facecolor='#f4f3ef', edgecolor=GRID, boxstyle='round,pad=0.38', linewidth=0.8))
    else:
        print('note fig5 (skipping phase3/beats-clean follow-up note; decisions.json missing)')

    title = (f'D2 fusion checks: CE-free F1k raises eval \u0394 to {fmt_signed(eval_d["F1k"])} '
             f'(vs F1 {fmt_signed(eval_d["F1"])}), tightens 95% CI by {ci_drop_pct}%, '
             f'and lifts all 3 one-seed additions\n{TAG}')
    fig.suptitle(title, fontsize=10, x=0.01, ha='left', y=1.04)
    save(fig, 'fig5_d2_fusion_checks.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
