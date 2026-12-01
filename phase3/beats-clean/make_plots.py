"""Figures for phase3/beats-clean. Reads scores/ (and ablation/beats/scores/) only."""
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
BT_OLD = os.path.join(REPO, 'ablation', 'beats', 'scores', 'singles.csv')

SURFACE = '#fcfcfb'
INK = '#1e1e1e'
INK_2 = '#555555'
BLUE = '#2a78d6'
ORANGE = '#eb6834'
AQUA = '#1baf7a'
GRID = '#e6e6e2'


def style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'axes.edgecolor': '#cccccc', 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
        'grid.color': GRID, 'grid.linewidth': 0.8, 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
    })


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='UTF-8') as f:
        return list(csv.DictReader(f))


def fig1_single_compare():
    rows = read_csv(os.path.join(SCORES, 'singles.csv'))
    if not rows:
        return print('skip fig1 (no singles.csv)')
    rules = [('S0', 'R0 (CE)'), ('K', 'K (raw 1-NN)'), ('zKp', "zK'"), ('S1p', "S1'"), ('C1b', 'C1b')]
    # Reference bt_arc 3-seed means from ablation/beats/README.md (committed)
    bt_arc = {
        'dev': {'S0': 77.69, 'K': 90.30, 'zKp': 90.80, 'S1p': 89.38, 'C1b': 90.53},
        'eval': {'S0': 77.49, 'K': 91.97, 'zKp': 92.26, 'S1p': 91.69, 'C1b': 91.77},
    }
    if os.path.exists(BT_OLD):
        old_rows = read_csv(BT_OLD)
        for ds in ('dev', 'eval'):
            for rk, _ in rules:
                vals = [float(r['Amean']) for r in old_rows if r['dataset'] == ds and r['rule'] == rk]
                if vals:
                    bt_arc[ds][rk] = float(np.mean(vals))

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    x = np.arange(len(rules))
    w = 0.35
    for ax, ds in zip(axs, ('dev', 'eval')):
        old_v = [bt_arc[ds][rk] for rk, _ in rules]
        new_v = [float(np.mean([float(r['Amean']) for r in rows
                                if r['dataset'] == ds and r['rule'] == rk and r['machine'] == 'all']))
                 for rk, _ in rules]
        ax.bar(x - w / 2, old_v, w, color='#888888', label='bt_arc (10k steps, lr 1e-4)')
        ax.bar(x + w / 2, new_v, w, color=BLUE, label='bt_clean (2k steps, bb 1e-5 / head 1e-4)')
        for i, (ov, nv) in enumerate(zip(old_v, new_v)):
            ax.text(i - w / 2, ov + 0.4, f'{ov:.1f}', ha='center', va='bottom', fontsize=7.5, color=INK_2)
            ax.text(i + w / 2, nv + 0.4, f'{nv:.1f}', ha='center', va='bottom', fontsize=7.5, color=BLUE, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in rules], fontsize=8.5)
        ax.set_ylim(72, 98.5)
        ax.set_title(f'{ds} set (3-seed mean Amean)', loc='left', fontsize=9.5, color=INK_2)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Single BEATs Amean (%)')
    axs[0].legend(frameon=False, loc='upper left', fontsize=8)
    fig.suptitle("Gentle BEATs fine-tune rescues R0 (+8.4 dev / +12.1 eval) but doesn't beat bt_arc on zK'",
                 x=0.02, ha='left', fontsize=10.5, fontweight='bold')
    fig.tight_layout()
    os.makedirs(PLOTS, exist_ok=True)
    out = os.path.join(PLOTS, 'fig1_single_rules.png')
    fig.savefig(out, dpi=180, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print('wrote', out)


def fig2_ensembles():
    rows = read_csv(os.path.join(SCORES, 'systems.csv'))
    dec_path = os.path.join(SCORES, 'decisions.json')
    if not rows or not os.path.exists(dec_path):
        return print('skip fig2 (no systems.csv / decisions.json)')
    dec = json.load(open(dec_path, encoding='UTF-8'))
    order = [
        ('GS12f', 'GS12f\n(no BEATs)', '#888888'),
        ('X1f', 'X1f\n(bt_arc zK\')', INK),
        ('X1f_clean', 'X1f_clean*\n(bt_clean zK\')', BLUE),
        ('X1f_clean_S1p', 'X1f_clean\n(S1\')', ORANGE),
        ('X1f_clean_C1b', 'X1f_clean\n(C1b, desc.)', AQUA),
        (dec['picked']['best_lite'], 'X1f_clean_lite\n(1 BEATs)', BLUE),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.8), sharey=True)
    for ax, ds in zip(axs, ('dev', 'eval')):
        vals = [next(float(r['Amean']) for r in rows
                     if r['system'] == k and r['dataset'] == ds and r['machine'] == 'all')
                for k, _, _ in order]
        x = np.arange(len(order))
        cols = [c for _, _, c in order]
        ax.bar(x, vals, width=0.58, color=cols, alpha=0.9)
        x1f_v = vals[1]
        ax.axhline(x1f_v, color=INK, ls='--', lw=0.9, alpha=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=8,
                    color=INK if cols[i] == AQUA else cols[i], fontweight='bold' if i in (1, 2) else 'normal')
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=8)
        ax.set_ylim(94.85, 95.68)
        ax.set_title(f'{ds} set (pooled Amean)', loc='left', fontsize=9.5, color=INK_2)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Ensemble Amean (%)')
    fig.suptitle("Dev-picked X1f_clean loses -0.20 [-0.31, -0.09] eval vs X1f; X1f stays incumbent",
                 x=0.02, ha='left', fontsize=10.5, fontweight='bold')
    fig.tight_layout()
    os.makedirs(PLOTS, exist_ok=True)
    out = os.path.join(PLOTS, 'fig2_ensembles.png')
    fig.savefig(out, dpi=180, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    style()
    fig1_single_compare()
    fig2_ensembles()
