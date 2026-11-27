#!/usr/bin/env python
"""beats-band figures; reads scores/ only.

    /home/f74134118/anaconda3/bin/python phase3/beats-band/make_plots.py
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SC, PL = os.path.join(HERE, 'scores'), os.path.join(HERE, 'plots')
BLUE, ORANGE, GREEN, GREY, INK, SURF = '#2a78d6', '#eb6834', '#1baf7a', '#8a8a8a', '#222222', '#fcfcfb'
MACH = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
CAND = ['M1', 'M2', 'M3', 'M4', 'M5']
LABEL = {'M1': 'M1\nglobal mean', 'M2': 'M2\nglobal max', 'M3': 'M3\nband mean', 'M4': 'M4\nband max',
         'M5': 'M5\nall four'}
SEEDS = [f'BEATsASD_bt_arc_s{s}' for s in (2040, 2041, 2042)]


def style(ax):
    ax.set_facecolor(SURF)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.axhline(0, color=INK, lw=0.8)
    ax.tick_params(colors=INK)


def main():
    p = os.path.join(SC, 'dev_rules.csv')
    if not os.path.exists(p):
        print('skip: no dev_rules.csv')
        return
    R = list(csv.DictReader(open(p, encoding='UTF-8')))

    def g(system, member, mach='all'):
        return [float(r['Amean']) for r in R if r['system'] == system and r['member'] == member
                and r['machine'] == mach][0]
    os.makedirs(PL, exist_ok=True)

    # fig1: single-model gain vs gain inside X1f, per candidate
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURF)
    style(ax)
    x = range(len(CAND))
    sing = [g(f'single[{c}]', 'mean') - g('single[M0]', 'mean') for c in CAND]
    ens = [g(f'X1f[{c}]', '') - g('X1f[M0]', '') for c in CAND]
    ax.bar([i - 0.2 for i in x], sing, 0.38, color=BLUE, label='one BEATs net (3-seed mean)')
    for i, c in enumerate(CAND):
        ax.scatter([i - 0.2] * 3, [g(f'single[{c}]', s) - g('single[M0]', s) for s in SEEDS], s=14,
                   color=INK, zorder=3, label='seeds' if i == 0 else None)
    ax.bar([i + 0.2 for i in x], ens, 0.38, color=ORANGE, label='inside X1f')
    ax.axhline(0.05, color=GREY, ls='--', lw=1)
    ax.text(len(CAND) - 0.5, 0.06, 'stop rule: X1f needs +0.05', color=GREY, ha='right', va='bottom', fontsize=8)
    for i, v in enumerate(ens):
        ax.text(i + 0.2, max(v, 0) + 0.01, f'{v:+.02f}', ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABEL[c] for c in CAND], fontsize=8)
    ax.set_ylabel('dev Amean Δ vs zK′ (M0)')
    ax.set_title('Band kNN lifts one BEATs net by up to +0.42 dev; inside X1f every candidate stays under +0.05',
                 fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(PL, 'fig1_single_vs_x1f.png'), dpi=150)
    plt.close(fig)

    # fig2: per machine, M3 (best X1f dev) single vs X1f
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURF)
    style(ax)
    x = range(len(MACH))
    s3 = [g('single[M3]', 'mean', m) - g('single[M0]', 'mean', m) for m in MACH]
    e3 = [g('X1f[M3]', '', m) - g('X1f[M0]', '', m) for m in MACH]
    ax.bar([i - 0.2 for i in x], s3, 0.38, color=BLUE, label='one BEATs net, M3 − M0 (3-seed mean)')
    ax.bar([i + 0.2 for i in x], e3, 0.38, color=ORANGE, label='X1f[M3] − X1f')
    for i, (a, b) in enumerate(zip(s3, e3)):
        ax.text(i - 0.2, max(a, 0) + 0.02, f'{a:+.2f}', ha='center', va='bottom', fontsize=8, color=INK)
        ax.text(i + 0.2, max(b, 0) + 0.02, f'{b:+.2f}', ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(MACH, fontsize=9)
    ax.set_ylabel('dev Amean Δ')
    ax.set_title('Band mean (M3): the single-net gain sits on ToyConveyor (+1.56); X1f keeps +0.04 of it',
                 fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(PL, 'fig2_machine_m3.png'), dpi=150)
    plt.close(fig)
    print('wrote', PL)


if __name__ == '__main__':
    main()
