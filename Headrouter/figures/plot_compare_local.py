#!/usr/bin/env python3
"""Regenerate compare_local figure with task_overview-inspired color palette."""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# ── Colors inspired by task_overview.pdf (lightened) ──
# Acoustic = light peach-orange,  Semantic = light sage green
COLOR_ACOUSTIC = '#F5C28A'   # light peach-orange
COLOR_SEMANTIC = '#A8D5A0'   # light sage green
EDGE_ACOUSTIC  = '#D4923E'   # slightly darker edge
EDGE_SEMANTIC  = '#6BB566'   # slightly darker edge

ALPHA = 0.55       # fill opacity

# ── Data: Relative difference (%) at 90% pruning ──
# Higher = 100%, lower = relative % of higher
# Semantic tasks (Semantic weight is better)
sem_tasks = ['ASR', 'SCR']
sem_acoustic_w = [6.0/10.0*100, 75.0/78.0*100]   # 60.0%, 96.2%
sem_semantic_w = [100.0, 100.0]

# Acoustic tasks (Acoustic weight is better)
aco_tasks = ['SGR', 'SED', 'ER', 'SAR']
aco_acoustic_w = [100.0, 100.0, 100.0, 100.0]
aco_semantic_w = [85.0/100.0*100, 93.0/96.0*100, 89.0/91.0*100, 100.0/101.0*100]  # 85.0%, 96.9%, 97.8%, 99.0%

bar_width = 0.30

fig, (ax2, ax1) = plt.subplots(2, 1, figsize=(3.8, 5.0),
                                gridspec_kw={'height_ratios': [1.2, 1],
                                             'hspace': 0.32})

# ═══ Top panel: Semantic Tasks ═══
x1 = np.arange(len(sem_tasks))
ax1.bar(x1 - bar_width/2, sem_acoustic_w, bar_width,
        color=COLOR_ACOUSTIC, alpha=ALPHA,
        edgecolor=EDGE_ACOUSTIC, linewidth=1.0,
        label='Acoustic Weight', zorder=3)
ax1.bar(x1 + bar_width/2, sem_semantic_w, bar_width,
        color=COLOR_SEMANTIC, alpha=ALPHA,
        edgecolor=EDGE_SEMANTIC, linewidth=1.0,
        label='Semantic Weight', zorder=3)

ax1.set_title('Semantic Tasks Performance', color='#4f8a4f', fontweight='bold', pad=8)
ax1.set_facecolor('#f7fcf7')  # subtle green tint
ax1.set_ylabel('Relative Difference (%)')
ax1.set_xticks(x1)
ax1.set_xticklabels(sem_tasks, fontweight='medium')
ax1.set_ylim(20, 110)
ax1.set_yticks([20, 40, 60, 80, 100])
ax1.legend(fontsize=9, loc='lower right', frameon=True, facecolor='white',
           framealpha=0.95, edgecolor='#cccccc', handlelength=1.2, 
           handletextpad=0.5, borderpad=0.4, labelspacing=0.4, borderaxespad=0.2)
ax1.grid(axis='y', alpha=0.2, linewidth=0.5, zorder=0)
ax1.set_axisbelow(True)
for spine in ax1.spines.values():
    spine.set_color('#bbbbbb')
    spine.set_linewidth(0.5)

# ═══ Bottom panel: Acoustic Tasks ═══
x2 = np.arange(len(aco_tasks))
ax2.bar(x2 - bar_width/2, aco_acoustic_w, bar_width,
        color=COLOR_ACOUSTIC, alpha=ALPHA,
        edgecolor=EDGE_ACOUSTIC, linewidth=1.0,
        label='Acoustic Weight', zorder=3)
ax2.bar(x2 + bar_width/2, aco_semantic_w, bar_width,
        color=COLOR_SEMANTIC, alpha=ALPHA,
        edgecolor=EDGE_SEMANTIC, linewidth=1.0,
        label='Semantic Weight', zorder=3)

ax2.set_title('Acoustic Tasks Performance', color='#c27529', fontweight='bold', pad=8)
ax2.set_facecolor('#fcf7f2')  # subtle orange tint
ax2.set_ylabel('Relative Difference (%)')
ax2.set_xticks(x2)
ax2.set_xticklabels(aco_tasks, fontweight='medium')
ax2.set_ylim(40, 110)
ax2.set_yticks([40, 60, 80, 100])
ax2.legend(fontsize=9, loc='lower right', frameon=True, facecolor='white',
           framealpha=0.95, edgecolor='#cccccc', handlelength=1.2, 
           handletextpad=0.5, borderpad=0.4, labelspacing=0.4, borderaxespad=0.2)
ax2.grid(axis='y', alpha=0.2, linewidth=0.5, zorder=0)
ax2.set_axisbelow(True)
for spine in ax2.spines.values():
    spine.set_color('#bbbbbb')
    spine.set_linewidth(0.5)

outdir = '/Users/hepeize/Work/gai/Headrouter/figures'
fig.savefig(f'{outdir}/compare_local.pdf')
fig.savefig(f'{outdir}/compare_local.png')
print('Saved compare_local.pdf and compare_local.png')
