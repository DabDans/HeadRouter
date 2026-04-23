#!/usr/bin/env python3
"""Generate ablation bar chart for HeadRouter paper.
Two side-by-side subplots (single column): MMAU-Pro (left) and AudioMarathon (right).
Y-axis normalized: Vanilla = 100%. Only r=0.6 and r=0.9.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
import seaborn as sns
import os

# ── Style ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="pastel", font_scale=1.1)
config = {
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.default": "regular",
}
rcParams.update(config)

candy = ['#f4a6d7', '#fdb99b', '#a8ddb5', '#b3cde3']

ratios = ["r=0.6", "r=0.9"]
x = np.arange(len(ratios))
width = 0.18

# MMAU-Pro accuracy (Qwen2.5-Omni-3B)
mmaupro_vanilla = 0.5841
mmaupro = {
    "HeadRouter":       [0.5829, 0.5537],
    "AutoRoute+Frame":  [0.5786, 0.5497],
    "Frame+RoPE":       [0.5764, 0.5417],
    "SoftRoute only":   [0.5755, 0.5341],
}

# AudioMarathon macro accuracy (Qwen2.5-Omni-3B)
am_vanilla = 0.6720
am = {
    "HeadRouter":       [0.6190, 0.5730],
    "AutoRoute+Frame":  [0.6190, 0.5720],
    "Frame+RoPE":       [0.6100, 0.4970],
    "SoftRoute only":   [0.6190, 0.5410],
}


def _normalize(data, vanilla):
    return {k: [v / vanilla * 100 for v in vals] for k, vals in data.items()}


mmaupro_norm = _normalize(mmaupro, mmaupro_vanilla)
am_norm = _normalize(am, am_vanilla)


def _plot_panel(ax, data_norm, title, ylim, show_legend=False):
    for i, (label, values) in enumerate(data_norm.items()):
        offset = (i - len(data_norm) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=label,
               color=candy[i], edgecolor="white", linewidth=1.0, zorder=3)

    ax.axhline(y=100, color="#b0b0b0", linestyle="--",
               linewidth=1.8, label="Vanilla (100%)", zorder=2)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=6)
    ax.set_ylabel("% of Vanilla", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ratios, fontsize=11, fontweight="bold")
    ax.set_ylim(ylim)
    ax.tick_params(axis="y", labelsize=9)

    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.5)

    ax.grid(True, linestyle="-", alpha=0.3, axis="y", zorder=0)

    if show_legend:
        ax.legend(fontsize=7.5, loc="lower left",
                  framealpha=0.7, facecolor="white",
                  prop={"size": 7.5, "weight": "bold"})


# ── Figure: single row, two columns ───────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.2), constrained_layout=True)

_plot_panel(ax1, mmaupro_norm, title="MMAU-Pro", ylim=(90, 101), show_legend=True)
_plot_panel(ax2, am_norm, title="AudioMarathon", ylim=(72, 101), show_legend=False)

# ── Save ───────────────────────────────────────────────────────────────
out_dir = os.path.dirname(os.path.abspath(__file__))
out_pdf = os.path.join(out_dir, "fig_ablation_bar.pdf")
out_svg = os.path.join(out_dir, "fig_ablation_bar.svg")
plt.savefig(out_pdf, dpi=600, format="pdf")
plt.savefig(out_svg, dpi=600, format="svg")
print(f"Saved → {out_pdf}")
print(f"Saved → {out_svg}")
plt.close()
