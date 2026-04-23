#!/usr/bin/env python3
"""Generate 10-panel (2×5) efficiency figure for HeadRouter paper.
Top row:    F1/WA vs Latency — SCR, ASR, ASC, MC, SER
Bottom row: F1/WA vs Memory (without FastV) — same 5 tasks
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
import seaborn as sns
import os

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.5)
config = {"font.family":"serif","font.serif":["Times New Roman"],
          "mathtext.fontset":"custom","mathtext.it":"Times New Roman:italic",
          "mathtext.bf":"Times New Roman:bold","mathtext.default":"regular"}
rcParams.update(config)

C = {"HeadRouter":"#e78ac3","FastV":"#66c2a5","DART":"#8da0cb","Frame":"#fc8d62"}
M = {"HeadRouter":"*","FastV":"s","DART":"o","Frame":"v"}
MS = {"HeadRouter":22,"FastV":14,"DART":14,"Frame":14}

scr = {
    "HeadRouter":[(0.3,255,10449,86),(0.4,220,10261,84),(0.5,204,10073,83),(0.6,245,9887,83),(0.7,176,9763,83),(0.8,166,9744,73),(0.9,165,9725,65)],
    "FastV":[(0.3,239,15413,81),(0.4,224,15413,80),(0.5,211,15413,80),(0.6,195,15413,79),(0.7,184,15413,77),(0.8,171,15413,74),(0.9,186,15413,67)],
    "DART":[(0.3,304,10420,75),(0.4,251,10239,71),(0.5,234,10049,70),(0.6,259,9863,67),(0.7,199,9670,67),(0.8,186,9645,59),(0.9,470,9645,54)],
    "Frame":[(0.3,231,10416,85),(0.4,232,10241,84),(0.5,204,10052,81),(0.6,441,9864,79),(0.7,177,9718,75),(0.8,233,9700,64),(0.9,164,9679,64)],
}
asr = {
    "HeadRouter":[(0.3,47710,10495,max(0,100-2.43)),(0.4,35213,10310,max(0,100-2.85)),(0.5,34663,10114,max(0,100-4.68)),(0.6,42302,9916,max(0,100-10.62)),(0.7,32127,9798,max(0,100-18.94)),(0.8,26855,9778,max(0,100-44.71)),(0.9,25667,9758,max(0,100-92.52))],
    "FastV":[(0.3,25016,15999,max(0,100-29.56)),(0.4,22261,15999,max(0,100-37.80)),(0.5,19609,15999,max(0,100-46.98)),(0.6,17638,15999,max(0,100-56.84)),(0.7,16473,15999,max(0,100-67.93)),(0.8,18802,15999,max(0,100-90.42)),(0.9,20483,15999,0)],
    "DART":[(0.3,43025,10472,max(0,100-30.25)),(0.4,26667,10286,max(0,100-47.50)),(0.5,25126,10088,max(0,100-65.10)),(0.6,39179,9893,max(0,100-79.23)),(0.7,28497,9684,max(0,100-93.13)),(0.8,28534,9676,max(0,100-98.06)),(0.9,46706,9676,0)],
    "Frame":[(0.3,34451,10471,max(0,100-5.46)),(0.4,41882,10289,max(0,100-6.02)),(0.5,33958,10089,max(0,100-9.16)),(0.6,100576,9895,max(0,100-19.88)),(0.7,29275,9790,max(0,100-41.47)),(0.8,34521,9770,max(0,100-71.77)),(0.9,27803,9748,0)],
}
asc = {
    "HeadRouter":[(0.3,406,10338,15),(0.4,466,10165,15),(0.5,475,9991,13),(0.6,419,9817,14),(0.7,382,9705,13),(0.8,328,9688,11),(0.9,316,9671,8)],
    "FastV":[(0.3,319,15353,10),(0.4,287,15353,10),(0.5,250,15353,10),(0.6,234,15353,11),(0.7,222,15353,10),(0.8,234,15353,9),(0.9,201,15353,12)],
    "DART":[(0.3,397,10316,9),(0.4,298,10138,8),(0.5,298,9967,8),(0.6,255,9792,8),(0.7,232,9609,8),(0.8,272,9595,9),(0.9,198,9595,8)],
    "Frame":[(0.3,306,10316,10),(0.4,253,10143,11),(0.5,242,9968,9),(0.6,272,9794,8),(0.7,207,9698,7),(0.8,244,9663,9),(0.9,191,9638,5)],
}
mc = {
    "HeadRouter":[(0.3,481,10506,100),(0.4,553,10320,100),(0.5,506,10119,100),(0.6,442,9923,100),(0.7,446,9803,100),(0.8,378,9784,97),(0.9,364,9764,99)],
    "FastV":[(0.3,360,16335,98),(0.4,340,16335,96),(0.5,290,16335,94),(0.6,267,16335,95),(0.7,253,16335,96),(0.8,260,16335,94),(0.9,249,16335,91)],
    "DART":[(0.3,439,10480,100),(0.4,352,10295,100),(0.5,358,10096,100),(0.6,290,9897,100),(0.7,264,9688,100),(0.8,301,9680,100),(0.9,221,9680,100)],
    "Frame":[(0.3,355,10482,100),(0.4,298,10297,100),(0.5,275,10095,96),(0.6,278,9897,100),(0.7,232,9767,98),(0.8,273,9738,99),(0.9,208,9716,99)],
}
ser = {
    "HeadRouter":[(0.3,575,10878,26),(0.4,663,10633,25),(0.5,624,10402,26),(0.6,560,10154,23),(0.7,535,10015,21),(0.8,449,9975,23),(0.9,422,9951,21)],
    "FastV":[(0.3,435,19984,21),(0.4,415,19984,24),(0.5,350,19984,22),(0.6,322,19984,20),(0.7,298,19984,21),(0.8,291,19984,22),(0.9,260,19984,21)],
    "DART":[(0.3,537,10848,27),(0.4,413,10600,24),(0.5,405,10370,24),(0.6,343,10124,21),(0.7,304,9878,17),(0.8,332,9846,21),(0.9,247,9846,22)],
    "Frame":[(0.3,419,10847,22),(0.4,351,10602,23),(0.5,328,10372,24),(0.6,332,10123,22),(0.7,271,9951,21),(0.8,296,9917,21),(0.9,232,9892,22)],
}

all_data = [
    (scr, "SCR", "F1-score"),
    (asr, "ASR", "Word Accuracy (%)"),
    (asc, "ASC", "F1-score"),
    (mc,  "MC",  "F1-score"),
    (ser, "SER", "F1-score"),
]

def _plot(ax, data, x_key, ylabel, title, x_unit_div=1.0, xlabel="", skip_fastv=False):
    order = ["HeadRouter","Frame","FastV","DART"]
    if skip_fastv:
        order = ["HeadRouter","Frame","DART"]
    for method in order:
        pts = data[method]
        xs = [p[{"lat":1,"mem":2}[x_key]] / x_unit_div for p in pts]
        ys = [p[3] for p in pts]
        ax.plot(xs, ys, linestyle="-", color=C[method], label=method,
                marker=M[method], markersize=MS[method],
                linewidth=3.5, markeredgecolor="white", markeredgewidth=1.2,
                zorder=5 if method=="HeadRouter" else 3)
        for i,(x,y) in enumerate(zip(xs,ys)):
            r = pts[i][0]
            if r in [0.3, 0.9]:
                ox,ha = (8,"left") if method!="DART" else (-8,"right")
                ax.annotate(f"r={r}", (x,y), fontsize=13, fontweight="bold",
                            color=C[method], alpha=0.85,
                            xytext=(ox,5), textcoords="offset points", ha=ha)
    ax.set_title(title, fontsize=20, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=17, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=17, fontweight="bold")
    ax.invert_xaxis()
    ax.tick_params(axis="both", labelsize=15)
    for t in ax.get_xticklabels()+ax.get_yticklabels(): t.set_fontweight("bold")
    for s in ax.spines.values(): s.set_color("black"); s.set_linewidth(1.8)
    ax.grid(True, linestyle="-", alpha=0.25)

fig, axes = plt.subplots(2, 5, figsize=(36, 13))
# Tight horizontal spacing, generous top margin for legend
fig.subplots_adjust(top=0.86, bottom=0.08, left=0.035, right=0.995, hspace=0.30, wspace=0.18)

for j,(data,name,ylabel) in enumerate(all_data):
    _plot(axes[0,j], data, "lat", ylabel, f"{name} (Speed)", x_unit_div=1000, xlabel="Latency (s) ← faster")
    _plot(axes[1,j], data, "mem", ylabel, f"{name} (Memory)", x_unit_div=1024, xlabel="Peak Mem (GB) ← less", skip_fastv=True)

# Legend at very top, well above plots
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4,
           fontsize=19, prop={"size":19,"weight":"bold"},
           framealpha=0.95, facecolor="white",
           bbox_to_anchor=(0.5, 0.99))

out_dir = os.path.dirname(os.path.abspath(__file__))
for fmt in ["pdf","svg"]:
    plt.savefig(os.path.join(out_dir, f"fig_efficiency.{fmt}"), dpi=600, format=fmt, bbox_inches="tight")
print("Done")
plt.close()
