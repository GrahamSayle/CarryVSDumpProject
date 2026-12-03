"""Figures for the "what we added" slides: xG shot map and possession timeline.

Run from anywhere: python presentation/figs/make_figs_additions.py
Reads out/xg_bdc_predictions.csv (from code/xg_train.py). Same style as make_figs.py.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = os.path.join(ROOT, "out")
INK, GREY, LIGHT, BLUE = "#1a1a1a", "#777777", "#d9d9d9", "#3b6db3"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 19,
                     "axes.edgecolor": INK, "text.color": INK})
DPI = 200


# ---------- A. shot map: our shots coloured by the model's xG ----------
def half_rink(ax):
    """Attacking half of a 200 x 85 ft rink, net at x = 89 (MoneyPuck/BDC-adjusted frame)."""
    lw, c = 1.6, GREY
    ax.plot([25, 25], [-42.5, 42.5], color=BLUE, lw=3)                      # blue line
    ax.plot([89, 89], [-40.5, 40.5], color="#c44e52", lw=1.6)              # goal line
    ax.plot([25, 72], [42.5, 42.5], color=c, lw=lw)
    ax.plot([25, 72], [-42.5, -42.5], color=c, lw=lw)
    ax.add_patch(Arc((72, 14.5), 56, 56, theta1=0, theta2=90, color=c, lw=lw))
    ax.add_patch(Arc((72, -14.5), 56, 56, theta1=270, theta2=360, color=c, lw=lw))
    ax.plot([100, 100], [-14.5, 14.5], color=c, lw=lw)
    for y in (22, -22):
        ax.add_patch(Circle((69, y), 15, fill=False, color=c, lw=lw))
        ax.plot(69, y, "o", color="#c44e52", ms=4)
    ax.add_patch(Arc((89, 0), 12, 12, theta1=90, theta2=270, color=BLUE, lw=lw))   # crease
    ax.add_patch(Rectangle((89, -3), 3.3, 6, fill=False, color=INK, lw=2))         # net


p = pd.read_csv(f"{P}/xg_bdc_predictions.csv")
s = p[p.unblocked == 1].copy()
s = s[(s.x_adj >= 25) & (s.x_adj <= 100)]                     # attacking zone only (drop a few long shots)
fig, ax = plt.subplots(figsize=(8.2, 8.0), dpi=DPI)
half_rink(ax)
order = s.xg_lgbm.argsort()
sc = ax.scatter(s.x_adj.values[order], s.y_adj.values[order], c=s.xg_lgbm.values[order], cmap="Blues",
                vmin=0, vmax=0.25, s=46, edgecolor="#8a8a8a", linewidth=0.4)
g = s[s.goal == 1]
ax.scatter(g.x_adj, g.y_adj, s=150, facecolor="none", edgecolor=INK, linewidth=1.8, label="Goal")
ax.set_xlim(23, 101.5)
ax.set_aspect("equal")
ax.axis("off")
cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, aspect=30)
cb.set_label("Model xG (probability the shot is a goal)", fontsize=18)
cb.set_ticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
cb.set_ticklabels(["0", "0.05", "0.10", "0.15", "0.20", "≥0.25"])
cb.ax.tick_params(labelsize=16)
ax.set_ylim(-44, 50)
ax.scatter([27.5], [47.2], s=150, facecolor="none", edgecolor=INK, linewidth=1.8, clip_on=False)
ax.text(29.5, 47.2, "goal   (1,145 unblocked shots in our 13 games; net on the right)", va="center", fontsize=16)
fig.tight_layout()
fig.savefig(f"{HERE}/fig_xg_map.png")
plt.close(fig)


# ---------- B. possession timeline: where the 7 covariates come from ----------
fig, ax = plt.subplots(figsize=(17.5, 4.6), dpi=DPI)
ax.set_xlim(0, 100)
ax.set_ylim(0, 30)
ax.axis("off")
Y = 17                                                        # time axis height

# time axis, then the decision and the outcome window
ax.annotate("", xy=(99, Y), xytext=(2, Y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.2))
ax.text(99, Y - 2.2, "time", ha="right", va="top", fontsize=16, color=GREY)
ax.add_patch(Rectangle((66, Y - 1.4), 30, 2.8, color=LIGHT, lw=0))
ax.text(81, Y + 2.6, "next 20 s: outcome $Y$", ha="center", fontsize=18, color=GREY)

# possession start
ax.plot(8, Y, "o", color=BLUE, ms=17)
ax.text(8, Y + 2.8, "possession starts", ha="center", fontsize=18, color=INK, weight="bold")
ax.text(8, Y - 3.2, "how: takeaway, recovery\nor faceoff\nwhere: start location", ha="center", va="top",
        fontsize=16, color=BLUE)

# passes
for x in (24, 36, 48):
    ax.plot(x, Y, "^", color=INK, ms=13)
ax.text(36, Y - 3.2, "completed passes\nbefore the entry", ha="center", va="top", fontsize=16, color=BLUE)

# possession length bracket
ax.annotate("", xy=(8, Y + 7.8), xytext=(62, Y + 7.8),
            arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2))
ax.text(35, Y + 8.8, "possession length", ha="center", fontsize=17, color=BLUE)

# decision at the blue line
ax.plot([62, 62], [3, Y + 1.8], color=INK, lw=1.6, ls=(0, (5, 4)))
ax.plot(62, Y, "D", color=INK, ms=17)
ax.text(62, Y + 2.8, "entry: carry or dump?", ha="center", fontsize=18, weight="bold")
ax.text(63.2, 4.2, "only what happens left of this line is used;\nthe dump-in event itself is part of the choice",
        ha="left", va="bottom", fontsize=15, color=GREY)

# defenders' shift time
ax.annotate("", xy=(62, 4.6), xytext=(28, 4.6), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
ax.text(27, 4.6, "defenders' shift time:\nseconds on the ice so far", ha="right", va="center", fontsize=16, color=BLUE)

fig.tight_layout(pad=0.2)
fig.savefig(f"{HERE}/fig_possession.png")
plt.close(fig)
print("wrote fig_xg_map.png, fig_possession.png")
