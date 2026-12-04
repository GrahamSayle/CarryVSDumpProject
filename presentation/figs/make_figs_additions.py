"""Figure for the xG slide: our league's shots coloured by the model's xG.

Run from anywhere: python presentation/figs/make_figs_additions.py
Reads out/xg_bdc_predictions.csv (from code/xg_train.py). Same style as make_figs.py.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle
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


print("wrote fig_xg_map.png")
