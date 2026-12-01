"""Slide-sized figures for the final presentation (large text, greyscale + one blue).

Run from anywhere: python presentation/figs/make_figs.py  (reads out/entries.csv and out/sensitivity_grid.npz).
The estimate values in the main figure are typed in from out/results_table.csv and the extended analysis."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))   # repo root (presentation/figs -> root)
sys.path.insert(0, os.path.join(ROOT, "code"))
from analyze import pipeline  # noqa: E402

P = os.path.join(ROOT, "out")
OUT = HERE
INK, GREY, LIGHT, BLUE = "#1a1a1a", "#777777", "#d9d9d9", "#3b6db3"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 19, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "xtick.labelsize": 18, "ytick.labelsize": 18, "axes.linewidth": 1.2})
DPI = 200


def clean(ax, left=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)


# ---------- A. main estimates ----------
rows = [("Raw, all entries", 0.363, 0.308, 0.413, False),
        ("Raw, trimmed", 0.367, 0.310, 0.420, False),
        ("Interacted regression", 0.368, 0.305, 0.430, True),
        ("Double ML", 0.352, 0.279, 0.427, True),
        ("Double ML + possession", 0.350, 0.270, 0.420, True)]
fig, ax = plt.subplots(figsize=(10.4, 5.4), dpi=DPI)
for i, (lab, v, lo, hi, adj) in enumerate(rows):
    y = len(rows) - 1 - i
    c = BLUE if adj else GREY
    ax.plot([lo, hi], [y, y], color=c, lw=4, solid_capstyle="butt")
    ax.plot(v, y, "o", color=c, ms=13)
    ax.text(0.585, y, f"{v:.2f}  [{lo + 1e-9:.2f}, {hi:.2f}]".replace("0.30,", "0.31,") if lab.startswith("Inter") else f"{v:.2f}  [{lo:.2f}, {hi:.2f}]", va="center", fontsize=19, color=INK)
ax.axvline(0, color=INK, lw=1.2)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=19)
ax.set_xlim(0, 0.83)
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_xticklabels(["0", "0.2", "0.4", "0.6"])
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("Extra shot attempts per entry (carried − dumped)")
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=LIGHT, lw=1)
ax.set_axisbelow(True)
clean(ax, left=False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_main.png")
plt.close(fig)

# ---------- B. overlap ----------
df = pd.read_csv(f"{P}/entries.csv")
df["orig_game"] = df["game"]
p = pipeline(df, seed=0, keep_details=True)
e = p["e"]
fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=DPI)
bins = np.linspace(0, 1, 26)
ax.hist(e[df.carry == 0], bins=bins, color=LIGHT, edgecolor=GREY, lw=1, label="Dumped")
ax.hist(e[df.carry == 1], bins=bins, histtype="step", color=BLUE, lw=3, label="Carried")
for v in (0.05, 0.95):
    ax.axvline(v, color=INK, lw=1.5, ls="--")
ax.set_ylim(0, 125)
ax.annotate("24 overtime\ncarries trimmed", xy=(0.965, 22), xytext=(0.56, 104),
            fontsize=18, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=1))
ax.set_xlabel("Predicted probability of carrying")
ax.set_ylabel("Entries")
ax.set_xlim(0, 1)
ax.legend(frameon=False, loc="upper left", fontsize=18)
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_overlap.png")
plt.close(fig)
print("trimmed", p["n_trimmed"], "e range", e.min(), e.max())

# ---------- C. sensitivity contour ----------
g = np.load(f"{P}/sensitivity_grid.npz")
grid, lower = g["grid"], g["lower"]
fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=DPI)
ax.contour(grid, grid, lower, levels=[0], colors=INK, linewidths=3.5)
ax.contourf(grid, grid, lower, levels=[-10, 0], colors=["#e8e8e8"])
ax.text(0.27, 0.255, "gap\nerased", ha="center", va="center", fontsize=19, color=INK)
ax.plot(0.211, 0.211, "x", color=INK, ms=14, mew=3)
ax.annotate("needed: 0.21", (0.211, 0.211), xytext=(0.215, 0.12), fontsize=19, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK, lw=1))
ax.plot(0.0027, 0.0486, "o", color=BLUE, ms=11)
ax.annotate("lane, our strongest\nmeasured factor", (0.0027, 0.0486), xytext=(0.03, 0.09),
            fontsize=18, color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=1))
ax.set_xlim(0, 0.3)
ax.set_ylim(0, 0.3)
ax.set_xticks([0, 0.1, 0.2, 0.3])
ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.set_xlabel("Hidden factor's strength with shots")
ax.set_ylabel("Strength with carry choice")
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_sens.png")
plt.close(fig)

# ---------- D. failed carries ----------
mu1, mu0 = 0.6180, 0.2663
s = np.linspace(0.3, 1, 200)
fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=DPI)
ax.axvspan(0.863, 0.969, color="#dce6f3", zorder=0)
ax.text(0.916, 0.06, "our\nestimate", ha="center", fontsize=17, color=BLUE)
ax.plot(s, s * mu1 - mu0, color=INK, lw=3.5)
ax.axhline(0, color=GREY, lw=1.2)
be = mu0 / mu1
ax.plot(be, 0, "o", color=INK, ms=11)
ax.annotate(f"break-even: {be:.0%}", (be, 0), xytext=(0.47, -0.075), fontsize=19, color=INK)
ax.set_xlim(0.3, 1)
ax.set_ylim(-0.1, 0.4)
ax.set_xticks([0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels(["40%", "60%", "80%", "100%"])
ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.set_xlabel("Share of carry attempts that succeed")
ax.set_ylabel("Extra shots per attempt")
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_fail.png")
plt.close(fig)
