"""Collect the report's figures into report/figs/.

The panels are drawn by presentation/figs/make_figs.py (fig_main, fig_overlap, fig_sens, fig_fail)
and presentation/figs/make_figs_additions.py (fig_xg_map); run those first. This script copies them
and joins fig_sens and fig_fail side by side, labelled (a) and (b), as fig_erase.png (Figure 3).

Usage (from the repo root): python report/make_figs.py
"""
import os
import shutil

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "presentation", "figs")
DST = os.path.join(HERE, "figs")
os.makedirs(DST, exist_ok=True)

for name in ["fig_main", "fig_overlap", "fig_sens", "fig_fail", "fig_xg_map"]:
    shutil.copy(os.path.join(SRC, f"{name}.png"), os.path.join(DST, f"{name}.png"))

a = Image.open(os.path.join(DST, "fig_sens.png")).convert("RGB")
b = Image.open(os.path.join(DST, "fig_fail.png")).convert("RGB")
GAP, HEAD = 80, 90
out = Image.new("RGB", (a.width + GAP + b.width, max(a.height, b.height) + HEAD), "white")
out.paste(a, (0, HEAD))
out.paste(b, (a.width + GAP, HEAD))
draw = ImageDraw.Draw(out)
font = None
for path in ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
             "/Library/Fonts/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "C:/Windows/Fonts/arialbd.ttf"]:
    if os.path.exists(path):
        font = ImageFont.truetype(path, 52)
        break
font = font or ImageFont.load_default()
draw.text((20, 15), "(a) Hidden confounder", fill="#1a1a1a", font=font)
draw.text((a.width + GAP + 20, 15), "(b) Failed carries", fill="#1a1a1a", font=font)
out.save(os.path.join(DST, "fig_erase.png"))
print("wrote", os.path.join(DST, "fig_erase.png"))
