"""Figures for the final report (Dec 23).

Inputs (SAM mask overlays written by scripts/show_masks.py; green = kept grain, red = cut by the photo edge,
orange = low solidity, grey = narrower than tau):
  runs/20261220_154720_overlays/Motorola_Edge_H366_01.png, Samsung_A52_H372_01.png   (coarse curve near the lab)
  runs/20261220_153149_overlays/Samsung_A52_H038_02.png, Samsung_A52_H637_01.png      (A2 failure cases)
Output:
  fig_overlays.pdf (300 dpi) and fig_overlays.png: 2 x 2 panel, good soils on top, failures below.
  Panels are rotated to landscape but never cropped. Panel titles carry the soil only; counts are in the caption through numbers.tex (scripts/report_numbers.py).

Usage (from the repo root): uv run python docs/final_report/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PANELS = [  # (overlay file, title)
    ("runs/20261220_154720_overlays/Motorola_Edge_H366_01.png", "(a) H366: coarse curve near the lab"),
    ("runs/20261220_154720_overlays/Samsung_A52_H372_01.png", "(b) H372: coarse curve near the lab"),
    ("runs/20261220_153149_overlays/Samsung_A52_H038_02.png", "(c) H038: coarse gravel not on the surface"),
    ("runs/20261220_153149_overlays/Samsung_A52_H637_01.png", "(d) H637: coarsest gravel not on the surface"),
]
def landscape(path):
    """Overlay as an RGB image, rotated to landscape if it is portrait. Never cropped, so every grain counted
    in the caption is visible. path -> PIL.Image."""
    im = Image.open(path).convert("RGB")
    return im.rotate(90, expand=True) if im.height > im.width else im


def main():
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.4), gridspec_kw=dict(hspace=0.12, wspace=0.03))
    for ax, (rel, title) in zip(axes.ravel(), PANELS):
        ax.imshow(landscape(ROOT / rel))
        ax.set_title(title, fontsize=7, pad=2)
        ax.axis("off")
    fig.savefig(OUT / "fig_overlays.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
    fig.savefig(OUT / "fig_overlays.png", bbox_inches="tight", pad_inches=0.01, dpi=150)
    print(f"written {OUT / 'fig_overlays.pdf'}")


if __name__ == "__main__":
    main()
