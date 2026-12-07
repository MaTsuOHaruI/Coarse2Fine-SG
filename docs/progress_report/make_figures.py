"""Figures for the progress report (Dec 2).

Inputs:
  runs/20261127_015722_overlays/Motorola_Edge_H368_01.png, Motorola_Edge_H037_01.png
      SAM mask overlays written by scripts/show_masks.py (green = kept grain).
  Curve values for H371 and H038: PROJECT.md section 4.11, "Example with a case",
      from run 20261130_012958_coarse_share (LOSO fold, held-out soil).
Output:
  fig_qual.pdf (two rows: overlays, then predicted vs. true curves on a log axis).

Usage: python make_figures.py <overlay_dir> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SIEVES_MM = [0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200]

# % passing at SIEVES_MM, copied from PROJECT.md 4.11 (rounded to 0.1 there).
CURVES = {
    "H371": {
        "true": [1.2, 2.5, 5.8, 8.9, 12.8, 20.0, 33.0, 58.2, 87.2, 100, 100],
        "hybrid (23.31)": [0.5, 1.4, 3.1, 6.1, 8.5, 12.3, 22.2, 42.6, 88.1, 100, 100],
        "B2, w=0.75 (13.30)": [0.6, 1.7, 3.7, 7.5, 10.5, 15.1, 27.3, 52.3, 90.1, 100, 100],
    },
    "H038": {
        "true": [1.8, 5.1, 10.6, 18.3, 24.6, 35.1, 47.2, 63.4, 81.1, 95.7, 100],
        "hybrid (134.03)": [4.4, 10.1, 24.9, 54.2, 80.5, 89.5, 92.3, 95.4, 99.8, 100, 100],
        "B2, w=0.75 (137.29)": [4.5, 10.3, 25.2, 55.0, 81.6, 90.8, 93.6, 96.7, 99.9, 100, 100],
    },
}
STYLE = [dict(color="black", lw=1.6, marker="o", ms=2.5),
         dict(color="#1f6fb4", lw=1.2, ls="--", marker="s", ms=2),
         dict(color="#d9822b", lw=1.2, ls=":", marker="^", ms=2)]


def main(overlay_dir: Path, out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig = plt.figure(figsize=(6.9, 2.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.30, wspace=0.12)

    # Row 1: overlays, both landscape (H037 is portrait, rotate it).
    imgs = [("Motorola_Edge_H368_01.png", 0, "(a) H368: 171 kept, 119 $\\geq$6.3 mm, largest 18.9 mm"),
            ("Motorola_Edge_H037_01.png", 90, "(b) H037: 15 kept, 7 $\\geq$6.3 mm, largest 7.2 mm")]
    for j, (name, rot, title) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, j])
        im = Image.open(overlay_dir / name).convert("RGB")
        if rot:
            im = im.rotate(rot, expand=True)
        ax.imshow(im)
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.axis("off")

    # Row 2: curves.
    titles = {"H371": "(c) H371: B2 corrects the coarse share",
              "H038": "(d) H038: gravel not seen, both predict sand"}
    for j, soil in enumerate(["H371", "H038"]):
        ax = fig.add_subplot(gs[1, j])
        for (label, ys), st in zip(CURVES[soil].items(), STYLE):
            ax.plot(SIEVES_MM, ys, label=label, **st)
        ax.axvline(6.3, color="grey", lw=0.6, ls="-", alpha=0.6)
        ax.text(6.3, 3, " $d_c$=6.3", fontsize=6, color="grey")
        ax.set_xscale("log")
        ax.set_xlim(0.0015, 260)
        ax.set_ylim(0, 102)
        ax.set_xlabel("sieve size (mm)", labelpad=1)
        if j == 0:
            ax.set_ylabel("% passing", labelpad=1)
        ax.set_title(titles[soil], fontsize=6.5, pad=2)
        ax.legend(loc="upper left" if j == 0 else "lower right", fontsize=5.8, frameon=False, title="LOSO EMD in ()",
                  title_fontsize=5.8)
        ax.grid(alpha=0.25, lw=0.4)
        ax.tick_params(length=2, pad=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_qual.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
    fig.savefig(out_dir / "fig_qual.png", bbox_inches="tight", pad_inches=0.01, dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
