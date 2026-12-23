"""Figures for the final report (Dec 23).

Inputs (SAM mask overlays written by scripts/show_masks.py; green = kept grain, red = cut by the photo edge,
orange = low solidity, grey = narrower than tau):
  runs/20261223_112433_overlays/ (show_masks.py --no-legend): Motorola_Edge_H366_01.png, Samsung_A52_H372_01.png (coarse curve
  near the lab), Samsung_A52_H038_02.png, Samsung_A52_H637_01.png (failure cases)
  runs/20261220_154720_overlays/Samsung_A52_H372_01.png (Fig. 1)
Output:
  fig_overlays.pdf (300 dpi) and fig_overlays.png: 2 x 2 panel, good soils on top, failures below.
  Panels are rotated to landscape but never cropped. Panel titles carry the soil only; counts are in the caption through numbers.tex (scripts/report_numbers.py).

  fig_curves.pdf / .png: lab vs predicted curves of the SAM hybrid (fixed settings, LOSO) for its best, median and
  worst soil, and its error per sieve by soil group. Input: runs/20261222_003719_erhans_final_eval/
  (curves.csv, representative_soils.csv, per_sieve.csv; written by scripts/erhans_final_eval.py).

  fig_pipeline.pdf / .png: the pipeline diagram (Fig. 1), with a real photo (H372), its SAM masks and its LOSO curves.

Usage (from the repo root): uv run python docs/final_report/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PANELS = [  # (overlay file, title)
    ("runs/20261223_112433_overlays/Motorola_Edge_H366_01.png", "(a) H366: coarse curve near the lab"),
    ("runs/20261223_112433_overlays/Samsung_A52_H372_01.png", "(b) H372: coarse curve near the lab"),
    ("runs/20261223_112433_overlays/Samsung_A52_H038_02.png", "(c) H038: coarse gravel not on the surface"),
    ("runs/20261223_112433_overlays/Samsung_A52_H637_01.png", "(d) H637: coarsest gravel not on the surface"),
]
EVAL = ROOT / "runs" / "20261222_003719_erhans_final_eval"
MODEL = "fixed_hybrid"
BLUE, SECOND, INK = "#257de0", "#f47230", "#191919"


def landscape(path):
    """Overlay as an RGB image, rotated to landscape if it is portrait. Never cropped, so every grain counted
    in the caption is visible. path -> PIL.Image."""
    im = Image.open(path).convert("RGB")
    return im.rotate(90, expand=True) if im.height > im.width else im


def curves_figure():
    """Three lab-vs-prediction panels and one per-sieve error panel, from the evaluation run folder."""
    curves = pd.read_csv(EVAL / "curves.csv")
    examples = pd.read_csv(EVAL / "representative_soils.csv").set_index(["method", "rank"])
    sieve = pd.read_csv(EVAL / "per_sieve.csv")
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.9), layout="constrained")
    for ax, rank, letter in zip(axes, ("best", "median", "worst"), "abc"):
        soil, emd = examples.loc[(MODEL, rank), ["sample_id", "emd"]]
        c = curves[(curves.method == MODEL) & (curves.sample_id == soil)]
        ax.semilogx(c.sieve_mm, c.true_pct, "-o", color=INK, lw=1.2, ms=3, label="Lab")
        ax.semilogx(c.sieve_mm, c.pred_pct, "--s", color=BLUE, lw=1.2, ms=3, label="Predicted")
        ax.set_title(f"({letter}) {rank.title()}: {soil}, EMD {emd:.1f}", fontsize=7)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Passing (%)")
    axes[0].legend(fontsize=6, frameon=False, loc="upper left")
    for group, color, style in (("gravelly", BLUE, "-o"), ("fine", SECOND, "--s")):
        e = sieve[(sieve.method == MODEL) & (sieve.group == group)]
        axes[3].semilogx(e.sieve_mm, e.mae_pp, style, color=color, lw=1.2, ms=3, label=f"{group.title()} ({e.n.iloc[0]})")
    axes[3].set_title("(d) Error per sieve", fontsize=7)
    axes[3].set_ylabel("Mean abs. error (pp)")
    axes[3].set_ylim(0, 1.45 * axes[3].get_ylim()[1])       # room for the legend
    axes[3].legend(fontsize=6, frameon=False, loc="upper right")
    for ax in axes:
        ax.set_xlabel("Sieve (mm)")
        ax.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_curves.pdf")
    fig.savefig(OUT / "fig_curves.png", dpi=200)
    print(f"written {OUT / 'fig_curves.pdf'}")


def pipeline_figure():
    """Fig. 1: photo -> Path A (measure) and Path B (learn) -> Path C (blend) -> curve. Units of the canvas: inches."""
    teal, orange, grey = ("#e3f3f1", "#2a8c82"), ("#fdeee3", "#d9651d"), ("#f1f1f1", "#555555")
    width, height = 6.9, 2.2
    fig = plt.figure(figsize=(width, height))
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set(xlim=(0, width), ylim=(0, height))
    canvas.axis("off")

    def box(x, y, w, h, title, lines, colors):
        canvas.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                                           fc=colors[0], ec=colors[1], lw=0.9))
        canvas.text(x + w / 2, y + h - 0.13, title, ha="center", va="center", fontsize=7, weight="bold", color=INK)
        canvas.text(x + w / 2, y + (h - 0.2) / 2, lines, ha="center", va="center", fontsize=6.3, color=INK, linespacing=1.35)

    def arrow(*points):
        for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
            canvas.plot([x0, x1], [y0, y1], color=INK, lw=0.9, solid_capstyle="round")
        canvas.annotate("", points[-1], points[-2], arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0,
                                                                   mutation_scale=7))

    def picture(im, x, y, w, h, edge):
        ax = fig.add_axes([x / width, y / height, w / width, h / height])
        side = min(im.width / w, im.height / h) * 0.5                    # centred window, half the photo wide
        cx, cy = im.width / 2, im.height / 2
        ax.imshow(im.crop((int(cx - side * w / 2), int(cy - side * h / 2), int(cx + side * w / 2), int(cy + side * h / 2))))
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set(color=edge, lw=0.9)

    photo = landscape(next((ROOT / "dataset").rglob("Samsung_A52_H372_01.jpg")))
    m = 0.05                                                             # same 90 % centre crop as the pipeline
    photo = photo.crop((int(photo.width * m), int(photo.height * m), int(photo.width * (1 - m)), int(photo.height * (1 - m))))
    masks = landscape(ROOT / "runs/20261220_154720_overlays/Samsung_A52_H372_01.png")
    picture(photo, 0.05, 1.0, 1.05, 0.79, grey[1])
    canvas.text(0.575, 1.91, "Photos of one soil", ha="center", va="center", fontsize=7, weight="bold", color=INK)
    canvas.text(0.575, 0.82, "centre crop, scale $\\rho$\ncrossover $d_c(\\rho)$", ha="center", va="center", fontsize=6.3,
                color=INK, linespacing=1.35)

    top, bottom, h = 1.24, 0.1, 0.86                                     # the two rows
    picture(masks, 1.45, top, 1.05, h, teal[1])
    box(2.72, top, 1.42, h, "Path A: measure", "frozen SAM masks\ngrains $b_g \\geq d_c$, mass $\\propto a_g b_g^{\\,2}$\n"
        "$\\rightarrow\\ G_{coarse}(x),\\ n_{eff}$", teal)
    box(1.45, bottom, 1.05, h, "Features", "colour thumbnail\ntexture, colour\n+ coarse statistics", orange)
    box(2.72, bottom, 1.42, h, "Path B: learn", "ridge on 3 clr-PCA scores\nsoftmax composition\n$\\rightarrow$ whole curve $P^B(x)$", orange)
    box(4.42, 0.62, 0.98, 1.0, "Path C: blend", "$P^B$ below $d_c$\nabove: mix shapes,\n$w=\\frac{n_{eff}}{n_{eff}+\\kappa}$", grey)

    mid_top, mid_bottom = top + h / 2, bottom + h / 2
    arrow((1.1, 1.395), (1.28, 1.395), (1.28, mid_top), (1.45, mid_top))
    arrow((1.28, 1.395), (1.28, mid_bottom), (1.45, mid_bottom))
    arrow((2.5, mid_top), (2.72, mid_top))
    arrow((2.5, mid_bottom), (2.72, mid_bottom))
    arrow((3.0, top), (3.0, 1.1), (1.975, 1.1), (1.975, bottom + h))     # coarse statistics: Path A -> features
    canvas.text(2.5, 1.165, "coarse statistics", ha="center", va="center", fontsize=5.8, style="italic", color=INK)
    arrow((4.14, mid_top), (4.28, mid_top), (4.28, 1.35), (4.42, 1.35))
    arrow((4.14, mid_bottom), (4.28, mid_bottom), (4.28, 0.89), (4.42, 0.89))
    arrow((5.4, 1.12), (5.58, 1.12))

    curves = pd.read_csv(EVAL / "curves.csv")
    c = curves[(curves.method == MODEL) & (curves.sample_id == "H372")]
    ax = fig.add_axes([5.86 / width, 0.42 / height, 0.98 / width, 1.38 / height])
    ax.axvspan(6.3, 200, color=teal[0], lw=0)
    ax.axvline(6.3, color=teal[1], lw=0.8, ls=":")
    ax.text(5.2, 97, "$d_c$", fontsize=6.3, ha="right", va="center", color=INK)
    ax.semilogx(c.sieve_mm, c.true_pct, "-o", color=INK, lw=1, ms=2, label="Lab")
    ax.semilogx(c.sieve_mm, c.pred_pct, "--s", color=BLUE, lw=1, ms=2, label="Predicted")
    ax.set(xlim=(0.002, 200), ylim=(0, 104))
    ax.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    ax.set_yticks([0, 50, 100])
    ax.tick_params(labelsize=5.8, length=2, pad=1.5)
    ax.set_xlabel("Sieve (mm)", fontsize=6.3, labelpad=1)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 0.9), handlelength=1.6, borderpad=0.1)
    ax.spines[["top", "right"]].set_visible(False)
    canvas.text(6.35, 1.91, "Curve $\\hat{P}(x)$ (%)", ha="center", va="center", fontsize=7, weight="bold", color=INK)
    fig.savefig(OUT / "fig_pipeline.pdf", dpi=300)
    fig.savefig(OUT / "fig_pipeline.png", dpi=220)
    print(f"written {OUT / 'fig_pipeline.pdf'}")


def overlays_figure():
    """SAM masks on two good soils (top) and two failures (bottom)."""
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.4), gridspec_kw=dict(hspace=0.12, wspace=0.03))
    for ax, (rel, title) in zip(axes.ravel(), PANELS):
        ax.imshow(landscape(ROOT / rel))
        ax.set_title(title, fontsize=7, pad=2)
        ax.axis("off")
    fig.savefig(OUT / "fig_overlays.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
    fig.savefig(OUT / "fig_overlays.png", bbox_inches="tight", pad_inches=0.01, dpi=150)
    plt.close(fig)
    print(f"written {OUT / 'fig_overlays.pdf'}")


def main():
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    overlays_figure()
    curves_figure()
    pipeline_figure()


if __name__ == "__main__":
    main()
