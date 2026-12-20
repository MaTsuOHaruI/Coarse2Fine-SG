"""Ceiling analysis: where the LOSO error sits, and what a better Path A could win (PROJECT.md 4.10).

Rewritten Dec 20 from the Nov 30 scratch script (lost); reproduces all its numbers. oracle_shape is new:
the Nov 30 "perfect coarse shape" number (37.62) is oracle_true_above, which also sets P(6.3) (in the
[6.3, 20) term only; the fine side is unchanged).

Per held-out soil (SAM masks from cache, d_c fixed at 6.3 mm, everything fitted on the training fold):
  mean_curve   fold mean curve (baselines.mean_curve)
  pure_b       PathB ridge on all features incl. the 3 SAM coarse stats (w = 0)
  adaptive     pure_b stitched with Path A's coarse shape (Eq. 5, kappa from the config)
  oracle_true_above  true curve pasted from 6.3 mm up (incl. P(6.3)); clean_curve only raises values from
                     6.3 mm up where they fall below pure_b's P(2), so the fine side is unchanged (Nov 30 "37.62")
  oracle_shape pure_b's P(6.3) kept, true coarse shape above it      (perfect Path A shape only)
  oracle_F     true P(6.3), pure_b's shapes rescaled on both sides    (perfect coarse share)
  oracle_F_shape  true P(6.3) and true coarse shape                   (both)
Each soil's EMD (left-endpoint form) is split into the intervals that start below 6.3 mm and those that
start at 6.3, 20 or 63 mm. The oracles use the held-out label: they are bounds, not methods.

Also: Spearman correlation of the SAM coarse stats with the true gravel % (100 - P(6.3)), and a 1-D LOSO
fit gravel % ~ coverage (fitted on the training fold only).

Usage:  uv run python scripts/ceiling_analysis.py [--segmenter sam] [--limit N]
Writes: runs/<stamp>_ceiling/{per_soil.csv, summary.txt, results_rows.csv}
"""
import csv
import datetime
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from soilgsd import baselines, config, data
from soilgsd.config import ID_COLUMN, LOG_WIDTHS, SIEVE_COLUMNS, Config
from soilgsd.cv import leave_one_soil_out
from soilgsd.metrics import clean_curve
from soilgsd.path_c import blend
from soilgsd.pipeline import add_tool_args, make_tools

from coarse_share_nested import DC_MM, I_C, N_COARSE, PathBScaled, load_extracted, rescale_to_F

GRAVELLY_MAX_P63 = 95.0        # gravelly soil: more than 5 % of the mass at 6.3 mm and up (fixed Nov 30)
STAT_NAMES = ("count", "coverage", "coarse_d50")   # order of the last N_COARSE feature columns


def emd_parts(p_true, p_pred):
    """Left-endpoint EMD split at d_c. Inputs: two (11,) curves in %. -> (below 6.3, from 6.3 up)."""
    terms = np.abs(np.asarray(p_true)[:10] - np.asarray(p_pred)[:10]) * np.asarray(LOG_WIDTHS)
    return float(terms[:I_C].sum()), float(terms[I_C:].sum())


def with_true_shape(P, T):
    """Keep P's coarse share P(6.3); replace the curve above it by T's coarse shape. (11,) -> (11,)."""
    out = np.array(P, float)
    F, Ft = P[I_C], T[I_C]
    if 100.0 - Ft > 1e-6:
        out[I_C:] = F + (100.0 - F) * (T[I_C:] - Ft) / (100.0 - Ft)
    return clean_curve(out)


def with_true_above(P, T):
    """Nov 30 oracle: T pasted from 6.3 mm up (including T(6.3)). clean_curve (a running maximum) then lifts
    any pasted value below P(2); the fine side is never changed. This fixes P(6.3) in the [6.3, 20) term
    only, not below 6.3 mm as oracle_F does. (11,) -> (11,)."""
    out = np.array(P, float)
    out[I_C:] = T[I_C:]
    return clean_curve(out)


def with_true_F_and_shape(P, T):
    """True P(6.3) and true curve above it; P's shape below 6.3 rescaled to meet it. (11,) -> (11,)."""
    out = rescale_to_F(P, T[I_C])
    out[I_C:] = T[I_C:]
    return clean_curve(out)


def make_predictors(xs, cfg):
    """fit_predict functions for soilgsd.cv.leave_one_soil_out, one per method.

    Each gets the training-fold label table and the held-out id; models are fitted on that table only.
    The oracles also read the held-out label (that is what makes them oracles). -> {method: fit_predict}.
    """
    by_id = {x.sample_id: x for x in xs}
    true_of = {}                                     # filled by main(); read only by the oracles

    def fold_b(train):
        X = np.stack([by_id[s].feats for s in train[ID_COLUMN]])
        return PathBScaled(cfg.n_pca, cfg.ridge_alpha, 1.0).fit(X, train[SIEVE_COLUMNS].to_numpy(float))

    def pure_b(train, held):
        return fold_b(train).predict(by_id[held].feats)

    preds = {
        "mean_curve": lambda train, held: baselines.mean_curve(train[SIEVE_COLUMNS].to_numpy(float)),
        "pure_b": pure_b,
        "adaptive": lambda train, held: blend(pure_b(train, held), by_id[held].coarse, DC_MM, cfg),
        "oracle_true_above": lambda train, held: with_true_above(pure_b(train, held), true_of[held]),
        "oracle_shape": lambda train, held: with_true_shape(pure_b(train, held), true_of[held]),
        "oracle_F": lambda train, held: rescale_to_F(pure_b(train, held), true_of[held][I_C]),
        "oracle_F_shape": lambda train, held: with_true_F_and_shape(pure_b(train, held), true_of[held]),
    }
    return preds, true_of


def coverage_fit_errors(cov, gravel):
    """1-D LOSO fit gravel % ~ cov, split by soil (one value per soil). -> (n,) absolute errors in % points."""
    err = np.zeros(len(cov))
    for i in range(len(cov)):
        tr = np.arange(len(cov)) != i
        slope, icpt = np.polyfit(cov[tr], gravel[tr], 1)
        err[i] = abs(icpt + slope * cov[i] - gravel[i])
    return err


def main():
    p = add_tool_args(config.base_parser(__doc__))
    p.set_defaults(segmenter="sam")
    a = p.parse_args()
    ycfg = config.load_config(a.config)
    config.set_seed(ycfg["seed"])
    cfg = replace(Config.from_yaml(ycfg), blend_mode="adaptive")
    seg, emb = make_tools(ycfg, a)
    D = data.load_kaggle(config.kaggle_dir(ycfg))
    xs = load_extracted(D, seg, cfg, emb, ycfg, a.limit)["train"]
    C = np.asarray(D["curves"], float)[: len(xs)]
    ids = [x.sample_id for x in xs]
    labels = pd.DataFrame(C, columns=SIEVE_COLUMNS)
    labels.insert(0, ID_COLUMN, ids)
    run_dir = config.new_run_dir(ycfg, "ceiling")

    predictors, true_of = make_predictors(xs, cfg)
    true_of.update(zip(ids, C))
    per = pd.DataFrame({"true_P6.3": C[:, I_C]}, index=ids)
    for k, fp in predictors.items():
        res = leave_one_soil_out(labels, fp).set_index(ID_COLUMN).loc[ids]
        P = res[SIEVE_COLUMNS].to_numpy(float)
        parts = np.array([emd_parts(C[i], P[i]) for i in range(len(ids))])
        per[f"{k}_below"], per[f"{k}_above"], per[k] = parts[:, 0], parts[:, 1], res["emd"].to_numpy()
        if k == "pure_b":
            per["pred_P6.3"] = P[:, I_C]
    per["gravelly"] = per["true_P6.3"] < GRAVELLY_MAX_P63

    gravel = 100.0 - C[:, I_C]
    stats = np.stack([x.feats[-N_COARSE:] for x in xs])
    rho = {n: float(spearmanr(stats[:, j], gravel)[0]) for j, n in enumerate(STAT_NAMES)}
    cov_raw = stats[:, 1]
    cov_log = np.log1p(100.0 * np.maximum(cov_raw, 0.0))
    fit_raw = coverage_fit_errors(cov_raw, gravel)
    fit_log = coverage_fit_errors(cov_log, gravel)
    per["cov_fit_err_raw"], per["cov_fit_err_log1p"] = fit_raw, fit_log
    per.to_csv(run_dir / "per_soil.csv")

    g, f = per[per.gravelly], per[~per.gravelly]
    m = per.mean(numeric_only=True)
    lines = [f"soils {len(per)} | segmenter {seg.name} | kappa {cfg.kappa} | d_c {DC_MM} | gravelly {len(g)} / fine {len(f)}",
             f"mean_curve   below / from 6.3 / total: {m.mean_curve_below:.2f} / {m.mean_curve_above:.2f} / {m.mean_curve:.2f}",
             f"pure_b       below / from 6.3 / total: {m.pure_b_below:.2f} / {m.pure_b_above:.2f} / {m.pure_b:.2f}",
             f"adaptive     from 6.3 / total: {m.adaptive_above:.2f} / {m.adaptive:.2f}",
             f"oracle_true_above total: {m.oracle_true_above:.2f}  (true curve from 6.3 incl. P(6.3), cleaned)",
             f"oracle_shape    total: {m.oracle_shape:.2f}  (pure_b P(6.3) kept, true coarse shape)",
             f"oracle_F        total: {m.oracle_F:.2f}",
             f"oracle_F_shape  total: {m.oracle_F_shape:.2f}",
             f"gravelly: pure_b {g.pure_b.mean():.2f} -> oracle_F {g.oracle_F.mean():.2f}; "
             f"P(6.3) miss {np.abs(g['pred_P6.3'] - g['true_P6.3']).mean():.1f} points",
             f"fine:     pure_b {f.pure_b.mean():.2f} -> oracle_F {f.oracle_F.mean():.2f}",
             "Spearman with gravel %: " + ", ".join(f"{k} {v:+.2f}" for k, v in rho.items()),
             f"1-D LOSO fit gravel % ~ coverage: mean abs error {fit_raw.mean():.1f} (raw), {fit_log.mean():.1f} (log1p 100 x)"]
    text = "\n".join(lines)
    print(text)
    (run_dir / "summary.txt").write_text(text + "\n")

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    conf = (f"segmenter={seg.name} kappa={cfg.kappa} d_c={DC_MM} n_pca={cfg.n_pca} ridge_alpha={cfg.ridge_alpha} "
            f"crop={cfg.tray_crop_frac} max_side={cfg.max_side} script=scripts/ceiling_analysis.py")
    with open(run_dir / "results_rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for k in ("mean_curve", "pure_b", "adaptive", "oracle_true_above", "oracle_shape", "oracle_F", "oracle_F_shape"):
            note = (f"LOSO 24 soils; below 6.3 {m[k + '_below']:.2f} / from 6.3 up {m[k + '_above']:.2f}; "
                    f"gravelly ({len(g)}) {g[k].mean():.2f}, fine ({len(f)}) {f[k].mean():.2f}")
            if k.startswith("oracle"):
                note += "; uses the held-out label (bound, not a method)"
            w.writerow([f"{run_dir.name}/{k}", datetime.date.today().isoformat(),
                        conf, commit, round(float(m[k]), 2), "", note])
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
