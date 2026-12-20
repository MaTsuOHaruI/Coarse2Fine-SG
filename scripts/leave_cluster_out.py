"""Leave-cluster-out CV and the Path B coarse-statistics ablation.

Why: ens_phone won single_phone LOSO (36.2) and failed on the iPhone soils (LB 80.8). Our training
gravels form one tight group of similar curves, so LOSO always leaves 8 near-copies of the held-out
gravel in training. Holding out a whole group asks how a model extrapolates to soils unlike its
training soils, which is what the test set did.

Groups (rule fixed before any result was looked at; training labels only, % passing 2 mm, the
ISO 14688 sand/gravel boundary):
    gravel  P(2 mm) <  40      mixed  40 <= P(2 mm) < 90      fine  P(2 mm) >= 90
Every soil is predicted once, by a model trained without its whole group. LOSO is run on the same
models in the same run for reference.

Models (all fitted on the training fold only):
    mean_curve        arithmetic mean of the fold's curves
    pure_b            soilgsd PathB ridge on the full feature vector (run_loso.py pure_b)
    pure_b_nocoarse   same without the 3 coarse-stat columns (input iv)    -> coarse-stats ablation
    hybrid            pure_b + Eq. 5 stitch, adaptive w, the pipeline's d_c (6.3 mm on training photos)
    hybrid_nocoarse   hybrid on pure_b_nocoarse
    ens_phone         PathBExt(emd) + KNNMedianCurve(k=5) on tex10, rows = soil x phone, centre crop,
                      scored per phone unit (single_phone protocol), plus its two halves
The pipeline models use soil-level features (the mixed protocol of run_loso.py); ens_phone keeps its
own protocol. Compare models within a protocol.

Usage:  uv run python scripts/leave_cluster_out.py [--segmenter sam|classical]
Writes: runs/<stamp>_leave_cluster_out/{per_soil.csv, summary.csv, summary.txt}
        summary.txt ends with results.csv rows (add them after pulling main).
"""
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from coarse_share_nested import load_extracted, paired_bootstrap      # sibling script
from soilgsd import config, data
from soilgsd.baselines import mean_curve
from soilgsd.config import Config
from soilgsd.features import center_crop, image_feats, resample_to
from soilgsd.metrics import clean_curve, emd
from soilgsd.path_b import PathB
from soilgsd.path_b_ext import KNNMedianCurve, PathBExt
from soilgsd.path_c import blend
from soilgsd.pipeline import _load, add_tool_args, make_tools

N_COARSE = 3                    # last 3 columns of Extracted.feats: coarse stats (input iv)
TEX = slice(48, 58)             # texture_feats inside image_feats (after the 48-d thumbnail)
I_2MM = 6


def group_of(curve):
    p2 = curve[I_2MM]
    return "gravel" if p2 < 40 else ("mixed" if p2 < 90 else "fine")


def photo_feats(path, rho, cfg, emb, cache_dir):
    """image_feats of one photo exactly as pipeline.extract computes (and caches) it, centre crop.
    -> thumbnail (48) | texture (10) | colour (6)"""
    prep = f"ms{cfg.max_side}_cr{cfg.tray_crop_frac}"
    fpath = Path(cache_dir) / "features" / f"{emb.name}_{prep}_rho{cfg.target_rho}" / f"{Path(path).stem}.npy"
    if fpath.exists():
        return np.load(fpath)
    img = _load(path)
    if cfg.max_side and max(img.shape[:2]) > cfg.max_side:
        import cv2
        sc = cfg.max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        rho *= sc
    return image_feats(resample_to(center_crop(img, cfg.tray_crop_frac), rho, cfg.target_rho), emb)


def photo_table_feats(root, split, cfg, emb, cache_dir):
    """One row per photo: sample_id, phone, and the image_feats vector (column f0..f63)."""
    info = data.photo_table(root)
    info = info[info.split == split].reset_index(drop=True)
    F = np.stack([photo_feats(r.file, r.rho, cfg, emb, cache_dir) for r in info.itertuples()])
    return pd.concat([info[["sample_id", "phone", "file"]], pd.DataFrame(F, columns=[f"f{j}" for j in range(F.shape[1])])], axis=1)


class EnsPhone:
    def __init__(self, parts=("emd", "knn")):
        self.parts = parts

    def fit(self, X, C, g):
        self.m = []
        if "emd" in self.parts:
            self.m.append(PathBExt(loss="emd").fit(X, C, groups=g))
        if "knn" in self.parts:
            self.m.append(KNNMedianCurve(k=5).fit(X, C, groups=g))
        return self

    def predict(self, x):
        return clean_curve(np.mean([m.predict(x) for m in self.m], 0))


def pipeline_scores(xs, C, cfg, held_out_sets):
    """held_out_sets: list of index arrays; each set is predicted by a model fitted on the rest.
    -> DataFrame soil x model (pipeline models)"""
    X = np.stack([x.feats for x in xs])
    out = {}
    for hold in held_out_sets:
        tr = np.setdiff1d(np.arange(len(xs)), hold)
        full = PathB(cfg.n_pca, cfg.ridge_alpha).fit(X[tr], C[tr])
        noc = PathB(cfg.n_pca, cfg.ridge_alpha).fit(X[tr][:, :-N_COARSE], C[tr])
        mc = mean_curve(C[tr])
        for i in hold:
            pb, pn = full.predict(X[i]), noc.predict(X[i][:-N_COARSE])
            out[xs[i].sample_id] = {
                "mean_curve": emd(C[i], mc),
                "pure_b": emd(C[i], pb), "pure_b_nocoarse": emd(C[i], pn),
                "hybrid": emd(C[i], blend(pb, xs[i].coarse, xs[i].dc, cfg)),
                "hybrid_nocoarse": emd(C[i], blend(pn, xs[i].coarse, xs[i].dc, cfg)),
            }
    return pd.DataFrame(out).T


def ens_scores(P, curve_of, held_out_groups):
    """single_phone scores of ens_phone and its halves. P: photo table; held_out_groups: lists of soils."""
    fc = [c for c in P.columns if c[0] == "f" and c[1:].isdigit()][TEX]      # feature columns f0..f63 only
    U = P.groupby(["sample_id", "phone"], sort=False)[fc].mean().reset_index()
    X, g = U[fc].to_numpy(), U.sample_id.to_numpy()
    C = np.stack([curve_of[s] for s in g])
    out = {}
    for hold in held_out_groups:
        tr = ~np.isin(g, hold)
        models = {k: EnsPhone(parts).fit(X[tr], C[tr], g[tr])
                  for k, parts in (("ens_phone", ("emd", "knn")), ("ens_phone_emd_half", ("emd",)), ("ens_phone_knn_half", ("knn",)))}
        for s in hold:
            units = X[g == s]
            out[s] = {k: float(np.mean([emd(curve_of[s], m.predict(u[None])) for u in units])) for k, m in models.items()}
    return pd.DataFrame(out).T


def main():
    p = add_tool_args(config.base_parser(__doc__))
    a = p.parse_args()
    ycfg = config.load_config(a.config)
    config.set_seed(ycfg["seed"])
    cfg = replace(Config.from_yaml(ycfg), blend_mode="adaptive")
    seg, emb = make_tools(ycfg, a)
    root = config.kaggle_dir(ycfg)
    D = data.load_kaggle(root)
    xs = load_extracted(D, seg, cfg, emb, ycfg, a.limit)["train"]
    C = np.asarray(D["curves"], float)[: len(xs)]
    ids = [x.sample_id for x in xs]
    curve_of = dict(zip(ids, C))
    grp = pd.Series({s: group_of(c) for s, c in curve_of.items()})
    P = photo_table_feats(root, "train", cfg, emb, config.cache_dir(ycfg))
    P = P[P.sample_id.isin(ids)]

    groups = {k: list(grp.index[grp == k]) for k in ("gravel", "mixed", "fine")}
    lco_sets = [np.array([ids.index(s) for s in v]) for v in groups.values()]
    loso_sets = [np.array([i]) for i in range(len(xs))]
    tables = {}
    for proto, sets, hold_soils in (("loso", loso_sets, [[s] for s in ids]), ("lco", lco_sets, list(groups.values()))):
        T = pipeline_scores(xs, C, cfg, sets).join(ens_scores(P, curve_of, hold_soils))
        tables[proto] = T.loc[ids]

    run_dir = config.new_run_dir(ycfg, "leave_cluster_out")
    per = pd.concat({k: v for k, v in tables.items()}, axis=1)
    per[("group", "")] = grp
    per.to_csv(run_dir / "per_soil.csv")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""

    lines = [f"soils {len(ids)} | segmenter {seg.name} | embedder {emb.name} | groups by P(2 mm): "
             + ", ".join(f"{k} {len(v)} ({' '.join(v)})" for k, v in groups.items())]
    rows = []
    for m in tables["loso"].columns:
        lo, lc = tables["loso"][m], tables["lco"][m]
        r = dict(model=m, loso=lo.mean(), lco=lc.mean(), **{f"lco_{k}": lc[v].mean() for k, v in groups.items()},
                 **{f"loso_{k}": lo[v].mean() for k, v in groups.items()})
        rows.append(r)
    S = pd.DataFrame(rows).set_index("model")
    S.to_csv(run_dir / "summary.csv")
    lines.append("\nmean EMD (pipeline models: mixed protocol; ens_phone*: single_phone protocol)")
    lines.append(S.round(2).to_string())

    lines.append("\ncoarse-stats ablation (paired over soils, 95% bootstrap CI):")
    for proto in ("loso", "lco"):
        for base in ("pure_b", "hybrid"):
            d, lo_, hi_ = paired_bootstrap(tables[proto][f"{base}_nocoarse"], tables[proto][base])
            lines.append(f"  {proto:4s} {base}_nocoarse - {base}: {d:+.2f} [{lo_:+.2f}, {hi_:+.2f}]")
    lines.append("\nLCO minus LOSO (how much each model loses when its soil's whole group is unseen):")
    for m in S.index:
        d, lo_, hi_ = paired_bootstrap(tables["lco"][m], tables["loso"][m])
        lines.append(f"  {m:20s} {d:+6.2f} [{lo_:+.2f}, {hi_:+.2f}]")

    date = run_dir.name[:8]
    stamp = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    conf = f"segmenter={seg.name} embedder={emb.name} n_pca={cfg.n_pca} ridge_alpha={cfg.ridge_alpha} kappa={cfg.kappa} crop={cfg.tray_crop_frac} max_side={cfg.max_side} script=scripts/leave_cluster_out.py"
    lines.append("\nresults.csv rows:")
    for m in S.index:
        proto = "single_phone" if m.startswith("ens_phone") else "mixed"
        for cv in ("loso", "lco"):
            what = ("LOSO 24 soils" if cv == "loso" else
                    "leave-cluster-out: groups by P(2 mm) <40 / 40-90 / >=90, each soil predicted by a model trained without its whole group")
            g = "; ".join(f"{k} {S.loc[m, f'{cv}_{k}']:.2f}" for k in groups)
            lines.append(f'{run_dir.name}/{cv}_{m},{stamp},"{conf} protocol={proto}",{commit},{S.loc[m, cv]:.2f},,"{what}; {proto} protocol; per group {g}"')
    text = "\n".join(lines)
    print(text)
    (run_dir / "summary.txt").write_text(text + "\n")
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
