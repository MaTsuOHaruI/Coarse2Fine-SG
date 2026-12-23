"""Ablation: DINOv2 embedding instead of the 4x4 colour thumbnail in Path B (24 Kaggle soils).

Path B's input is [image embedding | 10 texture | 6 colour | 3 coarse stats]. This script swaps only
the first block, everything else stays the same:
  thumb   48 values, the 4x4 colour thumbnail (the reported pipeline)
  dino    384 values of frozen DINOv2 ViT-S/14, reduced to dino_pca_dims (8) PCA scores
The embedding is the mean over the full 224 px tiles of the photo at 4.6 px/mm, averaged over the soil's
photos. Masks, grains and crossover (6.3 mm) come from the same SAM cache for both.

Deviation from the proposal: it planned to fit the DINOv2 PCA on FRDR photos. Here the PCA is fitted
on the training soils of each fold (inner folds too), so no held-out soil is ever seen.

Comparisons, fixed before running (EMD dino minus thumb, paired per soil, 95 % percentile bootstrap,
10,000 resamples; below 0: DINOv2 helps):
  primary     fixed_pure_b    plain LOSO, default rank and alpha   (thumb: 42.965)
  secondary   fixed_hybrid    plain LOSO, default kappa            (thumb: 42.590)
              nested_pure_b, nested_hybrid   rank, alpha, kappa chosen in an inner LOSO (40.769, 40.784)
Rule: DINOv2 is better only if the whole interval is below 0, worse if it is all above 0, otherwise
inconclusive. Every outcome is reported.
The thumb scores must reproduce the values above, or the script stops.

Usage:  uv run python scripts/dino_ablation.py [--device cuda]
Writes: runs/<stamp>_dino_ablation/{per_soil,summary,comparisons,picks_thumb,picks_dino}.csv, results_rows.csv
Embeddings go to cache/features/dinov2_vits14_.../, one file per photo (resumable).
"""
import datetime
import subprocess
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import erhans_final_eval as final_eval                      # sibling script (scripts/ is on sys.path)
from soilgsd import config, data
from soilgsd.config import Config, ID_COLUMN, SIEVE_COLUMNS
from soilgsd.features import Dinov2Embedder
from soilgsd.metrics import clean_curve, emd
from soilgsd.path_b import PathB
from soilgsd.pipeline import _CachedRegions, extract

N_THUMB, N_DINO = 48, 384                                   # length of the embedding block
SAM_NAME = "sam_vit_b_t1024_o256"
EXPECTED_THUMB = {"fixed_pure_b": 42.965, "fixed_hybrid": 42.590,
                  "nested_pure_b": 40.769, "nested_hybrid": 40.784}
PRIMARY = "fixed_pure_b"


class EmbeddingPcaPathB(PathB):
    """PathB whose first n_embed inputs are first reduced to n_dims PCA scores.

    The PCA is fitted in fit(), so only on the training soils passed in."""
    n_embed, n_dims = N_DINO, 8

    def reduce(self, X):
        """(n, n_embed + rest) -> (n, n_dims + rest)"""
        X = np.atleast_2d(X)
        return np.hstack([self.embed_pca.transform(X[:, :self.n_embed]), X[:, self.n_embed:]])

    def fit(self, X, curves):
        n_dims = min(self.n_dims, len(X) - 1)
        self.embed_pca = PCA(n_components=n_dims, svd_solver="full").fit(X[:, :self.n_embed])
        return super().fit(self.reduce(X), curves)

    def predict(self, x):
        return super().predict(self.reduce(x))


@contextmanager
def path_b_class(cls):
    """Run final_eval's LOSO and nested LOSO with another Path B class, then restore the original."""
    original = final_eval.PathB
    final_eval.PathB = cls
    try:
        yield
    finally:
        final_eval.PathB = original


def verdict(lo, hi):
    """The pre-registered rule: which side of 0 the whole 95 % interval is on."""
    return "better" if hi < 0 else "worse" if lo > 0 else "inconclusive"


def compare(errors_a, errors_b, seed):
    """Per-soil EMDs, same order. Out: dict with mean of a - b, 95 % interval, soils better / worse, rule."""
    d = np.asarray(errors_a) - np.asarray(errors_b)
    mean, lo, hi = final_eval.paired_bootstrap(errors_a, errors_b, seed=seed)
    return {"difference": mean, "ci_low": lo, "ci_high": hi, "n_soils": len(d),
            "n_better": int((d < -1e-6).sum()), "n_worse": int((d > 1e-6).sum()), "verdict": verdict(lo, hi)}


def commit_and_dirty(paths=("scripts", "soilgsd", "configs")):
    """(full HEAD hash, list of tracked or untracked files under paths that differ from it)"""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=config.REPO_ROOT, text=True)
    lines = git("status", "--porcelain", "--", *paths).splitlines()
    return git("rev-parse", "HEAD").strip(), [line[3:] for line in lines]


def dirty_note(dirty):
    return f"; uncommitted at run time: {' '.join(dirty)}" if dirty else ""


class _NoSegmenter:
    """Has the SAM cache name but refuses to segment: every mask must come from the cache."""
    name = SAM_NAME

    def segment(self, rgb):
        raise RuntimeError("a Kaggle photo has no cached SAM mask")


def main():
    args = config.base_parser(__doc__).parse_args()
    ycfg = config.load_config(args.config)
    cfg, seed, cache = Config.from_yaml(ycfg), ycfg["seed"], config.cache_dir(ycfg)
    config.set_seed(seed)
    EmbeddingPcaPathB.n_dims = ycfg["path_b"]["dino_pca_dims"]

    labels = data.load_labels(config.kaggle_dir(ycfg))
    curves = np.stack([clean_curve(p) for p in labels[SIEVE_COLUMNS].to_numpy(float)])
    pickle_path = cache / f"extracted_{SAM_NAME}_ms4096_cr0.9_k3.0.pkl"
    thumb = final_eval.load_cache(pickle_path, labels)

    embedder = Dinov2Embedder(device=config.pick_device(args.device))
    samples = {s.sample_id: s for s in load_training_samples(ycfg)}
    dino = []
    for i, x in enumerate(thumb[:args.limit]):
        dino.append(extract(samples[x.sample_id], _NoSegmenter(), cfg, embedder, cache))
        print(f"{i + 1}/{len(thumb)} {x.sample_id}: {len(samples[x.sample_id].photos)} photos", flush=True)
        # everything except the embedding block must be identical to the thumbnail run
        np.testing.assert_allclose(dino[-1].feats[N_DINO:], x.feats[N_THUMB:], rtol=1e-6)
        np.testing.assert_allclose(dino[-1].coarse.b_mm, x.coarse.b_mm)
        if not dino[-1].dc == x.dc == final_eval.DC:
            raise ValueError(f"{x.sample_id}: crossover {dino[-1].dc} mm, expected {final_eval.DC}")
    if args.limit:
        print("--limit: embeddings only, no scores")
        return

    pred, picks = {}, {}
    pred["thumb"], picks["thumb"] = final_eval.evaluate(thumb, curves, cfg)
    with path_b_class(EmbeddingPcaPathB):
        pred["dino"], picks["dino"] = final_eval.evaluate(dino, curves, cfg)
    errors = {f"{e}_{m}": np.array([emd(t, p) for t, p in zip(curves, pred[e][m])])
              for e in pred for m in EXPECTED_THUMB}
    for m, expected in EXPECTED_THUMB.items():
        got = errors[f"thumb_{m}"].mean()
        print(f"check thumb {m}: {got:.3f} (expected {expected})")
        if abs(got - expected) > 0.001:
            raise SystemExit("the thumbnail scores are not reproduced; no result is written")

    run_dir = config.new_run_dir(ycfg, "dino_ablation")
    pd.DataFrame({ID_COLUMN: labels[ID_COLUMN], "true_P6.3": curves[:, final_eval.IC], **errors}).to_csv(
        run_dir / "per_soil.csv", index=False)
    for e in picks:
        picks[e].to_csv(run_dir / f"picks_{e}.csv", index=False)
    summary = pd.DataFrame([{"method": k, "emd": v.mean()} for k, v in errors.items()])
    summary.to_csv(run_dir / "summary.csv", index=False)
    comparisons = pd.DataFrame([{"comparison": m, "role": "primary" if m == PRIMARY else "secondary",
                                 **compare(errors[f"dino_{m}"], errors[f"thumb_{m}"], seed)}
                                for m in EXPECTED_THUMB])
    comparisons.to_csv(run_dir / "comparisons.csv", index=False)

    commit, dirty = commit_and_dirty()
    conf = (f"segmenter={SAM_NAME} embedder=dinov2_vits14 dino_pca_dims={EmbeddingPcaPathB.n_dims} "
            f"(PCA fitted in fold on soil means) d_c=6.3 config={cfg} grid ranks={final_eval.RANKS} "
            f"alpha={final_eval.ALPHAS} kappa={final_eval.KAPPAS} metric=left script=scripts/dino_ablation.py")
    rows = []
    for r in comparisons.itertuples():
        note = (f"DINOv2 vs colour thumbnail, {r.role}; 24 soils; thumb {errors['thumb_' + r.comparison].mean():.3f}; "
                f"dino minus thumb {r.difference:+.3f}, 95% paired bootstrap [{r.ci_low:.3f}, {r.ci_high:.3f}] "
                f"(10000 draws, seed={seed}); {r.n_better} better / {r.n_worse} worse; rule: {r.verdict}"
                + dirty_note(dirty))
        rows.append([f"{run_dir.name}/dino_{r.comparison}", datetime.date.today().isoformat(), conf, commit,
                     f"{errors['dino_' + r.comparison].mean():.3f}", "", note])
    pd.DataFrame(rows, columns=final_eval.FIELDS).to_csv(run_dir / "results_rows.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(comparisons.round(3).to_string(index=False))
    print(f"written to {run_dir}")


def load_training_samples(ycfg):
    """The Kaggle training soils as pipeline Samples (photo paths and px/mm)."""
    return data.load_kaggle(config.kaggle_dir(ycfg))["train"]


if __name__ == "__main__":
    main()
