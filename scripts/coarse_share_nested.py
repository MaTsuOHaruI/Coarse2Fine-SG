"""Coarse-share candidates B1 and B2 against the SAM hybrid, picked by nested leave-one-soil-out.

Candidates (all fitted on the training fold only):
  hybrid      PathB ridge + Eq. 5 stitch (kappa from the config, d_c 6.3). Must reproduce LOSO 42.59 with SAM.
  B1_s{2,4,8} Proposal input (iv) strengthened: after standardising, the 3 coarse-stat columns
              (log count, coverage, log coarse D50 of grains >= 6.3 mm) are multiplied by s, so the
              ridge penalises them s^2 times less. Eq. 4 and Eq. 5 unchanged.
  B2_w{...}   Coarse-share correction after Eq. 5 (a deviation from Eq. 5): a 1-D linear fit of
              gravel % (100 - P(6.3)) on log1p(100 * coverage) over the fold's soils gives F_A, clamped
              to the fold's P(6.3) range; F = w F_A + (1 - w) F_hat; the hybrid curve P is rescaled:
                below d_c   P * F / F_hat
                above d_c   F + (100 - F)(P - F_hat) / (100 - F_hat)

Nested LOSO: for each outer soil, an inner LOSO over the other 23 soils picks the candidate with the
lowest inner mean EMD; the outer EMD of that pick is the honest estimate.

Usage:  uv run python scripts/coarse_share_nested.py [--segmenter sam] [--limit N] [--test-report] [--write NAME]
  --test-report  fit every candidate on all 24 soils and compare it with the hybrid per test soil
  --write NAME   write the submission of candidate NAME (e.g. B1_s4, B2_w0.5, or "pick")
Writes: runs/<stamp>_coarse_share/{candidates.csv, per_soil.csv, summary.txt[, test_report.csv, submission.csv]}
"""
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from soilgsd import config, data
from soilgsd.config import SIEVES, Config
from soilgsd.metrics import clean_curve, emd
from soilgsd.path_b import PathB, comp_to_clr, curve_to_comp
from soilgsd.path_c import blend
from soilgsd.pipeline import add_tool_args, extract, make_tools
from soilgsd.submit import write_submission

DC_MM = 6.3
I_C = int(np.where(SIEVES == DC_MM)[0][0])          # index of the 6.3 mm sieve
N_COARSE = 3                                         # last 3 feature columns: coarse stats (input iv)
COV_COL = -2                                         # coverage column inside feats
B1_SCALES = (2, 4, 8)
B2_WEIGHTS = (0.25, 0.5, 0.75, 1.0)


class PathBScaled(PathB):
    """PathB with the standardised coarse-stat columns multiplied by s before the ridge (s = 1: PathB)."""

    def __init__(self, r=3, alpha=10.0, s=1.0):
        super().__init__(r, alpha)
        self.s = s

    def _z(self, X):
        Xs = self.sc.transform(np.atleast_2d(X))
        Xs[:, -N_COARSE:] *= self.s
        return Xs

    def fit(self, X, curves):
        clr = np.stack([comp_to_clr(curve_to_comp(c)) for c in curves])
        self.pca = PCA(n_components=min(self.r, len(curves) - 1)).fit(clr)
        self.sc = StandardScaler().fit(X)
        self.head = Ridge(alpha=self.alpha).fit(self._z(X), self.pca.transform(clr))
        return self

    def predict(self, x):
        z = np.ravel(self.head.predict(self._z(x)))
        e = np.exp(self.pca.mean_ + z @ self.pca.components_ - (self.pca.mean_ + z @ self.pca.components_).max())
        return clean_curve(100.0 * np.cumsum(e / e.sum()))


def cov_feature(x):
    """Coverage of grains >= 6.3 mm (fraction of tray) -> log1p of percent. Input: Extracted. Output: float."""
    return float(np.log1p(100.0 * max(x.feats[COV_COL], 0.0)))


def rescale_to_F(P, F):
    """Rescale curve P (11,) so that P(6.3) = F, keeping its shape on both sides of d_c (ceiling-analysis formula)."""
    F_hat = P[I_C]
    out = P.copy()
    out[:I_C] = P[:I_C] * F / max(F_hat, 1e-6)
    if 100.0 - F_hat > 1e-6:
        out[I_C:] = F + (100.0 - F) * (P[I_C:] - F_hat) / (100.0 - F_hat)
    else:                                            # no coarse shape left: all coarse mass in the top class
        out[I_C:-1] = F
        out[-1] = 100.0
    return clean_curve(out)


class CoarseShareFit:
    """All candidates fitted once on one training fold. xs: list of Extracted, C: (n, 11) curves [%]."""

    def __init__(self, xs, C, cfg):
        self.cfg = cfg
        X = np.stack([x.feats for x in xs])
        self.b = {s: PathBScaled(cfg.n_pca, cfg.ridge_alpha, s).fit(X, C) for s in (1,) + B1_SCALES}
        cov = np.array([cov_feature(x) for x in xs])
        gravel = 100.0 - C[:, I_C]
        self.slope, self.icpt = np.polyfit(cov, gravel, 1)
        self.F_lo, self.F_hi = C[:, I_C].min(), C[:, I_C].max()

    def F_A(self, x):
        """Path A estimate of P(6.3) [%], clamped to the fold's range. -> (F_A, clamped?)"""
        F = 100.0 - (self.icpt + self.slope * cov_feature(x))
        Fc = float(np.clip(F, self.F_lo, self.F_hi))
        return Fc, Fc != F

    def hybrid(self, x, s=1):
        return blend(self.b[s].predict(x.feats), x.coarse, DC_MM, self.cfg)

    def predict_all(self, x):
        """-> {candidate name: curve (11,)}"""
        P = self.hybrid(x)
        out = {"hybrid": P}
        for s in B1_SCALES:
            out[f"B1_s{s}"] = self.hybrid(x, s)
        F_A, _ = self.F_A(x)
        for w in B2_WEIGHTS:
            out[f"B2_w{w}"] = rescale_to_F(P, w * F_A + (1 - w) * P[I_C])
        return out


def loso_table(xs, C, cfg):
    """LOSO over the given soils. -> DataFrame (soil x candidate) of EMDs."""
    rows = []
    for i in range(len(xs)):
        tr = [j for j in range(len(xs)) if j != i]
        m = CoarseShareFit([xs[j] for j in tr], C[tr], cfg)
        rows.append({k: emd(C[i], p) for k, p in m.predict_all(xs[i]).items()})
    return pd.DataFrame(rows, index=[x.sample_id for x in xs])


def nested(xs, C, cfg):
    """Outer LOSO; inner LOSO on the 23 others picks the candidate. -> (per-soil outer EMD, picks, outer table)"""
    outer = loso_table(xs, C, cfg)
    emds, picks = [], []
    for i in range(len(xs)):
        tr = [j for j in range(len(xs)) if j != i]
        inner = loso_table([xs[j] for j in tr], C[tr], cfg).mean()
        pick = inner.idxmin()
        picks.append(pick)
        emds.append(outer.iloc[i][pick])
    return np.array(emds), picks, outer


def paired_bootstrap(a, b, n=10000, seed=0):
    """95 % CI of mean(a - b) over soils, resampling soils with replacement."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, len(d), (n, len(d)))
    return float(d.mean()), *np.percentile(d[idx].mean(1), [2.5, 97.5])


def load_extracted(D, seg, cfg, emb, ycfg, limit):
    """Extract train + test once (Path A over cached masks is slow) and pickle into cache/."""
    cache = config.cache_dir(ycfg)
    pk = cache / f"extracted_{seg.name}_ms{cfg.max_side}_cr{cfg.tray_crop_frac}_k{cfg.kappa}.pkl"
    if pk.exists() and not limit:
        return pickle.loads(pk.read_bytes())
    train = D["train"][:limit] if limit else D["train"]
    out = {"train": [extract(s, seg, cfg, emb, cache_dir=cache) for s in train],
           "test": [] if limit else [extract(s, seg, cfg, emb, cache_dir=cache) for s in D["test"]]}
    if not limit:
        pk.write_bytes(pickle.dumps(out))
    return out


def main():
    p = add_tool_args(config.base_parser(__doc__))
    p.set_defaults(segmenter="sam")
    p.add_argument("--test-report", action="store_true")
    p.add_argument("--write", default=None)
    p.add_argument("--no-nested", action="store_true", help="plain LOSO only (fast check)")
    a = p.parse_args()
    ycfg = config.load_config(a.config)
    config.set_seed(ycfg["seed"])
    cfg = replace(Config.from_yaml(ycfg), blend_mode="adaptive")
    seg, emb = make_tools(ycfg, a)
    root = config.kaggle_dir(ycfg)
    D = data.load_kaggle(root)
    E = load_extracted(D, seg, cfg, emb, ycfg, a.limit)
    xs = E["train"]
    C = np.asarray(D["curves"], float)[: len(xs)]
    run_dir = config.new_run_dir(ycfg, "coarse_share")
    lines = [f"soils {len(xs)} | segmenter {seg.name} | kappa {cfg.kappa} | d_c {DC_MM}"]

    flat = loso_table(xs, C, cfg)
    lines.append("plain LOSO per candidate (not nested):")
    lines += [f"  {k:10s} {v:6.2f}" for k, v in flat.mean().items()]
    per = flat.copy()
    gravelly = C[:, I_C] < 95.0                       # > 5 % mass at 6.3 mm and up (ceiling-analysis split)
    per["gravelly"] = gravelly
    if not a.no_nested:
        e, picks, _ = nested(xs, C, cfg)
        per["nested"], per["nested_pick"] = e, picks
        d, lo, hi = paired_bootstrap(e, flat["hybrid"])
        lines += [f"NESTED LOSO: {e.mean():.2f}  (hybrid {flat['hybrid'].mean():.2f})",
                  f"  nested - hybrid: {d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]",
                  f"  gravelly ({gravelly.sum()}): nested {e[gravelly].mean():.2f} vs hybrid {flat['hybrid'][gravelly].mean():.2f}",
                  f"  fine ({(~gravelly).sum()}): nested {e[~gravelly].mean():.2f} vs hybrid {flat['hybrid'][~gravelly].mean():.2f}",
                  "  picks: " + ", ".join(f"{k} x{v}" for k, v in pd.Series(picks).value_counts().items())]
    for k in flat.columns:
        if k != "hybrid":
            d, lo, hi = paired_bootstrap(flat[k], flat["hybrid"])
            lines.append(f"  {k:10s} - hybrid (not nested): {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    full_pick = flat.mean().idxmin()
    lines.append(f"pick on all 24 soils (what the nested procedure would submit): {full_pick}")

    flat.mean().rename("loso_emd").to_csv(run_dir / "candidates.csv")
    per.to_csv(run_dir / "per_soil.csv")

    if a.test_report or a.write:
        m = CoarseShareFit(xs, C, cfg)
        info = data.photo_table(root)
        info = info[info.split == "test"]
        rows, preds = [], {}
        for x in E["test"]:
            pa = m.predict_all(x)
            preds[x.sample_id] = pa
            F_A, clamped = m.F_A(x)
            r = dict(sample_id=x.sample_id, phones="/".join(sorted(set(info.phone[info.sample_id == x.sample_id]))), dc_pipeline=x.dc,
                     cov_feat=round(cov_feature(x), 3), F_hat=round(pa["hybrid"][I_C], 1),
                     F_A=round(F_A, 1), clamped=clamped)
            r.update({f"d_{k}": round(emd(pa["hybrid"], v), 2) for k, v in pa.items() if k != "hybrid"})
            rows.append(r)
        T = pd.DataFrame(rows)
        tr_cov = np.array([cov_feature(x) for x in xs])
        lines.append(f"train cov_feat range {tr_cov.min():.3f} to {tr_cov.max():.3f}; "
                     f"train P(6.3) range {C[:, I_C].min():.1f} to {C[:, I_C].max():.1f}")
        lines.append("test report (d_* = EMD between candidate and hybrid on that test soil):")
        lines.append(T.to_string(index=False))
        T.to_csv(run_dir / "test_report.csv", index=False)
        if a.write:
            name = full_pick if a.write == "pick" else a.write
            curves = {s: pa[name] for s, pa in preds.items()}
            write_submission(curves, data.load_test_ids(root), run_dir / "submission.csv")
            lines.append(f"submission ({name}) written to {run_dir / 'submission.csv'}")

    text = "\n".join(lines)
    print(text)
    (run_dir / "summary.txt").write_text(text + "\n")
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
