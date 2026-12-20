"""Identify the Nov 28 Kaggle upload (46.62 public / 75.60 private) by rebuilding Path B variants from cache.

The upload's command was never recorded. Its file (runs/kaggle_20261128_pure_b_upload/submission.csv, the same
bytes as the copy Haruki downloaded from the Kaggle submission page on Dec 20: SHA-256 checked below) is
compared with pure_b refitted on all 24 training soils from the cached extractions:
  sam_pure_b         PathB ridge on all features, coarse stats from SAM masks
  sam_pure_b_nocoarse  same without the 3 coarse-stat columns (segmenter no longer matters)
  classical_pure_b   main's pure_b file (runs/20261130_003051_submission_pure_b), coarse stats from classical masks

Usage:  uv run python scripts/check_nov28_upload.py
Writes: runs/<stamp>_check_nov28_upload/{per_soil.csv, summary.txt}
"""
import csv
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from soilgsd import config, data
from soilgsd.config import LOG_WIDTHS, Config

from coarse_share_nested import N_COARSE, PathBScaled

UPLOAD = "runs/kaggle_20261128_pure_b_upload/submission.csv"
UPLOAD_SHA256 = "d07cfacd8404bd92a2ec65a2344a132b8065b44b04c169599e86ca6fe1087790"   # Kaggle download, Dec 20
MAIN_PURE_B = "runs/20261130_003051_submission_pure_b/submission.csv"
SAM_PKL = "extracted_sam_vit_b_t1024_o256_ms4096_cr0.9_k3.0.pkl"


def load_submission(path):
    """Submission CSV -> {sample_id: (11,) curve in %}."""
    rows = list(csv.reader(open(path, encoding="utf-8")))[1:]
    return {r[0]: np.array(r[1:], float) for r in rows if r}


def emd_left(p, q):
    """Left-endpoint log-weighted EMD between two (11,) curves."""
    return float(np.sum(np.abs(p[:10] - q[:10]) * np.asarray(LOG_WIDTHS)))


def main():
    a = config.base_parser(__doc__).parse_args()
    ycfg = config.load_config(a.config)
    cfg = Config.from_yaml(ycfg)
    up_path = Path(__file__).resolve().parents[1] / UPLOAD
    sha = hashlib.sha256(up_path.read_bytes()).hexdigest()
    if sha != UPLOAD_SHA256:
        raise SystemExit(f"{up_path} is not the Kaggle file (SHA-256 {sha})")

    D = data.load_kaggle(config.kaggle_dir(ycfg))
    E = pickle.loads((config.cache_dir(ycfg) / SAM_PKL).read_bytes())
    C = np.asarray(D["curves"], float)
    X = np.stack([x.feats for x in E["train"]])
    keep = slice(0, X.shape[1] - N_COARSE)

    cands = {}
    m = PathBScaled(cfg.n_pca, cfg.ridge_alpha, 1.0).fit(X, C)
    cands["sam_pure_b"] = {x.sample_id: m.predict(x.feats) for x in E["test"]}
    m = PathBScaled(cfg.n_pca, cfg.ridge_alpha, 1.0).fit(X[:, keep], C)
    cands["sam_pure_b_nocoarse"] = {x.sample_id: m.predict(x.feats[keep]) for x in E["test"]}
    cands["classical_pure_b"] = load_submission(MAIN_PURE_B)

    up = load_submission(up_path)
    per = pd.DataFrame({k: {s: emd_left(up[s], c[s]) for s in up} for k, c in cands.items()})
    run_dir = config.new_run_dir(ycfg, "check_nov28_upload")
    per.round(4).to_csv(run_dir / "per_soil.csv")
    lines = [f"upload {up_path} (SHA-256 matches the Kaggle download)",
             "mean / max EMD between the upload and each candidate over the 10 test soils:"]
    lines += [f"  {k:20s} {per[k].mean():8.4f} {per[k].max():8.4f}" for k in per.columns]
    text = "\n".join(lines)
    print(text)
    (run_dir / "summary.txt").write_text(text + "\n")
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
