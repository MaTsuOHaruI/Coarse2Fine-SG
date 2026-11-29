"""Path B ens_phone on soil-crop texture features (tray rim / light strip removed per photo).

Same model as scripts/make_submission_pathb_ext.py --model ens_phone (PathBExt loss=emd + KNNMedianCurve k=5,
both trained on one row per (soil, phone)); only the image region the 10 texture features are computed on
changes: soilgsd.soilcrop.soil_crop instead of the fixed 0.9 centre crop.

Usage:  uv run python scripts/make_submission_pathb_soilcrop.py [--crop soil|centre] [--loso] [--save-crops]
  --crop         soil (default here) or centre (the fixed tray_crop_frac crop, i.e. feature_crop=centre)
  --loso         also print the single_phone LOSO score (expected 35.72; 36.24 with the centre crop)
  --save-crops   write every test photo with its crop box to crops/ in the run folder (check the iPhone framing!)
Writes: runs/<stamp>_submission_pathb_soilcrop/{submission.csv, features.csv, crops/*.jpg}
features.csv has one row per photo with the crop box, its share of the image (crop_frac) and the crop mode
("soil", or "centre" when soilcrop fell back to the centre crop).
"""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from soilgsd import config
from soilgsd.config import Config, ID_COLUMN
from soilgsd.data import load_labels, load_test_ids, photo_table
from soilgsd.features import center_crop, resample_to, texture_feats
from soilgsd.metrics import clean_curve, emd
from soilgsd.path_b_ext import KNNMedianCurve, PathBExt
from soilgsd.pipeline import _load
from soilgsd.soilcrop import soil_crop
from soilgsd.submit import write_submission


def _prepared(path, rho, cfg):
    """pipeline.extract preprocessing before the crop: max_side downscale (rho rescaled)."""
    img = _load(path)
    if cfg.max_side and max(img.shape[:2]) > cfg.max_side:
        sc = cfg.max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        rho *= sc
    return img, rho


def soil_image_full_shape(path, rho, cfg):
    img, rho = _prepared(path, rho, cfg)
    return resample_to(img, rho, cfg.target_rho).shape[:2]


def soil_image(path, rho, cfg, crop="soil"):
    """At cfg.target_rho, then the soil crop (or the centre crop). -> (crop, box, mode)"""
    img, rho = _prepared(path, rho, cfg)
    if crop == "centre":                     # as pipeline.extract: centre crop first, then resample
        out = resample_to(center_crop(img, cfg.tray_crop_frac), rho, cfg.target_rho)
        H, W = resample_to(img, rho, cfg.target_rho).shape[:2]
        h, w = out.shape[:2]
        y, x = (H - h) // 2, (W - w) // 2             # box drawn on the resampled full photo
        return out, (y, y + h, x, x + w), "centre"
    return soil_crop(resample_to(img, rho, cfg.target_rho), cfg.tray_crop_frac)


class EnsPhone:
    def fit(self, X, curves, groups):
        self.a = PathBExt(loss="emd").fit(X, curves, groups=groups)
        self.b = KNNMedianCurve(k=5).fit(X, curves, groups=groups)
        return self

    def predict(self, x):
        return clean_curve((self.a.predict(x) + self.b.predict(x)) / 2)


def main():
    p = config.base_parser(__doc__)
    p.add_argument("--loso", action="store_true")
    p.add_argument("--save-crops", action="store_true")
    p.add_argument("--crop", default="soil", choices=["soil", "centre"])
    a = p.parse_args()
    ycfg = config.load_config(a.config)
    cfg = Config.from_yaml(ycfg)
    root = config.kaggle_dir(ycfg)
    info = photo_table(root)
    run_dir = config.new_run_dir(ycfg, f"submission_pathb_{a.crop}crop")

    rows = []
    for i, r in info.iterrows():
        img, box, mode = soil_image(r.file, r.rho, cfg, a.crop)
        full_shape = soil_image_full_shape(r.file, r.rho, cfg)
        frac = (box[1] - box[0]) * (box[3] - box[2]) / (full_shape[0] * full_shape[1])
        rows.append(dict(split=r.split, sample_id=r.sample_id, phone=r.phone, photo=Path(r.file).name,
                         box=box, crop_frac=round(frac, 3), crop_mode=mode,
                         **{f"t{j}": v for j, v in enumerate(texture_feats(img))}))
        if a.save_crops and r.split == "test":
            im, rho = _prepared(r.file, r.rho, cfg)
            full = resample_to(im, rho, cfg.target_rho).copy()
            y0, y1, x0, x1 = box
            cv2.rectangle(full, (x0, y0), (x1, y1), (255, 0, 0), 4)
            (run_dir / "crops").mkdir(exist_ok=True)
            cv2.imwrite(str(run_dir / "crops" / f"{r.sample_id}__{Path(r.file).stem}_{frac:.0%}_{mode}.jpg"),
                        cv2.cvtColor(full, cv2.COLOR_RGB2BGR))
    F = pd.DataFrame(rows)
    F.to_csv(run_dir / "features.csv", index=False)
    tcols = [f"t{j}" for j in range(10)]
    te = F[F.split == "test"]
    if len(te):
        print("test photos: crop_frac min %.2f, fallbacks to centre: %d" % (te.crop_frac.min(), (te.crop_mode == "centre").sum()))

    lab = load_labels(root)
    curve_of = {r[0]: clean_curve(np.asarray(r[1:], float)) for r in lab.itertuples(index=False)}
    unit = F.groupby(["split", "sample_id", "phone"], sort=False)[tcols].mean().reset_index()
    trU = unit[unit.split == "train"].reset_index(drop=True)
    X, g = trU[tcols].to_numpy(), trU.sample_id.to_numpy()
    C = np.stack([curve_of[s] for s in g])

    if a.loso:
        per = []
        for s in lab[ID_COLUMN]:
            m = EnsPhone().fit(X[g != s], C[g != s], g[g != s])
            per.append(np.mean([emd(curve_of[s], m.predict(x)) for x in X[g == s]]))
        print(f"single_phone LOSO (ens_phone, {a.crop} crop): {np.mean(per):.2f}")

    teU = unit[unit.split == "test"]
    if teU.empty:
        print("no test photos found; submission not written")
        return
    m = EnsPhone().fit(X, C, g)
    curves = {}
    for s, grp in teU.groupby("sample_id", sort=False):      # one phone per test soil; average if several
        curves[s] = clean_curve(np.mean([m.predict(x) for x in grp[tcols].to_numpy()], 0))
    write_submission(curves, load_test_ids(root), run_dir / "submission.csv")
    print(f"written {run_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()
