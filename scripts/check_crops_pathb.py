"""Label-free check of the Path B soil crop on every photo (train and test).

For each photo: soil median lightness, and how close the crop came to its thresholds
(soilcrop.DARK = 0.75, BRIGHT = 1.35 x soil median or 200):
    keep_dark   darkest row/col median KEPT, / soil median   (near DARK: a rim edge may be inside)
    keep_bright brightest row/col median KEPT, / soil median (near the bright limit: a strip may be inside)
    strip_ok    False when a white strip (L ~ 250) would pass as soil (cannot happen since WHITE = 240)
Photos are flagged when keep_dark < 0.8, keep_bright > 1.3 with a near-white kept row (L > 230),
soil median < 80 or > 200, or the crop fell back to the centre.

Usage:  uv run python scripts/check_crops_pathb.py [--images]
Writes: runs/<stamp>_check_crops_pathb/{crops.csv, flagged/*.jpg (with --images: all test photos too)}
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from soilgsd import config
from soilgsd.config import Config
from soilgsd.data import photo_table
from soilgsd.features import resample_to
from soilgsd.pipeline import _load
from soilgsd import soilcrop as SC


def prepared(path, rho, cfg):
    img = _load(path)
    if cfg.max_side and max(img.shape[:2]) > cfg.max_side:
        sc = cfg.max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        rho *= sc
    return resample_to(img, rho, cfg.target_rho)


def margins(img):
    L = SC._lightness(img)
    H, W = L.shape
    med = float(np.median(L[H // 4: 3 * H // 4, W // 4: 3 * W // 4]))
    _, (y0, y1, x0, x1), mode = SC.soil_crop(img)
    r = np.median(L[y0:y1, x0:x1], axis=1)
    c = np.median(L[y0:y1, x0:x1], axis=0)
    kept = np.r_[r, c]
    return dict(soil_median=round(med, 1), keep_dark=round(kept.min() / med, 3), keep_bright=round(kept.max() / med, 3),
                kept_max_L=round(float(kept.max()), 1), strip_ok=min(max(SC.BRIGHT * med, 200), SC.WHITE) < 250,
                crop_frac=round((y1 - y0) * (x1 - x0) / (H * W), 3), mode=mode, box=(y0, y1, x0, x1))


def main():
    p = config.base_parser(__doc__)
    p.add_argument("--images", action="store_true", help="also save every test photo with its box")
    a = p.parse_args()
    ycfg = config.load_config(a.config)
    cfg = Config.from_yaml(ycfg)
    info = photo_table(config.kaggle_dir(ycfg))
    run_dir = config.new_run_dir(ycfg, "check_crops_pathb")
    rows = []
    for r in info.itertuples():
        img = prepared(r.file, r.rho, cfg)
        m = margins(img)
        flag = (m["keep_dark"] < 0.65 or (m["keep_bright"] > 1.3 and m["kept_max_L"] > 230)
                or not 80 <= m["soil_median"] <= 200 or m["mode"] == "centre")
        rows.append(dict(split=r.split, sample_id=r.sample_id, phone=r.phone, photo=Path(r.file).name, flag=flag, **m))
        if flag or (a.images and r.split == "test"):
            v = img.copy()
            y0, y1, x0, x1 = m["box"]
            cv2.rectangle(v, (x0, y0), (x1, y1), (255, 0, 0), 4)
            sub = "flagged" if flag else "test"
            (run_dir / sub).mkdir(exist_ok=True)
            cv2.imwrite(str(run_dir / sub / f"{r.sample_id}__{Path(r.file).stem}.jpg"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
    D = pd.DataFrame(rows)
    D.to_csv(run_dir / "crops.csv", index=False)
    cols = ["soil_median", "keep_dark", "keep_bright", "kept_max_L", "crop_frac"]
    print(D.groupby(["split", "phone"])[cols].agg(["min", "max"]).round(2).to_string())
    print(f"\nflagged photos: {int(D.flag.sum())} of {len(D)}")
    if D.flag.any():
        print(D[D.flag][["split", "sample_id", "photo"] + cols + ["mode"]].to_string(index=False))
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
