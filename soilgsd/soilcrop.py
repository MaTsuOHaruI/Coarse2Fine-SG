"""Soil-only crop for Path B texture features (NEW file; nothing existing is changed).

The tray rim / table (dark) and the lighting strip (bright) run as bands along the image edges, so they are
found per ROW and per COLUMN from the median brightness, not per pixel: scattered dark shadows between gravel
grains and single pale grains do not move a row's median, a rim band does.

    soil_box(rgb)          -> (y0, y1, x0, x1) or None when no good box is found
    soil_crop(rgb, frac)   -> (crop, box, mode): mode "soil", or "centre" (fallback: soilgsd.features.center_crop
                              with frac) when the soil box covers less than MIN_AREA of the image

Works on the image already resampled to the Path B working scale (4.6 px/mm). Label-free and per photo.
"""
import numpy as np
import cv2

DARK = 0.75       # a row/col is rim when its median brightness < DARK x soil median (tray inner wall reaches ~0.65)
BRIGHT = 1.35     # ... or > BRIGHT x soil median (and > 200): lighting strip, white tray edge
WHITE = 240       # ... or > WHITE whatever the soil: near-white rows are never soil (pale soils, median > 178)
MIN_AREA = 0.4    # smaller boxes fall back to the centre crop
INSET = 0.03


def _lightness(rgb):
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    return cv2.GaussianBlur(L, (0, 0), 2.0)


def _longest_run(ok):
    best, cur, start, bs = 0, 0, 0, 0
    for i, v in enumerate(ok):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, bs = cur, start
        else:
            cur = 0
    return bs, bs + best


def soil_box(rgb, iters=3):
    L = _lightness(rgb)
    H, W = L.shape
    med = float(np.median(L[H // 4: 3 * H // 4, W // 4: 3 * W // 4]))
    lo, hi = DARK * med, min(max(BRIGHT * med, 200.0), WHITE)
    y0, y1, x0, x1 = 0, H, 0, W
    for _ in range(iters):
        r = np.median(L[:, x0:x1], axis=1)
        c = np.median(L[y0:y1, :], axis=0)
        ny0, ny1 = _longest_run((r > lo) & (r < hi))
        nx0, nx1 = _longest_run((c > lo) & (c < hi))
        if ny1 - ny0 < 0.2 * H or nx1 - nx0 < 0.2 * W:
            return None
        y0, y1, x0, x1 = ny0, ny1, nx0, nx1
    dy, dx = int(INSET * (y1 - y0)), int(INSET * (x1 - x0))
    return y0 + dy, y1 - dy, x0 + dx, x1 - dx


def soil_crop(rgb, centre_frac=0.9):
    H, W = rgb.shape[:2]
    box = soil_box(rgb)
    if box is None or (box[1] - box[0]) * (box[3] - box[2]) < MIN_AREA * H * W:
        h, w = int(H * centre_frac), int(W * centre_frac)
        y, x = (H - h) // 2, (W - w) // 2
        return rgb[y:y + h, x:x + w], (y, y + h, x, x + w), "centre"
    y0, y1, x0, x1 = box
    return rgb[y0:y1, x0:x1], box, "soil"
