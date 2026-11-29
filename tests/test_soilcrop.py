"""soilcrop on synthetic trays: rim and strip removed, fallback to the centre crop, labels never used."""
import numpy as np
import pytest

from soilgsd.config import Config
from soilgsd.soilcrop import soil_crop


def tray(soil_level=140, rim=40, strip=True, H=400, W=600, seed=0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(soil_level, 18, (H, W, 3)), 0, 255).astype(np.uint8)   # textured soil
    img[:30], img[-25:], img[:, :35], img[:, -30:] = rim, rim, rim, rim                # dark rim
    if strip:
        img[5:18] = 252                                                                 # lighting strip
    return img


@pytest.mark.parametrize("soil_level", [60, 90, 140, 175, 200])
def test_rim_and_strip_removed(soil_level):
    crop, (y0, y1, x0, x1), mode = soil_crop(tray(soil_level))
    assert mode == "soil"
    assert y0 >= 30 and y1 <= 400 - 25 and x0 >= 35 and x1 <= 600 - 30
    assert crop.shape[0] * crop.shape[1] > 0.6 * 400 * 600


def test_dark_shadows_inside_soil_do_not_shrink_the_box():
    img = tray()
    rng = np.random.default_rng(1)
    for y, x in rng.integers(60, 340, (80, 2)):            # scattered grain shadows
        img[y:y + 12, x:x + 12] = 30
    _, (y0, y1, x0, x1), mode = soil_crop(img)
    assert mode == "soil" and (y1 - y0) * (x1 - x0) > 0.6 * 400 * 600


def test_fallback_to_centre_crop():
    img = np.zeros((400, 600, 3), np.uint8)
    img[180:220, 280:320] = 150                              # almost no soil
    crop, box, mode = soil_crop(img, 0.9)
    assert mode == "centre" and crop.shape[:2] == (360, 540)


def test_config_default_is_centre():
    assert Config().feature_crop == "centre"
