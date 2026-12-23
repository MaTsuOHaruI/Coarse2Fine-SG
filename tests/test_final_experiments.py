"""Tests for scripts/dino_ablation.py and scripts/frdr_resolution.py (synthetic data, no photos needed)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dino_ablation as dino  # noqa: E402
import erhans_final_eval as final_eval  # noqa: E402
import frdr_resolution as frdr  # noqa: E402
from soilgsd import config  # noqa: E402
from soilgsd.config import Config, ID_COLUMN, SIEVE_COLUMNS, SIEVES  # noqa: E402
from soilgsd.metrics import emd  # noqa: E402
from soilgsd.path_a import CoarseResult  # noqa: E402
from soilgsd.path_b import PathB  # noqa: E402
from soilgsd.pipeline import Extracted, Sample, extract  # noqa: E402
from soilgsd.segment import ClassicalSegmenter  # noqa: E402

BNQ_MM = np.array([0.08, 0.16, 0.315, 0.63, 1.25, 2.0, 2.5, 5, 10, 14, 20, 28, 40, 56, 63, 80])


def random_curves(rng, n):
    C = np.cumsum(rng.dirichlet(np.ones(11), size=n), axis=1) * 100
    C[:, -1] = 100
    return C


def soils(rng, n, n_feats):
    grains = [np.exp(rng.uniform(np.log(1.9), np.log(40), 30)) for _ in range(n)]
    return [Extracted(f"S{i}", CoarseResult(b, b ** 3, b ** 2, 1e4), 2.0, rng.normal(size=n_feats))
            for i, b in enumerate(grains)]


def frdr_labels(curves):
    C = curves.copy()
    C[:, :frdr.FIRST_SCORED] = 0
    out = pd.DataFrame(C, columns=SIEVE_COLUMNS)
    out.insert(0, ID_COLUMN, [f"S{i}" for i in range(len(C))])
    return out


# ---- DINOv2 ablation ----

def test_embedding_pca_is_fitted_on_the_training_rows_only():
    rng = np.random.default_rng(0)
    X, C = rng.normal(size=(12, 384 + 19)), random_curves(rng, 12)
    m = dino.EmbeddingPcaPathB(3, 10.0).fit(X, C)
    np.testing.assert_allclose(m.embed_pca.mean_, X[:, :384].mean(0))
    assert m.sc.n_features_in_ == 8 + 19
    # by hand: the same as reducing first and using the plain PathB
    by_hand = PathB(3, 10.0).fit(m.reduce(X), C).predict(m.reduce(X[0]))
    np.testing.assert_allclose(m.predict(X[0]), by_hand)


def test_dino_held_out_soil_does_not_change_the_other_predictions_inputs(monkeypatch):
    """The held-out label must not reach its own prediction, and PathB must be restored afterwards."""
    monkeypatch.setattr(final_eval, "RANKS", (2,))
    monkeypatch.setattr(final_eval, "ALPHAS", (1., 10.))
    monkeypatch.setattr(final_eval, "KAPPAS", (3.,))
    rng = np.random.default_rng(1)
    X = [SimpleNamespace(sample_id=f"S{i}", feats=rng.normal(size=384 + 19), coarse=CoarseResult()) for i in range(6)]
    C = random_curves(rng, 6)
    seen = []

    class Spy(dino.EmbeddingPcaPathB):
        def fit(self, X, curves):
            seen.append(len(X))
            return super().fit(X, curves)

    with dino.path_b_class(Spy):
        before, _ = final_eval.evaluate(X, C, Config())
        C[0] = np.linspace(0, 100, 11) ** 2 / 100
        after, _ = final_eval.evaluate(X, C, Config())
    assert final_eval.PathB is PathB
    assert set(seen) == {4, 5}                              # inner folds and outer folds, never all 6
    for k in before:
        np.testing.assert_allclose(before[k][0], after[k][0], atol=1e-9)


def test_rule_and_direction():
    assert dino.verdict(-2, -1) == "better" and dino.verdict(1, 2) == "worse" and dino.verdict(-1, 1) == "inconclusive"
    c = dino.compare(np.arange(5.) - 1, np.arange(5.), 0)
    assert c["difference"] == -1 and c["verdict"] == "better" and c["n_better"] == 5


# ---- FRDR labels and photo list ----

def test_map_label_hits_sieves_and_blanks_the_unlabelled_ones():
    p = np.linspace(5, 100, 16)
    c = frdr.map_label(BNQ_MM, p)
    assert (c[:4] == 0).all() and c[-1] == 100 and (np.diff(c) >= 0).all()
    for mm in (0.63, 2.0, 20.0, 63.0):
        assert c[list(SIEVES).index(mm)] == pytest.approx(p[list(BNQ_MM).index(mm)])
    assert p[7] < c[SIEVE_COLUMNS.index("6.3")] < p[8]
    with pytest.raises(ValueError):
        frdr.map_label(BNQ_MM[4:], p[4:])                   # starts at 1.25 mm: 0.2 mm is not covered


def test_padded_emd_scores_only_from_0_2_mm():
    a, b = random_curves(np.random.default_rng(2), 2)
    pa, pb = a.copy(), b.copy()
    pa[:4] = pb[:4] = 0
    by_hand = sum(abs(a[i] - b[i]) * np.log10(SIEVES[i + 1] / SIEVES[i]) for i in range(4, 10))
    assert emd(pa, pb) == pytest.approx(by_hand)


def test_photo_plan_nested_layout_and_order(tmp_path):
    names = [f"{s}_bulk_dry_tray{t:03d}_01" for s in ("0001", "0002") for t in range(4)]
    pd.DataFrame({ID_COLUMN: [n[:4] for n in names], "image_path": [f"images/x/{n}.jpg" for n in names]}).to_csv(
        tmp_path / "sel.csv", index=False)
    (tmp_path / "deep" / "er").mkdir(parents=True)
    (tmp_path / "deep" / "er" / f"{names[0]}.JPG").touch()
    (tmp_path / f"{names[4]}.jpg").touch()
    plan = frdr.photo_plan(tmp_path / "sel.csv", tmp_path, 2)
    assert plan["stem"].tolist() == [names[0], names[4], names[1], names[5]]
    assert plan["path"].isna().tolist() == [False, False, True, True]


# ---- FRDR pipeline ----

def test_cached_soil_equals_pipeline_extract(tmp_path, monkeypatch):
    """Two photos through the cache give what pipeline.extract gives on the same shrunk images."""
    monkeypatch.setenv("SOILGSD_CACHE_DIR", str(tmp_path / "cache"))
    ycfg, cfg, seg = config.load_config(), Config(), ClassicalSegmenter()
    rng, shrunk, stems = np.random.default_rng(3), [], ["p0", "p1"]
    for stem in stems:
        img = np.clip(rng.normal(200, 5, (1000, 1500, 3)), 0, 255).astype(np.uint8)
        for _ in range(25):
            x, y = rng.integers(150, 1350), rng.integers(150, 850)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(25, 60)), (90, 80, 70), -1)
        path = tmp_path / f"{stem}.png"
        cv2.imwrite(str(path), img)
        native = frdr._load(path)
        native_rho = frdr.native_scale(native.shape)
        scale = native_rho * 0.8
        shrunk.append(frdr.downsample(native, native_rho, scale))
        frdr.process_photo(path, scale, seg, cfg, *frdr.cache_paths(ycfg, cfg, scale, seg.name, stem))
    got = frdr.load_soil("S", stems, scale, seg.name, cfg, ycfg)
    want = extract(Sample("S", shrunk), seg, Config(max_side=0))
    np.testing.assert_allclose(got.feats, want.feats)
    np.testing.assert_allclose(got.coarse.b_mm, want.coarse.b_mm)
    np.testing.assert_allclose(got.coarse.mass, want.coarse.mass)
    assert got.dc == want.dc and got.coarse.b_mm.size > 5


def test_native_scale_follows_the_long_side():
    assert frdr.native_scale((5464, 8192, 3)) == pytest.approx(25.38, abs=0.01)
    assert frdr.native_scale((4096, 2732, 3)) == pytest.approx(25.38 / 2, abs=0.01)


def test_score_ignores_the_held_out_label_and_changes_only_coarse_sieves():
    rng = np.random.default_rng(4)
    xs, C = soils(rng, 8, 20), random_curves(rng, 8)
    errors, pred = frdr.score(xs, frdr_labels(C), Config(), [2.0, 6.3])
    t = {k: g[SIEVE_COLUMNS].to_numpy(float) for k, g in pred.groupby("method")}
    assert set(errors) == {"mean_curve", "pure_b"} | {f"{b}_dc{d}" for b in ("pathB", "hardB", "meanB", "oracleB")
                                                      for d in ("2", "6.3")}
    np.testing.assert_allclose(t["pathB_dc2"][:, :7], t["pure_b"][:, :7])       # up to 2 mm: Path B in all three
    np.testing.assert_allclose(t["pathB_dc6.3"][:, :8], t["pure_b"][:, :8])     # up to 6.3 mm
    assert (t["pure_b"][:, :4] == 0).all() and np.abs(t["pathB_dc2"] - t["pathB_dc6.3"])[:, 7:10].max() > 0.1

    C2 = C.copy()
    C2[0] = np.linspace(0, 100, 11) ** 2 / 100              # another label for soil 0 only
    _, pred2 = frdr.score(xs, frdr_labels(C2), Config(), [2.0, 6.3])
    for k in ("pure_b", "pathB_dc2", "pathB_dc6.3"):
        same = pred2[(pred2["method"] == k) & (pred2[ID_COLUMN] == "S0")][SIEVE_COLUMNS].to_numpy(float)
        np.testing.assert_allclose(same[0], t[k][0], atol=1e-9)


def test_selected_soils_have_full_labels():
    csv = config._resolve("data/frdr/psd_mass_path_80_to_0_08mm_no_ballast.csv")
    if not csv.exists():
        pytest.skip("FRDR labels not found")
    soils_csv = pd.read_csv(config._resolve("configs/frdr_selected_soils.csv"), dtype={ID_COLUMN: str})
    labels = frdr.load_labels(csv, soils_csv[ID_COLUMN].tolist())
    assert len(labels) == 40
    np.testing.assert_allclose(labels["2"], soils_csv["p_2mm_pct"], atol=1e-3)
    np.testing.assert_allclose(labels["6.3"], soils_csv["p_6_3mm_pct"], atol=1e-3)
