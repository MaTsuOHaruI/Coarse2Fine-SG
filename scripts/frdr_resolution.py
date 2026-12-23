"""Does the stitch at 2 mm beat the stitch at 6.3 mm on real photos with real labels? (FRDR soils)

Kaggle training photos (4.6 px/mm) only reach a crossover d_c of 6.3 mm; the test photos (13.9 px/mm and
up) reach 2 mm. scripts/resolution_sim.py compared the two on synthetic trays. This script repeats it on
the 40 FRDR soils (160 dry photos, one per tray) chosen from the labels on Nov 28, shrunk to 13.9 px/mm,
with SAM. The scale 4.6 px/mm only reaches 6.3 mm, so it shows the training condition, not a comparison.

DECISION RULE, fixed on 2026-12-22 before any FRDR photo was segmented:
  Primary: at 13.9 px/mm, per soil, EMD with the stitch at 2 mm minus EMD with the stitch at 6.3 mm.
  Path B is refitted leave-one-soil-out on the FRDR soils; adaptive weight w, kappa and every other
  setting from the config. 95 % interval: paired percentile bootstrap over soils, 10,000 resamples.
    whole interval below 0  -> d_c = 2 mm is supported
    whole interval above 0  -> d_c = 2 mm is harmful
    otherwise               -> inconclusive
  The result is reported whatever it is. If SAM at 13.9 px/mm would take more than 8 hours (from a
  2-photo timing), the first 2 photos per soil in the selection list are used instead of 4
  (--photos-per-soil 2). That choice depends on time only and is made before any score is computed.

Controls, same difference on other stitch bases (as in resolution_sim.py):
  meanB     the training-fold mean curve instead of Path B
  oracleB   uses the held-out label up to 2 mm (true coarse share), training-fold mean shape above it
  hardB     Path B with w = 1 (secondary)

Labels: the 16 BNQ sieves are mapped to our sieves by monotone PCHIP in log10(mm). They stop at 0.08 mm,
so our sieves below 0.2 mm have no label. Those four values are set to 0 in labels AND predictions:
they add exactly 0 to the EMD, so soilgsd.metrics.emd then scores the sieves from 0.2 mm up only. Path B
is fitted on the seven labelled sieves alone.

Limits: scores are not comparable with Kaggle EMDs (fewer sieves, other soils); lab rig with a white
tray, not a phone; ballast is excluded from the labels.

Usage:  uv run python scripts/frdr_resolution.py --stage extract [--scales 13.9] [--limit 2]   (GPU, resumable)
        uv run python scripts/frdr_resolution.py --stage score   [--scales 13.9]
Cache:  cache/frdr/rho<scale>/<segmenter>_cr<crop>/<photo>.npz        SAM masks
        cache/frdr/rho<scale>/<segmenter>_cr<crop>/<photo>.feats.npz  Path B image features, size, px/mm
Writes: runs/<stamp>_frdr_resolution/{per_soil,summary,comparisons,predictions}.csv, results_rows.csv
"""
import datetime
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from dino_ablation import commit_and_dirty, compare, dirty_note   # sibling scripts (scripts/ is on sys.path)
from erhans_final_eval import FIELDS
from resolution_sim import coarse_errors_pp, downsample, loso_fixed_base
from select_frdr_soils import load_frdr, passing_at, sieve_columns
from soilgsd import config
from soilgsd.baselines import mean_curve
from soilgsd.config import Config, ID_COLUMN, SIEVE_COLUMNS, SIEVES
from soilgsd.crossover import adaptive_crossover
from soilgsd.cv import leave_one_soil_out
from soilgsd.features import SimpleEmbedder, center_crop, image_feats, resample_to
from soilgsd.metrics import clean_curve
from soilgsd.path_a import CoarseResult, measure
from soilgsd.path_b import PathB
from soilgsd.path_c import blend
from soilgsd.pipeline import Extracted, _CachedRegions, _load, make_tools
from soilgsd.segment import load_regions, save_regions

NATIVE_PX_PER_MM = 1000 / 39.4      # 39.4 um per pixel at 8192 px width (dataset paper, arXiv 2506.17469)
NATIVE_LONG_SIDE_PX = 8192
FIRST_SCORED = SIEVE_COLUMNS.index("0.2")                   # sieves before this one have no label
DC_LOW_MM, DC_HIGH_MM = 2.0, 6.3
PRIMARY_SCALE = 13.9
OUTCOME = {"better": "supported", "worse": "harmful", "inconclusive": "inconclusive"}


# ---- labels and photo list ----

def map_label(sizes_mm, passing_pct) -> np.ndarray:
    """One FRDR label on our sieves. Out: (11,) % passing, 0 below 0.2 mm (unlabelled, never scored)."""
    curve = np.zeros(len(SIEVES))
    for i in range(FIRST_SCORED, len(SIEVES) - 1):
        curve[i] = passing_at(sizes_mm, passing_pct, SIEVES[i])
    if np.isnan(curve).any():
        raise ValueError(f"label does not cover sieves {SIEVES[np.isnan(curve)]} mm")
    return clean_curve(curve)                               # sets 200 mm to 100 (largest FRDR sieve: 80 mm)


def load_labels(csv_path, soil_ids) -> pd.DataFrame:
    """Labels of the selected soils, in that order: sample_id + the eleven sieve columns."""
    raw, _ = load_frdr(csv_path, "dry")
    cols, sizes_mm = sieve_columns(raw, ID_COLUMN)
    raw = raw.set_index(ID_COLUMN)
    curves = [map_label(sizes_mm, raw.loc[s, cols].to_numpy(float)) for s in soil_ids]
    out = pd.DataFrame(curves, columns=SIEVE_COLUMNS)
    out.insert(0, ID_COLUMN, list(soil_ids))
    return out


def photo_plan(photos_csv, photo_root, per_soil: int) -> pd.DataFrame:
    """The first per_soil photos of each selected soil, ordered photo 1 of every soil, then photo 2, ...
    so an interrupted run is balanced over soils. Columns: sample_id, stem, order, path (None if missing)."""
    table = pd.read_csv(photos_csv, dtype=str)
    table["stem"] = table["image_path"].str.replace("\\", "/").str.split("/").str[-1].str.rsplit(".", n=1).str[0]
    if table["stem"].duplicated().any():
        raise ValueError("duplicate photo names in the selection")
    table["order"] = table.groupby(ID_COLUMN).cumcount()
    table = table[table["order"] < per_soil].sort_values("order", kind="stable").reset_index(drop=True)
    found = {p.stem: p for p in sorted(photo_root.rglob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    table["path"] = [found.get(s) for s in table["stem"]]
    return table[[ID_COLUMN, "stem", "order", "path"]]


# ---- per photo: masks and features, cached ----

def native_scale(shape) -> float:
    """px/mm of a photo as delivered, in proportion to its long side."""
    return NATIVE_PX_PER_MM * max(shape[:2]) / NATIVE_LONG_SIDE_PX


def process_photo(path, scale, segmenter, cfg, mask_path, feats_path):
    """Shrink one photo to `scale` px/mm, centre-crop, segment, compute Path B image features; save both."""
    native = _load(path)
    img, rho = downsample(native, native_scale(native.shape), scale)
    img = center_crop(img, cfg.tray_crop_frac)
    if not mask_path.exists():
        save_regions(mask_path, segmenter.segment(img))
    feats = image_feats(resample_to(img, rho, cfg.target_rho), SimpleEmbedder())
    tmp = feats_path.with_name(feats_path.name + ".tmp.npz")
    np.savez(tmp, feats=feats, size=img.shape[:2], rho=rho)
    tmp.replace(feats_path)


def cache_paths(ycfg, cfg, scale, segmenter_name, stem):
    folder = config.cache_dir(ycfg) / "frdr" / f"rho{scale:g}" / f"{segmenter_name}_cr{cfg.tray_crop_frac}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{stem}.npz", folder / f"{stem}.feats.npz"


def extract_all(plan, scale, segmenter, cfg, ycfg):
    """Run process_photo on every photo of the plan that is present and not cached yet."""
    missing = plan["path"].isna()
    if missing.any():
        print(f"WARNING: {missing.sum()} of {len(plan)} photos are not on disk: {plan['stem'][missing].tolist()[:5]} ...")
    seconds = []
    for i, r in enumerate(plan[~missing].itertuples(), 1):
        mask_path, feats_path = cache_paths(ycfg, cfg, scale, segmenter.name, r.stem)
        if mask_path.exists() and feats_path.exists():
            continue
        t0 = time.time()
        process_photo(r.path, scale, segmenter, cfg, mask_path, feats_path)
        seconds.append(time.time() - t0)
        print(f"[{i}/{len(plan)}] rho {scale:g} {r.stem}: {seconds[-1]:.0f} s "
              f"(mean {np.mean(seconds):.0f} s)", flush=True)


# ---- per soil: pooled measurement, then leave-one-soil-out ----

def load_soil(sample_id, stems, scale, segmenter_name, cfg, ycfg) -> Extracted:
    """Pool the cached photos of one soil, exactly as pipeline.extract does. Missing cache is an error."""
    coarse, feats, dcs = CoarseResult(), [], []
    for stem in stems:
        mask_path, feats_path = cache_paths(ycfg, cfg, scale, segmenter_name, stem)
        z = np.load(feats_path)
        rho = float(z["rho"])
        blank = np.broadcast_to(np.uint8(0), (*z["size"], 3))   # measure() only needs the photo's size
        coarse = coarse.merge(measure(blank, rho, _CachedRegions(load_regions(mask_path)), cfg))
        feats.append(z["feats"])
        dcs.append(adaptive_crossover(rho, cfg.tau_px))
    return Extracted(sample_id, coarse, max(dcs), np.r_[np.mean(feats, 0), coarse.stats(cfg.feat_min_mm)])


def path_b_base(train_feats, train_curves, feats, cfg) -> np.ndarray:
    """Path B fitted on the labelled sieves of the training soils. Out: (11,) %, 0 below 0.2 mm."""
    head = PathB(cfg.n_pca, cfg.ridge_alpha).fit(train_feats, train_curves[:, FIRST_SCORED:])
    return np.r_[np.zeros(FIRST_SCORED), head.predict(feats)]


def score(xs, labels, cfg, crossovers_mm):
    """LOSO of every method. xs: Extracted per soil, same order as labels.
    Out: ({method: per-soil EMD array}, table of the Path B based predictions)."""
    by_id = {x.sample_id: x for x in xs}
    if labels[ID_COLUMN].tolist() != [x.sample_id for x in xs]:
        raise ValueError("labels and soils are not in the same order")
    curves = labels[SIEVE_COLUMNS].to_numpy(float)

    def path_b(mode, dc_mm):
        def fit_predict(train, held):
            train_feats = np.stack([by_id[s].feats for s in train[ID_COLUMN]])
            base = path_b_base(train_feats, train[SIEVE_COLUMNS].to_numpy(float), by_id[held].feats, cfg)
            return blend(base, by_id[held].coarse, dc_mm, replace(cfg, blend_mode=mode))
        return fit_predict

    tables = {"pure_b": leave_one_soil_out(labels, path_b("pure_b", DC_HIGH_MM))}
    errors = {"mean_curve": leave_one_soil_out(
        labels, lambda train, held: mean_curve(train[SIEVE_COLUMNS].to_numpy(float)))["emd"].to_numpy()}
    for dc in crossovers_mm:
        tables[f"pathB_dc{dc:g}"] = leave_one_soil_out(labels, path_b("adaptive", dc))
        tables[f"hardB_dc{dc:g}"] = leave_one_soil_out(labels, path_b("hard", dc))
        for base in ("meanB", "oracleB"):
            errors[f"{base}_dc{dc:g}"] = np.array(loso_fixed_base(xs, curves, cfg, base, dc))
    errors.update({k: t["emd"].to_numpy() for k, t in tables.items()})
    predictions = pd.concat([t.assign(method=k) for k, t in tables.items()] + [labels.assign(method="label")])
    return errors, predictions


def soil_facts(x, curve, cfg) -> dict:
    """Path A next to the label: coarse mass, grains and weight per crossover, coarse-curve error."""
    i2, i6 = SIEVE_COLUMNS.index("2"), SIEVE_COLUMNS.index("6.3")
    row = {"true_pct_above_2": 100 - curve[i2], "true_pct_2_to_6.3": curve[i6] - curve[i2], "dc_adaptive_mm": x.dc}
    for dc in (DC_LOW_MM, DC_HIGH_MM):
        if dc < x.dc:
            continue
        n_eff = x.coarse.above(dc).n_eff
        row.update({f"n_grains_dc{dc:g}": x.coarse.above(dc).mass.size, f"n_eff_dc{dc:g}": n_eff,
                    f"w_dc{dc:g}": n_eff / (n_eff + cfg.kappa)})
        if curve[SIEVE_COLUMNS.index(f"{dc:g}")] < 100:
            row.update({f"path_a_err_s{s:g}_dc{dc:g}_pp": e
                        for s, e in coarse_errors_pp(x.coarse, curve, dc, 200.0).items()})
    return row


def main():
    parser = config.base_parser(__doc__)
    parser.add_argument("--stage", choices=["extract", "score"], required=True)
    parser.add_argument("--scales", type=float, nargs="+", default=[PRIMARY_SCALE])
    parser.add_argument("--photos-per-soil", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--segmenter", default="sam", choices=["sam", "classical"])
    parser.add_argument("--photo-root", default="data/frdr")
    parser.add_argument("--frdr-csv", default="data/frdr/psd_mass_path_80_to_0_08mm_no_ballast.csv")
    parser.add_argument("--photos-csv", default="configs/frdr_selected_photos.csv")
    args = parser.parse_args()
    args.dino, args.sam_ckpt = False, None                  # make_tools reads these two flags
    ycfg = config.load_config(args.config)
    cfg = Config.from_yaml(ycfg)
    config.set_seed(ycfg["seed"])
    plan = photo_plan(config._resolve(args.photos_csv), config._resolve(args.photo_root), args.photos_per_soil)

    if args.stage == "extract":
        segmenter, _ = make_tools(ycfg, args)
        for scale in args.scales:
            extract_all(plan.head(args.limit) if args.limit else plan, scale, segmenter, cfg, ycfg)
        return

    pre = ycfg["preprocess"]
    seg_name = (f"sam_{ycfg['sam']['model_type']}_t{pre['tile_px']}_o{pre['tile_overlap_px']}"
                if args.segmenter == "sam" else make_tools(ycfg, args)[0].name)
    stems = plan.groupby(ID_COLUMN)["stem"].apply(list)
    labels = load_labels(config._resolve(args.frdr_csv), stems.index.tolist())
    curves = labels[SIEVE_COLUMNS].to_numpy(float)
    run_dir = config.new_run_dir(ycfg, "frdr_resolution")
    commit, dirty = commit_and_dirty()

    summary, comparisons, facts, predictions, rows = [], [], [], [], []
    for scale in args.scales:
        xs = [load_soil(s, stems[s], scale, seg_name, cfg, ycfg) for s in stems.index]
        reached = max(x.dc for x in xs)
        crossovers = [dc for dc in (DC_LOW_MM, DC_HIGH_MM) if dc >= reached]
        errors, pred = score(xs, labels, cfg, crossovers)
        predictions.append(pred.assign(scale=scale))
        for j, x in enumerate(xs):
            facts.append({ID_COLUMN: x.sample_id, "scale": scale, **soil_facts(x, curves[j], cfg),
                          **{f"emd_{k}": e[j] for k, e in errors.items()}})
        summary += [{"scale": scale, "method": k, "emd_from_0.2mm": e.mean()} for k, e in errors.items()]
        pairs = [("pathB_dc6.3", "pure_b", "secondary")]
        if len(crossovers) == 2:
            pairs = [(f"{b}_dc2", f"{b}_dc6.3", role) for b, role in
                     (("pathB", "primary" if scale == PRIMARY_SCALE else "secondary"), ("meanB", "control"),
                      ("oracleB", "control"), ("hardB", "secondary"))] + pairs + [("pathB_dc2", "pure_b", "secondary")]
        conf = (f"FRDR soils={len(xs)} photos_per_soil={args.photos_per_soil} scale={scale:g}px/mm "
                f"native={NATIVE_PX_PER_MM:.2f}px/mm segmenter={seg_name} embedder=thumb4 config={cfg} "
                "(max_side not applied) metric=left, sieves from 0.2 mm script=scripts/frdr_resolution.py")
        for a, b, role in pairs:
            c = compare(errors[a], errors[b], ycfg["seed"])
            comparisons.append({"scale": scale, "comparison": f"{a} minus {b}", "role": role, **c})
            rows.append([f"{run_dir.name}/rho{scale:g}_{a}_minus_{b}", datetime.date.today().isoformat(), conf, commit,
                         f"{errors[a].mean():.3f}", "",
                         f"FRDR real photos, {role}; EMD over sieves from 0.2 mm, NOT comparable with Kaggle; "
                         f"{a} {errors[a].mean():.3f} vs {b} {errors[b].mean():.3f}; difference {c['difference']:+.3f}, "
                         f"95% paired bootstrap [{c['ci_low']:.3f}, {c['ci_high']:.3f}] (10000 draws, seed={ycfg['seed']}); "
                         f"{c['n_better']} better / {c['n_worse']} worse of {c['n_soils']}"
                         + (f"; rule: 2 mm {OUTCOME[c['verdict']]}" if role == "primary" else "") + dirty_note(dirty)])

    pd.DataFrame(facts).to_csv(run_dir / "per_soil.csv", index=False)
    pd.concat(predictions).to_csv(run_dir / "predictions.csv", index=False)
    summary, comparisons = pd.DataFrame(summary), pd.DataFrame(comparisons)
    summary.to_csv(run_dir / "summary.csv", index=False)
    comparisons.to_csv(run_dir / "comparisons.csv", index=False)
    pd.DataFrame(rows, columns=FIELDS).to_csv(run_dir / "results_rows.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(comparisons.round(3).to_string(index=False))
    print(f"written to {run_dir}")


if __name__ == "__main__":
    main()
