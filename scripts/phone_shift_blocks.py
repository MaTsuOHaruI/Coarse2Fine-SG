"""Phone shift of the Path B image features, block by block: thumbnail (48), texture (10), colour (6).

Label-free. Two checks on the per-photo features exactly as pipeline.extract computes them
(centre crop, 4.6 px/mm; read from the feature cache when present):
  1. same soil, two phones: |mean(Motorola Edge) - mean(Samsung A52)| per feature, in units of the
     between-soil SD of the soil-mean features, averaged over the 19 soils shot with both phones.
     A value near 0 means the feature describes the soil, above 1 that the phone moves it more than
     the soils differ.
  2. test vs train: each test photo's features as z-scores against the training photos (mean |z| per
     block), and the share of test feature values outside the training range, per test phone.

Usage:  uv run python scripts/phone_shift_blocks.py
Writes: runs/<stamp>_phone_shift_blocks/{per_feature.csv, summary.csv, summary.txt}
"""
import numpy as np
import pandas as pd

from leave_cluster_out import photo_table_feats          # sibling script
from soilgsd import config
from soilgsd.pipeline import add_tool_args, make_tools

BLOCKS = {"thumbnail": range(0, 48), "texture": range(48, 58), "colour": range(58, 64)}


def main():
    a = add_tool_args(config.base_parser(__doc__)).parse_args()
    ycfg = config.load_config(a.config)
    cfg_cache = config.cache_dir(ycfg)
    from soilgsd.config import Config
    cfg = Config.from_yaml(ycfg)
    _, emb = make_tools(ycfg, a)
    root = config.kaggle_dir(ycfg)
    tr = photo_table_feats(root, "train", cfg, emb, cfg_cache)
    te = photo_table_feats(root, "test", cfg, emb, cfg_cache)
    fc = [c for c in tr.columns if c[0] == "f" and c[1:].isdigit()]

    soil_sd = tr.groupby("sample_id")[fc].mean().std()
    ph = tr.groupby(["sample_id", "phone"])[fc].mean()
    both = [s for s in tr.sample_id.unique() if (s, "Motorola Edge") in ph.index and (s, "Samsung A52") in ph.index]
    gap = pd.DataFrame([(ph.loc[(s, "Motorola Edge")] - ph.loc[(s, "Samsung A52")]) / soil_sd for s in both], index=both).abs()

    mu, sd = tr[fc].mean(), tr[fc].std()
    lo, hi = tr[fc].min(), tr[fc].max()
    z = ((te[fc] - mu) / sd).abs()
    out = (te[fc] < lo) | (te[fc] > hi)

    per_feature = pd.DataFrame({"block": [b for b, r in BLOCKS.items() for _ in r],
                                "moto_minus_samsung_sd": gap.mean().to_numpy()}, index=fc)
    for p in sorted(te.phone.unique()):
        per_feature[f"test_abs_z_{p}"] = z[te.phone == p].mean().to_numpy()
        per_feature[f"test_out_of_range_{p}"] = out[te.phone == p].mean().to_numpy()

    rows = []
    for b, r in BLOCKS.items():
        cols = [fc[i] for i in r]
        row = {"block": b, "n_features": len(cols), "same_soil_phone_gap_sd": gap[cols].to_numpy().mean(),
               "train_abs_z_motorola": ((tr[tr.phone == "Motorola Edge"][cols] - mu[cols]) / sd[cols]).abs().to_numpy().mean(),
               "train_abs_z_samsung": ((tr[tr.phone == "Samsung A52"][cols] - mu[cols]) / sd[cols]).abs().to_numpy().mean()}
        for p in sorted(te.phone.unique()):
            row[f"test_abs_z_{p}"] = z[te.phone == p][cols].to_numpy().mean()
            row[f"test_out_of_range_{p}"] = out[te.phone == p][cols].to_numpy().mean()
        rows.append(row)
    S = pd.DataFrame(rows).set_index("block")

    run_dir = config.new_run_dir(ycfg, "phone_shift_blocks")
    per_feature.to_csv(run_dir / "per_feature.csv")
    S.to_csv(run_dir / "summary.csv")
    lines = [f"train photos {len(tr)} ({len(both)} soils shot with both phones), test photos {len(te)}; embedder {emb.name}",
             "same_soil_phone_gap_sd: |Motorola - Samsung| of one soil in between-soil SDs (0 = describes the soil)",
             "abs_z: mean |z| against all training photos; out_of_range: share of values outside the training min-max",
             S.round(3).to_string()]
    lab = per_feature[per_feature.block == "colour"].copy()
    lab.index = ["L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std"]
    lines += ["\ncolour features one by one:", lab.drop(columns="block").round(2).to_string()]
    text = "\n".join(lines)
    print(text)
    (run_dir / "summary.txt").write_text(text + "\n")
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
