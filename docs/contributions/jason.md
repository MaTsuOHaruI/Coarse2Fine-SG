# Contribution log: Jason Supala (Lane A, SAM and stitch; evaluation code)

Date, what was done, and the commit, results.csv row or document it is recorded in.
Some commits were written with Claude Code (AI-assisted coding, analysis and writing), reviewed and approved by Jason.

| Date | What | Commit / results.csv row / document |
|---|---|---|
| Nov 10 | Project proposal (with the team): method, evaluation plan, literature review | `docs/ComputerVisionProposal_r1.pdf` |
| Nov 12–13 | Review of the soilgsd MVP (metric, loader and stitch gates; found the coarse-pooling bug F2 and the DINOv2 import bug F1); merge of the evaluation code into soilgsd: config, paths, seeds, metric forms, baselines, submission checks, LOSO / submission / cache scripts, unit and Kaggle-data tests | PR #1 (`2b92dfb`) |
| Nov 26–27 | SAM ViT-B on all 162 photos on Colab (resumable mask cache); mask overlays (`show_masks.py`); coarse-curve check against the lab (`plot_coarse.py`); SAM LOSO and the kappa sweep | `bd7dc55`, `0835217`; rows `20261127_*_loso_sam/*` |
| Nov 27 | Synthetic resolution simulation with stitch-base controls (adaptive vs fixed d_c) | `cfda609`; rows `20261127_160450_resolution_sim/*` |
| Nov 28 | FRDR soil selection for the resolution simulation (40 soils, 160 dry photos); logged the first leaderboard scores | `90a4bc2`, `5ddf763` |
| Nov 30 | Ceiling analysis (where the error sits; coarse share P(6.3) is the lever); coarse-share candidates B1 / B2 with nested LOSO and paired bootstrap (no-go); private-score logging | `98202dc`; rows `20261130_012958_coarse_share/*` |
| Dec 1–2 | Progress report (CVPR, 3 pages) | `8fa614d`, `abcd436` |
| Dec 20 | A2 overlays of the failure soils (H037, H038, H637, G190); final-report overlay figure; check of the Nov 28 upload (regenerated at 48f1868); ceiling script rewritten into `scripts/ceiling_analysis.py` (corrects the shape-only oracle: 41.89, not 37.62); generated report numbers (`scripts/report_numbers.py`); final-report skeleton and the Introduction, Related Work, Path A / C Method, Results, Discussion text | rows `20261220_*`; `docs/final_report/` (uncommitted at time of writing) |

## External code and data used in Path A / C

- Segment Anything (code and ViT-B weights): https://github.com/facebookresearch/segment-anything
- Kaggle competition data: https://www.kaggle.com/competitions/soil-grain-size-from-photos
- FRDR Photogranulometry (soil selection only): https://doi.org/10.20383/103.01316
- OpenCV, NumPy, pandas, SciPy, matplotlib
