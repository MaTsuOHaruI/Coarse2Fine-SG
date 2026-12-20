# Contribution log: Haruki Matsuo (Lane B, Path B)

Date, what was done, and the commit, results.csv row or document it is recorded in.
Commits authored "Claude" were made from Haruki's Claude Code session (AI-assisted coding, analysis and writing), reviewed and approved by Haruki.

| Date | What | Commit / results.csv row / document |
|---|---|---|
| Nov 10 | Project proposal (r1): problem, three-path method (SAM coarse + learned fine + evidence-weighted stitch), evaluation plan | `b70c723`, `docs/ComputerVisionProposal_r1.pdf` |
| Nov 10 | soilgsd MVP: metric, data loader, adaptive crossover, Path A grain measurement, Path B PCA-composition ridge head, Path C stitch, synthetic soils | `28b9183` |
| Nov 13 | Reviewed and merged the integration of the evaluation code into soilgsd (PR #1) | `2b92dfb` |
| Nov 12–27 | Path B experiments (run locally, pushed later as the files below): feature-block ablation (texture is the only block that matters), ridge alpha / PCA rank / EPS sweeps, train-vs-test feature shift check, discovery that the test soils are each shot by one phone, the single_phone CV protocol, ens_phone (EMD-loss head + kNN median), nested head selection | Path B report shared with the team on Nov 28; `soilgsd/path_b_ext.py` in `48f1868` |
| Nov 28 | Reviewed and merged the Lane A SAM work (PR #2) | `8b09684` |
| Nov 28 | Path B report to the team; ens_phone with the soil-region crop (v1) pushed; Kaggle uploads of the SAM hybrid (46.44 public / 72.67 private) and a Path B ridge file (46.62 / 75.60) | `48f1868`; rows `20261127_020959_loso_sam/adaptive`, `kaggle_20261128/pure_b_upload` |
| Nov 28–29 | Review fixes to the soil crop (v2, then v3: tray inner wall, pale soils, centre fallback); `feature_crop` config option (default centre); crop check script and unit tests; verification script; PR #4 merged | `b173fc9`, `88a9fa0`, `0808dfa`; rows `20261129_pathb_single_phone/*` (`dc8080a`) |
| Nov 29 | Crop checked on all 35 iPhone test photos; centre-crop and soil-crop submissions compared; submission script `--crop centre|soil` | `0808dfa` |
| Nov 30 | Kaggle checks from main@36c098b (mean curve 102.37, pure_b 45.32, ens_phone 80.75); triangle-inequality bound on the public split; ens_phone failure traced to its kNN half copying the training gravel cluster | rows `kaggle_20261130b/*` |
| Dec 7 | Leave-cluster-out CV, coarse-stats ablation (pure_b and hybrid), phone shift of the thumbnail / texture / colour features; SAM rerun on Colab | `7865fa0`, PR #6 |
| Dec 16 | Final presentation slides (12 slides, Canva), numbers checked against results.csv | Canva design "Soil Grain-Size from Smartphone Photos" |
| Dec 20 | results.csv rows for the Dec 7 checks; the Nov 28 upload downloaded from Kaggle and its row corrected (a Path B ridge file, most likely pure_b with SAM coarse statistics); report text for Path B, ens_phone, the soil crop and the ens_phone failure | `50dc5a6`; rows `20261207_195141_leave_cluster_out/*`, `20261220_054631_phone_shift_blocks/*`; `docs/final_report/haruki_pathb.tex` |

## External code and data used in Path B

- Kaggle competition data, "Predicting Soil Grain Size Distributions from Images": https://www.kaggle.com/competitions/soil-grain-size-from-photos
- scikit-learn (PCA, Ridge, StandardScaler): https://scikit-learn.org
- SciPy (L-BFGS-B for the EMD-loss head): https://scipy.org
- OpenCV (resampling, colour conversion, filters): https://opencv.org
- NumPy and pandas: https://numpy.org, https://pandas.pydata.org
- Segment Anything (Path A masks used by the hybrid): https://github.com/facebookresearch/segment-anything
