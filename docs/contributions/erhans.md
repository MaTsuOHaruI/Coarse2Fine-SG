# Contribution log: Erhans Arya Kencana (Lane D, Evaluation and Data)

Date, what was done, and the commit, results.csv row or document it is recorded in. Evaluation code was developed with AI-assisted coding.

| Date | What | Commit / results.csv row / document |
|---|---|---|
| Nov 29 | Uploaded the team's FRDR subset (40 soils, 160 dry photos, selected with `scripts/select_frdr_soils.py`) to our shared Google Drive, making the soil samples and photographs accessible to all team members for further experiments. | Shared Google Drive (FRDR dataset) |
| Nov 30 | Reproduced the two reference baselines on a second machine from the team repository: constant curve 102.02, mean curve 89.89 in leave-one-soil-out. | `scripts/eval_baselines.py`; progress report, baselines section and figure |
| Dec 22 | Implemented nested LOSO and paired bootstrap 95% confidence interval estimation for the main prediction pipelines (pure_b and SAM hybrid). | `8490a12`, `20261222_003719_erhans_final_eval/nested_pure_b`, `20261222_003719_erhans_final_eval/nested_hybrid` |
| Dec 22 | Evaluated the SAM-only baseline using Path A's measured coarse distribution above 6.3 mm and the training-fold mean curve below. | `20261222_003719_erhans_final_eval/sam_only` |
| Dec 22 | Analyzed per-sieve absolute errors across all 24 soils, including the gravelly (14 soils) and fine (10 soils) subsets. | `20261222_003719_erhans_final_eval/per_sieve.csv` |
| Dec 22 | Generated representative predicted versus ground-truth curves for the best, median and worst-performing soils based on EMD. | `20261222_003719_erhans_final_eval/representative_soils.csv`, `curves.csv` |
| Dec 22 | Recorded 38 experimental results and their provenance in results.csv, including confidence intervals, per-sieve errors and representative soil selection. | `ad41ff6`, PR #8, merge commit `2189c7e` |

## Statement of Individual Contribution

I contributed to dataset management by uploading our FRDR subset (40 soils, selected by script) to the team's shared Google Drive.
I reproduced the constant and mean-curve baselines on a second machine for the progress report.
With AI-assisted coding, I implemented nested leave-one-soil-out cross-validation and paired bootstrap confidence interval estimation for the main prediction pipelines.
I evaluated the SAM-only baseline and analyzed per-sieve prediction errors across gravelly and fine soils.
I also generated representative prediction curves for the best, median and worst-performing soils and recorded the experimental results and their provenance.

## External Code and Data Used in Evaluation

- Kaggle competition data, "Predicting Soil Grain Size Distributions from Images": https://www.kaggle.com/competitions/soil-grain-size-from-photos
- FRDR Photogranulometry dataset: https://doi.org/10.20383/103.01316
- NumPy (numerical computation and paired bootstrap): https://numpy.org
- pandas (experimental result processing): https://pandas.pydata.org
- scikit-learn (PCA, Ridge and StandardScaler): https://scikit-learn.org
- Matplotlib (prediction curves and error visualization): https://matplotlib.org
- Segment Anything (cached Path A measurements): https://github.com/facebookresearch/segment-anything
