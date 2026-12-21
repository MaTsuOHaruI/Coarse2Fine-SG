# Contribution log: Erhans Arya Kencana (Lane D, Evaluation and Data)

| Date | What | Commit / results.csv row / document |
|---|---|---|
| Dec 22 | Implemented nested LOSO and paired bootstrap confidence intervals for the main prediction pipelines, with AI-assisted coding. | `<commit>`, `<run_folder>` |
| Dec 22 | Evaluated the SAM-only baseline using the training-fold mean curve and measured coarse distribution. | `<run_folder>/sam_only` |
| Dec 22 | Analyzed per-sieve prediction errors across gravelly and fine soils and generated representative predicted versus true curves. | `<run_folder>/per_sieve.csv`, `<run_folder>/representative_soils.csv` |

## Statement of Individual Contribution

I implemented nested leave-one-soil-out cross-validation and paired bootstrap confidence interval estimation for the main prediction pipelines. I evaluated the SAM-only baseline and analyzed prediction errors across different sieve sizes and soil groups. I generated representative prediction curves for the best, median and worst-performing soils.