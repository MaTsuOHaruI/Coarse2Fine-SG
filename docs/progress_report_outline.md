# Progress report: outline and handoff (due Wed Dec 2, TronClass, 15 pts)

Format: CVPR template, **3 pages** (references extra). Course requirement: it **must show baseline code running on the target data**. Numbers come from `results/results.csv` only; none are typed in by hand. Draft Mon Nov 30 to Tue Dec 1, compile Tue Dec 1, upload Wed Dec 2.

## Headline story (one paragraph, opens the report)

Path B (a ridge head on image texture and colour) does most of the work. It cuts cross-validated EMD from 89.9 (mean curve) to 42.8, and the final Kaggle entry scores **60.95 private**. Path A (SAM) adds 0.4 in CV. The ceiling analysis shows why: the stitch can only reshape the coarse tail, while most of the error is the coarse share P(6.3), which the stitch never changes. The main lesson is that **CV did not predict the test set**:
- The model with the best CV (ens_phone, 36.2) scored 80.8 public.
- Every model lost 18 to 31 EMD on the private split, while the mean curve did better there than in CV.
- We traced this to cluster collapse on gravels and a phone/resolution shift. Both lead to concrete changes for the remaining three weeks.

## Page budget and sections

| # | Section | Space | Owner (suggested) | Source |
|---|---|---|---|---|
| 1 | Summary of work so far, by lane | 0.3 page | Jason | SCHEDULE.md updates Nov 12 to Nov 30 |
| 2 | Baselines running on the target data | 0.4 page | Erhans (lane D) | `scripts/eval_baselines.py`, results table |
| 3 | Results: CV and Kaggle (main table) | 0.6 page | Jason | `docs/results_table.tex` |
| 4 | Failure analysis: CV vs. leaderboard | 0.6 page | Haruki + Jason | PROJECT.md 4.9, 4.11; leaderboard check |
| 5 | Qualitative: masks and curves | 0.4 page (1 figure) | Jason | `scripts/show_masks.py`, `scripts/plot_coarse.py` |
| 6 | Changes since the proposal | 0.3 page | Jason | PROJECT.md 4.8 to 4.11, SCHEDULE scope cut |
| 7 | Response to the proposal feedback | 0.2 page | all | `docs/progress_report_feedback.tex` (exists, needs updating) |
| 8 | Plan for Dec 3 to Dec 23 | 0.2 page | all | SCHEDULE.md "Plan to the freeze" |

## Section contents

### 1. Summary of work so far
- One merged package `soilgsd/` (Nov 12), lanes assigned Nov 12: A Jason (SAM, stitch), B Haruki (Path B), D Erhans (evaluation, data).
- Done: mean-curve and constant baselines, Path B ridge, SAM masks for all 162 photos (Colab T4), the Eq. 5 stitch, LOSO harness, synthetic resolution simulation, FRDR soil selection (40 soils), ens_phone head and soil crop, ceiling analysis, coarse-share experiment, 6 Kaggle submissions.
- Not done: DINOv2, MLP head, pretraining, FRDR simulation run, tray detection, clod filter.

### 2. Baselines on the target data (the course requirement)
- Show the commands and their output: `uv run python scripts/eval_baselines.py` prints **102.0** (constant) and **89.9** (mean curve, LOSO). Both reproduce the proposal's numbers.
- One line on the metric: left-endpoint log-weighted EMD, confirmed on the data.
- The 102.02 / 89.89 rows of the main table, with the private scores (mean curve 83.61).
- Optional: a screenshot or code block of the run. This is the most direct proof that the code runs on the target data.

### 3. Results (main table)
- Paste `docs/results_table.tex` (needs `booktabs`, `multirow`, `amssymb` for `\checkmark`). It spans the full page width; if the 3-page limit is tight, cut it to the 7 core rows.
- Points to make:
  - Path B: 89.9 to 42.8 in CV, and 102.4 to 45.3 public / 83.6 to 61.0 private.
  - The hybrid gains 0.4 in CV; on the leaderboard it is no better than Path B alone.
  - Ceiling analysis (PROJECT.md 4.10, small table): pure_b 42.97 = 36.26 below 6.3 mm + 6.71 above. A perfect coarse shape gives 37.62; the true P(6.3) gives 31.29. So the lever is the coarse share, not the stitch.
  - Coarse-share follow-up (4.11): B1 is worse; B2 is 41.20 at its best grid point but 42.29 nested (95 % CI -3.52 to +2.75). It helps gravels and hurts fine soils. A negative result, reported as one.

### 4. Failure analysis: why CV did not predict the leaderboard
Keep each claim with its evidence tier: measured / bounded / hypothesis.
- **Measured:** ens_phone, CV 36.24 (single_phone) and 38.23 nested, scored 80.75 public and 67.12 private.
- **Measured (Haruki):** on the 3 iPhone 14 gravels ens_phone predicts 89.8 / 90.3 / 90.0 % passing at 20 mm. That is the median of the training gravel cluster. pure_b separates them (99.7 / 70.4 / 97.8). The kNN half copies its neighbours, and single_phone CV cannot see it because the training gravels look alike.
- **Measured (Haruki):** resampling the photos to 4.6 px/mm moves the features by at most 0.3 SD, and the predictions mostly by less than 6 EMD.
- **Bounded:** EMD is a metric, so the public split must contain at least one iPhone 14 gravel. 39 of 120 three-soil sets fit the three public scores, and every one of them does. Not proven which.
- **Measured, new (Nov 30):** private vs. CV.

  | | CV | Public | Private |
  |---|---|---|---|
  | mean curve | 89.89 | 102.37 | 83.61 |
  | pure_b (main) | 42.77 | 45.32 | 60.95 |
  | ens_phone | 36.24* | 80.75 | 67.12 |
  | hybrid SAM | 42.59 | 46.44 | 72.67 |
  | pure_b (Nov 28 upload) | n/a | 46.62 | 75.60 |

  (* single_phone protocol.)
  - The mean curve does **better** on private than in CV, but every model does 18 to 31 **worse**. The private soils are near-average in their curves, yet hard for image features.
  - The private split holds at least 5 of the 7 sandy iPhone 16 soils (the public split holds at least one iPhone 14 soil). This points to the phone/resolution shift on fine soils. *Hypothesis:* Haruki's 0.3 SD measurement says resampling alone is small, so the cause may be the phone itself (optics, processing). Leave this as an open question, not a claim.
  - The two pure_b files differ by 14.7 private (60.95 vs. 75.60). Same method, different code version. The cause is not yet found, and it must be found before the final report.
- **Lesson:** a CV that matches neither the test phone nor the test soil types cannot rank models. Planned fixes: leave-cluster-out CV, and a held-out-phone check.

### 5. Qualitative figure (one figure, two rows)
- Row 1: SAM mask overlays. One success (H367 or H368, 100 to 280 grains per photo up to 30 mm) and one miss (H038, 0 to 13 grains of 6.3 mm and up per photo). `scripts/show_masks.py`.
- Row 2: predicted vs. true curves on a log axis, H371 (hybrid 23.31, B2 13.30) and H038 (hybrid 134.03). Numbers are in PROJECT.md 4.11.
- Caption states which failure each panel shows.

### 6. Changes since the proposal, with reasons
- Hybrid runs at **fixed d_c = 6.3 mm** (the professor's feedback; only 6.3 is checkable on the training labels). **But on the test photos the pipeline used d_c = 2 mm** (Haruki confirmed: Eq. 2 gives 2 mm on all 10 test soils, w = 0.87 to 0.998, so it is effectively a hard stitch). State this as an unvalidated setting that shipped. Also: the iPhone 16 photos run at 14.0 px/mm after the max_side downscale, not 19.5.
- Added: ens_phone head and soil crop (Haruki); single_phone protocol; ceiling analysis; coarse-share experiment.
- Cut from scope, named as not done: DINOv2, MLP head, SandSnap and GRAI1 pretraining, Weibull baseline, PCA-head ablation, count/area/mass weighting ablation.
- Reframing: the title claim (resolution-adaptive crossover) is untested on real labels. Phone/resolution shift becomes a main result.

### 7. Response to the proposal feedback
- Update the tier table in `docs/progress_report_feedback.tex`:
  - T1: nested CV done for Path B heads, DINOv2 cut.
  - T2: done (SAM + stitch, CV 42.59).
  - T3: synthetic simulation only, FRDR pending.
- Keep the resolution-simulation protocol paragraph. Add the first synthetic numbers: oracle about 4.7 at every scale with d_c 6.3, mean-B 38.6 to 40.7. Say plainly that synthetic results do not switch on d_c = 2 mm.

### 8. Plan for Dec 3 to Dec 23
From SCHEDULE.md, plus what the private scores add:
1. Find why the two pure_b files differ by 14.7 private (Haruki, Jason; Dec 3).
2. Leave-cluster-out and held-out-phone CV (Erhans, Haruki).
3. A2 mask overlays of the misses; A3 clod filter; A1 coarse share with a safer estimator (Jason).
4. FRDR resolution simulation, then the go/no-go on d_c = 2 mm by Dec 9 (Jason, Erhans).
5. Ablations (with vs. without coarse stats; w in {0, 1, adaptive}; Path B alone vs. hybrid); baselines SAM-only and texture-only.
6. Freeze Dec 16; final report, slides and code Dec 23.

## Open items to settle before writing (blocking)
1. ~~Test-time d_c of the hybrid~~: answered by Haruki on Nov 30. It is 2 mm on all test soils (section 6).
2. **Haruki:** the code version of the Nov 28 pure_b upload (46.62 / 75.60). This is needed for the section 4 table.
3. **Everyone:** confirm the 3-page limit and whether the main table may be full width.
4. **Erhans:** rerun `eval_baselines.py` on a clean clone for section 2 (doubles as the clean-clone test still open from Nov 14).

## Files
- Main table: `docs/results_table.tex`.
- Feedback response draft: `docs/progress_report_feedback.tex`.
- Numbers: `results/results.csv` (private scores are in the notes column of the Kaggle rows).
- Per-soil CV: `runs/20261129_215249_loso_classical/`, `runs/20261127_020959_loso_sam/`, `runs/20261130_012958_coarse_share/`, `runs/20261129_pathb_single_phone_perphone/`.
