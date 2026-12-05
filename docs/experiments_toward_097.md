# Experiments: can macro-F1 reach 0.97?

Date: 2026-12-05, 16:45-17:15. Done by Claude after the freeze; nothing here was adopted. Scripts: `experiments/toward_097/`. Read this before trying to raise the score again, so the same ideas are not rerun blind.

**Answer: no, not with these tools.** Every idea landed at or below ~0.965 on our grouped folds, which our blend already reaches (0.9645-0.9656). Submitted run: 0.9613.

## Protocol (same for every number below)
- Folds: our pipeline's own `grouped_splits` (5-fold StratifiedGroupKFold, seed 0, group = hash of all feature values without `row_id`), so every score is paired with the blend's folds.
- Metric: macro-F1 per fold, then the mean. Adopt only if the mean is higher AND at least 4 of 5 folds win.
- Fast test model: LightGBM, `class_weight="balanced"`, 100 trees, dates as days since 1970, text columns as pandas categories, the 3 near-constant columns dropped. On our folds it scores 0.9607.

## Data size
| | Rows | Columns |
| :--- | ---: | ---: |
| `train.csv` | 64,053 | 39 (`row_id`, `contact`, 37 features: 13 numeric, 24 text/date) |
| `test_features.csv` | 15,944 | 38 (no `contact`) |
| Unique feature rows in train | 56,199 | 7,854 rows are exact duplicates |
| Final pipeline input | 64,053 | 34 kept columns + 7 derived = 41 |

Classes: 16 contacts, 29 to 42,767 rows each (ratio 1,475).

## Where the errors are
Out-of-fold predictions of the submitted run (`runs/20261205T145539Z-7434dda3/oof_predictions.csv`): 63,823 right, **230 wrong**. Confusion matrix (16 × 16, rows = actual, columns = predicted, `CONTACT_` prefix dropped):

```
    01   02  03   04   05    06    07  08     09  10   11  12     13   14  15    16
01  47    0   0    0    0     0     0   0      0   0    0   0      0    0   0     0
02   0  341   0    0    0     0     0   0     19   0    0   1      9    0   0     0
03   0    0  29    0    0     0     0   0      4   0    0   0      1    3   0     1
04   0    0   0  308    0     0     0   0      0   0    0   0      0    0   0     0
05   0    0   0    0  303     0     0   2      6   0    0   0      0    0   0     0
06   0    1   0    0    0  3493     9   0      2   0    0   0      3    0   0     7
07   1    0   0    0    0     8  1925   2      0   0    0   0     15    0   0     9
08   0    0   0    0    3     0     1  27      0   0    0   0      0    0   0     0
09   0    3   3    0    4     0     1   0  42741   0    0   0      5    9   1     0
10   0    0   0    0    0     0     0   0      2  38    0   0      0    0   0     0
11   0    0   0    0    0     0     0   0      0   0  104   0      0    0   0     0
12   0    1   0    0    0     0     0   0      0   0    0  28      0    0   0     0
13   0    6   3    1    1     9    10   0     18   0    2   0  10583    4   3     6
14   0    0   0    0    0     0     0   0     24   0    0   0      0  382   0     0
15   0    0   0    0    0     0     0   0      0   0    0   0      0    0  59     0
16   0    0   0    0    0     4     1   0      0   0    0   0      2    0   0  3415
```

- Macro-F1 weighs all 16 contacts equally, so two tiny ones decide the gap: **CONTACT_03** (38 rows, F1 0.795; confused with 09, 14, 13) and **CONTACT_08** (31 rows, F1 0.871; confused with 05 and 07).
- 0.961 to 0.97 means about +0.14 summed per-class F1, i.e. fixing roughly 6-8 CONTACT_03 rows.
- Only 2 duplicate groups (4 rows) carry conflicting labels, so label noise is not the ceiling.

## What was tried
| Idea | Script | Result on our folds | Verdict |
| :--- | :--- | :--- | :--- |
| Seed noise: same model, seeds 1-3 (with row/column subsampling) | `noise_bagging_mix.py` | 0.9622 / 0.9620 / 0.9592 | **Noise floor ~0.003** |
| Per-class probability scaling, nested (fit on 4 folds, score the 5th) | `prob_scaling.py` | 0.9613 → 0.9607, 2/5 folds | Worse |
| `buying_office_id == distribution_center_id` | `feature_screen.py` | +0.0000, 3/5 | Nothing |
| Quantity ratios (total/order, order/pack) | `feature_screen.py` | +0.0004, 1/5 | Nothing |
| Evergreen agreement flag | `feature_screen.py` | +0.0000, 0/5 | Nothing |
| Each date minus `store_delivery_date` | `feature_screen.py` | +0.0016, 3/5 | Noise level |
| Count encoding of distributor and wave | `feature_screen.py` | -0.0003, 2/5 | Nothing |
| Distributor × category | `feature_screen.py` | +0.0006, 4/5 | Noise level |
| All of the above together | `feature_screen.py`, `noise_bagging_mix.py` | 0.9640 / 0.9671 / 0.9632 / 0.9665 (4 seeds) | Small real gain for a single LightGBM |
| All features, 5-seed bag (100 or 400 trees) | `noise_bagging_mix.py` | 0.9650 / 0.9654 | Equals our best blend runs |
| 50/50 mix of that bag with the submitted blend's OOF | `noise_bagging_mix.py` | 0.9634 | Worse than either |
| Revision numbers as categorical (the final run's Profiler choice) vs numeric | `noise_bagging_mix.py` | 0.9605 vs 0.9607 | Noise; the 0.961-0.966 spread between live runs is not a bad agent choice |
| Antigravity's tuned LightGBM (random search, 10 trials) | `check_antigravity.py` | 0.9608 vs 0.9607 untuned | Tuning adds nothing |
| Antigravity's numbers on its random split | `check_antigravity.py` | 0.9663 / 0.9673 (duplicates leak) | Not comparable |
| Early stopping (earlier, by Codex) | — | 0.927 | Worse |
| LightGBM `n_estimators` 300 / 800 / 1,000 vs 400, same grouped folds, fallback feature plan (17:17-17:27). Fold scores in `docs/iteration_sweep.json`. | inline | 0.9595 / 0.9604 / 0.9607 vs **0.9598**; folds won 2/5, 2/5, 3/5 | **Keep 400** |
| HistGB `max_iter` 200 / 600 / 1,000 vs 300, same folds (17:27-17:41). Fold scores in `docs/iteration_sweep.json`. | inline | 0.9651 / 0.9646 / 0.9648 vs **0.9647**; folds won 2/5, 0/5, 2/5 | **Keep 300** |
| Blend's LightGBM 400 → 800 / 1,000 trees (real pipeline, `--no-llm`, only `n_estimators` changed; 17:20-17:38) | `trees_run.py` | 0.9645 → 0.9644 / 0.9643, 1/5 and 1/5 folds won; full run 209 s → 531 s / 550 s (another process shared the CPU) | No gain, 2.5× slower |
| HistGB alone vs blend, real pipeline, `--no-llm --force-model hgb` / `blend`, back to back on a quiet CPU (17:42-17:48; runs `20261205T164249Z-40ba7a8d`, `20261205T164601Z-01ddfc9d`) | CLI | F1 0.9647 vs 0.9645 (3/5 folds), balanced accuracy 0.9649 vs 0.9612, FPR 0.037% vs 0.036%; wall 135 s vs 192 s (-30%), CPU 782 s vs 1,609 s (-51%); CV 99 s vs 147 s, refit 19 s vs 27 s | Same F1, better balanced accuracy, much cheaper. Not adopted: fails the 4/5 paired rule and is unchecked on Adult/Car/gauntlet |

## Iteration lock (17:48)

Same five grouped folds, deterministic fallback feature plan, only the iteration count changed. Adopt a change only if the mean rises and at least 4 of 5 folds win. Machine-readable copy, including per-fold times: `docs/iteration_sweep.json`.

LightGBM, `class_weight="balanced"`, learning rate 0.05. The 400-tree folds match run `20261205T140112Z-b5797a70`.

| `n_estimators` | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Std | vs 400 | Folds won | Fit time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 0.9775 | 0.9475 | 0.9382 | 0.9707 | 0.9634 | 0.9595 | 0.0163 | −0.0003 | 2/5 | 58 s |
| **400** | **0.9805** | **0.9477** | **0.9410** | **0.9667** | **0.9631** | **0.9598** | **0.0157** | — | — | **74 s** |
| 800 | 0.9808 | 0.9474 | 0.9452 | 0.9667 | 0.9618 | 0.9604 | 0.0146 | +0.0006 | 2/5 | 164 s |
| 1,000 | 0.9809 | 0.9474 | 0.9453 | 0.9667 | 0.9633 | 0.9607 | 0.0147 | +0.0009 | 3/5 | 239 s |

HistGradientBoosting, `class_weight="balanced"`, learning rate 0.1, early stopping off. The 300-round mean matches the logged HistGB score of 0.9647.

| `max_iter` | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Std | vs 300 | Folds won | Fit time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 0.9835 | 0.9593 | 0.9481 | 0.9639 | 0.9705 | 0.9651 | 0.0131 | +0.0004 | 2/5 | 69 s |
| **300** | **0.9836** | **0.9594** | **0.9401** | **0.9637** | **0.9766** | **0.9647** | **0.0168** | — | — | **142 s** |
| 600 | 0.9834 | 0.9594 | 0.9397 | 0.9637 | 0.9765 | 0.9646 | 0.0169 | −0.0001 | 0/5 | 283 s |
| 1,000 | 0.9844 | 0.9594 | 0.9402 | 0.9633 | 0.9766 | 0.9648 | 0.0170 | +0.0001 | 2/5 | 288 s |

**Locked:** `n_estimators` 400 and `max_iter` 300. Nothing else cleared the 4/5 rule. Std is the sample standard deviation of the five fold scores.

### LightGBM + XGBoost suggestion (Antigravity, checked 17:50-17:58, `xgb_blend_check.py`)
Same grouped folds; fast prep from `feature_screen.py`; pipeline settings for LightGBM (400, lr 0.05) and HistGB (300, lr 0.1); XGBoost `hist`, native categories, balanced sample weights, 400 trees, lr 0.1, depth 6, one fixed setting (no tuning). XGBoost was installed only into a scratch folder, not the project. Fit times are 5 folds, quiet CPU.

| Model | Macro-F1 | Balanced acc. | 5-fold fit | Folds won vs LightGBM + HistGB |
| :--- | :--- | :--- | ---: | :--- |
| LightGBM 400 | 0.9610 | 0.9565 | 51 s | |
| HistGB 300 | 0.9646 | 0.9649 | 80 s | |
| XGBoost hist 400 | 0.9360 | 0.9448 | 68 s | |
| LightGBM 1000 + early stopping 50 (holdout from the training fold) | 0.9425 | 0.9459 | 78 s | stopped at 145-205 trees |
| **LightGBM + HistGB (our blend)** | **0.9647** | 0.9615 | 130 s | — |
| LightGBM + XGBoost (the suggestion) | 0.9632 | 0.9671 | 119 s | 1/5 |
| HistGB + XGBoost | 0.9669 | 0.9688 | 148 s | 4/5 |
| LightGBM + HistGB + XGBoost | 0.9666 | 0.9666 | 198 s | 3/5 |

- The suggested LightGBM + XGBoost blend is worse than ours (1/5 folds) and only 9% faster. Rejected.
- Early stopping, done honestly, is worse again (0.9425). The suggested "OOF threshold tuning" was already tested above (nested per-class scaling): worse. Rejected.
- HistGB + XGBoost is the only combination that beats our blend on 4/5 folds (+0.002 F1, +0.007 balanced accuracy), but: it is the best of four combinations tried (mild selection), +0.002 is below the test-set noise (~±0.01), it is 13% slower, and it needs a new dependency (`xgboost`). Not adopted on 2026-12-05; the first thing to confirm in the real pipeline if this is picked up again.
- CatBoost: never scored on grouped folds; one CatBoost training ran ~40+ min in Antigravity's run versus ~3.5 min for our whole pipeline, so it fails the runtime criterion whatever it scores.

## Why the ceiling is about 0.965
- Fold-to-fold spread is ± 0.014 and seed noise ± 0.003, while the remaining gap is a handful of rows.
- The test set has ~15,944 rows, so CONTACT_03 has only about 10 test rows. The real test score will move by about ± 0.01 by chance alone.

## If someone tries again
1. Start from the "all features" set; it is the only idea with a consistent gain. Add it to the pipeline as fixed derived features, run a full run, and adopt only under the paired-fold rule.
2. Untested ideas: a model dedicated to CONTACT_03/08 vs their confusers; per-distributor target statistics computed inside each fold; CatBoost on our grouped folds (Antigravity only ran it on a random split, and it needs ~45 min of CPU).
3. Do not retry: probability scaling, tuning, early stopping, mixing these models with the blend, more LightGBM trees (800/1,000), or a higher HistGB `max_iter` (600/1,000). The fold-level numbers are locked in `docs/iteration_sweep.json`.

## How to rerun
```powershell
python experiments/toward_097/feature_screen.py .
```
```powershell
python experiments/toward_097/noise_bagging_mix.py . 20261205T145539Z-7434dda3
```
```powershell
python experiments/toward_097/prob_scaling.py runs/20261205T145539Z-7434dda3/oof_predictions.csv
```
```powershell
python experiments/toward_097/check_antigravity.py .
```
```powershell
python experiments/toward_097/trees_run.py 800 runs/trees_800
```
```powershell
python experiments/toward_097/xgb_blend_check.py . <folder with xgboost installed>
```
`runs/` is not committed; the mix and scaling tests need a run folder that has `oof_predictions.csv`.

## Final push (18:20-18:55, cloud container with 4 cores, nothing changed in the pipeline)

Script: `experiments/final_push/ensemble3.py` (needs `pip install xgboost`; tested with 3.4.1). Same fast prep and same grouped folds as above, plus a second, independent fold set (StratifiedGroupKFold seed 1) to guard against picking a lucky combination.

**What the errors are.** With HistGB, 231 of 64,053 out-of-fold rows are wrong. Most rare-class misses are one-of-a-kind rows: the only row of that contact in its wave + distributor group. One pattern is learnable: the same SKU (same `distributor_id` + `listing_effective_date`) keeps its contact across waves, but the models lean on the wave and miss it.

**New member.** HistGB plus a multiclass target encoding of the key `distributor_id` + `listing_effective_date` (16 columns, sklearn `TargetEncoder`, cross-fitted inside each training set so no validation label is used).

| Model | Folds seed 0 (pipeline folds) | Folds seed 1 | Folds won vs current blend |
| :--- | :--- | :--- | :--- |
| LightGBM + HistGB (current blend) | 0.9647 ± 0.015 | 0.9617 ± 0.010 | — |
| HistGB alone | 0.9646 | 0.9600 | 3/5, 1/5 |
| HistGB + SKU encoding alone | 0.9655 | 0.9644 | 2/5, 4/5 |
| HistGB + XGBoost | 0.9669 | 0.9630 | 4/5, 2/5 |
| **HistGB + HistGB-SKU + XGBoost ("ensemble3")** | **0.9699 ± 0.013** | **0.9658 ± 0.007** | **4/5, 4/5** |

- ensemble3 is the best of the 15 member combinations on both fold sets: +0.0046 on average, 8 of 10 folds won. Balanced accuracy 0.9677 / 0.9639 (blend: 0.9615 / 0.9614).
- The gain is in the small classes (CONTACT_03 F1 0.81 → 0.85, CONTACT_08 0.90 → 0.92, CONTACT_12 0.97 → 0.98 on the pipeline folds). The number of wrong rows stays the same (218 vs 211; 211 vs 214).
- It is still below the chance movement of the real test score (about ± 0.01), so call it "about 0.97 on our folds", not a proven gain.
- Fit time on 4 cores: 5-fold CV of the three members 244 s; fit on all rows + test predictions 57 s.

**Checked and rejected**
- Exact-duplicate override (18% of test rows have the same feature values as a train row): the submitted predictions already equal the train label on all 2,876 such rows. Nothing to gain.
- Lookup by wave + listing date alone (99% pure in-sample): 0.86 out of fold. Far worse than the trees.
- XGBoost alone: 0.9384 / 0.9304. Only useful as a blend member.

**Predictions.** `submissions/predictions_ensemble3.csv`: 15,944 rows, official loader passes, row order equals `test_features.csv`. It differs from `predictions_final.csv` on 41 rows (0.26%).

**Not in the pipeline.** The SKU key is specific to this dataset and XGBoost is a new dependency. To adopt it properly: let the Profiler propose entity keys, add the encoder to `build_hgb`, add `xgboost` to `requirements.txt` and the packaged project, then rerun Adult, Car and the gauntlet.

```bash
pip install xgboost
python experiments/final_push/ensemble3.py cv 0
python experiments/final_push/ensemble3.py cv 1
python experiments/final_push/ensemble3.py predict submissions/predictions_ensemble3.csv
```

## Speed variants (19:05-19:15, measured on 4 cores, nothing changed in the pipeline)

A teammate's list of speed ideas was estimated, not measured. Measured here with `experiments/final_push/speed_variants.py`: same grouped folds, fast prep, time = fit + predict for all 5 folds. "Rows" = training rows per fold.

| Variant | Macro-F1 | Balanced acc. | 5-fold time | Rows |
| :--- | ---: | ---: | ---: | ---: |
| LightGBM 400, lr 0.05 (pipeline) | 0.9610 | 0.9565 | 62 s | 51,242 |
| LightGBM 100, lr 0.1 | 0.9599 | 0.9568 | 18 s | 51,242 |
| + duplicates merged into weights | 0.9586 | 0.9558 | 16 s | 44,960 |
| + CONTACT_09 cut to 8,000 rows, reweighted | 0.9453 | 0.9606 | 14 s | 23,108 |
| + every class cut to 3,000 rows, reweighted | 0.9276 | 0.9684 | 12 s | 13,446 |
| + every class cut to 1,500 rows, reweighted | 0.9044 | 0.9644 | 11 s | 8,672 |
| LightGBM 100, `max_bin` 63 (all rows) | 0.9560 | 0.9504 | 18 s | 51,242 |
| LightGBM 100, GOSS sampling (all rows) | 0.9571 | 0.9544 | 18 s | 51,242 |
| LightGBM 100, folds in parallel, 1 thread each | 0.9599 | 0.9568 | 17 s | 51,242 |
| HistGB 300 (pipeline) | 0.9646 | 0.9649 | 82 s | 51,242 |
| HistGB 100 | 0.9616 | 0.9607 | 37 s | 51,242 |
| HistGB 100, every class cut to 3,000 rows | 0.9166 | 0.9680 | 22 s | 13,446 |
| **Blend today: LightGBM 400 + HistGB 300** | **0.9647** | | 145 s | |
| Blend LightGBM 100 + HistGB 300 | 0.9664 (2/5 folds) | | 100 s | |
| Blend LightGBM 100 + HistGB 100 | 0.9635 (1/5 folds) | | 55 s | |

- **Fewer boosting rounds is the lever that works.** LightGBM 100 rounds at lr 0.1 is 3.5× faster for −0.001. In the blend, LightGBM 100 + HistGB 300 scores the same as today (0.9664 vs 0.9647, inside the noise) in 31% less time; LightGBM 100 + HistGB 100 costs −0.001 for 62% less time.
- **Cutting the majority class does not work.** It costs 0.015 macro-F1 for CONTACT_09 alone and 0.03-0.05 when every large class is cut, and saves only 2-6 s. Balanced accuracy goes up while macro-F1 goes down: with fewer majority rows the model predicts the rare classes too often, so their precision falls. The time barely moves because 16 trees per round dominate, not the row count.
- **Merging duplicates, `max_bin` 63, GOSS and parallel folds** each save 0-10% here and cost 0.001-0.004. Not worth it on 4 cores. Parallel folds may pay off on 16 cores; not measured.
- Not measured: float32, dropping low-gain features, reusing fold models instead of the refit, in-process pytest, 3 folds.

## LightGBM 100 + HistGB 300: folds, float32, refit, pytest (19:27-19:41, 4 cores, `--no-llm`)

Real pipeline with only `LIGHTGBM_PARAMS` patched at run time to 100 rounds, lr 0.1 (config file unchanged). Runs `20261205T182729Z-3cdfd5b0` (5 folds) and `20261205T183228Z-dddf7726` (3 folds).

| | 5 folds | 3 folds |
| :--- | ---: | ---: |
| Blend macro-F1 | 0.9673 ± 0.0129 | 0.9666 ± 0.0028 |
| Wall time | 298 s | 239 s (−20%) |
| Cross-validation | 239 s | 181 s |
| Refit | 39 s | 39 s |
| pytest (subprocess) | 4.3 s | 3.4 s |

- **LightGBM 100 + HistGB 300 in the pipeline:** 0.9673 on the pipeline's folds (LightGBM 400: 0.9645 in the earlier no-LLM run).
- **3 folds:** 20% less wall time. The score estimate rests on 3 folds and each fold model sees 67% of the rows instead of 80%. Part of the 3-fold run shared the CPU with another test, so the real saving is a little larger.
- **float32:** no effect. Same fold scores to four decimals, same time (LightGBM 19.1 s vs 18.8 s, HistGB 83.0 s vs 83.9 s). Both libraries bin the values first.
- **No refit (average the 5 fold models):** saves the 39 s refit (13% of the run). Its test predictions differ from the refit model on 12 of 15,944 rows (0.08%). Cost: the packaged model holds 10 boosters instead of 2, so inference is about 5× slower and the file about 5× larger.
- **pytest in the same process:** 3.0 s → 2.0 s for the packaged project's 3 tests. Saves about 1 s.
