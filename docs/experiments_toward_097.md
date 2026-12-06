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

### ExtraTrees / RandomForest (another team's setup) and automatic column pruning (jury hint), 18:10-18:27, `trees_and_pruning.py`
Context: another team reported LightGBM macro-F1 0.9675 (0.9696 tuned) and ExtraTrees curves of 0.978-0.985; their "0.99" turned out to be accuracy, not macro-F1. Their LightGBM numbers match what a random split gives (0.9663 / 0.9673), not our grouped split. The jury asked how many columns we train on and hinted that automatically dropping unimportant columns (smaller, faster, cheaper model, no user input) is an advantage.

| Model (our grouped folds, 34 columns unless stated) | Macro-F1 | Balanced acc. | Accuracy |
| :--- | :--- | :--- | :--- |
| ExtraTrees 500, max_features 0.45, balanced | 0.9503 | 0.9460 | 0.9908 |
| RandomForest 500, max_features 0.35, balanced | 0.9514 | 0.9395 | 0.9922 |
| HistGB, top 8 columns (importance ranked inside each training fold) | 0.9426 | 0.9573 | 0.9860 |
| HistGB, top 12 columns | 0.9644 | 0.9643 | 0.9959 |
| HistGB, top 16 columns | 0.9631 | 0.9609 | 0.9963 |
| HistGB, top 20 columns | 0.9655 | 0.9632 | 0.9962 |
| HistGB, top 25 columns | 0.9665 | 0.9646 | 0.9963 |
| HistGB, all 34 columns | 0.9669 | 0.9660 | 0.9964 |

- ExtraTrees/RandomForest reach 0.99 accuracy but only ~0.95 macro-F1: worse than boosting on the small contacts. The other team's 0.98+ must be accuracy or a random split.
- Accuracy is already 0.996 for us; macro-F1 0.99 is not reachable (see the ceiling section).
- 12 of 34 columns keep almost all the quality (0.964 vs 0.967); 8 columns are too few. Most important, averaged over folds: `assortment_wave_id`, `distributor_id`, `store_delivery_date`, `product_category_id`, `buying_office_id`, `agreement_start_date`, `compliance_check_date`, `agreement_end_date`, `sku_activation_date`, `packaging_revision_no`, `listing_effective_date`, `wave_order_qty`. Least: `listing_entry_mode`, `units_per_pack`, `distributor_hub_code`, `distribution_center_id`, `catalog_approval_type`.
- Speed gain from pruning is small for HistGB: one-fold fit 10-11 s with 12 columns vs 12.5 s with 34 (clean re-timing; the script's own pruning timings were disturbed by CPU contention and are not valid). Cost is dominated by 16 classes × 300 iterations, not by columns.
- The same HistGB scored 0.9646 in `xgb_blend_check.py` and 0.9669 here: the only difference is column order. So ±0.002 is noise even for a deterministic model.
- Not adopted. If built later: a Profiler/Modeler step that ranks columns inside the training folds and keeps the smallest set within ~0.003 of the full score, reported in the model card.

### Outside "3-5x faster" speed knobs, 18:42-18:49, `speed_knobs.py`
Claim: colsample 0.7, max_bin 127, higher learning rate with early stopping, and high-cardinality IDs as numbers would cut cross-validation from ~145 s to 25-45 s with no F1 loss. Its premise (1,000 trees at lr 0.03, 160,000 trees) does not match our pipeline (LightGBM 400 at lr 0.05 + HistGB 300, about 56,000 trees over 5 folds). Same grouped folds, quiet CPU, 5-fold fit times:

| Variant | Macro-F1 | 5-fold fit |
| :--- | :--- | ---: |
| LightGBM, pipeline settings | 0.9610 | 44.1 s |
| + `distributor_id`, `assortment_wave_id` as integer codes | 0.9589 | 45.3 s |
| + colsample 0.7 + max_bin 127 | 0.9607 | 42.5 s |
| + all three | 0.9599 | 41.4 s |
| HistGB, pipeline settings | 0.9646 | 75.3 s |
| + max_bins 127 + max_features 0.7 (IDs >127 values as codes, required) | 0.9587 | 78.4 s |

- At most ~6% faster (LightGBM), HistGB not faster at all, and F1 drops 0.000-0.006. The 3-5x claim does not hold here. Early stopping was already shown to cost ~0.02 F1. Not adopted.

## Why the ceiling is about 0.965
- Fold-to-fold spread is ± 0.014 and seed noise ± 0.003, while the remaining gap is a handful of rows.
- The test set has ~15,944 rows, so CONTACT_03 has only about 10 test rows. The real test score will move by about ± 0.01 by chance alone.

## If someone tries again
0. Read `docs/accuracy_push_999.md` first (2026-12-06): the "all features" set was run in the real pipeline and made the blend worse (233 vs 210 errors, 0.9626 vs 0.9645), three targeted date gaps also (223, 0.9639), and a seeded LightGBM + HistGB + XGBoost blend raised macro-F1 to 0.9686 (4/5 folds) with 7 more errors.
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
```powershell
python experiments/toward_097/trees_and_pruning.py .
```
```powershell
python experiments/toward_097/speed_knobs.py .
```
`runs/` is not committed; the mix and scaling tests need a run folder that has `oof_predictions.csv`.
