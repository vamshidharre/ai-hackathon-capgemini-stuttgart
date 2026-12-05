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
| Blend's LightGBM 400 → 800 / 1,000 trees (real pipeline, `--no-llm`, only `n_estimators` changed; 17:20-17:38) | `trees_run.py` | 0.9645 → 0.9644 / 0.9643, 1/5 and 1/5 folds won; full run 209 s → 531 s / 550 s (another process shared the CPU) | No gain, 2.5× slower |
| HistGB alone vs blend, real pipeline, `--no-llm --force-model hgb` / `blend`, back to back on a quiet CPU (17:42-17:48; runs `20261205T164249Z-40ba7a8d`, `20261205T164601Z-01ddfc9d`) | CLI | F1 0.9647 vs 0.9645 (3/5 folds), balanced accuracy 0.9649 vs 0.9612, FPR 0.037% vs 0.036%; wall 135 s vs 192 s (-30%), CPU 782 s vs 1,609 s (-51%); CV 99 s vs 147 s, refit 19 s vs 27 s | Same F1, better balanced accuracy, much cheaper. Not adopted: fails the 4/5 paired rule and is unchecked on Adult/Car/gauntlet |

## Why the ceiling is about 0.965
- Fold-to-fold spread is ± 0.014 and seed noise ± 0.003, while the remaining gap is a handful of rows.
- The test set has ~15,944 rows, so CONTACT_03 has only about 10 test rows. The real test score will move by about ± 0.01 by chance alone.

## If someone tries again
1. Start from the "all features" set; it is the only idea with a consistent gain. Add it to the pipeline as fixed derived features, run a full run, and adopt only under the paired-fold rule.
2. Untested ideas: a model dedicated to CONTACT_03/08 vs their confusers; per-distributor target statistics computed inside each fold; CatBoost on our grouped folds (Antigravity only ran it on a random split, and it needs ~45 min of CPU).
3. Do not retry: probability scaling, tuning, early stopping, mixing these models with the blend, more trees (800/1,000).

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
`runs/` is not committed; the mix and scaling tests need a run folder that has `oof_predictions.csv`.
