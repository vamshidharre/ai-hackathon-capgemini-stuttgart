# Accuracy push toward 99.9 % (2026-12-06, after the event)

Branch `claude/accuracy-toward-999`, built on `main` @ `8c47e2e`. Goal: raise accuracy on the retail data from 99.64 % toward 99.9 % without lowering macro-F1. **Result: not reached, and not reachable with this data. Nothing was adopted; the default model is unchanged.** Read this before trying again.

## Protocol (as specified, unchanged)
- Out-of-fold predictions over all 64,053 rows on `grouped_splits` (5-fold StratifiedGroupKFold, seed 0, group = hash of all feature values). Always `--no-llm`.
- Everything fitted inside the training folds (the new fitted features use training rows only and no labels).
- Adopt a change only if it makes **fewer errors**, macro-F1 does **not drop**, and it wins on **at least 4 of 5 folds** (macro-F1 per fold).
- One baseline run, one error analysis without training, at most three attempts, each one full run. All four runs were done once.

## Results

| Run | Errors | Accuracy | Macro-F1 | Balanced acc. | Folds won (macro-F1) | Folds with fewer errors | Adopted |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Baseline (`--no-llm`, blend LightGBM 400 + HistGB 300) | **210** | **0.99672** | 0.9645 | 0.9612 | — | — | — |
| a) fixed "all features" set (12 derived features) | 233 | 0.99636 | 0.9626 | 0.9579 | 2/5 | 1/5 | **no** |
| b) three date gaps from the error analysis | 223 | 0.99652 | 0.9639 | 0.9616 | 3/5 | 1/5 | **no** |
| c) seeded blend: LightGBM ×3 seeds + HistGB + XGBoost ×3 seeds | 217 | 0.99661 | **0.9686** | **0.9688** | 4/5 | 2/5 | **no** (more errors) |

Macro-F1 and balanced accuracy are means of the five fold values, as in `metrics.json`. Run ids: baseline `20261205T232220Z-98ac97ef`, a `20261205T233221Z-f952626c`, b `20261205T233923Z-5ab81b53`, c `20261205T234717Z-b9b4e80b` (`runs/` is not committed).

- **The starting point was 210 errors, not 230.** The 230 errors / 0.9637 in the task came from a run with the LLM Profiler's feature plan (extra date differences, two revision numbers as categories). With `--no-llm` the fallback plan has no derived features and scores 210 errors / 0.9645; the fold values 0.9793, 0.9517, 0.9464, 0.9738, 0.9711 reproduce the logged `--no-llm` run exactly.
- **a) and b) made the blend worse.** Derived date differences and the other fixed features cost 13-23 rows. This matches the LLM-plan run above: every run with extra date differences scored below the plain fallback plan.
- **c) is better where the jury scores, but not on accuracy.** Macro-F1 +0.0042 and balanced accuracy +0.0076, 4 of 5 folds won, CONTACT_08 0.900 → 0.951 and CONTACT_03 0.811 → 0.842 (2 rows each). It makes 7 more errors in total (CONTACT_09 24 → 34, CONTACT_13 62 → 67, CONTACT_07 31 → 35 misses), so it fails the "fewer errors" condition of this task. Under the team's earlier rule (higher macro-F1 mean and ≥ 4/5 folds) it would pass. Caveats: one run; +0.004 is below the fold spread (± 0.012) and the expected test noise (± 0.01); cross-validation takes 2.2× as long (620 s vs 286 s here) and the whole run 778 s vs 355 s; it needs a new dependency (`xgboost==3.4.1`). **Decision for the team, not taken here.**

## Error analysis of the baseline (no training; `experiments/toward_999/error_analysis.py`)

210 errors. Largest confusions (actual → predicted): 14→09 (23), 13→09 (17), 02→09 (16), 07→13 (12), 13→07 (10), 13→06 (9), 13→02 (8), 07→06 (8), 09→14 (8), 02→13 (8).

What separates the confused pairs (single column or date gap, per-value majority lookup fitted on the other folds, balanced accuracy between the two classes):

| Pair | Best separators |
| :--- | :--- |
| 14 ↔ 09 | delivery − agreement end 0.81 · catalog approval − wave lock 0.80 · agreement end − wave lock 0.80 |
| 13 ↔ 09 | delivery − agreement end 0.91 · `assortment_wave_id` 0.89 · `store_delivery_date` 0.86 |
| 02 ↔ 09 | catalog approval − agreement end 0.84 · agreement start − agreement end 0.83 · `listing_effective_date` 0.83 |
| 07 ↔ 13 | delivery − agreement end 0.95 · `assortment_wave_id` 0.94 · `distributor_id` 0.93 · agreement length 0.91 |
| 13 ↔ 06 | `assortment_wave_id` 0.98 · `distributor_id` 0.98 · delivery − agreement end 0.96 |

Twins (training rows of the same fold split that agree on `distributor_id`, `assortment_wave_id`, `product_category_id`, `buying_office_id` and all eight dates):

| Error rows | Count |
| :--- | ---: |
| No twin in the training folds | 192 |
| Twins only with a different label (label noise; the model predicted the twins' label in all 13) | 13 |
| Twins agree with the true label | 3 |
| Twins with both labels (majority = true label) | 2 |

The model is almost perfect where it has seen the same context (18 errors on 38,716 rows whose key occurs in training) and makes 192 errors on the 25,337 rows whose key is new. For those, the neighbourhood "same distributor and wave" in the training folds says:

| Error rows | Count | Fixable? |
| :--- | ---: | :--- |
| True label never occurs for this distributor + wave, or exact twins contradict it | 63 | No: the data say something else for every comparable row |
| No training row for this distributor + wave at all | 75 | Unlikely: nothing to learn from |
| True label present but a minority | 44 | Partly |
| True label is the majority and the model is still wrong | 28 | Yes, in principle |

The model is confident when wrong: median probability 0.95 for the wrong label and 0.03 for the true one; only 37 of the 210 errors had the true label above 0.3.

**Verdict on 99.9 %:** it needs ≤ 64 errors. 63 errors are not learnable from these columns, so every one of the other 147 would have to be fixed, including 75 rows with no comparable training row. That is not realistic. A realistic best case is fixing the 28 clear ones and some of the 44 (about 170-180 errors, 99.72-99.73 %). The three attempts did not get there either: each fixed some rows and broke more (c: 25 fixed, 32 new errors).

## The 99.67 % itself is optimistic for the hidden test (`experiments/toward_999/test_mix_check.py`, no training)

The organisers split train/test "group-aware" by SKU-wave. Rows that share `assortment_wave_id`, `sku_activation_date`, `wave_order_qty` and `packaging_revision_no` were mostly kept on one side: only **26.6 %** of test rows share that key with train. Our folds keep only exact duplicates together, so **65.3 %** of validation rows have such a mate in their training folds.

| Baseline, out-of-fold | Rows | Errors | Accuracy | Macro-F1 |
| :--- | ---: | ---: | ---: | ---: |
| SKU-wave key seen in the training folds | 41,855 | 15 | 0.9996 | 0.994 |
| SKU-wave key not seen | 22,198 | 195 | 0.9912 | 0.858 |
| Re-weighted to the test mix (26.6 % seen) | | | **about 0.9935** | **about 0.943** |

So on the organisers' test set expect roughly 99.3-99.4 % accuracy and about 0.94 macro-F1 rather than 99.67 % and 0.9645 (c: about 0.9933 and 0.948). This is an estimate from re-weighting, not a measurement: the test labels are hidden. The measurement protocol above was left unchanged as instructed; this section only says how to read its numbers.

## What is in the code now
The default command is unchanged and reproduces the baseline (see "Checks"). Three opt-in pieces remain so that every number above can be rerun:
- New derived-feature transforms `ratio(a, b)`, `combine(a, b)`, `frequency(a)` in `automl_runtime/preprocessing.py` (`derived_values`; fitted state for `combine` and `frequency` is learned in `PrepareFeatures.fit`, from the training rows only, without labels). They work in the packaged prediction project. The Profiler prompt does not mention them, so the LLM does not propose them.
- `--recipe <file.json>`: fixed derived features for one dataset, in the Profiler's vocabulary and validated like its proposals. `recipes/retail_a.json` and `recipes/retail_b.json` are attempts a) and b).
- `--force-model blend3`: the seeded three-family blend of attempt c). Experimental: not offered to the Modeler agent, needs `requirements-experiments.txt` (`xgboost==3.4.1`), which the packaged project then lists too.

## Checks
- `python -m pytest`: 21 passed with xgboost installed; 20 passed, 1 skipped without it (environment from `requirements.txt`, Python 3.13).
- Default command rerun after all code changes (run `20261206T000142Z-632e0146`): 210 errors, identical out-of-fold and test predictions to the baseline run (largest probability difference 4e-5).
- Packaged project tests passed in all four runs (3 passed each), including the blend3 project.

## Not done, not checked
- No run with the LLM agents (no key in this environment); the LLM path with `--recipe` or the new transforms is covered by unit tests only.
- Attempt c) was not rerun with other seeds and not checked on Adult, Car or the gauntlet; HistGB + XGBoost without LightGBM (the earlier 4/5 winner) was not run because each attempt was limited to one run.
- The estimate for the hidden test is a re-weighting, not a grouped-by-SKU-wave cross-validation of this pipeline.
- Timings are from a 4-core cloud machine with pinned versions from `requirements.txt` on Python 3.13 (the team laptop used Python 3.14 and 16 cores); scores matched the logged laptop run to four decimals.
- Nothing was pushed to `main`.

## How to rerun
```bash
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full --no-llm --out runs/baseline_project
```
```bash
python experiments/toward_999/error_analysis.py . <baseline run id>
```
```bash
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full --no-llm --recipe recipes/retail_a.json --out runs/attempt_a_project
```
```bash
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full --no-llm --recipe recipes/retail_b.json --out runs/attempt_b_project
```
```bash
python -m pip install -r requirements-experiments.txt
```
```bash
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full --no-llm --force-model blend3 --out runs/attempt_c_project
```
```bash
python experiments/toward_999/score_run.py . <run id> <baseline run id>
```
```bash
python experiments/toward_999/test_mix_check.py . <run id>
```
