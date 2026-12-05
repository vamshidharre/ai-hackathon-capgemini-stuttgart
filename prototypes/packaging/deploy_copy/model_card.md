# Model card — messy

## 1. Summary
- **Task:** multiclass classification of `label` (6 classes)
- **Model:** LightGBM(class_weight=balanced) on AutoFeatures
- **Primary metric (CV, stratified_holdout_20pct (prototype)):** macro-F1 = **0.9067**, balanced accuracy = 0.8839, weighted-F1 = 0.9230, accuracy = 0.9234
- **Baselines (same CV):** dummy_most_frequent macro-F1 0.1184 · decision_tree_d20 macro-F1 0.6855
- **Run:** `proto-messy`, 2026-12-05T11:53:15+00:00, wall-clock 6 s, LLM calls 0 (0 tokens, $0.0000, deterministic fallback used)

## 2. Training data
- 3327 rows × 13 columns; 97 duplicate feature rows
- Class distribution (smallest → largest): `rare two` 16, `rare one` 26, `x/y route` 212, `Typ Ü` 412, `class-b` 827, `Class A` 1834

## 3. Features
| Column | Kind | Decision |
|---|---|---|
| `plant_code` | categorical | used |
| `zip_like` | numeric | used |
| `amount` | numeric | used |
| `qty` | numeric | used |
| `order_date` | date | used |
| `ship_date` | date | used |
| `region` | categorical | used |
| `is_priority` | categorical | used |
| `mostly_missing` | categorical | used |
| `free_text` | categorical | used |
| `constant_col` | – | **dropped** (constant) |

Engineered: 25 model inputs (date parts, pairwise date differences, missing-value flags, categorical code + frequency).

## 4. Results per class (out-of-fold)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `Class A` | 0.954 | 0.967 | 0.961 | 367 |
| `Typ Ü` | 0.867 | 0.867 | 0.867 | 83 |
| `class-b` | 0.870 | 0.849 | 0.860 | 166 |
| `rare one` | 1.000 | 1.000 | 1.000 | 5 |
| `rare two` | 1.000 | 0.667 | 0.800 | 3 |
| `x/y route` | 0.952 | 0.952 | 0.952 | 42 |

False-positive rate per class: `Class A` 0.0569, `Typ Ü` 0.0189, `class-b` 0.0420, `rare one` 0.0000, `rare two` 0.0000, `x/y route` 0.0032

## 5. Agent decisions
- **policy:** default strategy — prototype run without LLM

## 6. Intended use & limitations
- Intended for batch scoring of records with the same schema and data-generating process as the training data.
- Classes with < 50 training rows have unstable per-class metrics (see support column).
- CV is duplicate-aware (stratified_holdout_20pct (prototype)); performance on a shifted population is not guaranteed.

## 7. Reproducibility
Python 3.13.18; joblib 1.6.0, lightgbm 4.7.0, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1. Seed 42. `model.joblib` sha256 `a8b408155376d26b3b0dc34ea206c193625a43418efd61b2d4a83451dbdfcbd7`.
