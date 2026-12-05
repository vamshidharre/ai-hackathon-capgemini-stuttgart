# Hackathon Session Summary — Retail Replenishment Contact Routing (Case 3)

- **Date:** 2026-12-05
- **Workspace:** `C:\Users\juliu\Projects\Case-3-hackathon-dataset-automl-retail-1`
- **GitHub Repository:** https://github.com/vamshidharre/ai-hackathon-capgemini-stuttgart
- **Active Branch:** `WorkJulius` (tracking `origin/WorkJulius`)

---

## 1. Git, Authentication & Repository Setup

- **Authentication:** Configured and verified via **Git Credential Manager (`credential.helper = manager`)** using GitHub OAuth (no browser cookies required).
  - Authenticated GitHub account: `JusiusArk`
  - Local Git author config: `Jusius <julius.mundt@outlook.com>`
  - Fetch, pull, and push permissions verified against `origin`.
- **Branch & Folder Structure on `WorkJulius`:**
  1. Connected workspace to `origin` and synced `main` to latest team commit (`265af57`).
  2. Created branch `WorkJulius` and pushed it to `origin/WorkJulius`.
  3. Commit `4875164`: Moved initial `main` snapshot into `Initial/`.
  4. Commit `7967fb0`: Replaced `Initial/` with the clean original organizer starter package (`Case 3 hackathon-dataset-automl-retail 1`) so all new work can be created alongside `Initial/`.
- **Current Root Layout:**
  - `Initial/` — Original organizer starter package (`README.md`, `docs/problem_brief.md`, `docs/data_dictionary.md`, `baseline/baseline_model.py`, `baseline/evaluate.py`, plus local gitignored `Initial/data/train.csv` and `Initial/data/test_features.csv`)
  - `data/` — Local copy of `train.csv` and `test_features.csv` (ignored by git)
  - `.venv/` — Local Python virtual environment (ignored by git)
  - `.gitignore` — Keeps `data/`, `.venv/`, `.env`, caches, and ML artifacts out of git
  - `SESSION_SUMMARY.md` — This export document

---

## 2. Environment & Installed Stack

- **Hardware:** 16 logical CPUs
- **Python:** `Python 3.13.14` in `.venv`
- **Installed Packages:**
  - ML / Data: `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `optuna 5.1.0`, `joblib 1.6.0`
  - Testing: `pytest 9.2.0`
  - LLM SDKs: `anthropic 2.17.0`, `openai 3.65.0`

---

## 3. Problem Overview, Benchmarks & Host Requirements

### Challenge Specification
- **Task:** 16-class supervised tabular classification (`CONTACT_01` through `CONTACT_16`) for **Retail Replenishment Contact Routing** (Kestrel Retail Group).
- **Dataset:** `79,997` total records split via a **group-aware stratified split** into:
  - `train.csv`: `64,053` rows × 39 columns (`row_id` + 37 features + `contact`)
  - `test_features.csv`: `15,944` rows × 38 columns (`row_id` + 37 features)
- **Submission Format:** UTF-8 CSV with exact `15,944` rows matching all `row_id`s in `test_features.csv` and columns `row_id,contact`.
- **Goal:** Build an automated, reusable **multi-agent ML workflow** that profiles data, prevents leakage, trains/tunes CPU-friendly supervised classifiers, and exports a clean, tested, locally deployable ML prediction pipeline.

### Host Benchmarks & Target Constraints
- **Historical Reference (from host):** An intern spent 6 months on this problem 6 years ago and achieved **~89% accuracy** at **~€10 per full run**.
- **Our Benchmark Target:** **80%+** performance for **max €10 per full run**.
- **Planned LLM for Orchestration:** Cheap LLM such as **Claude Haiku 5.5** or **ChatGPT Luna 6** (estimated `< €0.30` per full AutoML build run).
- **Production Runtime Constraint (from host):**
  - Typical production batch size: **500 to 1,000 rows**.
  - Expected latency: LLM ~5–10 seconds vs. **ML algorithm ≤ 1 second**.
  - **Design decision:** Use the cheap LLM only in the offline AutoML build/orchestration phase; export a **pure local ML algorithm** (zero LLM calls at inference time) that scores 500–1,000 rows in **~50–200 ms (< 1s)** at **€0 inference cost**.

---

## 4. Evaluation Metrics Explained

| Metric | Role | Meaning | Why It Matters Here |
| --- | --- | --- | --- |
| **Macro-F1** | **Primary** | Unweighted mean of F1 scores across all 16 classes (`1/16 = 6.25%` weight each). | Strictest metric: requires high precision *and* recall on every contact. `CONTACT_12` (29 rows) counts just as much as `CONTACT_09` (42,767 rows). |
| **Balanced Accuracy** | **Secondary** | Unweighted mean of recall across all 16 classes (`6.25%` weight each). | Measures average catch-rate across all contacts regardless of size (Dummy gets `1/16 = 0.0625`). |
| **Weighted-F1** | Diagnostic | Support-weighted mean of per-class F1 scores. | Heavily influenced by big classes (`CONTACT_09` + `CONTACT_13` = 83.4% of rows). |
| **Accuracy** | Diagnostic | Fraction of exact matches across all rows. | Misleading on imbalanced data: Dummy predicts `CONTACT_09` everywhere and still gets **66.77%**. |

---

## 5. Deep EDA & Data Integrity Findings

### Target Class Distribution (`train.csv`, `n = 64,053`)

| Class | Count | Share | Tier |
| --- | ---: | ---: | --- |
| `CONTACT_09` | 42,767 | 66.77% | Majority |
| `CONTACT_13` | 10,646 | 16.62% | Major |
| `CONTACT_06` | 3,515 | 5.49% | Medium |
| `CONTACT_16` | 3,422 | 5.34% | Medium |
| `CONTACT_07` | 1,960 | 3.06% | Medium |
| `CONTACT_14` | 406 | 0.63% | Small |
| `CONTACT_02` | 370 | 0.58% | Small |
| `CONTACT_05` | 311 | 0.49% | Small |
| `CONTACT_04` | 308 | 0.48% | Small |
| `CONTACT_11` | 104 | 0.16% | Ultra-rare |
| `CONTACT_15` | 59 | 0.09% | Ultra-rare |
| `CONTACT_01` | 47 | 0.07% | Ultra-rare |
| `CONTACT_10` | 40 | 0.06% | Ultra-rare |
| `CONTACT_03` | 38 | 0.06% | Ultra-rare |
| `CONTACT_08` | 31 | 0.05% | Ultra-rare |
| `CONTACT_12` | 29 | 0.05% | Ultra-rare |

- The **7 ultra-rare classes** represent only **0.52% of training rows**, yet account for **7/16 = 43.75% of Macro-F1**.

### Train vs. Test Overlap & Distribution Checks
- **No temporal shift:** Date ranges and missingness rates align closely between train and test across all columns.
- **High categorical/ID overlap:**
  - `assortment_wave_id`: **100.00%** test row overlap (350/350 test waves appear in train; maps 1-to-1 with `store_delivery_date`).
  - `distributor_id`: **99.98%** test row overlap (only 3 rare unseen distributors in test).
  - `product_category_id`, `buying_office_id`, `distribution_center_id`, `sku_lifecycle_stage`, `distributor_hub_code`, `listing_doc_type`, `listing_entry_mode`: **100.00%** overlap.
  - Composite keys:
    - `distributor_id + assortment_wave_id`: **95.60%** test row overlap (4.40% unseen pairs).
    - `catalog_approval_date + compliance_check_date + store_delivery_date`: **77.98%** test row overlap.
- **Near-deterministic underlying signal:**
  - `56,199` unique feature rows out of `64,053` train rows (`7,854` duplicates), with only **2 conflicting labels** across the entire dataset.
  - **18.04% of test rows (`2,876 / 15,944`)** match an exact feature row in `train.csv`.
  - Majority class by `assortment_wave_id` alone achieves **92.32%** training accuracy.
- **Notable feature structures:**
  - **8 date columns (`YYYY-MM-DD`):** `agreement_end_date == 2099-12-31` denotes an evergreen agreement (`6,328` train rows / `1,582` test rows, ~9.9%).
  - **Meaningful missingness:** `distributor_hub_code` (~99.5% null), `safety_stock_qty` (~99.3%), `is_cross_border_tariff` (~98.8%), `wave_lock_date` (~92.2%), `compliance_check_type`/`date` (~16.2–16.7%), `agreement_start_date` (~3.3–3.5%), `catalog_approval_type`/`date` (~0.2%).
  - **3 near-constant features:** `onboarding_mode_code`, `buyer_review_code`, `catalog_source_channel` (>99.99% constant; 2 nulls in train, 0 in test).
  - **Cross-DC routing flag:** `buying_office_id != distribution_center_id` occurs on only **1.55%** of train rows (`1.57%` test), acting as a strong rare-class indicator.

---

## 6. Reference Baseline Benchmarks & Validation Leakage Findings

Evaluated using the exact preprocessing and models from `Initial/baseline/baseline_model.py` (`DummyClassifier` and `DecisionTreeClassifier(max_depth=20, random_state=42)`) and scored with `Initial/baseline/evaluate.py`:

### Aggregate Benchmarks

| Split / Model | Macro-F1 | Balanced Acc | Weighted-F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| **Dummy (`most_frequent`)** — 80/20 stratified | `0.0500` | `0.0625` | `0.5347` | `0.6677` |
| **DecisionTree (`depth=20`)** — 80/20 plain stratified (baseline script) | `0.9467` | `0.9326` | `0.9879` | `0.9880` |
| **DecisionTree (`depth=20`)** — 5-fold `StratifiedKFold` | `0.9192` | `0.9056` | `0.9869` | `0.9869` |
| **DecisionTree (`depth=20`)** — 5-fold `StratifiedGroupKFold` (`distributor_id + assortment_wave_id`) | **`0.6290`** | `0.6208` | `0.9055` | `0.9099` |
| **DecisionTree (`depth=20`)** — 5-fold `StratifiedGroupKFold` (`assortment_wave_id` only) | `0.4423` | `0.5046` | `0.8117` | `0.7997` |

### Baseline DecisionTree Per-Class Report (80/20 Plain Stratified Holdout, Sorted by F1)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `CONTACT_03` | 0.7143 | 0.6250 | **0.6667** | 8 |
| `CONTACT_02` | 0.9254 | 0.8378 | **0.8794** | 74 |
| `CONTACT_11` | 0.9474 | 0.8571 | **0.9000** | 21 |
| `CONTACT_10` | 1.0000 | 0.8750 | **0.9333** | 8 |
| `CONTACT_06` | 0.9476 | 0.9516 | 0.9496 | 703 |
| `CONTACT_05` | 0.9667 | 0.9355 | 0.9508 | 62 |
| `CONTACT_14` | 0.9868 | 0.9259 | 0.9554 | 81 |
| `CONTACT_16` | 0.9663 | 0.9635 | 0.9649 | 684 |
| `CONTACT_07` | 0.9620 | 0.9694 | 0.9657 | 392 |
| `CONTACT_13` | 0.9849 | 0.9836 | 0.9843 | 2,129 |
| `CONTACT_09` | 0.9958 | 0.9978 | 0.9968 | 8,554 |
| `CONTACT_01` | 1.0000 | 1.0000 | 1.0000 | 9 |
| `CONTACT_04` | 1.0000 | 1.0000 | 1.0000 | 62 |
| `CONTACT_08` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `CONTACT_12` | 1.0000 | 1.0000 | 1.0000 | 6 |
| `CONTACT_15` | 1.0000 | 1.0000 | 1.0000 | 12 |

### Key Validation Takeaway
- Plain stratified CV (`0.9467` Macro-F1) is inflated by duplicate rows and memorized `(distributor_id, assortment_wave_id)` combinations.
- Pure wave-grouped CV (`0.4423`) is overly harsh because 100% of test waves appear in `train.csv` (and `CONTACT_01` appears in only 1 wave, `CONTACT_15` in 2 waves).
- **`StratifiedGroupKFold(distributor_id + assortment_wave_id)`** (`0.6290` baseline Macro-F1 / `90.99%` accuracy) serves as our strict generalization stress test; we should track **both** grouped CV (`dist+wave`) and stratified CV.

---

## 7. Rare-Class Signal Diagnostics & Conclusions

Profiling the 7 ultra-rare classes showed they follow clean domain rules rather than random noise:

- **`CONTACT_12` (`n=29`, 6 waves, 5 dists):** 100% `buying_office_id != distribution_center_id`, 90% has `safety_stock_qty`, 79% has `is_cross_border_tariff`, 100% `DIRECT_BUY`, mostly `DC_04 -> DC_15`, `LIFE_17`.
- **`CONTACT_08` (`n=31`, 9 waves, 8 dists):** 87% `buying_office_id != distribution_center_id`, 87% has `is_cross_border_tariff`, **0%** `safety_stock_qty` (cleanly distinguishes `CONTACT_08` from `CONTACT_12`), mostly `DC_06 -> DC_01` / `DC_09 -> DC_11`.
- **`CONTACT_11` (`n=104`, 81 waves, 7 dists):** 100% `CAT_02`, 100% `LIFE_04`, 100% `is_new_launch_item=1`, 0% `has_framework_agreement`, 88% evergreen (`2099-12-31`), 0% compliance check.
- **`CONTACT_15` (`n=59`, 2 waves, 5 dists):** 97% `is_international_drop=1` and `is_flagship_collection=1`, 97% `DC_12`, mostly `LIFE_18`.
- **`CONTACT_01` (`n=47`, 1 wave, 2 dists):** 100% `DC_01`, 100% `CAT_10`, 100% `DIRECT_BUY`, 100% `is_new_launch_item=1` and `has_framework_agreement=1`.
- **`CONTACT_10` (`n=40`, 20 waves, 3 dists):** 100% `DIRECT_BUY`, 100% `is_new_launch_item=1`, concentrated in 3 distributors (`DIST_0058`, `DIST_0101`, `DIST_0031`).
- **`CONTACT_03` (`n=38`, 14 waves, 8 dists — weakest baseline class at `F1 = 0.6667`):** 100% `CAT_10`, `DC_08`/`DC_12`, 39% `intl=1 & flag=1`, low compliance (`18%`), spread across waves/distributors.

### Actionable Modeling Conclusions
1. **Engineered domain features** (all fast vectorized operations):
   - Date intervals/lead times (e.g., `store_delivery_date - compliance_check_date`, `store_delivery_date - catalog_approval_date`, agreement duration, whether `store_delivery_date` falls within `[agreement_start_date, agreement_end_date]`).
   - Explicit `is_evergreen` flag (`agreement_end_date == 2099-12-31`, masking `2099-12-31` out of continuous date arithmetic).
   - Relational flags: `is_diff_dc` (`buying_office_id != distribution_center_id`) and combined `(buying_office_id, distribution_center_id)` pair.
   - Explicit missingness indicators for informative sparse columns (`distributor_hub_code`, `safety_stock_qty`, `is_cross_border_tariff`, `wave_lock_date`, `compliance_check_type`, `agreement_start_date`, `catalog_approval_type`).
   - Quantity ratios (`total_replenishment_qty / wave_order_qty`, `wave_order_qty / units_per_pack`, etc.).
   - Drop near-constant columns (`onboarding_mode_code`, `buyer_review_code`, `catalog_source_channel`).
2. **Model family:** Fast CPU gradient-boosted trees (`LightGBM` and/or `XGBoost`) with class/sample weighting so rare classes receive proper split priority.
3. **Post-processing:** Out-of-fold per-class probability multiplier / threshold tuning directly optimizing **Macro-F1**.

---

## 8. Target Architecture & Next Steps

### Planned Two-Phase Architecture (Placed Alongside `Initial/`)
1. **Offline AutoML Orchestrator (Multi-Agent, Cheap LLM):**
   - Data Profiler → Feature & Model Planner → Leakage-Safe CV & Tuning Executor → Critic / Weak-Class Diagnoser → Inference Packager.
   - Uses a cheap LLM (`Claude Haiku 5.5` or `ChatGPT Luna 6`) with live token/cost metering (`< €1` per full run, well under the €10 cap).
2. **Production Inference Package (Pure ML, Zero LLM):**
   - Standalone serialized preprocessing + trained GBDT model + tuned class multipliers.
   - Scores **500–1,000 rows in < 1 second** on CPU (`€0` per inference batch), validated with `pytest` and `Initial/baseline/evaluate.py`.

### Immediate Next Steps
1. Prototype and benchmark the **feature engineering + LightGBM/XGBoost + OOF threshold-tuning pipeline** on both `StratifiedGroupKFold(dist+wave)` and `StratifiedKFold`, and measure 1,000-row inference latency (ms).
2. Build the modular multi-agent AutoML workflow and live cost tracker alongside `Initial/`.
3. Generate verified test predictions (`15,944` rows), package the standalone `predict.py` inference module, and verify with automated `pytest` checks.
