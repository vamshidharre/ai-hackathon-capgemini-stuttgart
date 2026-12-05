# Practical Architecture for a Local, Hybrid-Agent Tabular Classification AutoML Pipeline

> [!IMPORTANT]
> **Architectural Thesis — Deterministic Spine, Guardrailed Agentic Challengers:** Keep Python in full deterministic control of data hygiene, split topology, baseline/incumbent training, cross-fitted calibration, decision-rule tuning, quality gates, and serialization. Reposition the four LLM agents from *unverified decision makers* into *schema-validated semantic challengers and governance writers* whose feature, leakage, and refinement proposals are accepted only when held-out evidence beats the deterministic balanced-LightGBM incumbent.

---

## 1. Recommended Architecture & Evidence Summary (Deliverable 1)

### 1.1 Recommended Next Architecture: Two-Speed Deterministic Portfolio + Challenger Loop

Both binary and multiclass tabular classification run through a single CLI (`automl run --train data.csv --target y [--dict schema.json] [--mode demo|full]`) backed by one unified internal representation: zero-indexed integer target codes `0..K-1` mapped via an immutable `LabelSchema`, producing calibrated probability matrices of shape `(N, K)` decoupled from a discrete `DecisionRule` (`argmax` or learned class multipliers).

To hit **60 seconds (Demo)** and **8 minutes (Full)** on a **16-core CPU** without sacrificing reliability:

1. **Deterministic Spine (Runs Unconditionally First):**
   - **Pre-split triage** drops missing-label rows (logging attrition and checking missingness correlation), normalizes sentinel strings to `NaN`, extracts exact feature-row hashes (`xxhash64`) to group duplicates, parses dates into relative numerical/cyclical features, and screens for deterministic post-outcome leakage inside training splits.
   - **Leak-free split engine** selects between Temporal Walk-Forward, Entity `StratifiedGroupKFold`, or Duplicate-Cluster `StratifiedGroupKFold` (defaulting to 5 folds; dynamically adapting inner CV when rare classes have `n_c < 5`). For datasets with `N >= 5,000` and `min_c n_c >= 10`, a **15% Locked Vault Split** is sequestered before any modeling or LLM feedback; on smaller or ultra-rare-class datasets, **Leave-One-Fold-Out (LOFO) Out-Of-Fold Selection** provides post-selection debiasing at `1x` K-fold cost.
   - **Core contender portfolio** evaluates on identical folds:
     - **Demo Mode (≤ 60s target):** `DummyClassifier` (`most_frequent` + `stratified`), `DecisionTreeClassifier(max_depth=8, class_weight="balanced")`, `LogisticRegression` (L2, `class_weight="balanced"`), **Incumbent Balanced LightGBM**, **Plain-Mode CatBoost** (`auto_class_weights="SqrtBalanced"`, native `cat_features` and `text_features`, time-capped at 20s), plus cross-fitted temperature calibration and post-hoc class multipliers. Profiler and Packager run asynchronously or under tight 5s timeouts; Modeler and Evaluator LLM calls are skipped so compute goes to trees rather than network latency.
     - **Full Mode (≤ 480s target):** Adds Profiler semantic schema enrichment + declarative feature candidates, a 3-configuration **Zero-Shot GBDT Portfolio** ([Salinas & Erickson, 2024](https://arxiv.org/abs/2311.02971); [Erickson et al., 2025](https://arxiv.org/abs/2506.16791)) across LightGBM and CatBoost (`Balanced` vs `SqrtBalanced`), **Conditional TabICLv2** ([Qu et al., 2025](https://arxiv.org/abs/2502.05564); [Qu et al., 2026](https://arxiv.org/abs/2602.11139)) gated strictly to `N_train <= 5,000` and `K <= 10` on CPU, **Evaluator 1-Step Refinement** on structured confusion/error slices, time-bounded Optuna tuning on the top GBDT family, **Caruana Greedy OOF Ensembling** ([Caruana et al., 2004](https://doi.org/10.1145/1015330.1015432)) promoted only if lift `>= +0.005` Macro-F1, and full self-testing artifact packaging.

### 1.2 Evidence Matrix: Published Findings vs. Hypotheses to Verify Locally

| Architectural Choice | Published Primary Evidence | What We Still Must Verify on Your Datasets |
| :--- | :--- | :--- |
| **GBDTs (LightGBM + CatBoost) as CPU core** | Tree ensembles remain the Pareto-optimal CPU family on medium/large heterogeneous tables due to irregular decision boundaries and rotational non-invariance ([Grinsztajn et al., NeurIPS 2022](https://arxiv.org/abs/2207.08815); [TabArena, NeurIPS 2025](https://arxiv.org/abs/2506.16791)). | Exact 16-core CPU wall-clock of 5-fold `Plain` CatBoost on the 64k × 16-class retail dataset (`K=16` trains 16 trees/iteration) and its Macro-F1 delta vs. Balanced LightGBM (0.96). |
| **Zero-shot portfolio + Caruana OOF ensemble before heavy HPO** | Small curated portfolios + greedy post-hoc OOF ensembling outperform single-family HPO at small time budgets with `< 1s` ensemble fit time ([AutoGluon, 2020](https://arxiv.org/abs/2003.06505); [TabRepo, 2024](https://arxiv.org/abs/2311.02971); [Caruana et al., 2004](https://doi.org/10.1145/1015330.1015432)). | Whether a 2-model LightGBM + CatBoost blend clears the `+0.005` Macro-F1 complexity hurdle on Retail 64k and OpenML Adult/Car. |
| **Gate TabICLv2 / TabPFN v2 strictly to `N <= 5,000, K <= 10` on CPU; exclude TabPFN v2.5+ from commercial builds** | TabPFN v2 excels at `N <= 10,000, d <= 500, K <= 10` ([Hollmann et al., *Nature* 2025](https://doi.org/10.1038/s41586-024-08328-6)), but CPU limits default to 5,000 rows (`PriorLabs/TabPFN`) and v2.5+ weights carry non-commercial restrictions ([arXiv:2511.08667](https://arxiv.org/abs/2511.08667)). TabICL/v2 uses permissive BSD-3-Clause weights ([soda-inria/tabicl](https://github.com/soda-inria/tabicl)) and runs ~5x faster than TabPFN v2, yet still scales quadratically on CPU. | 16-core CPU wall-clock and Macro-F1 of `TabICLv2` on OpenML Car (1,728 rows, 4 classes) and Synthetic Gauntlet (3,000 rows) inside an 8-minute total budget. |
| **Keep class weights in tree training + add cross-fitted calibration & post-hoc multipliers** | Post-hoc logit adjustment optimizes balanced error when posteriors are well-estimated ([Menon et al., ICLR 2021](https://arxiv.org/abs/2007.07314)), and thresholding maximizes F1 ([Lipton et al., 2014](https://arxiv.org/abs/1402.1892)). However, unweighted GBDT split gain ignores tiny minority classes; conversely, `1/n_c` weights distort probabilities and over-amplify 3-row classes. | Whether `SqrtBalanced` (`alpha=0.5`) + calibrated post-hoc multipliers beats raw `class_weight="balanced"` (`alpha=1.0`) on Retail 64k (where unweighted collapsed to 0.13) and on the 3-row gauntlet class. |
| **Pooled OOF (`CV_agg`) + LOFO / Vault debiasing** | Averaging per-fold F1 is statistically biased under severe class imbalance ([Forman & Scholz, 2010](https://doi.org/10.1145/1882471.1882479)), and un-nested AutoML selection inflates CV estimates ([Cawley & Talbot, JMLR 2010](https://jmlr.org/papers/v11/cawley10a.html)). | Magnitude of selection optimism between raw 5-fold OOF and Locked-Vault / LOFO Macro-F1 across your four datasets. |
| **Concentrate LLM spend on Profiler, Evaluator, and Packager; demote Modeler** | LLM feature engineering and profiling yield gains **only** when semantic column names/descriptions exist and Python validates CV lift; stripping semantics collapses gains ([CAAFE, NeurIPS 2023](https://arxiv.org/abs/2305.03403); [arXiv:2606.15314](https://arxiv.org/abs/2606.15314)). Public OpenML tables also suffer LLM pretraining memorization ([Silvestri et al., 2025](https://arxiv.org/abs/2510.20351)). | Net Macro-F1 lift, leakage-flag precision/recall, and latency cost of each agent with vs. without data dictionaries on non-public schemas (Retail 64k + renamed Gauntlet). |

---

## 2. System Architecture Diagram (Deliverable 2)

```mermaid
flowchart TD
    subgraph Inputs["Local CLI Inputs"]
        CSV["Raw CSV Dataset (Stays 100% Local)"]
        DD["Optional Data Dictionary (JSON / YAML)"]
        CFG["CLI Flags: --mode demo (60s) or full (480s)"]
    end

    CSV --> ING["1. Deterministic Ingestion & Triage (Python)"]
    DD --> ING
    CFG --> ING

    ING --> LBL["Drop Missing Labels + Audit Attrition & Sentinel NaNs"]
    LBL --> DUP["Hash Canonical Features (xxhash64) + Flag Exact/Conflicting Duplicates"]
    DUP --> AGG["Compute Safe Aggregates, Type Profiles & Train-Only Leakage Stats"]

    subgraph PrivacyFirewall["Privacy Firewall (Aggregates, Headers, Dict & Eval Summaries Only)"]
        P_LLM["Agent 1: Profiler LLM (Types, Leakage Flags, DSL Features)"]
        M_LLM["Agent 2: Modeler LLM (Full Mode Only: Search Space Pruning)"]
        E_LLM["Agent 3: Evaluator LLM (Full Mode Only: 1 Refinement from OOF Confusion)"]
        PK_LLM["Agent 4: Packager LLM (Model Card Narrative from Verified Metrics)"]
    end

    AGG --> P_LLM
    DD --> P_LLM
    P_LLM -->|Timeout / Invalid JSON / Reject| P_FB["Deterministic Schema & Leakage Rules"]
    P_LLM -->|Validated Pydantic Plan| SPLIT["2. Split & Vault Engine (Python)"]
    P_FB --> SPLIT

    SPLIT -->|Temporal Col + Drift / Dict| TS["Expanding Walk-Forward + Embargo Split"]
    SPLIT -->|Entity Key Detected| GRP["StratifiedGroupKFold (by entity_id)"]
    SPLIT -->|Default IID + Duplicates| DGRP["StratifiedGroupKFold (by dup_cluster_id)"]

    TS --> VAULT["Sequester 15% Vault (if N >= 5000 & min_n >= 10) else LOFO OOF Mode"]
    GRP --> VAULT
    DGRP --> VAULT

    VAULT --> FOLD["3. Strict Inside-Fold Pipeline (Impute, skrub/Text, Cross-Fit TargetEncode, Inner Early-Stop)"]

    AGG --> M_LLM
    M_LLM -->|Timeout / Fallback / Demo Mode| PORT["Deterministic Core Portfolio"]
    M_LLM -->|Validated Budget Hints| PORT
    FOLD --> PORT

    subgraph Contenders["4. Same-Fold Contender Execution (16-Core CPU)"]
        BASE["Baselines: Dummy + Balanced DecisionTree + Balanced LogisticRegression"]
        INC["Incumbent: Balanced LightGBM (Default + Zero-Shot Variants)"]
        CAT["Challenger: CatBoost Plain CPU (Balanced / SqrtBalanced + Native Text/Cat)"]
        TFM["Conditional Challenger: TabICLv2 (Only Full Mode & N <= 5000 & K <= 10)"]
    end

    PORT --> BASE
    PORT --> INC
    PORT --> CAT
    PORT --> TFM

    BASE --> OOF["Pooled OOF Probabilities + Confusion Matrix + Weakest-Class Metrics"]
    INC --> OOF
    CAT --> OOF
    TFM --> OOF

    OOF -->|Full Mode Summary| E_LLM
    E_LLM -->|1 Validated DSL Refinement| REF["Run Single Challenger Refinement on Same Inner Folds"]
    E_LLM -->|No Gain / Timeout / Demo Mode| POST["5. Cross-Fitted Calibration + Post-Hoc Decision Multipliers + Caruana Ensemble"]
    REF -->|Keep Only if Inner OOF Improves| POST

    POST --> GATE{"6. Deterministic Quality Gate (Vault / LOFO)"}
    GATE -->|Pass All Checks & Ensemble Lift >= +0.005| PROM_ENS["Promote Calibrated Ensemble"]
    GATE -->|Pass Checks, Single Model Best| PROM_SNG["Promote Best Single Calibrated Model"]
    GATE -->|Challenger Fails Gate / Regresses Tail| PROM_INC["Fallback 1-2: Promote Deterministic Balanced LightGBM Incumbent"]
    GATE -->|GBDT Fails Sanity| PROM_LIN["Fallback 3: Promote Balanced Linear / Tree Baseline"]
    GATE -->|All Fail Dummy or Pure Leakage| ABORT["Abort Build (Exit Non-Zero + Diagnostic Report)"]

    PROM_ENS --> PKG["7. Reproducible Package Builder (Native .txt/.cbm + skops + uv.lock)"]
    PROM_SNG --> PKG
    PROM_INC --> PKG
    PROM_LIN --> PKG

    PKG --> TEST{"Mandatory Pytest Suite: NaNs, Unseen Cats, Schema, Latency"}
    TEST -->|Fail| PROM_INC
    TEST -->|Pass| PK_LLM
    PK_LLM -->|Numeric Cross-Check Pass| OUT["Exported Local Inference Project + Verified MODEL_CARD.md"]
    PK_LLM -->|Timeout / Hallucinated Number| OUT_FB["Deterministic Template MODEL_CARD.md"]
```

---

## 3. Production Workflow from Ingestion through Deployment (RQ1)

### 3.1 End-to-End Stage Specification & Edge-Case Handling

Every dataset passes through seven deterministic Python stages. Raw data never leaves local memory/disk; any transformation that learns parameters (`medians`, vocabularies, target statistics, SVD axes, calibration temperatures, threshold multipliers) is fitted strictly inside training folds.

| Data Challenge | Deterministic Detection Rule | Production Handling (Pre-Split vs. In-Fold) |
| :--- | :--- | :--- |
| **Missing Labels (`y` is null/empty)** | Check `y.isna()` or whitespace/sentinel strings (`""`, `"null"`, `"NA"`) at ingestion before feature inspection. | **Drop before splitting**; never impute `y`. Save row indices to `quarantined_unlabeled.parquet` for optional post-training inference. Fit a quick diagnostic stump predicting `is_label_missing` from `X`; if ROC-AUC `> 0.70`, emit a `NON_RANDOM_LABEL_ATTRITION` warning in the Model Card. |
| **Missing Feature Values (`X` nulls & sentinels)** | Normalize case-insensitive tokens (`"?"`, `"n/a"`, `"nan"`, `"none"`, `""`) and numeric sentinels (e.g., `-999`, `999999` when isolated `> 5` IQR below/above bulk distribution) to `np.nan`. | **GBDTs (LightGBM, CatBoost):** Pass native `NaN` directly (routed to optimal default child during split finding; [LightGBM Docs](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html)). **Linear / TabICLv2 branches:** Inside each fold, fit median (`numeric`) / `"__MISSING__"` (`categorical`) imputation + `MissingIndicator(features="missing-only")` so informative missingness is preserved. |
| **Unseen Categories at Inference** | Expected on every categorical/string column; explicitly stress-tested prior to export. | **LightGBM:** Freeze per-fold category-to-int dictionary `0..V-1`; map unknown inference tokens to `np.nan` (LightGBM's documented unseen-category path; [LightGBM Docs](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html)). **CatBoost:** Pass string tokens; unseen values map natively to training prior constants ([CatBoost Docs](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic)). **Linear:** `OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)` groups rare training tail (`< 1%`) into an infrequent bucket so unseen inference categories behave like learned rare categories rather than all-zero dead weights! |
| **Free Text Columns** | String column where median whitespace token count `>= 3` OR median char length `> 35` with uniqueness ratio `> 0.20`. | **Demo (60s):** Inside fold, `TfidfVectorizer(ngram_range=(1,2), max_features=2500, sublinear_tf=True)` + `TruncatedSVD(n_components=24)` + basic lexical stats (char length, word count, digit ratio). **Full (8m):** Feed raw strings directly into CatBoost `text_features` (online `BoW` + `BM25` + `NaiveBayes` extractors on CPU; [CatBoost Text Docs](https://catboost.ai/docs/en/features/text-features)) AND feed `skrub.StringEncoder(n_components=30)` ([skrub](https://github.com/skrub-data/skrub)) or cross-fitted Ridge OOF class logits into LightGBM. |
| **High-Cardinality Categoricals (`> 50` levels)** | String/categorical column with `50 < V <= 0.95 * N` (columns with `V > 0.98 * N` and flat frequency=1 are dropped as row IDs unless flagged as entity group keys). | **CatBoost:** Native Ordered Target Statistics (`one_hot_max_size=16`). **LightGBM:** Native Fisher histogram sorting (`min_data_per_group=50`, `cat_smooth=20.0`) supplemented in Full mode by `skrub.MinHashEncoder(n_components=24)` ([Cerda & Varoquaux, 2022](https://arxiv.org/abs/1907.01860)) for dirty/typo-prone strings or `sklearn.preprocessing.TargetEncoder(cv=5, smooth="auto")` when `K <= 10` (capped when `K > 10` because multiclass `TargetEncoder` expands each column into `K` features; [scikit-learn Docs](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html)). |
| **Integer-Coded Categories** | Integer column (`all(x == floor(x))`) with `V <= 50`, leading-zero strings, known code widths (e.g., 5-digit ZIP, 4-digit MCC), or non-ordinal code jumps (`1, 2, 3, 99`). | Without a dictionary: if `V <= 30`, create **dual features** for GBDTs (raw numeric column + categorical-typed copy) and one-hot encode in the Linear branch so neither ordinal order nor nominal identity is lost. If Profiler + data dictionary confirm nominal identity, drop the numeric view to block spurious ordinal splits. |
| **Dates & Timestamps** | Parseable ISO-8601 / common date formats on `>= 90%` of non-null values, or epoch range `1970..2035`. | Extract calendar features (`month`, `day_of_week`, `hour`, cyclical sin/cos pairs), missingness flags, and **pairwise elapsed-time deltas** (`col_A - col_B` in days) across all date pairs. **Drop raw monotonic epoch timestamps** by default in IID deployments (prevents memorizing temporal label drift that breaks tomorrow's predictions) and trigger temporal-split evaluation. |
| **Duplicates (Exact & Conflicting)** | Compute `dup_cluster_id = xxhash64(canonical_X_row)` prior to splitting. Separate exact `(X, y)` duplicates from conflicting `(X, y_1 != y_2)` rows. | **Conflicting `(X)` duplicates:** Keep all rows (their empirical ratio defines the true aleatoric posterior `P(y|x)`), and pass `dup_cluster_id` as `groups` to `StratifiedGroupKFold` so identical `X` **never** crosses train/val boundaries. **Exact `(X, y)` duplicates:** If `exact_dup_rate > 5%` and no entity/event timestamp exists (classic ETL join bug or synthetic duplicate injection), deduplicate *within* training folds or deduplicate globally only if data dictionary specifies unique entities; **always** keep cluster-grouped splits so validation metrics cannot be inflated by memorized clones ([Kapoor & Narayanan, 2023](https://doi.org/10.1016/j.patter.2023.100804)). |
| **Rare Classes (e.g., 3-Row Class)** | Audit `n_c` per class after dropping missing labels. Flag `n_c == 1` (`UNVALIDATABLE_SINGLETON`) and `2 <= n_c < K_folds` (`SUB_FOLD_RARE`). | **Never oversample/SMOTE before splitting.** For `n_c == 1`: warn prominently; keep in training folds only and exclude from macro-F1 denominator with explicit `UNVERIFIED_CLASS` badge (or merge only if dictionary defines a hierarchy). For `2 <= n_c < K_folds` (e.g., **3-row class in 5-fold CV**): lock `classes_ = np.arange(K)` across all estimators; dynamically reduce inner CV (`cv = min(5, max(2, min_train_n_c))`) or bypass inner CV via smoothed Laplace priors for classes with `< 2` inner rows so `TargetEncoder` and `CalibratedClassifierCV` never crash; score primary Macro-F1 on **pooled OOF predictions (`CV_agg`)** ([Forman & Scholz, 2010](https://doi.org/10.1145/1882471.1882479)). |
| **Suspected Post-Outcome Leakage** | **Layer 1 (Python, Train-Fold Only):** Depth-2 stump 3-fold OOF score per single feature (`Macro-F1 > 0.92`, `NMI(X_j; Y) > 0.85`, or single-null-indicator precision `> 0.98` on a specific class), plus row-index target correlation. **Layer 2 (Profiler LLM):** Semantic causal direction (`refund_amt`, `resolution_code`). | Columns marked `available_at_inference: false` in a data dictionary are **dropped immediately**. Columns flagged by Layer 1 + Layer 2 (`HIGH_CONFIDENCE_LEAKAGE`, such as planted post-outcome columns in the Synthetic Gauntlet) are **quarantined automatically** unless `--allow-suspected-leakage` is passed, while Python logs both the pre-quarantine and post-quarantine CV scores in `leakage_audit.json` so the user sees exact proof of why Macro-F1 dropped. Statistically strong features *without* semantic leakage signals (`AMBIGUOUS_HIGH_SIGNAL`) are retained with a prominent Model Card audit alert. |

### 3.2 What Changes When a Data Dictionary Is Supplied

Supplying an optional structured dictionary (`schema.json` / `dictionary.yaml` / Markdown table parsed into canonical schema) upgrades heuristic guesses into hard deterministic constraints:

| Workflow Decision | Without Data Dictionary (Heuristic + Statistical Mode) | With Data Dictionary Supplied (Contract-Enforced Mode) |
| :--- | :--- | :--- |
| **Post-Outcome Leakage** | Relies on univariate stump score (`NMI > 0.85`), null-indicator correlation, and column-name heuristics; subtle partial leaks (`0.65` AUC post-event fees) can slip through. | Columns annotated `availability: post_outcome` or timestamped after `prediction_time_col` are **deterministically excluded** regardless of univariate score; legitimate strong predictors annotated `availability: pre_outcome` are protected from false-positive quarantine. |
| **Integer-Coded Categories** | Dual-encoded (numeric + categorical) when `V <= 30`, leaving high-cardinality integer codes (`store_id` with 800 ints) at risk of numeric ordering unless distribution tests trigger. | Explicit `semantic_type: nominal_code | ordinal | quantity` routes nominal integer IDs strictly to categorical/target encoders and preserves defined ordinal ranks (`low < med < high`). |
| **Unseen Category Vocabulary** | Vocabulary knows only levels observed in `train.csv`; unseen valid domain codes fall back to `NaN` / global prior. | Pre-registers full `allowed_values` domain (e.g., all 16 product lines or ISO region codes), distinguishing *valid unseen rare codes* from *corrupt schema drift* at inference time. |
| **Validation Split Selection** | Infers entity keys and timestamps via cardinality/drift heuristics; asks user or defaults conservatively. | Explicitly binds `entity_id_col` (`StratifiedGroupKFold`) and `event_timestamp_col` + `horizon` (purged walk-forward split). |
| **LLM Feature Engineering (Profiler/Evaluator)** | Minimal gain on opaque headers (`col_12`, `amt_b`); disabled or restricted to generic date/row-null aggregations ([CAAFE, 2023](https://arxiv.org/abs/2305.03403)). | Unlocks domain-grounded ratios, differences, and unit normalizations (`spend_30d / tenure_days`), validated by inner-CV lift. |
| **Rare-Class Policy** | Treats a 3-row class as an atomic target (`SUB_FOLD_RARE`). | Can apply user-authorized `parent_class` rollups or class-specific business cost notes in the Model Card. |

### 3.3 Reproducible Local Inference Package & Mandatory Verification Tests

Every completed run writes a self-contained directory (`dist/<run_id>/`):

- `model/` — Pickle-free model weights where supported: native LightGBM `.txt` (`Booster.save_model`) and/or CatBoost `.cbm` (`CatBoostClassifier.save_model`), plus [`skops.io`](https://github.com/skops-dev/skops) serialized preprocessing/calibration graph (avoiding arbitrary `pickle` code execution; falls back to SHA-256 checksummed `joblib` only when optional TabICLv2 is active).
- `feature_plan.json` & `decision_rule.json` — Exact input column schema, dtypes, sentinel normalization rules, category vocabularies, calibration parameters, and post-hoc class multipliers `m_0..m_{K-1}`.
- `pyproject.toml` & `uv.lock` (plus pinned `requirements.lock`) — Exact Python and package versions (`lightgbm==...`, `catboost==...`, `scikit-learn==...`, `skrub==...`).
- `metrics.json`, `confusion_matrix.csv`, `leakage_audit.json`, and `MODEL_CARD.md`.
- `predict.py` — Standalone CLI/library entrypoint (`predict_proba(df)` and `predict(df)`).
- `tests/test_inference_contract.py` — **Executed automatically via `pytest` before the CLI declares success**:
  1. **All-Missing & Partial-Missing Test:** Mutates a synthetic schema-compliant batch so every feature column contains `NaN`, `None`, and sentinel strings (`"?"`, `""`), asserting zero exceptions, finite probabilities summing to `1.0 ± 1e-6`, and valid class labels.
  2. **Unseen Category Stress Test:** Injects `"__UNSEEN_CATEGORY_XYZ__"` into every string/categorical column and out-of-range integer `9999999` into every integer-coded categorical column, asserting graceful fallback without `KeyError`/`ValueError`.
  3. **Column-Order & Extra-Column Invariance Test:** Permutes column order and appends an unexpected extra column, verifying identical predictions (`max |Δp| < 1e-7`) and explicit `SchemaError` when a required column is missing.
  4. **Single-Row vs. Batch Consistency & Latency Test:** Asserts row-1 prediction is identical whether scored as `df.iloc[[0]]` or `df.iloc[:64]` (catches batch-dependent normalization bugs!) and verifies 1,000-row CPU latency `< 100 ms` for GBDT packages.

---

## 4. Contender Model Shortlist & Primary-Source Audit (RQ2)

### 4.1 Model Comparison Matrix (Verified Primary Sources)

| Contender | Role in Pipeline | License (Code & Weights) | 16-Core CPU Suitability & Dataset Limits | Native Categorical, Missing & Text Support | Local Packaging & Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`DummyClassifier` (`most_frequent`, `stratified`)** | Floor sanity check (Demo + Full) | **BSD-3-Clause** ([scikit-learn](https://github.com/scikit-learn/scikit-learn)) | `< 0.05s`; unlimited rows/classes. | Ignores `X`. | Zero extra deps (`scikit-learn`). |
| **`DecisionTreeClassifier` (`max_depth=8, balanced`)** | Fast axis-aligned reference & leakage canary (Demo + Full) | **BSD-3-Clause** ([scikit-learn](https://github.com/scikit-learn/scikit-learn)) | `< 1s` on 64k rows; supports `NaN` natively in modern `scikit-learn`. | Needs ordinal/one-hot/target encoding upstream; no native text. | Tiny (`skops` safe). |
| **Regularized `LogisticRegression` (`L2, balanced`)** | Smooth linear/additive baseline & text-TFIDF partner (Demo + Full) | **BSD-3-Clause** ([scikit-learn](https://github.com/scikit-learn/scikit-learn)) | `0.5–4s` on 64k rows with `lbfgs`/`saga`; strong on high-dim sparse TF-IDF. | Requires impute + `MissingIndicator` + `OneHotEncoder(min_frequency=0.01)` + `StandardScaler` inside fold. | Tiny (`< 5 MB`, `skops` safe). |
| **`LightGBM` (`LGBMClassifier`)** | **Incumbent** & primary fast GBDT workhorse (Demo + Full) | **MIT** ([microsoft/LightGBM](https://github.com/microsoft/LightGBM/blob/master/LICENSE)) | **Best CPU speed:** GOSS/EFB histograms ([Ke et al., 2017](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)) train 5-fold 64k × 16-class in `~15–45s` on 16 cores. Scales to millions of rows. | Native `NaN` & integer categoricals (Fisher split; unseen mapped to `NaN`, [LightGBM Docs](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html)). Needs external text vectorizer (`TF-IDF+SVD` / `skrub`). | Lightweight wheel (`~15 MB`), pickle-free `.txt` export. |
| **`CatBoost` (`CatBoostClassifier`)** | **Primary Challenger** & structural ensemble partner (Demo capped + Full) | **Apache-2.0** ([catboost/catboost](https://github.com/catboost/catboost/blob/master/LICENSE)) | Oblivious trees ([Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)). Note: `Ordered` boosting is slow on 16-class CPU; **`boosting_type="Plain"`** (CatBoost's multiclass default) runs 3–6x faster on 16 cores while keeping symmetric trees + target stats. Fast `< 1ms` C++ inference. | **Best-in-class:** Native high-card `cat_features` (unseen → prior), native `NaN`, and **native CPU `text_features`** (`BoW`, `BM25`, online `NaiveBayes`; [CatBoost Docs](https://catboost.ai/docs/en/features/text-features)). | Wheel `~65 MB`; pickle-free `.cbm`/`.json` export. |
| **`TabICLv2` (`TabICLClassifier`)** | **Small-Data Tabular Foundation Challenger** (Full Mode only, gated) | **BSD-3-Clause** for **both code & weights** ([soda-inria/tabicl](https://github.com/soda-inria/tabicl); [arXiv:2602.11139](https://arxiv.org/abs/2602.11139)) | Pretrained up to **10 classes** natively (uses hierarchical/mixed-radix subproblems for `K > 10`, multiplying forward passes) and `d <= 2,000`. GPU scales to 500k rows, **but CPU scales as `O(N^2 d + N d^2)`** (`~1–3s` at 1k rows, `~20–60s/fold` at 5k–10k rows; prohibitive at 64k × 16 classes on CPU). | Handles numeric, categorical, and missing values internally; no HPO needed. Requires **pre-cached local checkpoint** (`TABICL_CACHE_DIR`) so air-gapped runs do not fetch from Hugging Face. | Heavy optional `[tfm]` extra: requires `torch` CPU (`~250–800 MB`) + `~110 MB` weights. |
| **`TabPFN` (`v2` vs. `v2.5 / v3+`)** | **Optional Research Benchmark Only** (Excluded from default commercial build) | Code: **Apache-2.0** ([PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)). **v2 weights:** Prior Labs License (Apache-2.0 + attribution). **v2.5 / v3+ weights:** **Non-Commercial License** + interactive token prompt ([arXiv:2511.08667](https://arxiv.org/abs/2511.08667)). | v2 trained strictly for `N <= 10,000, d <= 500, K <= 10` ([Hollmann et al., *Nature* 2025](https://doi.org/10.1038/s41586-024-08328-6)). Library blocks CPU runs `> 5,000` rows by default (`TABPFN_ALLOW_CPU_LARGE_DATASET`) and runs ~5x slower than TabICL on CPU ([arXiv:2502.05564](https://arxiv.org/abs/2502.05564)). | Handles `NaN` and categoricals natively within `N <= 5,000, K <= 10`, but requires `many_class` ECOC/hierarchical wrapper on 16-class datasets. | **License & token blocker** for v2.5+; heavy `torch` dependency; slow CPU batch inference. |

> [!WARNING]
> **Critical Deployment Finding on Tabular Foundation Models:** Your flagship retail dataset (**64,000 rows, 16 classes, 16-core CPU, 8-minute cap**) exceeds **all three** native TabPFN v2 pretraining bounds simultaneously (`N > 10,000`, `K > 10`, CPU-only), and TabPFN v2.5+ checkpoints carry non-commercial weight restrictions plus first-run authentication prompts. Therefore, **TabICLv2** (`BSD-3-Clause`) is the right default local foundation contender—and Python should gate it strictly behind `mode == "full" and N_train <= 5000 and n_classes <= 10` (where it directly benefits OpenML Car at 1,728 rows / 4 classes and 3,000-row tables) unless a local CUDA GPU is present.

### 4.2 When Ensembles Justify Their Added Cost

Published evidence from [AutoGluon (Erickson et al., 2020)](https://arxiv.org/abs/2003.06505), [TabRepo (Salinas & Erickson, 2024)](https://arxiv.org/abs/2311.02971), and [TabArena (Erickson et al., 2025)](https://arxiv.org/abs/2506.16791) shows two critical facts:
1. **Multi-layer stacking (`L2/L3`) is too expensive** for an 8-minute CPU budget on 16-class data and complicates reproducible packaging.
2. **Post-hoc Caruana Greedy Ensemble Selection** ([Caruana et al., ICML 2004](https://doi.org/10.1145/1015330.1015432))—forward stepwise selection with replacement for `T = 25` iterations over **already-computed cross-fitted OOF probability matrices** from heterogeneous families (LightGBM leaf-wise trees + CatBoost symmetric trees + regularized LogisticRegression + TabICLv2 when eligible)—takes **< 0.5 seconds of CPU time** and zero extra model fits.

**Ensemble Promotion Rule:** Cap active ensemble members at **`<= 3` models** (dropping any member with weight `< 0.10` and renormalizing), and promote the ensemble over the best single model **only if** held-out/LOFO Macro-F1 improves by **`>= +0.005`** (and inference latency remains `< 100 ms / 1,000 rows`). Otherwise, ship the single best model to keep deployment dependencies minimal.

---

## 5. Validation Splits, Fold Hygiene & Post-Selection Estimation (RQ3)

### 5.1 Automated Split Selection Protocol

Python owns split selection deterministically (overridable via `--split-strategy`):

1. **Temporal Split (`ExpandingWalkForwardSplit` + Optional Embargo):**
   - *Triggered when:* Data dictionary marks `event_timestamp` + prospective deployment, OR a parsed timestamp column has `< 5%` missingness AND an out-of-time indicator classifier achieves ROC-AUC `> 0.80` with target class-prior drift `JSD > 0.05` across time quartiles.
   - *Design:* Sort by timestamp; reserve the final 15% chronological block as the Locked Vault; run 3–5 expanding-window folds on the first 85% with a configurable embargo gap (when dictionary specifies label maturation lag, e.g., 30-day churn/chargeback window). **Guardrail:** Verify that all classes present in validation windows appear in the initial training window; if new classes appear mid-timeline (e.g., newly launched retail categories), warn and restrict temporal origin to post-launch or fall back to stratified group CV if deployment is retrospective.
2. **Entity-Grouped Split (`StratifiedGroupKFold`):**
   - *Triggered when:* Data dictionary declares `entity_id` (`customer_id`, `patient_id`, `order_id`), OR a column exhibits `1.5 <= N / V <= 50` with significantly higher within-group than between-group feature similarity.
   - *Design:* `sklearn.model_selection.StratifiedGroupKFold(n_splits=5)` keeps all rows of an entity in the same fold while balancing class proportions ([scikit-learn Docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)).
3. **Default IID Split — Duplicate-Cluster `StratifiedGroupKFold`:**
   - *Always used instead of plain `StratifiedKFold`:* Group by `dup_cluster_id = xxhash64(canonical_X)`. When all rows are unique, `StratifiedGroupKFold` behaves identically to `StratifiedKFold`; when duplicates exist (as in your Synthetic Gauntlet), every exact or conflicting duplicate cluster stays strictly inside either train or validation.

### 5.2 Keeping All Learning Strictly Inside Training Folds

A common subtle leak in GBDT AutoML is passing `(X_val_outer, y_val_outer)` into `eval_set` for **early stopping** (`n_estimators`), and then using that *same* outer fold to pick models, tune thresholds, and report CV Macro-F1. To eliminate all four leakage vectors inside each outer fold `k`:

1. **Inner Early-Stopping Carve-Out:** Inside `Train_k` (80% of dev data), carve out a stratified/group-respecting 12.5% **early-stopping sub-split** (`SubTrain_k`, `StopVal_k`) used *solely* to halt LightGBM/CatBoost boosting iterations (`early_stopping_rounds=50`). Refit or retain the stopped booster and predict once on untouched `OuterVal_k`.
2. **Encapsulated `ColumnTransformer` + Cross-Fitted Supervised Steps:** Fit sentinel normalizers, imputers, `TfidfVectorizer` + `TruncatedSVD`, `skrub` encoders, variance/collinearity filters, and `TargetEncoder(cv=inner_cv)` exclusively on `Train_k`.
3. **Rare-Class Inner-CV Protection (`n_c < K_folds`):** When `Train_k` contains a class with `< 5` samples (e.g., 2 rows of a 3-row class), `inner_cv` dynamically steps down (`cv=2`) or falls back to closed-form empirical-Bayes Laplace smoothing `(count_{x,c} + m * pi_c) / (count_x + m)` so inner folds never lose a class dimension.
4. **Cross-Fitted Calibration & Thresholding:** Fit temperature scaling / `CalibratedClassifierCV` and multiclass multipliers on OOF predictions *within* the training folds—never on the evaluation fold being scored.

### 5.3 Honest Performance Estimation After Automated Selection

Per [Cawley & Talbot (JMLR 2010)](https://jmlr.org/papers/v11/cawley10a.html), taking `max_m CV(model_m)` across contenders, HPO trials, ensembles, threshold tuners, and an LLM Evaluator refinement introduces upward selection bias. Full `5 x 5` nested CV costs `25x` training time and breaks an 8-minute CPU budget on 64,000 × 16 classes. Instead, use a **size-adaptive two-tier protocol**:

- **Regime A (`N >= 5,000` AND `min_c n_c >= 10` — e.g., Retail 64k, OpenML Adult 48.8k):**
  - Partition `85% Dev / 15% Locked Vault` upfront using the chosen group/temporal/stratified splitter.
  - Run all 5-fold CV, HPO, Evaluator LLM inspection, Caruana ensembling, and multiplier tuning **exclusively on the 85% Dev set**.
  - Evaluate the final selected pipeline (as a 5-fold Dev OOF-bagged ensemble or refit pipeline) **once on the 15% Locked Vault** to report unbiased post-selection generalization and enforce the Quality Gate.
- **Regime B (`N < 5,000` OR `min_c n_c < 10` — e.g., OpenML Car 1.7k, Synthetic Gauntlet with 3-row class):**
  - A 15% holdout would leave `0` validation rows of a 3-row class. Instead, run **5-fold Outer CV with Leave-One-Fold-Out (LOFO) Post-Hoc Selection**:
    - Each contender produces out-of-fold probability matrix `P^{(m)}` across the 5 outer folds.
    - To evaluate the *entire selection + calibration + ensembling + multiplier-tuning rule* without `5 x 5` tree refitting, for each outer fold `k in {1..5}`, select the winning contender(s), fit Caruana weights, fit temperature scaling, and optimize class multipliers using **only `OOF_{j != k}`** (the other 4 folds), then emit final predictions on `Fold_k`.
    - Pooling those held-out `Fold_k` predictions (`CV_agg`) yields an unbiased post-selection estimate for model choice, ensembling, and threshold tuning at **`1.0x` 5-fold compute cost**. (If the Evaluator LLM runs in Regime B, restrict its prompt summary to `OOF_{1..4}` and hold `Fold_5` blind to the LLM, or cap Evaluator to `<= 1` candidate so selection degrees of freedom stay minimal.)

---

## 6. Model Choice Under Imbalance, Calibration & Quality Gate (RQ4)

### 6.1 Primary Metric, Diagnostic Suite & Uncertainty Quantification

- **Primary Selection Metric — Pooled OOF Macro-F1 (`CV_agg`):** Sum confusion matrices `C = sum_{k=1}^K C^{(k)}` across all out-of-fold predictions and compute unweighted Macro-F1 across classes:
  $$F_{1,\text{macro}} = \frac{1}{K} \sum_{c=1}^{K} \frac{2 \, \text{TP}_c}{2 \, \text{TP}_c + \text{FP}_c + \text{FN}_c}$$
  As proven by [Forman & Scholz (2010)](https://doi.org/10.1145/1882471.1882479), pooled OOF Macro-F1 eliminates severe small-sample nonlinear downward/zero-division bias when rare classes have `0` or `1` rows per fold. Report per-fold mean `± SD` alongside pooled Macro-F1 as a stability diagnostic.
- **Mandatory Companion Reports:**
  - **Balanced Accuracy** (`(1/K) * sum_c Recall_c`), **Micro-F1 / Accuracy**, **Multiclass Log-Loss**, and **Top-Label ECE** (Expected Calibration Error, 15 quantile bins).
  - **Per-Class Table:** Precision, Recall, F1, Support `n_c`, Predicted Count `\hat{n}_c`, plus summary scalars **Weakest-Class F1** (`min_c F_{1,c}` over viable classes `n_c >= 5`), **Absolute Weakest-Class F1** (all classes), and **Bottom-3 Class Mean F1**.
  - **Confusion Diagnostics:** Raw and row-normalized `K x K` confusion matrices plus the **Top-5 Off-Diagonal Confused Class Pairs** `(true=a, pred=b, count, rate)` (fed as aggregate summary to the Evaluator & Packager).
- **Uncertainty Estimation:**
  1. **Paired Cluster/Stratified Bootstrap 95% CI (`B = 1,000` resamples on OOF predictions):** Resample `dup_cluster_id` / `entity_id` clusters with replacement within strata on the pooled OOF predictions to compute 95% confidence intervals for `F_{1,macro}` and **paired differences** `ΔF_{1,macro}(Challenger - Incumbent)` in `< 0.4s` via vectorized NumPy bincounts.
  2. **Nadeau-Bengio Corrected Fold Variance** ([Nadeau & Bengio, 2003](https://doi.org/10.1023/A:1024068626366)) on datasets where `min_c n_c >= 2 * K_folds`:
     $$\widehat{\text{Var}}(\bar{d}) = \left(\frac{1}{K_{\text{folds}}} + \frac{n_{\text{val}}}{n_{\text{train}}}\right) S_d^2$$
     to account for training-fold overlap variance that paired instance bootstrap alone underestimates.

### 6.2 Class Weighting vs. Calibration + Post-Hoc Decision-Rule Adjustment

Why did disabling `class_weight="balanced"` on your 64,000-row, 16-class retail dataset collapse LightGBM Macro-F1 from **0.96 to 0.13**?
- **Tree Representation Starvation (Training Time):** In unweighted multiclass GBDTs, split gain `G = (sum g_i)^2 / (sum h_i + lambda)` and leaf constraints (`min_child_samples=20`, `min_sum_hessian_in_leaf`) are dominated by head-class gradients. When a tail class represents `< 0.2%` of 64k rows, trees rarely allocate splits to isolate it in feature space. Post-hoc thresholding cannot separate classes whose conditional probability surfaces were never split during tree construction.
- **Over-Correction & Calibration Distortion from Full `1/n_c` Weights:** Conversely, full inverse-frequency weighting (`w_c = N / (K * n_c)`) optimizes balanced recall rather than Macro-F1: on a 3,000-row 4-class dataset with a **3-row class**, `w_c = 250x`, amplifying noisy rare points into false-positive floods (hurting minority *precision*) and distorting `predict_proba()` away from empirical posteriors ([Menon et al., ICLR 2021](https://arxiv.org/abs/2007.07314)).

**Recommended Two-Stage Imbalance Architecture (Evaluated on Identical Held-Out Folds):**

1. **Stage A — Tempered Training Weights (`alpha in {0.5, 1.0}`):**
   Compare full `Balanced` (`w_c = (N / (K * n_c))^1.0`, your incumbent) against **Tempered / Sqrt-Balanced** (`w_c = clip((N / (K * n_c))^0.5, 1.0, 50.0)`, native in CatBoost as `auto_class_weights="SqrtBalanced"` and passed as a `class_weight` dict in LightGBM). `alpha = 0.5` gives minority classes enough gradient mass to earn tree splits while preventing `250x` gradient explosions on 3-row classes.
2. **Stage B — Decoupled Probability Calibration + Cross-Fitted Decision Rule:**
   - First, apply **Prior-Corrected Temperature Scaling** on inner OOF logits so `predict_proba(X)` reflects true calibrated posteriors (undoing weight-induced prior shift via Bayes offset `log pi_c` + scalar temperature `T > 0` minimizing OOF log-loss; or `CalibratedClassifierCV(method="sigmoid")` for binary).
   - Second, learn a **separate discrete decision rule** inside the LOFO / training OOF folds:
     - **Binary (`K = 2`):** `TunedThresholdClassifierCV(scoring="f1_macro", cv=5)` ([scikit-learn Docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html); [Lipton et al., 2014](https://arxiv.org/abs/1402.1892)).
     - **Multiclass (`K > 2`):** Predict via multiplicative class priorities on calibrated probabilities:
       $$\hat{y}(x) = \arg\max_{c \in \{0..K-1\}} \left( \log \hat{p}_{\text{cal}}(y = c \mid x) - \tau \log \pi_c + \delta_c \right)$$
       Initialize with [Menon et al. (2021)](https://arxiv.org/abs/2007.07314) logit adjustment grid `tau in {0.0, 0.25, 0.5, 0.75, 1.0}`, then run 3 passes of coordinate-ascent line search on `δ_c in [-1.5, +1.5]` with **L2 shrinkage proportional to `1 / sqrt(n_c)`** (for any ultra-rare class with `n_c < 10`, lock `δ_c = 0` so a 3-row class only uses global `tau` and never overfits an unconstrained per-class threshold!). Keep the adjusted decision rule **only if** LOFO/Vault Macro-F1 beats plain `argmax` on the same calibrated model.

### 6.3 Quality Gate & Deterministic Promotion Fallback Cascade

Before packaging, the top candidate must clear **all four Quality Gates** on Locked-Vault / LOFO OOF evidence:

1. **Gate 1 — Non-Trivial Predictive Lift:** Lower bound of the 95% paired bootstrap CI for `F_{1,macro}(Candidate) - max(F_{1,macro}(Dummy_MostFreq), F_{1,macro}(Dummy_Stratified))` must be **`> +0.02`**.
2. **Gate 2 — Incumbent Non-Regression & Complexity Hurdle:**
   - Single-model challenger must satisfy `F_{1,macro}(Challenger) >= F_{1,macro}(Incumbent_Balanced_LGBM) - 0.002` (ties go to the incumbent for simplicity).
   - Multi-model ensemble must satisfy `F_{1,macro}(Ensemble) >= F_{1,macro}(Best_Single_Model) + 0.005`.
   - Post-hoc multiplier decision rule must satisfy `F_{1,macro}(Tuned_Rule) >= F_{1,macro}(Argmax) + 0.002`.
3. **Gate 3 — Weakest-Class Collapse Protection:** No viable class (`n_c >= 10`) that achieved `F_{1,c} >= 0.20` in the Incumbent may drop to `F_{1,c} == 0.0`, and `min_{c: n_c >= 10} F_{1,c}` may not regress by `> 0.05` relative to the Incumbent.
4. **Gate 4 — Operational & Packaging Integrity:** Zero unquarantined `CONFIRMED_LEAKAGE` columns, finite calibrated probabilities (`ECE < 0.25` warning, no `NaN`/`Inf`), 1,000-row CPU latency `< 100 ms`, and 100% pass rate on `pytest` missing-value and unseen-category contract tests.

**Promotion Fallback Cascade (Using Already-Evaluated Same-Fold Models):**
Because Phase 4 of the pipeline evaluates the entire deterministic baseline ladder on the exact same splits *before* ensembling or post-hoc tuning, no retraining is required on failure:
1. **Tier 1 (Preferred):** Calibrated Greedy Ensemble + Cross-Fitted Decision Multipliers (if Gate 1–4 + `+0.005` ensemble hurdle pass).
2. **Tier 2:** Best Single Challenger (`CatBoost`, tuned `LightGBM`, or `TabICLv2`) + Cross-Fitted Decision Multipliers.
3. **Tier 3:** Best Single Challenger with plain `argmax` (promoted if post-hoc multipliers fail Gate 2/3 tail-collapse check).
4. **Tier 4 (Anchor Fallback):** **Deterministic Incumbent (`Balanced LightGBM` + deterministic preprocessing + `argmax`)**.
5. **Tier 5 (Minimal Baseline Fallback):** **Balanced Regularized `LogisticRegression`** (or **Balanced `DecisionTreeClassifier`**) — promoted if GBDT libraries fail native serialization/packaging tests.
6. **Hard Abort (`exit code 2`):** Triggered only if Tier 4 and Tier 5 both fail Gate 1 (cannot beat Dummy) or all predictive signal came from quarantined leakage; writes `FAILURE_DIAGNOSTIC.md` and refuses to emit a deployable model artifact.

---

## 7. Role of the Four LLM Agents, Guardrails & Ablations (RQ5)

### 7.1 Evidence-Based Value Assessment by Agent

Empirical studies consistently show that LLMs add measurable value in **semantic metadata interpretation, causal leakage reasoning, context-aware feature construction, and structured reporting**, but perform poorly as numeric hyperparameter/model-family selectors compared to empirical portfolios ([CAAFE, NeurIPS 2023](https://arxiv.org/abs/2305.03403); [TabRepo, 2024](https://arxiv.org/abs/2311.02971); [AutoML-Agent, 2024](https://arxiv.org/abs/2410.02958); [SELA, 2024](https://arxiv.org/abs/2410.17238); [arXiv:2606.15314](https://arxiv.org/abs/2606.15314)):

1. **Profiler Agent — HIGH Value (When Column Headers or Data Dictionary Carry Semantics):**
   - *Where it beats deterministic rules:* Spotting semantic post-outcome columns whose univariate correlation is below statistical cutoffs (e.g., `follow_up_call_duration` at `0.72` AUC), disambiguating integer-coded nominal categories (`merchant_category_code`) from quantities, distinguishing entity IDs (`household_id`) from row IDs (`row_num`), and proposing 3–8 domain ratios/differences via a safe JSON AST DSL.
   - *Where it adds zero value:* Anonymized schemas (`f0..f50`), where [Hollmann et al. (2023)](https://arxiv.org/abs/2305.03403) and [arXiv:2606.15314](https://arxiv.org/abs/2606.15314) show LLM performance collapses to random guessing. Python should auto-skip Profiler feature generation when `>= 80%` of column names match generic patterns (`^(col|feat|v|x)_?\d+$`) and no dictionary is provided.
2. **Modeler Agent — LOW / MARGINAL Value (Recommend Scope Reduction):**
   - *Why:* Running a fixed deterministic portfolio (Balanced LightGBM + SqrtBalanced LightGBM + Plain CatBoost + Balanced Linear + conditional TabICLv2) directly observes actual fold Macro-F1 in seconds rather than betting the run on an LLM's prior guess. Furthermore, on public benchmarks like OpenML Adult and Car, LLMs appear smart due to pretraining contamination ([Silvestri et al., 2025](https://arxiv.org/abs/2510.20351)), which fails to transfer to private schemas.
   - *Recommended role:* **Skip completely in 60s Demo mode** (saving `2–6s` latency and tokens). In Full mode, restrict Modeler to **prioritizing HPO budget shares and selecting among safe pre-registered domain transforms** (e.g., recommending `text_features` tokenization settings or `alpha=0.5` vs `1.0` weighting priority)—**never** allowing Modeler to disable the deterministic core portfolio.
3. **Evaluator Agent — MODERATE, Targeted Value (Full Mode Only):**
   - *Where it helps:* Given a structured JSON evaluation summary (top confused class pairs `(a, b)`, per-class precision/recall, top-15 permutation/split-gain importances, and runtime remaining), Evaluator acts as an automated error analyst: e.g., noticing that one feature accounts for `94%` of gain (secondary leakage review) or that two retail classes are heavily confused (`Recall=0.41`) and proposing **at most one targeted refinement** (e.g., pairwise ratio feature, group-level OOF frequency feature, or CatBoost interaction config) tested on inner folds.
4. **Packager Agent — HIGH Operational & Governance Value (Zero Metric Lift):**
   - *Where it helps:* Translates `metrics.json`, `leakage_audit.json`, weakest-class diagnostics, and data-dictionary business context into an actionable [Model Card (Mitchell et al., 2019)](https://arxiv.org/abs/1810.03993) explaining deployment caveats, tail-class failure modes, and monitoring triggers.

### 7.2 Python vs. LLM Ownership & Validation Contracts

| Decision Domain | Owner | Agent Allowed Input (Privacy Firewall) | Validation / Rejection Rule in Python |
| :--- | :--- | :--- | :--- |
| **Missing labels, sentinel NaNs, duplicate hashing, split topology** | **Python 100%** (Dictionary overrides heuristics) | Aggregate null rates, cardinality, regex masks (`"AA-9999"` — **never raw cell strings**), column names, data dictionary. | Profiler can *flag* candidate `entity_id` or `timestamp_col`, but Python verifies parse rate (`>= 90%`) and group cardinality (`1 < V < 0.8 * N`) before accepting. |
| **Type overrides & integer-coded categories** | **Python + Profiler** | Column name, dtype, min/max/quantiles, `V`, integer-check boolean, dictionary entry. | Validated via Pydantic schema; if Profiler marks a float column with `10,000` continuous values as `categorical`, Python rejects override (`V > max_nominal_override` unless dictionary confirms). |
| **Leakage quarantine** | **Python + Profiler** | Top univariate OOF stump scores, null-target mutual info, column names, dictionary descriptions. | Profiler `POST_OUTCOME_LEAK` flags trigger a shadow inner-CV check; quarantined automatically only if dictionary confirms OR univariate/gain anomaly co-occurs, otherwise logged as `SUSPECTED_LEAKAGE` warning. |
| **Feature engineering (`<= 8` features)** | **Profiler / Evaluator propose; Python executes** | Column names, types, units/dictionary, top confused classes. | **No raw `exec()`/`eval()`!** Agents emit JSON AST ops from a fixed safe whitelist (`safe_div`, `diff`, `sum`, `log1p_abs`, `date_diff_days`, `char_len`, `is_equal`). Features fit inside folds; accepted **only if** inner OOF Macro-F1 improves by `>= +0.002` without adding `> 15%` runtime. |
| **Classifier portfolio, CV scoring, calibration, thresholds, Quality Gate** | **Python 100%** | Aggregate OOF metrics, confusion top-pairs, wall-clock remaining. | Modeler/Evaluator cannot skip `Dummy`, `Linear`, or `Incumbent LightGBM`, cannot touch Locked Vault, and any Evaluator refinement is discarded automatically if inner OOF Macro-F1 does not beat pre-refinement best. |
| **Model Card (`MODEL_CARD.md`)** | **Packager writes prose; Python injects numbers** | `metrics.json`, `leakage_audit.json`, `feature_plan.json`, dictionary. | Packager fills narrative sections (`Intended Use`, `Weakest-Class Risks`, `Leakage Caveats`) while Python renders all metric tables directly from `metrics.json` and runs a regex numeric verifier rejecting any prose number absent from the JSON payload. |

### 7.3 Proposed LLM Ablation Design (`3 Schema Regimes × 5 Agent Configs`)

To separate genuine semantic reasoning from UCI/OpenML memorization ([Silvestri et al., 2025](https://arxiv.org/abs/2510.20351)), run across **three metadata regimes** on the exact same folds:
1. **With Data Dictionary:** Full column descriptions, units, entity/time roles, and availability timing.
2. **Raw Headers Only (No Dictionary):** Original CSV column names + safe aggregate stats.
3. **De-Semanticized / Renamed Control:** Rename columns to neutral domain-free tokens (`num_01`, `cat_02`, `dt_01`)—especially critical on OpenML Adult and Car to measure memorization vs. statistical pipeline strength.

Cross those 3 regimes against **5 agent configurations** at a **matched 8-minute wall-clock cap** (where deterministic runs get to spend saved LLM seconds on HPO trials!):
- **A0 (`Deterministic-Only`):** `0` LLM calls; pure deterministic spine (`--no-llm`).
- **A1 (`+Profiler`):** Deterministic spine + Profiler schema/leakage/DSL features.
- **A2 (`+Profiler +Modeler`):** Tests whether Modeler adds any lift or savings over deterministic portfolio.
- **A3 (`+Profiler +Evaluator`):** Recommended lean agent setup (semantic intake + 1-step OOF confusion refinement).
- **A4 (`Full 4-Agent`):** Profiler + Modeler + Evaluator + Packager (measuring governance completeness + token/latency overhead).

---

## 8. Prioritized Shortlist of Experiments (Deliverable 3)

All experiments run on the **same fixed split indices** (`splits_v1.parquet` per dataset, repeated across 3 seeds on small tables and 5-fold Dev + 15% Vault on large tables) across your four core datasets (**Retail 64k / 16c**, **OpenML Adult 48.8k / 2c**, **OpenML Car 1.7k / 4c**, **Synthetic Gauntlet 3k / missing labels + dups + high-card + int-cats + 3-row class + planted leakage**), plus one **Free-Text / Entity Stress Dataset** (e.g., multi-category support tickets or retail product reviews with `customer_id`) so text and entity-grouping branches are empirically exercised.

### Matched-Budget Protocol
Every contender pipeline is benchmarked at **two strict wall-clock caps on the same 16-core CPU machine** (`OMP_NUM_THREADS=16`, local SSD, warm OS cache):
- **Demo Cap (`60.0s` wall-clock, including data profiling + LLM network wait + packaging):** Any unfinished optional step at `t = 48s` cleanly falls back to the best completed same-fold model so packaging + `pytest` finish before `60s`.
- **Full Cap (`480.0s` wall-clock, including all LLM calls + HPO + packaging):** Deterministic-only baselines receive the **exact same `480.0s` wall-clock budget** as LLM-assisted runs (preventing unfair comparisons where LLM runs get extra wall time).

### Priority-Ordered Experiment Shortlist

| Priority & ID | Experiment Goal & Exact Configuration | Expected Resource Needs (16-Core CPU) | Clear Keep-or-Reject Criteria |
| :--- | :--- | :--- | :--- |
| **P1 — Exp 1: Leak-Free Split, Pooled OOF & Leakage Spine** *(First Experiment)* | Compare current CV runner vs. `DuplicateClusterStratifiedSplitter` + inner-subfold GBDT early stopping + pooled OOF Macro-F1 (`CV_agg`) + rare-class `n_c < 5` guard + train-only univariate leakage screen on **Incumbent Balanced LightGBM** (`0` LLM tokens). | `~45–90s` total across all 4 datasets; `< 1.5 GB` peak RSS; `0` LLM tokens. | **KEEP if:** (1) Cross-fold duplicate hash overlap = `0` on Gauntlet; (2) Planted Gauntlet leakage column flagged with `100%` recall without reading test folds; (3) Zero `NaN`/crash folds on the 3-row class across 10 seeds; (4) Clean-dataset overhead `< 2.0s` per run. **REJECT/FIX** any heuristic that falsely quarantines legitimate features on Retail/Adult/Car. |
| **P2 — Exp 2: Imbalance Weighting × Calibration × Post-Hoc Multipliers** | On identical Exp-1 splits for LightGBM, evaluate `3 x 3` grid: Training weights `{Unweighted, SqrtBalanced (alpha=0.5, cap=50), Balanced (alpha=1.0)}` × Decision rules `{Raw Argmax, Temp-Calibrated Argmax, Temp-Calibrated + Cross-Fitted Multipliers / TunedThresholdClassifierCV}`. | `~4–6 min` per full sweep on Retail 64k (`< 30s` on Adult/Car/Gauntlet); `< 2.5 GB` RSS; `0` LLM tokens. | **KEEP** weight + post-hoc pair if Vault/LOFO Macro-F1 improves by `>= +0.005` on `>= 2` datasets (or reduces ECE/Log-Loss by `>= 15%` at non-inferior Macro-F1 `>= -0.002`) AND does not regress Weakest-Class F1 on viable classes (`n_c >= 10`) by `> 0.02`. **REJECT** post-hoc tuning if LOFO Macro-F1 regresses on rare classes due to threshold overfitting. |
| **P3 — Exp 3: Core Contender & Matched-Budget Portfolio Benchmark** | Compare on identical folds at **matched 60s** and **matched 480s** budgets: (a) Incumbent Balanced LightGBM, (b) Tuned LightGBM (Zero-shot portfolio + Optuna), (c) Plain-CPU CatBoost (`Balanced` & `SqrtBalanced` + native `cat_features`/`text_features`), (d) Regularized LogisticRegression + `OneHot`/`TF-IDF`, (e) `TabICLv2` (local cached weights on Car 1.7k & Gauntlet 3k; verify `TabPFN v2` vs `TabICLv2` CPU speed/accuracy head-to-head on Car). | 16 CPU cores; `< 4 GB` RSS for GBDTs (`~4–6 GB` RSS when `TabICLv2` loads PyTorch); `0` LLM tokens. | **KEEP CatBoost in core portfolio if:** 5-fold Plain-CPU CatBoost completes `< 150s` on Retail 64k and either wins `>= 1` dataset by `>= +0.005` Macro-F1 or contributes to a winning ensemble. **KEEP TabICLv2 as optional `[tfm]` challenger if:** 5-fold CPU runtime `< 90s` on `N <= 3,000` and beats GBDTs by `>= +0.005` Macro-F1 on Car or Gauntlet. **REJECT TabPFN** from default CLI if slower than TabICLv2 or license-incompatible. |
| **P4 — Exp 4: Caruana Greedy OOF Ensembling vs. Single-Model HPO** | At matched `480s` budget, compare spending minutes `3..7` on (a) deeper single-family LightGBM Optuna trials vs. (b) `25`-step Caruana greedy OOF ensemble over `{LightGBM, CatBoost, Linear, [TabICLv2]}` (`<= 3` retained models). | `< 0.5s` extra fit time for Caruana selection; `~2x` inference latency & artifact size (`~80 MB` deps). | **KEEP ensemble option (gated at `+0.005` per run) if:** Ensemble beats best single model at matched `480s` budget on `>= 2` datasets and keeps 1,000-row CPU inference `< 100 ms`. **REJECT** if single best model matches within `< 0.005` across all datasets. |
| **P5 — Exp 5: High-Cardinality & Free-Text Encoding Bake-Off** | On Gauntlet (high-card + int-cats), Retail 64k, and 1 text-enriched dataset, compare inside-fold encoders for LightGBM: Native Fisher cat splits vs. `+ sklearn TargetEncoder(cv=5)` vs. `+ skrub MinHashEncoder(24)` / `StringEncoder(30)` vs. CatBoost native `cat_features` + `text_features`. | `~2–5 min` per dataset; `< 3 GB` RSS. | **KEEP** encoder in default feature plan if Vault/LOFO Macro-F1 improves `>= +0.005` on high-card/text tables while adding `< 15s` in Demo mode / `< 45s` in Full mode and passing unseen-category `pytest` checks. |
| **P6 — Exp 6: 4-Agent × Data-Dictionary Ablation at Matched Compute** | Execute Section 7.3's `3 Schema Regimes (With Dict, Raw Headers, Renamed Headers) × 5 Agent Configs (A0..A4)` at **matched 480s wall-clock** (and `A0` vs `A1+Packager` at **matched 60s Demo**). Measure Macro-F1, leakage precision/recall, int-cat accuracy, tokens, USD cost, and Model Card numeric accuracy (`100%` target). | `~3,000–12,000` tokens/run (`USD 0.005–0.06` depending on LLM tier); `4–25s` API/local-LLM wall latency. | **KEEP Profiler & Evaluator** where `With Dict` or `Raw Headers` achieves `>= +0.005` Macro-F1 lift OR improves post-outcome leakage F1 / integer-category detection without hurting `Renamed` controls. **REMOVE/DEMOTE Modeler** if `A2` fails to beat `A1` by `>= +0.003` at matched 480s budget. **KEEP Packager** iff numeric hallucination rate after Python verification is `0.0%`. |

---

## 9. Standardized Benchmark Table Template (Deliverable 4)

Use this schema (`benchmark_results.csv` / Markdown summary) for every run so model quality, tail-class safety, calibration, compute, LLM spend, and operational burden are compared on one ledger. *(First two rows show illustrative formatting anchored to your Retail 64k baseline; populate bracketed cells empirically.)*

| Run ID & Dataset | Split & Budget Tier | Contender / Pipeline Config | Pooled OOF Macro-F1 (95% CI) | Vault / LOFO Macro-F1 | Balanced Acc / ECE | Weakest Viable Class F1 (`n>=10`) | Bottom-3 Class Mean F1 / Zero-F1 Classes | Fit + CV Time (s) / Inf (ms/1k) | Peak RSS (MB) / Pkg Size (MB) | LLM Tokens (In / Out) & Latency (s) | LLM Cost (USD) | Deploy Complexity (Models, Deps, License, Pickle-Free) | Gate Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R0_retail64k` | 5f-DupGrp + 15% Vault (`60s` Demo) | **Incumbent:** Balanced LightGBM (`A0` No-LLM, `argmax`) | `0.960 [±TBD]` | `[TBD]` | `[TBD] / [TBD]` | `[TBD]` | `[TBD] / 0` | `[~18s] / [~4ms]` | `[~950] / [~3.5]` | `0 / 0` (`0.0s`) | `0.0000` | `1` model; `lgbm+sklearn`; MIT/BSD; Pickle-free (`.txt`+`skops`) | Baseline Anchor |
| `R1_retail64k` | 5f-DupGrp + 15% Vault (`480s` Full) | **Challenger:** `SqrtBalanced` LGBM + Plain CatBoost Ensemble + Multipliers + `A3` Agents (With Dict) | `[TBD ± CI]` | `[TBD]` | `[TBD] / [TBD]` | `[TBD]` | `[TBD] / [TBD]` | `[TBD s] / [TBD ms]` | `[TBD] / [TBD]` | `[~4.2k / 1.1k]` (`[~9.5s]`) | `[~0.018]` | `2` models; `+catboost`; MIT/Apache-2.0; Pickle-free (`.txt`+`.cbm`+`skops`) | `[Keep / Fallback]` |
| `G1_gauntlet3k` | 5f-DupGrp LOFO (`60s` Demo) | **Incumbent + Exp1 Spine:** Balanced LightGBM (Leak Quarantined, 3-Row Safe) | `[TBD ± CI]` | `[TBD]` | `[TBD] / [TBD]` | `[TBD]` *(3-row F1 logged separately)* | `[TBD] / [TBD]` | `[TBD s] / [TBD ms]` | `[TBD] / [TBD]` | `0 / 0` (`0.0s`) | `0.0000` | `1` model; `lgbm+sklearn`; MIT/BSD; Pickle-free | `[Pass / Fail]` |
| `C1_car1728` | 5f-DupGrp LOFO (`480s` Full) | **TFM Challenger:** `TabICLv2` + Calibrated Multipliers (`A1` No-Dict) | `[TBD ± CI]` | `[TBD]` | `[TBD] / [TBD]` | `[TBD]` (`vgood`, `n=65`) | `[TBD] / [TBD]` | `[TBD s] / [TBD ms]` | `[TBD] / [~115]` | `[TBD] / [TBD]` (`[TBD s]`) | `[TBD]` | `1` TFM; `+tabicl+torch`; BSD-3-Clause; Local weights cached | `[Keep / Fallback]` |

---

## 10. Phased Implementation Plan for Your Python CLI (Deliverable 5)

### 10.1 The Very First Change to Build & Its Decisive Experiment

- **First Change to Build (`Phase 1 — Leak-Free Split, Rare-Class & Pooled-OOF Spine`):**
  Refactor your existing cross-validation runner before changing any models or agent prompts:
  1. Add pre-split missing-label quarantine + sentinel `NaN` normalization + row feature hashing (`dup_cluster_id = xxhash64(canonical_X)`), switching default `StratifiedKFold` to `StratifiedGroupKFold(groups=dup_cluster_id)`.
  2. Carve an inner 12.5% early-stopping sub-split inside each training fold so `LGBMClassifier` never early-stops on the outer validation fold.
  3. Add global `classes_ = np.arange(K)` locking, dynamic inner-CV step-down for classes with `n_c < 5` (fixing the 3-row class edge case), train-fold-only univariate stump leakage flagging, and **Pooled OOF (`CV_agg`) + 1,000-draw paired cluster bootstrap CI + Weakest-Class F1 + LOFO/Vault post-selection scoring**.
- **Why Build This First:** Every downstream decision—whether `SqrtBalanced` beats `Balanced`, whether CatBoost or TabICLv2 earns its runtime, and whether LLM agents beat deterministic fallbacks—depends on an uncorrupted ruler. Without duplicate-cluster grouping, inner early-stopping isolation, and pooled OOF scoring on 3-row classes, benchmark deltas on your Synthetic Gauntlet and Retail 64k datasets mix real generalization with leakage and small-fold F1 artifacts.
- **Exact Verification Experiment (`Exp 1`):** Run old CV harness vs. new Spine using your unchanged **Balanced LightGBM** + `DecisionTree` + `Dummy` across **Synthetic Gauntlet, Retail 64k, OpenML Adult, and OpenML Car**. Keep immediately if Gauntlet cross-fold duplicate overlap hits `0%`, planted leakage is caught with `100%` train-only recall, 3-row class `NaN`/zero-support fold artifacts disappear across 10 seeds, and runtime overhead on Retail 64k is `< 2.0s`.

### 10.2 Five-Phase Rollout Roadmap

| Phase | CLI / Module Scope | Concrete Engineering Deliverables | Gate to Advance to Next Phase |
| :--- | :--- | :--- | :--- |
| **Phase 1: Evaluation & Hygiene Spine** *(Build First)* | `src/ingest.py`, `src/splits.py`, `src/metrics.py` | Missing-label quarantine; sentinel normalization; `xxhash64` duplicate-cluster `StratifiedGroupKFold`, entity & walk-forward splitters; 15% Vault / LOFO OOF engine; inner early-stopping split; rare-class (`n_c < 5`) safe `CV_agg` + paired bootstrap CIs + train-only leakage screen. | Passes **Exp 1** on all 4 datasets with `< 2s` overhead and unit tests covering 1-row/3-row classes, conflicting duplicates, and planted leakage. |
| **Phase 2: Imbalance, Calibration & Quality Gate** | `src/imbalance.py`, `src/calibration.py`, `src/gate.py` | Add `LogisticRegression` baseline; add `SqrtBalanced` (`alpha=0.5`, capped) option alongside `Balanced`; implement cross-fitted temperature scaling + binary `TunedThresholdClassifierCV` + regularized multiclass logit/multiplier coordinate ascent; wire the 4-part Quality Gate and 5-tier Fallback Cascade. | Passes **Exp 2**: calibrated `predict_proba` reduces ECE/Log-Loss without hurting Macro-F1, and fallback cascade promotes Balanced LightGBM deterministically when synthetic regressions are injected. |
| **Phase 3: Portfolio, CatBoost, Text/High-Card & Ensembling** | `src/models/`, `src/features/encoders.py`, `src/ensemble.py` | Add `CatBoostClassifier(boosting_type="Plain", thread_count=16)` with native `cat_features` & `text_features`; add inside-fold `Tfidf+SVD` / `skrub` (`MinHashEncoder`, `StringEncoder`, `DatetimeEncoder`) and `TargetEncoder(cv=inner_cv)`; add optional `[tfm]` plugin for locally cached `TabICLv2` (`N <= 5,000, K <= 10`); add `< 0.5s` Caruana greedy OOF ensemble (`+0.005` lift gate); enforce `60s` Demo / `480s` Full wall-clock scheduler. | Passes **Exp 3, Exp 4, and Exp 5**: Demo finishes `<= 60s` and Full `<= 480s` across all datasets on 16 CPU cores; new contenders kept only where Keep criteria pass. |
| **Phase 4: Guardrailed 4-Agent Refactor** | `src/agents/{profiler,modeler,evaluator,packager}.py`, `src/dsl.py` | Enforce strict Privacy Firewall serializer (zero raw rows/strings); replace free-form agent outputs with Pydantic JSON schemas + whitelisted column-expression AST DSL; skip Modeler/Evaluator in Demo mode; wire Evaluator 1-refinement inner-CV challenger check; add numeric hallucination verifier on Packager `MODEL_CARD.md`. | Passes **Exp 6** (`3 x 5` ablation): `0%` numeric hallucinations in Model Cards, `100%` graceful fallback when LLM endpoint is mocked offline/timed out, and measurable lift when data dictionaries are supplied. |
| **Phase 5: Self-Testing Reproducible Exporter** | `src/export/packager.py`, `templates/inference_pkg/` | Export pickle-free native `.txt`/`.cbm` + `skops` pipeline, `feature_plan.json`, `decision_rule.json`, `uv.lock` / `requirements.lock`, `predict.py`, and auto-run `pytest` suite (all-`NaN` rows, unseen string/int categories, column permutation, single-vs-batch parity, `< 100 ms / 1k` latency) before CLI exit `0`. | Exported packages for Retail 64k, Adult, Car, and Gauntlet build and pass `pytest` in a clean offline virtual environment with zero network access. |

---

## Primary Sources Referenced

1. **LightGBM:** Ke et al. (NeurIPS 2017), *LightGBM: A Highly Efficient Gradient Boosting Decision Tree* ([Paper](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)); Official Docs on Categorical/Missing Handling ([Advanced Topics](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html), [Parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html)) & [MIT License](https://github.com/microsoft/LightGBM/blob/master/LICENSE).
2. **CatBoost:** Prokhorenkova et al. (NeurIPS 2018), *CatBoost: unbiased boosting with categorical features* ([arXiv:1706.09516](https://arxiv.org/abs/1706.09516)); Official Docs ([Categorical Target Statistics](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic), [Text Features](https://catboost.ai/docs/en/features/text-features), [Common Parameters](https://catboost.ai/docs/en/references/training-parameters/common)) & [Apache-2.0 License](https://github.com/catboost/catboost/blob/master/LICENSE).
3. **TabPFN v2 & v2.5:** Hollmann et al. (*Nature*, 2025), *Accurate predictions on small data with a tabular foundation model* ([DOI:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)); Prior Labs (*TabPFN-2.5*, [arXiv:2511.08667](https://arxiv.org/abs/2511.08667)); Official Repository & Weight Licensing ([PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)).
4. **TabICL & TabICLv2:** Qu, Holzmüller, Varoquaux, & Le Morvan (ICML 2025), *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data* ([arXiv:2502.05564](https://arxiv.org/abs/2502.05564)); *TabICLv2* (2026, [arXiv:2602.11139](https://arxiv.org/abs/2602.11139)); Official BSD-3-Clause Repository ([soda-inria/tabicl](https://github.com/soda-inria/tabicl)).
5. **Tabular & AutoML Benchmarks:** Erickson, Purucker, Hutter et al. (NeurIPS 2025), *TabArena: A Living Benchmark for Machine Learning on Tabular Data* ([arXiv:2506.16791](https://arxiv.org/abs/2506.16791), [GitHub](https://github.com/autogluon/tabarena)); Salinas & Erickson (2024), *TabRepo* ([arXiv:2311.02971](https://arxiv.org/abs/2311.02971)); Erickson et al. (2020), *AutoGluon-Tabular* ([arXiv:2003.06505](https://arxiv.org/abs/2003.06505)); Wang et al. (MLSys 2021), *FLAML* ([arXiv:1911.04706](https://arxiv.org/abs/1911.04706)); Gijsbers et al. (JMLR 2024), *AMLB* ([arXiv:2207.12560](https://arxiv.org/abs/2207.12560)); Grinsztajn, Oyallon, & Varoquaux (NeurIPS 2022), *Why do tree-based models still outperform deep learning on tabular data?* ([arXiv:2207.08815](https://arxiv.org/abs/2207.08815)); Caruana et al. (ICML 2004), *Ensemble Selection from Libraries of Models* ([DOI:10.1145/1015330.1015432](https://doi.org/10.1145/1015330.1015432)).
6. **Preprocessing, Validation, Leakage & Serialization:** scikit-learn Docs ([TargetEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html), [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html), [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html), [TunedThresholdClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html)); `skrub` ([skrub-data/skrub](https://github.com/skrub-data/skrub)); Cerda & Varoquaux (IEEE TKDE 2022, [arXiv:1907.01860](https://arxiv.org/abs/1907.01860)); Cawley & Talbot (JMLR 2010, [Paper](https://jmlr.org/papers/v11/cawley10a.html)); Forman & Scholz (SIGKDD Explorations 2010, [DOI:10.1145/1882471.1882479](https://doi.org/10.1145/1882471.1882479)); Nadeau & Bengio (*Machine Learning* 2003, [DOI:10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366)); Kapoor & Narayanan (*Patterns* 2023, [DOI:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)); `skops` ([skops-dev/skops](https://github.com/skops-dev/skops)); OpenML ([Adult ID 1590](https://www.openml.org/d/1590), [Car ID 40975](https://www.openml.org/d/40975)).
7. **Imbalance & Post-Hoc Adjustment:** Menon et al. (ICLR 2021), *Long-Tail Learning via Logit Adjustment* ([arXiv:2007.07314](https://arxiv.org/abs/2007.07314)); Lipton, Elkan, & Naryanaswamy (ECML-PKDD 2014), *Optimal Thresholding of Classifiers to Maximize F1 Measure* ([arXiv:1402.1892](https://arxiv.org/abs/1402.1892)).
8. **LLM Tabular Agents & Model Governance:** Hollmann, Müller, & Hutter (NeurIPS 2023), *CAAFE* ([arXiv:2305.03403](https://arxiv.org/abs/2305.03403)); *LLMs on Tabular Data with Limited Semantics* (2026, [arXiv:2606.15314](https://arxiv.org/abs/2606.15314)); Trirat, Jeong, & Hwang (2024), *AutoML-Agent* ([arXiv:2410.02958](https://arxiv.org/abs/2410.02958)); Chi et al. (2024), *SELA* ([arXiv:2410.17238](https://arxiv.org/abs/2410.17238)); Silvestri et al. (2025), *Evaluating Latent Knowledge of Public Tabular Datasets in LLMs* ([arXiv:2510.20351](https://arxiv.org/abs/2510.20351)); Mitchell et al. (FAT* 2019), *Model Cards for Model Reporting* ([arXiv:1810.03993](https://arxiv.org/abs/1810.03993)).
