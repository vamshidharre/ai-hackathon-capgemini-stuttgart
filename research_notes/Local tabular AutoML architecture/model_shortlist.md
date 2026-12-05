# Model shortlist for a local, CPU-only tabular AutoML pipeline (as of 2026-12-05)

Research method note: in this session only github.com, raw.githubusercontent.com and pypi.org could be fetched directly. huggingface.co, arxiv.org, tabarena.ai, docs.priorlabs.ai, catboost.ai, lightgbm.readthedocs.io, auto.gluon.ai, nature.com, openreview.net and jmlr.org were blocked by the session network policy. Facts marked **[verified]** were read from primary files: PyPI JSON, GitHub READMEs, LICENSE files, and source code cloned on 2026-12-05. Facts marked **[search-snippet]** come from web-search summaries of primary documents that could not be opened. Facts marked **[not re-verified]** are canonical literature results cited from prior knowledge, with the canonical URL, and could not be re-read this session. The report writer should keep these tiers distinct.

## Q1. Per-model facts: version, licenses (code and weights), CPU/GPU, dataset limits, inference cost, offline save, Python 3.14

### Takeaway
GBDTs are the only candidates that are free for commercial use, fast on a 16-core CPU at 64k rows x 16 classes, Python-3.14-ready and trivially saved for offline use: LightGBM 4.7.0, CatBoost 1.2.10, XGBoost 3.4.1 and sklearn HistGradientBoosting 1.9.1. TabICLv2 (BSD-3 code, tabicl 2.2.1) is the only strong tabular foundation model (TFM) that is permissively licensed and supports more than 10 classes natively, but it is GPU-oriented. TabPFN-2.5 and later weights are **non-commercial** and gated behind a license-acceptance login. TabPFN is also capped on CPU at 5,000 samples (TabPFN-3/3.5) or 1,000 samples (older versions) unless overridden, so it is unsuitable for the 64k-row dataset in an 8-minute CPU budget.

### Cited Findings

**Versions and Python 3.14 wheels (PyPI JSON, fetched 2026-12-05) [verified]**
- lightgbm **4.7.0** (uploaded 2026-07-18). Ships `py3-none` wheels for manylinux x86_64/aarch64 and macOS, has a Python 3.14 classifier and requires Python >=3.10 — [PyPI lightgbm](https://pypi.org/pypi/lightgbm/json)
- catboost **1.2.10** (2026-02-18). Ships `cp314` wheels for manylinux x86_64/aarch64, macOS universal2 and win_amd64. License: Apache 2.0 — [PyPI catboost](https://pypi.org/pypi/catboost/json)
- xgboost **3.4.1** (2026-08-15). Apache-2.0, **requires Python >=3.12**, ships `py3-none` wheels and has a 3.14 classifier — [PyPI xgboost](https://pypi.org/pypi/xgboost/json)
- scikit-learn **1.9.1** (2026-09-10). BSD-3-Clause, `cp314` wheels, requires Python >=3.11 — [PyPI scikit-learn](https://pypi.org/pypi/scikit-learn/json)
- tabpfn **10.3.0** (2026-11-26). Apache-2.0 code, pure-Python wheel, 3.10–3.14 classifiers — [PyPI tabpfn](https://pypi.org/pypi/tabpfn/json). The README states "Compatible versions: 3.10, 3.11, 3.12, 3.13, 3.14" — [TabPFN README](https://github.com/PriorLabs/TabPFN)
- tabicl **2.2.1** (2026-12-04). BSD 3-Clause, pure-Python wheel, 3.10–3.14 classifiers — [PyPI tabicl](https://pypi.org/pypi/tabicl/json)
- autogluon / autogluon.tabular **1.6.3** (2026-09-18). Apache-2.0 and **`requires_python <3.14,>=3.10`**, so it cannot be installed on Python 3.14 today — [PyPI autogluon.tabular](https://pypi.org/pypi/autogluon.tabular/json)
- optuna **5.1.0** (2026-11-16). Classifiers include 3.14 and 3.15 — [PyPI optuna](https://pypi.org/pypi/optuna/json). (The PyPI JSON license field was empty. The MIT license is not re-verified in this session.)
- flaml **2.8.0** (2026-11-06). MIT license; classifiers list only up to 3.13, though the package is a pure-Python wheel — [PyPI flaml](https://pypi.org/pypi/flaml/json)
- pytabkit **1.8.0** (2026-11-01; the RealMLP/TabM implementations). Apache-2.0; classifiers up to 3.13 — [PyPI pytabkit](https://pypi.org/pypi/pytabkit/json)
- tabm **0.0.3** (2025-08-14, no newer release) — [PyPI tabm](https://pypi.org/pypi/tabm/json)
- tabdpt **1.3.2** (2026-11-02). Apache-2.0 code — [PyPI tabdpt](https://pypi.org/pypi/tabdpt/json)

**LightGBM [verified]**
- License: MIT ("Copyright (c) Microsoft Corporation, Copyright (c) The LightGBM developers") — [LightGBM LICENSE](https://github.com/microsoft/LightGBM/blob/master/LICENSE). The parameter docs now link issues to `github.com/lightgbm-org/LightGBM`, so the project appears to have moved GitHub org — [Parameters.rst](https://github.com/microsoft/LightGBM/blob/master/docs/Parameters.rst)
- `class_weight` (sklearn API): "Use this parameter only for multi-class classification task; for binary classification task you may use `is_unbalance` or `scale_pos_weight`". 'balanced' uses `n_samples / (n_classes * np.bincount(y))`. The docstring also warns that "the usage of all these parameters will result in poor estimates of the individual class probabilities" and suggests calibration — [lightgbm/sklearn.py](https://github.com/microsoft/LightGBM/blob/master/python-package/lightgbm/sklearn.py)
- `is_unbalance`: "used only in `binary` and `multiclassova` applications". It cannot be combined with `scale_pos_weight` and also gives poor probability estimates — [Parameters.rst](https://github.com/microsoft/LightGBM/blob/master/docs/Parameters.rst)
  - Implication: for the 16-class softmax `multiclass` objective, `class_weight='balanced'` (or sample weights) is the documented route. `is_unbalance` does not apply to `multiclass`.
- `deterministic` (default false) is "used only with `cpu` device type". It "should ensure the stable results when using the same data and the same parameters (and different `num_threads`)", may slow training, and the docs recommend also setting `force_col_wise=true` or `force_row_wise=true`. Results still differ across versions, compilers and systems — [Parameters.rst](https://github.com/microsoft/LightGBM/blob/master/docs/Parameters.rst)
- Save formats: text model file (`save_model`), JSON dump (`dump_model`) and pickle/joblib through the sklearn API **[not re-verified this session]** — [LightGBM Python API docs](https://lightgbm.readthedocs.io/en/stable/Python-API.html)

**CatBoost [verified unless marked]**
- License: Apache 2.0, "Copyright 2017-2026 YANDEX LLC" — [CatBoost LICENSE](https://github.com/catboost/catboost/blob/master/LICENSE)
- `auto_class_weights` options:
  - None (default).
  - `Balanced`: CW_k = max_c(sum of weights in class c) / (sum of weights in class k).
  - `SqrtBalanced`: the square root of the Balanced weight.
  - It must not be combined with `class_weights` or `scale_pos_weight`.

  Sources: [auto-class-weights include](https://github.com/catboost/catboost/blob/master/catboost/docs/en/_includes/work_src/reusage/cli__auto-class-weights__div.md), [training-parameters/common.md](https://github.com/catboost/catboost/blob/master/catboost/docs/en/references/training-parameters/common.md)
  - Note: CatBoost Balanced normalises to the **largest** class (weights ≥ 1), while sklearn/LightGBM 'balanced' normalises to n/(K·n_k). The relative weights are the same, but the absolute scale differs, which interacts with `learning_rate` and leaf regularisation. This is an inference.
- Export formats via `save_model(format=...)`: default `cbm`, plus CoreML, ONNX-ML, PMML, JSON, C++ and Python. A `pool` is required for C++/Python/JSON export when the model has categorical features — [save_model doc](https://github.com/catboost/catboost/blob/master/catboost/docs/en/concepts/python-reference_catboost_save_model.md), [save-model params](https://github.com/catboost/catboost/blob/master/catboost/docs/en/_includes/work_src/reusage/python__save-model__full.md)
- I found **no published timing** for CatBoost on CPU at about 64k rows x 37 features x 16 classes (see Gaps).

**XGBoost [verified]:** 3.4.1, Apache-2.0, Python >=3.12 — [PyPI xgboost](https://pypi.org/pypi/xgboost/json). XGBoost's `multi:softprob` objective and `sample_weight` for class balancing are standard **[not re-verified]** — [XGBoost docs](https://xgboost.readthedocs.io/en/stable/parameter.html)

**sklearn HistGradientBoostingClassifier:** BSD-3, ships with scikit-learn 1.9.1 (cp314 wheels) — [PyPI scikit-learn](https://pypi.org/pypi/scikit-learn/json). It supports `class_weight='balanced'`, native categorical support and early stopping **[not re-verified]** — [sklearn HGB docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)

**TabPFN (Prior Labs) [verified from README and source unless marked]**
- Current models:
  - **TabPFN-3.5** is the default checkpoint (`tabpfn-v3.5-20260909.safetensors`, a single multitask checkpoint for classification and regression).
  - **TabPFN-3.5-Fast** is a smaller, faster variant.
  - Older checkpoints remain selectable through `TABPFN_MODEL_VERSION`: v2, v2.5, v2.6, v3.

  Sources: [TabPFN README](https://github.com/PriorLabs/TabPFN). The reports are TabPFN-2.5 [arXiv 2511.08667](https://arxiv.org/abs/2511.08667), TabPFN-3 [arXiv 2605.13986](https://arxiv.org/abs/2605.13986) and TabPFN-3.5 [arXiv 2609.17895](https://arxiv.org/abs/2609.17895); the v2 Nature paper is [doi 10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6).
- **Licenses:**
  - Code: Apache 2.0.
  - Weights: "The TabPFN-2.5, TabPFN-2.6, TabPFN-3, TabPFN-3.5 and TabPFN-3.5-Fast model weights are released under non-commercial licenses". The TabPFN-3.5 license is at huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE.
  - TabPFN-2 weights are under the "Prior Labs License (Apache 2.0 with an additional attribution requirement)".
  - A Commercial Enterprise License is available through sales@priorlabs.ai.

  Source: [TabPFN README](https://github.com/PriorLabs/TabPFN).
  - [search-snippet] The TabPFN-3.5 license allows testing, evaluation and internal benchmarking, but forbids commercial or production use of the models, their derivatives **and their outputs**. Fine-tuned models stay non-commercial — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895), [Wikipedia: TabPFN](https://en.wikipedia.org/wiki/TabPFN). One secondary blog describes it more permissively, which looks like a conflation with the TabPFN-3 license — [digitalapplied.com](https://www.digitalapplied.com/blog/tabpfn-3-5-tabular-foundation-model-when-to-use). (The HF license file could not be opened, so verify the exact text.)
- **Gated download:**
  - "On first use, TabPFN will automatically open a browser window where you can log in via PriorLabs and accept the license terms… Accepting the license unlocks the model weights download."
  - For headless or CI use, accept the license at ux.priorlabs.ai and set `TABPFN_TOKEN`. `TABPFN_NO_BROWSER` disables the browser flow.
  - Manual `.safetensors` download from HF is also documented.

  Source: [TabPFN README](https://github.com/PriorLabs/TabPFN).
- **Offline:** "TabPFN works offline once the weights are downloaded". Load weights with `model_path=` or `TABPFN_MODEL_CACHE_DIR`; keep the filename, because the version is inferred from it. "Your datasets stay local and are never sent to Prior Labs." Fitted estimators persist via `save_fitted_tabpfn_model` / `load_fitted_tabpfn_model` — [TabPFN README](https://github.com/PriorLabs/TabPFN), [model_loading.py](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/model_loading.py)
- **CPU limits:**
  - "On CPU, only moderate datasets are feasible (TabPFN-3, TabPFN-3.5 and TabPFN-3.5-Fast allow up to 5000 samples; older versions up to 1000)".
  - The limit can be overridden with `TABPFN_ALLOW_CPU_LARGE_DATASET=true`, with the caveat "large datasets can still be slow on CPU!".
  - "Use a GPU: TabPFN is slow to execute on a CPU."

  Source: [TabPFN README](https://github.com/PriorLabs/TabPFN).
- **Row and feature limits:**
  - TabPFN-3.5 and 3.5-Fast: "up to 1,000,000 rows and 20,000 features" (GPU) — [TabPFN README](https://github.com/PriorLabs/TabPFN).
  - Source-code inference configs: v2 is MAX_NUMBER_OF_SAMPLES=10,000, FEATURES=500, CLASSES=10; v2.5 is 50,000 samples, 2,000 features, 10 classes — [inference_config.py](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/inference_config.py).
- **Classes:**
  - v2 and v2.5 are capped at 10 classes. Beyond that, the `many_class` module in `tabpfn-extensions` is needed ("Handle multi-class classification problems that exceed TabPFN's built-in class limit") — [TabPFN README](https://github.com/PriorLabs/TabPFN).
  - TabPFN-3.5 has a native "many-class decoder" in the architecture (`tabpfn_v3_5.py`). The changelog says it "now runs one attention call per 64 classes… peak memory no longer grows with the class count" — [tabpfn_v3_5.py](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/architectures/tabpfn_v3_5.py), [CHANGELOG](https://github.com/PriorLabs/TabPFN/blob/main/CHANGELOG.md). The exact v3.5 maximum class count is stored in the gated checkpoint config and could not be read.
- **Inference cost:**
  - Each `predict` reprocesses the training set (in-context learning). Single-row prediction is "almost 100 times slower and more expensive" than batching.
  - `fit_mode="fit_with_cache"` caches the training representation; `TABPFN_MAX_BATCHED_TEST_ROWS` defaults to 32,768.
  - The docs say not to pre-scale or one-hot encode inputs.

  Source: [TabPFN README](https://github.com/PriorLabs/TabPFN).

**TabICL (Soda/Inria) [verified]**
- Checkpoints:
  - **TabICLv2** (default `tabicl-classifier-v2-20260212.ckpt`; classification and regression; README says ICML 2026, [arXiv 2602.11139](https://arxiv.org/abs/2602.11139)).
  - TabICLv1.1 (May 2025).
  - TabICLv1 ([ICML 2025, arXiv 2502.05564](https://arxiv.org/abs/2502.05564)).

  Source: [TabICL README](https://github.com/soda-inria/tabicl).
- License: the repo LICENSE is **BSD 3-Clause** ("Copyright (c) 2025, Soda team @ Inria"). Only `src/tabicl/forecast` (derived from TabPFN-TS) is under Apache 2.0. The README calls the project "open source (including pre-training), with a permissive license" — [TabICL LICENSE](https://github.com/soda-inria/tabicl/blob/main/LICENSE), [README](https://github.com/soda-inria/tabicl). The README does not separately name a license for the HF checkpoint files, and HF was unreachable (see Gaps).
- Hardware:
  - The device is auto-selected (CUDA → XPU → MPS → CPU). "For larger datasets, we recommend a GPU."
  - `offload_mode="auto"` enables CPU and disk offloading, which "can scale to even larger datasets (e.g., 500K samples)". `n_jobs` sets the PyTorch CPU threads.
  - AMP and FlashAttention are off on CPU.

  Sources: [README](https://github.com/soda-inria/tabicl), [_sklearn/classifier.py](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_sklearn/classifier.py).
- Data regime:
  - Benchmarked on "300 to 100,000 training samples and up to 2,000 features"; pre-trained on 300–48K samples and 2–100 columns.
  - "It can degrade when going much beyond 100 features", and below 300 samples is "not tested".
  - Complexity is O(n² + nm²). Fit plus predict on 50k x 100 takes "under 10 seconds" **on an H100**.

  Source: [README](https://github.com/soda-inria/tabicl).
- Classes: the pretrained head has `max_classes` 10 (training default) — [_train_config.py](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/train/_train_config.py). `support_many_classes=True` (the default) "performs mixed-radix ensembling during column-wise embedding and hierarchical classification during in-context learning. Required when the number of classes exceeds the model's max_classes limit" — [_sklearn/classifier.py](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_sklearn/classifier.py).
- Persistence and offline use:
  - `kv_cache` (default False) speeds up repeated predict calls at a memory cost.
  - `save(..., save_model_weights, save_training_data, save_kv_cache)` and `TabICLClassifier.load()` persist a fitted model.
  - `model_path=` and `allow_auto_download=False` allow use from a local checkpoint.
  - A `FinetunedTabICLClassifier` also exists.

  Source: [README](https://github.com/soda-inria/tabicl).

**Mitra / TabDPT / LimiX (brief)**
- Mitra (AutoGluon/AWS): the weights are Apache-2.0 per the HF model cards, and Mitra-v2 is also Apache-2.0 per its report [search-snippet] — [HF mitra-classifier](https://huggingface.co/autogluon/mitra-classifier), [arXiv 2609.04540](https://arxiv.org/abs/2609.04540).
- TabDPT: code is Apache-2.0 per [PyPI tabdpt](https://pypi.org/pypi/tabdpt/json). AutoGluon's TFM tutorial lists it as Apache-2.0 [search-snippet] — [AutoGluon foundational models tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html).
- LimiX: no license information was found.

**RealMLP / TabM (brief)**
- pytabkit 1.8.0 (Apache-2.0) packages RealMLP with tuned defaults; TabM is on PyPI as `tabm` 0.0.3 — [PyPI pytabkit](https://pypi.org/pypi/pytabkit/json), [PyPI tabm](https://pypi.org/pypi/tabm/json). Both are PyTorch MLPs that run on CPU, but this session found no CPU timings for 64k rows.

### Inferences
- With 64k rows, the CPU guardrail (5,000 samples) excludes TabPFN-3.x from the main dataset unless the pipeline subsamples to ≤5k context rows. With smallest classes of about 30 rows, a 5k subsample would retain only a handful of minority examples unless stratified with oversampling of rare classes. TabPFN is realistic only for Car (1.7k) and the 3k synthetic set, and only for **non-commercial evaluation**, unless v2 weights (Apache + attribution, 10 classes, 10k rows) are used.
- TabICLv2 is the license-clean TFM candidate and handles 16 classes through hierarchical classification. CPU cost at 64k x 37 with 5-fold CV is unknown and plausibly exceeds the 8-minute budget, because the H100 figure is about 10 s per fit and predict. **It must be timed locally** before inclusion; a sensible first step is Car, Adult-subsample and the 3k synthetic set.
- AutoGluon 1.6.3 cannot be installed on Python 3.14 (`<3.14`). If the CLI targets 3.14, AutoGluon can only be a reference baseline in a separate 3.13 environment.
- XGBoost 3.4.x drops Python 3.10 and 3.11 (`>=3.12`), which matters if the CLI supports older Pythons.

### Gaps
- Exact TabPFN-3.5 weight license text and HF gating behaviour (huggingface.co blocked). The exact max class count for TabPFN-3/3.5 is not in the open code.
- Whether TabICL checkpoints on HF carry a license different from the repo's BSD-3 (HF blocked).
- LimiX license and limits: nothing found. Mitra limits and CPU cost were not checked.
- CPU wall-clock for CatBoost, XGBoost, HGB, TabICL, RealMLP and TabM at 64k x 37 x 16 classes: no published figure found; this needs local measurement.
- LightGBM save formats and Optuna's license were not re-read from primary docs this session.

## Q2. Published benchmark evidence (TabArena, TabRepo, Grinsztajn, McElfresh, TabPFN, TabICL), incl. many-class / imbalance

### Takeaway
On TabArena, current default TFMs (TabPFN-3/3.5, TabICLv2) rank above tuned and ensembled GBDTs and deep models. Those TFM results are largely GPU-based, and the original v0.1 paper ran TFMs only on datasets within their limits (TabPFNv2 ≤10k rows, ≤500 features, ≤10 classes; TabICL ≤100k rows, ≤500 features, classification only). Among non-TFMs, tuned and ensembled RealMLP and CatBoost lead. No source found gives direct evidence for 16-class, severely imbalanced, macro-F1 settings like ours.

### Cited Findings
- TabArena (living benchmark):
  - "51 curated datasets (9–30 splits each) and 27+ methods, including 10+ tabular foundation models — over 50M trained models".
  - Methods are shown as "default / tuned / tuned + ensembled". Tuning uses "a search space of up to 200 configurations, bagging … (TabArena: 8 folds x 1 set)".
  - TabArena distinguishes "models" from "systems" (AutoGluon, TabPFN-3.5-Thinking, etc.).
  - BeyondArena extends it to 142 datasets, including temporal and grouped tasks, from tiny up to 1M rows.

  Sources: [TabArena README](https://github.com/autogluon/tabarena), [TabArena v0.1 paper arXiv 2506.16791](https://arxiv.org/abs/2506.16791), [NeurIPS 2025 D&B PDF](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf). Live leaderboard: [HF Space](https://huggingface.co/spaces/TabArena/leaderboard) (could not be fetched).
- TabArena paper [search-snippet]:
  - The best result for individual models usually comes from ensembling tuned configurations, and with tuning and ensembling the best deep learning methods match or beat GBDTs.
  - TFMs excel on smaller datasets.
  - TabPFNv2 was limited to 10,000 samples, 500 features and 10 classes; TabICL to classification with ≤100,000 samples and ≤500 features. Results outside a model's limits were imputed with a default RandomForest.
  - Each configuration's training was capped at 1 hour, and fewer than 1% hit the cap.

  Source: [arXiv 2506.16791 v4 HTML](https://arxiv.org/html/2506.16791v4).
- Current leaderboard numbers [search-snippet; differing views and versions, not directly comparable]:
  - The TabPFN-3.5 report says TabPFN-3.5-Thinking ranks first in Elo in all five leaderboard views, and TabPFN-3.5 second in all but TabArena-small — [arXiv 2609.17895](https://arxiv.org/pdf/2609.17895).
  - The TabAbax report table: TabPFN-3.5 (default) 1859 Elo, TabPFN-3.5-Fast 1772, RealMLP (tuned+ensembled) 1476 — [arXiv 2611.00562](https://arxiv.org/pdf/2611.00562).
  - Another report: TabPFN-3 (default) 1729, RealMLP (T+E) 1558, CatBoost (T+E) 1468 — [arXiv 2610.10317](https://arxiv.org/pdf/2610.10317).
  - A secondary blog (TabArena v0.1.4, June 2026): TabPFN-3 1673, TabICLv2 default 1596, CatBoost T+E 1417 — [ecorpit.com](https://ecorpit.com/tabular-foundation-models-tabpfn-vs-xgboost-enterprise-2026/).
- The TabICL README claims TabICLv2 "outperforms heavily tuned XGBoost, CatBoost, or LightGBM on TabArena on ~80% of datasets" — [TabICL README](https://github.com/soda-inria/tabicl)
- TabPFN v2 (Nature 2025) targeted datasets up to 10,000 samples and 500 features, with a 10-class limit (consistent with the v2 config in the source code) — [Nature doi](https://doi.org/10.1038/s41586-024-08328-6), [inference_config.py](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/inference_config.py)
- [not re-verified] Earlier literature:
  - Grinsztajn et al. 2022: tree ensembles beat deep nets on medium-sized (~10k-row) tabular data — [arXiv 2207.08815](https://arxiv.org/abs/2207.08815).
  - McElfresh et al. 2023: across 176 datasets, the NN vs GBDT gap is often smaller than the gain from light tuning of either, and TabPFN was strong on small datasets — [arXiv 2305.02997](https://arxiv.org/abs/2305.02997).
  - TabRepo (Salinas & Erickson 2024): a repository of precomputed model predictions enabling portfolio and ensemble simulation; the basis of AutoGluon's "zeroshot" portfolios — [arXiv 2311.02971](https://arxiv.org/abs/2311.02971).

### Inferences
- The published rankings use metrics such as ROC-AUC, log-loss and Elo over many datasets with GPU-enabled TFMs. They do **not** establish which model wins on a 16-class, imbalanced, macro-F1 problem on CPU. Our observed collapse of unweighted LightGBM (0.06–0.13 macro-F1) shows that the imbalance-handling choice matters more than the model family. Any TFM or other candidate must be checked on our data for minority-class recall, since TFMs have no class_weight knob; TabPFN's `balance_probabilities` option was not verified this session.
- For our dataset sizes, the clean CPU comparison is LightGBM vs CatBoost vs HGB vs XGBoost (all class-weighted), plus TabICLv2 if timing allows. TabPFN applies only to the small datasets.

### Gaps
- The live tabarena.ai / HF leaderboard and the TabArena paper's exact tables could not be fetched. Per-model Elo for LightGBM, XGBoost, HGB, TabM, Mitra, TabDPT and LimiX is unknown from this session.
- No published benchmark on many-class (more than 10) and severely imbalanced data with a macro-F1 metric was found.

## Q3. Tuning evidence and time-budgeted CPU tuning (Optuna, FLAML)

### Takeaway
TabArena reports separate default, tuned and tuned+ensembled results with up to 200 configurations per model; tuning plus ensembling is how GBDTs and MLPs reach their peak there. The size of the tuning gain on our data must be measured. Optuna (TPE) and FLAML (cost-frugal search for LightGBM) both run well inside the 8-minute CPU budget at small trial counts.

### Cited Findings
- TabArena tuning protocol: up to 200 configurations per model, 8-fold bagging, a 1-hour cap per configuration — [TabArena README](https://github.com/autogluon/tabarena), [arXiv 2506.16791 v4](https://arxiv.org/html/2506.16791v4) [search-snippet].
- [not re-verified] Probst, Boulesteix & Bischl 2019 ("Tunability", JMLR 20(53)) quantify per-hyperparameter tunability. For xgboost, tunability was concentrated in a few parameters such as nrounds, eta and the subsample/colsample settings — [JMLR](https://jmlr.org/papers/v20/18-444.html).
- Optuna 5.1.0 is on PyPI with Python 3.14 support — [PyPI optuna](https://pypi.org/pypi/optuna/json). FLAML 2.8.0 (MIT) — [PyPI flaml](https://pypi.org/pypi/flaml/json). FLAML's cost-frugal optimisation (CFO) and LightGBM-first defaults are described in Wang et al. 2021 [not re-verified] — [FLAML MLSys 2021](https://arxiv.org/abs/1911.04706).

### Inferences
- At about 100–150 s per 5-fold LightGBM CV on the 64k data, the 8-minute budget allows only 2–4 full-CV trials. Tuning therefore needs cheaper proxies: a 3-fold or holdout inner loop, early stopping on a validation fold, or FLAML's low-cost-first search. Only a final refit should use the full data.
- Because fold noise is about 0.015 macro-F1, a tuning gain smaller than that cannot be distinguished from noise with 5 folds.

### Gaps
- No primary-source numbers were read for the TabArena default→tuned gain per model, or for FLAML vs Optuna on CPU under tight budgets.

## Q4. Ensembles (Caruana, AutoGluon presets) and when they pay off

### Takeaway
The current AutoGluon (1.6.3) top preset `extreme_quality` is a GPU-recommended, 8-fold bagged, 1-hour portfolio. Its commercial portfolio contains CatBoost, LightGBM, RealMLP, TabICL and "NORI"; TabPFN-3 appears only in the separate `noncommercial` preset. Ensembling helps on TabArena, but on our CPU budget an ensemble is justified only if its CV gain exceeds about 0.015 macro-F1 across folds.

### Cited Findings
- AutoGluon `extreme_quality`:
  - Comments: "The recommended preset when a GPU is available… Far better than `best_quality` on datasets below 100000 samples… Every model in this preset is free for commercial use; `noncommercial` adds TabPFN-3… GPU STRONGLY RECOMMENDED".
  - Config: hyperparameters `commercial_2026_08_05`, `num_bag_folds: 8`, `time_limit: 3600`, ensemble_size 40.
  - `best_quality` uses the "zeroshot" portfolio with `auto_stack: True` and a 3600 s limit.
  - There is also a `zeroshot_2025_12_18_cpu` portfolio (used by `best_quality_v150` / `high_quality_v150`).

  Source: [AutoGluon presets_configs.py](https://github.com/autogluon/autogluon/blob/master/tabular/src/autogluon/tabular/configs/presets_configs.py).
- Model keys in `zeroshot_portfolio_commercial_2026_08_05`: CAT, GBM, NORI, REALMLP, TABICL — [portfolio file](https://github.com/autogluon/autogluon/blob/master/tabular/src/autogluon/tabular/configs/zeroshot/zeroshot_portfolio_commercial_2026_08_05.py), [hyperparameter_configs.py](https://github.com/autogluon/autogluon/blob/master/tabular/src/autogluon/tabular/configs/hyperparameter_configs.py). What "NORI" is was not identified.
- The TabArena paper reports that ensembling tuned configurations gives each model's best result [search-snippet] — [arXiv 2506.16791 v4](https://arxiv.org/html/2506.16791v4).
- [not re-verified] Background:
  - Caruana et al. 2004 ensemble selection: greedy forward selection with replacement from a model library, optimising the target metric on held-out data — [ICML 2004 PDF](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf).
  - AutoGluon-Tabular (Erickson et al. 2020): multi-layer stack ensembling with bagging — [arXiv 2003.06505](https://arxiv.org/abs/2003.06505).

### Inferences
- In our setting, an ensemble such as LightGBM + CatBoost averaging or Caruana selection over out-of-fold probabilities costs only the extra model's CV time. It is justified when (a) the second model's OOF macro-F1 is within noise of the first and (b) its errors are not highly correlated. Accept the ensemble only if the mean improvement across 5 folds exceeds about 0.015, or the paired per-fold improvement is consistent (for example, positive on 5 of 5 folds).
- Caruana selection can optimise macro-F1 directly on OOF predictions. Because the class-weighted probabilities are miscalibrated (per the LightGBM docs), per-class threshold or prior adjustment on OOF predictions may yield gains comparable to ensembling. This needs verification.

### Gaps
- TabArena's quantified ensemble-vs-single gains and compute cost were not retrieved. No source was found on ensemble gains specifically for macro-F1 with many classes.

## Q5. Matched compute budgets in benchmarks

### Takeaway
TabArena caps each configuration at 1 h, uses up to 200 configurations and 8-fold bagging, and gives AutoML "systems" a fixed time budget. AMLB uses 1 h and 4 h budgets. Both are far above our 60 s / 8 min, so published rankings are at best weak priors for our budget.

### Cited Findings
- TabArena: 1 h per-configuration cap; models tuned with up to 200 configurations; systems own their pipeline "inside the budget TabArena hands it" — [TabArena README](https://github.com/autogluon/tabarena), [arXiv 2506.16791 v4](https://arxiv.org/html/2506.16791v4) [search-snippet]
- AutoGluon presets default to `time_limit: 3600` — [presets_configs.py](https://github.com/autogluon/autogluon/blob/master/tabular/src/autogluon/tabular/configs/presets_configs.py)
- [not re-verified] AMLB (Gijsbers et al., JMLR 2024) evaluates AutoML frameworks with 1 h and 4 h budgets on 8-core cloud machines — [arXiv 2207.12560](https://arxiv.org/abs/2207.12560).

### Inferences
- A fair local comparison should give every candidate the same wall-clock budget, including CV and refit, on the same 16 threads. Report "default" and "budget-tuned" separately, mirroring TabArena's default/tuned/tuned+ensembled split but at our 60 s / 8 min budgets.

### Gaps
- The exact AMLB hardware and fold settings and the TabArena system time budgets were not re-read from primary sources this session.

## Recommended first benchmark set (synthesis, to verify locally)
1. LightGBM 4.7.0, `class_weight='balanced'` (the incumbent) plus a budget-tuned variant (FLAML or Optuna).
2. CatBoost 1.2.10 with `auto_class_weights='Balanced'` and `'SqrtBalanced'`, CPU, `thread_count=16`.
3. sklearn HistGradientBoosting with `class_weight='balanced'` (cheap, dependency-free).
4. Logistic regression and DecisionTree baselines (the DecisionTree scores 0.91 here).
5. XGBoost 3.4.1 with balanced `sample_weight`: optional and brief.
6. TabICLv2 (BSD-3): time it on CPU on the small datasets first, then on the 64k data with `offload_mode`. Include it only if it fits the budget.
7. TabPFN-3.5 or v2: small datasets only, evaluation only. The weights license forbids production or commercial use of 2.5 and later, including outputs. v2 has a 10-class cap.
8. RealMLP and TabM through pytabkit: low priority on CPU at 64k rows.
9. Ensembling: OOF Caruana selection or averaging of the top 2–3, accepted only if the gain clears about 0.015 macro-F1 consistently across folds.
