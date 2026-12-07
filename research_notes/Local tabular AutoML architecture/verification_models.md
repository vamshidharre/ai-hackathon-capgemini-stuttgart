# Verification of model-shortlist and benchmark claims against full primary sources (as of 2026-12-05)

This file checks the claims in `model_shortlist.md` that were tagged [search-snippet] or [not re-verified]. All sources below were opened in full on 2026-12-05: arXiv HTML or PDF, HuggingFace API, model cards and LICENSE files, the GitHub repos `autogluon/tabarena` and `PriorLabs/TabPFN`, the LightGBM 4.7.0 docs, the CatBoost docs (markdown versions), and the JMLR PDF.

Still blocked in this session: tabarena.ai, docs.priorlabs.ai, nature.com, PMC, Europe PMC, crossref and cs.cornell.edu (the Caruana PDF). The live TabArena leaderboard was read from the CSV files in the HuggingFace Space repo instead.

Each claim carries one status tag:
- **[VERIFIED]**: confirmed in a full primary source (quote or number given).
- **[CORRECTED]**: the original claim was wrong or imprecise; the corrected value is given.
- **[STILL UNVERIFIED]**: the full source could not be read.

## Q1. TabArena: protocol, foundation-model restrictions, default vs tuned vs ensembled GBDTs, current leaderboard

### Takeaway
TabArena-v0.1 (arXiv 2506.16791 v4, NeurIPS 2025 D&B spotlight) has a fixed protocol:
- **Validation and tuning**: 8-fold inner CV with CV-bagging; 1 default plus 200 random configurations per model; a 1-hour cap per configuration per outer split.
- **Outer splits**: 10×3-fold CV for datasets under 2,500 samples, otherwise 3 repeats.
- **Hardware**: GBDTs on CPU (8-core AWS M6i.2xlarge); TabM, ModernNCA and the foundation models on an L40S GPU.
- **Foundation-model limits**: TabPFNv2 ran only on datasets with ≤10k training samples, ≤500 features and ≤10 classes; TabICL only on classification with ≤100k samples and ≤500 features.

On the live leaderboard (HF Space data, updated 2026-12-03), default GPU foundation models occupy the top ~30 places. The best GBDT is LightGBM (tuned + ensembled) at Elo 1410, versus TabPFN-3.5 (default) at 1868 and TabICLv2 (default) at 1567. Tuning moves LightGBM much more than CatBoost: default 1182 → tuned 1367 for LightGBM, against 1363 → 1390 for CatBoost. The multiclass slice holds only 8 datasets, and the imbalanced-multiclass slice only 3.

### Cited Findings
**Paper version and scope**
- [VERIFIED] The latest arXiv version is v4, "last revised 3 Nov 2025". Comments: "Accepted (spotlight) at NeurIPS 2025 Datasets and Benchmarks Track… v3: NeurIPS camera-ready version." — [arXiv abs 2506.16791](https://arxiv.org/abs/2506.16791)
- [VERIFIED] "To initialize the leaderboard, we run 16 curated models… on 51 curated datasets" — [TabArena v4 HTML, §3](https://arxiv.org/html/2506.16791v4)

**Inner validation, bagging and tuning**
- [VERIFIED] Inner validation: "we default to using 8-fold cross-validation (with class-wise stratification for classification) and then employ cross-validation ensembles". "For all foundation models, we refit on training and validation data instead of using cross-validation ensembles, following recommendations from the authors of TabPFN and TabICL." The fold models are ensembled "by averaging their predictions, mirroring a bagging ensemble" — [TabArena v4, §2.1 and C.3](https://arxiv.org/html/2506.16791v4)
- [VERIFIED] HPO: "We evaluate 1 default and a fixed set of 200 randomly-sampled hyperparameter configurations for all models, except for TabICL and TabDPT", which are default-only. "Each hyperparameter configuration is validated using 8-fold (inner) cross-validation." — [TabArena v4, §2.1](https://arxiv.org/html/2506.16791v4)

**Time limit**
- [VERIFIED] "we restrict the time to evaluate one configuration on one train split of a dataset to 1 hour". "a model must finish training (across all 8 inner folds) within 1 hour, or its training will be gracefully stopped early". "for all models, less than 1% of all configurations reach the time limit of 1 hour". Exception: on CPU, ModernNCA and TabM runs are often early-stopped (see the GPU/CPU ablation in A.3) — [TabArena v4, §2.1, A.2, A.3](https://arxiv.org/html/2506.16791v4)

**Outer splits and metric**
- [VERIFIED] "(I) for datasets with less than 2,500 samples, we use 10 times repeated 3-fold outer cross-validation; (II) for all other datasets, we use 3 repeats." Class-wise stratified — [TabArena v4, §2.3](https://arxiv.org/html/2506.16791v4)
- [VERIFIED] Metric: Elo computed from "ROC AUC for binary classification, log-loss for multiclass classification, and RMSE for regression". 1000 Elo is calibrated to the default RandomForest, with 200 bootstrap rounds — [TabArena v4, §2.3](https://arxiv.org/html/2506.16791v4)

**Hardware**
- [VERIFIED] Recommended per configuration: "8 CPU cores, 32 GB of RAM, and 100 GB of disk space… 1 GPU with 48 GB VRAM for GPU-scaling models, such as foundation models" — [TabArena v4, §2.1](https://arxiv.org/html/2506.16791v4)
- [VERIFIED] Actual runs: "We run TabM, ModernNCA, and the foundation models on GPU and all other models, as well as AutoGluon, on CPU." CPU runs used "an M6i.2xlarge EC2 instance (eight cores Intel Xeon CPU)"; GPU runs used "an NVIDIA L40S with 48 GB VRAM and eight cores of an AMD EPYC 9334 CPU". Total compute was "~15 wall-clock years" — [TabArena v4, §3](https://arxiv.org/html/2506.16791v4)

**Foundation-model restrictions**
- [VERIFIED] "TabPFNv2, which is restricted to datasets with up to 10,000 training samples, 500 features, and 10 classes for classification tasks, and TabICL, which is constrained to classification tasks with up to 100,000 training samples and 500 features." This leaves 33 TabPFNv2-compatible datasets and 36 TabICL-compatible classification datasets (Fig. 4). Missing results are imputed with "RandomForest (default)" in the all-model leaderboard — [TabArena v4, §2.1, Fig. 4, A.1](https://arxiv.org/html/2506.16791v4)

**Reference pipeline and post-hoc ensembling**
- [VERIFIED] Reference pipeline: "AutoGluon… (version 1.3, with the best_quality preset and 4 hours for training)" — [TabArena v4, §2.3](https://arxiv.org/html/2506.16791v4)
- [VERIFIED] Post-hoc ensembling is a weighted mean, with weights "commonly obtained using greedy ensemble selection (GES)" (Caruana). The cross-model TabArena ensemble used "a portfolio of size 200 and 40 ensemble selection steps" — [TabArena v4, C.4, C.5](https://arxiv.org/html/2506.16791v4)

**Headline findings (paper)**
- [VERIFIED] "CatBoost is ranked first in the conventional tuning regime… after post-hoc ensembling, neural networks are the strongest single models". "the top three models in our leaderboard (TabM, LightGBM, RealMLP…) would all be worse than the actual fourth-best model (CatBoost) without post-hoc ensembling" — [TabArena v4, §3.1](https://arxiv.org/html/2506.16791v4)
- [VERIFIED] On compatible datasets, "TabPFNv2 outperforms related approaches by a large margin… TabPFNv2 with tuning and post-hoc ensembling again outperforms AutoGluon" — [TabArena v4, §3.1](https://arxiv.org/html/2506.16791v4)
- [VERIFIED] "gradient-boosted trees have strong performance given their training cost. RealMLP only starts to dominate them after a considerable amount of training time with an ensemble of 25+ configurations." Holdout validation instead of CV leaves "all models… greatly underestimated" — [TabArena v4, §3.1–3.2](https://arxiv.org/html/2506.16791v4)
- [VERIFIED] "a simulated ensembling pipeline using all models in TabArena outperforms all individual models and AutoGluon" — [TabArena v4, §3.2](https://arxiv.org/html/2506.16791v4)
- The original snippet's paraphrase ("best DL methods match or beat GBDTs with tuning and ensembling"; "TFMs excel on smaller datasets") is **[VERIFIED]** against the abstract: "deep learning methods have caught up under larger time budgets with ensembling… foundation models excel on smaller datasets" — [arXiv abs](https://arxiv.org/abs/2506.16791)

**Paper Table A.1 (v0.1 snapshot, with RF imputation)**

Columns: Elo / improvability / median train time in seconds per 1K samples. The paper calls the second column "Improvability"; the live leaderboard labels the same column "Improvability (%)".

| Model | Default (D) | Tuned (T) | Tuned + ensembled (T+E) |
|---|---|---|---|
| CatBoost | 1427 / 9.0% / 6.83 | 1469 / 7.8% / 1658 | 1482 / 7.6% |
| LightGBM | 1197 / 13.3% / 1.96 | 1446 / 9.0% / 417 | 1527 / 8.3% |
| XGBoost | 1225 / 12.4% / 1.94 | 1404 / 9.4% / 693 | 1440 / 9.1% |
| TabPFNv2 | 1309 | 1336 | 1405 |
| TabICL | 1383 | — | — |
| RealMLP | — | — | 1564 (top) |
| TabM | — | — | 1541 |

Source: [TabArena v4, Table A.1](https://arxiv.org/html/2506.16791v4).

**Live leaderboard: main view** [VERIFIED]

This is the "models" pool, imputation on, all tasks, all 51 datasets, 114 rows; the Space was last modified 2026-12-03. Source: [website_leaderboard.csv](https://huggingface.co/spaces/TabArena/leaderboard/resolve/main/data/entrants_models/imputation_yes/splits_all/tasks_all/datasets_all/website_leaderboard.csv).

| Model | Variant | Elo | Improvability | Hardware |
|---|---|---|---|---|
| TabPFN-3.5 | default | 1868 | 8.1% | GPU |
| TabPFN-3.5-Fast | default | 1780 | — | GPU |
| Mitra-v2 | default | 1770 | — | GPU |
| TabPFN-3 | default | 1629 | — | GPU |
| TabICLv2 | default | 1567 | 12.9% | GPU |
| RealTabPFN-2.5 | default | 1503 | — | GPU |
| RealMLP | T+E | 1480 | — | GPU |
| LightGBM | T+E | 1410 | 17.5% | CPU |
| CatBoost | T+E | 1401 | — | CPU |
| CatBoost | tuned | 1390 | — | CPU |
| LightGBM | tuned | 1367 | — | CPU |
| CatBoost | default | 1363 | 17.9% | CPU |
| XGBoost | T+E | 1359 | — | CPU |
| XGBoost | tuned | 1335 | — | CPU |
| XGBoost | default | 1207 | — | CPU |
| LightGBM | default | 1182 | 21.6% | CPU |
| TabPFNv2 | default | 1253 (35.29% of datasets imputed) | — | GPU |
| TabICL v1 | default | 1307 (29.41% imputed) | — | GPU |

- The top three entries are newer models: Causilo 1.5 (2026), LimiX-2-1016 (2004) and Kumo-Tabular (1973).
- Leaderboard-reported licenses:
  - Kumo-Tabular: "OpenMDW-1.1", commercial = True.
  - Causilo and LimiX-2: non-commercial.
  - TabPFN-3.5: "TabPFN-3.5 License v1.0 (non-commercial)".
  - TabICLv2: "BSD-3-Clause", commercial = True.

  Source: [same CSV](https://huggingface.co/spaces/TabArena/leaderboard/resolve/main/data/entrants_models/imputation_yes/splits_all/tasks_all/datasets_all/website_leaderboard.csv).

**Live leaderboard: multiclass and imbalanced slices** [VERIFIED]
- **Multiclass slice (8 datasets, no imputation)**:

  | Model | Elo | 95% CI |
  |---|---|---|
  | TabPFN-3.5 | 1858 | — |
  | TabICLv2 | 1538 | — |
  | LightGBM T+E | 1456 | — |
  | CatBoost T+E | 1438 | — |
  | CatBoost default | 1329 | — |
  | LightGBM default | 1241 | +184/−168 |

  Sources: [multiclass CSV](https://huggingface.co/spaces/TabArena/leaderboard/resolve/main/data/entrants_models/imputation_no/splits_all/tasks_multiclass/datasets_all/website_leaderboard.csv), [n_datasets.json](https://huggingface.co/spaces/TabArena/leaderboard/resolve/main/data/n_datasets.json)
- **Imbalanced-multiclass slice (3 datasets)**: CIs are very wide, e.g. LightGBM default 1300 +880/−652 and TabICLv2 1396 +519/−928. On this slice, CatBoost T+E (1481) and LightGBM tuned (1480) sit above TabICLv2 default (1396) — [imbalanced multiclass CSV](https://huggingface.co/spaces/TabArena/leaderboard/resolve/main/data/entrants_models/imputation_no/splits_all/tasks_multiclass/datasets_imbalanced/website_leaderboard.csv)
- **Definition of "imbalanced"**: `IMBALANCE_RATIO_THRESHOLD = 10.0` (largest class / smallest class) and `EXTREME_IMBALANCE_RATIO_THRESHOLD = 50.0`. The "small" size bucket is `max_train_rows <= 10_000` — [tabarena balance.py](https://github.com/autogluon/tabarena/blob/main/packages/tabarena/src/tabarena/benchmark/task/metadata/balance.py), [context.py](https://github.com/autogluon/tabarena/blob/main/packages/tabarena/src/tabarena/contexts/tabarena/context.py)

**Repo README and other reports**
- [VERIFIED] The README describes a "search space of up to 200 configurations, bagging under the arena's official validation protocol (TabArena: 8 folds x 1 set…)", and notes that BeyondArena "will superseed TabArena-v0.1 in the future" — [TabArena README](https://github.com/autogluon/tabarena)
- [VERIFIED, wording refined] The TabPFN-3.5 report says: "In all five views, TabPFN-3.5-Thinking ranks first in Elo. TabPFN-3.5 ranks second in every view except TabArena-small, where TabFM+ places between the two."
  - TabPFN-3.5-Thinking is proprietary: "The implementation details of TabPFN-3.5-Plus and TabPFN-3.5-Thinking are proprietary".
  - The report's timings used "24 CPU cores and one NVIDIA RTX Pro 6000 GPU".
  - "TabPFN-3.5… outperforms AutoGluon 1.6 extreme… by 130 Elo points in a fifth of the time."

  Source: [arXiv 2609.17895 HTML](https://arxiv.org/html/2609.17895)
- [CORRECTED / superseded] The snippet-derived Elo figures in `model_shortlist.md` were not re-read from their reports. They are superseded by the live CSV above:
  - TabAbax table: TabPFN-3.5 1859, Fast 1772, RealMLP T+E 1476.
  - arXiv 2610.10317: TabPFN-3 1729.
  - ecorpit blog: TabPFN-3 1673, TabICLv2 1596, CatBoost T+E 1417.

  Live values are TabPFN-3.5 1868, Fast 1780, RealMLP T+E 1480, TabPFN-3 1629, TabICLv2 1567 and CatBoost T+E 1401. Elo shifts whenever the pool of entrants changes, so cite numbers with their snapshot date — [live CSV](https://huggingface.co/spaces/TabArena/leaderboard/resolve/main/data/entrants_models/imputation_yes/splits_all/tasks_all/datasets_all/website_leaderboard.csv)

### Inferences
- The TabArena time scale is roughly 8 cores × up to 1 h × 201 configurations per model per split. That is orders of magnitude above an 8-minute, 16-core CPU budget, so only TabArena's **default** rows are a realistic prior for us.
  - Among defaults run on CPU, CatBoost (1363) is far ahead of XGBoost (1207) and LightGBM (1182).
  - LightGBM only overtakes CatBoost after heavy tuning plus ensembling.
  - This argues for CatBoost-default as a strong, cheap first candidate, while LightGBM benefits most from even light tuning.
- All TFM leaderboard results are GPU runs, and the metrics are log-loss/AUC, not macro-F1. The multiclass and imbalanced slices are too small (8 and 3 datasets) to say anything reliable about a 16-class, imbalanced, macro-F1 task.

### Gaps
- No TabArena result uses CPU-only TFMs or macro-F1. Per-dataset results are "not hosted" and would have to be regenerated with the repo scripts.
- The TabArena "system" time budgets (as opposed to per-config caps) were not read beyond AutoGluon's 4 h reference run.

## Q2. TabPFN: weight licenses (v2, 2.5, 2.6, 3, 3.5), limits, CPU guidance, Nature paper

### Takeaway
Only TabPFN **v2** weights permit commercial use. They are under the "Prior Labs License" v1.1: Apache-2.0 plus an attribution clause requiring "Built with PriorLabs-TabPFN".

The 2.5, 2.6, 3 and 3.5 weight licenses are **textually identical** apart from model names and dates. All are non-commercial and non-production, and outputs too "may be used only for Non-Commercial Purposes". A secondary blog's claim that TabPFN-3 is more permissive is therefore refuted.

Limits by version:
- v2 and v2.5 are capped at 10 classes.
- TabPFN-3 and 3.5 use a many-class decoder that is "non-parametric in the class count", trained for up to 160 classes.
- On CPU, TabPFN-3 and 3.5 are guarded at 5,000 samples (1,000 for older versions).

### Cited Findings
**TabPFN-3.5 license text** [VERIFIED] — ["TABPFN-3.5 License v1.0, Last Revised: September 9, 2026"](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE)
- Preamble: the weights are "freely available for your non-commercial and non-production use".
- §1c "Non-Commercial Purpose" means "use for testing, evaluation, or research not tied to commercial gain, production deployment, or revenue generation. This includes internal benchmarking, academic research, and experimentation… as well as Data Science Competitions…, provided the results are not used in commercial decision-making, client deliverables, or paid products/services."
- §1c also defines a Data Science Competition as "a publicly accessible contest hosted on established platforms (such as Kaggle, DrivenData, or ChallengeData) or by academic/non-profit institutions".
- §2d: "Outputs may be used only for Non-Commercial Purposes. Any use of Outputs in production systems, business processes, commercial research services, client deliverables, or revenue-generating activities requires a separate commercial license."
- §3d: "You may not Distribute, host, or make available the TABPFN-3.5 Model or any Derivative as part of a hosted, managed, API, or SaaS service (whether paid or free) without a separate commercial license".
- §4a forbids use "for any commercial or production purposes".
- Fine-tuned versions are "Derivatives" and inherit the restrictions (§1a, §2a).
- "This License is not available to consumers within the meaning of Section 13 of the German Civil Code (BGB)". Governing law is German, with courts in Berlin.
- The snippet claim (testing, evaluation and benchmarking allowed; commercial or production use of models, derivatives and outputs forbidden) is therefore **[VERIFIED]**.

**Other non-commercial licenses** [VERIFIED by diff]
- [TabPFN-3 License v1.0, 24 Mar 2026](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE) differs from 3.5 only in the "Last Revised" date.
- [TabPFN-2.5 License v1.1, 9 Dec 2025](https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE) differs only in name, version, date and copyright year.
- [TabPFN-2.6 License v1.0, 24 Mar 2026](https://huggingface.co/Prior-Labs/tabpfn_2_6/blob/main/LICENSE) has the same structure.
- [CORRECTED] The digitalapplied.com description of a more permissive license is refuted for TabPFN-3 as well.

**Model-card summaries** [VERIFIED]
- All Prior-Labs model cards for 2.5, 3 and 3.5 say: "The key restriction is that the model, its derivatives, and its outputs cannot be used for any commercial or production purpose. This includes… competitive benchmarking for procurement, client deliverables, or using the model's results for internal commercial decision-making." — [tabpfn_3_5 README](https://huggingface.co/Prior-Labs/tabpfn_3_5)

**TabPFN v2 license** [VERIFIED] — ["Prior Labs License Version 1.1, May 2025"](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt)
- It is "a derivative of the Apache 2.0 license… with a single modification: The added Paragraph 10 introduces an enhanced attribution requirement".
- §10: if you distribute or make available the work or a product containing it, you must "prominently display 'Built with PriorLabs-TabPFN'". Models trained or distilled from it must have names beginning with "TabPFN".
- "internal benchmarking and testing without external communication shall not qualify as distribution… and no attribution… shall be required."
- The v2 card lists "Hardware: 16GB+ RAM, CPU (GPU optional)".

**Gating** [CORRECTED / refined]
- The HF API reports `gated: False` for all Prior-Labs repos (tabpfn_3_5, tabpfn_3, tabpfn_2_5, tabpfn_2_6, TabPFN-v2-clf), even though the cards carry `extra_gated_fields`.
- A HEAD request on `tabpfn-v3.5-fast-20260909.safetensors` returned HTTP 302 (a redirect to the CDN) rather than 401. The CDN host was blocked here, so the download itself was not completed.
- License acceptance is by conduct: "By downloading, accessing, using… you agree to the terms of this License."

  Sources: [HF API tabpfn_3_5](https://huggingface.co/api/models/Prior-Labs/tabpfn_3_5), [3.5 LICENSE](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE). The `tabpfn` package's own browser/token flow (README) is a separate mechanism.

**Limits by version** [VERIFIED]

| Version | Samples | Features | Classes | Source |
|---|---|---|---|---|
| v2 | `MAX_NUMBER_OF_SAMPLES=10_000` | 500 | 10 | [inference_config.py](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/inference_config.py) |
| v2.5 | 50,000 | 2,000 | 10 | [inference_config.py](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/inference_config.py) |
| TabPFN-3 | "up to 1M samples" | "≤2000 features" | trained for up to 160 classes (see below) | [tabpfn_3 card](https://huggingface.co/Prior-Labs/tabpfn_3) |
| TabPFN-3.5 | — | "a feature limit of 20,000" per checkpoint | "many-class classification" retained (see below) | [tabpfn_3_5 card](https://huggingface.co/Prior-Labs/tabpfn_3_5) |

- The v2.5 card adds "Not tested for >50 000 samples or > 2000 features" — [tabpfn_2_5 card](https://huggingface.co/Prior-Labs/tabpfn_2_5).
- The TabPFN-3 card adds "Performance not guaranteed above 1M train samples or >2000 features" — [tabpfn_3 card](https://huggingface.co/Prior-Labs/tabpfn_3).
- TabPFN-3.5 also ships an experimental `tabpfn-v3.5-20260909_multiclass.safetensors`, described as "Slightly different architecture, with sometimes better performance on multiclass classification. Experimental." — [tabpfn_3_5 card](https://huggingface.co/Prior-Labs/tabpfn_3_5)

**Classes** [VERIFIED, closes a Gap in model_shortlist.md]
- TabPFN-3's decoder "is non-parametric in the class count, enabling native support for an arbitrary number of classes". The report states it was "trained to support up to 160 classes"; the many-class benchmark goes up to 100 classes — [TabPFN-3 report, arXiv 2605.13986](https://arxiv.org/html/2605.13986)
- TabPFN-3.5 "retains… many-class classification" — [TabPFN-3.5 report](https://arxiv.org/html/2609.17895)

**CPU guidance** [VERIFIED; unchanged from model_shortlist.md]
- "On CPU, only moderate datasets are feasible (TabPFN-3, TabPFN-3.5 and TabPFN-3.5-Fast allow up to 5000 samples; older versions up to 1000)".
- `TABPFN_ALLOW_CPU_LARGE_DATASET=true` overrides the guard: "large datasets can still be slow on CPU!"

  Source: [TabPFN README](https://github.com/PriorLabs/TabPFN)

**Nature 2025 paper** [STILL UNVERIFIED]
- Hollmann et al., "Accurate predictions on small data with a tabular foundation model", Nature, 9 Jan 2025, doi 10.1038/s41586-024-08328-6. The citation was read from the [v2 HF card](https://huggingface.co/Prior-Labs/TabPFN-v2-clf).
- The paper itself could not be opened (nature.com and PMC are blocked), so its headline claims, such as the size of the speed-up over tuned baselines, are not verified here.
- Indirect confirmation of v2's regime:
  - TabPFN-2.5 report: "TabPFNv2… scaled this idea into a practical model for datasets up to 10,000 samples" — [arXiv 2511.08667](https://arxiv.org/html/2511.08667)
  - TabArena: "TabPFNv2… outperforms AutoGluon, confirming the results by Hollmann et al." — [TabArena v4](https://arxiv.org/html/2506.16791v4)

### Inferences
- **Hackathon use**: a corporate hackathon (Capgemini) is probably not a "Data Science Competition" as defined, since it is neither hosted on an established public platform nor run by an academic or non-profit institution. Using TabPFN-2.5+ outputs in a delivered tool or for client work would breach §2d. TabPFN-2.5+ is safe only for internal, non-commercial evaluation. TabPFN v2 is the only commercially usable checkpoint, with attribution if distributed, and it caps at 10 classes and 10k samples.
- Our main dataset has 16 classes and 64k rows. Even a licensed TabPFN-3.5 would need a GPU, or the CPU-guard override with subsampling to about 5k rows.

### Gaps
- Nature paper text: blocked.
- Absolute CPU runtimes for TabPFN-3 and 3.5 were not found in text form.

## Q3. TabICL / TabICLv2: claims, limits, CPU feasibility, checkpoint license

### Takeaway
Both TabICL HF repos declare **BSD-3-Clause**, matching the code license. This closes the earlier gap and makes TabICLv2 the commercially usable TFM.

Classes: TabICL handles more than 10 classes through hierarchical classification (v1), and v2 adds mixed-radix ensembling. Both were pretrained with at most 10 classes.

Hardware: the papers report GPU timings. The only CPU statement is a relative one: TabICLv2 is 11.8× faster than TabPFN-2.5 on CPU at 10K samples.

### Cited Findings
**HF checkpoint license** [VERIFIED]
- `jingang/TabICL` (cardData `license: bsd-3-clause`) hosts `tabicl-classifier-v1-20250208.ckpt`, `…v1.1-20250506.ckpt`, `tabicl-classifier-v2-20260212.ckpt` and `tabicl-regressor-v2-20260212.ckpt`.
- `jingang/TabICL-clf` is also `bsd-3-clause`. Neither repo is gated.

  Sources: [HF API jingang/TabICL](https://huggingface.co/api/models/jingang/TabICL), [HF jingang/TabICL](https://huggingface.co/jingang/TabICL). The TabArena leaderboard also lists TabICLv2 as "BSD-3-Clause", commercial = True — [live CSV](https://huggingface.co/spaces/TabArena/leaderboard/resolve/main/data/entrants_models/imputation_yes/splits_all/tasks_all/datasets_all/website_leaderboard.csv)

**TabICL v1** (arXiv 2502.05564 v2, 24 May 2025) [VERIFIED] — [arXiv abs](https://arxiv.org/abs/2502.05564), [HTML](https://arxiv.org/html/2502.05564)
- Scope and scale: "a tabular foundation model for classification, pretrained on synthetic datasets with up to 60K samples and capable of handling 500K samples on affordable resources".
- Memory: "TabICL handles up to 500K samples and 500 features with around 20GB of GPU memory". With CPU and disk offloading, "100K samples and 500 features using only 5 GB of GPU memory and 32 GB of RAM".
- Results: "Across 200 classification datasets from the TALENT benchmark, TabICL is on par with TabPFNv2 while being systematically faster (up to 10 times)… On 53 datasets with over 10K samples, TabICL surpasses both TabPFNv2 and CatBoost."
- Timing: "the geometric mean training+inference time per 1K samples for TabICL is 1.1 seconds, while tuning CatBoost on a CPU takes around 3 minutes". TabICL times are on an A100 GPU. At 10,000 samples × 100 features, TabICL takes "roughly 20 seconds versus 1 minute 40 seconds for TabPFNv2".
- Many classes: "We tackle many-class classification problems (>10 classes) through hierarchical classification… depth r=⌈log10 k⌉". On "the 12 datasets with more than 10 classes", TabICL "still achieves the second best result". Pretraining sampled "classes (≤10)" and "features (≤100)".

**TabICLv2** (arXiv 2602.11139 v2, 16 Sep 2026) [VERIFIED] — [arXiv abs](https://arxiv.org/abs/2602.11139), [HTML](https://arxiv.org/html/2602.11139)
- Headline: "On the TabArena and TALENT benchmarks, TabICLv2 without any tuning surpasses the performance of the current state of the art, RealTabPFN-2.5 (hyperparameter-tuned, ensembled, and fine-tuned on real data)". It "generalizes effectively to million-scale datasets under 50 GB GPU memory".
- Classes: "Like many TFMs, TabICLv2 is pretrained with up to 10 classes." Mixed-radix ensembling plus hierarchical classification "enables TabICLv2 to handle an arbitrary number of classes". On TALENT datasets with more than 10 classes, it "substantially outperforms all baselines"; the ECOC wrapper is "slightly better but 3× slower".
- Speed: "for 100 features, TabICLv2 is faster than TabPFN-2.5 across all hardware… 10.6× on an H100 GPU at 50K samples. The efficiency gap is even more pronounced on CPU, reaching 11.8× at just 10K samples."
- Scale: "under 24 GB CPU and 50 GB GPU to process a table with 1M samples and 500 features within 450 seconds".
- Versus GBDTs: "TabICLv2 also substantially outperforms heavily tuned traditional methods, such as CatBoost and XGBoost, despite requiring orders of magnitude less training time."
- Evaluation note: its TabArena evaluation covered "38 classification with ≤10 classes".
- The README's "~80% of datasets" claim was read earlier from GitHub and was not re-checked here.

**TabPFN-3 report on TabICLv2** [VERIFIED]
- "the next best model is TabICLv2 at 0.89 [normalized ROC-AUC OvR] using its many-class wrapper to go beyond its 10 classes limit" — [arXiv 2605.13986](https://arxiv.org/html/2605.13986)

### Inferences
- TabICLv2 is the only top-30 TFM on the live leaderboard that is both permissively licensed and native to more than 10 classes.
- CPU feasibility at 64k rows × 37 features × 16 classes is undocumented in absolute terms. The relative CPU speed-up over TabPFN-2.5 is encouraging, but local timing remains mandatory.
- 16 classes means two-level hierarchy or mixed-radix ensembling, which adds compute.

### Gaps
- Absolute CPU runtimes appear only in TabICLv2 Fig. 6 (an image) and were not extracted.
- No TabICL result on macro-F1 or on severely imbalanced data.

## Q4. Older literature: Grinsztajn 2022, McElfresh 2023, TabRepo, Caruana 2004, AMLB 2024

### Takeaway
The classic findings hold, with important scope caveats.
- **Grinsztajn**: binarised and **balanced** all classification targets and truncated training sets to 10k rows. It says nothing about many-class or imbalanced settings.
- **McElfresh**: found light GBDT tuning often matters more than the NN-vs-GBDT choice. CatBoost and TabPFN (v1, 3,000-sample subsampling) were the two best overall.
- **TabRepo**: a CPU-only portfolio plus Caruana ensembling beat AutoGluon at 1 h, 4 h and 24 h budgets, and tuned + ensembled CatBoost alone was "surprisingly strong".
- **AMLB**: used 1 h and 4 h budgets on 8-vCPU, 32 GB m5.2xlarge machines.

### Cited Findings
**Grinsztajn et al. 2022** [VERIFIED; scope CORRECTED] — [arXiv PDF](https://arxiv.org/pdf/2207.08815)
- Main finding: "tree-based models remain state-of-the-art on medium-sized data (∼10K samples) even without accounting for their superior speed". 45 datasets; "20 000 compute hours".
- Setup:
  - "Medium-sized training set: We truncate the training set to 10,000 samples"; the 50,000-row regime appears only in the appendix.
  - "Balanced classes: For classification, the target is binarised if there are several classes, by taking the two most numerous classes, and we keep half of samples in each class."
  - "We remove categorical features with more than 20 items."
  - Random search "of ≈ 400 iterations per dataset, on CPU for tree-based models".

**McElfresh et al. 2023/2024** (arXiv v4, 15 Jul 2024) [VERIFIED, refined] — [arXiv abs](https://arxiv.org/abs/2305.02997), [PDF](https://arxiv.org/pdf/2305.02997)
- Scope: "19 algorithms across 176 datasets", "up to 30 hyperparameter settings", "10 folds for each dataset".
- Tuning vs model family: "for roughly one-third of all datasets, light hyperparameter tuning on CatBoost or ResNet increases performance more than choosing among GBDTs and NNs".
- Best overall: "over all 176 datasets, the two best-performing algorithms are CatBoost and TabPFN". TabPFN achieves "nearly the same performance as CatBoost", while "the best out of all algorithms, CatBoost, only achieved an average rank of 5.06". On the 57 datasets of size ≤1250, "TabPFN achieves the best average performance".
- TabPFN runs: these used TabPFN v1 "with a random sample of size 3000".
- Data irregularity: "GBDTs are much better than NNs at handling skewed or heavy-tailed feature distributions and other forms of dataset irregularities".

**TabRepo** (Salinas & Erickson; arXiv v3, 26 Aug 2024) [VERIFIED] — [arXiv abs](https://arxiv.org/abs/2311.02971), [HTML v3](https://arxiv.org/html/2311.02971v3)
- Scale: "1310 models evaluated on 200 classification and regression datasets".
- Tuning alone: "ensembling a model family after tuning does not outperform current AutoML systems".
- Portfolios:
  - "Ensembles of portfolio configurations can beat all AutoML frameworks for all metrics for 1h, 4h and 24h budget without requiring stacking."
  - "a portfolio of size 3 is sufficient to outperform all AutoML systems except AutoGluon, and a portfolio of size 15 is sufficient to outperform AutoGluon."
  - Gains saturate "around 150 offline configurations or offline datasets".
- CatBoost: "a baseline consisting of tuning and ensembling CatBoost models is surprisingly strong and outperforms multiple AutoML methods".
- Hardware: the main results used "only CPU models".

**Caruana et al. 2004** [STILL UNVERIFIED in original; algorithm CORROBORATED]
- cs.cornell.edu was blocked, so the original PDF was not read.
- TabRepo's restatement corroborates the method: the procedure "selects models by iteratively picking the model such that the average of selected models' predictions minimizes the error… the sum is performed over the vector of model indices which allow to potentially select a model multiple times", which is selection with replacement — [TabRepo HTML](https://arxiv.org/html/2311.02971v3)
- TabArena likewise calls it "greedy ensemble selection (GES)" — [TabArena v4 C.4](https://arxiv.org/html/2506.16791v4)

**AMLB** (Gijsbers et al., JMLR 25(101):1–65, 2024) [VERIFIED; refines "8-core"] — [JMLR page](https://jmlr.org/papers/v25/22-0493.html), [PDF](https://jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- Scope: "9 well-known AutoML frameworks across 71 classification and 33 regression tasks".
- Hardware: "m5.2xlarge instances… 32 GB memory, 8 vCPUs (Intel Xeon Platinum 8000 series Skylake-SP…)… 100 GB of gp3-SSD".
- Budgets: "two different time constraints (1 and 4 hours)", plus "one hour leeway for data loading, making predictions, and cleanup operations, but this is not communicated to the AutoML frameworks".
- Metrics: "AUC for binary classification, log loss for multi-class classification and root mean-squared error (rmse) for regression".
- Folds: 10-fold CV per task (the text refers to "the 10-fold cross-validation").

### Inferences
- None of these benchmarks uses macro-F1 or many-class imbalanced data. Grinsztajn explicitly removed multiclass and imbalance.
- TabRepo's result that a small portfolio of 3–15 complementary configurations plus Caruana ensembling beats tuning a single family suggests a better use of the 8-minute budget: a few diverse defaults (CatBoost, LightGBM, plus one other) with OOF Caruana selection, rather than one long Optuna run.

### Gaps
- The Caruana 2004 original text (selection details such as bagged selection and initialisation with the N best models) was not readable.

## Q5. CatBoost and LightGBM documentation details

### Takeaway
The earlier LightGBM and CatBoost claims are confirmed, with two corrections:
1. **CatBoost ONNX and CoreML export do not support models with categorical features**, and PMML requires one-hot encoding of categoricals.
2. **LightGBM documents unseen categories at predict time as missing values** (pandas category input).

CatBoost's docs do not state unseen-category handling explicitly; it follows from the CTR formula (see below). CatBoost `thread_count` defaults to −1, meaning all cores, and on CPU "doesn't affect results".

### Cited Findings
**LightGBM** (docs v4.7.0)
- [VERIFIED] `class_weight`: "Use this parameter only for multi-class classification task; for binary classification task you may use is_unbalance or scale_pos_weight parameters. Note, that the usage of all these parameters will result in poor estimates of the individual class probabilities…". 'balanced' uses "n_samples / (n_classes * np.bincount(y))" — [LGBMClassifier](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html)
- [VERIFIED] `is_unbalance`: "used only in binary and multiclassova applications". It "will also result in poor estimates of the individual class probabilities" and "cannot be used at the same time with scale_pos_weight" — [Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- [VERIFIED] `deterministic`: default false, "used only with cpu device type". It "should ensure the stable results when using the same data and the same parameters (and different num_threads)", "may slow down the training", and the docs advise also setting "force_col_wise=true or force_row_wise=true". Results still differ across versions, compilers and systems — [Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- [VERIFIED] Categorical parameter defaults: `max_cat_to_onehot` = 4 ("when number of categories of one feature smaller than or equal to max_cat_to_onehot, one-vs-other split algorithm will be used"), `cat_smooth` = 10.0 ("reduce the effect of noises in categorical features, especially for categories with few data"), `min_data_per_group` = 100, `max_cat_threshold` = 32, `cat_l2` = 10.0 — [Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- [VERIFIED, new] Categorical guidance:
  - "At predict() time, categories not seen during training will be treated as missing values."
  - "Use min_data_per_group, cat_smooth to deal with over-fitting (when #data is small or #category is large)."
  - "For a categorical feature with high cardinality (#category is large), it often works best to treat the feature as numeric, either by simply ignoring the categorical interpretation of the integers or by embedding the categories in a low-dimensional numeric space."
  - Codes must be non-negative int32; "negative values will be treated as missing".

  Source: [Advanced Topics](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html)
- [VERIFIED] Save formats: `save_model` ("Save Booster to file", a text model), `model_to_string` / `model_from_string`, and `dump_model` ("Dump Booster to JSON format") — [Booster API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html). Pickle/joblib support was not re-checked in the docs.

**CatBoost** (docs, markdown versions)
- [VERIFIED] `auto_class_weights`:
  - "Balanced: CW_k = max_{c=1..K}(Σ_{t_i=c} w_i) / Σ_{t_i=k} w_i"
  - "SqrtBalanced": the square root of that ratio.
  - Default "None — All class weights are set to 1".
  - "Do not use this parameter with class_weights and scale_pos_weight". Supported on CPU and GPU.

  Source: [Common parameters](https://catboost.ai/docs/en/references/training-parameters/common.md)
- [VERIFIED] `thread_count`: "The number of threads to use during the training… For CPU: Optimizes the speed of execution. This parameter doesn't affect results." Default "-1 (the number of threads is equal to the number of processor cores)" — [Performance settings](https://catboost.ai/docs/en/references/training-parameters/performance.md)
- [CORRECTED] `save_model` formats:
  - "cbm — CatBoost binary format".
  - "coreml — Apple CoreML format (only datasets without categorical features are currently supported)".
  - "json", "python — Standalone Python code", "cpp — Standalone C++ code".
  - "onnx — ONNX-ML format (only datasets without categorical features are currently supported)".
  - "pmml — PMML version 4.3… Categorical features must be interpreted as one-hot encoded during the training", set via `one_hot_max_size`.
  - `pool` "is required if the model contains categorical features and the output format is cpp, python, or JSON".

  Source: [save_model](https://catboost.ai/docs/en/concepts/python-reference_catboost_save_model.md)
- [VERIFIED] "Do not use one-hot encoding during preprocessing. This affects both the training speed and the resulting quality." — [Categorical features](https://catboost.ai/docs/en/features/categorical-features.md)
- [STILL UNVERIFIED as an explicit doc statement] Unseen categories at predict time in CatBoost. No page read states the behaviour. The CTR formulas, e.g. "ctr = (countInClass + prior)/(totalCount + 1)", where `prior` is "a number (constant) defined by the starting parameters", imply that a category never seen in training (countInClass = totalCount = 0) gets CTR = prior. This is an inference — [Transforming categorical features to numerical](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic.md)

### Inferences
- For a single-file offline model with categoricals, use CatBoost's native `.cbm` (or JSON/Python/C++ with `pool`), not ONNX.
- For LightGBM with pandas categoricals, unseen categories degrade to "missing", which is safe. High-cardinality columns are better passed as numeric codes or encodings.
- CatBoost `Balanced` weights scale to the largest class (minority weights > 1). LightGBM 'balanced' uses n/(K·n_k). The relative weights are the same; the absolute scale differs.

### Gaps
- An explicit CatBoost doc statement on unseen categories was not found.
- LightGBM pickle/joblib guidance was not re-read.

## Q6. FLAML (Wang et al., MLSys 2021) and Optuna license

### Takeaway
FLAML's search picks learners in proportion to 1/ECI (estimated cost for improvement). It uses randomized direct search, which comes from Wu et al. 2021 (CFO), not the FLAML paper itself, and grows the sample size adaptively. The search moves from cheap to expensive trials; LightGBM has the lowest initial cost constant. Optuna is MIT-licensed.

### Cited Findings
**FLAML** (arXiv 1911.04706 v3, 19 May 2021) [VERIFIED] — [arXiv abs](https://arxiv.org/abs/1911.04706), [PDF](https://arxiv.org/pdf/1911.04706)
- Claim: "It significantly outperforms top-ranked AutoML libraries on a large open source AutoML benchmark under equal, or sometimes orders of magnitude smaller budget constraints", with "time budget from one minute to one hour".
- Search behaviour: "the search tends to gradually move from cheap trials and inaccurate models to expensive trials and accurate models". "each learner l is chosen with probability proportional to 1/ECI(l)". Hyperparameters come from "the randomized direct search method", whose implementation "follows (Wu et al., 2021)". Sample size is multiplied by "c = 2" when needed.
- Initial cost constants: "{'lightgbm':1, 'xgboost':1.6, 'extra tree':1.9, 'rf':2, 'catboost':15, 'lr':160}". The paper's case study starts with LightGBM ("tree num: 4, leaf num: 4").
- [CORRECTED] "Cost-frugal optimisation (CFO)" is the Wu et al. 2021 method that FLAML adopts, not the FLAML paper's own term.

**Optuna** [VERIFIED; closes a Gap]
- "MIT License… Copyright (c) 2018 Preferred Networks, Inc." — [Optuna LICENSE](https://github.com/optuna/optuna/blob/master/LICENSE)

### Inferences
- CatBoost's cost constant is 15× LightGBM's. Under an 8-minute CPU budget, FLAML will naturally spend most early trials on LightGBM and XGBoost, which fits a "LightGBM tuned + CatBoost default" design.

### Gaps
- No primary-source head-to-head of FLAML vs Optuna under minute-scale CPU budgets was read.
- The Wu et al. 2021 CFO paper itself was not opened.
