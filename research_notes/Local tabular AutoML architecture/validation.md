# Validation splits and generalization estimates after automated model selection (tabular classification)

Method note: this session's network blocked direct fetches of scikit-learn.org and arxiv.org (DNS failure from the sandbox), so the findings below come from web-search excerpts of primary pages (sklearn docs 1.6-1.9, JMLR, PMC, Springer, arXiv abstracts, AutoGluon docs), not full-text reads. Exact formulas, numbers, and sklearn 1.8 parameter lists should be checked against the linked pages before they are hard-coded. Each item is marked as a published finding (Cited Findings) or as a recommendation or inference that needs checking on our own datasets (Inferences).

## 1. Duplicate grouping, entity grouping and sklearn group splitters

### Takeaway
Ignoring dependence between rows (exact or near duplicates, rows from the same entity such as a SKU, customer or patient) is a documented, common source of inflated estimates. A group-aware split is the right default whenever the deployment target is new entities. sklearn's StratifiedGroupKFold keeps groups disjoint across folds, but its class stratification is only best-effort and degrades when a few groups are large. The 0.952 vs 0.909 macro-F1 gap we saw is consistent with the published literature on leakage.

### Cited Findings
- Kapoor & Narayanan (Patterns, 2023) describe leakage as "a widespread problem" that "has led to severe reproducibility failures". It affects at least 294 papers across 17 disciplines, and they give a taxonomy of 8 leakage types covering data collection, preprocessing, modelling and evaluation. In their civil-war case study, once leakage was corrected the "ML models no longer perform substantively better than decades-old LR models" — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [arXiv 2207.07048](https://arxiv.org/abs/2207.07048v1); [project site](https://reproducible.cs.princeton.edu/). (A secondary page cites 329 papers instead of 294. Use the journal figure — [dataeval docs](https://dataeval.readthedocs.io/en/latest/concepts/Leakage.html).)
- Roberts et al. (2017, Ecography 40(8):913-929): when data have temporal, spatial, hierarchical or phylogenetic structure, "these structures are regularly ignored, resulting in serious underestimation of predictive error". Block CV "is nearly universally more appropriate than random cross-validation if the goal is predicting to new data or predictor space". They recommend blocking "wherever dependence structures exist in a dataset, even if no correlation structure is visible in the fitted model residuals". They also warn that blocking can "unwittingly induce extrapolations" by restricting the predictor ranges seen in training — [Roberts et al. 2017 PDF](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf); [Dryad data](https://datadryad.org/stash/dataset/doi:10.5061/dryad.737gk)
- sklearn StratifiedGroupKFold (docs 1.8/stable): stratification is approximate, kept only as far as the non-overlapping-group constraint allows. When a few groups hold many samples, stratification may not be feasible and behaviour approaches plain GroupKFold. Each group appears exactly once in a test set, so you need at least as many distinct groups as folds. Shuffling only reorders groups with similar class distributions; there is no global shuffle. The docs state that class stratification solves an engineering problem rather than a statistical one — [sklearn 1.8 StratifiedGroupKFold](https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html); [stable](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html); [1.9](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

### Inferences
- Our setup (groups = hash of all feature values) is a sound, deterministic floor for exact duplicates. Our own measurement (random stratified 0.952 vs grouped 0.909 macro-F1 for a DecisionTree with 7,854 duplicate rows) is an in-house finding, not a published one. It matches the direction Kapoor & Narayanan and Roberts et al. report.
- Near duplicates (recommendation, needs testing): build a second grouping key by hashing a canonicalised row. Round numerics to a fixed number of significant digits, lowercase and strip strings, and drop ID-like columns before hashing. For rows that are "almost" equal, take connected components of a radius graph (for example sklearn NearestNeighbors with radius=epsilon on scaled numerics) and use the component ID as the group. Run union-find across the exact-hash, near-hash and entity keys so that every dependence is respected at once.
- Inferring an unknown entity key such as a SKU (heuristic; verify on our data):
  1. Read the data dictionary or column names. Match a regex such as `(sku|item|product|article|part|customer|client|account|patient|subject|user|store|device|serial|_id$|^id_)`.
  2. Shortlist columns whose cardinality ratio n_unique / n_rows lies roughly between 0.001 and 0.5. A ratio near 1 is a row ID; a very low ratio is an ordinary categorical.
  3. Check target purity per group. If most groups have a single label, the key is a memorisation channel.
  4. Run a "split sensitivity" test: score random-stratified CV against GroupKFold on each candidate key. A large drop means the key matters, so group on it. This mirrors the organisers' hidden SKU-grouped test.
  5. Whether or not the key is used for grouping, drop it as a feature when the deployment population is new SKUs. Otherwise target or frequency encodings of the ID leak.
- With roughly 30-row classes, grouping can concentrate a rare class in very few groups. Before splitting, check that each class has at least n_splits distinct groups; if not, lower n_splits for that run or merge folds. Log the per-fold class counts so empty test folds for a class are visible.

### Gaps
- Could not fetch the full sklearn 1.8 StratifiedGroupKFold page to confirm the exact algorithm text (greedy assignment by group class distribution), the warning behaviour when a class has fewer members or groups than n_splits, or whether GroupKFold gained a `shuffle` parameter in 1.6 (I believe it did, but this is unverified).
- Found no peer-reviewed study that quantifies inflation from exact or near-duplicate rows in tabular classification specifically. The evidence is general (leakage surveys, block CV).

## 2. Temporal splits

### Takeaway
Use forward-chaining (out-of-sample) evaluation when deployment means predicting records that occur later than the training data, especially if the process is non-stationary. Blocked k-fold is acceptable for stationary series. A time column should drive the split only if the deployment setting is truly "future". The organisers' test was SKU-grouped, not time-based, so time splits are a conditional branch, not the default.

### Cited Findings
- Bergmeir & Benítez (2012, Information Sciences 191:192-213) report that "no practical consequences of the theoretical flaws were found" when using CV on time series, and that CV "led to a more robust model selection". They recommend blocked CV, with conclusions limited to stationary series — [Monash research portal](https://research.monash.edu/en/publications/on-the-use-of-cross-validation-for-time-series-predictor-evaluati/); [digibug PDF](https://digibug.ugr.es/bitstream/handle/10481/29510/2187699x.pdf?sequence=1)
- Cerqueira, Torgo & Mozetič (2020, Machine Learning 109:1997-2028): blocked CV can be applied to stationary series, but "when the time series are non-stationary, the most accurate estimates are produced by out-of-sample methods, particularly the holdout approach repeated in multiple testing periods" — [Springer](https://link.springer.com/10.1007/s10994-020-05910-7); [arXiv 1905.11744](https://arxiv.org/pdf/1905.11744); [Torgo page](https://web.cs.dal.ca/~ltorgo/publication/2020_ctm20/)
- Roberts et al. (2017) list temporal blocking among the structured-CV strategies and recommend blocking when the goal is prediction to new data — [Roberts et al. 2017 PDF](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)

### Inferences
- Detecting a usable time column (heuristic): datetime dtype, or a string column where more than about 95% of values parse with pandas `to_datetime`, or a name matching `(date|time|timestamp|_at$|_dt$|year|month|period)`. Require at least about 20 distinct values and a span long enough for at least 3 forward folds. Treat it as a split key only if the task description or data dictionary implies forecasting future records. Otherwise keep it as a feature (with calendar decompositions) and use group CV.
- sklearn's `TimeSeriesSplit` provides expanding-window forward chaining with `gap`, `test_size` and `max_train_size` parameters. The gap acts as an embargo between train and test. These parameters are recalled from memory, not verified in this session; confirm them in the sklearn 1.8 API.
- Time plus groups: sklearn has no built-in splitter that does both, as far as I know (unverified). A simple custom splitter: assign each group its first timestamp, sort groups by it, then forward-chain over group blocks, with an optional gap. This prevents both future leakage and entity leakage.
- Rows that share a timestamp should stay together in one block so that same-day duplicates do not straddle the boundary.

### Gaps
- Could not read the sklearn 1.8 TimeSeriesSplit page or the original "purged/embargoed CV" literature (finance) in this session.
- Found no source on time-plus-group CV designed specifically for tabular classification.

## 3. Keeping preprocessing, feature selection, encoding, tuning, thresholds and calibration inside training folds

### Takeaway
Every data-dependent step (imputation, scaling, PCA, feature selection, target encoding, hyperparameter tuning, threshold choice, calibration) must be fitted only on the training part of each fold. In sklearn that means wrapping them in a Pipeline that is passed to the CV routine. Selection bias from doing these steps outside the loop is well documented and can be large.

### Cited Findings
- sklearn "Common pitfalls" page: using all the data for feature selection "results in an accuracy score much higher than chance, even though our targets are completely random". The corrected Pipeline + `cross_val_score` example gives about 0.43 accuracy on random data, which is chance. The page advises: "Always split the data into train and test subsets first, particularly before any preprocessing steps. Never include test data when using the fit and fit_transform methods". The risk "is relevant with almost all transformations… including StandardScaler, SimpleImputer, and PCA" — [sklearn 1.8 common pitfalls](https://scikit-learn.org/1.8/common_pitfalls.html); [stable](https://scikit-learn.org/stable/common_pitfalls.html)
- sklearn TargetEncoder: `fit_transform` uses internal cross fitting, so each fold is encoded "using the encodings learnt using the other k-1 folds". Plain `transform` does not cross-fit. Inside a Pipeline, fitting "will correctly call TargetEncoder.fit_transform and use cross fitting". Without cross fitting, target encoding "will cause catastrophic overfitting for the downstream regressor" — [sklearn 1.8 TargetEncoder cross-fitting example](https://scikit-learn.org/1.8/auto_examples/preprocessing/plot_target_encoder_cross_val.html)
- CalibratedClassifierCV: `cv="prefit"` was deprecated in sklearn 1.6 in favour of `FrozenEstimator`. Wrapping a fitted model as `CalibratedClassifierCV(estimator=FrozenEstimator(clf))` uses all the data passed to `fit` for calibration, and "the user must keep the fitting and calibration data separate". `ensemble="auto"` resolves to False for a FrozenEstimator and to True otherwise — [sklearn 1.6 CalibratedClassifierCV](https://scikit-learn.org/1.6/modules/generated/sklearn.calibration.CalibratedClassifierCV.html); [1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.calibration.CalibratedClassifierCV.html); [FrozenEstimator examples 1.8](https://scikit-learn.org/1.8/auto_examples/frozen/plot_frozen_examples.html)
- `FixedThresholdClassifier.fit` does not refit the underlying classifier when it is wrapped in a FrozenEstimator — [FrozenEstimator examples 1.8](https://scikit-learn.org/1.8/auto_examples/frozen/plot_frozen_examples.html)
- Ambroise & McLachlan (PNAS 2002): microarray error rates reported after gene selection on the full data were "calculated without allowance for the selection bias". External CV or bootstrap around the selection step corrects this; an optimistic error near 0% rose to about 15% and 5% on two datasets once corrected — [PMC124442](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442)
- Varma & Simon (BMC Bioinformatics 2006): tuning classifier parameters with CV and reporting that same CV error is optimistically biased. Nested CV gives a nearly unbiased estimate — [PMC1397873](https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873); [BMC PDF](https://bmcbioinformatics.biomedcentral.com/track/pdf/10.1186/1471-2105-7-91)
- Cawley & Talbot (JMLR 11:2079-2107, 2010): a model-selection criterion's variance matters as much as its bias, because high variance lets selection overfit the criterion. The resulting degradation "can be large", and some common evaluation practices are "prone to selection bias… and are therefore unreliable". This applies to any selection that optimises a criterion over a finite sample, not just CV — [JMLR v11 cawley10a](https://www.jmlr.org/papers/v11/cawley10a.html)
- Unsupervised preprocessing fitted on all data can also bias CV — [Moscovich & Rosset, "On the cross-validation bias due to unsupervised preprocessing", arXiv 1901.08974](https://ar5iv.labs.arxiv.org/html/1901.08974) (title only seen in search results; the size of the effect was not read).

### Inferences
- Rules to enforce in the CLI:
  - Every candidate is a single `Pipeline` (ColumnTransformer → optional selector → model) passed to `cross_validate` or a manual fold loop with the same `groups`.
  - No global `fit_transform` before splitting, except label-free, row-wise, deterministic transforms such as type casting, parsing, or dropping constant columns. Even "drop columns" chosen by the LLM after seeing CV results counts as a selection step (see section 4).
  - Class weights computed per fold. `class_weight="balanced"` already does this inside fit.
- Threshold or per-class bias tuning for macro-F1 (recommendation): tune on out-of-fold predictions only, or nest it. sklearn's `TunedThresholdClassifierCV` targets binary decision thresholds (from memory; I could not fetch its docs here and believe it is binary-only). For 16 classes, any per-class decision rule tuned on the OOF predictions that are also used for reporting is a selection step and is optimistically biased.

### Gaps
- Could not retrieve the TunedThresholdClassifierCV docs to confirm multiclass support and its default inner `cv`.
- No quantified estimate of how much a single LLM-chosen "drop columns" step inflates CV on tabular data.

## 4. Estimating performance after model selection cheaply

### Takeaway
When the best of several candidates is promoted on the same CV folds, its CV score is optimistic. How optimistic grows with the number of candidates and with fold variance, and with only 2-5 candidates it is likely small; this is an inference, not published. Three cheap fixes exist:
- BBC-CV: bootstrap the selection over pooled out-of-fold predictions, at near-zero extra training cost.
- Tibshirani & Tibshirani correction: computed from per-fold errors, also near-zero cost.
- A group-aware final holdout: free to compute, but noisy for 30-row classes.

Full nested CV multiplies cost by about k and probably does not fit in 8 minutes for multiple candidates (inference). Naive CV intervals are too narrow, so treat fold-std-based confidence intervals as lower bounds on uncertainty.

### Cited Findings
- Tsamardinos, Greasidou & Borboudakis (Machine Learning 2018): "the cross-validated performance of the best configuration is an optimistically biased estimate". BBC-CV bootstraps the out-of-sample predictions of all configurations to correct it. It is reported as computationally more efficient than nested CV and than Tibshirani & Tibshirani, with smaller variance and bias, and "applicable to any metric of performance". It also has an early-dropping variant (BBCD-CV / BCED-CV) that stops training statistically inferior configurations — [PMC6191021](https://pmc.ncbi.nlm.nih.gov/articles/PMC6191021); [Springer](https://link.springer.com/article/10.1007/s10994-018-5714-4); [arXiv 1708.07180](https://arxiv.org/pdf/1708.07180). An R implementation exists: [CRAN BBC](https://cran.r-project.org/web/packages/BBC/index.html)
- Tibshirani & Tibshirani (Ann. Appl. Stat. 3(2):822-829, 2009): the minimum CV error "can be biased downward as an estimate of the test error" at the selected tuning value. Their correction is computed from per-fold error curves and "requires essentially no additional computation", whereas nested CV is "impractical in settings where cross-validation is computationally expensive" — [arXiv 0908.2904](https://www.arxiv.org/abs/0908.2904); [DOI](https://www.doi.org/10.1214/08-AOAS224); [PDF](https://www.stat.cmu.edu/~ryantibs/papers/cvbias.pdf). A later analysis reports that the correction removes the downward bias but can sometimes introduce upward bias — [Guan 2018, arXiv 1801.02817](https://ar5iv.labs.arxiv.org/html/1801.02817)
- Bates, Hastie & Tibshirani (JASA 2023/arXiv 2104.00673): CV estimates the average error over training sets drawn from the population, not the error of the model fitted on the data at hand (shown for linear regression). Naive CV intervals are too narrow because fold errors are correlated; in their example, intervals would need to be about 1.6x wider. Their nested-CV interval reaches near-nominal coverage "even in challenging cases where the usual cross-validation intervals have miscoverage rates two to several times the nominal rate" — [arXiv 2104.00673](https://arxiv.org/abs/2104.00673); [NSF PAR copy](https://par.nsf.gov/servlets/purl/10509473). A benchmark of CI methods notes that validity for the generalization-error interval is argued rather than formally proven — [arXiv 2409.18836](https://arxiv.org/pdf/2409.18836)
- Nadeau & Bengio (2003) corrected resampled t-test: the standard t-test on resampled or CV results underestimates variance and inflates Type I error, as Dietterich (1998) found. The correction inflates the variance term to account for overlapping training sets. A related form is due to Bouckaert & Frank (2004) — [correctR README (CRAN)](https://cran.r-project.org/web/packages/correctR/readme/README.html); [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html)
- Bouthillier et al. (2021): variance from data sampling, parameter initialisation and hyperparameter choice "impact markedly the results". Comparisons should "account for variance", not just compare means. The authors propose a decision rule based on the probability that one algorithm beats the other in a single run — [arXiv 2103.03098](https://arxiv.org/pdf/2103.03098.pdf)
- Cawley & Talbot (2010): selection bias grows with the variance of the selection criterion and with how hard the search optimises it — [JMLR](https://www.jmlr.org/papers/v11/cawley10a.html)

### Inferences (recommendations for our 8-min / 60-s budget; verify empirically)
- Save the out-of-fold (OOF) predictions (probabilities and labels) of every evaluated candidate on the same grouped folds: the baselines, the initial candidate, and the LLM-refined candidate.
- BBC-CV in Python is about 30 lines:
  - Build an n_rows × n_candidates OOF prediction matrix.
  - Draw B = 1,000 bootstrap samples of row indices, resampling groups rather than rows (our adaptation, not part of the paper).
  - In each bootstrap sample, pick the candidate with the best macro-F1, then score it on the out-of-bag rows.
  - Report the mean and the 2.5/97.5 percentiles.
  - Cost: B × n_candidates macro-F1 computations on 64k rows. Vectorised with a confusion-matrix bincount, this should take seconds; it needs no model refits. This is the best fit for the 60-s demo.
- Tibshirani & Tibshirani correction: from the per-fold scores of each candidate, bias ≈ mean over folds of (fold score of the selected candidate − best fold score in that fold). This is trivial to add as a second, independent sanity check.
- Optional untouched holdout: carve out about 15-20% by StratifiedGroupKFold before any agent interaction and never show its score to the LLM. With roughly 30-row classes, the holdout would contain only about 5-6 rows of each rare class (arithmetic). Per-class F1 on 5-6 positives moves in steps of about 0.1-0.2, so macro-F1 over 16 classes could move about 0.01 per rare-class error. Use it only as a coarse check, not as the headline number.
- Nested CV (outer 5 × inner 5) costs about 5× the selection loop. With 8 minutes on 16 cores, it may only be affordable for the fast baselines. The agent-in-the-loop step cannot be nested, because the LLM sees results once. Prefer BBC-CV.
- Promotion rule (recommendation): promote the refined candidate only if its mean gain over the incumbent exceeds roughly 1-2× the paired fold-difference std, or if the Nadeau-Bengio corrected paired t-test (with correction factor n_test/n_train = 1/(k−1) for k-fold) is favourable. With a fold std of about 0.013, single-repeat gains below about 0.01 macro-F1 are within noise.
- Report the CV mean, the fold std, a BBC-CV 95% interval, and an explicit note that CV estimates expected performance across training sets (Bates et al.), not the exact refit model.

### Gaps
- Could not verify the exact BBC-CV algorithm from the full paper (for example, whether the paper resamples rows or out-of-sample predictions per fold), its handling of grouped data, or its behaviour with macro-F1 on rare classes. Resampling by group is our adaptation.
- No published guidance found on bias-correcting a one-shot, LLM-driven refinement step. Treating it as selection among 2-3 configurations is an inference.

## 5. Rare classes, fold count, repeated CV and test-set size for macro-F1

### Takeaway
With classes of about 30 rows, each of 5 folds holds only about 6 test rows of those classes, so per-class F1 and macro-F1 per fold are noisy. Repeated grouped CV (a different seed per repeat) reduces split variance. Macro-F1 should be computed with a fixed label list, and pooled OOF predictions are probably more stable than averaging fold scores. Little published work gives minimum test sizes for macro-F1.

### Cited Findings
- TabArena repeats outer CV more for small data (10 repeats below 2,500 rows, 3 repeats above) because randomness matters less as dataset size grows. This is a benchmark design choice, not a theorem — [TabArena arXiv 2506.16791](https://arxiv.org/html/2506.16791v4)
- Bates et al.: fold-to-fold std underestimates true uncertainty because fold errors are correlated — [arXiv 2104.00673](https://arxiv.org/abs/2104.00673)
- Bouthillier et al.: data-sampling variance is a major driver of benchmark outcome variance — [arXiv 2103.03098](https://arxiv.org/pdf/2103.03098.pdf)

### Inferences
- Keep `n_splits = min(5, smallest class count)`, but also cap it at the minimum over classes of distinct groups per class. If the cap pushes the value below 3, warn and fall back to repeated grouped holdout.
- Compute macro-F1 with `labels=all_classes` and an explicit `zero_division`, so a class missing from a fold's test set or predictions does not silently change the denominator. Also report "pooled OOF macro-F1", computed once on the concatenated OOF predictions. Forman & Scholz (2010, SIGKDD Explorations) argue for pooling with F-measure; this is recalled from memory, not verified here.
- Repeated CV: 2-3 repeats of 5-fold grouped CV with different seeds for the final candidate is feasible in 8 minutes if one fit takes less than about 20-30 s on 16 cores (estimate). Skip repeats in the 60-s demo.
- Rough noise floor (arithmetic, not sourced): one extra misclassification among 6 rare-class test rows changes that class's recall by about 0.17. Its effect on macro-F1 across 16 classes is about 0.01, which matches our observed fold std of about 0.013.
- Bootstrapping groups over pooled OOF predictions yields a per-class F1 confidence interval and flags which classes drive the macro-F1 uncertainty.

### Gaps
- No primary source found that gives a minimum test-set size for reliable macro-F1 with classes of about 30 rows.
- Forman & Scholz (2010), "Apples-to-apples in cross-validation studies", is not verified in this session.

## 6. How AutoML systems and benchmarks do it in practice

### Takeaway
Modern tabular AutoML evaluates candidates on internal holdout or bagged k-fold OOF predictions, ensembles on those OOF predictions, optionally refits on all data, and leaves unbiased estimation to an external outer test split. TabArena uses outer repeated 3-fold CV with 8-fold inner bagging. None of the documented defaults use group-aware splits; group handling must be supplied by the user.

### Cited Findings
- TabArena: outer evaluation is repeated 3-fold CV, with 10 repeats for datasets under 2,500 samples and 3 repeats otherwise (816 dataset-repeat-fold cells over 51 datasets). Tuning uses 200 random configurations with 8-fold inner CV, and default models use 8-fold CV ensembles. Foundation models (TabPFN, TabICL) are refit on train+validation instead of CV-bagged — [TabArena arXiv 2506.16791](https://arxiv.org/html/2506.16791v4); [PDF](https://arxiv.org/pdf/2506.16791). The TabPFN-3 report follows TabArena: an 8-fold bagged ensemble for the CV score, then a refit on the full training data — [TabPFN-3 report arXiv 2605.13986](https://arxiv.org/pdf/2605.13986)
- AutoGluon: bagging trains `num_bag_folds × num_bag_sets` models, and training time grows about k× with k folds. The docs recommend 5-10 folds (default 0) and warn that values above 10 may produce diminishing returns or overfitting — [SageMaker AutoGluon-Tabular hyperparameters](https://docs.aws.amazon.com/sagemaker/latest/dg/autogluon-tabular-hyperparameters.html). Refit-full models "will not have validation scores, as they use all of the data for training", and using them "without separately verifying on test data means that the model is untested" — [AutoGluon refit_full API](https://auto.gluon.ai/dev/api/autogluon.tabular.TabularPredictor.refit_full.html). When bagging, `use_bag_holdout=True` is required to also pass `tuning_data` as a separate holdout. Quality presets enable `refit_full` and `set_best_to_refit_full` — [AutoGluon fit API](https://auto.gluon.ai/dev/api/autogluon.tabular.TabularPredictor.fit.html)
- auto-sklearn: the default `resampling_strategy` is "holdout" with `train_size=0.67`. The alternative is "cv" with `{"folds": k}` — [auto-sklearn resampling example](https://automl.github.io/auto-sklearn/master/examples/40_advanced/example_resampling.html); [API](https://automl.github.io/auto-sklearn/master/api.html)
- AMLB (Gijsbers et al.) is described as an open, extensible benchmark that follows best practices — [arXiv 2207.12560](https://arxiv.org/pdf/2207.12560)

### Inferences
- Our design (5-fold grouped CV, OOF predictions, refit on all data for the submission) matches AutoGluon and TabArena practice. TabArena's 8 inner folds is costlier but a reasonable upper reference.
- Because the refit model has no validation score (AutoGluon docs), report the CV or BBC-CV estimate as the "expected performance of the procedure", not of the specific refit artifact (consistent with Bates et al.).
- Group-aware splitting is our addition beyond the AutoML defaults. It is justified by the organisers' SKU-grouped test and our duplicate experiment.

### Gaps
- AMLB's exact outer protocol was not confirmed in this session. I recall 10-fold outer CV with 1h/4h budgets, but this is unverified.
- H2O AutoML defaults (I recall 5-fold CV with leaderboard ranking on CV metrics) are not verified; no source retrieved.
- Whether AutoGluon supports a `groups` argument for bagging folds was not verified; there may be a `groups` parameter in `TabularPredictor`, unconfirmed.
