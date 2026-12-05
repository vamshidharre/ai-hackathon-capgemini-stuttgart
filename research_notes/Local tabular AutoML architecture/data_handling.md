# Data handling and preprocessing for a local tabular-classification AutoML pipeline (CSV to fitted, serialisable pipeline)

Scope note: today is 2026-12-05. Library behaviour below was checked against the source and docstrings of the exact packaged versions: LightGBM 4.7.0 (PyPI sdist and wheel), scikit-learn 1.8.0 (wheel) and skrub 0.12.0 (wheel, the latest on PyPI today). The rendered doc sites (lightgbm.readthedocs.io, scikit-learn.org, arxiv.org) could not be fetched from this session because the network blocks them. Where a claim comes from source code, the link points to the matching file at the release tag. Paper claims come from search-result abstracts and snippets unless marked otherwise. Labels: "Evidence" means published or documented. "Recommendation" means our inference, still to be checked on our datasets.

## 1. Missing labels and missing feature values

### Takeaway
Drop rows with missing labels, log the count and the class mix of the dropped rows, and never impute a label. For features, leave NaN in place for LightGBM and HistGradientBoosting. Both learn a missing-value direction at each split, and a published benchmark found native NaN handling beats imputation for gradient-boosted trees. Add explicit missingness indicators only where missingness is likely informative (MNAR) or where a dictionary says null has a meaning. Indicators matter most for any non-tree fallback model.

### Cited Findings
- LightGBM 4.7.0: `use_missing=true` by default ("set this to false to disable the special handle of missing value"). `zero_as_missing=false` by default ("set this to true to treat all zero as missing values (including the unshown values in LibSVM / sparse matrices)"; false means NA represents missing) — [LightGBM v4.7.0 config.h](https://github.com/microsoft/LightGBM/blob/v4.7.0/include/LightGBM/config.h); [Parameters doc v4.7.0](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html)
- LightGBM Advanced Topics: missing-value handling is on by default, NaN is the default missing representation, and `zero_as_missing=true` also treats zeros and sparse zeros as missing — [LightGBM Advanced Topics v4.7.0 source](https://lightgbm.readthedocs.io/en/v4.7.0/_sources/Advanced-Topics.rst.txt)
- LightGBM categorical features: at a categorical split, NaN and negative values always go to the right child, the branch for categories not in the split's left set (`CategoricalDecision`: `if (std::isnan(fval)) return right_child_`; `if (int_fval < 0) return right_child_`). So, unlike numeric features, a categorical NaN has no learned direction. It is pooled with the "other categories" branch — [LightGBM v4.7.0 tree.h](https://github.com/microsoft/LightGBM/blob/v4.7.0/include/LightGBM/tree.h)
- LightGBM binning: "Met negative value in categorical features, will convert it to NaN" — [LightGBM v4.7.0 bin.cpp](https://github.com/microsoft/LightGBM/blob/v4.7.0/src/io/bin.cpp)
- sklearn 1.8 HistGradientBoostingClassifier: "During training, the tree grower learns at each split point whether samples with missing values should go to the left or right child, based on the potential gain... If no missing values were encountered for a given feature during training, then samples with missing values are mapped to whichever child has the most samples." Each feature always gets one extra bin reserved for missing values — [sklearn 1.8.0 gradient_boosting.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py)
- sklearn 1.8 `SimpleImputer(add_indicator=True)` stacks a `MissingIndicator` "to account for missingness despite imputation". Caveat: "If a feature has no missing values at fit/train time, the feature won't appear on the missing indicator even if there are missing values at transform/test time" — [sklearn 1.8.0 impute/_base.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/impute/_base.py)
- CatBoost: the default numeric missing-value mode is `Min` (missing treated as smaller than every value), set by `nan_mode`. Other modes are `Max` and `Forbidden`. The docs say CatBoost does not process missing values in categorical features in any special way — [CatBoost missing values processing](https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing). A secondary source says categorical NaN becomes its own category; not verified against the official docs — [Medium post](https://medium.com/@jwang.ml/how-does-catboost-ranking-model-handle-missing-feature-values-20c0c7d0979d)
- Perez-Lebel et al. 2022 (GigaScience) benchmarked 13 prediction tasks from health databases (10 classification). With gradient-boosted trees, native missing-value support "predicts better than state-of-the-art imputation with much less computational cost". When imputing, the authors recommend adding missing-indicator columns, because the indicator's usefulness suggests data are missing not at random — [arXiv 2202.10580](https://arxiv.org/abs/2202.10580); [PMC9012100](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9012100/)
- skrub 0.12 `TableVectorizer` first runs `CleanNullStrings()`, which replaces strings that stand for missing values (such as "N/A") with real nulls. It drops all-null columns by default (`drop_null_fraction=1.0`), and a `null_strings` argument adds custom null tokens — [skrub 0.12.0 _table_vectorizer.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_table_vectorizer.py)

### Inferences
- Recommendation (deterministic, Python): normalise null tokens at CSV ingestion before profiling. Candidates are "", "NA", "N/A", "null", "None", "-", "?" (OpenML Adult uses "?"). Otherwise these show up as a spurious category and hide the real missing percentage. Record the token list in the fitted pipeline so inference applies the same rule.
- Recommendation (deterministic): for LightGBM keep NaN and do not impute. Add a `missing_indicator` only when (a) a column's missing rate is non-trivial (about 1 to 95%) and (b) the missingness itself predicts the label. Test (b) with a single-feature check, such as a chi-square test or OOF AUC of `isna(col)` against y, on training folds only. For numeric columns LightGBM can already route NaN at each split, so an indicator mostly helps when missingness interacts with other features or for a linear or other non-tree fallback.
- Categorical NaN in LightGBM always lands in the "other" branch. So "category missing" and "category unseen" (our unseen-to-NaN mapping) are pooled, and both are pooled with every category outside the left set. If the dictionary says null means something specific (for example "not shipped yet"), encode it as an explicit level such as `"__MISSING__"` instead of NaN, so it can be split on.
- Semantic input (dictionary or LLM): the meaning of null (structural "not applicable", "unknown", "0 / none", or "event not yet happened"). Python can detect co-missingness patterns, such as columns that are always null together, but not why they are null. "Not yet happened" nulls on dates are a classic post-outcome leakage signal (see section 9).
- Missing labels: drop them. Also log the missing-label rate by feature segment, such as date or source, because labels missing not at random mean the training distribution differs from the scoring distribution. Our gauntlet already covers this. Keep the drop.

### Gaps
- Could not fetch the rendered scikit-learn 1.8 user guide or the CatBoost docs to quote the exact HistGradientBoosting categorical-NaN rules and CatBoost's categorical-NaN behaviour (network blocked).
- No quantitative evidence found on whether explicit missing indicators help LightGBM specifically, as opposed to imputation-based pipelines. Verify on the retail data with a with/without ablation.

## 2. Unseen categories at inference (and dtype pitfalls)

### Takeaway
All main paths turn an unseen category into "missing or other". LightGBM through pandas `category` re-aligns test categories to the training categories (unseen becomes code -1, then NaN, then the right/"other" branch). sklearn OrdinalEncoder needs `handle_unknown="use_encoded_value"`. OneHotEncoder offers `ignore`, `infrequent_if_exist` and `warn`. TargetEncoder maps unseen categories to the global target mean. The real pitfalls are dtype mismatches between train and predict, ordered categoricals being silently treated as numeric by LightGBM's `auto`, and LightGBM merging rare categories into the NaN bin.

### Cited Findings
- LightGBM Python package 4.7.0, `_data_from_pandas`. Training stores `pandas_categorical = [list(data[col].cat.categories) ...]`. At predict or validation time, if the categories differ, it calls `data[col].cat.set_categories(category)` (training categories), then `cat.codes`, with `-1` replaced by `np.nan`. So unseen levels become NaN. If the number of category-dtype columns differs from training, it raises `ValueError("train and valid dataset categorical_feature do not match.")` — [LightGBM v4.7.0 basic.py](https://github.com/microsoft/LightGBM/blob/v4.7.0/python-package/lightgbm/basic.py)
- Same function: with `categorical_feature="auto"`, only unordered category columns become categorical (`cat_cols_not_ordered`). An ordered pandas Categorical is passed as integer codes and treated as numeric — [LightGBM v4.7.0 basic.py](https://github.com/microsoft/LightGBM/blob/v4.7.0/python-package/lightgbm/basic.py)
- The `pandas_categorical` mapping is written into the model text (`_dump_pandas_categorical` / `_load_pandas_categorical`), so it survives `save_model` / `model_to_string` — [LightGBM v4.7.0 basic.py](https://github.com/microsoft/LightGBM/blob/v4.7.0/python-package/lightgbm/basic.py)
- LightGBM `categorical_feature` notes: values are cast to int32 (integer codes come from pandas categoricals), must be below Int32.MaxValue, "all negative values will be treated as missing values", "floating point numbers in categorical features will be rounded towards 0", and the decision rule "works best when categorical features are presented by consecutive integers starting from zero" — [LightGBM v4.7.0 config.h](https://github.com/microsoft/LightGBM/blob/v4.7.0/include/LightGBM/config.h)
- LightGBM categorical binning sorts categories by count, keeps them until 99% of non-NaN rows are covered or until `max_bin` bins are reached, and stops at categories rarer than `min_data_in_bin` ("will ignore the categorical of small counts"). Category values outside the kept set fall into the NaN/other bin. It also warns "Met categorical feature which contains sparse values. Consider renumbering to consecutive integers started from zero" when max code / 100 > number of distinct values — [LightGBM v4.7.0 bin.cpp](https://github.com/microsoft/LightGBM/blob/v4.7.0/src/io/bin.cpp)
- sklearn 1.8 OrdinalEncoder: `handle_unknown {'error','use_encoded_value'}`, default `'error'`. `unknown_value` (int or np.nan) must differ from the fitted codes, and np.nan needs a float dtype. `encoded_missing_value` defaults to np.nan. `min_frequency` and `max_categories` group infrequent levels — [sklearn 1.8.0 _encoders.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/preprocessing/_encoders.py)
- sklearn 1.8 OneHotEncoder: `handle_unknown {'error','ignore','infrequent_if_exist','warn'}`, default `'error'`. `'ignore'` gives all zeros. `'infrequent_if_exist'` maps to the infrequent bucket if one exists. `'warn'` (added in 1.6) warns and then behaves like `infrequent_if_exist` — [sklearn 1.8.0 _encoders.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/preprocessing/_encoders.py)
- sklearn 1.8 TargetEncoder: "considers missing values, such as np.nan or None, as another category... Categories that are not seen during fit are encoded with the target mean, i.e. target_mean_" — [sklearn 1.8.0 _target_encoder.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/preprocessing/_target_encoder.py)
- sklearn 1.8 HistGradientBoosting: the internal preprocessor uses `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)`, so unseen categories at predict time become missing. Negative values in numerically coded categoricals are treated as missing. All categorical values are cast to float, so "categorical values of 1.0 and 1 are treated as the same category". The default `categorical_features="from_dtype"` (since 1.6) uses pandas `category` columns — [sklearn 1.8.0 gradient_boosting.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py)
- skrub 0.12 TableVectorizer: by default the low-cardinality encoder is a OneHotEncoder "that ignores unknown categories" — [skrub 0.12.0 _table_vectorizer.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_table_vectorizer.py)

### Inferences
- Recommendation: keep our design (fitted levels, unseen to NaN), but build the category dtype explicitly at both fit and predict, for example `pd.CategoricalDtype(categories=fitted_levels, ordered=False)`, and pass `categorical_feature=[names]` explicitly rather than `auto`. This avoids (a) the ordered-categorical-treated-as-numeric trap, (b) the "categorical_feature do not match" error when a predict CSV column comes in as object or int, and (c) code drift from pandas' lexical category ordering differing between files.
- Recommendation: cast category levels to a canonical string form at ingestion (strip whitespace; render ints as "12", not "12.0"). CSV readers infer int64 or float64 depending on whether NaN appears in the file, so "12" and "12.0" can be different levels between train and predict CSVs.
- Recommendation: at inference, report the unseen-level rate per column as a drift diagnostic. Every unseen level is silently pooled into the NaN/"other" branch, which is why a high rate matters.
- Because LightGBM's binning drops the rarest levels once 99% coverage and `max_bin` are reached, a column with 352 levels (retail wave IDs) may have its tail levels merged into the NaN/other bin during training. If many levels are rare, consider raising `max_bin_by_feature` for that column, or explicitly grouping rare levels into `"__RARE__"` so behaviour is deterministic and visible. To verify: count the bins LightGBM actually used for wave_id and distributor_id.

### Gaps
- CatBoost's handling of unseen categories at apply time (the ordered-TS prior for a never-seen value) was not checked against official docs in this session.
- The exact text of LightGBM's Features page ("Optimal Split for Categorical Features") could not be fetched. The behaviour above was taken from source.

## 3. High-cardinality categoricals: native LightGBM vs CatBoost ordered TS vs sklearn TargetEncoder vs skrub encoders

### Takeaway
Published evidence favours regularised, cross-fitted target encoding over integer or one-hot encoding for high-cardinality features (Pargent et al. 2022), and CatBoost's ordered target statistics exist specifically to remove the target leakage of naive target statistics. LightGBM's native categorical splits work but can overfit on many-level features. LightGBM's own docs suggest treating very-high-cardinality features as numeric or embedded, and its regularisers (`cat_smooth`, `cat_l2`, `min_data_per_group`, `max_cat_threshold`) matter. For our 352-level and 209-level ID columns, the candidate set should be: native LightGBM categorical (tuned), out-of-fold target encoding with group-aware folds, and count/frequency encoding. Pick by grouped-CV score.

### Cited Findings
- LightGBM 4.7.0 categorical parameters and defaults: `max_cat_to_onehot=4` (at or below this many categories, one-vs-other splits); `max_cat_threshold=32` (limits the split points considered); `cat_l2=10.0` ("L2 regularization in categorical split"); `cat_smooth=10.0` ("can reduce the effect of noises in categorical features, especially for categories with few data"); `min_data_per_group=100` ("minimal number of data per categorical group"); `min_data_in_leaf=20` — [LightGBM v4.7.0 config.h](https://github.com/microsoft/LightGBM/blob/v4.7.0/include/LightGBM/config.h); [Parameters v4.7.0](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html)
- LightGBM Advanced Topics: categorical splits use Fisher (1958) to find the optimal partition, which "often performs better than one-hot coding". Tune `min_data_per_group` and `cat_smooth` against overfitting "when #data is small or #category is large". For high-cardinality features, it is often best to treat them as numeric (ignore the categorical interpretation, or embed into a low-dimensional numeric space) — [LightGBM Advanced Topics v4.7.0](https://lightgbm.readthedocs.io/en/v4.7.0/_sources/Advanced-Topics.rst.txt) (paraphrase via search summary; exact wording not re-fetched)
- Prokhorenkova et al. 2018 (CatBoost, NeurIPS): greedy target statistics cause target leakage ("feature x̂ik is computed using yk, the target of xk"), which causes conditional/prediction shift. Ordered TS computes each row's statistic using only rows earlier in a random permutation, and ordered boosting uses the same permutation (σcat = σboost) "to avoid prediction shift" — [arXiv 1706.09516](https://arxiv.org/abs/1706.09516); [NeurIPS paper](https://papers.NeurIPS.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)
- sklearn 1.8 TargetEncoder: a shrunk mix of the category's target mean and the global mean (Micci-Barreca 2001). `smooth="auto"` is an empirical-Bayes estimate. For multiclass targets it binarises one-vs-all and outputs `n_features * n_classes` columns. `fit_transform` uses cross-fitting with `cv=5` (StratifiedKFold for classification, `shuffle=True`), and "fit(X, y).transform(X) does not equal fit_transform(X, y)". `cv` is an int only, with no groups argument — [sklearn 1.8.0 _target_encoder.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/preprocessing/_target_encoder.py); [Micci-Barreca 2001, DOI 10.1145/507533.507538](https://doi.org/10.1145/507533.507538)
- sklearn's TargetEncoder docstring notes that OrdinalEncoder codes used as numeric features are "arbitrarily ordered" and "typically lead to lower predictive performance", and that OneHotEncoder "is better suited for low cardinality" — [sklearn 1.8.0 _target_encoder.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/preprocessing/_target_encoder.py)
- sklearn 1.8 HistGradientBoosting: each native categorical feature may have at most `max_bins` categories (max 255); otherwise it raises a ValueError — [sklearn 1.8.0 gradient_boosting.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py)
- Pargent, Pfisterer, Thomas & Bischl 2022 (Computational Statistics 37(5):2671–2692) compared 7 encoders with 5 learners (lasso, random forest, gradient boosting, kNN, SVM) on 24 datasets (classification and regression). The title is the conclusion: "Regularized target encoding outperforms traditional methods". Integer encoding and one-hot/dummy encoding were less effective — [arXiv 2104.00629](https://arxiv.org/abs/2104.00629v2); [Springer](https://link.springer.com/article/10.1007/s00180-022-01207-6); [code](https://github.com/slds-lmu/paper_2021_categorical_feature_encodings)
- Cerda & Varoquaux (arXiv 1907.01860): proposed Gamma-Poisson factorisation (GapEncoder) and min-hash encoders on substrings for "dirty" high-cardinality string categories. Min-hash needs no fitting and scales; Gamma-Poisson is interpretable. Both improved supervised learning on real and simulated data. They only help when category strings share morphology, which opaque IDs do not — [arXiv 1907.01860](https://arxiv.org/abs/1907.01860v4); [ar5iv](https://ar5iv.labs.arxiv.org/html/1907.01860)
- skrub 0.12: TableVectorizer sends string/categorical columns with ≥ `cardinality_threshold=40` unique values to `high_cardinality=StringEncoder(n_components=30)`; the default changed from GapEncoder in 0.6.0. `skrub.tabular_pipeline` for HistGradientBoosting uses `TableVectorizer(high_cardinality=StringEncoder(), low_cardinality=ToCategorical())` with `categorical_features='from_dtype'` — [skrub 0.12.0 _table_vectorizer.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_table_vectorizer.py); [skrub 0.12.0 _tabular_pipeline.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_tabular_pipeline.py)

### Inferences
- Recommendation: for opaque IDs (wave_id, distributor_id, integer codes), substring encoders (MinHash, Gap, String) have no basis because the text of the ID carries no meaning. The real choice is native LightGBM categorical vs OOF target encoding vs frequency encoding. Use substring encoders only for "dirty" human-written categories (job titles, product names).
- Recommendation: if using TargetEncoder with duplicate-group CV, do not rely on its internal `StratifiedKFold`. Duplicate twins can land in different inner folds, so a row's encoding is learned partly from its own duplicate's label, a mild leak. Compute out-of-fold encodings yourself with the same `StratifiedGroupKFold` groups used for evaluation. Inside the final fit, apply the encoder fitted on all training data only to new data.
- Recommendation: with 16 classes, TargetEncoder makes 16 columns per encoded feature (352-level wave_id becomes 16 dense columns). That is fine at 64k rows, but cap the number of target-encoded columns.
- Recommendation (tune in CV, not by default): for the retail IDs, try `cat_smooth` in {10, 50, 100}, `min_data_per_group` in {20, 50, 100}, `max_cat_threshold` in {16, 32, 64}, and `cat_l2` in {1, 10}. Defaults may already be conservative for categories with fewer than 100 rows, since `min_data_per_group=100`.
- Deterministic Python signals: cardinality, cardinality / n_rows, the top-k coverage (share of rows in the top 50 levels), and the count of levels with fewer than `min_data_per_group` rows. Semantic signal (dictionary/LLM): whether a high-cardinality column is a meaningful entity (wave, distributor: keep), a row identifier (order number: drop), or free text (see section 4).

### Gaps
- No head-to-head study found that compares LightGBM-native categorical splits against CatBoost ordered TS and sklearn TargetEncoder on the same benchmark. Pargent et al. did not include LightGBM's native categorical handling as far as the abstract shows. Run this comparison ourselves.
- Exact numeric gains in Pargent et al. were not retrieved.

## 4. Free-text columns: detection and encoding

### Takeaway
skrub encodes free text and dirty high-cardinality strings with StringEncoder (TF-IDF on char n-grams, then TruncatedSVD to 30 dimensions) by default. Its only routing rule is cardinality (≥40 unique values), so it does not tell text apart from IDs. Separating text from categorical deterministically needs our own heuristics, such as tokens per value, unique ratio and mean length. No published standard was found for those thresholds.

### Cited Findings
- skrub 0.12 `StringEncoder`: "Encode string columns ... using Latent Semantic Analysis (LSA). First, apply a tf-idf vectorization of the text, then reduce the dimensionality with a truncated SVD". Defaults: `n_components=30`, `vectorizer="tfidf"` (or `"hashing"`), `ngram_range=(3,4)`, `analyzer="char_wb"` — [skrub 0.12.0 _string_encoder.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_string_encoder.py)
- skrub TableVectorizer's "high_cardinality" kind covers "string and categorical columns with many unique values, such as free-form text... Representations designed for text, such as topic modelling (GapEncoder) or locality-sensitive hashing (MinHash) are more appropriate." Transformations are applied independently per column — [skrub 0.12.0 _table_vectorizer.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_table_vectorizer.py)
- skrub cleaning step: string columns whose non-missing values all parse as numbers are converted to float32 (`ToFloat`), and datetimes in strings are parsed (`ToDatetime`) — [skrub 0.12.0 _table_vectorizer.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_table_vectorizer.py)
- skrub also documents a `TextEncoder` (pretrained language-model embeddings). It was not present as `_text_encoder.py` in the 0.12.0 wheel paths checked, so it was not verified here.

### Inferences
- Recommendation: deterministic text heuristic, computed locally on non-null string values. A column is "text" if median whitespace-token count ≥ 3, or mean length ≥ 30 chars, and unique ratio > 0.5. It is "ID-like" if the unique ratio is about 1, there is a single token with no spaces, and lengths are fixed or the pattern is alphanumeric. It is "categorical" otherwise. These thresholds are not from a published source; tune them on the gauntlet and the OpenML sets.
- Recommendation: send only aggregate text statistics to the LLM (token-count quantiles, unique ratio, top-token frequencies if allowed). Never send raw values, per the privacy constraint.
- Recommendation: for this hackathon, encode text with TF-IDF and TruncatedSVD (`StringEncoder`), fitted inside the pipeline, which serialises cleanly with joblib. Avoid pretrained embedding models unless the weights are available locally.

### Gaps
- No peer-reviewed thresholds found for deterministic text-vs-categorical detection.
- Did not verify CatBoost `text_features` support or its limitations for multiclass.

## 5. Integer-coded categories

### Takeaway
Integer columns can be counts or measurements (numeric) or codes (categorical). Tree models tolerate wrong numeric treatment better than linear models, but codes treated as numeric force arbitrary orderings. Python can flag candidates deterministically. A dictionary ("code", "id", "type", "status") or an LLM reading of the column name decides.

### Cited Findings
- sklearn notes that ordinal codes used as numeric features are "arbitrarily ordered" and "typically lead to lower predictive performance" — [sklearn 1.8.0 _target_encoder.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/preprocessing/_target_encoder.py)
- LightGBM categorical input must be non-negative int32 values, preferably consecutive from zero. It warns when codes are sparse (max code / 100 > number of distinct values) and rounds floats towards zero — [LightGBM v4.7.0 config.h](https://github.com/microsoft/LightGBM/blob/v4.7.0/include/LightGBM/config.h); [LightGBM v4.7.0 bin.cpp](https://github.com/microsoft/LightGBM/blob/v4.7.0/src/io/bin.cpp)
- HistGradientBoosting casts categorical values to float ("1.0 and 1 are treated as the same category") and treats negative codes as missing — [sklearn 1.8.0 gradient_boosting.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py)
- Pargent et al. found integer encoding less effective than regularised target encoding across learners — [arXiv 2104.00629](https://arxiv.org/abs/2104.00629v2)

### Inferences
- Recommendation (deterministic flags, no decision): integer dtype, cardinality ≤ about 50 or cardinality/n ≤ 0.05, values not contiguous or not starting at 0/1, ID-like name tokens (`_id`, `_code`, `_cd`, `type`, `status`, `zip`, `plz`, `kategorie`), zero-padded strings in the raw CSV ("007"), and leading zeros lost on int parsing. Also check for a non-monotone class-rate pattern across sorted values: compare the AUC of a one-hot logistic model with a monotone model on training folds.
- Recommendation: re-map codes to our own consecutive 0..k-1 levels, which our fitted-levels approach already does, instead of passing raw large codes. This avoids LightGBM's sparse-code warning and wasted memory.
- Recommendation: if unsure, a cheap choice for LightGBM is to try both representations in CV, since trees are robust either way. Treating a code as numeric with 1000+ levels can actually be preferable (see the LightGBM high-cardinality note in section 3).
- Semantic input: the dictionary type, or the LLM reading column names such as "region_code", resolves this. Without a dictionary, the LLM sees only name plus aggregates; treat its call as a hypothesis to test in CV.

### Gaps
- No published benchmark found that quantifies the cost of numeric-vs-categorical treatment of integer codes specifically for GBDTs.

## 6. Dates: extraction, differences, sentinels, temporal leakage

### Takeaway
Convert dates to relative numbers (days since a reference, differences between event dates) rather than raw calendar parts alone. Turn sentinel dates (2099-12-31, 1900-01-01, 9999-12-31) into NaN plus a flag before any arithmetic. Treat any date recorded at or after the outcome as a leakage suspect. Python can flag dates that are later than other dates in most rows or close to "today"; only the dictionary or domain knowledge confirms that something is post-outcome.

### Cited Findings
- skrub 0.12 `DatetimeEncoder`: extracts year/month/day/hour... up to `resolution="hour"`. `add_total_seconds=True` by default (seconds since the Unix epoch). Optional `add_weekday`, `add_day_of_year`, `add_holidays` (country ISO code), and `periodic_encoding` ("circular" or "spline") — [skrub 0.12.0 _datetime_encoder.py](https://github.com/skrub-data/skrub/blob/0.12.0/skrub/_datetime_encoder.py)
- Kapoor & Narayanan 2023 include temporal leakage (labelled L3.1 in their taxonomy as summarised by DataEval) among eight leakage types found across 294 papers in 17 fields — [Patterns DOI 10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804); [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [DataEval summary](https://dataeval.readthedocs.io/en/latest/concepts/Leakage.html)
- Kaufman, Rosset & Perlich define leakage as "the introduction of information about the target of a data mining problem, which should not be legitimately available to mine from". They propose avoiding it through data management with a "learn-predict separation", meaning only data available at prediction time — [ACM DOI 10.1145/2382577.2382579](https://www.doi.org/10.1145/2382577.2382579); [author PDF copy](https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf)

### Inferences
- Recommendation (deterministic): our menu items `date_to_days`, `date_diff`, `date_in_window` and `sentinel_flag` are the right primitives. Add these Python checks:
  - Sentinel detection: a value whose frequency is far above that of neighbouring dates, at year ≥ 2090, ≤ 1901, or exactly 1970-01-01. Map to NaN plus a `sentinel_flag`, and do it before `date_diff`, or the differences explode.
  - Reference date: use a fixed per-dataset reference (for example the max date seen in training), stored in the fitted pipeline. Never use `datetime.now()` at inference, or features drift with wall-clock time.
  - Prefer differences between two dates in the same row (for example ship minus order) over absolute dates. Absolute dates let the model learn time-period effects that may not hold for future rows.
  - Leakage flags: (a) the column's null rate differs sharply between classes (a date filled only for completed or cancelled outcomes); (b) a single-feature OOF AUC from `isna(date)` or from `date_to_days` is near-perfect; (c) the date is typically after the other event dates in the row (order of medians).
- Semantic input: the dictionary's "recorded when" or "meaning" is the decisive signal ("cancellation_date", "delivery_confirmed_at", "closed_on"). The LLM can flag such names from column names alone, but this is a hypothesis to combine with the deterministic signals above. The gauntlet's planted post-outcome date is exactly this case.
- Recommendation: if the data has a natural time order, also report a time-ordered holdout score next to grouped CV, as a leakage and drift check. Do not replace grouped CV with it.

### Gaps
- No primary study found that quantifies sentinel-date harm. The recommendation is engineering practice.
- skrub's `ToDatetime` format-inference rules were not inspected in detail.

## 7. Duplicates: exact, near, conflicting labels; effect on CV

### Takeaway
Duplicates that cross the train/test split inflate scores. Primary evidence comes from code (up to 100% metric inflation) and images (CIFAR near-duplicates), and a recent arXiv tabular benchmark points the same way. Our approach of hashing duplicates into CV groups is right. Also report conflicting-label duplicates, which measure irreducible label noise, and make sure every out-of-fold encoder respects the same groups.

### Cited Findings
- Allamanis (2019), "The Adverse Effects of Code Duplication in Machine Learning Models of Code": reported metrics "are sometimes inflated by up to 100% when testing on duplicated code corpora compared to the performance on de-duplicated corpora" — [arXiv 1812.06469](https://arxiv.org/abs/1812.06469v4); [Microsoft Research](https://www.microsoft.com/en-us/research/?p=742468)
- Barz & Denzler (2020), "Do We Train on Test Data? Purging CIFAR of Near-Duplicates": 3.3% of CIFAR-10 and 10% of CIFAR-100 test images have near-duplicates in the training sets. They released ciFAIR test sets with duplicates replaced, and models score lower on them. A secondary summary gives a 9–14% relative accuracy drop; this was not verified against the paper — [PMC8321059](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8321059/); [project page](https://cvjena.github.io/cifair)
- Kapoor & Narayanan 2023 list duplicates and non-independence between train and test among their eight leakage types (exact sub-labels not re-verified this session) — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- A 2026 arXiv preprint, "Not All Data Leakage Is Equal: A Controlled Benchmark of Evaluation Inflation in Tabular Classification", reportedly ranks duplicate records crossing a split as a top concern. It reports inflation such as +4.82 (Synthetic High-Dim) and +3.57 (Fair Affairs), largest for flexible local or tree-based models. These come from search snippets only; venue, method and units were not verified — [arXiv 2611.18598](https://arxiv.org/pdf/2611.18598)
- Controlled contamination study: "even low contamination of the training set with test data can lead to artificially inflated performance estimates" — [arXiv 2401.13796](https://arxiv.org/pdf/2401.13796)
- sklearn 1.8 `StratifiedGroupKFold` exists in `model_selection` with the same too-few-members checks as StratifiedKFold — [sklearn 1.8.0 _split.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/model_selection/_split.py)

### Inferences
- Recommendation (deterministic, Python):
  1. Exact feature duplicates: hash the normalised feature vector, excluding columns we drop and the label. Use the hash as `groups` in `StratifiedGroupKFold`, as we do now.
  2. Conflicting-label duplicates: for each hash group, count distinct labels. Report the share of rows in conflicting groups; this sets a ceiling on achievable accuracy. Do not drop these rows by default: they reflect real ambiguity, and dropping them would bias class priors. Optionally offer a "majority label" de-noise mode.
  3. Full-row duplicates (features plus label): keep them for training, since they may be genuine repeated transactions and dropping them changes class frequencies, but keep them grouped in CV. If the dictionary or a row-ID column shows they are ingestion artefacts (the same order ID repeated), deduplicate instead.
  4. Near duplicates: rows identical after dropping ID-like, timestamp-like and other near-unique columns. Python can compute "duplicate after removing unique-per-row columns" cheaply. These are candidates for coarser groups, such as the same customer or entity. Use a dictionary entity key if one is given.
- In the retail data, 7,854 duplicate feature rows out of 64k (about 12%) is large enough that ungrouped CV could plausibly inflate scores. Report both grouped and ungrouped CV once as a diagnostic; the gap is a direct estimate of duplicate leakage on our data. Verify.
- Every supervised preprocessing step (target encoding, single-feature leakage AUC, missing-indicator selection) must use the same groups. Otherwise duplicates leak through the preprocessing even when model CV is grouped.

### Gaps
- No peer-reviewed, tabular-specific primary study on duplicate inflation was confirmed; the 2026 benchmark is an unverified preprint.

## 8. Rare classes: minimum support, merging, stratified CV

### Takeaway
sklearn's StratifiedKFold only warns when a class has fewer members than `n_splits`, and raises only when every class does. A class with, for example, 3 rows under 5-fold CV is silently missing from some validation folds. That breaks per-fold multiclass metrics and can create class-index mismatches when fold models see different label sets. Set the minimum support per class to at least `n_splits` (drop, or merge into "other" if the user allows) or reduce `n_splits`, and fix the full label set when fitting each fold.

### Cited Findings
- sklearn 1.8 StratifiedKFold: `if np.all(self.n_splits > y_counts): raise ValueError("n_splits=%d cannot be greater than the number of members in each class.")`. Otherwise, if `n_splits > min_groups`: `warnings.warn("The least populated class in y has only %d members, which is less than n_splits=%d.")`. StratifiedGroupKFold applies the same checks — [sklearn 1.8.0 _split.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/model_selection/_split.py)
- sklearn 1.8 TargetEncoder cross-fitting uses `StratifiedKFold(cv=5)` internally for classification, so classes with fewer than 5 rows trigger the same warning inside the encoder — [sklearn 1.8.0 _target_encoder.py](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/preprocessing/_target_encoder.py)

### Inferences
- Recommendation: raise our current threshold (drop classes with fewer than 2 rows) to fewer than `n_splits` rows, or adaptively set `n_splits = min(5, min_class_count)` with a floor of 3. With grouped CV, count support in groups, not rows: a class with 5 rows that all sit in one duplicate group behaves like a 1-row class.
- Recommendation: always fit and score with the global label set. Encode labels once with a global `LabelEncoder`; pass `labels=` to `log_loss` and `classes`/`labels` to metrics; for LightGBM multiclass set `num_class=K` from the global set. When a fold lacks a class, LightGBM's `predict_proba` must still return K columns. Verify on the gauntlet's 3-row class.
- Merging rare classes into "other" changes the task and is a semantic decision (dictionary or user). Default to dropping with a clear report. Offer merging only when the dictionary defines a hierarchy, or with user consent.
- Use macro-averaged metrics (macro-F1, balanced accuracy) next to log-loss for the 16-class imbalanced retail data, so rare classes count.

### Gaps
- No primary literature located on a principled minimum class support for multiclass GBDT. The threshold is an engineering choice to be justified by fold mechanics.

## 9. Leakage detection: taxonomy and deterministic detectors

### Takeaway
Use Kaufman et al.'s learn-predict separation and Kapoor & Narayanan's taxonomy as the checklist. In practice, combine deterministic red flags (single-feature OOF AUC or purity near 1, missingness that predicts the label, near-unique ID columns, dates after other event dates, columns whose names echo the target) with semantic confirmation from the dictionary or LLM. Python should flag; the dictionary or user confirms; flagged columns are dropped by default when the evidence is strong.

### Cited Findings
- Kaufman, Rosset & Perlich (KDD 2011; ACM TKDD 2012): define leakage as target information "which should not be legitimately available to mine from". They cite leakage in KDD-Cup 2000 and 2007 and the INFORMS 2010 challenge, and propose learn-predict separation with careful data management — [ACM DOI](https://www.doi.org/10.1145/2382577.2382579); [dblp](https://dblp.uni-trier.de/rec/conf/kdd/KaufmanRP11.html)
- An IBM Research report on KDD Cup 2008 (breast cancer) states that the data "suffered from leakage" (patient-ID-related signal) — a canonical example of an ID column carrying target information — [IBM report RC24758](https://dominoweb.draco.res.ibm.com/reports/rc24758.pdf)
- Kapoor & Narayanan 2023 (Patterns 4:100804): eight leakage types in three groups (L1: no clean train/test separation, such as no test set (L1.1) or preprocessing on train and test together (L1.2); L2: illegitimate features; L3: test set not drawn from the distribution of interest, such as temporal leakage (L3.1)). They found leakage across 294 studies in 17 fields and propose "model info sheets". In their civil-war case study, once leakage was fixed, complex models did no better than logistic regression. Sub-labels other than L1.1, L1.2 and L3.1 were not re-verified this session — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [project site](https://reproducible.cs.princeton.edu/); [arXiv 2207.07048](https://arxiv.org/abs/2207.07048v1)
- Prokhorenkova et al.: naive target statistics are themselves a source of target leakage, which motivates out-of-fold or ordered encodings — [arXiv 1706.09516](https://arxiv.org/abs/1706.09516)

### Inferences
- Recommendation: deterministic detector suite, run on training folds with grouped OOF:
  1. Single-feature OOF score: fit a shallow LightGBM (or a per-level class-rate table) on each column alone with grouped CV. Flag if macro-AUC or balanced accuracy is close to the full-model score or ≥ 0.95 (thresholds to calibrate).
  2. Purity: share of rows whose column value maps to one class with ≥ 99% purity and support ≥ k. Catches post-outcome status codes.
  3. Missingness-as-label: the OOF AUC of `isna(col)` alone (catches "filled only after outcome" dates).
  4. ID-likeness: unique-per-row ≥ 0.95, or monotone with row order; drop by default. A sequential ID that correlates with the label shows a time or collection-order artefact: report it, do not use it.
  5. Name echo: normalised token overlap between the column name and the target name or label values (for example target "status", column "final_status_code").
  6. Temporal: a date column typically later than the other dates, or within a few days of extraction; see section 6.
  7. Feature-importance outlier after a first fit: one feature with most of the gain. Report, do not auto-drop.
- Semantic layer: the LLM, from names, aggregates and the dictionary, proposes `leakage_flags` with a reason. Python accepts a flag automatically only when a deterministic signal agrees, or when the dictionary says the column is recorded after the outcome. Otherwise, surface it to the user. This keeps the LLM from silently dropping strong legitimate predictors (for example the retail wave/distributor IDs, which carry most of the signal but are legitimate).
- Every check that touches labels must run inside training folds with duplicate groups, or the detectors themselves leak (Kapoor L1.2-style).

### Gaps
- No published standard thresholds for single-feature-AUC leakage flags; calibrate on the gauntlet (planted leak) against Adult and Car (no known leak).
- Did not find peer-reviewed tools that automate tabular leakage detection with measured precision and recall.

## 10. What a data dictionary changes, and evidence on LLM semantic typing

### Takeaway
A dictionary turns several guesses into facts: semantic type (ID, code, free text, date role), null meaning, recording time relative to the outcome (post-outcome to drop), entity keys (better CV groups), units and sentinels, and shared vocabularies across columns. LLMs reach above 85% F1 on column type annotation from column context (Korini & Bizer 2023), and CAAFE shows that dataset descriptions help LLM-driven feature engineering (11 of 14 datasets improved). Evidence for LLMs inferring types from names and aggregates alone, without values, is thinner. Treat LLM output as hypotheses that Python validates.

### Cited Findings
- Korini & Bizer 2023, "Column Type Annotation using ChatGPT" (VLDB 2023 TaDA workshop, best paper): ChatGPT reached F1 above 85% in zero- and one-shot settings with instructions and a two-step pipeline. A fine-tuned RoBERTa needed 356 labelled examples to reach similar F1 (the CEUR version; a DeepAI summary says 300) — [CEUR-WS Vol-3462 TADA1](https://ceur-ws.org/Vol-3462/TADA1.pdf); [arXiv 2306.00745](https://arxiv.org/abs/2306.00745)
- Follow-up work by the same group on knowledge generation and self-refinement for LLM column type annotation (2025) — [arXiv 2503.02718](https://arxiv.org/abs/2503.02718v1)
- Hollmann, Müller & Hutter 2023, CAAFE (NeurIPS 2023): an LLM iteratively generates semantically meaningful features from the dataset description, each with code and an explanation. It improved 11 of 14 datasets, raising mean ROC AUC from 0.798 to 0.822 (2 ties, 1 loss in v1) — [arXiv 2305.03403](https://arxiv.org/abs/2305.03403v5); [NeurIPS poster](https://neurips.cc/virtual/2023/poster/72592)
- Kapoor & Narayanan's model info sheets require arguing why each feature is legitimate at prediction time — exactly the information a dictionary provides — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- Kaufman et al.: preventing leakage depends on data management that records when information becomes available (learn-predict separation) — [ACM DOI](https://www.doi.org/10.1145/2382577.2382579)

### Inferences
- Without a dictionary, Python decides and the LLM only advises: dtype, missing %, cardinality, near-constant, unique-per-row, date parse fraction, sentinel candidates, duplicate groups, rare classes, and all leakage detectors in section 9. LLM suggestions about semantics, such as "status_code is post-outcome", can only flag, not drop, unless a deterministic signal agrees.
- With a dictionary, these decisions change:
  - Semantic type: "identifier" means drop, or use as a CV group key if it is an entity ID (customer). "Code" means categorical even if the values are integers. "Free text" means the text encoder. "Measurement" or "count" means numeric even at low cardinality.
  - Null meaning: "not applicable" or "none" becomes an explicit level or 0; "unknown" stays NaN; "not yet occurred" is a leakage suspect.
  - Timing: "recorded after outcome" or "updated at close" means drop (hard rule). Event-time columns define `date_diff` pairs and a possible time-based holdout.
  - Entity keys: use them for `StratifiedGroupKFold` groups, which is stronger than exact-duplicate hashing.
  - Shared vocabularies: columns that share a code list (for example origin_region and dest_region) should share fitted levels, enabling `equals` features and consistent unseen handling.
  - Sentinels and units: declared sentinel values feed `sentinel_flag` directly.
- Validation contract: Python checks every dictionary or LLM claim against the aggregates and reports contradictions instead of silently trusting either. Examples: a "date" column that parses less than 50% of the time; an "identifier" with low cardinality; a "categorical" with 50k levels.
- Privacy: the published LLM column-annotation results (Korini & Bizer) give the model cell values from the table. Our setting deliberately withholds raw values, so their accuracy figures are likely an upper bound for us. Measure LLM type-inference accuracy from names and aggregates only on our gauntlet, Adult and Car.

### Gaps
- Found no published evaluation of LLM semantic typing from column names plus aggregate statistics only, with no cell values, which is our privacy setting.
- Found no study that quantifies how much a supplied data dictionary improves downstream AutoML accuracy or leakage detection.
- Network limits in this session (lightgbm.readthedocs.io, scikit-learn.org and arxiv.org could not be fetched) meant paper details came from search abstracts and snippets. The Kapoor & Narayanan full taxonomy table, the Pargent et al. numeric results and the CatBoost unseen-category docs should be checked once those hosts are allowed.
