# Packaging, reproducibility, testing and measurement for a locally deployable tabular-classifier inference project

Research date: 2026-12-05. Target stack: Python 3.14, scikit-learn 1.8.0, LightGBM 4.7.0, pandas 2.3.3, numpy 2.4.2.

Method note: in this session, direct page fetches only worked for raw.githubusercontent.com. scikit-learn.org, skops.readthedocs.io, peps.python.org, lightgbm.readthedocs.io and arxiv.org did not resolve. So:
- Facts marked **[fetched]** come from the primary text, read via its GitHub source file.
- Facts marked **[search]** come from search-result summaries of the cited primary URL. Re-check these before quoting them verbatim.

## Q1. Serialization: joblib/pickle vs skops.io vs ONNX vs native LightGBM/CatBoost formats

### Takeaway
For an sklearn Pipeline that contains a custom `PrepareFeatures` transformer, joblib/pickle in a pinned, identical environment remains the practical default, and the sklearn docs explicitly endorse that condition. It is only safe for self-produced, trusted artifacts. skops.io is a viable "safer" option if the custom class is importable and explicitly trusted. Even so, its type audit has had recent bypass CVEs, so it is defence in depth, not a sandbox. ONNX is impractical here: the custom transformer needs a hand-written converter, and LightGBM categorical handling and CatBoost categorical features are poorly supported. As a secondary, version-robust artifact, emit LightGBM's native text model plus a JSON feature plan.

### Cited Findings
- **sklearn: pickle is unsafe by design.** The sklearn persistence doc says pickle "has many documented security vulnerabilities by design and should only be used if the artifact... is coming from a trusted and verified source". Loading a pickle can execute arbitrary code. **[fetched]** — [sklearn model_persistence.rst (1.8.X branch)](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.X/doc/model_persistence.rst); rendered: [sklearn 1.8 Model persistence](https://scikit-learn.org/1.8/model_persistence.html)
- **sklearn: no cross-version loading.** "there are no supported ways to load a model trained with a different version of scikit-learn". A model may still load under another version, but results may differ or the process may crash. **[fetched]** — [same](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.X/doc/model_persistence.rst)
- **sklearn: version mismatch warning and pinning advice.** A mismatch raises `InconsistentVersionWarning`, which exposes `original_sklearn_version`. The doc recommends pinning dependencies with pip, conda or poetry, or using Docker. **[fetched]** — [same](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.X/doc/model_persistence.rst); [InconsistentVersionWarning API](https://scikit-learn.org/1.4/modules/generated/sklearn.exceptions.InconsistentVersionWarning.html)
- **sklearn's format comparison table [fetched]:**
  - ONNX: serves without Python and is the "most secure" option. Not all models are supported, custom estimators need extra work, and the original Python object is lost.
  - skops.io: safer than pickle, and contents can be partly checked before loading. It is slower, supports fewer types, and needs the same environment.
  - pickle and joblib: handle most objects (joblib adds memory mapping and compression). Both can execute arbitrary code and need the same environment.
  - cloudpickle: can serialize non-packaged custom code. The doc calls it "a last resort to persist pipelines with custom Python components", with no forward-compatibility guarantee.

  Source: [sklearn model_persistence.rst](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.X/doc/model_persistence.rst)
- **sklearn: ONNX also needs sandboxing.** ONNX models can represent arbitrary computation, so the doc recommends serving them sandboxed. **[fetched]** — [same](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.X/doc/model_persistence.rst)
- **sklearn: what to store with the model.** A reference to an immutable snapshot of the training data, the source code that produced the model, the versions of sklearn and its dependencies, and the cross-validation score, so that a rebuilt model can be checked to land in the same range. **[fetched]** — [same](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.X/doc/model_persistence.rst)
- **skops.io load workflow.** `skops.io.load` blocks untrusted types by default. The workflow is: call `get_untrusted_types(file=...)`, review the list, then pass it as `trusted=[...]`. Custom functions, such as those used with `FunctionTransformer`, do not work by default. MLflow's pickle-free flow likewise requires custom transformer classes to be listed in `skops_trusted_types`. **[search]** — [skops persistence docs (latest)](https://skops.readthedocs.io/en/latest/persistence.html); [skops v0.11 persistence source](https://skops.readthedocs.io/en/v0.11.0/_sources/persistence.rst.txt); [MLflow pickle-free models](https://mlflow.org/docs/latest/ml/tracking/pickle-free-models/)
- **skops.io audit bypasses.** CVE-2025-54412: an `OperatorFuncNode` type-check bypass. PYSEC-2026-1926: `MethodNode` allows arbitrary code execution while `get_untrusted_types` reports only `builtins.int`. The skops changelog notes that some sklearn tree types are no longer trusted by default. **[search]** — [Fluid Attacks CVE-2025-54412](https://db.fluidattacks.com/adv/pip/skops/CVE-2025-54412); [OSV PYSEC-2026-1926](https://osv.dev/vulnerability/PYSEC-2026-1926); [skops changelog](https://skops.readthedocs.io/en/latest/changes.html)
- **skl2onnx and pipelines.** skl2onnx converts each pipeline step to ONNX nodes. A converter has three parts: a parser, a shape calculator and a converter. Heterogeneous tabular input is declared per column group, for example a float tensor for numeric columns and a string tensor for categorical ones. Models it does not know, including LightGBM, XGBoost and custom transformers, need `update_registered_converter(model_class, alias, shape_calculator, converter)`. "sklearn-onnx cannot convert a pipeline which includes a model such as XGBoost or LightGBM" unless a converter is registered. **[fetched]** — [skl2onnx docs/pipeline.rst](https://raw.githubusercontent.com/onnx/sklearn-onnx/main/docs/pipeline.rst); LightGBM-in-pipeline example: [skl2onnx plot_gexternal_lightgbm](https://onnx.ai/sklearn-onnx/auto_tutorial/plot_gexternal_lightgbm.html)
- **LightGBM categoricals in ONNX.** There are user reports of `convert_lightgbm` failing on models with categorical features, with the workaround of dropping `categorical_feature` and retraining. MetaLearners notes that LightGBM with pandas categoricals was the only combination it got to convert, and that classifiers need `zipmap=False`. LightGBM stores the category mapping in a `pandas_categorical` model-file section, which some converters, such as Treelite, ignore. **[search]**; these are user reports, and I found no official onnxmltools support matrix. — [lightrun issue mirror](https://lightrun.com/answers/onnx-sklearn-onnx-lightgbm-with-categorical-feature-error); [MetaLearners ONNX example](https://metalearners.readthedocs.io/en/latest/examples/example_onnx/); [tl2cgen issue #10](https://www.github.com/dmlc/tl2cgen/issues/10)
- **CatBoost ONNX export.** It supports only numerical features; categorical support is an open issue, and text and embedding features are unlikely ever to be supported. The official ONNX example is a `MultiClass` CatBoostClassifier, so multiclass works. PMML export does not support multiclass. The native `.cbm` format has no such limits and is "usually faster" to apply on x86-64. **[search]** — [CatBoost apply ONNX](https://catboost.ai/docs/en/concepts/apply-onnx-ml); [CatBoost save_model](https://catboost.ai/docs/en/concepts/python-reference_catboost_save_model)
- **LightGBM categorical encoding rules.** `categorical_feature` values are cast to int32 and must be below Int32.MaxValue. The tree decision rule works best with consecutive integers starting at 0. "all negative values will be treated as missing values". The Parameters page does not document how unseen categories are handled. **[fetched]** — [LightGBM docs/Parameters.rst](https://raw.githubusercontent.com/microsoft/LightGBM/master/docs/Parameters.rst)

### Inferences
- **Recommended artifact set (recommendation, not documented fact):**
  1. `model.joblib`: the primary artifact. Load it only in the pinned environment, and record its SHA-256 in metadata.
  2. `PrepareFeatures` shipped as an importable module inside the project, for example `inference_lib/prepare.py`, not defined in `__main__`. pickle stores classes by reference and needs the class importable at load time. skops would also need it importable and explicitly trusted.
  3. Optionally, `lgbm_model.txt` from `booster.save_model()` plus `feature_plan.json`. This gives a format that is human-readable, diffable and independent of the sklearn version, and it can be rebuilt with `lgb.Booster(model_file=...)`.
- **predict.py should verify before unpickling.** Check the artifact's SHA-256 against `metadata.json`, and check that installed sklearn, LightGBM and numpy versions match the recorded ones. Turn `InconsistentVersionWarning` into an error.
- **ONNX is not worth it for this project.** It is worth considering only if a non-Python runtime is required. Even then, `PrepareFeatures` would have to be rewritten as standard sklearn transformers or given a custom converter, and LightGBM categoricals would need integer-encoding first.

### Gaps
- No official onnxmltools or skl2onnx support matrix for LightGBM categorical splits in 2026 versions was found.
- skops docs could not be fetched directly to confirm the current skops version, or whether it supports Python 3.14 and sklearn 1.8.
- How the native LightGBM booster handles unseen categories, and how they route at prediction time, is not documented on the Parameters page. It is commonly understood that they go to the "other" branch, but this is not sourced here.

## Q2. Dependency pinning and reproducibility (lockfiles, environment recording, determinism)

### Takeaway
Pin every transitive dependency with hashes, using `uv pip compile --generate-hashes` or `pip-compile --generate-hashes`, and install with `--require-hashes`. Optionally also emit a `pylock.toml`: PEP 751 is Final, but pip and uv still mark pylock support experimental. Record the Python version, platform, CPU, the threadpool and BLAS/OpenMP state, and seeds. For LightGBM, set `deterministic=True`, one of `force_row_wise` or `force_col_wise`, a fixed `seed`, and a fixed `num_threads`.

### Cited Findings
- **PEP 751 (`pylock.toml`).** Status is Final; it was accepted in March 2025. **[search]**; the PEP page could not be fetched. — [PEP 751](https://peps.python.org/pep-0751/); [discuss.python.org adoption thread](https://discuss.python.org/t/community-adoption-of-pylock-toml-pep-751/89778)
- **pip support for pylock.** pip 26.1 accepts `pylock.toml` via `-r` and has an experimental `pip lock`. Sources disagree on when `pip lock` first appeared: 25.1 or 26.1. **[search]** — [InfoQ May 2026 on pip 26.1](https://infoq.com/news/2026/05/pip-261-dependency-cooldowns); [pip-lock discussion](https://discuss.python.org/t/help-me-shake-out-pip-lock/107232)
- **uv and other tools.** uv exports with `uv export --format pylock.toml` and installs with `uv pip install/sync --pylock`, which warns as an experimental feature unless the preview feature is enabled. uv keeps `uv.lock` as its primary format. PDM can export pylock.toml. Poetry had no support as of April 2026. **[search]** — [pydevtools: what is PEP 751](https://pydevtools.com/handbook/explanation/what-is-pep-751/); [socket.dev](https://socket.dev/blog/python-adopts-standard-lock-file-format-for-reproducible-installs)
- **uv pip compile.** It writes requirements.txt-format locks with `-o`. An existing output file acts as a pin source, and packages are only upgraded with `--upgrade` or `--upgrade-package`. `uv pip sync` makes the environment match the lockfile exactly and removes extraneous packages, unlike `uv pip install`. **[fetched]** — [uv docs/pip/compile.md](https://raw.githubusercontent.com/astral-sh/uv/main/docs/pip/compile.md)
- **Hashes in uv.** `uv pip compile ... --generate-hashes -o requirements.txt` emits `--hash=sha256:` lines. `uv export` includes hashes by default. `uv.lock` stores SHA-256 for every distribution and verifies them on sync. **[search]** — [pydevtools: pin dependencies with hashes in uv](https://pydevtools.com/handbook/how-to/how-to-pin-dependencies-with-hashes-in-uv/); [uv export docs](https://docs.astral.sh/uv/concepts/projects/export/)
- **uv.lock vs requirements.txt.** uv docs advise against keeping both, because uv.lock expresses things requirements.txt cannot. **[search]** — [uv export docs](https://docs.astral.sh/uv/concepts/projects/export/)
- **Compile is not hermetic.** rules_python notes `uv pip compile` "is not hermetic", so outputs may vary by environment. **[search]** — [rules_python uv lock docs](https://rules-python.readthedocs.io/en/latest/api/rules_python/python/uv/lock.html)
- **LightGBM `deterministic`.** CPU only. "setting this to true should ensure the stable results when using the same data and the same parameters", and it "may slow down the training". **[fetched]** — [LightGBM Parameters.rst](https://raw.githubusercontent.com/microsoft/LightGBM/master/docs/Parameters.rst)
- **LightGBM row-wise vs column-wise.** `force_row_wise` and `force_col_wise` are mutually exclusive, and `force_row_wise` doubles Dataset memory. Older docs say to set one of them, together with `deterministic`, to avoid numerical instability and to skip the auto-selection timing test. Results can still differ across LightGBM versions, compilers and systems. **[fetched]/[search]** — [LightGBM Parameters.rst](https://raw.githubusercontent.com/microsoft/LightGBM/master/docs/Parameters.rst); [LightGBM v4.4.0 Parameters](https://lightgbm.readthedocs.io/en/v4.4.0/Parameters.html)
- **LightGBM seeds.** `seed` generates the other seeds (`data_random_seed`, `feature_fraction_seed`, `bagging_seed`, and so on) but "by default... is unused in favor of default values of other seeds". **[fetched]** — [same](https://raw.githubusercontent.com/microsoft/LightGBM/master/docs/Parameters.rst)
- **LightGBM threads.** `num_threads=0` means the OpenMP default. Do not change it during training, especially when running several jobs at once. **[fetched]** — [same](https://raw.githubusercontent.com/microsoft/LightGBM/master/docs/Parameters.rst)
- **Real-world run-to-run variance.** GitHub issue #6411 (LightGBM 4.3.0) reports differing AUCs across runs on the same split, so verify determinism empirically. **[search]** — [LightGBM issue #6411](https://github.com/microsoft/lightgbm/issues/6411)
- **threadpoolctl.** It limits BLAS and OpenMP thread pools through `threadpool_limits(limits=..., user_api=...)` or `ThreadpoolController`. It is designed for BLAS/OpenMP called from the main thread. It misbehaves when libgomp and libomp are mixed in nested loops. **[search]** — [threadpoolctl README](https://raw.githubusercontent.com/joblib/threadpoolctl/master/README.md); [PyPI threadpoolctl](https://pypi.org/project/threadpoolctl)

### Inferences
- **Recommended install files (recommendation):**
  - Generate `requirements.in` with top-level pins, then `requirements.txt` via `uv pip compile requirements.in --generate-hashes --python-version 3.14 -o requirements.txt`.
  - Install in the fresh-venv test with `uv pip sync requirements.txt` or `pip install --require-hashes -r requirements.txt`.
  - Optionally emit `pylock.toml` alongside it, but do not make it the only lock file while pip and uv still mark the feature experimental.
- **Record `environment.json` at training time (recommendation):**
  - `sys.version`
  - `platform.platform()`, `platform.machine()`
  - CPU model and core count (`os.cpu_count()`)
  - `threadpoolctl.threadpool_info()`, which records the BLAS/OpenMP library, version and thread count
  - `OMP_NUM_THREADS` and other environment variables
  - `pip freeze` output
  - Seeds and the LightGBM params dict
  - Git commit and dirty flag
- **Determinism defaults:** set `deterministic=True`, `force_col_wise=True` (or row-wise), `seed=<fixed>` and `num_threads=<fixed int>`, plus `random_state` on every sklearn splitter and estimator. For a golden-prediction test, compare probabilities with a tolerance such as `atol=1e-6`, not bit-exactly, because BLAS and OpenMP builds differ across machines.

### Gaps
- CatBoost determinism documentation was not retrieved. CatBoost has `random_seed`, and its multi-threaded CPU training is often cited as deterministic, but neither point is verified here.
- The scikit-learn 1.8 "Parallelism, resource management" page could not be fetched.
- Wheel availability for LightGBM 4.7.0 and CatBoost on Python 3.14 (cp314) was not verified.

## Q3. Tests a generated inference project should include

### Takeaway
Beyond the existing schema, missing-column, unseen-category, NaN and CLI tests, add these tests:
- extra and reordered columns
- dtype drift
- empty input
- single-row input
- class-label set equality
- probabilities in [0, 1] summing to 1
- a golden-prediction regression against saved outputs
- artifact hash and version checks
- a fresh-venv install test

These map onto the ML Test Score's data, model and infrastructure categories, and onto Rules of ML Rule 37 on training/serving skew.

### Cited Findings
- **ML Test Score: the rubric.** Breck et al. (IEEE Big Data 2017) give 28 specific tests and monitoring needs in four groups: features and data, model development, infrastructure, and monitoring. The rubric was validated in interviews with the maintainers of 36 production systems. **[search]** — [The ML Test Score (Google Research)](https://research.google/pubs/pub46555/); [PDF](https://research.google.com/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- **ML Test Score: example tests.** "Test model quality on important data slices." "Test the reproducibility of training." "Test the cost of each feature." **[search]** — [same PDF](https://research.google.com/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- **Rules of ML: Rule 29.** Save the features used at serving time and reuse them for training. **[search]** — [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml/)
- **Rules of ML: Rule 37.** "Applying a model to an example in the training data and the same example at serving should give exactly the same result. A discrepancy here probably indicates an engineering error." This directly motivates a golden-prediction test: predict.py's output on a held-out sample must match the training-time predictions. **[search]** — [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml/)
- **Google ML crash course: monitor skew.** Track the number of skewed features and the ratio of skewed examples per feature. **[search]** — [Google ML Crash Course: monitoring](https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring)
- **pandera: column checks.**
  - `DataFrameSchema(strict=True)` rejects extra columns; `strict='filter'` drops them instead.
  - `coerce=True` casts to the declared dtype before checks.
  - `ordered=True` validates column order. The docs note that many ML libraries convert to numpy, where order matters.

  **[search]** — [pandera DataFrame Schemas](https://pandera.readthedocs.io/en/stable/dataframe_schemas.html); [pandera dtype validation](https://pandera.readthedocs.io/en/latest/dtype_validation.html)

### Inferences
- **Recommended test list for `tests/test_inference.py`** (a recommendation drawn from the sources above):
  1. **Schema:** required columns present. A missing column fails with a clear error message.
  2. **Extra columns** are ignored or dropped, and this is logged.
  3. **Column order:** shuffling the input columns gives identical predictions. Reindex to the feature_plan order.
  4. **Dtype drift:** numeric columns arriving as strings (for example "1,5" or "NA") are coerced or rejected per the policy in feature_plan; an int column arriving as float is accepted.
  5. **Missing values:** an all-NaN row and an all-NaN column do not crash.
  6. **Unseen categories:** they do not crash, and they are counted in the drift report.
  7. **Empty CSV** with a header only gives an empty output with the right columns and exit code 0. If a different policy is chosen, document it.
  8. **Single row** works, guarding against shape bugs.
  9. **Class labels:** `set(output labels) ⊆ classes_ from metadata`. Probability columns are named after the classes in the correct order.
  10. **Probabilities** lie in [0, 1], and each row sums to 1 within 1e-6.
  11. **Golden predictions:** ~100 to 1,000 held-out rows are saved at training time (`tests/golden_input.csv`, `tests/golden_output.csv`). Predictions must match labels exactly and probabilities within `atol≈1e-6`.
  12. **Artifact integrity:** the SHA-256 of model.joblib matches metadata, and installed package versions match the recorded ones.
  13. **Determinism:** two predict calls on the same input give identical results.
  14. **CLI round trip** via `subprocess`.
  15. **Fresh-venv install (slow/opt-in marker):**
      1. Create a venv with `uv venv`.
      2. Run `uv pip sync requirements.txt` (with hashes).
      3. Run pytest in it.
  16. **Performance smoke test:** predicting on 1k rows takes less than X seconds (a loose bound).
- pandera is optional. A hand-rolled check against `feature_plan.json` avoids adding a dependency, which matters for deployment complexity (see Q6).

### Gaps
- The full list of the ML Test Score's 28 tests was not retrieved verbatim, in particular the monitoring section.
- Great Expectations docs were not retrieved.

## Q4. Model cards and metadata

### Takeaway
Model cards (Mitchell et al., FAT* 2019) define nine sections. For an AutoML tabular classifier, `model_card.md` should fill these sections from data the tool already has. A machine-readable `metadata.json` should carry the provenance: hashes, git commit, versions, seeds and the feature plan. sklearn's own docs list training-data reference, code, versions and CV score as the minimum metadata.

### Cited Findings
- **Model cards: the nine sections.** Model details, intended use, factors, metrics, evaluation data, training data, quantitative analyses, ethical considerations, and caveats and recommendations. Model cards are "short documents accompanying trained machine learning models that provide benchmarked evaluation in a variety of conditions". **[search]** — [Mitchell et al. 2019, arXiv:1810.03993](https://arxiv.org/abs/1810.03993) (DOI 10.1145/3287560.3287596)
- **Model cards: section contents.** "Intended use" includes out-of-scope uses that are easily confused with the intended ones. "Metrics" covers performance measures, decision thresholds and variation approaches. "Evaluation data" should justify the dataset choice and describe preprocessing. **[search]** — [ar5iv rendering of 1810.03993](https://ar5iv.labs.arxiv.org/html/1810.03993)
- **sklearn minimum metadata.** An immutable training-data snapshot reference, the generating code, dependency versions, and the CV score. **[fetched]** — [sklearn model_persistence.rst](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.X/doc/model_persistence.rst)
- **ML Test Score on slices.** It recommends testing model quality on important data slices. **[search]** — [ML Test Score PDF](https://research.google.com/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)

### Inferences
- **`metadata.json` fields (recommendation):**
  - schema_version
  - created_at (UTC)
  - tool name and version
  - git commit and dirty flag
  - training-data SHA-256 (of the raw file bytes), plus row and column counts
  - target column and class list in model order
  - positive class (if binary)
  - feature_plan hash
  - model.joblib SHA-256 and size in bytes
  - Python, platform and CPU
  - package versions
  - threadpool_info
  - seeds
  - the final estimator's hyperparameters
  - CV scheme (folds, stratification, seed)
  - CV mean±std per metric
  - holdout metrics
  - training wall time, CPU time and peak RSS
  - inference latency per 1k rows
- **`model_card.md` for tabular classification (recommendation):**
  - Intended use and out-of-scope uses (a placeholder for the user to fill in).
  - Training data summary: rows, columns, class balance, missing rates, and a pointer to a datasheet.
  - Metrics with CV variance: ROC-AUC or log-loss, balanced accuracy, macro-F1, a calibration measure (Brier score or ECE), and the confusion matrix at the chosen threshold.
  - Per-slice metrics for user-flagged columns.
  - Known limitations: the unseen-category policy, extrapolation outside the training range, and class imbalance.
  - Ethical considerations: a placeholder.
  - How to reproduce.
- Gebru et al. "Datasheets for Datasets" (arXiv:1803.09010; CACM 2021) is the companion standard for documenting the training data. It was not fetched in this session; see https://arxiv.org/abs/1803.09010.

### Gaps
- The model-card section list comes from secondary summaries; the arXiv text could not be fetched.
- The Datasheets for Datasets section list was not verified in this session.

## Q5. Measuring runtime and peak memory, and how AMLB and TabArena report them

### Takeaway
Measure each stage in a fresh subprocess and record five quantities:
- wall time, with `time.perf_counter`
- process CPU time, with `time.process_time` or `ru_utime + ru_stime`
- peak RSS, with `resource.getrusage(...).ru_maxrss` or psutil sampling
- inference latency normalized per 1,000 rows, as the median over repeats after a warm-up
- artifact size in bytes

Do not use tracemalloc for peak memory: it only sees Python-allocator blocks, so it misses most LightGBM, numpy and OpenMP native allocations. TabArena-derived reports use "time per 1,000 rows" medians. AMLB analyses inference time as a trade-off against accuracy.

### Cited Findings
- **tracemalloc's scope.** It traces "memory blocks allocated by Python" by installing hooks on Python's memory allocators. `get_traced_memory()` returns `(current, peak)`, and `reset_peak()` was added in 3.9. The doc does not claim to cover raw `malloc` calls from C extensions; C extensions can use other domains. **[fetched]** — [CPython Doc/library/tracemalloc.rst](https://raw.githubusercontent.com/python/cpython/main/Doc/library/tracemalloc.rst)
- **getrusage.** `ru_maxrss` is the "maximum resident set size". `RUSAGE_SELF` is "the sum of resources used by all threads in the process". `RUSAGE_CHILDREN` covers "child processes of the calling process which have been terminated and waited for". `ru_utime` and `ru_stime` are float seconds. The Python doc does not state units and defers to getrusage(2). **[fetched]** — [CPython Doc/library/resource.rst](https://raw.githubusercontent.com/python/cpython/main/Doc/library/resource.rst)
- **ru_maxrss units.** On Linux they are kilobytes; on macOS, bytes. This is from prior knowledge of the getrusage(2) man page and was not re-fetched this session. — [getrusage(2) man page](https://man7.org/linux/man-pages/man2/getrusage.2.html)
- **AMLB.** Gijsbers et al. (JMLR 2024) evaluate AutoML frameworks on accuracy, its trade-offs with inference time, and framework failures. A 2025 follow-up estimates that running one method on the full benchmark costs about 40,000 CPU hours, and proposes shorter budgets and early stopping. **[search]**; the exact inference-time protocol, such as batch size, could not be verified. — [AMLB arXiv:2207.12560](https://arxiv.org/abs/2207.12560); [AMLB shorter time constraints, arXiv:2504.01222](https://arxiv.org/abs/2504.01222)
- **TabArena: stored timings.** Results include per-split train time and inference time. The official protocol is 8-fold bagging. Methods are run "on the benchmark hardware" with a configuration, time limit and package version fixed at run start. Up to 200 configurations are tried per model; the lite variant uses the default plus about 25 random configurations. **[fetched]** — [TabArena README](https://raw.githubusercontent.com/autogluon/tabarena/main/README.md)
- **TabArena-derived reports: per-1k-row medians.** Papers reporting on TabArena give "train and predict times... medians over the datasets... of the time per 1,000 rows" (TabPFN-3.5 report). The Mitra-v2 report notes the harness "does not time prediction separately", so recorded end-to-end unit time includes bagged prediction. **[search]** — [TabArena paper arXiv:2506.16791](https://arxiv.org/abs/2506.16791); [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895); [Mitra-v2 report](https://arxiv.org/pdf/2609.04540)

### Inferences
- **Recommended measurement protocol (recommendation):**
  1. **One stage per fresh subprocess.** Run each stage (load data, preprocess, train or search, refit, serialize, load artifact, predict) in its own `subprocess`, so that `ru_maxrss` of `RUSAGE_CHILDREN` gives that stage's peak RSS uncontaminated by earlier stages. Alternatively, sample `psutil.Process().memory_info().rss` from a thread every ~10 ms, which also gives a per-stage peak. Report peak RSS in MiB. Normalize units with `sys.platform`: KB on Linux, bytes on macOS.
  2. **Time.** Record wall time with `time.perf_counter()` and CPU time with `time.process_time()` (this process only; add children via `RUSAGE_CHILDREN`). Report CPU/wall as effective parallelism. On a 16-core box, this exposes whether LightGBM and joblib are actually using the cores.
  3. **Matched compute budgets.** Define a budget as wall-clock seconds and n_jobs or num_threads (for example 16 threads × T seconds), and record the CPU-seconds actually consumed. Fix `OMP_NUM_THREADS` and `num_threads` identically across compared systems, and record `threadpool_info()`. Wall time alone, without a fixed thread count, is not comparable.
  4. **Inference latency.**
     1. Load the model, excluded from latency but reported separately as cold-start time.
     2. Warm up with one call.
     3. Time `predict_proba` on batches of 1,000 rows, using 5 to 20 repeats.
     4. Report the median and p90 time per 1,000 rows, plus single-row latency, which is dominated by pandas overhead.
     5. Repeat with `num_threads=1` and with 16 threads.
  5. **Artifact size.** Report `os.path.getsize` of model.joblib, both uncompressed and with joblib compress=3, and the total size of the project directory.
  6. **Avoid tracemalloc for peaks.** It is only useful for Python-level allocation debugging; it will under-report LightGBM and numpy native buffers.

### Gaps
- AMLB's and TabArena's exact timing definitions were not verified from primary text: arXiv was unreachable, and the TabArena README is silent on hardware and on memory measurement.
- No primary source was found specifying TabArena's memory measurement or limits.

## Q6. Deployment-complexity scoring

### Takeaway
No standard published metric was found. A transparent additive score built from measurable facts is defensible. In-context foundation models (TabPFN, TabICL) score worse on several axes:
- The "fitted" object is essentially the training data plus pretrained weights, so the training data ships with the model, which has privacy and size implications.
- Predict cost scales with training-set size.
- TabPFN ≥2.5 weights carry non-commercial licences.

### Cited Findings
- **TabPFN stores the training data.** Its `fit()` is "merely storing the training data", and prediction is a forward pass that uses the training set as context. Memory scales quadratically with context size. Without the fit cache, the model is effectively re-run on every `.predict()`. With `fit_mode='fit_with_cache'`, the cache uses about 6.1 KB of GPU memory and 48.8 KB of CPU memory per training-data cell, which is "only suitable for small training sets". **[search]** — [What exactly has TabPFN learned to do? arXiv:2502.08978](https://arxiv.org/html/2502.08978v1); [TabPFN-2.5 report arXiv:2511.08667](https://arxiv.org/abs/2511.08667)
- **TabPFN licensing.** TabPFN-2.6 weights are licensed for non-commercial, non-production use, and outputs are restricted to non-commercial purposes. TabPFN-3 permits evaluation in commercial settings but not production use. The `tabpfn` package code is Apache-2.0. **[search]** — [Prior-Labs/tabpfn_2_6 model card](https://huggingface.co/Prior-Labs/tabpfn_2_6); [scancode tabpfn-2.6 licence entry](https://scancode-licensedb.aboutcode.org/tabpfn-2.6-v1.0.yml); [TabPFN-3 report](https://arxiv.org/pdf/2605.13986)
- **TabICL.** It uses the training data as context; fit and predict happen in a single forward pass. `fit` can cache key-value projections of the training data so that repeated predictions only process the test rows. Licence: described as permissive, BSD-3-Clause per a 2026 paper using it; check the LICENSE file. **[search]** — [soda-inria/tabicl](https://github.com/soda-inria/tabicl); [TabICL paper arXiv:2502.05564](https://arxiv.org/abs/2502.05564)
- **CatBoost exports.** Native `.cbm` is fastest. ONNX export drops categorical support, which affects whether a no-Python deployment is possible. **[search]** — [CatBoost apply ONNX](https://catboost.ai/docs/en/concepts/apply-onnx-ml)

### Inferences
- **Proposed deployment-complexity rubric (recommendation, not a published standard).** Score each axis from 0 to 2 and sum:
  1. Number of transitive runtime dependencies (from the lock file).
  2. Total installed size of the venv, in MB.
  3. Whether every dependency has binary wheels for cp314 on linux x86_64, aarch64, macOS and Windows; needing a compiler or source build is penalized.
  4. Whether a GPU is required or strongly recommended.
  5. Artifact size.
  6. Whether training data ships inside the artifact. Yes for TabPFN and TabICL caches, and for kNN; no for GBDTs. This has privacy and GDPR implications.
  7. Cold-start load time.
  8. Inference latency per 1k rows on CPU.
  9. Licence restrictions on weights or outputs. Non-commercial is a hard flag.
  10. Need to download pretrained weights at runtime, which matters offline.
  11. Whether the artifact can be loaded without arbitrary code execution, as with ONNX or LightGBM text versus pickle.
- **Counting the axes.** Count dependencies with `uv pip tree`, or the number of packages in requirements.txt. Measure installed size with `du -s` on the venv `site-packages`.

### Gaps
- I found no published, standard "deployment complexity" metric for AutoML. The rubric above is original.
- Python 3.14 wheel availability for TabPFN (torch) and CatBoost was not verified.

## Q7. Drift and unseen-category monitoring inside predict.py

### Takeaway
Store a compact training profile in feature_plan.json or `training_profile.json`, and have predict.py emit a per-batch `drift_report.json`:
- per-column missing rate vs the training rate
- the rate of categories not seen in training
- the share of numeric values outside the training range
- optionally PSI on quantile bins

The report should warn rather than fail, unless thresholds are exceeded and a `--strict` flag is set. This operationalizes Rules of ML Rules 29 and 37 and the crash-course advice to track skewed features.

### Cited Findings
- **Monitoring advice.** Track "the number of detected skewed features, and the ratio of skewed examples per feature". Training-serving skew includes feature skew, where engineered data differs between training and serving. **[search]** — [Google ML Crash Course: monitoring](https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring)
- **Rule 37.** Measure training/serving skew; identical inputs must give identical outputs. **[search]** — [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml/)
- **LightGBM negative categorical codes.** They are treated as missing, so an unseen category encoded as -1 is silently routed as missing. This is why novelty must be counted before encoding. **[fetched]** — [LightGBM Parameters.rst](https://raw.githubusercontent.com/microsoft/LightGBM/master/docs/Parameters.rst)

### Inferences
- **Lightweight checks for predict.py (recommendation; numpy and pandas only, so no new dependencies):**
  - **Training profile:** for each numeric feature, missing_rate, min, max, and 10 quantile bin edges with training proportions. For each categorical feature, missing_rate, the category set (or top-K plus an "other" share) and frequencies.
  - **Per-batch statistics:**
    - novelty rate = share of non-null values not in the training category set
    - missing-rate delta
    - out-of-range share
    - PSI = Σ (p_i − q_i) ln(p_i / q_i) on the stored bins, with epsilon smoothing
    - prediction-class distribution vs the training prior
  - **Warning thresholds:** default warnings at novelty rate > 5%, an absolute missing-rate delta > 10 percentage points, and PSI > 0.2. These are common rules of thumb, not sourced here.
  - **Outputs:** a stderr summary plus `drift_report.json`. Optionally add a per-row `n_unseen_categories` and `n_missing` column to the output CSV.
- Add a test that a batch with injected unseen categories produces a novelty rate > 0 in the report.

### Gaps
- No primary source was retrieved for the conventional PSI thresholds (0.1 and 0.2); treat them as heuristics.
- Evidently and NannyML defaults were not researched, as they are heavier dependencies.
