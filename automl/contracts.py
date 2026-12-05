"""Data contracts between stages. Every stage consumes/produces one of these models.

All models are pydantic v2, serialised to runs/<run_id>/<name>.json via `model_dump_json`.
LLM outputs are parsed with `Strategy.model_validate_json` / `Review.model_validate_json`;
anything that fails validation triggers the deterministic fallback in policy.py.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


# --------------------------------------------------------------------------- profile
class ColumnKind(str, Enum):
    numeric = "numeric"
    binary = "binary"
    categorical = "categorical"
    datetime = "datetime"
    text = "text"            # free text, high cardinality, long strings
    identifier = "identifier"  # unique-per-row or near-unique key
    constant = "constant"


class ColumnProfile(_Strict):
    name: str
    kind: ColumnKind
    dtype: str
    missing_frac: float = Field(ge=0, le=1)
    n_unique: int = Field(ge=0)
    unique_frac: float = Field(ge=0, le=1)
    top_value_frac: float = Field(ge=0, le=1)
    date_parse_rate: float | None = None
    sentinel_values: list[str] = []          # e.g. "2099-12-31"
    mean_str_len: float | None = None
    unseen_in_test_frac: float | None = None  # only if test file given
    target_assoc: float | None = None         # cheap leakage signal (e.g. max class purity); None if not computed
    flags: list[str] = []                     # "near_constant", "leak_suspect", "high_cardinality", "id_like"


class TargetProfile(_Strict):
    name: str
    task: Literal["binary", "multiclass"]
    n_classes: int = Field(ge=2)
    class_counts: dict[str, int]
    imbalance_ratio: float        # majority / minority
    min_class_count: int
    missing_target_rows: int = 0


class Profile(_Strict):
    schema_version: str = SCHEMA_VERSION
    dataset_name: str
    n_rows: int
    n_cols: int
    file_sha256: str
    sep: str
    encoding: str
    target: TargetProfile
    id_column: str | None
    columns: list[ColumnProfile]
    n_duplicate_feature_rows: int
    n_conflicting_duplicate_groups: int
    n_test_rows: int | None = None
    n_test_rows_in_train: int | None = None
    memory_mb: float
    warnings: list[str] = []

    def compact(self, max_cols: int = 80) -> dict:
        """Token-cheap view handed to the LLM (no raw values except sentinels/class names)."""
        d = self.model_dump(exclude={"file_sha256", "encoding"})
        d["columns"] = [
            {k: v for k, v in c.items() if v not in (None, [], "")}
            for c in d["columns"][:max_cols]
        ]
        return d


# --------------------------------------------------------------------------- strategy
ModelName = Literal["lgbm", "hgb", "extratrees", "logreg", "xgb", "dtree"]


class ModelSpec(_Strict):
    name: ModelName
    time_share: float = Field(gt=0, le=1, description="fraction of training budget for this model's search")
    n_trials: int = Field(ge=0, le=200, default=20)   # 0 = defaults only, no Optuna
    params: dict[str, float | int | str | bool] = {}  # fixed overrides


class FeatureRecipe(_Strict):
    date_parts: bool = True
    date_diffs: bool = True
    missing_indicators: bool = True
    frequency_encoding: bool = True
    max_onehot_cardinality: int = 20
    text_columns: Literal["drop", "length_only", "tfidf"] = "length_only"


class Strategy(_Strict):
    schema_version: str = SCHEMA_VERSION
    source: Literal["policy", "llm", "llm+policy"] = "policy"
    target: str
    drop_columns: list[str] = []
    drop_reasons: dict[str, str] = {}
    categorical_columns: list[str] = []   # override kind inference
    features: FeatureRecipe = FeatureRecipe()
    models: list[ModelSpec]
    cv_folds: int = Field(ge=2, le=10, default=5)
    group_duplicates: bool = True
    primary_metric: Literal["macro_f1", "balanced_accuracy", "f1", "roc_auc"] = "macro_f1"
    ensemble_top_k: int = Field(ge=1, le=5, default=3)
    class_scaling: bool = False           # per-class prob weights tuned on OOF (off: no gain in nested eval)
    imbalance: Literal["balanced", "sqrt", "both"] = "both"   # both = mean(P1, P2); balanced = P1; sqrt = P2
    search_row_cap: int = 200_000
    rationale: str = ""                   # <= 400 chars, from LLM or policy


# --------------------------------------------------------------------------- train / eval
class Metrics(_Strict):
    macro_f1: float
    balanced_accuracy: float
    weighted_f1: float
    accuracy: float
    macro_fpr: float                      # mean one-vs-rest false-positive rate
    per_class: dict[str, dict[str, float]] = {}   # label -> {precision, recall, f1, fpr, support}
    confusion: list[list[int]] | None = None


class CandidateResult(_Strict):
    model: str
    params: dict[str, float | int | str | bool]
    cv_metrics: Metrics
    fold_scores: list[float]
    fit_seconds: float
    n_trials_done: int = 0
    status: Literal["ok", "failed", "timeout", "rejected_by_guard", "skipped_budget"] = "ok"
    error: str | None = None


class TrainResult(_Strict):
    candidates: list[CandidateResult]
    ensemble_members: list[str]
    ensemble_weights: list[float]
    class_weights: list[float] | None      # per-class post-hoc prob scaling
    oof_metrics: Metrics                   # after ensemble + scaling
    baseline_metrics: dict[str, Metrics]   # "dummy", "dtree"
    guard_passed: bool
    cv_scheme: str                         # e.g. "StratifiedGroupKFold(5, groups=row_hash)"
    model_path: str                        # runs/<id>/model.joblib (full refit pipeline)
    refit_rows: int
    train_seconds: float
    safe_mode: bool = False                # True if fallback model was used
    n_splits: int = 5
    fold_macro_f1: list[float] = []
    model_summary: str = ""
    n_model_inputs: int = 0


class Review(_Strict):
    schema_version: str = SCHEMA_VERSION
    source: Literal["policy", "llm"] = "policy"
    decision: Literal["accept", "refine"]
    issues: list[str] = []
    refine_actions: list[Literal[
        "more_trials", "drop_columns", "disable_class_scaling", "add_model", "increase_regularization",
        "set_imbalance"
    ]] = []
    drop_columns: list[str] = []
    imbalance: Literal["balanced", "sqrt", "both"] | None = None
    add_models: list[ModelName] = []
    notes: str = ""


class PackageResult(_Strict):
    project_dir: str
    files: list[str]
    submission_path: str | None
    tests_passed: bool
    tests_summary: str          # e.g. "6 passed in 3.1s"
    predict_latency_ms_per_row: float | None = None


# --------------------------------------------------------------------------- run state
class Stage(str, Enum):
    INIT = "init"
    LOAD = "load"
    PROFILE = "profile"
    STRATEGIZE = "strategize"
    TRAIN = "train"
    REVIEW = "review"
    REFINE = "refine"
    PACKAGE = "package"
    VERIFY = "verify"
    DONE = "done"
    FAILED = "failed"


class LLMUsage(_Strict):
    provider: str
    model: str
    purpose: str                 # "strategist" | "reviewer" | "model_card"
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    latency_s: float = 0.0
    cached: bool = False
    ok: bool = True
    error: str | None = None


class RunSummary(_Strict):
    run_id: str
    status: Literal["success", "degraded", "failed"]
    exit_code: int
    stages: dict[str, float]     # stage -> seconds
    fallbacks: list[str]         # e.g. ["strategist:no_api_key"]
    metrics: Metrics | None
    llm_calls: int
    llm_tokens: int
    llm_usd: float
    wall_seconds: float
    project_dir: str | None
