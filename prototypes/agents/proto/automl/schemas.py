"""Pydantic v2 contracts for every agent hand-off. extra='forbid' everywhere: unknown keys = invalid."""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

Strict = ConfigDict(extra="forbid", str_strip_whitespace=True)

ModelName = Literal["lightgbm", "xgboost", "catboost", "hist_gb", "extra_trees", "random_forest", "logreg"]
DropReason = Literal["identifier", "leakage", "near_constant", "redundant", "no_signal_mostly_missing",
                     "free_text", "post_outcome"]


# ----------------------------------------------------------------------------- Strategist
class DropDecision(BaseModel):
    model_config = Strict
    column: str
    reason: DropReason
    note: str = Field("", max_length=160)


class DatePair(BaseModel):
    model_config = Strict
    start: str
    end: str            # feature = (end - start) in days


class DateWindow(BaseModel):
    model_config = Strict
    date: str
    start: str
    end: str            # feature = 1 if start <= date <= end else 0 (NaN-safe)


class Sentinel(BaseModel):
    model_config = Strict
    column: str
    value: str          # replaced by NaN + indicator column "<col>__is_sentinel"


class CVPlan(BaseModel):
    model_config = Strict
    n_splits: int = Field(5, ge=3, le=5)
    group_column: str | None = None   # GroupKFold-style split if related rows must not leak


class Strategy(BaseModel):
    model_config = Strict
    drop_columns: list[DropDecision] = Field(default_factory=list, max_length=40)
    date_features: Literal["parts_and_deltas", "parts_only", "none"] = "parts_and_deltas"
    date_pairs: list[DatePair] = Field(default_factory=list, max_length=8)
    date_windows: list[DateWindow] = Field(default_factory=list, max_length=4)
    missing_indicators: list[str] = Field(default_factory=list, max_length=20)
    sentinel_values: list[Sentinel] = Field(default_factory=list, max_length=10)
    high_cardinality_encoding: Literal["native_categorical", "target_encoding", "frequency"] = "native_categorical"
    imbalance: Literal["class_weight_balanced", "class_weight_sqrt", "none"] = "class_weight_balanced"
    candidate_models: list[ModelName] = Field(default_factory=lambda: ["lightgbm"], min_length=1, max_length=3)
    tuning_trials: int = Field(20, ge=0, le=60)
    threshold_tuning: bool = True     # per-class probability scaling optimised for macro-F1 on OOF
    cv: CVPlan = Field(default_factory=CVPlan)
    rationale: str = Field("", max_length=800)
    confidence: float = Field(0.5, ge=0, le=1)

    @field_validator("candidate_models")
    @classmethod
    def _unique(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("candidate_models must be unique")
        return v


# ----------------------------------------------------------------------------- Reviewer
class _A(BaseModel):
    model_config = Strict


class IncreaseTuning(_A):
    action: Literal["increase_tuning_trials"]
    trials: int = Field(ge=10, le=60)


class SwitchModel(_A):
    action: Literal["switch_model"]
    model: ModelName


class EnsembleTop(_A):
    action: Literal["ensemble_top_k"]
    k: int = Field(2, ge=2, le=3)


class ClassWeight(_A):
    action: Literal["set_class_weight"]
    mode: Literal["class_weight_balanced", "class_weight_sqrt", "none"]


class Thresholds(_A):
    action: Literal["enable_threshold_tuning"]


class DropCols(_A):
    action: Literal["drop_columns"]
    columns: list[str] = Field(min_length=1, max_length=5)
    reason: DropReason


class Regularize(_A):
    action: Literal["increase_regularization"]
    strength: Literal["mild", "strong"] = "mild"


class AddMissingInd(_A):
    action: Literal["add_missing_indicators"]
    columns: list[str] = Field(min_length=1, max_length=10)


ReviewAction = Annotated[Union[IncreaseTuning, SwitchModel, EnsembleTop, ClassWeight, Thresholds,
                               DropCols, Regularize, AddMissingInd], Field(discriminator="action")]


class Review(BaseModel):
    model_config = Strict
    verdict: Literal["accept", "refine"]
    actions: list[ReviewAction] = Field(default_factory=list, max_length=2)
    suspected_issues: list[Literal["overfitting", "minority_class_failure", "leakage_suspected",
                                   "underfitting", "unstable_cv", "runtime_risk", "none"]] = Field(
        default_factory=list, max_length=4)
    rationale: str = Field("", max_length=600)

    @field_validator("actions")
    @classmethod
    def _refine_needs_action(cls, v, info):
        if info.data.get("verdict") == "refine" and not v:
            raise ValueError("verdict 'refine' requires at least one action")
        return v


# ----------------------------------------------------------------------------- Error doctor
class Recovery(BaseModel):
    model_config = Strict
    action: Literal["retry_same", "reduce_rows", "switch_model", "drop_column", "disable_feature_block",
                    "reduce_n_jobs", "skip_optional_stage", "abort"]
    model: ModelName | None = None
    column: str | None = None
    feature_block: Literal["dates", "missing_indicators", "target_encoding", "date_pairs"] | None = None
    row_fraction: float | None = Field(None, gt=0.05, le=0.9)
    diagnosis: str = Field("", max_length=300)


# ----------------------------------------------------------------------------- Doc writer
class ModelCardText(BaseModel):
    model_config = Strict
    summary: str = Field(max_length=900)
    data_notes: list[str] = Field(default_factory=list, max_length=6)
    limitations: list[str] = Field(default_factory=list, max_length=6)
    intended_use: str = Field("", max_length=400)

    @field_validator("summary", "intended_use")
    @classmethod
    def _no_numbers(cls, v):
        # numbers are inserted by the template from metrics.json, never by the LLM (no hallucinated metrics)
        import re
        if re.search(r"\d+[.,]\d+|\d+\s?%", v):
            raise ValueError("narrative must not contain numeric metric values; the template inserts them")
        return v
