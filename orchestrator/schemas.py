"""Pydantic v2 structured output contracts for the four LLM agents (Profiler, Modeler, Evaluator, Packager)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orchestrator.config import MODEL_FAMILIES

ACTIONS = (
    "switch_class_weights",
    "tune_thresholds",
    "drop_columns",
    "treat_as_categorical",
    "increase_regularization",
    "fall_back_to",
    "accept",
)

ModelCode = Literal["blend", "lgbm", "hgb", "logreg", "dt"]
EvaluatorFamilyCode = Literal["blend", "lgbm", "hgb", "logreg", "dt", "none"]
ImbalanceCode = Literal["balanced", "sqrt_balanced", "none"]
ActionCode = Literal[
    "switch_class_weights",
    "tune_thresholds",
    "drop_columns",
    "treat_as_categorical",
    "increase_regularization",
    "fall_back_to",
    "accept",
]


class StrictAgentModel(BaseModel):
    """Base contract forbidding extra hallucinated keys."""

    model_config = ConfigDict(extra="forbid")


class TransformItem(StrictAgentModel):
    transform: str
    arguments: list[str]
    reason: str


class LeakageItem(StrictAgentModel):
    column: str
    reason: str
    exclude: bool


class ProfilerResponse(StrictAgentModel):
    target: str | None = Field(default=None)
    transforms: list[TransformItem]
    suspected_leakage: list[LeakageItem]


class ModelerResponse(StrictAgentModel):
    family: ModelCode
    imbalance: ImbalanceCode
    tune: bool
    threshold_tuning: bool
    reason: str


class EvaluatorResponse(StrictAgentModel):
    diagnosis: str
    action: ActionCode
    columns: list[str]
    family: EvaluatorFamilyCode
    reasons: list[str]


class PackagerResponse(StrictAgentModel):
    summary: str
    dropped: str
    validation: str
    weak_classes: str
    limitations: str


def _make_openai_strict(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce OpenRouter/OpenAI strict json_schema rules (additionalProperties: false, all required)."""
    out = dict(schema)
    if "$defs" in out:
        out["$defs"] = {k: _make_openai_strict(v) for k, v in out["$defs"].items()}
    if out.get("type") == "object" and "properties" in out:
        props = {k: _make_openai_strict(v) for k, v in out["properties"].items()}
        out["properties"] = props
        out["required"] = list(props.keys())
        out["additionalProperties"] = False
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = _make_openai_strict(out["items"])
    if "anyOf" in out:
        # Collapse Pydantic's anyOf: [{type: string}, {type: null}] into type: ["string", "null"]
        types = [branch.get("type") for branch in out["anyOf"] if isinstance(branch, dict) and set(branch.keys()) == {"type"}]
        if len(types) == len(out["anyOf"]) and types:
            out.pop("anyOf")
            out["type"] = types
        else:
            out["anyOf"] = [_make_openai_strict(b) if isinstance(b, dict) else b for b in out["anyOf"]]
    out.pop("title", None)
    out.pop("default", None)
    return out


def strict_schema(model_cls: type[StrictAgentModel]) -> dict[str, Any]:
    return _make_openai_strict(model_cls.model_json_schema())


AGENT_MODELS: dict[str, type[StrictAgentModel]] = {
    "profiler": ProfilerResponse,
    "modeler": ModelerResponse,
    "evaluator": EvaluatorResponse,
    "packager": PackagerResponse,
}

PROFILER = strict_schema(ProfilerResponse)
MODELER = strict_schema(ModelerResponse)
EVALUATOR = strict_schema(EvaluatorResponse)
PACKAGER = strict_schema(PackagerResponse)
assert set(MODEL_FAMILIES) == {"blend", "lgbm", "hgb", "logreg", "dt"}
