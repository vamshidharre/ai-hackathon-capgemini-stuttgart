"""LLM agents. Each agent = (prompt builder, small output schema, merge into a safe contract).

Call budget per run: strategist 1, reviewer 1 (+1 only if refine happened? no: reviewer runs once),
model-card writer 1 optional  => <= 3 calls, ~5k tokens total.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .contracts import ModelName, ModelSpec, Profile, Review, Strategy, TrainResult
from .llm import LLMClient
from .policy import clamp_strategy, default_review
from .runlog import RunContext


class StrategistOutput(BaseModel):
    """What the LLM is allowed to decide. Everything else stays deterministic."""
    model_config = ConfigDict(extra="ignore")
    drop_columns: list[str] = []
    drop_reasons: dict[str, str] = {}
    categorical_columns: list[str] = []
    models: list[ModelName] = Field(default_factory=lambda: ["lgbm", "hgb", "extratrees"], max_length=4)
    model_time_shares: list[float] = []
    search_effort: Literal["low", "medium", "high"] = "medium"
    rationale: str = Field(default="", max_length=600)


STRATEGIST_SYSTEM = (
    "You are a senior ML engineer configuring an AutoML run for tabular classification. "
    "You see only a statistical profile (no raw rows). Decide: columns to drop (leakage, identifiers, "
    "post-outcome timestamps, free-text noise), columns that are categorical despite numeric dtype, "
    "model shortlist from [lgbm,hgb,extratrees,logreg,xgb], time shares, search effort. "
    "Be conservative: dropping a useful column costs more than keeping a useless one. "
    "Answer with ONE JSON object matching this JSON schema, no prose:\n"
)

REVIEWER_SYSTEM = (
    "You review cross-validated AutoML results for tabular classification. Decide 'accept' or 'refine' "
    "(at most one refine; only if a concrete action is likely to improve macro-F1 by >0.005 or fix a failure). "
    "Answer with ONE JSON object matching this JSON schema, no prose:\n"
)

_EFFORT_TRIALS = {"low": 0.5, "medium": 1.0, "high": 1.5}


def run_strategist(profile: Profile, default: Strategy, llm: LLMClient, ctx: RunContext) -> Strategy:
    if not llm.enabled:
        ctx.fallback("strategist", llm.disabled_reason() or "disabled")
        return default
    user = json.dumps({"profile": profile.compact(), "default_strategy": {
        "drop_columns": default.drop_columns, "models": [m.name for m in default.models]}}, separators=(",", ":"))
    out, usage = llm.complete_json("strategist", STRATEGIST_SYSTEM + json.dumps(StrategistOutput.model_json_schema()),
                                   user, StrategistOutput, max_output_tokens=700)
    ctx.record_llm(usage)
    if out is None:
        ctx.fallback("strategist", usage.error or "invalid")
        return default
    shares = out.model_time_shares if len(out.model_time_shares) == len(out.models) else [1.0] * len(out.models)
    base_trials = {m.name: m.n_trials for m in default.models}
    models = [ModelSpec(name=n, time_share=max(s, 0.05),
                        n_trials=int(base_trials.get(n, 8) * _EFFORT_TRIALS[out.search_effort]))
              for n, s in zip(out.models, shares)]
    proposal = default.model_copy(update={"drop_columns": out.drop_columns, "drop_reasons": out.drop_reasons,
                                          "categorical_columns": out.categorical_columns, "models": models,
                                          "rationale": out.rationale})
    final = clamp_strategy(proposal, default, profile)
    ctx.decision("strategy", {"drop": final.drop_columns, "models": [m.name for m in final.models]}, "llm",
                 out.rationale[:200])
    return final


def run_reviewer(result: TrainResult, strategy: Strategy, profile: Profile, budget_left_s: float,
                 llm: LLMClient, ctx: RunContext) -> Review:
    rule = default_review(result, budget_left_s)
    if not llm.enabled:
        ctx.fallback("reviewer", llm.disabled_reason() or "disabled")
        return rule
    summary = {
        "oof": {k: round(v, 4) for k, v in result.oof_metrics.model_dump(exclude={"per_class", "confusion"}).items()},
        "per_class_f1": {k: round(v["f1"], 3) for k, v in result.oof_metrics.per_class.items()},
        "baselines": {k: round(v.macro_f1, 4) for k, v in result.baseline_metrics.items()},
        "candidates": [{"model": c.model, "macro_f1": round(c.cv_metrics.macro_f1, 4), "status": c.status,
                        "fold_std": round(_std(c.fold_scores), 4)} for c in result.candidates],
        "dropped": strategy.drop_columns, "budget_left_s": int(budget_left_s),
        "rule_based_review": rule.model_dump(),
    }
    out, usage = llm.complete_json("reviewer", REVIEWER_SYSTEM + json.dumps(Review.model_json_schema()),
                                   json.dumps(summary, separators=(",", ":")), Review, max_output_tokens=500)
    ctx.record_llm(usage)
    if out is None:
        ctx.fallback("reviewer", usage.error or "invalid")
        return rule
    if budget_left_s < 90:
        out = out.model_copy(update={"decision": "accept", "notes": out.notes + " [forced accept: budget]"})
    return out.model_copy(update={"source": "llm"})


def _std(x: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    m = sum(x) / len(x)
    return (sum((v - m) ** 2 for v in x) / (len(x) - 1)) ** 0.5
