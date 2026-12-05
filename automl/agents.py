"""LLM agents (IMPLEMENTATION_PLAN.md §6, D17-D19). Exactly two agents, each with a closed action menu:

  Strategist (1 call):  sees render_profile() (statistics only, never raw rows) and may
                        - drop up to 40 columns for a semantic reason (identifier / leakage / post_outcome /
                          redundant / free_text)  -> the thing statistics cannot see (column MEANING)
                        - force numeric-coded columns to categorical
                        - choose the imbalance treatment (both | balanced | sqrt)
  Reviewer   (<= 1 call): sees the CV result summary and answers accept | refine with ONE action
                        (drop_columns | set_imbalance). A refine is only adopted if a paired re-run on the
                        same folds gains >= max(0.003, 0.5 fold-std) (gate in orchestrator).

Every answer is a pydantic object (extra=forbid), checked against the profile, retried once with the
validation error, and otherwise replaced by the deterministic policy. Hard guardrails always win.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import Profile, Review, Strategy, TrainResult
from .llm import LLMClient
from .policy import default_review
from .runlog import RunContext


class DropDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    reason: Literal["identifier", "leakage", "post_outcome", "redundant", "free_text"]


class StrategistOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drop_columns: list[DropDecision] = Field(default_factory=list, max_length=40)
    force_categorical: list[str] = Field(default_factory=list, max_length=20)
    imbalance: Literal["balanced", "sqrt", "both"] = "both"
    rationale: str = Field(default="", max_length=600)
    confidence: float = Field(default=0.5, ge=0, le=1)


class ReviewerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["accept", "refine"]
    action: Literal["none", "drop_columns", "set_imbalance"] = "none"
    columns: list[str] = Field(default_factory=list, max_length=5)
    imbalance: Literal["balanced", "sqrt", "both"] | None = None
    suspected_issues: list[Literal["overfitting", "minority_class_failure", "leakage_suspected",
                                   "unstable_cv", "none"]] = Field(default_factory=list, max_length=3)
    rationale: str = Field(default="", max_length=600)

    @model_validator(mode="after")
    def _consistent(self):
        if self.verdict == "refine" and self.action == "none":
            raise ValueError("verdict=refine requires an action")
        if self.action == "drop_columns" and not self.columns:
            raise ValueError("action=drop_columns requires columns")
        if self.action == "set_imbalance" and self.imbalance is None:
            raise ValueError("action=set_imbalance requires imbalance")
        return self


STRATEGIST_SYSTEM = """ROLE=strategist. You configure an AutoML run for tabular classification.
You see ONLY a statistical profile (no raw rows). The deterministic pipeline already drops identifiers,
constant / near-constant and duplicate columns and handles dates, missing values and categories itself.
Your job is the judgement statistics cannot make, based on column NAMES and statistics:
- drop columns that are identifiers, LEAK the target, or are only known AFTER the outcome (post_outcome),
  are redundant copies, or are free text noise. Be conservative: dropping a useful column costs more than
  keeping a useless one. Never drop more than half of the columns.
- force_categorical: numeric-looking columns that are really codes (e.g. zip, store number).
- imbalance: "both" (default, robust), "balanced" or "sqrt".
Answer with ONE JSON object matching this JSON schema, no prose:
"""

REVIEWER_SYSTEM = """ROLE=reviewer. You review cross-validated AutoML results for tabular classification.
Answer "accept" unless ONE concrete action is likely to improve macro-F1 by > 0.005 or fix a failure:
drop_columns (max 5, e.g. a suspected leak with suspicious single-column score) or set_imbalance.
Your proposal is re-tested on the same folds and only kept if it measurably helps.
Answer with ONE JSON object matching this JSON schema, no prose:
"""


def render_profile(p: Profile, hard_drops: list[str], max_cols: int = 80) -> str:
    """Compact pipe table (~1-1.5k tokens for 40 columns). Class names and sentinel values only, no rows."""
    t = p.target
    lines = [f"dataset={p.dataset_name} rows={p.n_rows} cols={p.n_cols} target={t.name} task={t.task} "
             f"classes={t.n_classes} min_class={t.min_class_count} imbalance={t.imbalance_ratio:.0f}:1 "
             f"dup_rows={p.n_duplicate_feature_rows}",
             f"already_dropped_by_rules={hard_drops}",
             "single_col_f1 = macro-F1 of a lookup model using only that column (leak signal)",
             "| column | kind | missing | n_unique | top_share | single_col_f1 | flags |", "|---|---|---|---|---|---|---|"]
    for c in p.columns[:max_cols]:
        if c.name == t.name:
            continue
        flags = ",".join(c.flags + ([f"sentinel={c.sentinel_values}"] if c.sentinel_values else []))
        sf = "" if c.target_assoc is None else f"{c.target_assoc:.3f}"
        lines.append(f"| {c.name} | {c.kind.value} | {c.missing_frac:.3f} | {c.n_unique} | "
                     f"{c.top_value_frac:.3f} | {sf} | {flags} |")
    return "\n".join(lines)


def _semantic_check(out: StrategistOutput, p: Profile) -> list[str]:
    names = {c.name for c in p.columns}
    errs = [f"unknown column {d.column!r}" for d in out.drop_columns if d.column not in names]
    errs += [f"cannot drop target {t!r}" for t in [d.column for d in out.drop_columns] if t == p.target.name]
    errs += [f"unknown column {c!r}" for c in out.force_categorical if c not in names]
    if len(out.drop_columns) > 0.5 * len(names):
        errs.append("drops more than half of the columns")
    return errs


def run_strategist(profile: Profile, default: Strategy, llm: LLMClient, ctx: RunContext) -> Strategy:
    if not llm.enabled:
        ctx.fallback("strategist", llm.disabled_reason() or "disabled")
        return default
    user = render_profile(profile, default.drop_columns) + '\n\n{"role": "strategist"}'
    system = STRATEGIST_SYSTEM + json.dumps(StrategistOutput.model_json_schema(), separators=(",", ":"))
    out, usage = llm.complete_json("strategist", system, user, StrategistOutput, max_output_tokens=700)
    ctx.record_llm(usage)
    errs = _semantic_check(out, profile) if out is not None else []
    if out is not None and errs:          # one semantic repair round (counts as the single retry)
        out2, usage2 = llm.complete_json("strategist", system, user + "\n\nYour previous answer was rejected: "
                                         + "; ".join(errs) + ". Return corrected JSON only.",
                                         StrategistOutput, max_output_tokens=700, retries=0)
        ctx.record_llm(usage2)
        out = out2 if out2 is not None and not _semantic_check(out2, profile) else None
    if out is None:
        ctx.fallback("strategist", usage.error or "invalid after retry")
        return default
    llm_drops = {d.column: d.reason for d in out.drop_columns if d.column != profile.target.name}
    drops = sorted(set(default.drop_columns) | set(llm_drops))
    cats = [c for c in out.force_categorical if c not in drops]
    final = default.model_copy(update={
        "source": "llm+policy", "drop_columns": drops,
        "drop_reasons": {**default.drop_reasons, **{k: f"llm:{v}" for k, v in llm_drops.items()}},
        "categorical_columns": cats, "imbalance": out.imbalance, "rationale": out.rationale[:400]})
    added = sorted(set(drops) - set(default.drop_columns))
    ctx.decision("strategist", {"llm_drops": added, "force_categorical": cats, "imbalance": out.imbalance},
                 "llm", out.rationale[:200], default={"drops": default.drop_columns, "imbalance": default.imbalance},
                 confidence=out.confidence)
    return final


def run_reviewer(result: TrainResult, strategy: Strategy, profile: Profile, budget_left_s: float,
                 llm: LLMClient, ctx: RunContext) -> Review:
    rule = default_review(result, budget_left_s)
    if not llm.enabled:
        ctx.fallback("reviewer", llm.disabled_reason() or "disabled")
        return rule
    if budget_left_s < 0.25 * max(result.train_seconds, 1) + 60:
        ctx.fallback("reviewer", "skipped: budget almost used")
        return rule
    summary = {
        "role": "reviewer",
        "cv_scheme": result.cv_scheme, "model": result.model_summary,
        "oof": {k: round(v, 4) for k, v in result.oof_metrics.model_dump(
            exclude={"per_class", "confusion"}).items()},
        "fold_macro_f1": [round(x, 3) for x in result.fold_macro_f1],
        "per_class_f1": {k: [round(v["f1"], 3), int(v["support"])] for k, v in result.oof_metrics.per_class.items()},
        "baselines": {k: round(v.macro_f1, 4) for k, v in result.baseline_metrics.items()},
        "candidates": [{"model": c.model, "macro_f1": round(c.cv_metrics.macro_f1, 4), "status": c.status}
                       for c in result.candidates],
        "dropped": strategy.drop_columns, "imbalance": strategy.imbalance,
        "columns": [c.name for c in profile.columns if c.name not in strategy.drop_columns][:80],
    }
    system = REVIEWER_SYSTEM + json.dumps(ReviewerOutput.model_json_schema(), separators=(",", ":"))
    out, usage = llm.complete_json("reviewer", system, json.dumps(summary, separators=(",", ":")),
                                   ReviewerOutput, max_output_tokens=400)
    ctx.record_llm(usage)
    if out is None:
        ctx.fallback("reviewer", usage.error or "invalid")
        return rule
    names = {c.name for c in profile.columns}
    cols = [c for c in out.columns if c in names and c != profile.target.name]
    action = out.action
    if action == "drop_columns" and not cols:
        action = "none"
    if action == "set_imbalance" and out.imbalance == strategy.imbalance:
        action = "none"
    decision = "refine" if (out.verdict == "refine" and action != "none") else "accept"
    review = Review(source="llm", decision=decision, issues=[i for i in out.suspected_issues if i != "none"],
                    refine_actions=[action] if decision == "refine" else [],
                    drop_columns=cols if decision == "refine" and action == "drop_columns" else [],
                    imbalance=out.imbalance if decision == "refine" and action == "set_imbalance" else None,
                    notes=out.rationale[:600])
    ctx.decision("reviewer", {"verdict": decision, "action": action, "columns": cols, "imbalance": out.imbalance},
                 "llm", out.rationale[:200])
    return review
