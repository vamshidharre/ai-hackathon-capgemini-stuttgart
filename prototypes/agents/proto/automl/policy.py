"""Deterministic policies: (1) the default every agent falls back to, (2) the hard guardrails."""
from __future__ import annotations

import re

from .schemas import (CVPlan, DatePair, DropDecision, Recovery, Review, Sentinel, Strategy,
                      IncreaseTuning, Thresholds, Regularize, ClassWeight, ModelCardText)

ID_RATIO = 0.95
NEAR_CONST = 99.9


def hard_drops(profile: dict) -> list[DropDecision]:
    """Drops that are ALWAYS applied, whatever the LLM says (identifier / constant)."""
    out = []
    for c in profile["columns"]:
        if c["unique_ratio"] > ID_RATIO and c["kind"] in ("categorical", "numeric"):
            out.append(DropDecision(column=c["name"], reason="identifier", note="unique_ratio>0.95"))
        elif c["top_share_pct"] >= NEAR_CONST:
            out.append(DropDecision(column=c["name"], reason="near_constant", note=">=99.9% one value"))
    return out


def default_strategy(profile: dict) -> Strategy:
    cols = profile["columns"]
    n = profile["dataset"]["n_rows"]
    drops = hard_drops(profile)
    dropped = {d.column for d in drops}
    dates = [c["name"] for c in cols if c["kind"] == "date" and c["name"] not in dropped]
    miss = [c["name"] for c in cols if 1.0 <= c["missing_pct"] < 100 and c["name"] not in dropped][:20]
    sentinels = [Sentinel(column=c["name"], value=c["sentinel"]["value"]) for c in cols if c.get("sentinel")]
    # date pairs: every date vs the date with fewest missing values (the "anchor" event), max 8
    pairs = []
    if len(dates) >= 2:
        anchor = min((c for c in cols if c["name"] in dates), key=lambda c: c["missing_pct"])["name"]
        pairs = [DatePair(start=d, end=anchor) for d in dates if d != anchor][:8]
    models = ["lightgbm"] if n > 2000 else ["lightgbm", "logreg"]
    k = profile["target"]["min_class_count"]
    return Strategy(drop_columns=drops, date_features="parts_and_deltas" if dates else "none", date_pairs=pairs,
                    missing_indicators=miss, sentinel_values=sentinels, candidate_models=models,
                    imbalance="class_weight_balanced", tuning_trials=20 if n < 200_000 else 10,
                    threshold_tuning=True, cv=CVPlan(n_splits=5 if k >= 5 else 3),
                    rationale="deterministic default policy", confidence=0.5)


def default_review(m: dict, iteration: int) -> Review:
    """Rule-based reviewer used when the LLM is unavailable."""
    if iteration >= 1:
        return Review(verdict="accept", rationale="max refinement iterations reached")
    gap = m["train_macro_f1"] - m["cv_macro_f1"]
    worst = min(m["per_class"], key=lambda r: r["f1"]) if m.get("per_class") else None
    if gap > 0.10:
        return Review(verdict="refine", actions=[Regularize(action="increase_regularization", strength="mild")],
                      suspected_issues=["overfitting"], rationale=f"train-cv gap {gap:.3f} > 0.10")
    if worst and worst["f1"] < 0.5 and m["runtime_s"] < 0.5 * m["budget_s"]:
        return Review(verdict="refine", actions=[IncreaseTuning(action="increase_tuning_trials", trials=40)],
                      suspected_issues=["minority_class_failure"], rationale="weak minority class, time left")
    return Review(verdict="accept", rationale="no rule triggered")


def default_recovery(stage: str, exc_type: str, message: str, profile_cols: set[str]) -> Recovery:
    if exc_type == "MemoryError":
        return Recovery(action="reduce_rows", row_fraction=0.5, diagnosis="out of memory")
    if exc_type in ("ImportError", "ModuleNotFoundError"):
        return Recovery(action="switch_model", model="hist_gb", diagnosis="library missing")
    col = next((c for c in profile_cols if re.search(rf"\b{re.escape(c)}\b", message)), None)
    if col:
        return Recovery(action="drop_column", column=col, diagnosis=f"error mentions column {col}")
    if stage in ("tuning", "docs"):
        return Recovery(action="skip_optional_stage", diagnosis="optional stage failed")
    if stage == "train":
        return Recovery(action="switch_model", model="hist_gb", diagnosis="fallback to robust sklearn model")
    return Recovery(action="abort", diagnosis="no safe recovery")


def default_card_text(ctx: dict) -> ModelCardText:
    return ModelCardText(
        summary=(f"Multiclass classifier for target '{ctx['target']}' trained with {ctx['model']}. "
                 "Columns were profiled automatically; identifiers and constant columns were removed."),
        data_notes=[f"Dropped: {d}" for d in ctx.get("dropped", [])][:6],
        limitations=["Rare classes have few training examples; their scores are less reliable.",
                     "Trained on a static snapshot; retrain when the data distribution changes."],
        intended_use="Decision support; predictions should be reviewed for rare classes.")
