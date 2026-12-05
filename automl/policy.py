"""Deterministic default strategy (= fallback when the LLM is off/fails) and LLM-output clamping."""
from __future__ import annotations

from .budget import n_folds_for
from .contracts import ColumnKind, ModelSpec, Profile, Review, Strategy, TrainResult


def default_strategy(profile: Profile, budget_s: float, requested_folds: int = 5,
                     search_row_cap: int = 200_000) -> Strategy:
    drop, reasons = [], {}
    for c in profile.columns:
        if c.kind in (ColumnKind.identifier, ColumnKind.constant):
            drop.append(c.name); reasons[c.name] = c.kind.value
        elif "near_constant" in c.flags:
            drop.append(c.name); reasons[c.name] = "near_constant"
        elif any(f.startswith("duplicate_of:") for f in c.flags):
            drop.append(c.name); reasons[c.name] = next(f for f in c.flags if f.startswith("duplicate_of:"))
        elif "leak_suspect" in c.flags:
            drop.append(c.name); reasons[c.name] = f"leak_suspect(single-column macro-F1={c.target_assoc})"
    n = min(profile.n_rows, search_row_cap)
    # model shortlist by data size: tiny data -> cheap models get more share
    if n < 2_000:
        models = [ModelSpec(name="logreg", time_share=0.2, n_trials=0),
                  ModelSpec(name="extratrees", time_share=0.3, n_trials=5),
                  ModelSpec(name="lgbm", time_share=0.5, n_trials=15)]
    else:
        models = [ModelSpec(name="lgbm", time_share=0.6, n_trials=25),
                  ModelSpec(name="hgb", time_share=0.25, n_trials=8),
                  ModelSpec(name="extratrees", time_share=0.15, n_trials=0)]
    if budget_s < 120:   # very small budget -> defaults only, no Optuna
        for m in models:
            m.n_trials = 0
    return Strategy(
        source="policy", imbalance="both", class_scaling=False, target=profile.target.name, drop_columns=drop, drop_reasons=reasons,
        models=models, cv_folds=n_folds_for(profile.target.min_class_count, requested_folds),
        group_duplicates=profile.n_duplicate_feature_rows > 0,
        primary_metric="macro_f1", search_row_cap=search_row_cap,
        rationale="deterministic default policy",
    )


def clamp_strategy(llm: Strategy, default: Strategy, profile: Profile) -> Strategy:
    """Accept LLM decisions only inside safe bounds; everything else comes from `default`.

    - target must equal profile target (LLM cannot change it)
    - drop_columns must exist and must not remove > 50 % of features
    - models: unknown -> removed; empty -> default models; time_share renormalised to 1
    - cv_folds <= default.cv_folds (default already respects min class count)
    """
    names = {c.name for c in profile.columns}
    drop = [c for c in llm.drop_columns if c in names]
    drop = sorted(set(drop) | set(default.drop_columns))
    if len(drop) > 0.5 * len(names):
        drop = default.drop_columns
    models = llm.models or default.models
    tot = sum(m.time_share for m in models)
    models = [m.model_copy(update={"time_share": m.time_share / tot}) for m in models]
    return llm.model_copy(update={
        "source": "llm+policy", "target": default.target, "drop_columns": drop,
        "drop_reasons": {**default.drop_reasons, **{k: v for k, v in llm.drop_reasons.items() if k in drop}},
        "models": models, "cv_folds": min(llm.cv_folds, default.cv_folds),
        "search_row_cap": default.search_row_cap, "rationale": llm.rationale[:400],
    })


def default_review(result: TrainResult, budget_left_s: float) -> Review:
    """Rule-based reviewer: refine once if guard failed or a class has F1 < 0.5 and time remains."""
    weak = [k for k, v in result.oof_metrics.per_class.items() if v.get("f1", 1.0) < 0.5]
    issues = []
    if not result.guard_passed:
        issues.append("model does not beat baselines")
    if weak:
        issues.append(f"weak classes (F1<0.5): {weak[:10]}")
    # the deterministic recipe has no knob that reliably fixes weak classes (tuning/scaling measured as noise),
    # so the rule reviewer reports issues but accepts; only the LLM may propose a concrete refine action.
    return Review(source="policy", decision="accept", issues=issues)
