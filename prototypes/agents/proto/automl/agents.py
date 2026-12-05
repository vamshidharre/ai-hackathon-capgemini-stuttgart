"""LLM agents. Each agent = prompt + schema + semantic validation + 1 retry + deterministic fallback.

Contract for every agent:  run(...) -> (decision: <PydanticModel>, meta: dict)
meta = {"source": "llm" | "llm_retry" | "fallback", "errors": [...], "repairs": [...]}
The pipeline never needs to know whether an LLM was involved.
"""
from __future__ import annotations

import json
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

from .llm import LLMClient
from .policy import default_strategy, default_review, default_recovery, default_card_text, hard_drops
from .schemas import Strategy, Review, Recovery, ModelCardText

T = TypeVar("T", bound=BaseModel)

INSTALLED_MODELS = {"lightgbm", "xgboost", "catboost", "hist_gb", "extra_trees", "random_forest", "logreg"}

# ======================================================================================= prompts
COMMON_RULES = """Rules:
- Answer with ONE JSON object only, no markdown, no prose outside JSON.
- Use only column names that appear in the profile. Never invent columns.
- Choose only values allowed by the schema. Keep lists short; fewer good actions beat many.
- You never see raw rows; base decisions on the statistics, column names and descriptions given."""

STRATEGIST_SYSTEM = f"""You are the Strategist agent of an AutoML system for tabular classification.
Deterministic Python code will execute your plan; your job is judgement on a compact data profile:
1. Which columns must be DROPPED: identifiers (row ids, keys, codes unique per record), target leakage
   (columns that encode the label or are only known AFTER the outcome, e.g. *_result, *_assigned_to,
   resolution/approval dates of the predicted event), constant/redundant columns, mostly-missing columns
   without signal. A column with suspiciously high single_feature_macro_f1 (close to 1.0) is a leakage suspect.
2. Feature engineering switches: which date pairs give meaningful durations (end - start in days),
   which date falls inside a validity window (date_windows: start <= date <= end, e.g. contract periods),
   where missingness itself is informative (add indicator), sentinel values (e.g. 2099-12-31 = open-ended).
3. Model plan: up to 3 candidate model families suited to the data size and types, class imbalance
   handling, number of tuning trials within the time budget, and the CV plan (group_column only if rows
   are clearly grouped and a group-aware split is described).
Optimise macro-F1 on unseen data. Prefer robust defaults: gradient-boosted trees with native categoricals
and class_weight_balanced for imbalanced multiclass data.
{COMMON_RULES}
JSON schema of your answer:
{{SCHEMA}}"""

STRATEGIST_USER = """Dataset profile (compact):
{PROFILE}

Deterministic default plan (you may keep or change it):
{DEFAULT}

Return the final Strategy JSON."""

REVIEWER_SYSTEM = f"""You are the Reviewer agent of an AutoML system. You read cross-validated results of the
current model and decide: "accept" or "refine". If you refine, choose at most 2 actions from the fixed menu
(the schema lists them). Each refinement costs wall-clock time; only refine when a concrete weakness is
visible (train-vs-CV gap > 0.05 => overfitting; minority classes with F1 < 0.6 => imbalance/threshold
actions; CV std > 0.03 => unstable; near-perfect scores (> 0.995) => leakage_suspected and drop the
responsible top feature). Never refine when less than 25% of the time budget is left.
{COMMON_RULES}
JSON schema of your answer:
{{SCHEMA}}"""

REVIEWER_USER = """Iteration: {ITER} (max refinements: 1)
Results:
{RESULTS}

Return the Review JSON."""

DOCTOR_SYSTEM = f"""You are the Error-Doctor agent of an AutoML pipeline. A pipeline stage raised an exception.
Pick ONE recovery action from the fixed menu that most likely makes the run succeed with minimal quality
loss. Prefer: drop_column if the error names a problematic column; reduce_rows for memory/time errors;
switch_model for library/model-specific errors; skip_optional_stage only for optional stages
(tuning, docs); abort only if nothing else is safe.
{COMMON_RULES}
JSON schema of your answer:
{{SCHEMA}}"""

DOCTOR_USER = """Stage: {STAGE}
Exception type: {ETYPE}
Last traceback lines:
{TB}
Known columns: {COLS}
Recoveries already tried in this stage: {TRIED}
Return the Recovery JSON."""

DOC_SYSTEM = f"""You write the narrative part of a model card for business readers (plain English, short
sentences). Do NOT write any numbers or metric values - the template inserts all numbers from metrics.json.
{COMMON_RULES}
JSON schema of your answer:
{{SCHEMA}}"""

DOC_USER = """Facts about the trained model (JSON):
{FACTS}
Return the ModelCardText JSON."""


def _schema(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), separators=(",", ":"))


# ======================================================================================= profile rendering
def render_profile(profile: dict, descriptions: dict[str, str] | None = None) -> str:
    """Compact pipe-table rendering (~45% fewer tokens than the raw JSON)."""
    d, t = profile["dataset"], profile["target"]
    lines = [f"rows={d['n_rows']} features={d['n_features']} duplicate_feature_rows={d['duplicate_feature_rows']}",
             f"target={t['name']} task={t['task']} n_classes={t['n_classes']} imbalance_ratio={t['imbalance_ratio']} "
             f"min_class_count={t['min_class_count']}",
             "class_counts=" + ",".join(f"{k}:{v}" for k, v in t["class_counts"].items()),
             f"time_budget_s={profile['budget']['time_budget_s']} cpus={profile['budget']['n_cpus']}",
             "columns: name|kind|missing%|n_unique|top_share%|single_feature_macro_f1|flags|extra"]
    for c in profile["columns"]:
        extra = []
        if "top_values" in c: extra.append("values=" + "/".join(c["top_values"]))
        if "example_values" in c: extra.append("e.g.=" + "/".join(c["example_values"]))
        if "min_med_max" in c: extra.append("min/med/max=" + "/".join(str(x) for x in c["min_med_max"]))
        if "range" in c: extra.append("range=" + "..".join(c["range"]))
        if "sentinel" in c: extra.append(f"sentinel={c['sentinel']['value']}({c['sentinel']['share_pct']}%)")
        if descriptions and c["name"] in descriptions: extra.append("desc=" + descriptions[c["name"]][:90])
        lines.append("|".join([c["name"], c["kind"], str(c["missing_pct"]), str(c["n_unique"]),
                               str(c["top_share_pct"]), str(c["single_feature_macro_f1"]),
                               ",".join(c.get("flags", [])), ";".join(extra)]))
    if profile.get("redundant_groups"):
        lines.append("redundant_groups(spearman>=0.99): " + " ; ".join("=".join(g) for g in profile["redundant_groups"]))
    return "\n".join(lines)


# ======================================================================================= generic loop
def _ask(llm: LLMClient, agent: str, system: str, user: str, schema: type[T],
         semantic_check: Callable[[T], list[str]]) -> tuple[T | None, dict]:
    """1st call -> parse -> schema -> semantic check. On failure: exactly 1 retry with the error text."""
    meta = {"source": "fallback", "errors": [], "repairs": []}
    prompt = user
    for attempt in (1, 2):
        res = llm.complete_json(agent, system, prompt, attempt=attempt)
        if not res.ok:
            meta["errors"].append(res.error)
            if res.error in ("llm_disabled", "llm_budget_exhausted") or not res.text:
                return None, meta      # transport / config problems: retrying would not help
            err = res.error
        else:
            try:
                obj = schema.model_validate(res.data)
                problems = semantic_check(obj)
                if not problems:
                    meta["source"] = "llm" if attempt == 1 else "llm_retry"
                    return obj, meta
                err = "semantic validation failed: " + "; ".join(problems)
            except ValidationError as e:
                err = "schema validation failed: " + "; ".join(
                    f"{'.'.join(map(str, x['loc']))}: {x['msg']} (got {str(x.get('input'))[:60]!r})" for x in e.errors()[:8])
            meta["errors"].append(err)
        prompt = (user + "\n\nYour previous answer was rejected:\n" + err[:1500] +
                  "\nReturn a corrected JSON object that satisfies the schema and rules.")
    return None, meta


# ======================================================================================= Strategist
def strategist_check(profile: dict) -> Callable[[Strategy], list[str]]:
    cols = {c["name"]: c for c in profile["columns"]}
    target = profile["target"]["name"]

    def check(s: Strategy) -> list[str]:
        p = []
        names = ([d.column for d in s.drop_columns] + s.missing_indicators +
                 [x for dp in s.date_pairs for x in (dp.start, dp.end)] + [sv.column for sv in s.sentinel_values] +
                 [x for w in s.date_windows for x in (w.date, w.start, w.end)])
        unknown = sorted({n for n in names if n not in cols})
        if unknown: p.append(f"unknown columns {unknown}")
        if target in names: p.append("target column must not be used in decisions")
        for dp in list(s.date_pairs) + list(s.date_windows):
            for x in {dp.start, dp.end, getattr(dp, "date", dp.end)}:
                if x in cols and cols[x]["kind"] != "date": p.append(f"{x} is not a date column")
        if len({d.column for d in s.drop_columns}) > 0.6 * len(cols):
            p.append("dropping more than 60% of columns is not allowed")
        g = s.cv.group_column
        if g and (g not in cols or cols[g]["unique_ratio"] > 0.5):
            p.append(f"group_column {g} must be an existing low-cardinality column")
        bad_models = [m for m in s.candidate_models if m not in INSTALLED_MODELS]
        if bad_models: p.append(f"models not installed {bad_models}")
        return p
    return check


def merge_with_guardrails(llm_s: Strategy, profile: dict) -> tuple[Strategy, list[str]]:
    """Hard drops (ids/constants) are always enforced; the LLM can only ADD drops."""
    repairs = []
    have = {d.column for d in llm_s.drop_columns}
    for d in hard_drops(profile):
        if d.column not in have:
            llm_s.drop_columns.append(d)
            repairs.append(f"enforced hard drop {d.column} ({d.reason})")
    budget = profile["budget"]["time_budget_s"]
    max_trials = 60 if budget >= 1200 else 30 if budget >= 600 else 10
    if llm_s.tuning_trials > max_trials:
        repairs.append(f"tuning_trials {llm_s.tuning_trials}->{max_trials} (time budget)")
        llm_s.tuning_trials = max_trials
    return llm_s, repairs


def run_strategist(llm: LLMClient, profile: dict, descriptions: dict[str, str] | None = None):
    default = default_strategy(profile)
    system = STRATEGIST_SYSTEM.replace("{SCHEMA}", _schema(Strategy))
    user = STRATEGIST_USER.format(PROFILE=render_profile(profile, descriptions),
                                  DEFAULT=default.model_dump_json(exclude={"rationale", "confidence"}))
    s, meta = _ask(llm, "strategist", system, user, Strategy, strategist_check(profile))
    if s is None:
        return default, meta
    s, repairs = merge_with_guardrails(s, profile)
    meta["repairs"] += repairs
    return s, meta


# ======================================================================================= Reviewer
def reviewer_check(feature_names: set[str]) -> Callable[[Review], list[str]]:
    def check(r: Review) -> list[str]:
        p = []
        for a in r.actions:
            cols = getattr(a, "columns", None) or []
            bad = [c for c in cols if c not in feature_names]
            if bad: p.append(f"unknown columns in {a.action}: {bad}")
        return p
    return check


def run_reviewer(llm: LLMClient, results: dict, iteration: int):
    """results: see spec 'reviewer input contract'."""
    if iteration >= 1 or results["runtime_s"] > 0.75 * results["budget_s"]:
        return default_review(results, iteration), {"source": "rule", "errors": [], "repairs": []}
    system = REVIEWER_SYSTEM.replace("{SCHEMA}", _schema(Review))
    user = REVIEWER_USER.format(ITER=iteration, RESULTS=json.dumps(results, separators=(",", ":")))
    r, meta = _ask(llm, "reviewer", system, user, Review, reviewer_check(set(results["feature_names"])))
    return (r or default_review(results, iteration)), meta


# ======================================================================================= Error doctor
def run_error_doctor(llm: LLMClient, stage: str, exc: BaseException, tb_tail: str, columns: set[str],
                     tried: list[str]):
    fallback = default_recovery(stage, type(exc).__name__, f"{exc}\n{tb_tail}", columns)
    system = DOCTOR_SYSTEM.replace("{SCHEMA}", _schema(Recovery))
    user = DOCTOR_USER.format(STAGE=stage, ETYPE=type(exc).__name__, TB=tb_tail[-1500:],
                              COLS=",".join(sorted(columns))[:1500], TRIED=tried or "none")

    def check(r: Recovery) -> list[str]:
        p = []
        if r.action == "drop_column" and r.column not in columns: p.append("drop_column needs a known column")
        if r.action == "switch_model" and not r.model: p.append("switch_model needs model")
        if r.action == "disable_feature_block" and not r.feature_block: p.append("feature_block required")
        if r.action == "skip_optional_stage" and stage not in ("tuning", "docs"): p.append("stage is not optional")
        if r.action in tried: p.append(f"{r.action} was already tried")
        return p
    r, meta = _ask(llm, "error_doctor", system, user, Recovery, check)
    return (r or fallback), meta


# ======================================================================================= Doc writer
def run_doc_writer(llm: LLMClient, facts: dict):
    system = DOC_SYSTEM.replace("{SCHEMA}", _schema(ModelCardText))
    user = DOC_USER.format(FACTS=json.dumps(facts, separators=(",", ":")))
    t, meta = _ask(llm, "doc_writer", system, user, ModelCardText, lambda _: [])
    return (t or default_card_text(facts)), meta
