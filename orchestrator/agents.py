"""Four-agent orchestration logic (Profiler, Modeler, Evaluator, Packager) with deterministic Python fallbacks."""

from __future__ import annotations

import re
from copy import deepcopy
from datetime import date

from orchestrator.config import (
    DEFAULT_MODEL,
    DEMO_PARAMS,
    HGB_PARAMS,
    LIGHTGBM_PARAMS,
    LOGREG_PARAMS,
    MIN_GATE_SUPPORT,
    MODEL_FAMILIES,
)
from orchestrator.schemas import ACTIONS, EVALUATOR, MODELER, PACKAGER, PROFILER
from orchestrator.tools.profile_table import infer_target_column

PRIMARY_TRANSFORMS = {"drop", "keep", "categorical", "date_to_days", "free_text"}
DERIVED_ARITY = {
    "missing_indicator": 1,
    "date_diff": 2,
    "date_in_window": 3,
    "sentinel_flag": 2,
    "equals": 2,
    "ratio": 2,
    "concat_pair": 2,
}
OPAQUE_HEADER_RE = re.compile(r"^(?:col|feat|feature|f|v|x|var)_?\d+$", re.IGNORECASE)


def is_iso_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _mostly_opaque_headers(columns: dict) -> bool:
    if not columns:
        return False
    opaque = sum(1 for name in columns if OPAQUE_HEADER_RE.match(str(name)))
    return (opaque / len(columns)) >= 0.80


def fallback_profile(profile: dict, *, include_auto_derived: bool = True) -> dict:
    """Deterministic Python Profiler: infers types, masks sentinels, synthesizes safe date/missing features, and quarantines clear leaks."""
    columns = {}
    identifier = None
    leakage_signals = profile.get("leakage_signals", {})
    excluded_leakage: dict[str, str] = {}
    suspected_leakage: list[dict] = []

    for column, stats in profile["columns"].items():
        if stats["unique_per_row"]:
            identifier = identifier or column
            action, reason = "drop", "Unique, nonmissing value on every training row"
        elif column in leakage_signals:
            excluded_leakage[column] = leakage_signals[column]
            suspected_leakage.append({"column": column, "reason": leakage_signals[column], "exclude": True})
            action, reason = "drop", leakage_signals[column]
        elif not stats["cardinality"]:
            action, reason = "drop", "All values are missing"
        elif stats["near_constant"]:
            action, reason = "drop", "One value covers at least 99.99% of rows"
        elif stats["is_date"]:
            action, reason = "date_to_days", "At least 95% of observed values are ISO dates"
        elif stats.get("is_free_text"):
            action, reason = "free_text", "Multi-word text encoded via TF-IDF + SVD inside folds"
        elif stats["textual"] or stats.get("is_integer_code"):
            action = "categorical"
            reason = (
                "Integer-coded nominal identifier treated as categorical"
                if stats.get("is_integer_code")
                else "Nonnumeric values use fitted category levels"
            )
        else:
            action, reason = "keep", "Numeric input"
        columns[column] = {"transform": action, "textual": stats["textual"], "reason": reason}

    derived: dict[str, dict] = {}
    if include_auto_derived:
        # Generic date differences against primary lowest-missingness anchor date (capped at 8)
        kept_dates = [
            col for col, spec in columns.items()
            if spec["transform"] == "date_to_days" and col not in excluded_leakage
        ]
        if len(kept_dates) >= 2:
            anchor = min(kept_dates, key=lambda c: (profile["columns"][c]["missing_percent"], c))
            for other in kept_dates:
                if other != anchor and len(derived) < 8:
                    idx = len(derived) + 1
                    derived[f"derived_{idx}_date_diff"] = {
                        "transform": "date_diff",
                        "arguments": [anchor, other],
                        "sources": [anchor, other],
                        "reason": f"Elapsed days between {anchor} and {other}",
                    }
        # Generic informative missingness indicators for columns with 0.5% - 99.8% missing
        for col, stats in profile["columns"].items():
            if (
                columns[col]["transform"] != "drop"
                and 0.5 <= stats["missing_percent"] <= 99.8
                and len(derived) < 16
            ):
                idx = len(derived) + 1
                derived[f"derived_{idx}_missing_indicator"] = {
                    "transform": "missing_indicator",
                    "arguments": [col],
                    "sources": [col],
                    "reason": f"Missingness indicator ({stats['missing_percent']:.1f}% missing)",
                }

    # Safety net if every feature column was dropped
    if columns and all(spec["transform"] == "drop" for spec in columns.values()) and not derived:
        for col, stats in profile["columns"].items():
            if col != identifier and col not in excluded_leakage and stats["cardinality"] > 0:
                columns[col] = {
                    "transform": "categorical" if stats["textual"] else "keep",
                    "textual": stats["textual"],
                    "reason": "Retained fallback feature to prevent empty feature matrix",
                }
                break

    plan = {
        "agent": "fallback",
        "target": profile["target"],
        "id_column": identifier,
        "columns": columns,
    }
    if derived:
        plan["derived"] = derived
    if suspected_leakage:
        plan["suspected_leakage"] = suspected_leakage
    if excluded_leakage:
        plan["excluded_leakage"] = excluded_leakage
    return plan


def profiler_agent(profile: dict, ask=None, dictionary: str = "", test_table=None) -> dict:
    inferred_target = profile["target"] or infer_target_column_from_profile(profile)
    base_profile = {**profile, "target": inferred_target}
    if ask is None or (_mostly_opaque_headers(profile["columns"]) and not dictionary.strip()):
        return fallback_profile(base_profile)

    compact = {
        name: {
            key: stats[key]
            for key in (
                "dtype",
                "missing_percent",
                "cardinality",
                "near_constant",
                "unique_per_row",
                "is_date",
                "far_future_dates",
            )
        }
        for name, stats in profile["columns"].items()
    }
    for stats in compact.values():
        stats["missing_percent"] = round(stats["missing_percent"], 3)
    fields = list(next(iter(compact.values()), {}))
    reply = ask(
        "profiler",
        {
            "rows": profile["rows"],
            "target": profile["target"],
            "column_stat_fields": fields,
            "columns": {name: list(stats.values()) for name, stats in compact.items()},
            "leakage_candidates": list(profile.get("leakage_signals", {}).keys()),
            "data_dictionary": dictionary,
        },
        PROFILER,
    )
    if reply is None:
        return fallback_profile(base_profile)

    target = profile["target"] or reply["target"] or inferred_target
    if target is None or (profile["target"] is None and target not in compact):
        return {**fallback_profile(base_profile), "rejected": ["Target suggestion omitted or unknown"]}

    columns = {name: stats for name, stats in profile["columns"].items() if name != target}
    plan = fallback_profile({**profile, "target": target, "columns": columns})
    plan.update(
        agent="llm",
        derived=dict(plan.get("derived", {})),
        suspected_leakage=list(plan.get("suspected_leakage", [])),
        rejected=[],
    )
    if reply["target"] is not None and reply["target"] != target:
        plan["rejected"].append("Ignored a suggestion to replace the explicit target")

    derived_items = []
    for item in reply["transforms"]:
        action, args = item["transform"], item["arguments"]
        if action in DERIVED_ARITY:
            derived_items.append(item)
            continue
        if action not in PRIMARY_TRANSFORMS or len(args) != 1:
            plan["rejected"].append("Skipped a transform with an unknown operation or invalid argument count")
        elif args[0] == target:
            plan["rejected"].append(f"Skipped {action} on the target")
        elif args[0] not in columns:
            plan["rejected"].append("Skipped a transform on an unknown column")
        elif not item["reason"].strip():
            plan["rejected"].append(f"Skipped {action} on {args[0]} because its reason was empty")
        elif args[0] == plan["id_column"] and action != "drop":
            plan["rejected"].append(f"Skipped {action} on the row identifier")
        elif action == "date_to_days" and not columns[args[0]]["is_date"]:
            plan["rejected"].append(f"Skipped date_to_days on non-date column {args[0]}")
        else:
            plan["columns"][args[0]] = {
                "transform": action,
                "textual": columns[args[0]]["textual"],
                "reason": item["reason"],
            }

    for item in derived_items:
        action, args = item["transform"], item["arguments"]
        sources = args
        if action == "sentinel_flag" or (action == "date_in_window" and len(args) == 3 and all(map(is_iso_date, args[1:]))):
            sources = args[:1]
        date_sources = sources if action in {"date_diff", "date_in_window", "sentinel_flag"} else ()
        numeric_sources = sources if action == "ratio" else ()
        if (
            len(args) != DERIVED_ARITY[action]
            or any(name not in columns or name == plan["id_column"] for name in sources)
            or any(not columns[name]["is_date"] for name in date_sources)
            or any(columns[name]["textual"] for name in numeric_sources)
            or (action == "sentinel_flag" and not is_iso_date(args[1]))
            or (action == "date_in_window" and len(sources) == 1 and args[1] > args[2])
            or not item["reason"].strip()
            or len(plan["derived"]) >= 20
        ):
            plan["rejected"].append(f"Skipped {action} with invalid arguments, blank reason, or exhausted feature limit")
            continue
        number = len(plan["derived"]) + 1
        name = f"derived_{number}_{action}"
        while name in columns or name in plan["derived"]:
            name += "_"
        plan["derived"][name] = {**item, "sources": list(sources)}

    seen_leaks = {item["column"] for item in plan["suspected_leakage"]}
    for item in reply["suspected_leakage"]:
        if item["column"] in columns and item["reason"].strip():
            if item["column"] not in seen_leaks:
                plan["suspected_leakage"].append(item)
                seen_leaks.add(item["column"])
        else:
            plan["rejected"].append("Skipped leakage suggestion with unknown column or blank reason")

    excluded = dict(plan.get("excluded_leakage", {}))
    for item in plan["suspected_leakage"]:
        if item.get("exclude") or plan["columns"][item["column"]]["transform"] == "drop":
            excluded[item["column"]] = item["reason"]
    if excluded:
        exclude_leakage(plan, excluded)

    if all(spec["transform"] == "drop" for spec in plan["columns"].values()) and not plan["derived"]:
        fallback = fallback_profile({**profile, "target": target, "columns": columns})
        return {
            **exclude_leakage(fallback, excluded),
            "rejected": [*plan["rejected"], "Plan removed every usable feature"],
        }
    return plan


def infer_target_column_from_profile(profile: dict) -> str | None:
    cols = list(profile.get("columns", {}).keys())
    lower_map = {str(c).lower(): c for c in cols}
    for hint in ("target", "label", "class", "outcome", "y", "contact"):
        if hint in lower_map:
            return lower_map[hint]
    return cols[-1] if cols else None


def exclude_leakage(plan: dict, excluded: dict) -> dict:
    plan["excluded_leakage"] = excluded
    for column, reason in excluded.items():
        if column in plan["columns"]:
            textual = plan["columns"][column].get("textual", False)
            plan["columns"][column] = {"transform": "drop", "textual": textual, "reason": reason}
    if "derived" in plan:
        plan["derived"] = {
            name: item
            for name, item in plan["derived"].items()
            if not set(excluded).intersection(item["sources"])
        }
    return plan


def model_spec(
    mode: str,
    family: str = DEFAULT_MODEL,
    imbalance: str = "balanced",
    *,
    tune: bool = False,
    threshold_tuning: bool = False,
    agent: str = "fallback",
    reason: str | None = None,
) -> dict:
    weight = "balanced" if imbalance == "balanced" else None
    if family == "lgbm":
        params = {**LIGHTGBM_PARAMS, "class_weight": weight}
        if mode == "demo":
            params.update(DEMO_PARAMS)
    elif family == "hgb":
        params = {**HGB_PARAMS, "class_weight": weight}
    elif family == "blend":
        lgbm_p = {**LIGHTGBM_PARAMS, "class_weight": weight}
        hgb_p = {**HGB_PARAMS, "class_weight": weight}
        if mode == "demo":
            lgbm_p.update(DEMO_PARAMS)
            hgb_p = {**hgb_p, "max_iter": 120}
        params = {"class_weight": weight}
        return {
            "agent": agent,
            "family": MODEL_FAMILIES["blend"],
            "params": params,
            "lgbm_params": lgbm_p,
            "hgb_params": hgb_p,
            "imbalance": imbalance,
            "tune": bool(tune),
            "threshold_tuning": bool(threshold_tuning),
            "reason": reason or "Soft-voting probability ensemble of class-weighted LightGBM and HistGradientBoosting",
        }
    elif family == "logreg":
        params = {**LOGREG_PARAMS, "class_weight": weight}
    else:
        params = {"class_weight": weight, "max_depth": 20, "random_state": 42}

    return {
        "agent": agent,
        "family": MODEL_FAMILIES[family],
        "params": params,
        "imbalance": imbalance,
        "tune": bool(tune),
        "threshold_tuning": bool(threshold_tuning),
        "reason": reason or f"{family} selected by deterministic grouped-CV policy for Macro-F1",
    }


def modeler_agent(request: dict, ask=None) -> dict:
    mode = request["mode"]
    rows = request.get("rows", 0)
    classes = request.get("classes", 2)
    skew = request.get("imbalance_ratio", 1.0)
    det_family = "lgbm" if (mode == "demo" and rows > 5000) else DEFAULT_MODEL
    det_imbalance = "sqrt_balanced" if skew >= 2000.0 and classes > 2 else "balanced"
    det_thresh = bool(classes == 2 and skew >= 3.0)

    reply = ask("modeler", {**request, "default_family": det_family}, MODELER) if ask else None
    if reply and reply["reason"].strip():
        return model_spec(
            mode,
            reply["family"],
            reply["imbalance"],
            tune=reply["tune"] and mode == "full",
            threshold_tuning=reply["threshold_tuning"],
            agent="llm",
            reason=reply["reason"],
        )
    return model_spec(
        mode,
        det_family,
        det_imbalance,
        tune=False,
        threshold_tuning=det_thresh,
        agent="fallback",
    )


def metrics_summary(metrics: dict) -> dict:
    models = metrics["models"]
    candidate = metrics.get("candidate", "lightgbm")
    cand_stats = models[candidate]
    sorted_classes = sorted(cand_stats["per_class"].keys())
    alias_map = {label: f"class_{idx}" for idx, label in enumerate(sorted_classes, 1)}
    weakest = sorted(cand_stats["per_class"].items(), key=lambda entry: (entry[1]["f1"], entry[0]))[:5]
    confusions = [
        {
            "actual": alias_map.get(c["actual"], "class_x"),
            "predicted": alias_map.get(c["predicted"], "class_y"),
            "count": c["count"],
        }
        for c in cand_stats.get("top_confusions", [])[:5]
    ]
    return {
        "candidate": candidate,
        "imbalance": metrics.get("candidate_imbalance", "balanced"),
        "models": {
            name: {
                "macro_f1": {key: round(value, 4) for key, value in stats["macro_f1"].items()},
                "pooled_macro_f1": round(stats.get("pooled_oof", {}).get("macro_f1", stats["macro_f1"]["mean"]), 4),
                "balanced_accuracy": round(stats["balanced_accuracy"]["mean"], 4),
                "macro_fpr": round(stats["macro_fpr"]["mean"], 4),
                "fold_macro_f1": [round(fold["macro_f1"], 4) for fold in stats["folds"]],
            }
            for name, stats in models.items()
        },
        "weakest": [
            {
                "class": alias_map[label],
                "f1": round(stats["f1"], 4),
                "precision": stats.get("precision", 0.0),
                "recall": stats.get("recall", 0.0),
                "support": stats["support"],
            }
            for label, stats in weakest
        ],
        "top_confusions": confusions,
    }


def evaluator_agent(
    metrics: dict,
    ask=None,
    plan: dict | None = None,
    round_number: int = 0,
    forced_demo: bool = False,
) -> dict:
    candidate = metrics.get("candidate", "lightgbm")
    model = metrics["models"][candidate]
    baseline = metrics["models"]["decision_tree"]
    dummy_score = metrics["models"].get("dummy", {}).get("macro_f1", {}).get("mean", 0.0)
    model_score = model["macro_f1"]["mean"]
    baseline_score = baseline["macro_f1"]["mean"]
    beats_tree = (
        model_score > baseline_score
        or (baseline_score >= 0.9999 and model_score >= baseline_score - 1e-6)
    ) and model_score > dummy_score
    comparison = ">" if model_score > baseline_score else ("==" if beats_tree else "<=")
    reasons = [
        f"Macro-F1 {model_score:.4f} {comparison} DecisionTree {baseline_score:.4f} on the same "
        f"folds (margin {model_score - baseline_score:+.4f}, "
        f"model fold std {model['macro_f1']['std']:.4f}, "
        f"Macro-FPR {model['macro_fpr']['mean']:.4f})."
    ]
    failed_classes = [
        label
        for label, stats in model["per_class"].items()
        if stats["train_support"] >= MIN_GATE_SUPPORT and stats["f1"] == 0
    ]
    if failed_classes:
        reasons.append(
            f"Zero F1 rule failed for classes with at least {MIN_GATE_SUPPORT} "
            f"training rows: {', '.join(sorted(failed_classes))}."
        )
    else:
        reasons.append(f"No class with at least {MIN_GATE_SUPPORT} training rows has F1 = 0.")

    weakest = sorted(model["per_class"].items(), key=lambda item: (item[1]["f1"], item[0]))[:3]
    weakest_summary = ", ".join(
        f"{label} (F1 {stats['f1']:.4f}, OOF support {stats['support']})"
        for label, stats in weakest
    )
    reasons.append(f"Weakest classes by OOF F1: {weakest_summary}.")

    passed = beats_tree and not failed_classes
    weighted = metrics.get("candidate_imbalance", "balanced") in {"balanced", "sqrt_balanced"}
    fallback_action = "accept" if passed else ("fall_back_to" if weighted else "switch_class_weights")
    fallback = {
        "agent": "fallback",
        "action": fallback_action,
        "family": "decision_tree" if fallback_action == "fall_back_to" else None,
        "gate_passed": passed,
        "columns": [],
        "reasons": reasons.copy(),
    }
    if not passed:
        detail = "the best eligible measured baseline" if weighted else "a retry with balanced class weights"
        fallback["reasons"].append(f"Gate rejected the candidate and selected {detail}.")

    payload = {
        **metrics_summary(metrics),
        "gate_passed": passed,
        "round": round_number,
        "eligible_columns": [
            name for name, spec in (plan or {}).get("columns", {}).items() if spec["transform"] != "drop"
        ],
    }
    schema = EVALUATOR
    if forced_demo and not round_number and not passed:
        payload["refinement_scope"] = (
            "Controlled unweighted LightGBM demo. Diagnose minority-class collapse from the measured scores; "
            "refinement switches on balanced class weights on the same grouped fold."
        )
        schema = {
            **EVALUATOR,
            "properties": {
                **EVALUATOR["properties"],
                "action": {"type": "string", "enum": ["switch_class_weights"]},
            },
        }

    reply = ask("evaluator", payload, schema) if ask else None
    if not reply or not reply["diagnosis"].strip() or not any(reason.strip() for reason in reply["reasons"]):
        return fallback

    action = reply["action"]
    family = reply["family"] if reply["family"] in MODEL_FAMILIES else None
    if action == "accept" and not passed:
        return {
            **fallback,
            "agent": "llm",
            "suggested_action": action,
            "reasons": [*fallback["reasons"], "Python overrode the LLM's accept recommendation.", reply["diagnosis"]],
        }
    if action == "fall_back_to" and family is None:
        return {**fallback, "reasons": [*fallback["reasons"], "Ignored fallback suggestion without a model family."]}

    columns = [
        column
        for column in dict.fromkeys(reply["columns"])
        if (plan or {}).get("columns", {}).get(column, {}).get("transform") in {"keep", "date_to_days", "categorical", "free_text"}
    ]
    reasons.extend([reply["diagnosis"], *(reason for reason in reply["reasons"] if reason.strip())])
    if action in {"drop_columns", "treat_as_categorical"}:
        if len(columns) != len(reply["columns"]):
            reasons.append("Ignored ineligible or duplicate columns in the evaluator recommendation.")
        if not columns:
            return {**fallback, "reasons": [*fallback["reasons"], *reasons[-2:]]}
    return {
        "agent": "llm",
        "action": action,
        "family": family,
        "gate_passed": passed,
        "columns": columns,
        "reasons": reasons,
        "diagnosis": reply["diagnosis"],
    }


def refine_candidate(plan: dict, spec: dict, decision: dict, mode: str) -> tuple[dict, dict]:
    action = decision["action"]
    new_plan, new_spec = deepcopy(plan), deepcopy(spec)
    if action == "switch_class_weights":
        imbalance = "balanced" if spec.get("imbalance") == "none" else "sqrt_balanced"
        family_code = next((k for k, v in MODEL_FAMILIES.items() if v == spec["family"]), DEFAULT_MODEL)
        new_spec = model_spec(
            mode,
            family_code,
            imbalance,
            tune=spec.get("tune", False),
            threshold_tuning=True,
            agent=spec.get("agent", "fallback"),
            reason="Evaluator switched on class weighting and threshold calibration after minority collapse",
        )
    elif action == "tune_thresholds":
        new_spec["threshold_tuning"] = True
        new_spec["reason"] = "Evaluator triggered LOFO temperature calibration and class-multiplier tuning"
    elif action == "fall_back_to" and decision["family"] in MODEL_FAMILIES:
        new_spec = model_spec(mode, decision["family"], agent=spec.get("agent", "fallback"))
    elif action == "increase_regularization":
        if spec["family"] == "lightgbm":
            new_spec["params"]["reg_lambda"] = new_spec["params"].get("reg_lambda", 0.0) + 1.0
        elif spec["family"] == "hist_gradient_boosting":
            new_spec["params"]["l2_regularization"] = new_spec["params"].get("l2_regularization", 0.0) + 1.0
        elif spec["family"] == "blend":
            lgbm_p = dict(new_spec.get("lgbm_params") or LIGHTGBM_PARAMS)
            hgb_p = dict(new_spec.get("hgb_params") or HGB_PARAMS)
            lgbm_p["reg_lambda"] = lgbm_p.get("reg_lambda", 0.0) + 1.0
            hgb_p["l2_regularization"] = hgb_p.get("l2_regularization", 0.0) + 1.0
            new_spec["lgbm_params"] = lgbm_p
            new_spec["hgb_params"] = hgb_p
        elif spec["family"] == "logistic_regression":
            new_spec["params"]["C"] = max(0.05, new_spec["params"].get("C", 1.0) * 0.5)
        elif spec["family"] == "candidate_tree":
            new_spec["params"]["min_samples_leaf"] = new_spec["params"].get("min_samples_leaf", 1) + 4
    elif action in {"drop_columns", "treat_as_categorical"}:
        transform = "drop" if action == "drop_columns" else "categorical"
        changed = set(decision["columns"])
        for column in changed:
            textual = new_plan["columns"][column].get("textual", False)
            new_plan["columns"][column] = {
                "transform": transform,
                "textual": textual,
                "reason": "Grouped-CV evaluator refinement",
            }
        if transform == "drop":
            new_plan["derived"] = {
                name: item
                for name, item in new_plan.get("derived", {}).items()
                if not changed.intersection(item["sources"])
            }
            if not new_plan["derived"] and all(item["transform"] == "drop" for item in new_plan["columns"].values()):
                return plan, spec
    return new_plan, new_spec


def _prose_has_hallucinated_decimals(prose: dict, allowed_payload: dict) -> bool:
    """Reject Packager prose that invents decimal metrics (e.g. 0.9912) absent from the verified payload."""
    allowed_text = str(allowed_payload)
    for section_text in prose.values():
        for match in re.findall(r"\b0\.\d{2,4}\b", section_text):
            if match not in allowed_text and match.rstrip("0") not in allowed_text:
                return True
    return False


def packager_agent(request: dict, ask=None) -> dict:
    package = {"agent": "fallback", "model_card": "template", "mode": request["mode"]}
    if not ask:
        return package
    plan = request["plan"]
    snapshot = request["cost"]
    usage = snapshot["llm"]
    payload = {
        "target": plan["target"],
        "mode": request["mode"],
        "feature_plan": [
            {"column": name, **spec}
            for name, spec in plan["columns"].items()
            if spec["transform"] != "keep"
        ][:30],
        "derived_features": list(plan.get("derived", {}).values())[:20],
        "metrics": metrics_summary(request["metrics"]),
        "cost_snapshot": {
            "cpu_seconds": round(snapshot["cpu_seconds"], 3),
            "compute_cost_eur_estimate": snapshot["compute_cost_eur_estimate"],
            "llm": {key: usage[key] for key in ("calls", "tokens_in", "tokens_out", "cost_eur") if key in usage},
        },
    }
    draft = ask("packager", payload, PACKAGER)
    if draft and all(text.strip() for text in draft.values()):
        if not _prose_has_hallucinated_decimals(draft, payload):
            package.update(agent="llm", prose=draft)
    return package


def validate_feature_plan(plan: dict, profile: dict) -> None:
    columns = plan["columns"]
    identifier = plan["id_column"]
    expected_cols = {c for c in profile["columns"] if c != plan["target"]}
    if (
        not isinstance(plan["agent"], str)
        or plan["target"] != profile["target"]
        or set(columns.keys()) != expected_cols
        or (identifier is not None and (identifier not in columns or columns[identifier]["transform"] != "drop"))
        or any(
            spec["transform"] not in PRIMARY_TRANSFORMS or not isinstance(spec["reason"], str)
            for spec in columns.values()
        )
    ):
        raise ValueError("Invalid feature plan from profiler")
    if all(spec["transform"] == "drop" for spec in columns.values()) and not plan.get("derived"):
        raise ValueError("The feature plan has no usable features")


def validate_model_spec(spec: dict) -> None:
    if (
        not isinstance(spec["agent"], str)
        or spec["family"] not in MODEL_FAMILIES.values()
        or not isinstance(spec["params"], dict)
        or spec.get("imbalance") not in {"balanced", "sqrt_balanced", "none"}
        or not isinstance(spec.get("tune", False), bool)
        or not spec["reason"].strip()
    ):
        raise ValueError("Invalid model specification from modeler")


def validate_decision(decision: dict) -> None:
    if (
        not isinstance(decision["agent"], str)
        or decision["action"] not in ACTIONS
        or decision["family"] not in {*MODEL_FAMILIES, "decision_tree", "dummy", None}
        or (decision["action"] == "accept" and not decision["gate_passed"])
        or not isinstance(decision["reasons"], list)
        or not decision["reasons"]
        or not all(isinstance(reason, str) and reason.strip() for reason in decision["reasons"])
    ):
        raise ValueError("Invalid evaluation decision")


def validate_package(package: dict) -> None:
    if (
        not isinstance(package["agent"], str)
        or package["model_card"] != "template"
        or package["mode"] not in {"demo", "full"}
    ):
        raise ValueError("Invalid packaging specification")
