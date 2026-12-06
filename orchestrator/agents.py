"""Agent decisions and the deterministic fallbacks."""

from copy import deepcopy
from datetime import date

from orchestrator.config import (
    DEFAULT_MODEL, DEMO_PARAMS, EXPERIMENTAL_FAMILIES, HGB_PARAMS, LIGHTGBM_PARAMS, MIN_GATE_SUPPORT, MODEL_FAMILIES,
)
from orchestrator.schemas import ACTIONS, EVALUATOR, MODELER, PACKAGER, PROFILER

PRIMARY_TRANSFORMS = {"drop", "categorical", "date_to_days"}
DERIVED_ARITY = {"missing_indicator": 1, "date_diff": 2, "date_in_window": 3,
                 "sentinel_flag": 2, "equals": 2, "ratio": 2, "combine": 2, "frequency": 1}
DERIVED_LIMIT = 20


def fallback_profile(profile):
    columns = {}
    identifier = None
    for column, stats in profile["columns"].items():
        if stats["unique_per_row"]:
            identifier = identifier or column
            action, reason = "drop", "Unique, nonmissing value on every training row"
        elif not stats["cardinality"]:
            action, reason = "drop", "All values are missing"
        elif stats["near_constant"]:
            action, reason = "drop", "One value covers at least 99.99% of rows"
        elif stats["is_date"]:
            action, reason = "date_to_days", "At least 95% of observed values are ISO dates"
        elif stats["textual"]:
            action, reason = "categorical", "Nonnumeric values use fitted category levels"
        else:
            action, reason = "keep", "Numeric input"
        columns[column] = {"transform": action, "reason": reason}
    return {
        "agent": "fallback", "target": profile["target"],
        "id_column": identifier, "columns": columns,
    }


def is_iso_date(value):
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def profiler_agent(profile, ask=None, dictionary=""):
    compact = {
        name: {key: stats[key] for key in (
            "dtype", "missing_percent", "cardinality", "near_constant", "unique_per_row", "is_date", "far_future_dates",
        )}
        for name, stats in profile["columns"].items()
    }
    for stats in compact.values():
        stats["missing_percent"] = round(stats["missing_percent"], 3)
    fields = list(next(iter(compact.values()), {}))
    reply = ask("profiler", {
        "rows": profile["rows"], "target": profile["target"],
        "column_stat_fields": fields, "columns": {name: list(stats.values()) for name, stats in compact.items()},
        "data_dictionary": dictionary,
    }, PROFILER) if ask else None
    if reply is None:
        return fallback_profile(profile)
    target = profile["target"] or reply["target"]
    if target is None or (profile["target"] is None and target not in compact):
        return {**fallback_profile(profile), "rejected": ["Target suggestion omitted or unknown"]}

    columns = {name: stats for name, stats in profile["columns"].items() if name != target}
    plan = fallback_profile({**profile, "target": target, "columns": columns})
    plan.update(agent="llm", derived={}, suspected_leakage=[], rejected=[])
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
            plan["rejected"].append(f"Skipped {action} on an unknown column")
        elif not item["reason"].strip():
            plan["rejected"].append(f"Skipped {action} on {args[0]} because its reason was empty")
        elif args[0] == plan["id_column"] and action != "drop":
            plan["rejected"].append(f"Skipped {action} on the row identifier")
        elif action == "date_to_days" and not columns[args[0]]["is_date"]:
            plan["rejected"].append(f"Skipped date_to_days on non-date column {args[0]}")
        else:
            plan["columns"][args[0]] = {"transform": action, "reason": item["reason"]}

    for item in derived_items:
        add_derived(plan, item, columns, DERIVED_LIMIT)

    for item in reply["suspected_leakage"]:
        if item["column"] in columns and item["reason"].strip():
            plan["suspected_leakage"].append(item)
        else:
            plan["rejected"].append("Skipped leakage suggestion with unknown column or blank reason")
    excluded = {
        item["column"]: item["reason"] for item in plan["suspected_leakage"]
        if item.get("exclude") or plan["columns"][item["column"]]["transform"] == "drop"
    }
    if excluded:
        exclude_leakage(plan, excluded)
    if all(spec["transform"] == "drop" for spec in plan["columns"].values()) and not plan["derived"]:
        fallback = fallback_profile({**profile, "target": target, "columns": columns})
        return {**exclude_leakage(fallback, excluded),
                "rejected": [*plan["rejected"], "Plan removed every usable feature"]}
    return plan


def add_derived(plan, item, columns, limit):
    """Validate one derived-feature request against the profile and add it to the plan."""
    action, args = item["transform"], item["arguments"]
    sources = args
    if action == "sentinel_flag" or (action == "date_in_window" and all(map(is_iso_date, args[1:]))):
        sources = args[:1]
    date_sources = sources if action in {"date_diff", "date_in_window", "sentinel_flag"} else ()
    numeric_sources = sources if action == "ratio" else ()
    excluded = plan.get("excluded_leakage", {})
    if (
        action not in DERIVED_ARITY
        or len(args) != DERIVED_ARITY[action]
        or any(name not in columns or name == plan["id_column"] or name in excluded for name in sources)
        or any(not columns[name]["is_date"] for name in date_sources)
        or any(columns[name]["textual"] for name in numeric_sources)
        or (action in {"ratio", "combine"} and args[0] == args[1])
        or (action == "sentinel_flag" and not is_iso_date(args[1]))
        or (action == "date_in_window" and len(sources) == 1 and args[1] > args[2])
        or not item["reason"].strip()
        or len(plan["derived"]) >= limit
    ):
        plan["rejected"].append(f"Skipped {action} with invalid arguments, blank reason, or exhausted feature limit")
        return False
    number = len(plan["derived"]) + 1
    name = f"derived_{number}_{action}"
    while name in columns:
        name += "_"
    plan["derived"][name] = {**item, "sources": sources}
    return True


def apply_recipe(plan, recipe, profile):
    """Add the fixed derived features of an optional recipe file to a feature plan.

    The recipe is dataset knowledge kept outside the code, like the data dictionary: a list of
    derived-feature requests in the Profiler's vocabulary. Every item passes the same validation.
    """
    plan.setdefault("derived", {})
    plan.setdefault("rejected", [])
    known = {(item["transform"], tuple(item["arguments"])) for item in plan["derived"].values()}
    for item in recipe["derived"]:
        request = {"transform": item["transform"], "arguments": list(item["arguments"]), "reason": item["reason"]}
        if (request["transform"], tuple(request["arguments"])) not in known:
            add_derived(plan, request, profile["columns"], 2 * DERIVED_LIMIT)
    plan["recipe"] = recipe.get("name", "recipe")
    return plan


def exclude_leakage(plan, excluded):
    plan["excluded_leakage"] = excluded
    for column, reason in excluded.items():
        plan["columns"][column] = {"transform": "drop", "reason": reason}
    if "derived" in plan:
        plan["derived"] = {
            name: item for name, item in plan["derived"].items()
            if not set(excluded).intersection(item["sources"])
        }
    return plan


def model_spec(mode, family=DEFAULT_MODEL, imbalance="balanced", agent="fallback", reason=None):
    weight = "balanced" if imbalance == "balanced" else None
    if family == "lgbm":
        params = {**LIGHTGBM_PARAMS, "class_weight": weight}
        if mode == "demo":
            params.update(DEMO_PARAMS)
    elif family == "hgb":
        params = HGB_PARAMS.copy()
        imbalance = "balanced"
    elif family in {"blend", "blend3"}:
        params = {"class_weight": "balanced"}
        imbalance = "balanced"
    else:
        params = {"class_weight": weight, "max_depth": 20, "random_state": 42}
    return {
        "agent": agent, "family": {**MODEL_FAMILIES, **EXPERIMENTAL_FAMILIES}[family], "params": params,
        "imbalance": imbalance, "tune": False,
        "reason": reason or f"{family} is the fixed grouped-CV fallback for macro-F1",
    }


def modeler_agent(request, ask=None):
    reply = ask("modeler", {**request, "default_family": DEFAULT_MODEL}, MODELER) if ask else None
    if reply and reply["reason"].strip():
        return model_spec(request["mode"], reply["family"], reply["imbalance"], "llm", reply["reason"])
    return model_spec(request["mode"])


def metrics_summary(metrics):
    models = metrics["models"]
    candidate = metrics.get("candidate", "lightgbm")
    weakest = sorted(models[candidate]["per_class"].items(), key=lambda entry: (entry[1]["f1"], entry[0]))[:5]
    return {
        "candidate": candidate, "imbalance": metrics.get("candidate_imbalance", "balanced"),
        "models": {
            name: {
                "macro_f1": {key: round(value, 4) for key, value in stats["macro_f1"].items()},
                "fold_macro_f1": [round(fold["macro_f1"], 4) for fold in stats["folds"]],
            }
            for name, stats in models.items()
        },
        "weakest": [
            {"class": f"class_{index}", "f1": round(stats["f1"], 4), "support": stats["support"]}
            for index, (_, stats) in enumerate(weakest, 1)
        ],
    }


def evaluator_agent(metrics, ask=None, plan=None, round_number=0, forced_demo=False):
    candidate = metrics.get("candidate", "lightgbm")
    model = metrics["models"][candidate]
    baseline = metrics["models"]["decision_tree"]
    model_score = model["macro_f1"]["mean"]
    baseline_score = baseline["macro_f1"]["mean"]
    beats_tree = model_score > baseline_score
    comparison = ">" if beats_tree else "<="
    reasons = [
        f"Macro-F1 {model_score:.4f} {comparison} DecisionTree {baseline_score:.4f} on the same "
        f"folds (margin {model_score - baseline_score:+.4f}, "
        f"model fold std {model['macro_f1']['std']:.4f})."
    ]
    failed_classes = [
        label for label, stats in model["per_class"].items()
        if stats["train_support"] >= MIN_GATE_SUPPORT and stats["f1"] == 0
    ]
    if failed_classes:
        reasons.append(f"Zero F1 rule failed for classes with at least {MIN_GATE_SUPPORT} "
                       f"training rows: {', '.join(sorted(failed_classes))}.")
    else:
        reasons.append(f"No class with at least {MIN_GATE_SUPPORT} training rows has F1 = 0.")
    weakest = sorted(model["per_class"].items(), key=lambda item: (item[1]["f1"], item[0]))[:3]
    weakest_summary = ", ".join(
        f"{label} (F1 {stats['f1']:.4f}, OOF support {stats['support']})"
        for label, stats in weakest
    )
    reasons.append(f"Weakest classes by OOF F1: {weakest_summary}.")
    passed = beats_tree and not failed_classes
    weighted = metrics.get("candidate_imbalance", "balanced") == "balanced"
    fallback_action = "accept" if passed else ("fall_back_to" if weighted else "switch_class_weights")
    fallback = {
        "agent": "fallback", "action": fallback_action,
        "family": "decision_tree" if fallback_action == "fall_back_to" else None,
        "gate_passed": passed, "columns": [], "reasons": reasons.copy(),
    }
    if not passed:
        detail = "the best eligible measured baseline" if weighted else "a retry with balanced class weights"
        fallback["reasons"].append(f"Gate rejected the candidate and selected {detail}.")
    payload = {
        **metrics_summary(metrics), "gate_passed": passed, "round": round_number,
        "eligible_columns": [
            name for name, spec in (plan or {}).get("columns", {}).items() if spec["transform"] != "drop"
        ],
    }
    schema = EVALUATOR
    if forced_demo and not round_number and not passed:
        payload["refinement_scope"] = (
            "This is the controlled unweighted LightGBM demo. Diagnose the failure using the measured scores. "
            "The refinement tests balanced class weights with the same model family and grouped fold."
        )
        schema = {**EVALUATOR, "properties": {
            **EVALUATOR["properties"], "action": {"type": "string", "enum": ["switch_class_weights"]},
        }}
    reply = ask("evaluator", payload, schema) if ask else None
    if not reply or not reply["diagnosis"].strip() or not any(reason.strip() for reason in reply["reasons"]):
        return fallback
    action = reply["action"]
    family = reply["family"] if reply["family"] in MODEL_FAMILIES else None
    if action == "accept" and not passed:
        return {**fallback, "agent": "llm", "suggested_action": action,
                "reasons": [*fallback["reasons"], "Python overrode the LLM's accept recommendation.", reply["diagnosis"]]}
    if action == "fall_back_to" and family is None:
        return {**fallback, "reasons": [*fallback["reasons"], "Ignored fallback suggestion without a model family."]}
    columns = [
        column for column in dict.fromkeys(reply["columns"])
        if (plan or {}).get("columns", {}).get(column, {}).get("transform") in {"keep", "date_to_days", "categorical"}
    ]
    reasons.extend([reply["diagnosis"], *(reason for reason in reply["reasons"] if reason.strip())])
    if action in {"drop_columns", "treat_as_categorical"}:
        if len(columns) != len(reply["columns"]):
            reasons.append("Ignored ineligible or duplicate columns in the evaluator recommendation.")
        if not columns:
            return {**fallback, "reasons": [*fallback["reasons"], *reasons[-2:]]}
    return {
        "agent": "llm", "action": action, "family": family, "gate_passed": passed,
        "columns": columns, "reasons": reasons, "diagnosis": reply["diagnosis"],
    }


def refine_candidate(plan, spec, decision, mode):
    action = decision["action"]
    new_plan, new_spec = deepcopy(plan), deepcopy(spec)
    if action == "switch_class_weights" and spec["family"] not in {"hist_gradient_boosting", "blend", "seeded_blend"}:
        imbalance = "balanced" if spec["imbalance"] == "none" else "none"
        new_spec["imbalance"] = imbalance
        new_spec["params"]["class_weight"] = "balanced" if imbalance == "balanced" else None
    elif action == "fall_back_to" and decision["family"] in MODEL_FAMILIES:
        new_spec = model_spec(mode, decision["family"])
    elif action == "increase_regularization" and spec["family"] not in {"blend", "seeded_blend"}:
        parameter, increment = {
            "lightgbm": ("reg_lambda", 1.0), "hist_gradient_boosting": ("l2_regularization", 1.0),
            "candidate_tree": ("min_samples_leaf", 4),
        }[spec["family"]]
        new_spec["params"][parameter] = new_spec["params"].get(parameter, 0) + increment
    elif action in {"drop_columns", "treat_as_categorical"}:
        transform = "drop" if action == "drop_columns" else "categorical"
        changed = set(decision["columns"])
        for column in changed:
            new_plan["columns"][column] = {"transform": transform, "reason": "Grouped-CV evaluator refinement"}
        if transform == "drop":
            new_plan["derived"] = {
                name: item for name, item in new_plan.get("derived", {}).items()
                if not changed.intersection(item["sources"])
            }
            if not new_plan["derived"] and all(item["transform"] == "drop" for item in new_plan["columns"].values()):
                return plan, spec
    return new_plan, new_spec


def packager_agent(request, ask=None):
    package = {"agent": "fallback", "model_card": "template", "mode": request["mode"]}
    if not ask:
        return package
    plan = request["plan"]
    snapshot = request["cost"]
    usage = snapshot["llm"]
    draft = ask("packager", {
        "target": plan["target"], "mode": request["mode"],
        "feature_plan": [
            {"column": name, **spec} for name, spec in plan["columns"].items()
            if spec["transform"] != "keep"
        ],
        "derived_features": list(plan.get("derived", {}).values()),
        "metrics": metrics_summary(request["metrics"]),
        "cost_snapshot": {
            "cpu_seconds": round(snapshot["cpu_seconds"], 3),
            "compute_cost_eur_estimate": snapshot["compute_cost_eur_estimate"],
            "llm": {key: usage[key] for key in ("calls", "tokens_in", "tokens_out", "cost_eur") if key in usage},
        },
    }, PACKAGER)
    if draft and all(text.strip() for text in draft.values()):
        package.update(agent="llm", prose=draft)
    return package


def validate_feature_plan(plan, profile):
    columns = plan["columns"]
    identifier = plan["id_column"]
    if (
        not isinstance(plan["agent"], str)
        or plan["target"] != profile["target"]
        or columns.keys() != profile["columns"].keys()
        or (identifier is not None and
            (identifier not in columns or columns[identifier]["transform"] != "drop"))
        or any(
            spec["transform"] not in {"drop", "keep", "categorical", "date_to_days"}
            or not isinstance(spec["reason"], str)
            for spec in columns.values()
        )
    ):
        raise ValueError("Invalid feature plan from profiler")
    if all(spec["transform"] == "drop" for spec in columns.values()) and not plan.get("derived"):
        raise ValueError("The feature plan has no usable features")


def validate_model_spec(spec):
    if (
        not isinstance(spec["agent"], str)
        or spec["family"] not in {*MODEL_FAMILIES.values(), *EXPERIMENTAL_FAMILIES.values()}
        or not isinstance(spec["params"], dict)
        or spec["params"].get("class_weight") not in {"balanced", None}
        or spec["tune"] is not False
        or not spec["reason"].strip()
    ):
        raise ValueError("Invalid model specification from modeler")


def validate_decision(decision):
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


def validate_package(package):
    if (
        not isinstance(package["agent"], str)
        or package["model_card"] != "template"
        or package["mode"] not in {"demo", "full"}
    ):
        raise ValueError("Invalid packaging specification")
