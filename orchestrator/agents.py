"""Agent decisions and the deterministic fallbacks."""

from datetime import date

from orchestrator.config import DEMO_PARAMS, LIGHTGBM_PARAMS, MIN_GATE_SUPPORT
from orchestrator.schemas import MODELER, PROFILER

PRIMARY_TRANSFORMS = {"drop", "categorical", "date_to_days"}
DERIVED_ARITY = {"missing_indicator": 1, "date_diff": 2, "date_in_window": 3,
                 "sentinel_flag": 2, "equals": 2}
MODEL_FAMILIES = {"lgbm": "lightgbm", "hgb": "hist_gradient_boosting", "dt": "candidate_tree"}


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
    reply = ask("profiler", {
        "rows": profile["rows"], "target": profile["target"],
        "columns": compact, "data_dictionary": dictionary,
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
        if action not in PRIMARY_TRANSFORMS or len(args) != 1 or args[0] not in columns:
            plan["rejected"].append("Skipped a transform with unknown operation, column, arity, or target reference")
        elif not item["reason"].strip():
            plan["rejected"].append(f"Skipped {action} on {args[0]} because its reason was empty")
        elif args[0] == plan["id_column"] and action != "drop":
            plan["rejected"].append(f"Skipped {action} on the row identifier")
        elif action == "date_to_days" and not columns[args[0]]["is_date"]:
            plan["rejected"].append(f"Skipped date_to_days on non-date column {args[0]}")
        else:
            plan["columns"][args[0]] = {"transform": action, "reason": item["reason"]}

    for item in derived_items:
        action, args = item["transform"], item["arguments"]
        sources = args
        if action == "sentinel_flag" or (action == "date_in_window" and all(map(is_iso_date, args[1:]))):
            sources = args[:1]
        date_sources = sources if action in {"date_diff", "date_in_window", "sentinel_flag"} else ()
        if (
            len(args) != DERIVED_ARITY[action]
            or any(name not in columns or name == plan["id_column"] for name in sources)
            or any(not columns[name]["is_date"] for name in date_sources)
            or (action == "sentinel_flag" and not is_iso_date(args[1]))
            or (action == "date_in_window" and len(sources) == 1 and args[1] > args[2])
            or not item["reason"].strip()
            or len(plan["derived"]) >= 20
        ):
            plan["rejected"].append(f"Skipped {action} with invalid arguments, blank reason, or exhausted feature limit")
            continue
        number = len(plan["derived"]) + 1
        name = f"derived_{number}_{action}"
        while name in columns:
            name += "_"
        plan["derived"][name] = {**item, "sources": sources}

    for item in reply["suspected_leakage"]:
        if item["column"] in columns and item["reason"].strip():
            plan["suspected_leakage"].append(item)
        else:
            plan["rejected"].append("Skipped leakage suggestion with unknown column or blank reason")
    if all(spec["transform"] == "drop" for spec in plan["columns"].values()) and not plan["derived"]:
        return {**fallback_profile({**profile, "target": target, "columns": columns}),
                "rejected": [*plan["rejected"], "Plan removed every usable feature"]}
    return plan


def model_spec(mode, family="lgbm", imbalance="balanced", agent="fallback",
               reason="Balanced LightGBM is the fixed fallback for macro-F1"):
    weight = "balanced" if imbalance == "balanced" else None
    if family == "lgbm":
        params = {**LIGHTGBM_PARAMS, "class_weight": weight}
        if mode == "demo":
            params.update(DEMO_PARAMS)
    elif family == "hgb":
        params = {"class_weight": weight, "early_stopping": False, "random_state": 0}
    else:
        params = {"class_weight": weight, "max_depth": 20, "random_state": 42}
    return {
        "agent": agent, "family": MODEL_FAMILIES[family], "params": params,
        "imbalance": imbalance, "tune": False, "reason": reason,
    }


def modeler_agent(request, ask=None):
    reply = ask("modeler", request, MODELER) if ask else None
    if reply and reply["reason"].strip():
        return model_spec(request["mode"], reply["family"], reply["imbalance"], "llm", reply["reason"])
    return model_spec(request["mode"])


def evaluator_agent(metrics):
    model = metrics["models"]["lightgbm"]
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
    accepted = beats_tree and not failed_classes
    if not accepted:
        reasons.append("Gate rejected the candidate and selected balanced LightGBM as the fallback.")
    return {
        "agent": "fallback", "action": "accept" if accepted else "fall_back_to",
        "family": "lightgbm", "reasons": reasons,
    }


def packager_agent(request):
    return {"agent": "fallback", "model_card": "template", "mode": request["mode"]}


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
        or spec["family"] not in MODEL_FAMILIES.values()
        or not isinstance(spec["params"], dict)
        or spec["params"].get("class_weight") not in {"balanced", None}
        or spec["tune"] is not False
        or not spec["reason"].strip()
    ):
        raise ValueError("Invalid model specification from modeler")


def validate_decision(decision):
    if (
        not isinstance(decision["agent"], str)
        or decision["action"] not in {"accept", "fall_back_to"}
        or decision["family"] != "lightgbm"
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
