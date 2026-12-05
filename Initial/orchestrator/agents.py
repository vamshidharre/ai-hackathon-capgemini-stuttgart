"""Deterministic agent responses and the contracts they satisfy."""

from orchestrator.config import DEMO_PARAMS, LIGHTGBM_PARAMS, MIN_GATE_SUPPORT


def profiler_agent(profile):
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


def modeler_agent(request):
    params = LIGHTGBM_PARAMS.copy()
    if request["mode"] == "demo":
        params.update(DEMO_PARAMS)
    return {"agent": "fallback", "family": "lightgbm", "params": params}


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
    if all(spec["transform"] == "drop" for spec in columns.values()):
        raise ValueError("The feature plan has no usable features")


def validate_model_spec(spec):
    if (
        not isinstance(spec["agent"], str)
        or spec["family"] != "lightgbm"
        or not isinstance(spec["params"], dict)
        or spec["params"].get("class_weight") != "balanced"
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
