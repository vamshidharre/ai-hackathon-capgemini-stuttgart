"""Render a self-contained inference project using local templates."""

import json
import re
import shutil
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from orchestrator.tools.evaluate import METRIC_KEYS

DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib", "pytest")
METRIC_TITLES = ("Macro-F1", "Balanced accuracy", "Weighted-F1", "Accuracy", "Macro FPR")
MODEL_TITLES = {
    "lightgbm": "LightGBM (balanced)",
    "decision_tree": "Decision tree (depth 20)",
    "dummy": "Dummy (most frequent)",
    "hist_gradient_boosting": "Histogram gradient boosting",
    "blend": "LightGBM + HistGB soft vote",
    "seeded_blend": "Seeded LightGBM + HistGB + XGBoost soft vote",
    "candidate_tree": "Decision tree candidate",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics_table(metrics):
    titles = " | ".join(METRIC_TITLES)
    lines = [f"| Model | {titles} |", "| --- |" + " ---: |" * len(METRIC_KEYS)]
    for model_key, stats in metrics["models"].items():
        scores = " | ".join(f"{stats[key]['mean']:.4f} ± {stats[key]['std']:.4f}" for key in METRIC_KEYS)
        title = MODEL_TITLES[model_key]
        if model_key == "lightgbm" and metrics.get("candidate_imbalance") == "none":
            title = "LightGBM (unweighted)"
        lines.append(f"| {title} | {scores} |")
    return "\n".join(lines)


def render_project(out, model, plan):
    templates = Path(__file__).resolve().parents[1] / "templates"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tests").mkdir(exist_ok=True)
    runtime = templates.parents[1] / "automl_runtime"
    shutil.copytree(runtime, out / "automl_runtime", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(templates / "predict.py", out / "predict.py")
    shutil.copyfile(templates / "test_inference.py", out / "tests" / "test_inference.py")
    joblib.dump(model, out / "model.joblib")
    write_json(out / "feature_plan.json", plan)
    members = getattr(model.steps[-1][1], "named_estimators_", {})
    dependencies = (*DEPENDENCIES, "xgboost") if "xgboost" in members else DEPENDENCIES
    (out / "requirements.txt").write_text(
        "".join(f"{dependency}=={version(dependency)}\n" for dependency in dependencies),
        encoding="utf-8",
    )

    sample = {}
    if plan["id_column"] is not None:
        sample[plan["id_column"]] = ["sample-1", "sample-2", "sample-3"]
    preparation = model.named_steps["features"]
    for column in preparation.input_columns_:
        transform = plan["columns"][column]["transform"]
        if transform == "date_to_days":
            sample[column] = ["2000-01-01", "2000-01-02", "2099-12-31"]
        elif transform == "categorical" or plan["columns"][column].get("textual"):
            sample[column] = ["sample-a", "sample-b", "sample-c"]
        else:
            sample[column] = [0.0, 1.0, 2.0]
    pd.DataFrame(sample).to_csv(out / "tests" / "sample.csv", index=False)
    (out / "README.md").write_text(
        "# Standalone prediction project\n\n"
        "Run these commands from this directory. The CSV must include the retained features "
        "listed in the feature plan and the identifier column if one was detected. "
        "Output contains one identifier and predicted label per input row.\n\n"
        "```sh\npython -m pip install -r requirements.txt\n"
        "python predict.py --input input.csv --output predictions.csv\n"
        "python -m pytest -q\n```\n",
        encoding="utf-8",
    )


def write_project_report(out, plan, metrics, package, cost):
    write_json(out / "metrics.json", {**metrics, "cost": cost})
    fit_description = (
        "The model was fitted on all retained training rows."
        if package["mode"] == "full"
        else "The demo model was fitted on the training partition of its single validation fold."
    )
    candidate = metrics.get("candidate", "lightgbm")
    title = MODEL_TITLES[candidate].removesuffix(" (balanced)")
    weighting = "balanced class weights" if metrics.get("candidate_imbalance") == "balanced" else "uniform class weights"
    lines = [
        "# Model card", "",
        f"This {title} classifier predicts `{plan['target']}` with {weighting}.",
        fit_description, "",
        "## Dropped columns", "",
    ]
    drops = [
        f"- `{column}` — {spec['reason']}."
        for column, spec in plan["columns"].items() if spec["transform"] == "drop"
    ]
    lines.extend(drops or ["No columns were dropped."])
    lines.extend([
        "", "## Grouped cross-validation", "",
        f"Mean ± population standard deviation across {metrics['folds_evaluated']} evaluated "
        f"fold(s). Duplicate feature rows stay together, and all models use the same folds.",
        "", metrics_table(metrics), "",
        f"Evaluation gate result — `{metrics['decision']['action']}`.",
        *[f"- {reason}" for reason in metrics["decision"]["reasons"]],
        "", "## Per-class out-of-fold F1", "",
        "| Class | F1 | Validation rows |", "| --- | ---: | ---: |",
    ])
    per_class = metrics["models"][candidate]["per_class"]
    for label, stats in sorted(per_class.items(), key=lambda item: item[1]["f1"]):
        escaped_label = label.replace("|", r"\|")
        lines.append(f"| {escaped_label} | {stats['f1']:.4f} | {stats['support']} |")
    weakest = sorted(per_class, key=lambda label: per_class[label]["f1"])[:3]
    lines.extend([
        "", f"Weakest classes by validation F1 — {', '.join(weakest)}.", "",
        "Unseen categories are treated as missing. Performance may change when new categories "
        "appear often or when the input distribution shifts.", "",
    ])
    rounds = metrics.get("refinement", [])
    if len(rounds) > 1:
        lines.extend(["## Refinement history", ""])
        for entry in rounds:
            lines.extend([
                f"### Round {entry['round'] + 1}", "",
                f"{entry['model']} ({entry['imbalance']}), macro-F1 {entry['macro_f1']:.4f}, "
                f"gate {'passed' if entry['gate_passed'] else 'failed'}, action `{entry['action']}`.",
                *[f"- {reason}" for reason in entry["reasons"]], "",
            ])
    if package.get("prose"):
        lines.extend(["## Agent commentary", ""])
        for key, heading in (
            ("summary", "Summary"), ("dropped", "Feature decisions"), ("validation", "Validation"),
            ("weak_classes", "Weak classes"), ("limitations", "Limitations"),
        ):
            text = " ".join(package["prose"][key].split())
            text = re.sub(r"([<>&`*_|\[\]\\])", r"\\\1", text)
            lines.extend([f"### {heading}", "", text, ""])
    llm = cost["llm"]
    lines.extend([
        "## Cost of this run", "",
        "| Measure | Value |", "| --- | ---: |",
        f"| Wall time | {cost['wall_seconds']:.2f} s |",
        f"| Compute time | {cost['cpu_seconds']:.2f} CPU s |",
        f"| Peak memory | {cost['peak_memory_mb']:.1f} MB |",
        f"| Model worker threads | {cost['cpu_cores']} |",
        f"| LLM calls / input tokens / output tokens | "
        f"{llm['calls']} / {llm['tokens_in']} / {llm['tokens_out']} |",
        f"| LLM cost | €{llm['cost_eur']:.4f} |",
        f"| Compute cost estimate | €{cost['compute_cost_eur_estimate']:.4f} |",
        f"| Total cost estimate | €{cost['total_cost_eur_estimate']:.4f} |",
        "", f"Assumed cloud price of €{cost['vcpu_hour_eur']:.2f} per occupied vCPU-hour.",
        cost["cpu_time_note"], f"Memory measurement uses {cost['memory_note']}.", "",
    ])
    (out / "model_card.md").write_text("\n".join(lines), encoding="utf-8")
