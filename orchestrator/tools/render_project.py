"""Render a self-contained inference project using local templates."""

import json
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
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics_table(metrics):
    titles = " | ".join(METRIC_TITLES)
    lines = [f"| Model | {titles} |", "| --- |" + " ---: |" * len(METRIC_KEYS)]
    for model_key, stats in metrics["models"].items():
        scores = " | ".join(f"{stats[key]['mean']:.4f} ± {stats[key]['std']:.4f}" for key in METRIC_KEYS)
        lines.append(f"| {MODEL_TITLES[model_key]} | {scores} |")
    return "\n".join(lines)


def render_project(out, model, plan, metrics, package):
    templates = Path(__file__).resolve().parents[1] / "templates"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tests").mkdir(exist_ok=True)
    runtime = templates.parents[1] / "automl_runtime"
    shutil.copytree(runtime, out / "automl_runtime", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(templates / "predict.py", out / "predict.py")
    shutil.copyfile(templates / "test_inference.py", out / "tests" / "test_inference.py")
    joblib.dump(model, out / "model.joblib")
    write_json(out / "feature_plan.json", plan)
    write_json(out / "metrics.json", metrics)
    (out / "requirements.txt").write_text(
        "".join(f"{dependency}=={version(dependency)}\n" for dependency in DEPENDENCIES),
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
        elif transform == "categorical":
            sample[column] = ["sample-a", "sample-b", "sample-c"]
        else:
            sample[column] = [0.0, 1.0, 2.0]
    pd.DataFrame(sample).to_csv(out / "tests" / "sample.csv", index=False)

    fit_description = (
        "The model was fitted on all retained training rows."
        if package["mode"] == "full"
        else "The demo model was fitted on the training partition of its single validation fold."
    )
    lines = [
        "# Model card", "",
        f"This LightGBM classifier predicts `{plan['target']}` with balanced class weights.",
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
    per_class = metrics["models"]["lightgbm"]["per_class"]
    for label, stats in sorted(per_class.items(), key=lambda item: item[1]["f1"]):
        escaped_label = label.replace("|", r"\|")
        lines.append(f"| {escaped_label} | {stats['f1']:.4f} | {stats['support']} |")
    weakest = sorted(per_class, key=lambda label: per_class[label]["f1"])[:3]
    lines.extend([
        "", f"Weakest classes by validation F1 — {', '.join(weakest)}.", "",
        "Unseen categories are treated as missing. Performance may change when new categories "
        "appear often or when the input distribution shifts.", "",
    ])
    (out / "model_card.md").write_text("\n".join(lines), encoding="utf-8")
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
