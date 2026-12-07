"""Render a self-contained, reproducible standalone inference project using local templates."""

from __future__ import annotations

import json
import re
import shutil
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from orchestrator.tools.evaluate import METRIC_KEYS

DEPENDENCIES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib", "pytest")
RUNTIME_MODULES = ("prediction.py", "preprocessing.py", "postprocessing.py")
METRIC_TITLES = ("Macro-F1", "Balanced accuracy", "Weighted-F1", "Accuracy", "Macro FPR")
MODEL_TITLES = {
    "lightgbm": "LightGBM (balanced)",
    "decision_tree": "Decision tree (depth 20)",
    "dummy": "Dummy (most frequent)",
    "hist_gradient_boosting": "Histogram gradient boosting",
    "blend": "LightGBM + HistGB soft vote",
    "logistic_regression": "Logistic regression (L2)",
    "candidate_tree": "Decision tree candidate",
}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics_table(metrics: dict) -> str:
    titles = " | ".join(METRIC_TITLES)
    lines = [f"| Model | {titles} |", "| --- |" + " ---: |" * len(METRIC_KEYS)]
    for model_key, stats in metrics["models"].items():
        scores = " | ".join(f"{stats[key]['mean']:.4f} ± {stats[key]['std']:.4f}" for key in METRIC_KEYS)
        title = MODEL_TITLES.get(model_key, model_key)
        if model_key == "lightgbm" and metrics.get("candidate_imbalance") == "none":
            title = "LightGBM (unweighted)"
        elif model_key in {"lightgbm", "blend"} and metrics.get("candidate_imbalance") == "sqrt_balanced":
            title = f"{title.removesuffix(' (balanced)')} (sqrt-balanced)"
        lines.append(f"| {title} | {scores} |")
    return "\n".join(lines)


def _extract_preparation(model):
    steps = getattr(model, "named_steps", {})
    if "features" in steps:
        return steps["features"]
    return model.estimator_.named_steps["features"]


def render_project(out: Path, model, plan: dict) -> None:
    templates = Path(__file__).resolve().parents[1] / "templates"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tests").mkdir(exist_ok=True)

    runtime_src = templates.parents[1] / "automl_runtime"
    runtime_dst = out / "automl_runtime"
    runtime_dst.mkdir(exist_ok=True)
    (runtime_dst / "__init__.py").write_text('"""Standalone runtime package for model.joblib."""\n', encoding="utf-8")
    for mod_name in RUNTIME_MODULES:
        shutil.copyfile(runtime_src / mod_name, runtime_dst / mod_name)

    shutil.copyfile(templates / "predict.py", out / "predict.py")
    shutil.copyfile(templates / "test_inference.py", out / "tests" / "test_inference.py")
    joblib.dump(model, out / "model.joblib")
    write_json(out / "feature_plan.json", plan)
    (out / "requirements.txt").write_text(
        "".join(f"{dependency}=={version(dependency)}\n" for dependency in DEPENDENCIES),
        encoding="utf-8",
    )

    sample: dict[str, list] = {}
    if plan["id_column"] is not None:
        sample[plan["id_column"]] = ["sample-1", "sample-2", "sample-3"]
    preparation = _extract_preparation(model)
    for column in preparation.input_columns_:
        spec = plan["columns"][column]
        transform = spec["transform"]
        if transform == "date_to_days":
            sample[column] = ["2024-01-10", "2024-02-15", "2099-12-31"]
        elif transform == "free_text":
            sample[column] = ["priority seasonal launch item", "standard core replenishment", "express vendor check"]
        elif transform == "categorical" or spec.get("textual"):
            sample[column] = ["sample-a", "sample-b", "sample-c"]
        else:
            sample[column] = [1.0, 2.0, 3.0]
    pd.DataFrame(sample).to_csv(out / "tests" / "sample.csv", index=False)
    (out / "README.md").write_text(
        "# Standalone prediction project\n\n"
        "Run these commands from this directory. The input CSV must include the required features "
        "listed in `feature_plan.json` and the identifier column if one was detected. "
        "Output contains one identifier and predicted label per input row.\n\n"
        "```sh\npython -m pip install -r requirements.txt\n"
        "python predict.py --input input.csv --output predictions.csv\n"
        "python -m pytest -q\n```\n",
        encoding="utf-8",
    )


def write_project_report(out: Path, plan: dict, metrics: dict, package: dict, cost: dict) -> None:
    write_json(out / "metrics.json", {**metrics, "cost": cost})
    fit_description = (
        "The model was fitted on all retained training rows."
        if package["mode"] == "full"
        else "The demo model was fitted on the training partition of its single validation fold."
    )
    candidate = metrics.get("candidate", "lightgbm")
    cand_stats = metrics["models"][candidate]
    title = MODEL_TITLES.get(candidate, candidate).removesuffix(" (balanced)")
    imbalance_mode = metrics.get("candidate_imbalance", "balanced")
    weighting = {
        "balanced": "balanced class weights",
        "sqrt_balanced": "square-root damped class weights",
        "none": "uniform class weights",
    }.get(imbalance_mode, f"{imbalance_mode} class weights")

    lines = [
        "# Model card",
        "",
        f"This {title} classifier predicts `{plan['target']}` with {weighting}.",
        fit_description,
        "",
        "## Feature engineering & dropped columns",
        "",
    ]
    drops = [
        f"- Dropped `{column}` — {spec['reason']}."
        for column, spec in plan["columns"].items()
        if spec["transform"] == "drop"
    ]
    derived_list = [
        f"- Derived `{name}` (`{spec['transform']}({', '.join(spec['arguments'])})`) — {spec['reason']}."
        for name, spec in (plan.get("derived") or {}).items()
    ]
    lines.extend(drops or ["- No raw columns were dropped."])
    if derived_list:
        lines.extend(["", *derived_list])

    lines.extend([
        "",
        "## Grouped cross-validation",
        "",
        f"Mean ± population standard deviation across {metrics['folds_evaluated']} evaluated "
        f"fold(s). Duplicate feature rows stay together (`StratifiedGroupKFold`), and all models use identical folds.",
        "",
        metrics_table(metrics),
        "",
    ])
    pooled_f1 = cand_stats.get("pooled_oof", {}).get("macro_f1")
    if pooled_f1 is not None:
        lines.append(f"- Pooled out-of-fold (`CV_agg`) Macro-F1: **{pooled_f1:.4f}**.")
    bbc = metrics.get("bbc_cv")
    if bbc:
        lines.append(
            f"- Bootstrap Bias-Corrected CV (`BBC-CV`) Macro-F1: **{bbc['macro_f1']:.4f}** "
            f"(95% CI `[{bbc['ci95_low']:.4f}, {bbc['ci95_high']:.4f}]` across {bbc['bootstrap_draws']} group draws)."
        )
    cal = cand_stats.get("calibration")
    if cal:
        lines.append(f"- Out-of-fold Log-Loss: `{cal['log_loss']:.4f}` · Top-label ECE: `{cal['ece']:.4f}`.")
    thresh = metrics.get("threshold_tuning")
    if thresh:
        status_txt = "adopted" if thresh["adopted"] else "retained default argmax (no LOFO gain)"
        lines.append(
            f"- Post-hoc LOFO calibration/multiplier check: `{status_txt}` "
            f"(LOFO Macro-F1 `{thresh['lofo_pooled_macro_f1']:.4f}` vs raw `{thresh['raw_pooled_macro_f1']:.4f}`)."
        )

    lines.extend([
        "",
        f"Evaluation gate result — `{metrics['decision']['action']}`.",
        *[f"- {reason}" for reason in metrics["decision"]["reasons"]],
        "",
        "## Per-class out-of-fold performance",
        "",
        "| Class | Precision | Recall | F1 | Validation rows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    per_class = cand_stats["per_class"]
    for label, stats in sorted(per_class.items(), key=lambda item: item[1]["f1"]):
        escaped_label = label.replace("|", r"\|")
        lines.append(
            f"| {escaped_label} | {stats.get('precision', 0.0):.4f} | {stats.get('recall', 0.0):.4f} "
            f"| {stats['f1']:.4f} | {stats['support']} |"
        )
    weakest = sorted(per_class, key=lambda label: per_class[label]["f1"])[:3]
    lines.extend(["", f"Weakest classes by validation F1 — {', '.join(weakest)}."])

    confusions = cand_stats.get("top_confusions", [])
    if confusions:
        lines.extend(["", "Top off-diagonal confusions (actual → predicted):", ""])
        for c in confusions[:5]:
            lines.append(f"- `{c['actual']}` → `{c['predicted']}`: {c['count']} rows ({100 * c['actual_share']:.1f}% of `{c['actual']}`)")

    lines.extend([
        "",
        "Unseen categories are mapped cleanly to missing/zero-frequency paths. Performance may shift when new categories "
        "dominate or when the production input distribution drifts.",
        "",
    ])

    rounds = metrics.get("refinement", [])
    if len(rounds) > 1:
        lines.extend(["## Refinement history", ""])
        for entry in rounds:
            lines.extend([
                f"### Round {entry['round'] + 1}",
                "",
                f"{entry['model']} ({entry['imbalance']}), macro-F1 {entry['macro_f1']:.4f}, "
                f"gate {'passed' if entry['gate_passed'] else 'failed'}, action `{entry['action']}`.",
                *[f"- {reason}" for reason in entry["reasons"]],
                "",
            ])

    if package.get("prose"):
        lines.extend(["## Agent commentary", ""])
        for key, heading in (
            ("summary", "Summary"),
            ("dropped", "Feature decisions"),
            ("validation", "Validation"),
            ("weak_classes", "Weak classes"),
            ("limitations", "Limitations"),
        ):
            text = " ".join(package["prose"][key].split())
            text = re.sub(r"([<>&`*_|\[\]\\])", r"\\\1", text)
            lines.extend([f"### {heading}", "", text, ""])

    llm = cost["llm"]
    lines.extend([
        "## Cost of this run",
        "",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| Wall time | {cost['wall_seconds']:.2f} s |",
        f"| Compute time | {cost['cpu_seconds']:.2f} CPU s |",
        f"| Peak memory | {cost['peak_memory_mb']:.1f} MB |",
        f"| Model worker threads | {cost['cpu_cores']} |",
        f"| LLM calls / input tokens / output tokens | "
        f"{llm['calls']} / {llm['tokens_in']} / {llm['tokens_out']} |",
        f"| LLM cost | €{llm['cost_eur']:.4f} |",
        f"| Compute cost estimate | €{cost['compute_cost_eur_estimate']:.4f} |",
        f"| Total cost estimate | €{cost['total_cost_eur_estimate']:.4f} |",
        "",
        f"Assumed cloud price of €{cost['vcpu_hour_eur']:.2f} per occupied vCPU-hour.",
        cost["cpu_time_note"],
        f"Memory measurement uses {cost['memory_note']}.",
        "",
    ])
    (out / "model_card.md").write_text("\n".join(lines), encoding="utf-8")
