"""Profile, train/tune, evaluate with quality gates, and package a local tabular classification pipeline."""

from __future__ import annotations

import os

# Prevent 19x OpenMP spin-lock oversubscription in HistGradientBoosting & LightGBM on shared/hyperthreaded CPUs
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import uuid4

import pandas as pd

from automl_runtime.postprocessing import PostHocDecisionClassifier
from automl_runtime.prediction import read_features_csv
from orchestrator.agents import (
    evaluator_agent,
    exclude_leakage,
    fallback_profile,
    model_spec,
    modeler_agent,
    packager_agent,
    profiler_agent,
    refine_candidate,
    validate_decision,
    validate_feature_plan,
    validate_model_spec,
    validate_package,
)
from orchestrator.config import (
    FORCED_DEMO_THREADS,
    FORCED_DEMO_TREES,
    MIN_GATE_SUPPORT,
    MODE_BUDGET_SECONDS,
    MODEL_FAMILIES,
    RECOVERY_DEMO_TREES,
)
from orchestrator.cost import CostTracker
from orchestrator.llm import RestartWithoutLLM, agent_request, load_key, residency_samples
from orchestrator.tools.cross_validate import (
    build_model,
    cross_validate,
    grouped_splits,
    guard_profiler_plan,
)
from orchestrator.tools.evaluate import classes_pass_gate, reference_plan
from orchestrator.tools.profile_table import infer_target_column, profile_table
from orchestrator.tools.render_project import (
    metrics_table,
    render_project,
    write_json,
    write_project_report,
)
from orchestrator.tools.write_predictions import write_predictions


def _infer_worker_threads(fitted_model, spec_family: str, available_cpus: int) -> int:
    inner = getattr(fitted_model, "estimator_", fitted_model)
    clf = getattr(inner, "named_steps", {}).get("classifier")
    if clf is None:
        return 1
    if spec_family == "lightgbm":
        actual = getattr(clf, "estimator_", clf)
        if hasattr(actual, "booster_"):
            return int(actual.booster_.params.get("num_threads") or available_cpus)
    if spec_family == "blend" and hasattr(clf, "named_estimators_"):
        lgbm = clf.named_estimators_.get("lightgbm")
        actual = getattr(lgbm, "estimator_", lgbm)
        if hasattr(actual, "booster_"):
            return int(actual.booster_.params.get("num_threads") or available_cpus)
    if spec_family == "hist_gradient_boosting":
        return int(os.environ.get("OMP_NUM_THREADS") or available_cpus)
    return 1


def run(args) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run_log.json"
    log: dict = {
        "run_id": run_id,
        "mode": args.mode,
        "budget_seconds": MODE_BUDGET_SECONDS[args.mode],
        "stage_seconds": {},
        "agents": {},
        "agent_events": [],
        "evaluation_rounds": [],
    }
    cost = CostTracker()

    @contextmanager
    def stage(name: str):
        try:
            with cost.stage(name):
                yield
        finally:
            log["stage_seconds"][name] = cost.stages[name]["wall_seconds"]
            write_json(log_path, log)

    def execute(key: str | None) -> Path:
        with stage("profile"):
            table = pd.read_csv(args.data, low_memory=False)
            if table.empty or (args.target is not None and args.target not in table.columns):
                raise ValueError("Training CSV requires rows and the supplied target must exist")
            test_preview = pd.read_csv(args.test, low_memory=False) if args.test and args.test.is_file() else None
            dictionary = args.docs.read_text(encoding="utf-8-sig") if args.docs and args.docs.is_file() else ""
            ask = (
                partial(
                    agent_request,
                    key=key,
                    cost=cost,
                    samples=residency_samples(table, dictionary),
                    events=log["agent_events"],
                    health=log,
                )
                if key
                else None
            )
            initial_target = args.target or infer_target_column(table, test_preview)
            profile = profile_table(table, initial_target, test_table=test_preview, dictionary=dictionary)
            plan = profiler_agent(profile, ask, dictionary)
            log["agent_events"].extend(
                {"agent": "profiler", "outcome": "item_rejected", "reason": reason}
                for reason in plan.get("rejected", [])
            )
            target = plan["target"]
            if target is None or target not in table.columns:
                raise ValueError("Specify --target when the profiler cannot infer a label column")
            if target != initial_target:
                profile = profile_table(table, target, test_table=test_preview, dictionary=dictionary)

            labels = table[target].astype("string")
            labeled = labels.notna() & labels.str.strip().ne("").fillna(False)
            unlabeled_count = int((~labeled).sum())
            if unlabeled_count:
                warnings.warn(f"Excluded {unlabeled_count} rows with missing training labels.", stacklevel=2)

            write_json(run_dir / "profile.json", profile)
            validate_feature_plan(plan, profile)
            write_json(run_dir / "proposed_feature_plan.json", plan)
            log["feature_summary"] = {
                "suspected_leakage": plan.get("suspected_leakage", []),
                "excluded_leakage": plan.get("excluded_leakage", {}),
            }
            log["agents"]["profiler"] = plan["agent"]

            support = labels.loc[labeled].value_counts()
            too_rare = support[support < 2].index
            if len(too_rare):
                warnings.warn(f"Excluded {len(too_rare)} class(es) with fewer than two rows.", stacklevel=2)
            retained = labeled & ~labels.isin(too_rare)
            labels = labels.loc[retained].astype(str)
            if labels.nunique() < 2:
                raise ValueError("Training requires at least two classes with two or more rows each")
            features = table.loc[retained].drop(columns=target)
            log["training_data"] = {
                "rows": len(table),
                "classes": int(support.size),
                "retained_rows": len(labels),
                "retained_classes": int(labels.nunique()),
                "missing_labels": unlabeled_count,
                "duplicates": profile.get("duplicates", {}),
            }

            # 1-fold empirical rollback guard when LLM Profiler overrides default transforms/derived features
            if plan["agent"] == "llm" and len(labels) >= 60:
                det_reference = exclude_leakage(
                    fallback_profile({**profile, "target": target}),
                    plan.get("excluded_leakage", {}),
                )
                plan, guard_info = guard_profiler_plan(features, labels, plan, det_reference, plan["id_column"])
                if guard_info is not None:
                    log["profiler_guard"] = guard_info

        if args.compare_models:
            with stage("cross_validate"):
                metrics, _, _ = cross_validate(
                    features,
                    labels,
                    profile,
                    plan,
                    model_spec("full", "lgbm"),
                    "full",
                    comparisons=(model_spec("full", "hgb"),),
                )
                log["metrics"] = metrics
                print(metrics_table(metrics), flush=True)
            write_json(run_dir / "metrics.json", metrics)
            return run_dir.resolve()

        with stage("model_selection"):
            class_sizes = labels.value_counts()
            request = {
                "mode": args.mode,
                "rows": len(labels),
                "classes": len(class_sizes),
                "imbalance_ratio": round(float(class_sizes.max() / class_sizes.min()), 2),
                "smallest_class": int(class_sizes.min()),
                "features": features.shape[1],
                "cores": cost.snapshot()["logical_cpus_available"],
                "budget_seconds": MODE_BUDGET_SECONDS[args.mode],
            }
            specification = modeler_agent(request, ask)
            log["agents"]["modeler"] = specification["agent"]
            if args.force_model == "lgbm_default":
                log["modeler_recommendation"] = specification
                specification = model_spec(
                    args.mode,
                    "lgbm",
                    imbalance="none",
                    agent=specification["agent"],
                    reason="Forced unweighted LightGBM for the minority-collapse demonstration",
                )
                if args.mode == "demo":
                    specification["params"].update(n_estimators=FORCED_DEMO_TREES, n_jobs=FORCED_DEMO_THREADS)
            elif args.force_model:
                log["modeler_recommendation"] = specification
                specification = model_spec(
                    args.mode,
                    args.force_model,
                    tune=args.tune,
                    threshold_tuning=args.tune_thresholds,
                    agent=specification["agent"],
                    reason="Explicit candidate recipe requested via --force-model",
                )
            else:
                if args.tune:
                    specification["tune"] = True
                if args.tune_thresholds:
                    specification["threshold_tuning"] = True
            validate_model_spec(specification)

        demo_folds: dict = {}

        def assess(selected_plan: dict, spec: dict, round_number: int, baselines: dict | None = None):
            suffix = "_refinement" if round_number else ""
            with stage(f"cross_validate{suffix}"):
                folds = None
                if args.mode == "demo":
                    identifier = selected_plan["id_column"]
                    if identifier not in demo_folds:
                        demo_folds[identifier] = grouped_splits(features, labels, identifier, args.mode)
                    folds = demo_folds[identifier]
                scores, fitted, held_out = cross_validate(
                    features, labels, profile, selected_plan, spec, args.mode, baselines, folds=folds,
                )
            with stage(f"evaluate{suffix}"):
                advice = evaluator_agent(
                    scores,
                    ask,
                    selected_plan,
                    round_number,
                    forced_demo=args.mode == "demo" and args.force_model == "lgbm_default",
                )
                validate_decision(advice)
                log["agents"]["evaluator"] = advice["agent"]
                macro_f1 = scores["models"][scores["candidate"]]["macro_f1"]["mean"]
                entry = {
                    "round": round_number,
                    "model": spec["family"],
                    "imbalance": spec["imbalance"],
                    "macro_f1": macro_f1,
                    "model_reason": spec["reason"],
                    "params": spec["params"],
                    **advice,
                }
                log["evaluation_rounds"].append(entry)
                gate = "passed" if advice["gate_passed"] else "failed"
                print(
                    f"Round {round_number + 1}: {spec['family']} ({spec['imbalance']}), "
                    f"macro-F1 {macro_f1:.4f}, gate {gate}, action {advice['action']} "
                    f"({advice['agent']})",
                    flush=True,
                )
            return scores, fitted, held_out, advice

        metrics, model, oof, decision = assess(plan, specification, 0)
        reference_models = model.copy()
        reference_oof = oof.copy()

        if decision["action"] != "accept":
            changed_plan, changed_spec = refine_candidate(plan, specification, decision, args.mode)
            if (
                args.mode == "demo"
                and args.force_model == "lgbm_default"
                and changed_spec["family"] == "lightgbm"
                and changed_spec["imbalance"] in {"balanced", "sqrt_balanced"}
            ):
                changed_spec["params"].update(n_estimators=RECOVERY_DEMO_TREES, n_jobs=FORCED_DEMO_THREADS)
            if decision["action"] == "fall_back_to" and decision["family"] == "lgbm":
                changed_plan = exclude_leakage(
                    fallback_profile({**profile, "target": target}),
                    plan.get("excluded_leakage", {}),
                )
            changes_model = any(
                changed_spec.get(k) != specification.get(k)
                for k in ("family", "params", "imbalance", "threshold_tuning")
            )
            changes_features = any(
                changed_plan.get(k, {}) != plan.get(k, {})
                for k in ("columns", "derived")
            )
            family_codes = {name: code for code, name in MODEL_FAMILIES.items()}
            repeats_failed_family = (
                not decision["gate_passed"]
                and decision["action"] == "fall_back_to"
                and decision["family"] == family_codes.get(specification["family"])
            )
            if (changes_model or changes_features) and not repeats_failed_family:
                validate_feature_plan(changed_plan, profile)
                validate_model_spec(changed_spec)
                baseline_scores = {key: metrics["models"][key] for key in ("dummy", "decision_tree")}
                second = assess(changed_plan, changed_spec, 1, baseline_scores)
                r0_score = metrics["models"][metrics["candidate"]]["macro_f1"]["mean"]
                r1_score = second[0]["models"][second[0]["candidate"]]["macro_f1"]["mean"]
                # Adopt refinement when round 0 failed the gate OR when round 1 passes and improves Macro-F1
                if not decision["gate_passed"] or (second[3]["gate_passed"] and r1_score >= r0_score):
                    metrics, model, oof, decision = second
                    plan, specification = changed_plan, changed_spec

        if decision["gate_passed"] and decision["action"] != "accept":
            decision = {
                **decision,
                "action": "accept",
                "reasons": [*decision["reasons"], "Retained a gate-passing candidate within the refinement limit."],
            }
        elif not decision["gate_passed"]:
            results = metrics["models"]
            floor = results["decision_tree"]["macro_f1"]["mean"]
            eligible = [
                name
                for name in ("decision_tree", "dummy")
                if classes_pass_gate(results[name], MIN_GATE_SUPPORT)
                and (name == "decision_tree" or results[name]["macro_f1"]["mean"] > floor)
            ]
            if not eligible:
                raise ValueError("The evaluation gate rejected all measured models; no model was promoted")
            winner = max(eligible, key=lambda name: results[name]["macro_f1"]["mean"])
            metrics["rejected_candidate"] = metrics["candidate"]
            metrics["candidate"], metrics["candidate_imbalance"] = winner, "none"
            plan = reference_plan(profile, plan["id_column"], plan.get("excluded_leakage"))
            specification = {"family": winner, "imbalance": "none"}
            model, oof = reference_models, reference_oof
            decision = {
                **decision,
                "action": "fall_back_to",
                "family": winner,
                "promoted_gate_passed": True,
                "reasons": [*decision["reasons"], f"Selected the best eligible same-fold baseline ({winner})."],
            }

        metrics["decision"] = decision
        metrics["refinement"] = log["evaluation_rounds"]
        log["metrics"] = metrics
        log["feature_summary"]["dropped_columns"] = {
            name: spec["reason"] for name, spec in plan["columns"].items() if spec["transform"] == "drop"
        }
        with stage("oof"):
            oof[metrics["candidate"]].to_csv(run_dir / "oof_predictions.csv", index_label="source_index")
        print(metrics_table(metrics), flush=True)

        if args.mode == "full":
            with stage("refit"):
                base_pipe = build_model(plan, specification, features, profile)
                thresh_info = metrics.get("threshold_tuning")
                try:
                    from threadpoolctl import threadpool_limits
                    ctx = threadpool_limits(limits=4)
                except ImportError:
                    from contextlib import nullcontext
                    ctx = nullcontext()
                with ctx:
                    if thresh_info and thresh_info.get("adopted"):
                        fitted_model = PostHocDecisionClassifier(
                            base_pipe,
                            temperature=thresh_info["temperature"],
                            multipliers=thresh_info["multipliers"],
                        ).fit(features, labels)
                    else:
                        fitted_model = base_pipe.fit(features, labels)
        else:
            fitted_model = model[metrics["candidate"]]

        avail_cpus = cost.snapshot()["logical_cpus_available"]
        cost.cpu_cores = _infer_worker_threads(fitted_model, specification["family"], avail_cpus)

        out = args.out.resolve()
        log["output_dir"] = str(out)
        if args.test is not None:
            with stage("predictions"):
                out.mkdir(parents=True, exist_ok=True)
                test = read_features_csv(args.test, plan)
                log["predictions"] = write_predictions(out / "predictions.csv", fitted_model, test, plan)
                print(
                    f"Wrote {log['predictions']['rows']:,} predictions "
                    f"({log['predictions']['validator']} CSV validation).",
                    flush=True,
                )

        def make_package():
            description = packager_agent(
                {**request, "plan": plan, "metrics": metrics, "cost": cost.snapshot()},
                ask,
            )
            validate_package(description)
            log["agents"]["packager"] = description["agent"]
            return description

        def test_project():
            with stage("pytest"):
                subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=out, check=True)

        def make_demo_package():
            with cost.stage("packager_llm"):
                return make_package()

        overlap = args.mode == "demo" and args.force_model == "lgbm_default" and ask is not None
        package = None
        try:
            with stage("package"):
                if not overlap:
                    package = make_package()
                render_project(out, fitted_model, plan)
            if overlap:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    draft = executor.submit(make_demo_package)
                    test_project()
                    package = draft.result()
            else:
                test_project()
        finally:
            if "packager_llm" in cost.stages:
                log["stage_seconds"]["packager_llm"] = cost.stages["packager_llm"]["wall_seconds"]
            log["cost"] = cost.snapshot()
            if package is not None:
                write_project_report(out, plan, metrics, package, log["cost"])
        return out

    print(f"Run log: {log_path}", flush=True)
    try:
        key = None if args.no_llm else ("mock" if args.mock_llm else load_key())
        log["llm_mode"] = (
            "mock"
            if key == "mock"
            else "enabled"
            if key
            else ("disabled" if args.no_llm else "credential_missing")
        )
        log["llm_health"] = "ok" if key else log["llm_mode"]
        try:
            out = execute(key)
        except RestartWithoutLLM:
            log["discarded_llm_rounds"] = log["evaluation_rounds"]
            log["evaluation_rounds"] = []
            log["agents"] = {}
            for name in tuple(cost.stages):
                cost.stages[f"discarded_{name}"] = cost.stages.pop(name)
                log["stage_seconds"][f"discarded_{name}"] = log["stage_seconds"].pop(name)
            out = execute(None)
        log["status"] = "passed"
    except Exception as exc:
        log["status"] = "failed"
        log["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if "cost" not in log:
            log["cost"] = cost.snapshot()
        cost.close()
        log["wall_seconds"] = log["cost"]["wall_seconds"]
        modes = log["agents"]
        details = {}
        for agent, mode in modes.items():
            reasons = [
                event["reason"]
                for event in log["agent_events"]
                if event["agent"] == agent and event["outcome"] == "fallback"
            ]
            entry = {"mode": mode}
            if mode == "fallback":
                entry["reason"] = (
                    log["llm_health_reason"]
                    if log.get("llm_health") == "failed"
                    else reasons[-1]
                    if reasons
                    else {
                        "disabled": "Disabled by --no-llm",
                        "credential_missing": "OpenRouter credential unavailable",
                    }.get(log["llm_mode"], "The LLM recommendation could not be used")
                )
            details[agent] = entry
        log["agent_summary"] = details
        if log.get("llm_health") == "failed":
            reason = log["llm_health_reason"]
            print(
                f"WARNING: LLM agents did not run: {reason.rstrip('.')}. All decisions are deterministic fallbacks.",
                flush=True,
            )
        for agent, entry in details.items():
            why = f" ({entry['reason']})" if "reason" in entry else ""
            print(f"{agent}: {entry['mode']}{why}", flush=True)
        write_json(log_path, log)
    print(f"Completed {args.mode} mode in {log['wall_seconds']:.2f} s. Output: {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to input training CSV")
    parser.add_argument("--target", help="Target column name (auto-inferred when omitted)")
    parser.add_argument("--test", type=Path, help="Optional held-out features CSV for predictions")
    parser.add_argument("--docs", type=Path, help="Optional data dictionary Markdown/text file")
    parser.add_argument("--no-llm", action="store_true", help="Run deterministic heuristics without LLM API calls")
    parser.add_argument("--mock-llm", action="store_true", help="Run offline mock LLM exercising Pydantic schemas")
    parser.add_argument("--tune", action="store_true", help="Enable time-bounded Optuna TPE hyperparameter tuning")
    parser.add_argument(
        "--tune-thresholds",
        action="store_true",
        help="Enable LOFO temperature calibration and regularized class-multiplier tuning",
    )
    parser.add_argument("--force-model", choices=["lgbm_default", *MODEL_FAMILIES], help="Force a candidate recipe")
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Measure LightGBM, HistGB, and their blend on one shared grouped CV split",
    )
    parser.add_argument("--mode", choices=MODE_BUDGET_SECONDS, default="full")
    parser.add_argument("--out", type=Path, default=Path("output_model_project"))
    args = parser.parse_args()
    if args.compare_models and (args.mode != "full" or not args.no_llm or args.force_model):
        parser.error("--compare-models requires --mode full --no-llm without --force-model")
    run(args)


if __name__ == "__main__":
    main()
