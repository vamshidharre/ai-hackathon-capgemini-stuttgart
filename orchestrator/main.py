"""Profile, evaluate, and package a tabular classification pipeline."""

import argparse
import subprocess
import sys
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import uuid4

import pandas as pd

from automl_runtime.prediction import read_features_csv
from orchestrator.agents import (
    evaluator_agent,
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
from orchestrator.config import MODE_BUDGET_SECONDS
from orchestrator.cost import CostTracker
from orchestrator.llm import agent_request, load_key, residency_samples
from orchestrator.tools.cross_validate import build_model, cross_validate
from orchestrator.tools.profile_table import profile_table
from orchestrator.tools.render_project import metrics_table, render_project, write_json, write_project_report
from orchestrator.tools.write_predictions import write_predictions


def run(args):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True)
    log_path = run_dir / "run_log.json"
    log = {
        "run_id": run_id, "mode": args.mode, "budget_seconds": MODE_BUDGET_SECONDS[args.mode],
        "stage_seconds": {}, "agents": {},
        "agent_events": [], "evaluation_rounds": [],
    }
    cost = CostTracker()

    @contextmanager
    def stage(name):
        try:
            with cost.stage(name):
                yield
        finally:
            log["stage_seconds"][name] = cost.stages[name]["wall_seconds"]
            write_json(log_path, log)

    print(f"Run log: {log_path}", flush=True)
    try:
        key = None if args.no_llm else load_key()
        log["llm_mode"] = "enabled" if key else ("disabled" if args.no_llm else "credential_missing")
        with stage("profile"):
            table = pd.read_csv(args.data, low_memory=False)
            if table.empty or (args.target is not None and args.target not in table):
                raise ValueError("Training CSV requires rows and the supplied target must exist")
            dictionary = args.docs.read_text(encoding="utf-8-sig") if args.docs and key else ""
            ask = partial(
                agent_request, key=key, cost=cost, samples=residency_samples(table, dictionary),
                events=log["agent_events"],
            ) if key else None
            profile = profile_table(table, args.target)
            plan = profiler_agent(profile, ask, dictionary)
            log["agent_events"].extend(
                {"agent": "profiler", "outcome": "item_rejected", "reason": reason}
                for reason in plan.get("rejected", [])
            )
            target = plan["target"]
            if target is None:
                raise ValueError("Specify --target when the profiler cannot infer a label column")
            if args.target is None:
                profile = profile_table(table, target)
            labels = table[target].astype("string")
            if labels.isna().any() or labels.str.strip().eq("").any():
                raise ValueError("Training labels must be nonempty")
            write_json(run_dir / "profile.json", profile)
            validate_feature_plan(plan, profile)
            log["agents"]["profiler"] = plan["agent"]

            support = labels.value_counts()
            too_rare = support[support < 2].index
            if len(too_rare):
                warnings.warn(f"Excluded {len(too_rare)} class(es) with fewer than two rows.", stacklevel=2)
            retained = ~labels.isin(too_rare)
            labels = labels.loc[retained].astype(str)
            if labels.nunique() < 2:
                raise ValueError("Training requires at least two classes with two or more rows each")
            features = table.loc[retained].drop(columns=target)

        with stage("model_selection"):
            class_sizes = labels.value_counts()
            request = {
                "mode": args.mode, "rows": len(labels), "classes": len(class_sizes),
                "imbalance_ratio": round(class_sizes.max() / class_sizes.min(), 2),
                "smallest_class": int(class_sizes.min()), "features": features.shape[1],
                "cores": cost.snapshot()["logical_cpus_available"], "budget_seconds": MODE_BUDGET_SECONDS[args.mode],
            }
            specification = modeler_agent(request, ask)
            log["agents"]["modeler"] = specification["agent"]
            if args.force_model == "lgbm_default":
                log["modeler_recommendation"] = specification
                specification = model_spec(args.mode, imbalance="none", agent=specification["agent"],
                                           reason="Forced unweighted LightGBM for the collapse demonstration")
            validate_model_spec(specification)

        def assess(selected_plan, spec, round_number, baselines=None):
            suffix = "_refinement" if round_number else ""
            with stage(f"cross_validate{suffix}"):
                scores, fitted, held_out = cross_validate(
                    features, labels, profile, selected_plan, spec, args.mode, baselines,
                )
            with stage(f"evaluate{suffix}"):
                advice = evaluator_agent(scores, ask, selected_plan, round_number)
                validate_decision(advice)
                log["agents"]["evaluator"] = advice["agent"]
                macro_f1 = scores["models"][scores["candidate"]]["macro_f1"]["mean"]
                entry = {
                    "round": round_number, "model": spec["family"], "imbalance": spec["imbalance"],
                    "macro_f1": macro_f1, "model_reason": spec["reason"], **advice,
                }
                log["evaluation_rounds"].append(entry)
                gate = "passed" if advice["gate_passed"] else "failed"
                print(f"Round {round_number + 1}: {spec['family']} ({spec['imbalance']}), "
                      f"macro-F1 {macro_f1:.4f}, gate {gate}, action {advice['action']} "
                      f"({advice['agent']})", flush=True)
            return scores, fitted, held_out, advice

        metrics, model, oof, decision = assess(plan, specification, 0)
        if decision["action"] != "accept":
            changed_plan, changed_spec = refine_candidate(plan, specification, decision, args.mode)
            if decision["action"] == "fall_back_to" and decision["family"] == "lgbm":
                changed_plan = fallback_profile(profile)
            changes_model = any(changed_spec[key] != specification[key] for key in ("family", "params"))
            changes_features = any(changed_plan.get(key, {}) != plan.get(key, {}) for key in ("columns", "derived"))
            if changes_model or changes_features:
                validate_feature_plan(changed_plan, profile)
                validate_model_spec(changed_spec)
                baseline_scores = {key: metrics["models"][key] for key in ("dummy", "decision_tree")}
                second = assess(changed_plan, changed_spec, 1, baseline_scores)
                if second[3]["gate_passed"] or not decision["gate_passed"]:
                    metrics, model, oof, decision = second
                    plan, specification = changed_plan, changed_spec
        if decision["gate_passed"] and decision["action"] != "accept":
            decision = {**decision, "action": "accept",
                        "reasons": [*decision["reasons"], "Retained a gate-passing candidate within the refinement limit."]}
        elif not decision["gate_passed"]:
            fallback = model_spec(args.mode)
            if specification["family"] != fallback["family"] or specification["params"] != fallback["params"]:
                raise ValueError("Both evaluation rounds failed the hard gate; no candidate was promoted")
            decision = {**decision, "action": "fall_back_to", "family": "lgbm",
                        "reasons": [*decision["reasons"], "Packaged the fixed fallback with its failed gate recorded."]}
        metrics["decision"] = decision
        metrics["refinement"] = log["evaluation_rounds"]
        log["metrics"] = metrics
        with stage("oof"):
            oof.to_csv(run_dir / "oof_predictions.csv", index_label="source_index")
        print(metrics_table(metrics), flush=True)

        if args.mode == "full":
            with stage("refit"):
                model = build_model(plan, specification).fit(features, labels)
        classifier = model.named_steps["classifier"]
        if specification["family"] == "lightgbm":
            cost.cpu_cores = classifier.booster_.params["num_threads"]
        elif specification["family"] == "candidate_tree":
            cost.cpu_cores = 1
        out = args.out.resolve()
        if args.test is not None:
            with stage("predictions"):
                out.mkdir(parents=True, exist_ok=True)
                test = read_features_csv(args.test, plan)
                log["predictions"] = write_predictions(out / "predictions.csv", model, test, plan)
                print(f"Wrote {log['predictions']['rows']:,} predictions "
                      f"({log['predictions']['validator']} CSV validation).", flush=True)
        with stage("package"):
            package = packager_agent({**request, "plan": plan, "metrics": metrics, "cost": cost.snapshot()}, ask)
            validate_package(package)
            log["agents"]["packager"] = package["agent"]
            render_project(out, model, plan)
        try:
            with stage("pytest"):
                subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=out, check=True)
        finally:
            log["cost"] = cost.snapshot()
            write_project_report(out, plan, metrics, package, log["cost"])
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
        write_json(log_path, log)
    print(f"Completed {args.mode} mode in {log['wall_seconds']:.2f} s. Output: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--docs", type=Path, help="Optional data dictionary for the profiler")
    parser.add_argument("--no-llm", action="store_true", help="Use deterministic agents without network calls")
    parser.add_argument("--force-model", choices=["lgbm_default"], help="Force the unweighted LightGBM demo candidate")
    parser.add_argument("--mode", choices=MODE_BUDGET_SECONDS, default="full")
    parser.add_argument("--out", type=Path, default=Path("output_model_project"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
