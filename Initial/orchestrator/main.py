"""Profile, evaluate, and package a tabular classification pipeline."""

import argparse
import subprocess
import sys
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from automl_runtime.prediction import read_features_csv
from orchestrator.agents import (
    evaluator_agent,
    modeler_agent,
    packager_agent,
    profiler_agent,
    validate_decision,
    validate_feature_plan,
    validate_model_spec,
    validate_package,
)
from orchestrator.config import MODE_BUDGET_SECONDS
from orchestrator.cost import CostTracker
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
        with stage("profile"):
            table = pd.read_csv(args.data, low_memory=False)
            if table.empty or args.target not in table:
                raise ValueError(f"Training CSV requires rows and a target column named {args.target!r}")
            labels = table[args.target].astype("string")
            if labels.isna().any() or labels.str.strip().eq("").any():
                raise ValueError("Training labels must be nonempty")
            profile = profile_table(table, args.target)
            write_json(run_dir / "profile.json", profile)
            plan = profiler_agent(profile)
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
            features = table.loc[retained].drop(columns=args.target)

        with stage("cross_validate"):
            request = {"mode": args.mode}
            specification = modeler_agent(request)
            validate_model_spec(specification)
            log["agents"]["modeler"] = specification["agent"]
            metrics, model, oof = cross_validate(features, labels, profile, plan, specification, args.mode)
            oof.to_csv(run_dir / "oof_predictions.csv", index_label="source_index")
        with stage("evaluate"):
            decision = evaluator_agent(metrics)
            validate_decision(decision)
            log["agents"]["evaluator"] = decision["agent"]
            metrics["decision"] = decision
            log["metrics"] = metrics
            print(metrics_table(metrics), flush=True)
            if decision["action"] == "fall_back_to":
                print("Gate fell back to the already evaluated balanced LightGBM. "
                      + " ".join(decision["reasons"]), flush=True)

        if args.mode == "full":
            with stage("refit"):
                model = build_model(plan, specification).fit(features, labels)
        cost.cpu_cores = model.named_steps["classifier"].booster_.params["num_threads"]
        out = args.out.resolve()
        if args.test is not None:
            with stage("predictions"):
                out.mkdir(parents=True, exist_ok=True)
                test = read_features_csv(args.test, plan)
                log["predictions"] = write_predictions(out / "predictions.csv", model, test, plan)
                print(f"Wrote {log['predictions']['rows']:,} predictions "
                      f"({log['predictions']['validator']} CSV validation).", flush=True)
        with stage("package"):
            package = packager_agent(request)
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
    parser.add_argument("--target", required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--docs", type=Path, help="Reserved for a data dictionary")
    parser.add_argument("--mode", choices=MODE_BUDGET_SECONDS, default="full")
    parser.add_argument("--out", type=Path, default=Path("output_model_project"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
