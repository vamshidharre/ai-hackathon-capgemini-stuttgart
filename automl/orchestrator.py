"""Stage runner / run-state machine (IMPLEMENTATION_PLAN.md §3.1).

    LOAD -> PROFILE -> STRATEGIZE -> TRAIN -> EVALUATE -> REVIEW (-> REFINE once) -> PACKAGE -> FINALLY
Failure transitions:
    LOAD/PROFILE InputError            -> FAILED (exit 3)
    STRATEGIZE  LLM off/error/invalid  -> policy.default_strategy (fallback, continue)
    TRAIN       candidate error/timeout-> candidate skipped; nothing beats Dummy -> FAILED (exit 4)
    REVIEW      LLM off/error          -> policy.default_review
    REFINE      any error / no gain    -> keep previous result
    PACKAGE     generated tests fail   -> DONE but degraded (exit 5), artifacts still written
summary.md, cost.json, run_summary.json are always written in `finally`.
"""
from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import agents, evaluator, io_utils, packager, policy, profiler, report, splitting, trainer
from .budget import Budget
from .config import Settings
from .contracts import PackageResult, Profile, Review, RunSummary, Strategy, TrainResult
from .llm import LLMClient
from .runlog import RunContext, env_info, file_sha256, make_run_id

EXIT_OK, EXIT_INTERNAL, EXIT_USAGE, EXIT_INPUT, EXIT_NO_MODEL, EXIT_DEGRADED = 0, 1, 2, 3, 4, 5
NoModelError = trainer.NoModelError


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_llm(s: Settings) -> LLMClient:
    return LLMClient(provider=s.llm_provider, model=s.llm_model, api_key=s.llm_api_key, base_url=s.llm_base_url,
                     timeout_s=s.llm_timeout_s, max_calls=s.llm_max_calls, max_tokens_total=s.llm_max_tokens,
                     effort=s.llm_effort,
                     cache_dir=(s.runs_dir / ".cache" / "llm") if s.llm_cache else None)


def build_train_data(df: pd.DataFrame, profile: Profile, strategy: Strategy, test: pd.DataFrame | None,
                     ctx: RunContext) -> tuple[trainer.TrainData, dict]:
    target = profile.target.name
    keep = df[target].notna()
    if (~keep).any():
        ctx.event("warning", msg=f"dropped {int((~keep).sum())} rows with missing target")
    df = df.loc[keep].reset_index(drop=True)
    X = df.drop(columns=[target])
    y, labels = trainer.encode_target(df[target])
    groups, info = (None, {"scheme": "none"})
    if strategy.group_duplicates:
        groups, info = splitting.choose_groups(X, y, test, profile, exclude=[profile.id_column, *strategy.drop_columns])
    return trainer.TrainData(X=X, y=y, labels=labels, groups=groups, target=target, id_column=profile.id_column,
                             group_scheme=info["scheme"]), info


def build_metrics(s: Settings, dataset: str, run_id: str, profile: Profile, strategy: Strategy, result: TrainResult,
                  art: trainer.TrainArtifacts, data: trainer.TrainData, split_info: dict, test_df: pd.DataFrame | None,
                  ctx: RunContext, review: Review | None) -> dict:
    m = result.oof_metrics
    cost = ctx.cost()
    cand = [{"name": c.model, "macro_f1": round(c.cv_metrics.macro_f1, 4),
             "balanced_accuracy": round(c.cv_metrics.balanced_accuracy, 4),
             "score": round(trainer.score(c.cv_metrics), 4), "fit_s": round(c.fit_seconds, 1),
             "folds": len(c.fold_scores), "status": c.status, "error": c.error} for c in result.candidates]
    test_dist = None
    if test_df is not None:
        test_dist = evaluator.test_pred_distribution(art.model.predict(test_df), profile.target.class_counts,
                                                     len(test_df))
    decisions = [{"agent": d.get("what", "orchestrator"), "decision": str(d.get("value"))[:160],
                  "reason": f"{d.get('source', '')}: {d.get('reason', '')}"[:200]} for d in ctx.decisions]
    if strategy.drop_columns:
        decisions.append({"agent": "strategy", "decision": f"dropped {len(strategy.drop_columns)} column(s)",
                          "reason": "; ".join(f"{c}={strategy.drop_reasons.get(c, '?')}" for c in strategy.drop_columns)[:300]})
    limitations = []
    if split_info.get("scheme") != "split_signature":
        limitations.append("CV groups only exact duplicate rows; if the deployment population contains new entity "
                           "groups, expect a lower score than the CV estimate")
    if result.safe_mode:
        limitations.append("fallback model (DecisionTree) shipped: boosted candidates did not beat it")
    return {
        "schema_version": "1.0", "dataset": dataset, "run_id": run_id,
        "task_type": profile.target.task, "target": profile.target.name, "classes": data.labels,
        "primary_metric": "macro_f1",
        "cv": {"scheme": result.cv_scheme, "group_scheme": split_info.get("scheme"), "n_splits": result.n_splits,
               "macro_f1": m.macro_f1, "balanced_accuracy": m.balanced_accuracy, "weighted_f1": m.weighted_f1,
               "accuracy": m.accuracy, "macro_fpr": m.macro_fpr,
               "macro_f1_std": float(np.std(result.fold_macro_f1)) if result.fold_macro_f1 else 0.0,
               "fold_macro_f1": [round(x, 4) for x in result.fold_macro_f1],
               "dup_aware_macro_f1": split_info.get("dup_aware_macro_f1"),
               "test_mix_estimate": split_info.get("test_mix_estimate")},
        "per_class": m.per_class, "fpr": {k: v["fpr"] for k, v in m.per_class.items()}, "macro_fpr": m.macro_fpr,
        "baselines": [{"name": "dummy_prior", "macro_f1": result.baseline_metrics["dummy"].macro_f1,
                       "balanced_accuracy": result.baseline_metrics["dummy"].balanced_accuracy},
                      {"name": "decision_tree_d20", "macro_f1": result.baseline_metrics["dtree"].macro_f1,
                       "balanced_accuracy": result.baseline_metrics["dtree"].balanced_accuracy}],
        "candidates": cand, "model_summary": result.model_summary, "ensemble_members": result.ensemble_members,
        "n_model_inputs": result.n_model_inputs,
        "split_signature": split_info.get("signature"),
        "test_pred_distribution": test_dist,
        "data": {"n_rows": profile.n_rows, "n_columns": profile.n_cols,
                 "n_duplicate_rows": profile.n_duplicate_feature_rows,
                 "class_counts": profile.target.class_counts},
        "runtime": {"total_s": round(ctx.elapsed(), 1), "stages": cost["compute"]["stage_seconds"]},
        "llm": {"provider": s.llm_provider, "model": s.llm_model, "calls": cost["llm"]["calls"],
                "tokens_in": cost["llm"].get("input_tokens", 0), "tokens_out": cost["llm"].get("output_tokens", 0),
                "cost_usd": cost["llm"]["usd"], "fallback_used": bool(ctx.fallbacks)},
        "strategy": {"source": strategy.source, "drop_columns": strategy.drop_columns,
                     "imbalance": strategy.imbalance, "rationale": strategy.rationale[:400]},
        "review": review.model_dump() if review else None,
        "decisions": decisions, "limitations": limitations, "seed": s.seed,
        "python_version": platform.python_version(),
    }


def validate_submission(sub: Path, test_path: Path, train_path: Path, id_col: str, target: str,
                        evaluate_py: Path | None) -> dict:
    cmd = [sys.executable, "-m", "automl.validate_submission", "--submission", str(sub), "--test", str(test_path),
           "--train", str(train_path), "--id", id_col, "--target", target]
    if evaluate_py and evaluate_py.is_file():
        cmd += ["--evaluate", str(evaluate_py)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=Path(__file__).resolve().parents[1])
    try:
        out = json.loads(r.stdout)
    except json.JSONDecodeError:
        out = {"valid": False, "errors": [r.stderr[-500:]]}
    out["returncode"] = r.returncode
    return out


def find_official_evaluate(train_path: Path) -> Path | None:
    """The organiser package ships baseline/evaluate.py next to data/; use it for a parser check if present."""
    for base in [train_path.resolve().parent, *train_path.resolve().parents[:3]]:
        p = base / "baseline" / "evaluate.py"
        if p.is_file():
            return p
    return None


GENERIC_NAMES = {"train", "data", "dataset", "training", "input", "datasets", ""}


def dataset_name(train: Path, target: str | None) -> str:
    """train.csv in data/data/ -> use the first non-generic name among stem, parent dirs, else the target."""
    for cand in [train.stem, train.parent.name, train.parent.parent.name]:
        if cand.lower() not in GENERIC_NAMES:
            return cand
    return target or "dataset"


def run(s: Settings) -> RunSummary:
    seed_everything(s.seed)
    dataset = dataset_name(Path(s.train), s.target) if s.train else "dataset"
    run_id = s.run_id or make_run_id(dataset)
    ctx = RunContext.create(Path(s.runs_dir), run_id, s.seed, quiet=s.quiet)
    budget = Budget(total_s=float(s.budget_s))
    llm = make_llm(s)
    ctx.write("config.json", s.redacted())
    ctx.write("env.json", env_info())
    ctx.event("run_start", budget_s=s.budget_s, seed=s.seed, llm_provider=s.llm_provider)
    status, exit_code, err = "success", EXIT_OK, None
    result: TrainResult | None = None
    pkg: PackageResult | None = None
    try:
        with ctx.stage("load"):
            tr = io_utils.read_csv_robust(Path(s.train))
            te = io_utils.read_csv_robust(Path(s.test)) if s.test else None
            target = io_utils.detect_target(tr.df, te.df if te else None, s.target)
            id_col = io_utils.detect_id(tr.df, target, s.id_col)
            ctx.decision("target", target, "user" if s.target else "auto")
            ctx.decision("id_column", id_col, "user" if s.id_col else "auto")
        with ctx.stage("profile"):
            profile = profiler.profile_dataframe(tr.df, target, id_col, dataset_name=dataset,
                                                 file_sha256=file_sha256(Path(s.train)), sep=tr.sep,
                                                 encoding=tr.encoding, test=te.df if te else None)
            ctx.write("profile.json", profile)
        with ctx.stage("strategize"):
            default = policy.default_strategy(profile, budget.remaining(), s.cv_folds)
            ctx.write("strategy.default.json", default)
            strategy = agents.run_strategist(profile, default, llm, ctx)
            ctx.write("strategy.json", strategy)
        with ctx.stage("train"):
            data, split_info = build_train_data(tr.df, profile, strategy, te.df if te else None, ctx)
            ctx.write("split_info.json", {k: v for k, v in split_info.items() if not k.startswith("_")})
            result, art = trainer.train(data, strategy, budget, ctx.run_dir, s.seed, s.n_jobs, log=ctx.event)
            ctx.write("train_result.json", result)
        with ctx.stage("evaluate"):
            split_info.update(splitting.extra_estimates(data, result, art, te.df if te else None, split_info,
                                                        budget, s.seed, s.n_jobs, log=ctx.event))
        with ctx.stage("review"):
            review: Review = agents.run_reviewer(result, strategy, profile, budget.remaining(), llm, ctx)
            ctx.write("review.json", review)
        if (review.decision == "refine" and s.refine and (review.drop_columns or review.imbalance)
                and budget.remaining_for("train") > 1.3 * result.train_seconds + 60):
            with ctx.stage("refine"):
                try:
                    upd: dict = {}
                    if review.drop_columns:
                        upd["drop_columns"] = sorted(set(strategy.drop_columns) | set(review.drop_columns))
                    if review.imbalance:
                        upd["imbalance"] = review.imbalance
                    strategy2 = strategy.model_copy(update=upd)
                    data2, info2 = build_train_data(tr.df, profile, strategy2, te.df if te else None, ctx)
                    run_dir2 = ctx.run_dir / "refine"
                    run_dir2.mkdir(exist_ok=True)
                    r2, art2 = trainer.train(data2, strategy2, budget, run_dir2, s.seed, s.n_jobs, log=ctx.event)
                    gain = trainer.score(r2.oof_metrics) - trainer.score(result.oof_metrics)
                    std = float(np.std(result.fold_macro_f1)) if result.fold_macro_f1 else 0.0
                    if gain >= max(0.003, 0.5 * std):
                        ctx.decision("refine", "adopted", "orchestrator", f"score +{gain:.4f}")
                        result, art, strategy, data, split_info = r2, art2, strategy2, data2, {**split_info, **info2}
                        ctx.write("train_result.json", result)
                    else:
                        ctx.decision("refine", "reverted", "orchestrator", f"gain {gain:+.4f} below gate")
                except Exception as e:  # noqa: BLE001
                    ctx.fallback("refine", f"{type(e).__name__}: {e}")
        with ctx.stage("package"):
            metrics = build_metrics(s, dataset, run_id, profile, strategy, result, art, data, split_info,
                                    te.df if te else None, ctx, review)
            ctx.write("metrics.json", metrics)
            proj = Path(s.out_dir) / f"{dataset}_{run_id}"
            rep = packager.build_project(art.model, proj, metrics=metrics, train_df=tr.df,
                                         test_df=te.df if te else None,
                                         run_info={"run_id": run_id, "project_name": f"{dataset} classifier"},
                                         run_tests=not s.skip_tests, seed=s.seed)
            ctx.write("package_report.json", rep)
            sub = proj / "submission.csv"
            sub_check = None
            if te is not None and id_col and id_col in te.df.columns and sub.is_file():
                sub_check = validate_submission(sub, Path(s.test), Path(s.train), id_col, target,
                                                find_official_evaluate(Path(s.train)))
                ctx.write("submission_check.json", sub_check)
                ctx.event("metric", name="submission_check", valid=sub_check.get("valid"))
            tests_ok = bool(rep.get("ok")) or s.skip_tests
            pkg = PackageResult(project_dir=str(proj), files=sorted(p.name for p in proj.iterdir()),
                                submission_path=str(sub) if sub.is_file() else None, tests_passed=tests_ok,
                                tests_summary=rep.get("pytest_summary", "skipped"))
            ctx.write("package.json", pkg)
        if result.safe_mode or not pkg.tests_passed or (sub_check is not None and not sub_check.get("valid")):
            status, exit_code = "degraded", EXIT_DEGRADED
    except io_utils.InputError as e:
        status, exit_code, err = "failed", EXIT_INPUT, str(e)
    except NoModelError as e:
        status, exit_code, err = "failed", EXIT_NO_MODEL, str(e)
    except KeyboardInterrupt:
        status, exit_code, err = "failed", 130, "interrupted"
    except Exception as e:  # noqa: BLE001
        status, exit_code, err = "failed", EXIT_INTERNAL, f"{type(e).__name__}: {e}"
        ctx.event("error", level="ERROR", traceback=traceback.format_exc()[-3000:])
    finally:
        cost = ctx.cost()
        ctx.write("cost.json", cost)
        summary = RunSummary(
            run_id=run_id, status=status, exit_code=exit_code, stages=cost["compute"]["stage_seconds"],
            fallbacks=ctx.fallbacks, metrics=result.oof_metrics if result else None,
            llm_calls=cost["llm"]["calls"], llm_tokens=cost["llm"]["total_tokens"], llm_usd=cost["llm"]["usd"],
            wall_seconds=cost["compute"]["wall_s"], project_dir=pkg.project_dir if pkg else None)
        ctx.write("run_summary.json", summary)
        (ctx.run_dir / "summary.md").write_text(report.render_summary(ctx.run_dir, summary, error=err), encoding="utf-8")
        ctx.event("run_end", status=status, exit_code=exit_code, error=err)
    return summary
