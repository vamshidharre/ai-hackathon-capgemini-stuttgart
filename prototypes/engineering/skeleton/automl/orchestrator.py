"""Stage runner / run-state machine.

    INIT -> LOAD -> PROFILE -> STRATEGIZE -> TRAIN -> REVIEW --accept--> PACKAGE -> VERIFY -> DONE
                                                 ^          |refine (max 1, budget>=90s)
                                                 +-- REFINE <+
Failure transitions:
    LOAD/PROFILE InputError            -> FAILED (exit 3)
    STRATEGIZE  LLM off/error/invalid  -> policy.default_strategy (fallback, continue)
    TRAIN       candidate error/timeout-> candidate skipped; none left -> safe-mode DecisionTree (degraded)
    TRAIN       nothing at all works   -> FAILED (exit 4)
    REVIEW      LLM off/error          -> policy.default_review
    REFINE      any error              -> keep previous TrainResult (fallback)
    PACKAGE     error                  -> retry once without submission/model-card extras, else FAILED (exit 1)
    VERIFY      generated pytest fails -> DONE but degraded (exit 5)
Every transition is an event in log.jsonl; summary.md + cost.json are written in `finally` (also on failure).
"""
from __future__ import annotations

import random
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import agents, io_utils, packager, policy, profiler, report, trainer
from .budget import Budget, search_row_cap
from .config import Settings
from .contracts import ColumnKind, Metrics, PackageResult, Profile, Review, RunSummary, Strategy, TrainResult
from .llm import LLMClient
from .runlog import RunContext, available_ram_mb, env_info, file_sha256, make_run_id

EXIT_OK, EXIT_INTERNAL, EXIT_USAGE, EXIT_INPUT, EXIT_NO_MODEL, EXIT_DEGRADED = 0, 1, 2, 3, 4, 5


NoModelError = trainer.NoModelError


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_llm(s: Settings) -> LLMClient:
    return LLMClient(provider=s.llm_provider, model=s.llm_model, api_key=s.llm_api_key, base_url=s.llm_base_url,
                     timeout_s=s.llm_timeout_s, max_calls=s.llm_max_calls, max_tokens_total=s.llm_max_tokens,
                     cache_dir=(s.runs_dir / ".cache" / "llm") if s.llm_cache else None)


def fb_params_from(strategy: Strategy, profile: Profile) -> dict:
    dates = [c.name for c in profile.columns if c.kind == ColumnKind.datetime and c.name not in strategy.drop_columns]
    return dict(drop_columns=strategy.drop_columns, date_columns=dates,
                categorical_columns=strategy.categorical_columns, date_diffs=strategy.features.date_diffs,
                missing_indicators=strategy.features.missing_indicators,
                frequency_encoding=strategy.features.frequency_encoding)


def build_train_data(df: pd.DataFrame, profile: Profile, strategy: Strategy, seed: int) -> trainer.TrainData:
    y_all = df[profile.target.name]
    df = df.loc[y_all.notna()]                                   # rows with missing target are dropped (logged)
    X = df.drop(columns=[profile.target.name])
    y, labels = trainer.encode_target(df[profile.target.name])
    groups = None
    if strategy.group_duplicates:
        feat = [c for c in X.columns if c != profile.id_column]
        groups = pd.util.hash_pandas_object(X[feat], index=False).to_numpy()
    return trainer.TrainData(X=X, y=y, labels=labels, groups=groups, target=profile.target.name,
                             id_column=profile.id_column)


def run(s: Settings) -> RunSummary:
    seed_everything(s.seed)
    dataset = Path(s.train).stem if s.train else "data"
    run_id = s.run_id or make_run_id(dataset)
    ctx = RunContext.create(Path(s.runs_dir), run_id, s.seed, quiet=s.quiet)
    budget = Budget(total_s=float(s.budget_s))
    llm = make_llm(s)
    ctx.write("config.json", s.redacted())
    ctx.write("env.json", env_info())
    ctx.event("run_start", budget_s=s.budget_s, seed=s.seed, llm_provider=s.llm_provider)
    status, exit_code, err = "success", EXIT_OK, None
    profile: Profile | None = None
    strategy: Strategy | None = None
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
            cap = search_row_cap(profile.n_rows, profile.n_cols, available_ram_mb(), s.mem_fraction, s.max_search_rows)
            default = policy.default_strategy(profile, budget.remaining(), s.cv_folds, cap)
            ctx.write("strategy.default.json", default)
            strategy = agents.run_strategist(profile, default, llm, ctx)
            ctx.write("strategy.json", strategy)
        with ctx.stage("train"):
            data = build_train_data(tr.df, profile, strategy, s.seed)
            result = trainer.train(data, strategy, fb_params_from(strategy, profile), budget, ctx.run_dir,
                                   s.seed, s.n_jobs, log=ctx.event)
            ctx.write("train_result.json", result)
        with ctx.stage("review"):
            review: Review = agents.run_reviewer(result, strategy, profile, budget.remaining(), llm, ctx)
            ctx.write("review.json", review)
        if review.decision == "refine" and s.refine and budget.remaining_for("train") > 90:
            with ctx.stage("refine"):
                try:
                    strategy2 = _apply_review(strategy, review)
                    r2 = trainer.train(data, strategy2, fb_params_from(strategy2, profile), budget, ctx.run_dir,
                                       s.seed, s.n_jobs, log=ctx.event)
                    if r2.oof_metrics.macro_f1 > result.oof_metrics.macro_f1:
                        ctx.decision("refine", "adopted", "orchestrator",
                                     f"{result.oof_metrics.macro_f1:.4f}->{r2.oof_metrics.macro_f1:.4f}")
                        result, strategy = r2, strategy2
                        ctx.write("train_result.json", result)
                    else:
                        ctx.decision("refine", "discarded", "orchestrator", "no improvement")
                except Exception as e:  # noqa: BLE001
                    ctx.fallback("refine", f"{type(e).__name__}: {e}")
        with ctx.stage("package"):
            proj = Path(s.out_dir) / f"{dataset}_{run_id}"
            pkg = packager.package(proj, result, profile, strategy, tr.df, Path(s.test) if s.test else None,
                                   run_tests=not s.skip_tests)
            ctx.write("package.json", pkg)
        if result.safe_mode or not pkg.tests_passed:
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
        (ctx.run_dir / "summary.md").write_text(report.render_summary(ctx.run_dir, summary, error=err))
        ctx.event("run_end", status=status, exit_code=exit_code, error=err)
    return summary


def _apply_review(strategy: Strategy, review: Review) -> Strategy:
    upd: dict = {}
    if "drop_columns" in review.refine_actions and review.drop_columns:
        upd["drop_columns"] = sorted(set(strategy.drop_columns) | set(review.drop_columns))
    if "disable_class_scaling" in review.refine_actions:
        upd["class_scaling"] = False
    if "more_trials" in review.refine_actions:
        upd["models"] = [m.model_copy(update={"n_trials": min(200, max(10, m.n_trials * 2))}) for m in strategy.models]
    return strategy.model_copy(update=upd)
