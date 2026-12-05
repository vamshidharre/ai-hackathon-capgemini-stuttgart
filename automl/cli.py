"""CLI: python -m automl {run,predict,report,profile,doctor}

Exit codes: 0 ok | 1 internal error | 2 usage error (argparse) | 3 input/data error |
            4 no valid model | 5 finished degraded (safe-mode model or generated tests failed) | 130 Ctrl-C
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--runs-dir", dest="runs_dir", type=Path, default=None, help="default: runs/")
    p.add_argument("--quiet", action="store_true", default=None)
    p.add_argument("--env-file", dest="env_file", type=Path, default=Path(".env"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="automl", description="Agentic AutoML for tabular classification")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="profile -> strategize -> train -> review -> package")
    r.add_argument("--train", type=Path, required=True)
    r.add_argument("--test", type=Path, default=None, help="optional: writes submission.csv")
    r.add_argument("--target", default=None, help="default: auto-detect")
    r.add_argument("--id-col", dest="id_col", default=None, help="default: auto-detect")
    r.add_argument("--budget", dest="budget_s", type=int, default=None, help="wall-clock seconds (default 600)")
    r.add_argument("--seed", type=int, default=None, help="default 42")
    r.add_argument("--n-jobs", dest="n_jobs", type=int, default=None, help="threads (default 2)")
    r.add_argument("--folds", dest="cv_folds", type=int, default=None, help="max CV folds (default 5)")
    r.add_argument("--out-dir", dest="out_dir", type=Path, default=None, help="default: output/")
    r.add_argument("--run-id", dest="run_id", default=None)
    r.add_argument("--llm", dest="llm_provider", default=None,
                   choices=["none", "openrouter", "openai", "anthropic", "opencode", "mock"], help="default from env: none")
    r.add_argument("--llm-model", dest="llm_model", default=None)
    r.add_argument("--no-llm", action="store_true", help="force deterministic policy (same as --llm none)")
    r.add_argument("--no-refine", dest="refine", action="store_false", default=None)
    r.add_argument("--skip-tests", dest="skip_tests", action="store_true", default=None)
    _common(r)

    p = sub.add_parser("predict", help="predict with a generated project or run")
    p.add_argument("--model", type=Path, required=True, help="output/<project>/ or runs/<id>/model.joblib")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("predictions.csv"))

    rp = sub.add_parser("report", help="print summary.md of a run, or leaderboard of all runs")
    rp.add_argument("run_id", nargs="?", default=None)
    _common(rp)

    pr = sub.add_parser("profile", help="profile only (no training, < 5 s); prints profile.json")
    pr.add_argument("--train", type=Path, required=True)
    pr.add_argument("--target", default=None)
    pr.add_argument("--test", type=Path, default=None)

    sub.add_parser("doctor", help="check python, packages, threads, RAM, LLM config (no secrets printed)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "run":
            from .config import load_settings
            from .orchestrator import run
            cli = {k: v for k, v in vars(args).items() if k not in {"cmd", "env_file", "no_llm"} and v is not None}
            if args.no_llm:
                cli["llm_provider"] = "none"
            s = load_settings(cli, args.env_file)
            summary = run(s)
            print(json.dumps({"run_id": summary.run_id, "status": summary.status,
                              "macro_f1": summary.metrics.macro_f1 if summary.metrics else None,
                              "project_dir": summary.project_dir, "wall_s": summary.wall_seconds}))
            return summary.exit_code
        if args.cmd == "predict":
            return _predict(args.model, args.input, args.output)
        if args.cmd == "report":
            from .report import leaderboard
            runs = args.runs_dir or Path("runs")
            if args.run_id:
                f = runs / args.run_id / "summary.md"
                if not f.is_file():
                    print(f"no such run: {f}", file=sys.stderr)
                    return 3
                print(f.read_text(encoding="utf-8"))
            else:
                print(leaderboard(runs))
            return 0
        if args.cmd == "profile":
            from . import io_utils, profiler
            from .runlog import file_sha256
            tr = io_utils.read_csv_robust(args.train)
            te = io_utils.read_csv_robust(args.test) if args.test else None
            tgt = io_utils.detect_target(tr.df, te.df if te else None, args.target)
            prof = profiler.profile_dataframe(tr.df, tgt, io_utils.detect_id(tr.df, tgt, None),
                                              dataset_name=args.train.stem, file_sha256=file_sha256(args.train),
                                              sep=tr.sep, encoding=tr.encoding, test=te.df if te else None)
            print(prof.model_dump_json(indent=1))
            return 0
        if args.cmd == "doctor":
            from .runlog import env_info
            from .config import load_settings
            s = load_settings({})
            print(json.dumps({**env_info(), "llm_provider": s.llm_provider, "llm_model": s.llm_model,
                              "llm_key_present": bool(s.llm_api_key)}, indent=1))
            return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001
        from .io_utils import InputError
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 3 if isinstance(e, InputError) else 1
    return 2


def _predict(model: Path, inp: Path, out: Path) -> int:
    import joblib
    from .io_utils import read_csv_robust
    mp = model / "model.joblib" if model.is_dir() else model
    m = joblib.load(mp)
    df = read_csv_robust(inp).df
    preds = m.predict(df.drop(columns=[m.target], errors="ignore"))
    import pandas as pd
    idc = m.id_column if m.id_column in df.columns else None
    ids = df[idc] if idc else pd.Series(range(len(df)), name="row_index")
    pd.DataFrame({ids.name: ids.to_numpy(), m.target: preds}).to_csv(out, index=False)
    print(f"wrote {len(df)} predictions to {out}")
    return 0
