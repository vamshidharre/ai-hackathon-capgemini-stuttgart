"""PACKAGER stage: fitted AutoMLModel + run artifacts -> self-contained, tested project.

Contract:
    build_project(model, out_dir, *, metrics, train_df, test_df=None, run_info=None) -> dict (packaging_report)
Guarantees (checked before returning):
    * out_dir runs in a fresh interpreter with ONLY out_dir on sys.path (python -I)
    * generated pytest suite passes, else report["ok"] is False (orchestrator decides)
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import packages_distributions, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined

import automl_runtime

TEMPLATE_DIR = Path(__file__).parent / "templates" / "project"
RUNTIME_DIR = Path(automl_runtime.__file__).parent
SAMPLE_ROWS = 200
ALWAYS_PIN = ["numpy", "pandas", "scikit-learn", "scipy", "joblib"]
# model libraries are pinned only if model.joblib actually imports them; transitive deps are left to pip
MODEL_LIBS = {"lightgbm", "xgboost", "catboost"}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _runtime_versions(out_dir: Path) -> dict[str, str]:
    """Load model.joblib in a FRESH isolated interpreter and record which distributions
    it actually imports -> exact pins (generic: works for lightgbm/xgboost/catboost/...)."""
    code = (
        "import sys,json; sys.path.insert(0, sys.argv[1]); before=set(sys.modules);"
        "import joblib; joblib.load(sys.argv[1]+'/model.joblib');"
        "new={m.split('.')[0] for m in set(sys.modules)-before};"
        "assert 'automl' not in new, 'model.joblib references the automl orchestration package; move the class into automl_runtime';"
        "print(json.dumps(sorted(new)))"
    )
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(out_dir)], capture_output=True,
                       text=True, timeout=300, env=_clean_env())
    if r.returncode != 0:
        raise RuntimeError(f"model.joblib does not load in isolation:\n{r.stderr[-2000:]}")
    mods = json.loads(r.stdout.strip().splitlines()[-1])
    dist_map = packages_distributions()
    dists = set(ALWAYS_PIN)
    for m in mods:
        for d in dist_map.get(m, []):
            if d.lower() in MODEL_LIBS:
                dists.add(d)
    out = {}
    for d in sorted(dists, key=str.lower):
        try:
            out[d] = version(d)
        except Exception:
            pass
    return out


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "2")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _sample(train_df: pd.DataFrame, target: str, n: int, seed: int) -> pd.DataFrame:
    """Up to n rows, at least one per class (golden test covers every label)."""
    first = train_df.groupby(target, sort=True).head(1)
    rest = train_df.drop(index=first.index)
    k = max(0, min(n - len(first), len(rest)))
    return pd.concat([first, rest.sample(n=k, random_state=seed)]).drop(columns=[target])


def build_project(model, out_dir, *, metrics: dict, train_df: pd.DataFrame,
                  test_df: pd.DataFrame | None = None, run_info: dict | None = None,
                  run_tests: bool = True, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    run_info = dict(run_info or {})
    out = Path(out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "tests" / "data").mkdir(parents=True)

    # 1. code: static files + vendored runtime package (same import path as at training time)
    for f in ["predict.py", "serve.py", "pytest.ini", "tests/test_inference.py"]:
        shutil.copy2(TEMPLATE_DIR / f, out / f)
    shutil.copytree(RUNTIME_DIR, out / "automl_runtime",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # 2. model
    joblib.dump(model, out / "model.joblib", compress=3)
    versions = _runtime_versions(out)

    # 3. metadata (single source of truth for predict.py + tests)
    feats = model.pipeline.named_steps["features"]
    meta = {
        "target": model.target,
        "id_column": model.id_column,
        "classes": [str(c) for c in model.classes_],
        "input_schema": {c: feats.kinds_[c] for c in model.feature_columns},
        "dropped_columns": feats.dropped_,
        "n_model_inputs": int(len(feats.get_feature_names_out())),
        "versions": versions,
        "python_version": platform.python_version(),
        "latency_budget_s_per_1k_rows": run_info.get("latency_budget_s_per_1k_rows", 2.0),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_info.get("run_id", "manual"),
        "automl_version": automl_runtime.__version__,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 4. golden sample + expected predictions (string-typed, exactly as predict.read_csv sees it)
    sample = _sample(train_df, model.target, SAMPLE_ROWS, seed)
    sample.to_csv(out / "tests/data/sample_input.csv", index=False)
    sample_str = pd.read_csv(out / "tests/data/sample_input.csv", dtype=str, keep_default_na=True)
    proba = model.predict_proba(sample_str)
    exp = pd.DataFrame({model.target: model.classes_[proba.argmax(1)]})
    for j, c in enumerate(model.classes_):
        exp[f"proba_{c}"] = np.round(proba[:, j], 10)
    exp.to_csv(out / "tests/data/expected_predictions.csv", index=False)

    # 5. submission for the provided test file
    if test_df is not None:
        labels = model.predict(test_df)
        idcol = model.id_column if model.id_column in test_df.columns else None
        sub = pd.DataFrame({idcol or "row_index": test_df[idcol].to_numpy() if idcol else np.arange(len(test_df)),
                            model.target: labels})
        sub.to_csv(out / "submission.csv", index=False)

    # 6. metrics.json + rendered docs
    sha = _sha256(out / "model.joblib")
    metrics = {**metrics, "model_sha256": sha, "versions": versions}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), undefined=StrictUndefined,
                      keep_trailing_newline=True, trim_blocks=False)
    ctx = {
        **metrics, **meta,
        "project_name": run_info.get("project_name", out.name),
        "model_summary": metrics.get("model_summary", type(model.pipeline[-1]).__name__),
        "n_features": len(model.feature_columns),
        "n_engineered": meta["n_model_inputs"],
        "dropped": meta["dropped_columns"],
        "has_submission": test_df is not None,
        "n_tests": 18,
        "model_sha256": sha,
    }
    for name in ["README.md", "model_card.md", "requirements.txt"]:
        (out / name).write_text(env.get_template(name + ".j2").render(**ctx), encoding="utf-8")

    # 7. manifest + self-test in a fresh, isolated interpreter
    report = {"out_dir": str(out), "model_sha256": sha, "versions": versions,
              "model_size_mb": round((out / "model.joblib").stat().st_size / 1e6, 2)}
    if run_tests:
        t1 = time.perf_counter()
        r = subprocess.run([sys.executable, "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider",
                            f"--junitxml={out}/.pytest_report.xml"], cwd=out, capture_output=True,
                           text=True, timeout=900, env=_clean_env())
        report["pytest_returncode"] = r.returncode
        report["pytest_summary"] = (r.stdout.strip().splitlines() or [""])[-1]
        report["pytest_s"] = round(time.perf_counter() - t1, 1)
        if r.returncode != 0:
            report["pytest_tail"] = r.stdout[-3000:]
        (out / ".pytest_report.xml").unlink(missing_ok=True)
    report["ok"] = report.get("pytest_returncode", 0) == 0
    report["package_s"] = round(time.perf_counter() - t0, 1)
    for pc in list(out.rglob("__pycache__")):
        shutil.rmtree(pc, ignore_errors=True)
    manifest = {str(p.relative_to(out)): _sha256(p) for p in sorted(out.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    shutil.rmtree(out / "__pycache__", ignore_errors=True)
    return report
