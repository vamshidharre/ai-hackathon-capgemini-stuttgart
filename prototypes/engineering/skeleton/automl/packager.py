"""Render the generated, standalone inference project from templates and verify it with pytest.

output/<dataset>_<run_id>/
  model.joblib  predict.py  requirements.txt  metrics.json  model_card.md  README.md
  submission.csv (if --test)  sample_input.csv (20 rows, features only, for tests)
  automl/__init__.py  automl/runtime/{__init__,features,ensemble}.py   <- copied, needed to unpickle
  tests/test_inference.py
"""
from __future__ import annotations

import importlib.metadata as md
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from .contracts import PackageResult, Profile, Strategy, TrainResult

TEMPLATES = Path(__file__).parent / "templates"
RUNTIME = Path(__file__).parent / "runtime"
PINNED = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib")


def render(template: str, **ctx) -> str:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, keep_trailing_newline=True)
    env.filters["py"] = repr   # Python literals in .py templates (tojson would emit null/true -> NameError)
    return env.get_template(template).render(**ctx)


def pinned_requirements() -> str:
    lines = []
    for p in PINNED:
        try:
            lines.append(f"{p}=={md.version(p)}")
        except md.PackageNotFoundError:
            pass
    return "\n".join(lines + ["pytest"]) + "\n"


def build_project(project_dir: Path, result: TrainResult, profile: Profile, strategy: Strategy,
                  train_df: pd.DataFrame, test_path: Path | None, model_card_extra: str = "") -> list[str]:
    project_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(result.model_path, project_dir / "model.joblib")
    rt = project_dir / "automl" / "runtime"
    rt.mkdir(parents=True, exist_ok=True)
    (project_dir / "automl" / "__init__.py").write_text("")
    for f in RUNTIME.glob("*.py"):  # only .py, never __pycache__
        shutil.copy2(f, rt / f.name)
    feats = [c for c in train_df.columns if c != profile.target.name]
    train_df[feats].head(20).to_csv(project_dir / "sample_input.csv", index=False)
    ctx = dict(profile=profile, strategy=strategy, result=result, target=profile.target.name,
               id_col=profile.id_column, extra=model_card_extra)
    (project_dir / "predict.py").write_text(render("predict.py.j2", **ctx))
    (project_dir / "model_card.md").write_text(render("model_card.md.j2", **ctx))
    (project_dir / "requirements.txt").write_text(pinned_requirements())
    (project_dir / "metrics.json").write_text(result.oof_metrics.model_dump_json(indent=2))
    (project_dir / "tests").mkdir(exist_ok=True)
    (project_dir / "tests" / "test_inference.py").write_text(render("test_inference.py.j2", **ctx))
    if test_path is not None:  # same code path as the user will use -> submission.csv
        subprocess.run([sys.executable, "predict.py", "--input", str(Path(test_path).resolve()),
                        "--output", "submission.csv"], cwd=project_dir, check=True, capture_output=True, timeout=300)
    return sorted(str(p.relative_to(project_dir)) for p in project_dir.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts)


def run_generated_tests(project_dir: Path, timeout_s: float = 120) -> tuple[bool, str]:
    t = time.perf_counter()
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"],
                           cwd=project_dir, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False, f"pytest timeout after {timeout_s}s"
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    return r.returncode == 0, f"{last} [{time.perf_counter() - t:.1f}s]"


def package(project_dir: Path, result: TrainResult, profile: Profile, strategy: Strategy,
            train_df: pd.DataFrame, test_path: Path | None, run_tests: bool = True) -> PackageResult:
    files = build_project(project_dir, result, profile, strategy, train_df, test_path)
    ok, summ = run_generated_tests(project_dir) if run_tests else (True, "skipped")
    sub = project_dir / "submission.csv"
    return PackageResult(project_dir=str(project_dir), files=files,
                         submission_path=str(sub) if sub.is_file() else None, tests_passed=ok, tests_summary=summ)
