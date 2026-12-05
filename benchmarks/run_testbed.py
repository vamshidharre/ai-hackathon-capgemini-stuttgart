"""Reusability proof: the SAME command on several datasets, zero code changes.

    python -m benchmarks.run_testbed [--datasets breast_cancer,wine,...] [--budget 120] [--with-case] [--llm none|mock]

For every dataset: run `python -m automl run`, then check exit code, beat Dummy and DecisionTree on the same
folds, generated project tests green, and (where hidden labels exist) score the submission with the stdlib
scorer. Writes runs/testbed_summary.md and runs/testbed_summary.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from sklearn.metrics import balanced_accuracy_score, f1_score

from benchmarks.testbed import load

REPO = Path(__file__).resolve().parents[1]
DEFAULT = ["breast_cancer", "wine", "iris", "digits", "messy", "messy_leak", "messy_post"]


def run_one(name: str, budget: int, llm: str, runs_dir: Path, out_dir: Path) -> dict:
    ds = load(name)
    run_id = f"testbed-{name}-{time.strftime('%H%M%S')}"
    cmd = [sys.executable, "-m", "automl", "run", "--train", str(ds.train_csv), "--test", str(ds.test_csv),
           "--target", ds.target, "--budget", str(budget), "--runs-dir", str(runs_dir), "--out-dir", str(out_dir),
           "--run-id", run_id, "--quiet"]
    cmd += ["--no-llm"] if llm == "none" else ["--llm", llm]
    if ds.id_column:
        cmd += ["--id-col", ds.id_column]
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=budget * 3 + 300)
    wall = time.perf_counter() - t
    row: dict = {"dataset": name, "exit": r.returncode, "wall_s": round(wall, 1)}
    try:
        m = json.loads((runs_dir / run_id / "metrics.json").read_text(encoding="utf-8"))
        pkg = json.loads((runs_dir / run_id / "package.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        row["error"] = (r.stderr or r.stdout)[-400:]
        return row
    b = {x["name"]: x["macro_f1"] for x in m["baselines"]}
    row.update({
        "rows": m["data"]["n_rows"], "classes": len(m["classes"]), "cv_scheme": m["cv"]["scheme"],
        "cv_macro_f1": round(m["cv"]["macro_f1"], 4), "dummy": round(b["dummy_prior"], 4),
        "dtree": round(b["decision_tree_d20"], 4), "model": m["model_summary"],
        "beats_dummy": m["cv"]["macro_f1"] > b["dummy_prior"], "beats_dtree": m["cv"]["macro_f1"] >= b["decision_tree_d20"],
        "tests": pkg["tests_summary"], "tests_ok": pkg["tests_passed"],
        "dropped": m["strategy"]["drop_columns"], "llm_calls": m["llm"]["calls"],
    })
    if ds.labels_csv and pkg.get("submission_path"):
        import pandas as pd
        sub = pd.read_csv(pkg["submission_path"], dtype=str)
        lab = pd.read_csv(ds.labels_csv, dtype=str)
        j = lab.merge(sub, on=lab.columns[0], suffixes=("_true", "_pred"))
        yt, yp = j[f"{ds.target}_true"], j[f"{ds.target}_pred"]
        row["holdout_macro_f1"] = round(float(f1_score(yt, yp, average="macro")), 4)
        row["holdout_bal_acc"] = round(float(balanced_accuracy_score(yt, yp)), 4)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DEFAULT))
    ap.add_argument("--budget", type=int, default=120)
    ap.add_argument("--with-case", action="store_true")
    ap.add_argument("--llm", default="none")
    ap.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    ap.add_argument("--out-dir", type=Path, default=REPO / "output")
    a = ap.parse_args()
    names = [n for n in a.datasets.split(",") if n] + (["case"] if a.with_case else [])
    rows = []
    for n in names:
        row = run_one(n, 900 if n == "case" else a.budget, a.llm, a.runs_dir, a.out_dir)
        rows.append(row)
        print(json.dumps(row), flush=True)
    a.runs_dir.mkdir(parents=True, exist_ok=True)
    (a.runs_dir / "testbed_summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    lines = ["# Reusability test bed (same command, zero code changes)", "",
             "| dataset | rows | classes | exit | CV scheme | CV macro-F1 | Dummy | DecisionTree | hold-out macro-F1 | "
             "generated tests | dropped | wall s |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r.get('rows', '')} | {r.get('classes', '')} | {r['exit']} | "
                     f"{r.get('cv_scheme', '')} | {r.get('cv_macro_f1', '')} | {r.get('dummy', '')} | {r.get('dtree', '')} | "
                     f"{r.get('holdout_macro_f1', '–')} | {r.get('tests', r.get('error', ''))} | "
                     f"{', '.join(r.get('dropped', []))} | {r['wall_s']} |")
    ok = all(r["exit"] == 0 and r.get("tests_ok") and r.get("beats_dummy") for r in rows)
    lines += ["", f"**All green:** {'yes' if ok else 'NO'}"]
    (a.runs_dir / "testbed_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
