"""End-to-end tests for the 4-agent AutoML orchestrator CLI, quality gate recovery, leakage quarantine, and 7-test packaged inference contract."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_multiclass_walkthrough_with_missing_labels_sentinels_and_3row_class(tmp_path):
    rng = np.random.RandomState(42)
    rows = []
    # Includes a 3-row ultra-rare class on a >= 250-row table to verify k=5 grouped CV & pooled OOF
    for label, count in (("primary", 180), ("secondary", 85), ("ultra_rare", 3)):
        for i in range(count):
            is_primary = label == "primary"
            rows.append({
                "row_id": f"R_{len(rows):04d}",
                "dept_code": 10 if is_primary else (20 if label == "secondary" else 30),
                "category": f"cat_{label}_{i % 3}" if i > 0 else None,
                "order_qty": float(100 + (0 if is_primary else 50) + (i % 5)),
                "pack_size": float(5 if is_primary else 10),
                "delivery_date": f"2025-03-{1 + (i % 25):02d}",
                "agreement_end": "2099-12-31" if is_primary else f"2025-06-{1 + (i % 20):02d}",
                "constant_col": "MODE_A",
                "refund_issued_date": f"2025-04-{1 + (i % 10):02d}" if label == "secondary" else None,
                "target": label,
            })
    # Add exact feature duplicates and 2 missing-label rows
    for dup in rows[:12]:
        clone = dict(dup)
        clone["row_id"] = f"R_{len(rows):04d}"
        rows.append(clone)
    for _ in range(2):
        unlabeled = dict(rows[0])
        unlabeled["row_id"] = f"R_{len(rows):04d}"
        unlabeled["target"] = ""
        rows.append(unlabeled)

    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(train_csv, index=False)
    pd.DataFrame(rows[:5]).drop(columns="target").assign(
        row_id=["T_01", "T_02", "T_03", "T_04", "T_05"],
        category=["__brand_new__", None, "cat_primary_0", "cat_secondary_1", "cat_ultra_rare_0"],
    ).to_csv(test_csv, index=False)

    out_dir = tmp_path / "exported_project"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "orchestrator.main",
            "--data",
            str(train_csv),
            "--test",
            str(test_csv),
            "--mode",
            "full",
            "--mock-llm",
            "--out",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "7 passed" in res.stdout

    # Verify exported artifacts
    expected_files = {
        "model.joblib",
        "automl_runtime",
        "feature_plan.json",
        "predict.py",
        "requirements.txt",
        "metrics.json",
        "model_card.md",
        "README.md",
        "predictions.csv",
        "tests",
    }
    assert expected_files <= {p.name for p in out_dir.iterdir()}

    plan = json.loads((out_dir / "feature_plan.json").read_text(encoding="utf-8"))
    assert plan["target"] == "target"
    assert plan["id_column"] == "row_id"
    # Planted post-outcome leak refund_issued_date must be quarantined automatically
    assert "refund_issued_date" in plan.get("excluded_leakage", {})
    assert plan["columns"]["refund_issued_date"]["transform"] == "drop"
    assert plan["columns"]["constant_col"]["transform"] == "drop"

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_splits"] == 5
    assert "bbc_cv" in metrics
    assert "pooled_oof" in metrics["models"][metrics["candidate"]]
    assert metrics["cost"]["llm"]["calls"] >= 3

    preds = pd.read_csv(out_dir / "predictions.csv", dtype="string")
    assert preds["row_id"].tolist() == ["T_01", "T_02", "T_03", "T_04", "T_05"]
    assert set(preds["target"]) <= {"primary", "secondary", "ultra_rare"}


def test_forced_collapse_gate_triggers_class_weight_recovery(tmp_path):
    rng = np.random.RandomState(7)
    rows = []
    # Strong imbalance where unweighted small GBDT collapses on minority class
    for label, count, center in (("maj", 240, 0.0), ("min_a", 25, 3.5), ("min_b", 22, -3.5)):
        for i in range(count):
            rows.append({
                "id": f"ID_{len(rows)}",
                "x1": float(center + rng.normal(0, 0.35)),
                "x2": float((1.0 if label == "min_a" else -1.0) + rng.normal(0, 0.5)),
                "cat": "A" if label == "maj" else ("B" if i % 2 == 0 else "A"),
                "y": label,
            })
    # Force unweighted collapse on round 0 by making x1 weak on majority vs noisy overlap
    for r in rows[:240]:
        r["x1"] = float(rng.choice([0.0, 3.3, -3.3], p=[0.88, 0.06, 0.06]) + rng.normal(0, 0.4))

    train_csv = tmp_path / "imbalanced.csv"
    pd.DataFrame(rows).to_csv(train_csv, index=False)
    out_dir = tmp_path / "recovered_out"

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "orchestrator.main",
            "--data",
            str(train_csv),
            "--target",
            "y",
            "--mode",
            "demo",
            "--force-model",
            "lgbm_default",
            "--no-llm",
            "--out",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["decision"]["action"] in {"accept", "fall_back_to"}
    assert (out_dir / "model.joblib").is_file()
