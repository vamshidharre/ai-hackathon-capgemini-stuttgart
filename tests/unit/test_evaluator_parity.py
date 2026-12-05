"""Our metrics must match the organiser's official stdlib scorer (baseline/evaluate.py) exactly."""
import subprocess
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from automl import evaluator
from automl.evaluator import compute_metrics

EVALUATE = Path(__file__).resolve().parents[2] / "data" / "baseline" / "evaluate.py"


@pytest.mark.skipif(not EVALUATE.is_file(), reason="organiser package not present in ./data")
def test_parity_with_official_evaluate(tmp_path):
    rng = np.random.default_rng(0)
    labels = np.array([f"C{i:02d}" for i in range(6)])
    y = labels[rng.choice(6, 500, p=[.5, .2, .15, .1, .04, .01])]
    p = np.where(rng.random(500) < 0.8, y, labels[rng.integers(0, 6, 500)])
    p[:3] = "C99"                                       # label never seen in truth: counts in macro like evaluate.py
    ids = [f"R{i}" for i in range(500)]
    pd.DataFrame({"row_id": ids, "contact": y}).to_csv(tmp_path / "t.csv", index=False)
    pd.DataFrame({"row_id": ids, "contact": p}).to_csv(tmp_path / "p.csv", index=False)
    subprocess.run([sys.executable, str(EVALUATE), "--y-true", str(tmp_path / "t.csv"), "--y-pred",
                    str(tmp_path / "p.csv"), "--json-out", str(tmp_path / "m.json")], check=True, capture_output=True)
    off = json.loads((tmp_path / "m.json").read_text())
    ours = compute_metrics(y, p)
    for k in ("macro_f1", "balanced_accuracy", "weighted_f1", "accuracy"):
        assert abs(getattr(ours, k) - off[k]) < 1e-5, (k, getattr(ours, k), off[k])


def test_test_pred_distribution_flags_missing_rare_class():
    d = evaluator.test_pred_distribution(["a"] * 95 + ["b"] * 5, {"a": 900, "b": 50, "c": 50}, 100)
    assert d["per_class"]["c"] == {"predicted": 0, "expected": 5.0}
    assert d["max_abs_log_ratio"] > 1
