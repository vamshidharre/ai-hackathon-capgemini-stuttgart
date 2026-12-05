"""Generated inference tests. Identical for every project; parameterised by metadata.json
and tests/data/sample_input.csv + tests/data/expected_predictions.csv (golden outputs
written at packaging time by the training environment)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import predict as P  # noqa: E402
from automl_runtime import SchemaError  # noqa: E402

META = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
SCHEMA = META["input_schema"]                      # {column: kind}
FEATURES = list(SCHEMA)
TARGET = META["target"]
ID = META.get("id_column")
CLASSES = set(META["classes"])
DATA = ROOT / "tests" / "data"
LATENCY_BUDGET_S_PER_1K = float(META.get("latency_budget_s_per_1k_rows", 2.0))


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return P.read_csv(DATA / "sample_input.csv")


@pytest.fixture(scope="module")
def expected() -> pd.DataFrame:
    return pd.read_csv(DATA / "expected_predictions.csv", dtype=str)


def _labels(df):
    return P.predict(df)[TARGET].tolist()


# ------------------------------------------------------------------ contract
def test_model_loads_and_matches_metadata():
    m = P.load_model()
    assert list(m.feature_columns) == FEATURES
    assert set(m.classes_) == CLASSES
    assert m.target == TARGET


def test_environment_versions_match_training():
    diffs = {}
    for pkg, v in META["versions"].items():
        try:
            if version(pkg) != v:
                diffs[pkg] = (v, version(pkg))
        except PackageNotFoundError:
            diffs[pkg] = (v, None)
    if diffs:  # golden test below is the hard check; this only explains failures
        warnings.warn(f"package versions differ from training env: {diffs}")


def test_golden_predictions_reproduce(sample, expected):
    out = P.predict(sample, return_proba=True)
    assert out[TARGET].astype(str).tolist() == expected[TARGET].tolist()
    pcols = [c for c in expected.columns if c.startswith("proba_")]
    np.testing.assert_allclose(out[pcols].to_numpy(float), expected[pcols].to_numpy(float), atol=1e-6)


def test_output_schema_rowcount_and_ids(sample):
    out = P.predict(sample)
    if ID and ID in sample.columns:
        assert list(out.columns) == [ID, TARGET]
        assert out[ID].tolist() == sample[ID].tolist()
    else:
        assert list(out.columns) == ["row_index", TARGET]
    assert len(out) == len(sample)
    assert out[TARGET].notna().all()


def test_labels_subset_of_training_labels(sample):
    assert set(_labels(sample)) <= CLASSES


def test_probabilities_valid(sample):
    p = P.load_model().predict_proba(sample)
    assert p.shape == (len(sample), len(CLASSES))
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------- robustness
def test_missing_required_column_raises_clear_error(sample):
    col = FEATURES[0]
    with pytest.raises(SchemaError, match=re.escape(col)):
        P.predict(sample.drop(columns=[col]))


def test_extra_column_is_ignored(sample):
    extra = sample.assign(zz_unexpected_extra="foo")
    with pytest.warns(UserWarning, match="extra column"):
        assert _labels(extra) == _labels(sample)


def test_column_order_is_irrelevant(sample):
    shuffled = sample[list(reversed(sample.columns))]
    assert _labels(shuffled) == _labels(sample)


def test_unseen_categories_do_not_crash(sample):
    df = sample.copy()
    for c, kind in SCHEMA.items():
        if kind == "categorical":
            df[c] = "__never_seen_value__"
    assert set(_labels(df)) <= CLASSES


def test_all_missing_row(sample):
    row = pd.DataFrame({c: [np.nan] for c in sample.columns})
    if ID and ID in row.columns:
        row[ID] = "nan_row"
    assert set(_labels(row)) <= CLASSES


def test_garbage_in_numeric_and_date_columns(sample):
    df = sample.head(20).copy()
    for c, kind in SCHEMA.items():
        if kind in ("numeric", "date"):
            df[c] = "not-a-value"
    assert len(_labels(df)) == 20


def test_typed_dataframe_equals_string_dataframe(sample):
    typed = sample.copy()
    for c, kind in SCHEMA.items():
        if kind == "numeric":
            typed[c] = pd.to_numeric(typed[c], errors="coerce")
    assert _labels(typed) == _labels(sample)


def test_single_row_and_empty_input(sample):
    assert len(_labels(sample.head(1))) == 1
    empty = P.predict(sample.head(0))
    assert len(empty) == 0 and TARGET in empty.columns


def test_deterministic(sample):
    a = P.predict(sample, return_proba=True)
    b = P.predict(sample, return_proba=True)
    pd.testing.assert_frame_equal(a, b)


def test_latency_per_1k_rows(sample):
    big = pd.concat([sample] * (1000 // max(len(sample), 1) + 1), ignore_index=True).head(1000)
    P.predict(big.head(10))  # warm-up (model load)
    t0 = time.perf_counter()
    P.predict(big)
    dt = time.perf_counter() - t0
    assert dt < LATENCY_BUDGET_S_PER_1K, f"{dt:.2f}s per 1k rows > budget {LATENCY_BUDGET_S_PER_1K}s"


# ----------------------------------------------------------------------- CLI
def test_cli_end_to_end(tmp_path):
    out = tmp_path / "preds.csv"
    r = subprocess.run([sys.executable, str(ROOT / "predict.py"), "--input",
                        str(DATA / "sample_input.csv"), "--output", str(out)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out, dtype=str)
    assert len(df) == len(pd.read_csv(DATA / "sample_input.csv")) and TARGET in df.columns


def test_cli_missing_column_exit_code_2(tmp_path, sample):
    bad = tmp_path / "bad.csv"
    sample.drop(columns=[FEATURES[0]]).to_csv(bad, index=False)
    r = subprocess.run([sys.executable, str(ROOT / "predict.py"), "--input", str(bad),
                        "--output", str(tmp_path / "x.csv")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and FEATURES[0] in r.stderr
