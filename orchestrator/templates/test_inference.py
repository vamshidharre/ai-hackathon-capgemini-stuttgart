"""Automated inference contract tests verified on every exported AutoML project."""

import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from automl_runtime.prediction import read_features_csv  # noqa: E402

SAMPLE = PROJECT / "tests" / "sample.csv"


def _prep_step(pipeline):
    steps = getattr(pipeline, "named_steps", {})
    if "features" in steps:
        return steps["features"]
    inner = getattr(pipeline, "estimator_", None)
    return inner.named_steps["features"]


@pytest.fixture(scope="module")
def saved_pipeline():
    return joblib.load(PROJECT / "model.joblib")


@pytest.fixture
def sample():
    plan = json.loads((PROJECT / "feature_plan.json").read_text(encoding="utf-8"))
    return read_features_csv(SAMPLE, plan)


def test_schema_and_predictions(saved_pipeline, sample):
    preparation = _prep_step(saved_pipeline)
    required = preparation.input_columns_
    assert [name for name in sample if name in required] == required
    with pytest.raises(ValueError, match="Missing required feature columns"):
        saved_pipeline.predict(sample.drop(columns=required[0]))
    predictions = saved_pipeline.predict(sample)
    assert len(predictions) == len(sample)
    assert set(predictions) <= set(saved_pipeline.classes_)


def test_unseen_category_and_missing_value(saved_pipeline, sample):
    preparation = _prep_step(saved_pipeline)
    missing_column = preparation.input_columns_[0]
    mutated = sample.copy()
    mutated.loc[1, missing_column] = None
    if preparation.categories_:
        column, categories = next(iter(preparation.categories_.items()))
        unseen = "__unseen_value__"
        while unseen in categories:
            unseen += "_"
        mutated[column] = mutated[column].astype("string")
        mutated.loc[0, column] = unseen
        assert pd.isna(preparation.transform(mutated).loc[0, column])
    predictions = saved_pipeline.predict(mutated)
    assert len(predictions) == len(mutated)
    assert set(predictions) <= set(saved_pipeline.classes_)


def test_all_missing_row_resilience(saved_pipeline, sample):
    preparation = _prep_step(saved_pipeline)
    mutated = sample.copy()
    for col in preparation.input_columns_:
        mutated.loc[0, col] = None
    probs = saved_pipeline.predict_proba(mutated)
    assert probs.shape == (len(mutated), len(saved_pipeline.classes_))
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_column_permutation_and_extra_column_invariance(saved_pipeline, sample):
    base_probs = saved_pipeline.predict_proba(sample)
    permuted = sample.iloc[:, ::-1].copy()
    permuted["__unexpected_extra_column__"] = "ignored"
    perm_probs = saved_pipeline.predict_proba(permuted)
    assert np.allclose(base_probs, perm_probs, atol=1e-7)


def test_single_row_vs_batch_parity(saved_pipeline, sample):
    batch_probs = saved_pipeline.predict_proba(sample)
    single_probs = saved_pipeline.predict_proba(sample.iloc[[0]])
    assert np.allclose(single_probs[0], batch_probs[0], atol=1e-7)


def test_batch_latency_budget(saved_pipeline, sample):
    reps = max(1, (1000 // max(len(sample), 1)) + 1)
    batch = pd.concat([sample] * reps, ignore_index=True).iloc[:1000].copy()
    # Warm call + timed 1,000-row CPU batch inference
    saved_pipeline.predict(sample)
    t0 = time.perf_counter()
    preds = saved_pipeline.predict(batch)
    elapsed = time.perf_counter() - t0
    assert len(preds) == len(batch)
    assert elapsed < 3.0, f"1,000-row batch inference took {elapsed:.2f}s (expected < 3.0s)"


def test_csv_command(saved_pipeline, sample, tmp_path):
    plan = json.loads((PROJECT / "feature_plan.json").read_text(encoding="utf-8"))
    output = tmp_path / "predictions.csv"
    subprocess.run(
        [sys.executable, str(PROJECT / "predict.py"), "--input", str(SAMPLE), "--output", str(output)],
        cwd=tmp_path,
        check=True,
    )
    predictions = pd.read_csv(output, dtype="string")
    assert len(predictions) == len(sample)
    if plan["id_column"] is not None:
        assert predictions[plan["id_column"]].tolist() == sample[plan["id_column"]].tolist()
    assert set(predictions[plan["target"]]) <= set(map(str, saved_pipeline.classes_))
