import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from automl_runtime.prediction import read_features_csv

SAMPLE = PROJECT / "tests" / "sample.csv"


@pytest.fixture(scope="module")
def saved_pipeline():
    return joblib.load(PROJECT / "model.joblib")


@pytest.fixture
def sample():
    plan = json.loads((PROJECT / "feature_plan.json").read_text(encoding="utf-8"))
    return read_features_csv(SAMPLE, plan)


def test_schema_and_predictions(saved_pipeline, sample):
    preparation = saved_pipeline.named_steps["features"]
    required = preparation.input_columns_
    assert [name for name in sample if name in required] == required
    with pytest.raises(ValueError, match="Missing required feature columns"):
        saved_pipeline.predict(sample.drop(columns=required[0]))
    predictions = saved_pipeline.predict(sample)
    assert len(predictions) == len(sample)
    assert set(predictions) <= set(saved_pipeline.classes_)


def test_unseen_category_and_missing_value(saved_pipeline, sample):
    preparation = saved_pipeline.named_steps["features"]
    missing_column = preparation.input_columns_[0]
    sample.loc[1, missing_column] = None
    if preparation.categories_:
        column, categories = next(iter(preparation.categories_.items()))
        unseen = "__unseen_value__"
        while unseen in categories:
            unseen += "_"
        sample[column] = sample[column].astype("string")
        sample.loc[0, column] = unseen
        assert pd.isna(preparation.transform(sample).loc[0, column])
    predictions = saved_pipeline.predict(sample)
    assert len(predictions) == len(sample)
    assert set(predictions) <= set(saved_pipeline.classes_)


def test_csv_command(saved_pipeline, sample, tmp_path):
    plan = json.loads((PROJECT / "feature_plan.json").read_text(encoding="utf-8"))
    output = tmp_path / "predictions.csv"
    subprocess.run(
        [sys.executable, str(PROJECT / "predict.py"), "--input", str(SAMPLE), "--output", str(output)],
        cwd=tmp_path, check=True,
    )
    predictions = pd.read_csv(output, dtype="string")
    assert len(predictions) == len(sample)
    if plan["id_column"] is not None:
        assert predictions[plan["id_column"]].tolist() == sample[plan["id_column"]].tolist()
    assert set(predictions[plan["target"]]) <= set(saved_pipeline.classes_)
