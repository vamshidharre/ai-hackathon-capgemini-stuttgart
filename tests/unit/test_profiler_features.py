import io

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

from automl.contracts import ColumnKind
from automl.profiler import profile_dataframe
from automl_runtime import AutoFeatures, AutoMLModel, MeanEnsemble
from tests.conftest import make_messy


def as_csv_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Exactly what read_csv_robust produces: every column as strings."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False)), dtype=str, keep_default_na=True)


def test_profile_kinds_on_string_csv():
    df = as_csv_strings(make_messy())
    p = profile_dataframe(df, "label", "row_id", dataset_name="m", file_sha256="x", sep=",", encoding="utf-8")
    kinds = {c.name: c.kind for c in p.columns}
    assert kinds["row_id"] == ColumnKind.identifier
    assert kinds["start_date"] == ColumnKind.datetime
    assert kinds["const"] == ColumnKind.constant
    assert kinds["cat"] == ColumnKind.categorical
    assert kinds["num"] == ColumnKind.numeric
    assert "2099-12-31" in next(c for c in p.columns if c.name == "end_date").sentinel_values
    assert p.target.n_classes == 5 and p.target.min_class_count == 6
    assert len(p.model_dump_json()) < 20_000  # compact enough for the LLM


def test_unique_float_columns_are_not_identifiers():
    bc = load_breast_cancer(as_frame=True).frame
    p = profile_dataframe(as_csv_strings(bc), "target", None, dataset_name="bc", file_sha256="x", sep=",",
                          encoding="utf-8")
    bad = [c.name for c in p.columns if c.kind in (ColumnKind.identifier, ColumnKind.constant)
           or "near_constant" in c.flags]
    assert bad == []


def test_near_constant_rule_keeps_small_but_real_minority():
    n = 64_000
    df = pd.DataFrame({"rare_flag": ["0"] * (n - 40) + ["1"] * 40, "tiny": ["A"] * (n - 2) + ["B"] * 2,
                       "y": ["a", "b"] * (n // 2)})
    p = profile_dataframe(df, "y", None, dataset_name="x", file_sha256="x", sep=",", encoding="utf-8")
    flags = {c.name: c.flags for c in p.columns}
    assert "near_constant" not in flags["rare_flag"]
    assert "near_constant" in flags["tiny"]


def test_autofeatures_robust_to_unseen_and_reordered():
    df = as_csv_strings(make_messy()).drop(columns=["label"])
    fb = AutoFeatures(drop_columns=("row_id",)).fit(df)
    out = fb.transform(df)
    names = list(fb.get_feature_names_out())
    assert "start_date__minus__end_date" in names and out.shape == (len(df), len(names))
    weird = df.assign(cat="never-seen", extra="1")[list(df.columns[::-1]) + ["extra"]]
    out2 = fb.transform(weird)
    assert out2.shape == out.shape
    assert (out2[:, names.index("cat__code")] == -1).all()


def test_mean_ensemble_roundtrip_and_alignment(tmp_path):
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier
    df = as_csv_strings(make_messy())
    y_raw = df.pop("label")
    labels = np.array(sorted(y_raw.unique()), dtype=object)
    y = pd.Series(y_raw).map({l: i for i, l in enumerate(labels)}).to_numpy()
    fb = AutoFeatures(drop_columns=("row_id",)).fit(df)
    X = fb.transform(df)
    m1 = LGBMClassifier(n_estimators=20, verbose=-1).fit(X, y)
    keep = y != 0                                        # member trained without class 0 -> must be re-aligned
    m2 = DecisionTreeClassifier(max_depth=5).fit(X[keep], y[keep])
    ens = MeanEnsemble([m1, m2], len(labels), ["lgbm", "dt"])
    model = AutoMLModel(Pipeline([("features", fb), ("model", ens)]), labels, list(fb.kinds_), target="label",
                        id_column="row_id")
    p = model.predict_proba(df)
    assert p.shape == (len(df), len(labels)) and np.allclose(p.sum(1), 1)
    joblib.dump(model, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    assert np.allclose(again.predict_proba(df), p)
    assert set(model.predict(df)) <= set(labels)


def test_single_value_plus_missing_is_not_constant():
    n = 5000
    df = pd.DataFrame({"approval": ["YES"] * (n - 100) + [None] * 100, "always": ["A"] * n,
                       "y": ["a", "b"] * (n // 2)})
    p = profile_dataframe(df, "y", None, dataset_name="x", file_sha256="x", sep=",", encoding="utf-8")
    kinds = {c.name: c.kind for c in p.columns}
    assert kinds["approval"] == ColumnKind.binary and kinds["always"] == ColumnKind.constant


def test_leak_rule_needs_one_dominant_column():
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True).frame
    p = profile_dataframe(as_csv_strings(iris), "target", None, dataset_name="iris", file_sha256="x", sep=",",
                          encoding="utf-8")
    assert not any("leak_suspect" in c.flags for c in p.columns)        # two strong petal columns: not a leak
    rng = np.random.default_rng(0)
    y = rng.choice(["a", "b", "c"], 3000)
    df = pd.DataFrame({"x": rng.normal(size=3000).astype(str), "copy": np.where(rng.random(3000) < 0.97, y, "?"), "y": y})
    p2 = profile_dataframe(df, "y", None, dataset_name="l", file_sha256="x", sep=",", encoding="utf-8")
    assert "leak_suspect" in next(c for c in p2.columns if c.name == "copy").flags
