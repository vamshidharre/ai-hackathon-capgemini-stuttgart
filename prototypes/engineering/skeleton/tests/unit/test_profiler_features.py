import numpy as np
import pandas as pd

from automl.contracts import ColumnKind
from automl.features import FeatureBuilder
from automl.profiler import profile_dataframe
from tests.conftest import make_messy


def test_profile_kinds():
    df = make_messy()
    p = profile_dataframe(df, "label", "row_id", dataset_name="m", file_sha256="x", sep=",", encoding="utf-8")
    kinds = {c.name: c.kind for c in p.columns}
    assert kinds["row_id"] == ColumnKind.identifier
    assert kinds["start_date"] == ColumnKind.datetime
    assert kinds["const"] == ColumnKind.constant
    assert kinds["cat"] == ColumnKind.categorical
    assert "2099-12-31" in next(c for c in p.columns if c.name == "end_date").sentinel_values
    assert p.target.n_classes == 5 and p.target.min_class_count == 6
    assert len(p.model_dump_json()) < 20_000  # compact enough for the LLM


def test_feature_builder_robust():
    df = make_messy().drop(columns=["label"])
    fb = FeatureBuilder(drop_columns=["row_id", "const"], date_columns=["start_date", "end_date"]).fit(df)
    out = fb.transform(df)
    assert "start_date__minus__end_date" in out.columns
    weird = df.drop(columns=["num"]).assign(cat="never-seen", extra=1)[df.columns[::-1].drop("num")]
    out2 = fb.transform(weird)
    assert list(out2.columns) == list(out.columns) and len(out2) == len(df)
    assert out2["cat"].isna().all()
