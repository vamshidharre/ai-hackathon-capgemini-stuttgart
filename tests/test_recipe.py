import json

import pandas as pd
import pytest

from automl_runtime.preprocessing import PrepareFeatures
from orchestrator.agents import apply_recipe, fallback_profile, model_spec, validate_feature_plan
from orchestrator.tools.cross_validate import build_model
from orchestrator.tools.profile_table import profile_table


def table():
    return pd.DataFrame({
        "label": ["a", "a", "b", "b", "a", "b"],
        "shop": ["s1", "s1", "s2", "s2", "s1", None],
        "group": ["g", "h", "g", "h", "g", "h"],
        "total": [10, 20, 30, 40, 50, 50],
        "units": [5, 0, 10, 20, 25, 25],
        "start": ["2001-01-01"] * 6,
    })


def recipe():
    return {"name": "test", "derived": [
        {"transform": "ratio", "arguments": ["total", "units"], "reason": "Quantity per unit"},
        {"transform": "combine", "arguments": ["shop", "group"], "reason": "Shop within group"},
        {"transform": "frequency", "arguments": ["shop"], "reason": "How common the shop is"},
        {"transform": "ratio", "arguments": ["shop", "units"], "reason": "Text is not a number"},
        {"transform": "combine", "arguments": ["shop", "absent"], "reason": "Unknown column"},
    ]}


def test_recipe_adds_valid_features_and_rejects_invalid_ones():
    data = table()
    profile = profile_table(data, "label")
    plan = apply_recipe(fallback_profile(profile), recipe(), profile)
    validate_feature_plan(plan, profile)
    assert [item["transform"] for item in plan["derived"].values()] == ["ratio", "combine", "frequency"]
    assert len(plan["rejected"]) == 2 and plan["recipe"] == "test"
    json.dumps(plan)


def test_fitted_derived_features_use_training_rows_only():
    data = table()
    profile = profile_table(data, "label")
    plan = apply_recipe(fallback_profile(profile), recipe(), profile)
    transforms = {column: spec["transform"] for column, spec in plan["columns"].items()}
    train, new = data.iloc[:4], data.iloc[4:].assign(shop=["s1", "s9"], group=["h", "g"])
    features = PrepareFeatures(transforms, plan["derived"]).fit(train).transform(new)
    assert features["derived_1_ratio"].tolist() == [2.0, 2.0]
    assert features["derived_3_frequency"].tolist() == [0.5, 0.0]          # s1 is half of the fitted rows, s9 unseen
    assert features["derived_2_combine"].tolist()[0] == "s1|h" and pd.isna(features["derived_2_combine"].iloc[1])
    zero = PrepareFeatures(transforms, plan["derived"]).fit(train).transform(train)
    assert pd.isna(zero["derived_1_ratio"].iloc[1])                          # division by zero is missing


@pytest.mark.parametrize("family", ["blend", "lgbm", "hgb", "dt"])
def test_models_accept_a_combined_category(family):
    data = pd.concat([table()] * 5, ignore_index=True)
    profile = profile_table(data, "label")
    plan = apply_recipe(fallback_profile(profile), recipe(), profile)
    features, labels = data.drop(columns="label"), data["label"]
    model = build_model(plan, model_spec("full", family), features, profile).fit(features, labels)
    assert len(model.predict(features)) == len(features)


def test_experimental_seeded_blend_fits_and_stays_out_of_the_modeler_choices():
    pytest.importorskip("xgboost")
    from orchestrator.schemas import MODELER

    assert "blend3" not in MODELER["properties"]["family"]["enum"]
    data = pd.concat([table()] * 5, ignore_index=True)
    profile = profile_table(data, "label")
    plan = fallback_profile(profile)
    features, labels = data.drop(columns="label"), data["label"]
    model = build_model(plan, model_spec("full", "blend3"), features, profile).fit(features, labels)
    assert set(model.predict(features)) <= {"a", "b"}
    assert list(model.named_steps["classifier"].named_estimators_) == ["lightgbm", "hgb", "xgboost"]
