import pandas as pd

from orchestrator.agents import model_spec, modeler_agent, validate_model_spec
from orchestrator.tools.cross_validate import build_model
from orchestrator.tools.profile_table import profile_table


def test_histgb_uses_native_categories_below_the_cardinality_limit():
    rows = 256
    data = pd.DataFrame({
        "small": ["a", "b"] * (rows // 2),
        "large": [f"level-{index}" for index in range(rows)],
        "label": [0, 1] * (rows // 2),
    })
    data.loc[0, "small"] = None
    profile = profile_table(data, "label")
    plan = {"columns": {column: {"transform": "categorical"} for column in ("small", "large")}}
    spec = model_spec("full", "hgb")
    assert spec["params"]["max_iter"] == 300 and spec["params"]["early_stopping"] is False
    spec["params"]["max_iter"] = 3
    model = build_model(plan, spec, profile=profile).fit(data.drop(columns="label"), data["label"])
    classifier = model.named_steps["classifier"].named_steps["classifier"]
    assert classifier.is_categorical_.tolist() == [True, False]
    assert model.predict_proba(pd.DataFrame({"small": ["new"], "large": ["new"]})).shape == (1, 2)


def test_mocked_modeler_uses_selected_family():
    def ask(name, payload, schema):
        assert name == "modeler"
        return {"family": "dt", "imbalance": "none", "tune": False, "reason": "Small balanced table"}

    spec = modeler_agent({"mode": "demo"}, ask)
    validate_model_spec(spec)
    assert spec["agent"] == "llm" and spec["family"] == "candidate_tree"
    plan = {"columns": {"group": {"transform": "categorical"}}}
    model = build_model(plan, spec).fit(pd.DataFrame({"group": ["a", "a", "b", "b"]}), [0, 0, 1, 1])
    assert model.predict(pd.DataFrame({"group": ["b", "unknown", None]}))[0] == 1
