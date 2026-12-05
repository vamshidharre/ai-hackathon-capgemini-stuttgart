import pandas as pd

from orchestrator.agents import modeler_agent, validate_model_spec
from orchestrator.tools.cross_validate import build_model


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
