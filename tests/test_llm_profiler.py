import pandas as pd

from automl_runtime.preprocessing import PrepareFeatures
from orchestrator.agents import profiler_agent, validate_feature_plan
from orchestrator.tools.profile_table import profile_table


def test_profiler_keeps_valid_derived_items_and_rejects_bad_columns():
    table = pd.DataFrame({
        "label": ["a", "a", "b", "b"],
        "start": ["2001-01-01", "2001-01-01", None, "2001-01-01"],
        "end": ["2001-01-02", "2001-01-02", "2001-01-02", None],
        "group": ["g", "g", "h", "g"],
    })
    profile = profile_table(table, "label")
    def ask(name, payload, schema):
        assert name == "profiler" and payload["data_dictionary"] == "Definitions"
        return {
            "target": "label", "suspected_leakage": [],
            "transforms": [
                {"transform": "drop", "arguments": ["label"], "reason": "Invalid target drop"},
                {"transform": "categorical", "arguments": ["absent"], "reason": "Invalid column"},
                {"transform": "date_diff", "arguments": ["end", "start"], "reason": "Elapsed days"},
                {"transform": "equals", "arguments": ["start", "end"], "reason": "Same date"},
            ],
        }
    plan = profiler_agent(profile, ask, "Definitions")
    validate_feature_plan(plan, profile)
    assert plan["agent"] == "llm"
    assert len(plan["rejected"]) == 2 and "label" not in plan["columns"]
    transforms = {column: spec["transform"] for column, spec in plan["columns"].items()}
    features = PrepareFeatures(transforms, plan["derived"]).fit_transform(table)
    assert features["derived_1_date_diff"].iloc[:2].tolist() == [1, 1]
    assert features["derived_2_equals"].isna().sum() == 2
