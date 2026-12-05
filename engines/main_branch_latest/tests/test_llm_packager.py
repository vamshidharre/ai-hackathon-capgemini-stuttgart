from orchestrator.agents import packager_agent, validate_package


def test_packager_uses_mocked_prose_without_exposing_labels():
    model = {
        "macro_f1": {"mean": 0.9, "std": 0.03}, "folds": [{"macro_f1": 0.9}],
        "per_class": {"private-label": {"f1": 0.8, "support": 5}},
    }
    prose = dict.fromkeys(("summary", "dropped", "validation", "weak_classes", "limitations"), "Measured result")
    def ask(name, payload, schema):
        assert name == "packager" and "private-label" not in str(payload)
        return prose
    package = packager_agent({
        "mode": "demo", "plan": {"target": "response", "columns": {}},
        "metrics": {"models": {"lightgbm": model}},
        "cost": {"cpu_seconds": 2, "compute_cost_eur_estimate": 0.00002, "llm": {"calls": 3}},
    }, ask)
    validate_package(package)
    assert package["agent"] == "llm" and package["prose"] == prose
