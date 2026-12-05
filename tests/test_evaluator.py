import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

from orchestrator.agents import evaluator_agent, validate_decision
from orchestrator.tools.evaluate import classification_scores, summarize_scores


def test_gate_rejects_a_majority_only_candidate():
    train_X = [[0]] * 60 + [[1]] * 30 + [[2]] * 20
    train_y = pd.Series(["majority"] * 60 + ["minority"] * 30 + ["rare"] * 20)
    validation_X = [[0], [1], [2]] * 4
    truth = pd.Series(["majority", "minority", "rare"] * 4)
    dummy = DummyClassifier(strategy="most_frequent").fit(train_X, train_y)
    tree = DecisionTreeClassifier(max_depth=20, random_state=42).fit(train_X, train_y)
    models = {}
    for name, model in (("lightgbm", dummy), ("decision_tree", tree)):
        predicted = model.predict(validation_X)
        models[name] = summarize_scores(
            [classification_scores(truth, predicted)], truth, predicted, train_y.value_counts(),
        )
    decision = evaluator_agent({"models": models})
    validate_decision(decision)
    assert decision["action"] == "fall_back_to"
    assert any("<= DecisionTree" in reason for reason in decision["reasons"])
    assert any("Zero F1 rule failed" in reason and "rare" in reason for reason in decision["reasons"])
    assert any("rare (F1 0.0000, OOF support 4)" in reason for reason in decision["reasons"])
    assert decision["family"] == "decision_tree"
    assert any("eligible measured baseline" in reason for reason in decision["reasons"])

    def wrongly_accept(name, payload, schema):
        assert name == "evaluator" and not payload["gate_passed"]
        assert "majority" not in str(payload)
        return {"action": "accept", "family": None, "columns": [],
                "diagnosis": "Misread the candidate", "reasons": ["Looks good"]}

    override = evaluator_agent({"models": models}, wrongly_accept)
    assert override["agent"] == "llm" and override["action"] == "fall_back_to"
    assert any("Python overrode" in reason for reason in override["reasons"])

    def correct_weights(name, payload, schema):
        return {"action": "switch_class_weights", "family": None, "columns": [],
                "diagnosis": "Majority collapse", "reasons": ["Improve minority recall"]}

    refinement = evaluator_agent({"models": models, "candidate_imbalance": "none"}, correct_weights)
    assert refinement["agent"] == "llm" and refinement["action"] == "switch_class_weights"
