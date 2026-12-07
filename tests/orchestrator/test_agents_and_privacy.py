"""Unit tests for Pydantic schemas, data-residency guard, LLM retry/fallback, and 1-fold rollback guard."""

from __future__ import annotations

from json import dumps

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

from orchestrator.agents import (
    _prose_has_hallucinated_decimals,
    evaluator_agent,
    fallback_profile,
    validate_decision,
)
from orchestrator.config import LLM_FALLBACK_MODEL, LLM_MODEL
from orchestrator.cost import CostTracker
from orchestrator.llm import AgentUnavailable, RestartWithoutLLM, agent_request, call_agent
from orchestrator.schemas import MODELER, PROFILER, ProfilerResponse
from orchestrator.tools.cross_validate import guard_profiler_plan
from orchestrator.tools.evaluate import classification_scores, summarize_scores
from orchestrator.tools.profile_table import profile_table

SIMPLE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}},
    "required": ["reason"],
    "additionalProperties": False,
}


def test_pydantic_contract_forbids_extra_fields():
    valid = ProfilerResponse(target="y", transforms=[], suspected_leakage=[])
    assert valid.target == "y"
    with pytest.raises(Exception):
        ProfilerResponse.model_validate({"target": "y", "transforms": [], "suspected_leakage": [], "extra": 1})
    assert PROFILER["additionalProperties"] is False
    assert MODELER["additionalProperties"] is False


def test_data_residency_blocks_sampled_raw_cell_values_and_secrets(monkeypatch):
    monkeypatch.setattr("orchestrator.llm.httpx.post", lambda *a, **k: pytest.fail("Network call must not happen"))
    cost = CostTracker()
    try:
        with pytest.raises(AgentUnavailable, match="residency"):
            call_agent(
                "profiler",
                "System",
                {"note": "Leaked Customer_Secret_ABC in payload"},
                SIMPLE_SCHEMA,
                key="test-key",
                cost=cost,
                samples=["Customer_Secret_ABC"],
                events=[],
            )
        assert cost.snapshot()["llm"]["calls"] == 0
    finally:
        cost.close()


def test_transient_retry_and_permanent_error_restart(monkeypatch):
    attempts = []

    def fake_post(url, *, headers, json, timeout):
        attempts.append(json["model"])
        if len(attempts) < 3:
            return httpx.Response(429 if len(attempts) == 1 else 503, request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"message": {"content": dumps({"reason": "Recovered via fallback model"})}}],
                "usage": {"prompt_tokens": 24, "completion_tokens": 6, "cost": 0.00002},
            },
        )

    monkeypatch.setattr("orchestrator.llm.httpx.post", fake_post)
    cost = CostTracker()
    try:
        reply = call_agent("modeler", "Test", {}, SIMPLE_SCHEMA, key="k", cost=cost, samples=[], events=[])
        assert reply == {"reason": "Recovered via fallback model"}
        assert attempts == [LLM_MODEL, LLM_MODEL, LLM_FALLBACK_MODEL]
    finally:
        cost.close()

    # Permanent 401 after one valid call triggers RestartWithoutLLM
    step = []

    def fail_second(url, **kwargs):
        step.append(url)
        req = httpx.Request("POST", url)
        if len(step) == 1:
            return httpx.Response(200, request=req, json={"choices": [{"message": {"content": dumps({"reason": "ok"})}}]})
        return httpx.Response(401, request=req, json={"error": {"message": "Bad key my-secret"}})

    monkeypatch.setattr("orchestrator.llm.httpx.post", fail_second)
    cost2 = CostTracker()
    try:
        health = {}
        events = []
        assert agent_request("profiler", {}, SIMPLE_SCHEMA, key="my-secret", cost=cost2, samples=[], events=events, health=health) == {"reason": "ok"}
        with pytest.raises(RestartWithoutLLM):
            agent_request("modeler", {}, SIMPLE_SCHEMA, key="my-secret", cost=cost2, samples=[], events=events, health=health)
        assert "[redacted]" in health["llm_health_reason"]
    finally:
        cost2.close()


def test_evaluator_gate_overrides_wrong_llm_accept_and_packager_hallucination_guard():
    train_X = [[0]] * 60 + [[1]] * 30 + [[2]] * 20
    train_y = pd.Series(["majority"] * 60 + ["minority"] * 30 + ["rare"] * 20)
    val_X = [[0], [1], [2]] * 4
    truth = pd.Series(["majority", "minority", "rare"] * 4)
    dummy = DummyClassifier(strategy="most_frequent").fit(train_X, train_y)
    tree = DecisionTreeClassifier(max_depth=20, random_state=42).fit(train_X, train_y)
    models = {}
    for name, est in (("lightgbm", dummy), ("decision_tree", tree)):
        pred = est.predict(val_X)
        models[name] = summarize_scores([classification_scores(truth, pred)], truth, pred, train_y.value_counts())

    def bad_llm(name, payload, schema):
        return {
            "action": "accept",
            "family": "none",
            "columns": [],
            "diagnosis": "Looks fine",
            "reasons": ["Ignore minority"],
        }

    decision = evaluator_agent({"models": models}, bad_llm)
    validate_decision(decision)
    assert decision["action"] == "fall_back_to"
    assert any("Python overrode" in r for r in decision["reasons"])

    assert _prose_has_hallucinated_decimals({"summary": "Achieved 0.9942 Macro-F1"}, {"score": 0.8123}) is True
    assert _prose_has_hallucinated_decimals({"summary": "Achieved 0.8123 Macro-F1"}, {"score": 0.8123}) is False


def test_one_fold_guard_reverts_destructive_profiler_override():
    rng = np.random.RandomState(0)
    y = pd.Series(["A" if i % 2 == 0 else "B" for i in range(120)])
    df = pd.DataFrame({
        "signal": [10.0 if lbl == "A" else -10.0 for lbl in y],
        "noise": rng.normal(0, 1, size=120),
        "target": y,
    })
    prof = profile_table(df, "target")
    det_plan = fallback_profile(prof)
    # Simulate destructive LLM Profiler dropping the true signal column
    bad_llm_plan = {
        **det_plan,
        "agent": "llm",
        "columns": {
            "signal": {"transform": "drop", "textual": False, "reason": "Bad LLM guess"},
            "noise": {"transform": "keep", "textual": False, "reason": "Keep noise"},
        },
        "rejected": [],
    }
    features = df.drop(columns="target")
    guarded, info = guard_profiler_plan(features, y, bad_llm_plan, det_plan, None)
    assert info is not None and info["reverted"] is True
    assert guarded["columns"]["signal"]["transform"] == "keep"
