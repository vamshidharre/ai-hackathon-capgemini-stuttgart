"""LLM agent layer with the offline 'mock' provider: valid answers, invalid answers, semantic repair, fallback."""
import json

import pandas as pd
import pytest

from automl import agents, policy
from automl.contracts import Metrics, TrainResult
from automl.llm import LLMClient
from automl.profiler import profile_dataframe
from automl.runlog import RunContext
from tests.conftest import make_messy


@pytest.fixture
def profile():
    df = make_messy()
    df["resolved_outcome_code"] = df["label"].str[:3]          # post-outcome column: only the NAME tells
    return profile_dataframe(df.astype(str).where(df.notna()), "label", "row_id", dataset_name="m",
                             file_sha256="x", sep=",", encoding="utf-8")


@pytest.fixture
def ctx(tmp_path):
    return RunContext.create(tmp_path, "r", 42, quiet=True)


def test_render_profile_is_compact_and_has_no_rows(profile):
    txt = agents.render_profile(profile, ["row_id"])
    assert "| resolved_outcome_code |" in txt and len(txt) < 4000
    assert "R00001" not in txt                                      # no raw values


def test_mock_strategist_drops_post_outcome_column(profile, ctx):
    default = policy.default_strategy(profile, 600)
    s = agents.run_strategist(profile, default, LLMClient(provider="mock"), ctx)
    assert "resolved_outcome_code" in s.drop_columns
    assert set(default.drop_columns) <= set(s.drop_columns)        # hard rule drops always kept
    assert s.source == "llm+policy"
    assert any(d["what"] == "strategist" and d["source"] == "llm" for d in ctx.decisions)


def test_invalid_llm_output_falls_back_to_policy(profile, ctx, monkeypatch):
    monkeypatch.setenv("AUTOML_MOCK_RESPONSE", '{"drop_columns": "everything", "oops": 1}')
    default = policy.default_strategy(profile, 600)
    s = agents.run_strategist(profile, default, LLMClient(provider="mock"), ctx)
    assert s == default
    assert any(f.startswith("strategist:") for f in ctx.fallbacks)


def test_unknown_column_is_rejected_semantically(profile, ctx, monkeypatch):
    monkeypatch.setenv("AUTOML_MOCK_RESPONSE", json.dumps(
        {"drop_columns": [{"column": "does_not_exist", "reason": "leakage"}], "imbalance": "both",
         "rationale": "x", "confidence": 0.5}))
    default = policy.default_strategy(profile, 600)
    s = agents.run_strategist(profile, default, LLMClient(provider="mock"), ctx)
    assert s == default                                             # repair round fails the same way -> policy


def test_no_key_means_deterministic(profile, ctx):
    default = policy.default_strategy(profile, 600)
    s = agents.run_strategist(profile, default, LLMClient(provider="anthropic", api_key=""), ctx)
    assert s == default and ctx.fallbacks == ["strategist:no_api_key"]


def _result():
    m = Metrics(macro_f1=0.9, balanced_accuracy=0.9, weighted_f1=0.9, accuracy=0.9, macro_fpr=0.01,
                per_class={"a": {"f1": 0.9, "support": 10}})
    return TrainResult(candidates=[], ensemble_members=["lgbm_p2"], ensemble_weights=[1.0], class_weights=None,
                       oof_metrics=m, baseline_metrics={"dummy": m, "dtree": m}, guard_passed=True, cv_scheme="x",
                       model_path="m", refit_rows=10, train_seconds=10)


def test_reviewer_refine_requires_valid_action(profile, ctx, monkeypatch):
    monkeypatch.setenv("AUTOML_MOCK_RESPONSE", json.dumps(
        {"verdict": "refine", "action": "drop_columns", "columns": ["noise"], "suspected_issues": ["leakage_suspected"],
         "rationale": "noise looks leaky"}))
    strat = policy.default_strategy(profile, 600)
    r = agents.run_reviewer(_result(), strat, profile, 500, LLMClient(provider="mock"), ctx)
    assert r.decision == "refine" and r.drop_columns == ["noise"] and r.source == "llm"
    monkeypatch.setenv("AUTOML_MOCK_RESPONSE", '{"verdict": "refine", "action": "none", "rationale": "?"}')
    r2 = agents.run_reviewer(_result(), strat, profile, 500, LLMClient(provider="mock"), ctx)
    assert r2.decision == "accept" and r2.source == "policy"        # invalid -> rule reviewer


def test_llm_call_budget_is_enforced():
    c = LLMClient(provider="mock", max_calls=1)
    from automl.agents import ReviewerOutput
    a, _ = c.complete_json("x", "s", "u", ReviewerOutput)
    b, u = c.complete_json("x", "s", "u2", ReviewerOutput)
    assert a is not None and b is None and u.error == "max_calls_reached"
