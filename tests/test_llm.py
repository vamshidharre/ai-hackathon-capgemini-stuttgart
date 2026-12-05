from json import dumps

import httpx
import pytest

from orchestrator.config import LLM_FALLBACK_MODEL, LLM_MODEL
from orchestrator.cost import CostTracker
from orchestrator.llm import AgentUnavailable, RestartWithoutLLM, agent_request, call_agent

SCHEMA = {
    "type": "object", "properties": {"reason": {"type": "string"}},
    "required": ["reason"], "additionalProperties": False,
}


def test_transient_errors_retry_models_and_track_cost(monkeypatch):
    attempts = []

    def post(url, *, headers, json, timeout):
        attempts.append(json["model"])
        assert json["usage"] == {"include": True}
        assert json["response_format"]["json_schema"]["strict"]
        if len(attempts) < 3:
            return httpx.Response(429 if len(attempts) == 1 else 503, request=httpx.Request("POST", url))
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": dumps({"reason": "Valid fallback model reply"})}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "cost": 0.00001},
        })

    cost = CostTracker()
    monkeypatch.setattr("orchestrator.llm.httpx.post", post)
    options = dict(key="test-credential", cost=cost, samples=[], events=[])
    try:
        assert call_agent("profiler", "Test", {}, SCHEMA, **options) == {"reason": "Valid fallback model reply"}
        usage = cost.snapshot()["llm"]
        assert attempts == [LLM_MODEL, LLM_MODEL, LLM_FALLBACK_MODEL]
        assert usage["tokens_in"] == 20 and usage["tokens_out"] == 5
        assert [call["cost_source"] for call in usage["requests"]] == ["unavailable", "unavailable", "openrouter"]
    finally:
        cost.close()


@pytest.mark.parametrize("reply", ["{", '{"wrong": 0}'])
def test_invalid_output_retries_only_the_current_agent(monkeypatch, reply):
    seen = []

    def post(url, **options):
        seen.append(options["json"]["model"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": reply}}],
        })

    monkeypatch.setattr("orchestrator.llm.httpx.post", post)
    cost = CostTracker()
    try:
        options = dict(key="test-credential", cost=cost, samples=[], events=[], health={})
        assert agent_request("packager", {}, SCHEMA, **options) is None
        assert not options["health"]
        assert agent_request("profiler", {}, SCHEMA, **options) is None
        assert seen == [LLM_MODEL, LLM_MODEL, LLM_FALLBACK_MODEL] * 2
        invalid = [event for event in options["events"] if event["outcome"] == "invalid_response"]
        assert all("validation_error" in event for event in invalid)
        assert reply not in invalid[0]["validation_error"]
    finally:
        cost.close()


def test_permanent_error_stops_later_agents_and_redacts_key(monkeypatch):
    seen = []

    def post(url, **options):
        seen.append(url)
        return httpx.Response(404, request=httpx.Request("POST", url), json={
            "error": {"message": "No endpoint matched test-credential"},
        })

    monkeypatch.setattr("orchestrator.llm.httpx.post", post)
    cost = CostTracker()
    options = dict(key="test-credential", cost=cost, samples=[], events=[], health={})
    try:
        for agent in ("profiler", "modeler", "evaluator", "packager"):
            assert agent_request(agent, {}, SCHEMA, **options) is None
        assert len(seen) == 1
        assert options["health"]["llm_health"] == "failed"
        assert "No endpoint matched [redacted]" in options["health"]["llm_health_reason"]
        assert "test-credential" not in repr(options["events"])
    finally:
        cost.close()


def test_permanent_error_after_valid_reply_discards_prior_llm_decisions(monkeypatch):
    seen = []

    def post(url, **options):
        seen.append(url)
        request = httpx.Request("POST", url)
        if len(seen) == 1:
            return httpx.Response(200, request=request, json={
                "choices": [{"message": {"content": dumps({"reason": "Valid advice"})}}],
            })
        return httpx.Response(401, request=request, json={"error": {"message": "Unauthorized"}})

    monkeypatch.setattr("orchestrator.llm.httpx.post", post)
    cost = CostTracker()
    options = dict(key="test-credential", cost=cost, samples=[], events=[], health={})
    try:
        assert agent_request("profiler", {}, SCHEMA, **options) == {"reason": "Valid advice"}
        with pytest.raises(RestartWithoutLLM):
            agent_request("modeler", {}, SCHEMA, **options)
        assert agent_request("packager", {}, SCHEMA, **options) is None
        assert options["health"]["llm_health"] == "failed"
        assert len(seen) == 2
    finally:
        cost.close()


def test_sampled_cell_value_is_refused(monkeypatch):
    monkeypatch.setattr("orchestrator.llm.httpx.post", lambda *a, **k: pytest.fail("No network expected"))
    cost = CostTracker()
    try:
        with pytest.raises(AgentUnavailable, match="residency"):
            call_agent("profiler", "Test", {"text": "Found Private-123 here"}, SCHEMA,
                       key="test-credential", cost=cost, samples=["Private-123"], events=[])
        assert cost.snapshot()["llm"]["calls"] == 0
    finally:
        cost.close()
