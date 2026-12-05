import json

import httpx
import pytest

from orchestrator.config import LLM_FALLBACK_MODEL, LLM_MODEL
from orchestrator.cost import CostTracker
from orchestrator.llm import AgentUnavailable, call_agent

SCHEMA = {
    "type": "object", "properties": {"reason": {"type": "string"}},
    "required": ["reason"], "additionalProperties": False,
}


@pytest.mark.parametrize("final_reply", [None, {"reason": "Valid fallback model reply"}])
def test_invalid_replies_retry_models_and_track_cost(monkeypatch, final_reply):
    attempts = []
    def post(url, *, headers, json, timeout):
        attempts.append(json["model"])
        assert json["usage"] == {"include": True}
        assert json["response_format"]["json_schema"]["strict"]
        replies = ["{", '{"wrong": 0}', __import__("json").dumps(final_reply)]
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": replies[len(attempts) - 1]}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "cost": 0.00001},
        })

    cost = CostTracker()
    monkeypatch.setattr("orchestrator.llm.httpx.post", post)
    options = dict(key="test-credential", cost=cost, samples=[], events=[])
    try:
        if final_reply:
            assert call_agent("profiler", "Test", {}, SCHEMA, **options) == final_reply
        else:
            with pytest.raises(AgentUnavailable, match="exhausted"):
                call_agent("profiler", "Test", {}, SCHEMA, **options)
        usage = cost.snapshot()["llm"]
        assert attempts == [LLM_MODEL, LLM_MODEL, LLM_FALLBACK_MODEL]
        assert usage["tokens_in"] == 60 and usage["tokens_out"] == 15
        assert all(call["cost_source"] == "openrouter" for call in usage["requests"])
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
