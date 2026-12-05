from automl.contracts import Review
from automl.llm import LLMClient, extract_json


def test_extract_json_from_fenced_prose():
    assert extract_json('Sure!\n```json\n{"decision": "accept"}\n```') == '{"decision": "accept"}'


def test_disabled_client_never_raises():
    c = LLMClient(provider="none")
    out, usage = c.complete_json("reviewer", "sys", "user", Review)
    assert out is None and usage.ok is False and usage.error == "provider_none"


def test_unreachable_provider_falls_back(monkeypatch):
    c = LLMClient(provider="openai", model="m", api_key="k", base_url="http://127.0.0.1:9", timeout_s=0.5)
    monkeypatch.setattr("time.sleep", lambda s: None)
    out, usage = c.complete_json("reviewer", "sys", "user", Review, retries=1)
    assert out is None and not usage.ok and c.calls_made == 1
