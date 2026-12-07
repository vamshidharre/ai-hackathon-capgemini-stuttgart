"""Structured OpenRouter LLM client with Pydantic v2 validation and a local data-residency firewall."""

from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path

import httpx
from dotenv import dotenv_values
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from orchestrator.config import (
    LLM_BASE_URL,
    LLM_FALLBACK_MODEL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    LLM_USD_PER_MILLION,
    USD_PER_EUR,
)
from orchestrator.schemas import AGENT_MODELS

PROMPTS = Path(__file__).with_name("prompts")
MAX_OUTPUT = {"profiler": 1400, "modeler": 250, "evaluator": 450, "packager": 1050}
SECRET_PATTERN = re.compile(r"\bsk-(?:[a-zA-Z0-9]+-)*[a-zA-Z0-9]{20,}\b")


class AgentUnavailable(Exception):
    """Signals that the deterministic Python fallback should handle this agent step."""


class PermanentRequestError(AgentUnavailable):
    """Signals a non-retryable provider/credential failure for the rest of the run."""


class RestartWithoutLLM(Exception):
    """Discards partial LLM decisions when a later call hits a permanent auth/provider error."""


def load_key() -> str | None:
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if provider == "mock":
        return "mock"
    for env_var in ("OPENROUTER_API_KEY", "LLM_API_KEY"):
        from_env = os.environ.get(env_var, "").strip()
        if from_env:
            return from_env
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.is_file():
        settings = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
        if str(settings.get("LLM_PROVIDER") or "").strip().lower() == "mock":
            return "mock"
        for env_var in ("OPENROUTER_API_KEY", "LLM_API_KEY"):
            val = (settings.get(env_var) or "").strip()
            if val:
                return val
    return None


def residency_samples(table, dictionary: str = "", limit: int = 200) -> list[str]:
    """Sample distinct non-numeric cell strings so we can block accidental row-value transmission."""
    values: set[str] = set()
    for column in table:
        series = table[column].dropna()
        if series.empty:
            continue
        sampled = series.sample(min(300, len(series)), random_state=0)
        for raw in sampled:
            if isinstance(raw, str):
                cleaned = raw.strip()
                if len(cleaned) >= 3 and not cleaned.isnumeric():
                    values.add(cleaned)
    permitted = set(map(str, table.columns))
    candidates = sorted(val for val in values - permitted if val not in dictionary)
    if len(candidates) <= limit:
        return candidates
    return random.Random(0).sample(candidates, limit)


def check_residency(text: str, samples: list[str]) -> None:
    if SECRET_PATTERN.search(text) or any(
        re.search(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", text) for value in samples
    ):
        raise AgentUnavailable("Data residency guard refused a sampled cell value or credential")


def payload_strings(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield str(key)
            yield from payload_strings(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from payload_strings(value)
    elif isinstance(payload, str):
        yield payload


def _mock_reply(agent_name: str, payload: dict) -> dict:
    """Offline mock replies exercising full Pydantic validation and cost logging without network calls."""
    if agent_name == "profiler":
        leaks = [
            {"column": col, "reason": "Flagged post-outcome or statistical leak signal", "exclude": True}
            for col in payload.get("leakage_candidates", [])
        ]
        return {"target": payload.get("target"), "transforms": [], "suspected_leakage": leaks}
    if agent_name == "modeler":
        mode = payload.get("mode", "full")
        fam = "lgbm" if mode == "demo" and payload.get("rows", 0) > 5000 else payload.get("default_family", "lgbm")
        return {
            "family": fam,
            "imbalance": "balanced",
            "tune": False,
            "threshold_tuning": bool(payload.get("classes", 2) == 2 and payload.get("imbalance_ratio", 1.0) >= 3.0),
            "reason": "Selected class-weighted tree ensemble matched to mode budget and class skew.",
        }
    if agent_name == "evaluator":
        if not payload.get("gate_passed", True):
            action = "switch_class_weights" if payload.get("imbalance") == "none" else "fall_back_to"
            fam = "none" if action == "switch_class_weights" else "dt"
            return {
                "diagnosis": "Candidate failed grouped cross-validation quality gate against baseline.",
                "action": action,
                "columns": [],
                "family": fam,
                "reasons": ["Minority-class Macro-F1 collapsed below baseline requirement."],
            }
        return {
            "diagnosis": "Candidate cleared all grouped cross-validation and tail-class gates.",
            "action": "accept",
            "columns": [],
            "family": "none",
            "reasons": ["Beats DecisionTree and Dummy on shared duplicate-safe folds."],
        }
    return {
        "summary": "Trained a local tabular classification pipeline evaluated on duplicate-grouped folds.",
        "dropped": "Excluded unique identifiers, near-constant columns, and flagged leakage features.",
        "validation": "Verified out-of-fold Macro-F1 and Balanced Accuracy against same-fold baselines.",
        "weak_classes": "Monitored lowest-support classes to prevent zero-F1 minority collapse.",
        "limitations": "Unseen categories map to missing/prior paths; monitor distribution shift in production.",
    }


def _validate_candidate(agent_name: str, reply_text: str, schema: dict) -> tuple[dict | None, str | None]:
    """Validate structured JSON using both JSON Schema and Pydantic v2 models."""
    candidate = json.loads(reply_text)
    validator = Draft202012Validator(schema)
    error = next(validator.iter_errors(candidate), None)
    if error is not None:
        location = "/".join(map(str, error.absolute_schema_path))
        return None, f"Schema validation failed at {location}"
    model_cls = AGENT_MODELS.get(agent_name)
    # Run Pydantic model validation when using the standard agent contract
    if model_cls is not None and set(schema.get("properties", ())) == set(model_cls.model_fields):
        try:
            validated = model_cls.model_validate(candidate)
            return validated.model_dump(), None
        except ValidationError as exc:
            loc = "/".join(map(str, exc.errors()[0].get("loc", ()))) if exc.errors() else "root"
            return None, f"Pydantic validation failed at {loc}"
    return candidate, None


def call_agent(
    agent_name: str,
    system_prompt: str,
    payload: dict,
    schema: dict,
    *,
    key: str | None,
    cost,
    samples: list[str],
    events: list[dict],
    models: tuple[str, ...] | None = None,
) -> dict:
    if not key:
        raise AgentUnavailable("OpenRouter credential unavailable")
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if key != "mock" and (key in content or key in system_prompt):
        raise AgentUnavailable("Data residency guard refused a credential")
    check_residency("\n".join(payload_strings(payload)), samples)

    if key == "mock":
        mock_obj = _mock_reply(agent_name, payload)
        reply_text = json.dumps(mock_obj)
        validated, err = _validate_candidate(agent_name, reply_text, schema)
        if err is not None or validated is None:
            raise AgentUnavailable(f"Mock validation failed: {err}")
        tokens_in = max(1, len(content) // 4)
        tokens_out = max(1, len(reply_text) // 4)
        cost.record_llm(
            agent_name,
            model="mock/deterministic-agent",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=0.0,
            cost_eur=0.0,
            cost_source="mock",
            outcome="valid",
        )
        events.append({"agent": agent_name, "model": "mock/deterministic-agent", "outcome": "valid"})
        return validated

    for model in models or (LLM_MODEL, LLM_MODEL, LLM_FALLBACK_MODEL):
        usage: dict = {}
        outcome = "invalid_response"
        result = None
        permanent_error = None
        retryable = True
        validation_error = None
        try:
            response = httpx.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                    "temperature": LLM_TEMPERATURE,
                    "max_tokens": MAX_OUTPUT.get(agent_name, 256),
                    "reasoning": {"enabled": False},
                    "usage": {"include": True},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": agent_name, "strict": True, "schema": schema},
                    },
                },
                timeout=LLM_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            body = response.json()
            reported_usage = body.get("usage")
            usage = reported_usage if isinstance(reported_usage, dict) else {}
            choice = body["choices"][0]
            reply = choice["message"]["content"]
            if choice.get("finish_reason") == "length":
                validation_error = "Response reached the output token limit"
            elif not isinstance(reply, str) or not reply:
                validation_error = "Response has no text content"
            elif (len(key) >= 4 and key in reply) or SECRET_PATTERN.search(reply):
                validation_error = "Credential-like text in response"
            else:
                result, validation_error = _validate_candidate(agent_name, reply, schema)
                if result is not None:
                    outcome = "valid"
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            outcome = f"http_{status}"
            retryable = status == 429 or status >= 500
            if 400 <= status < 500 and status != 429:
                try:
                    message = exc.response.json()["error"]["message"]
                except (KeyError, TypeError, ValueError):
                    message = exc.response.reason_phrase
                message = SECRET_PATTERN.sub("[redacted]", str(message).replace(key, "[redacted]"))
                permanent_error = f"HTTP {status} — {' '.join(message.split())[:300]}"
        except httpx.TimeoutException:
            outcome = "timeout"
            retryable = True
        except httpx.RequestError:
            outcome = "transport_error"
            retryable = False
        except json.JSONDecodeError as exc:
            validation_error = f"Invalid JSON at line {exc.lineno}, column {exc.colno}"
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            validation_error = "Response did not contain a completion"

        token_counts = (usage.get(field) for field in ("prompt_tokens", "completion_tokens"))
        tokens_in, tokens_out = (count if isinstance(count, int) and count >= 0 else 0 for count in token_counts)
        cost_usd = usage.get("cost")
        if not isinstance(cost_usd, (int, float)) or not math.isfinite(cost_usd) or cost_usd < 0:
            cost_usd = None
        source = "openrouter"
        if cost_usd is None and (tokens_in or tokens_out):
            input_price, output_price = LLM_USD_PER_MILLION.get(model, (0.10, 0.50))
            cost_usd = (tokens_in * input_price + tokens_out * output_price) / 1_000_000
            source = "estimated"
        elif cost_usd is None:
            source = "unavailable"
        cost.record_llm(
            agent_name,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            cost_eur=None if cost_usd is None else cost_usd / USD_PER_EUR,
            cost_source=source,
            outcome=outcome,
        )
        event = {"agent": agent_name, "model": model, "outcome": outcome}
        if permanent_error:
            event["reason"] = permanent_error
        elif validation_error:
            event["validation_error"] = validation_error
        events.append(event)
        if permanent_error:
            raise PermanentRequestError(permanent_error)
        if result is not None:
            return result
        if not retryable:
            raise AgentUnavailable(f"OpenRouter request stopped after {outcome}")
    detail = validation_error or outcome
    raise AgentUnavailable(f"OpenRouter attempts exhausted: {detail}")


def agent_request(
    agent: str,
    payload: dict,
    schema: dict,
    *,
    key: str | None,
    cost,
    samples: list[str],
    events: list[dict],
    health: dict,
) -> dict | None:
    if not key:
        return None
    if health.get("llm_health") == "failed":
        events.append({"agent": agent, "outcome": "fallback", "reason": health["llm_health_reason"]})
        return None
    try:
        prompt = (PROMPTS / f"{agent}.md").read_text(encoding="utf-8")
        return call_agent(agent, prompt, payload, schema, key=key, cost=cost, samples=samples, events=events)
    except AgentUnavailable as exc:
        if isinstance(exc, PermanentRequestError):
            health.update(llm_health="failed", llm_health_reason=str(exc))
        events.append({"agent": agent, "outcome": "fallback", "reason": str(exc)})
        if isinstance(exc, PermanentRequestError) and any(event["outcome"] == "valid" for event in events):
            raise RestartWithoutLLM from None
        return None
