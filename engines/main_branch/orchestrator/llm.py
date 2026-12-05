"""Structured OpenRouter requests with a local data-residency guard."""

import json
import math
import os
import random
import re
from pathlib import Path

import httpx
from dotenv import dotenv_values
from jsonschema import Draft202012Validator

from orchestrator.config import (
    LLM_BASE_URL, LLM_FALLBACK_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_TIMEOUT_SECONDS,
    LLM_USD_PER_MILLION, USD_PER_EUR,
)

PROMPTS = Path(__file__).with_name("prompts")
MAX_OUTPUT = {"profiler": 1400, "modeler": 200, "evaluator": 400, "packager": 1050}
SECRET_PATTERN = re.compile(r"\bsk-(?:[a-zA-Z0-9]+-)*[a-zA-Z0-9]{20,}\b")


class AgentUnavailable(Exception):
    """The deterministic agent should handle this request."""


class PermanentRequestError(AgentUnavailable):
    """The run should stop issuing LLM requests."""


class RestartWithoutLLM(Exception):
    """Discard prior LLM decisions after a terminal provider error."""


def load_key():
    from_environment = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if from_environment:
        return from_environment
    settings = dotenv_values(
        Path(__file__).resolve().parents[1] / ".env", encoding="utf-8-sig", interpolate=False,
    )
    return (settings.get("OPENROUTER_API_KEY") or "").strip() or None


def residency_samples(table, dictionary="", limit=200):
    values = set()
    for column in table:
        series = table[column].dropna()
        series = series.sample(min(300, len(series)), random_state=0)
        values.update(
            value.strip() for value in series
            if isinstance(value, str) and value.strip() and not value.strip().isnumeric()
        )
    permitted = set(table.columns)
    candidates = sorted(value for value in values - permitted if value not in dictionary)
    if len(candidates) <= limit:
        return candidates
    return random.Random(0).sample(candidates, limit)


def check_residency(text, samples):
    if SECRET_PATTERN.search(text) or any(
        re.search(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", text) for value in samples
    ):
        raise AgentUnavailable("Data residency guard refused a sampled cell value or credential")


def payload_strings(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield key
            yield from payload_strings(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from payload_strings(value)
    elif isinstance(payload, str):
        yield payload


def call_agent(agent_name, system_prompt, payload, schema, *, key, cost, samples, events, models=None):
    if not key:
        raise AgentUnavailable("OpenRouter credential unavailable")
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if key in content or key in system_prompt:
        raise AgentUnavailable("Data residency guard refused a credential")
    check_residency("\n".join(payload_strings(payload)), samples)
    validator = Draft202012Validator(schema)
    for model in models or (LLM_MODEL, LLM_MODEL, LLM_FALLBACK_MODEL):
        usage = {}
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
                    "temperature": LLM_TEMPERATURE, "max_tokens": MAX_OUTPUT.get(agent_name, 32),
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
            elif key in reply or SECRET_PATTERN.search(reply):
                validation_error = "Credential-like text in response"
            else:
                candidate = json.loads(reply)
                error = next(validator.iter_errors(candidate), None)
                if error is None:
                    result, outcome = candidate, "valid"
                else:
                    # The schema path names contract fields without logging the rejected value.
                    location = "/".join(map(str, error.absolute_schema_path))
                    validation_error = f"Schema validation failed at {location}"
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
            input_price, output_price = LLM_USD_PER_MILLION[model]
            cost_usd = (tokens_in * input_price + tokens_out * output_price) / 1_000_000
            source = "estimated"
        elif cost_usd is None:
            source = "unavailable"
        cost.record_llm(
            agent_name, model=model, tokens_in=tokens_in, tokens_out=tokens_out,
            cost_usd=cost_usd, cost_eur=None if cost_usd is None else cost_usd / USD_PER_EUR,
            cost_source=source, outcome=outcome,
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


def agent_request(agent, payload, schema, *, key, cost, samples, events, health):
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
