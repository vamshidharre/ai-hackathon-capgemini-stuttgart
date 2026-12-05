"""Provider-agnostic LLM adapter: JSON-only completions, token/$ accounting, cache, retry, hard caps.

Uses raw httpx (import 0.09 s) instead of vendor SDKs (anthropic SDK import 1.16 s, openai 0.46 s).
Two wire formats cover every candidate provider:
  * "openai"    POST {base_url}/chat/completions   (OpenRouter, OpenCode/Zen, OpenAI, local vLLM/Ollama)
  * "anthropic" POST {base_url}/v1/messages
`complete_json` NEVER raises to the caller: it returns (None, usage) on any failure, the agent then
falls back to policy.py. All failures are visible in log.jsonl as llm_call events with ok=false.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .contracts import LLMUsage

T = TypeVar("T", bound=BaseModel)

PROVIDERS: dict[str, dict[str, str]] = {
    "openrouter": {"wire": "openai", "base_url": "https://openrouter.ai/api/v1"},
    "openai": {"wire": "openai", "base_url": "https://api.openai.com/v1"},
    "opencode": {"wire": "openai", "base_url": ""},  # set AUTOML_LLM_BASE_URL (confirm at office hours)
    "anthropic": {"wire": "anthropic", "base_url": "https://api.anthropic.com"},
}
# USD per 1M tokens (input, output), Anthropic list prices 2026-11 + OpenRouter ids. Unknown model -> 0.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00),
    "anthropic/claude-haiku-5.5": (0.10, 0.50), "anthropic/claude-sonnet-5.5": (2.00, 10.00),
}
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openrouter": "anthropic/claude-haiku-5.5", "mock": "mock"}


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMClient:
    provider: str = "none"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    timeout_s: float = 30.0
    max_calls: int = 3
    max_tokens_total: int = 12_000
    cache_dir: Path | None = None
    calls_made: int = 0
    tokens_used: int = 0
    usage_log: list[LLMUsage] = field(default_factory=list)

    effort: str = "low"

    def __post_init__(self) -> None:
        if not self.model:
            self.model = DEFAULT_MODELS.get(self.provider, "")

    @property
    def enabled(self) -> bool:
        if self.provider == "mock":
            return True
        return self.provider != "none" and bool(self.api_key) and bool(self.model)

    def disabled_reason(self) -> str | None:
        if self.provider == "none":
            return "provider_none"
        if self.provider != "mock" and not self.api_key:
            return "no_api_key"
        if self.provider != "mock" and not self.model:
            return "no_model"
        if self.calls_made >= self.max_calls:
            return "max_calls_reached"
        if self.tokens_used >= self.max_tokens_total:
            return "token_budget_exhausted"
        return None

    # ------------------------------------------------------------------ public
    def complete_json(self, purpose: str, system: str, user: str, schema: type[T],
                      max_output_tokens: int = 800, retries: int = 1) -> tuple[T | None, LLMUsage]:
        """One logical call (<= 1 + retries HTTP requests). Validates against `schema`.
        On validation error the retry appends the pydantic error message to the prompt (self-repair)."""
        reason = self.disabled_reason()
        if reason:
            return None, LLMUsage(provider=self.provider, model=self.model, purpose=purpose, ok=False, error=reason)
        key = hashlib.sha256(f"{self.provider}|{self.model}|{system}|{user}".encode()).hexdigest()[:24]
        cached = self._cache_get(key)
        if cached is not None:
            try:
                return schema.model_validate_json(cached), LLMUsage(provider=self.provider, model=self.model,
                                                                    purpose=purpose, cached=True)
            except ValidationError:
                pass
        self.calls_made += 1
        usage = LLMUsage(provider=self.provider, model=self.model, purpose=purpose)
        prompt = user
        t0 = time.perf_counter()
        for attempt in range(retries + 1):
            try:
                text, tin, tout = self._post(system, prompt, max_output_tokens)
                usage.input_tokens += tin
                usage.output_tokens += tout
                self.tokens_used += tin + tout
                obj = schema.model_validate_json(extract_json(text))
                self._cache_put(key, obj.model_dump_json())
                usage.latency_s = round(time.perf_counter() - t0, 3)
                usage.usd = self._price(usage)
                return obj, usage
            except ValidationError as e:
                usage.error = f"schema: {str(e)[:300]}"
                prompt = user + f"\n\nYour previous answer was invalid: {str(e)[:500]}\nReturn ONLY valid JSON."
            except Exception as e:  # network, HTTP 4xx/5xx, timeouts, JSON decode
                usage.error = f"{type(e).__name__}: {str(e)[:300]}"
                time.sleep(min(2.0 * (attempt + 1), 4.0))
            if self.tokens_used >= self.max_tokens_total:
                break
        usage.ok = False
        usage.latency_s = round(time.perf_counter() - t0, 3)
        usage.usd = self._price(usage)
        return None, usage

    # ------------------------------------------------------------------ transport
    def _post(self, system: str, user: str, max_out: int) -> tuple[str, int, int]:
        import httpx

        if self.provider == "mock":
            return mock_response(system, user)
        cfg = PROVIDERS.get(self.provider, {"wire": "openai", "base_url": ""})
        base = (self.base_url or cfg["base_url"]).rstrip("/")
        if not base:
            raise LLMUnavailable("no base_url")
        if cfg["wire"] == "anthropic":
            r = httpx.post(f"{base}/v1/messages", timeout=self.timeout_s, headers={
                "x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                # no temperature/top_p: current models reject sampling params; effort keeps thinking cheap
                json={"model": self.model, "max_tokens": max_out + 2000, "system": system,
                      "output_config": {"effort": self.effort},
                      "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            d = r.json()
            text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
            u = d.get("usage", {})
            return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
        r = httpx.post(f"{base}/chat/completions", timeout=self.timeout_s, headers={
            "Authorization": f"Bearer {self.api_key}", "content-type": "application/json"},
            json={"model": self.model, "max_tokens": max_out,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        d = r.json()
        text = d["choices"][0]["message"]["content"] or ""
        u = d.get("usage", {})
        return text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))

    def _price(self, u: LLMUsage) -> float:
        pin, pout = PRICES.get(self.model, (0.0, 0.0))
        return round((u.input_tokens * pin + u.output_tokens * pout) / 1e6, 6)

    def _cache_get(self, key: str) -> str | None:
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{key}.json"
        return p.read_text(encoding="utf-8") if p.is_file() else None

    def _cache_put(self, key: str, text: str) -> None:
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(text, encoding="utf-8")


def mock_response(system: str, user: str) -> tuple[str, int, int]:
    """Offline stand-in for an LLM (LLM provider 'mock'): deterministic, schema-valid answers that exercise
    the same parsing/validation/merge path as a real model. Strategist: drops columns whose NAME looks like
    an identifier or a post-outcome field (the kind of semantic call statistics cannot make)."""
    if "AUTOML_MOCK_RESPONSE" in __import__("os").environ:
        text = __import__("os").environ["AUTOML_MOCK_RESPONSE"]
    elif '"role": "strategist"' in user or "ROLE=strategist" in system:
        cols = re.findall(r"^\| ([^|]+?) \|", user, re.M)
        hint = re.compile(r"(leak|outcome|result|resolved|final_|assigned|_after|ticket_?no|uuid)", re.I)
        drops = [{"column": c, "reason": "post_outcome"} for c in cols if hint.search(c)][:5]
        text = json.dumps({"drop_columns": drops, "force_categorical": [], "imbalance": "both",
                           "rationale": "mock strategist: name-based leak/identifier screen", "confidence": 0.6})
    else:
        text = json.dumps({"verdict": "accept", "action": "none", "columns": [], "imbalance": None,
                           "suspected_issues": ["none"], "rationale": "mock reviewer: accept"})
    return text, (len(system) + len(user)) // 4, len(text) // 4


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> str:
    """Strip markdown fences / prose around the first top-level JSON object."""
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    i, j = text.find("{"), text.rfind("}")
    if i == -1 or j == -1:
        raise ValueError("no JSON object in LLM response")
    json.loads(text[i: j + 1])  # raises JSONDecodeError early with a clear message
    return text[i: j + 1]
