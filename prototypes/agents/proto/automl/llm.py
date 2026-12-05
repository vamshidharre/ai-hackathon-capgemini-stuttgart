"""Provider-agnostic LLM adapter: one function `LLMClient.complete_json()`.

Backends (LLM_PROVIDER):
  anthropic      official `anthropic` SDK (Messages API). Also used for OpenCode-Zen Claude models
                 by setting LLM_BASE_URL=https://opencode.ai/inference/anthropic/v1
  openrouter     OpenAI-compatible chat/completions at https://openrouter.ai/api/v1
  opencode       OpenAI-compatible chat/completions at https://opencode.ai/inference/openai/v1
  openai_compat  any OpenAI-compatible server (LLM_BASE_URL required: vLLM, Ollama, LM Studio ...)
  mock           returns scripted responses (tests / offline demo)
  none           LLM disabled -> every agent uses its deterministic fallback
Never raises to the caller: returns LLMResult(ok=False, error=...) instead.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

# USD per 1M tokens (input, output). Source: Anthropic price list + models.dev snapshot bundled
# in opencode 1.19.6 (2026-12). Override with LLM_PRICE_IN / LLM_PRICE_OUT.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "openai/gpt-5-mini": (0.25, 2.00),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "deepseek/deepseek-v4-flash": (0.09, 0.18),
    "deepseek-v4-flash-free": (0.0, 0.0),
    "gpt-5-nano": (0.05, 0.40),
}

BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "opencode": "https://opencode.ai/inference/openai/v1",
}
KEY_ENVS = {
    "anthropic": ["LLM_API_KEY", "ANTHROPIC_API_KEY"],
    "openrouter": ["LLM_API_KEY", "OPENROUTER_API_KEY"],
    "opencode": ["LLM_API_KEY", "OPENCODE_API_KEY"],
    "openai_compat": ["LLM_API_KEY", "OPENAI_API_KEY"],
}


def load_dotenv(path: str | os.PathLike = ".env") -> None:
    """Minimal .env loader (no dependency). Existing env vars win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class LLMConfig:
    provider: str = "none"
    model: str = ""
    api_key: str | None = None
    base_url: str | None = None
    max_calls: int = 4               # hard cap per run (strategist + 2 reviewer + doc)
    max_total_tokens: int = 40_000   # hard cap per run (in + out)
    max_output_tokens: int = 4_000
    timeout_s: float = 60.0
    effort: str = "low"              # anthropic output_config.effort (thinking depth)
    price_in: float | None = None
    price_out: float | None = None

    @classmethod
    def from_env(cls) -> "LLMConfig":
        load_dotenv()
        provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
        key = None
        for env in KEY_ENVS.get(provider, []):
            if os.getenv(env):
                key = os.getenv(env)
                break
        f = lambda k, d: float(os.environ[k]) if os.getenv(k) else d  # noqa: E731
        return cls(
            provider=provider,
            model=os.getenv("LLM_MODEL", ""),
            api_key=key,
            base_url=os.getenv("LLM_BASE_URL") or BASE_URLS.get(provider),
            max_calls=int(os.getenv("LLM_MAX_CALLS", 4)),
            max_total_tokens=int(os.getenv("LLM_MAX_TOTAL_TOKENS", 40_000)),
            max_output_tokens=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", 4_000)),
            timeout_s=f("LLM_TIMEOUT_S", 60.0),
            effort=os.getenv("LLM_EFFORT", "low"),
            price_in=f("LLM_PRICE_IN", None),
            price_out=f("LLM_PRICE_OUT", None),
        )


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    data: dict | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


@dataclass
class CallRecord:
    agent: str
    attempt: int
    ok: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    error: str | None = None


@dataclass
class UsageLedger:
    calls: list[CallRecord] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.calls)

    @property
    def total_cost(self) -> float:
        return round(sum(c.cost_usd for c in self.calls), 6)

    def to_json(self) -> dict:
        return {"n_calls": len(self.calls), "input_tokens": sum(c.input_tokens for c in self.calls),
                "output_tokens": sum(c.output_tokens for c in self.calls),
                "total_tokens": self.total_tokens, "cost_usd": self.total_cost,
                "calls": [asdict(c) for c in self.calls]}


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def extract_json(text: str) -> dict:
    """Parse the first JSON object in `text` (tolerates ```json fences / preamble)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_BLOCK.search(text)
        if not m:
            raise ValueError("no JSON object found in model output")
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON must be an object")
    return obj


class LLMClient:
    def __init__(self, cfg: LLMConfig | None = None,
                 mock_responder: Callable[[str, str, str], str] | None = None):
        self.cfg = cfg or LLMConfig.from_env()
        self.ledger = UsageLedger()
        self._mock = mock_responder

    # ---- public -------------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        if self.cfg.provider == "mock":
            return self._mock is not None
        return self.cfg.provider not in ("", "none") and bool(self.cfg.api_key) and bool(self.cfg.model)

    def budget_left(self, est_tokens: int = 0) -> bool:
        return (len(self.ledger.calls) < self.cfg.max_calls
                and self.ledger.total_tokens + est_tokens <= self.cfg.max_total_tokens)

    def complete_json(self, agent: str, system: str, user: str, attempt: int = 1) -> LLMResult:
        """One chat call that must return a JSON object. Never raises."""
        if not self.enabled:
            return LLMResult(ok=False, error="llm_disabled")
        if not self.budget_left(est_tokens=len(system + user) // 3):
            return LLMResult(ok=False, error="llm_budget_exhausted")
        t0 = time.time()
        try:
            if self.cfg.provider == "mock":
                res = LLMResult(ok=True, text=self._mock(agent, system, user),
                                input_tokens=len(system + user) // 4)
                res.output_tokens = len(res.text) // 4
            elif self.cfg.provider == "anthropic":
                res = self._anthropic(system, user)
            else:
                res = self._openai_compat(system, user)
            res.data = extract_json(res.text)
        except Exception as e:  # network, auth, rate limit, bad JSON ... all non-fatal
            res = locals().get("res") or LLMResult(ok=False)
            res.ok, res.error = False, f"{type(e).__name__}: {str(e)[:300]}"
        res.latency_s = round(time.time() - t0, 2)
        if not res.cost_usd:
            res.cost_usd = self._price(res.input_tokens, res.output_tokens)
        self.ledger.calls.append(CallRecord(agent, attempt, res.ok, res.input_tokens, res.output_tokens,
                                            res.cost_usd, res.latency_s, res.error))
        return res

    # ---- backends -----------------------------------------------------------------------
    def _anthropic(self, system: str, user: str) -> LLMResult:
        import anthropic  # lazy: only needed when this backend is selected
        client = anthropic.Anthropic(api_key=self.cfg.api_key, base_url=self.cfg.base_url,
                                     timeout=self.cfg.timeout_s, max_retries=2)
        extra = {"output_config": {"effort": self.cfg.effort}} if self.cfg.effort else {}
        msg = client.messages.create(
            model=self.cfg.model,
            max_tokens=self.cfg.max_output_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            **extra,
        )
        if msg.stop_reason == "refusal":
            raise RuntimeError("model refused")
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return LLMResult(ok=True, text=text, input_tokens=msg.usage.input_tokens,
                         output_tokens=msg.usage.output_tokens)

    def _openai_compat(self, system: str, user: str) -> LLMResult:
        import httpx
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json"}
        if self.cfg.provider == "openrouter":
            headers |= {"X-Title": "agentic-automl"}
        body = {"model": self.cfg.model, "max_tokens": self.cfg.max_output_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}}
        last_err = None
        for attempt in range(3):  # transport-level retries (429/5xx) with backoff
            r = httpx.post(url, headers=headers, json=body, timeout=self.cfg.timeout_s)
            if r.status_code == 400 and "response_format" in r.text and "response_format" in body:
                body.pop("response_format")  # server does not support JSON mode -> prompt-only JSON
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            j = r.json()
            u = j.get("usage") or {}
            return LLMResult(ok=True, text=j["choices"][0]["message"]["content"] or "",
                             input_tokens=int(u.get("prompt_tokens", 0)),
                             output_tokens=int(u.get("completion_tokens", 0)),
                             cost_usd=float(u.get("cost", 0) or 0))  # OpenRouter reports cost
        raise RuntimeError(last_err or "openai_compat: retries exhausted")

    def _price(self, tin: int, tout: int) -> float:
        pin, pout = PRICES.get(self.cfg.model, (0.0, 0.0))
        pin = self.cfg.price_in if self.cfg.price_in is not None else pin
        pout = self.cfg.price_out if self.cfg.price_out is not None else pout
        return round((tin * pin + tout * pout) / 1e6, 6)
