"""Verify one small structured request per configured OpenRouter model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator.config import LLM_FALLBACK_MODEL, LLM_MODEL
from orchestrator.cost import CostTracker
from orchestrator.llm import AgentUnavailable, call_agent, load_key
from orchestrator.schemas import TEXT, object_schema


def main():
    key = load_key()
    if not key:
        print("OpenRouter credential unavailable")
        return 1
    failed = False
    for model in (LLM_MODEL, LLM_FALLBACK_MODEL):
        tracker = CostTracker()
        try:
            try:
                answer = call_agent("smoke", "Respond with status ok.", {"check": "connectivity"},
                                    object_schema(status=TEXT), key=key, cost=tracker,
                                    samples=[], events=[], models=(model,))
                ok = answer["status"].lower() == "ok"
                reason = "unexpected status" if not ok else ""
            except AgentUnavailable as exc:
                ok, reason = False, str(exc)
            usage = tracker.snapshot()["llm"]["requests"][0]
            ok = ok and usage["cost_source"] == "openrouter"
            print(f"{model} {'ok' if ok else 'fail'} | tokens {usage['tokens_in']} in / "
                  f"{usage['tokens_out']} out | USD {usage['cost_usd']} ({usage['cost_source']}) {reason}".rstrip())
            failed |= not ok
        finally:
            tracker.close()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
