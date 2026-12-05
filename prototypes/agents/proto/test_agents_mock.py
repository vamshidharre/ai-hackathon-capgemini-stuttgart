"""Runs the LLM layer end-to-end with a scripted mock LLM. No network. Exit code 0 = all checks pass."""
import json, sys, traceback
from automl.llm import LLMClient, LLMConfig, extract_json
from automl import agents
from automl.schemas import Strategy, Review

PROFILE = json.load(open("profile_leaky.json"))
CASE_PROFILE = json.load(open("profile.json"))
ok_count = 0


def check(cond, msg):
    global ok_count
    if not cond:
        print("FAIL:", msg); sys.exit(1)
    ok_count += 1
    print("  ok:", msg)


def scripted(responses):
    """mock responder returning queued strings per agent."""
    queues = {k: list(v) for k, v in responses.items()}
    seen_prompts = []

    def responder(agent, system, user):
        seen_prompts.append((agent, len(system), len(user), user))
        return queues[agent].pop(0)
    responder.seen = seen_prompts
    return responder


GOOD_STRATEGY = {
    "drop_columns": [
        {"column": "routing_confirmed_by_team", "reason": "post_outcome", "note": "confirmation happens after routing"},
        {"column": "ticket_no", "reason": "identifier", "note": "sequential ticket number"},
        {"column": "units_per_pack", "reason": "redundant", "note": "rank-identical to wave_order_qty"}],
    "date_features": "parts_and_deltas",
    "date_pairs": [{"start": "compliance_check_date", "end": "store_delivery_date"},
                   {"start": "agreement_start_date", "end": "store_delivery_date"}],
    "date_windows": [{"date": "store_delivery_date", "start": "agreement_start_date", "end": "agreement_end_date"}],
    "missing_indicators": ["compliance_check_date", "is_cross_border_tariff", "wave_lock_date"],
    "sentinel_values": [{"column": "agreement_end_date", "value": "2099-12-31"}],
    "high_cardinality_encoding": "native_categorical", "imbalance": "class_weight_balanced",
    "candidate_models": ["lightgbm", "xgboost"], "tuning_trials": 45, "threshold_tuning": True,
    "cv": {"n_splits": 5, "group_column": None}, "rationale": "x", "confidence": 0.8}

print("1) provider=none -> every agent falls back, nothing raises")
llm = LLMClient(LLMConfig(provider="none"))
s, meta = agents.run_strategist(llm, CASE_PROFILE)
check(meta["source"] == "fallback" and isinstance(s, Strategy), "strategist fallback returns valid Strategy")
check({d.column for d in s.drop_columns} >= {"row_id", "onboarding_mode_code"}, "fallback drops id + near-constant")
check(len(llm.ledger.calls) == 0, "no LLM call made when disabled")

print("2) valid LLM strategy -> accepted, guardrails enforced, trials capped")
resp = scripted({"strategist": [json.dumps(GOOD_STRATEGY)]})
llm = LLMClient(LLMConfig(provider="mock", model="claude-haiku-5-5"), mock_responder=resp)
s, meta = agents.run_strategist(llm, PROFILE)
drops = {d.column for d in s.drop_columns}
check(meta["source"] == "llm", "source=llm")
check({"routing_confirmed_by_team", "ticket_no"} <= drops, "semantic drops (leak + ticket id) kept")
check("row_id" in drops, "hard drop row_id enforced although LLM omitted it")
check(s.date_windows[0].date == "store_delivery_date", "date window (delivery inside agreement) parsed")
check(s.tuning_trials == 30, "tuning trials capped by 900s time budget (45 -> 30)")
print("   repairs:", meta["repairs"])

print("3) first answer broken (markdown + unknown column + bad enum) -> 1 retry -> accepted")
bad = dict(GOOD_STRATEGY, candidate_models=["lightgbm", "tabpfn"])
bad2 = json.loads(json.dumps(GOOD_STRATEGY)); bad2["drop_columns"].append({"column": "customer_name", "reason": "identifier"})
resp = scripted({"strategist": ["```json\n" + json.dumps(bad) + "\n```", json.dumps(GOOD_STRATEGY)]})
llm = LLMClient(LLMConfig(provider="mock", model="claude-haiku-5-5"), mock_responder=resp)
s, meta = agents.run_strategist(llm, PROFILE)
check(meta["source"] == "llm_retry", "schema error -> retried once -> source=llm_retry")
check("tabpfn" in meta["errors"][0], "error message fed back names the offending value")
check("rejected" in resp.seen[1][3], "retry prompt contains the rejection reason")
resp = scripted({"strategist": [json.dumps(bad2), json.dumps(bad2)]})
llm = LLMClient(LLMConfig(provider="mock", model="claude-haiku-5-5"), mock_responder=resp)
s, meta = agents.run_strategist(llm, PROFILE)
check(meta["source"] == "fallback" and len(llm.ledger.calls) == 2, "hallucinated column twice -> deterministic fallback after 2 calls")
check("customer_name" in meta["errors"][0], "semantic check caught invented column")

print("4) non-JSON garbage twice -> fallback")
resp = scripted({"strategist": ["Sure! Here is my plan: drop the IDs.", "I think lightgbm"]})
llm = LLMClient(LLMConfig(provider="mock", model="x"), mock_responder=resp)
s, meta = agents.run_strategist(llm, PROFILE)
check(meta["source"] == "fallback" and isinstance(s, Strategy), "garbage -> fallback Strategy")

print("5) reviewer: discriminated-union actions, invalid action -> retry")
results = {"cv_macro_f1": 0.951, "cv_std": 0.012, "train_macro_f1": 0.999, "cv_balanced_accuracy": 0.95,
           "runtime_s": 180, "budget_s": 900, "model": "lightgbm",
           "per_class": [{"cls": "CONTACT_12", "f1": 0.41, "support": 29}, {"cls": "CONTACT_08", "f1": 0.55, "support": 31}],
           "top_confusions": [["CONTACT_12", "CONTACT_09", 9]],
           "top_features": [["distributor_id", 0.31], ["store_delivery_date", 0.12]],
           "feature_names": [c["name"] for c in PROFILE["columns"]]}
invalid = {"verdict": "refine", "actions": [{"action": "use_deep_learning"}], "rationale": "x"}
valid = {"verdict": "refine", "actions": [{"action": "enable_threshold_tuning"},
                                          {"action": "increase_regularization", "strength": "mild"}],
         "suspected_issues": ["overfitting", "minority_class_failure"], "rationale": "gap .048, weak rare classes"}
resp = scripted({"reviewer": [json.dumps(invalid), json.dumps(valid)]})
llm = LLMClient(LLMConfig(provider="mock", model="claude-haiku-5-5"), mock_responder=resp)
r, meta = agents.run_reviewer(llm, results, iteration=0)
check(meta["source"] == "llm_retry" and r.verdict == "refine" and len(r.actions) == 2, "reviewer refine accepted after retry")
check(r.actions[1].strength == "mild", "typed params parsed (increase_regularization.strength)")
r2, meta2 = agents.run_reviewer(llm, results, iteration=1)
check(meta2["source"] == "rule" and r2.verdict == "accept", "iteration>=1 -> rule-based accept, no LLM call")
bad_refine = {"verdict": "refine", "actions": []}
resp = scripted({"reviewer": [json.dumps(bad_refine), json.dumps(bad_refine)]})
llm = LLMClient(LLMConfig(provider="mock", model="x"), mock_responder=resp)
r, meta = agents.run_reviewer(llm, results, iteration=0)
check(meta["source"] == "fallback", "refine without actions rejected twice -> rule fallback")

print("6) error doctor")
cols = {c["name"] for c in PROFILE["columns"]}
try:
    raise ValueError("could not convert string to float: 'HUB_03' in column distributor_hub_code")
except ValueError as e:
    exc, tb = e, traceback.format_exc()
resp = scripted({"error_doctor": [json.dumps({"action": "drop_column", "column": "distributor_hub_code", "diagnosis": "string in numeric pipeline"})]})
llm = LLMClient(LLMConfig(provider="mock", model="x"), mock_responder=resp)
rec, meta = agents.run_error_doctor(llm, "train", exc, tb, cols, tried=[])
check(rec.action == "drop_column" and rec.column == "distributor_hub_code" and meta["source"] == "llm", "LLM recovery accepted")
resp = scripted({"error_doctor": [json.dumps({"action": "skip_optional_stage"})] * 2})
llm = LLMClient(LLMConfig(provider="mock", model="x"), mock_responder=resp)
rec, meta = agents.run_error_doctor(llm, "train", exc, tb, cols, tried=[])
check(meta["source"] == "fallback" and rec.action == "drop_column", "skipping a mandatory stage refused -> deterministic recovery")

print("7) doc writer: numbers in narrative rejected (anti-hallucination)")
facts = {"target": "contact", "model": "lightgbm", "dropped": ["row_id (identifier)", "ticket_no (identifier)"]}
resp = scripted({"doc_writer": [json.dumps({"summary": "Achieves 0.97 macro-F1.", "limitations": []}),
                                json.dumps({"summary": "Routes SKUs to contacts.", "limitations": ["Rare contacts are harder."]})]})
llm = LLMClient(LLMConfig(provider="mock", model="x"), mock_responder=resp)
t, meta = agents.run_doc_writer(llm, facts)
check(meta["source"] == "llm_retry" and "0.97" not in t.summary, "numeric claim rejected, retry accepted")

print("8) budget: max_calls=2 -> later agents skip LLM")
resp = scripted({"strategist": ["nope", "nope"], "reviewer": [json.dumps(valid)]})
llm = LLMClient(LLMConfig(provider="mock", model="x", max_calls=2), mock_responder=resp)
agents.run_strategist(llm, PROFILE)
r, meta = agents.run_reviewer(llm, results, iteration=0)
check(meta["source"] == "fallback" and "llm_budget_exhausted" in meta["errors"], "budget exhausted -> fallback without calling")
print("   ledger:", json.dumps(llm.ledger.to_json()["n_calls"]))

print("9) real backend misconfigured (no key) -> disabled, fallback")
llm = LLMClient(LLMConfig(provider="anthropic", model="claude-haiku-5-5", api_key=None))
s, meta = agents.run_strategist(llm, PROFILE)
check(meta["source"] == "fallback" and meta["errors"] == ["llm_disabled"], "no API key -> fallback")

print("10) unreachable endpoint -> exception caught, fallback, call logged")
llm = LLMClient(LLMConfig(provider="openrouter", model="anthropic/claude-haiku-5.5", api_key="sk-test",
                          base_url="https://openrouter.ai/api/v1", timeout_s=5))
s, meta = agents.run_strategist(llm, PROFILE)
check(meta["source"] == "fallback" and len(llm.ledger.calls) == 1, "network error -> fallback; " + str(meta["errors"])[:90])

print(f"\nALL {ok_count} CHECKS PASSED")

# ---- prompt size report
print("\nPrompt sizes (chars; tokens ~ chars/4 .. chars/3):")
resp = scripted({"strategist": [json.dumps(GOOD_STRATEGY)], "reviewer": [json.dumps(valid)],
                 "error_doctor": [json.dumps({"action": "drop_column", "column": "distributor_hub_code"})],
                 "doc_writer": [json.dumps({"summary": "Routes SKUs to contacts."})]})
llm = LLMClient(LLMConfig(provider="mock", model="claude-haiku-5-5", max_calls=10), mock_responder=resp)
agents.run_strategist(llm, PROFILE)
agents.run_reviewer(llm, dict(results, feature_names=[c["name"] for c in CASE_PROFILE["columns"]]), 0)
agents.run_error_doctor(llm, "train", exc, tb, {c["name"] for c in CASE_PROFILE["columns"]}, [])
agents.run_doc_writer(llm, facts)
outs = {"strategist": json.dumps(GOOD_STRATEGY), "reviewer": json.dumps(valid)}
for agent, ls, lu, _ in resp.seen:
    o = len(outs.get(agent, "x" * 400))
    print(f"  {agent:13s} system={ls:5d} user={lu:5d} total_in={ls+lu:5d} chars (~{(ls+lu)//4}-{(ls+lu)//3} tok) out~{o} chars")
raw = len(json.dumps(CASE_PROFILE, separators=(",", ":"))); comp = len(agents.render_profile(CASE_PROFILE))
print(f"  profile raw JSON={raw} chars, compact table={comp} chars ({100*(1-comp/raw):.0f}% smaller)")

from automl.schemas import Strategy as _S, Review as _R, Recovery as _Rc, ModelCardText as _M
for m in (_S, _R, _Rc, _M):
    print(f"  schema {m.__name__:14s} json-schema chars={len(json.dumps(m.model_json_schema(), separators=(',', ':')))}")
print("  ledger after 4 agents:", json.dumps({k: v for k, v in llm.ledger.to_json().items() if k != "calls"}))
