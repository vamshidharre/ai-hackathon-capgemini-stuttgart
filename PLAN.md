# Case 3 · Agentic AutoML — Hackathon Execution Plan (v2)

**Event:** AI Hackathon × Capgemini | START Stuttgart (Saturday, Dec 5, 2026)
**Case Partner:** Capgemini · Marc Pfitzenmaier
**Submission Deadline:** 8:00 PM · **Pitches:** 8:10 PM (6 minutes)
**Branch:** `claude/dazzling-johnson-yee0js` (planning first, build after sign-off)

---

## 0. What we measured before planning (recon, ~12:00)

Dataset: *Retail Replenishment Contact Routing* — 64,053 train rows, 15,944 test rows, 37 features, target `contact` (16 classes).

| Finding | Number | Consequence for the design |
| :--- | :--- | :--- |
| Class imbalance | `CONTACT_09` 66.8 %, smallest class `CONTACT_12` = **29 rows** | Class weights mandatory; 5-fold CV max (≥5 minority rows per fold); macro-F1 as optimisation target. |
| Reference baseline (stratified 80/20) | Dummy macro-F1 **0.050** · DecisionTree macro-F1 **0.947**, bal. acc **0.933** | The bar is high. Wins come from the last 2–4 points, not from "any model". |
| Quick LightGBM, 400 trees, no tuning | `class_weight=None` → macro-F1 **0.061** (collapsed!) · `class_weight="balanced"` → macro-F1 **0.968**, bal. acc **0.973** (24 s) | (a) There is real headroom over the baseline. (b) Boosting can silently diverge → the workflow needs a **sanity guard** (compare every candidate against Dummy/DT, discard degenerate ones). |
| Duplicate rows | **7,854** duplicate feature rows in train (12 %), 2,876 test rows identical to a train row | Plain K-fold leaks duplicates across folds → optimistic CV. Use **duplicate-aware `StratifiedGroupKFold`** (group = hash of feature row). Generic, works on any dataset. |
| Missingness | 99.5 % / 99.4 % / 98.8 % / 92.2 % / 16 % in several columns | Missingness carries signal → add `is_missing` indicators, never drop by missing % alone. |
| Dates | 8 ISO date columns, stored as strings | Auto-detect dates; emit days-since-epoch **and all pairwise date differences** (lead times, "inside agreement window") — generic, no column names hardcoded. |
| Near-constant | 3 columns ≈ 100 % one value | Profiler flags them; strategist drops them. |
| High-cardinality IDs | `distributor_id` 206, `assortment_wave_id` 352; 0 % unseen values in test | Native categorical / ordinal encoding + frequency encoding; `row_id` detected as identifier (unique ratio = 1). |
| Environment | Python 3.13, 4 CPU, 15 GB RAM; **pandas 3** (strings are `str` dtype, not `object`) | Type inference must use `is_numeric_dtype`, never `dtype == object`. Pin versions in generated project. |

---

## 1. Objective
A **multi-agent workflow** that takes **any tabular classification CSV** (+ optional target name) and autonomously produces a **validated, locally deployable Python ML project** — maximizing macro-F1 while minimizing human intervention, runtime and LLM tokens.

One command:
```bash
python -m automl run --train data/train.csv --target contact --test data/test_features.csv --budget 600
```

---

## 2. Judging Criteria → Concrete Levers

| Weight | Criterion | What we do | How we prove it in the pitch |
| :--- | :--- | :--- | :--- |
| **30 %** | Model quality | LightGBM / HistGB / ExtraTrees / LogReg with class weights, Optuna under a time budget, top-k probability ensemble, **per-class probability-scaling tuned on OOF predictions for macro-F1** | Table: Dummy 0.05 → DT 0.947 → ours (target ≥ 0.97) on duplicate-aware CV + per-class F1 |
| **25 %** | Reusability & autonomy | Zero dataset-specific code; target auto-detect; LLM only decides on a compact profile; deterministic fallback if the LLM is unavailable | Same command, untouched, on 3–4 different datasets (binary, multiclass, messy synthetic) — live |
| **20 %** | Reliability & runtime | Heavy work in deterministic Python; strict JSON schemas (pydantic) for every agent handoff; bounded retries; wall-clock budget; sanity guard against degenerate models; generated `pytest` must pass | Run log: stages, durations, 0 failures; `pytest` green on generated project |
| **15 %** | Cost efficiency | LLM never sees raw rows — only `profile.json` (~1.5–3k tokens); ≤ 3 LLM calls per run; token + $ logger | `runs/<id>/cost.json`: tokens in/out, $ per run, wall-clock |
| **10 %** | Pitch | Problem → architecture → live run on unseen CSV → metrics/cost → next steps | Recorded backup demo |

---

## 3. Architecture (tool-first, agent-steered)

**Principle:** deterministic Python does the math; LLM agents make *decisions* on compact summaries and handle *recovery*. Every agent output is validated against a schema; if invalid or the API fails → deterministic default policy (the run never dies because of the LLM).

```text
train.csv (+ target?)  ──►  [1] PROFILER (Python)          ─► profile.json  (types, missing %, cardinality,
                                                                             imbalance, date cols, ID/const/leak flags)
                                │
                                ▼
                            [2] STRATEGIST AGENT (LLM, 1 call) ─► strategy.json (validated by pydantic)
                                │   target confirm, cols to drop, feature recipes, model shortlist,
                                │   CV scheme, primary metric, time split per model
                                ▼
                            [3] TRAINER (Python: sklearn + LightGBM + Optuna)
                                │   duplicate-aware StratifiedGroupKFold(5) → OOF probs per model
                                │   Optuna per model within budget → top-k ensemble → OOF class-scaling
                                │   sanity guard: must beat Dummy & default DT, else discard
                                ▼
                            [4] REVIEWER AGENT (LLM, 1 call)  ─► review.json
                                │   reads metrics + per-class F1 + overfit gap → accept | refine(1x, bounded)
                                ▼
                            [5] PACKAGER (Python templates, Jinja2) ─► output project + pytest run
                                │   model card text optionally written by LLM (1 small call)
                                ▼
                            runs/<run_id>/  log.jsonl · cost.json · metrics.json · strategy.json
```

### Why this agent split
* LLM tokens are spent only where judgement is needed (which columns are leaky / IDs / meaningless, which models fit the data size, whether results are good enough).
* Code generation of the output project is **template-based**, not LLM-written → always runs, always passes tests, no tokens.
* The OpenCode / Claude harness is used to **build** the system; the **runtime** agents are plain API calls behind one `llm.py` adapter (provider configurable via `.env`).

### Generic feature engineering (`features.py`, a fitted sklearn transformer → lives inside `model.joblib`)
1. Drop: identifier columns, constant / near-constant (>99.9 % one value), strategist-flagged columns.
2. Dates (auto-detected by parse rate): days-since-epoch, year/month/day-of-week, **pairwise differences** between date columns, sentinel detection (e.g. `2099-12-31` → flag).
3. Missing indicators for every column with 0.1 %–99.9 % missing.
4. Categoricals: ordinal + frequency encoding; native categorical handling for LightGBM; one-hot only for low-cardinality in LogReg.
5. Numerics: passthrough (trees) / impute + scale (LogReg); simple ratios between numeric columns only if strategist asks.

### Model search (`trainer.py`)
* Candidates: `LGBMClassifier(class_weight="balanced")`, `HistGradientBoostingClassifier(class_weight="balanced")`, `ExtraTreesClassifier(class_weight="balanced_subsample")`, `LogisticRegression` (fast sanity model).
* Optuna TPE with `timeout` per model (budget split from strategy), MedianPruner on folds.
* Ensemble: weighted average of OOF probabilities of top-k (weights fitted on OOF).
* Post-processing: per-class multiplicative probability weights optimised on OOF for macro-F1 (coordinate ascent, cheap) → typically +1–3 macro-F1 points on imbalanced data. For binary tasks this degenerates to threshold tuning (and gives the FPR trade-off from the slide).
* Final refit on all training data with the chosen configuration.

---

## 4. Repository layout (to build)

```text
automl/
├── __main__.py        # CLI: run | predict | report
├── orchestrator.py    # stage runner, budgets, retries, run logging
├── profiler.py        # → profile.json
├── llm.py             # provider adapter, JSON-mode, token/$ tracking, retry, fallback
├── agents.py          # Strategist + Reviewer prompts and pydantic schemas
├── policy.py          # deterministic default strategy (fallback + baseline for the agent)
├── features.py        # generic sklearn transformer (dates, missing flags, encodings)
├── trainer.py         # CV, Optuna, ensemble, class-scaling, sanity guard
├── evaluator.py       # macro-F1, balanced acc, weighted-F1, FPR, per-class, confusion matrix
├── packager.py        # renders templates, runs pytest on the generated project
└── templates/         # predict.py, requirements.txt, model_card.md, tests/
tests/                 # unit tests + end-to-end on small datasets
benchmarks/            # dataset generators/loaders for reusability runs
runs/                  # (gitignored) per-run artifacts
data/                  # (gitignored) case dataset stays local
```

### Generated output project (per run)
```text
output/<dataset>_<run_id>/
├── model.joblib        # full pipeline: features + ensemble + class-scaling
├── predict.py          # python predict.py --input x.csv --output preds.csv  (keeps id column)
├── requirements.txt    # pinned versions
├── metrics.json        # CV metrics + per-class + runtime + tokens
├── model_card.md       # data profile, dropped features + reason, results, limitations
├── submission.csv      # if --test was given (row_id,contact format)
└── tests/test_inference.py   # schema, unseen-category robustness, missing columns, latency, determinism
```

---

## 5. Reusability test bed (criterion 25 %)
Must run **unchanged** on:
1. Case dataset (16-class, imbalanced, dates, duplicates).
2. `sklearn` breast cancer (binary, all numeric) — bundled, no network.
3. `sklearn` wine / covtype-subset or digits (multiclass, numeric).
4. **Synthetic "messy" generator** (`benchmarks/make_messy.py`): mixed types, date strings, IDs, constant columns, 20 % missing, rare classes, string target with odd labels.
5. If network allows: 1 OpenML dataset (e.g. `adult`) — optional.

Acceptance: every run finishes within budget, generated `pytest` green, model beats Dummy and DT.

---

## 6. Timeline (local time, now ≈ 12:05)

| Time | Phase | Deliverable / done check |
| :--- | :--- | :--- |
| 12:05–12:45 | **Skeleton + profiler + deterministic policy** | `python -m automl run` profiles and writes `profile.json` for all test-bed datasets in < 3 s |
| 12:45–13:15 | Office hours (13:00) | Confirm: hidden-test scoring = macro-F1? FPR relevance? submission format (`submission.csv` + repo)? LLM provider allowed/cost counted how? |
| 13:15–15:00 | **Features + trainer + evaluator** (no LLM yet) | End-to-end on case data with deterministic policy; dup-aware CV macro-F1 ≥ 0.965; full run ≤ 10 min |
| 15:00–16:15 | **LLM layer**: `llm.py`, Strategist, Reviewer, cost logger, fallback | Run with LLM ≤ 5k tokens; run with API disabled still succeeds |
| 16:15–17:15 | **Packager + generated tests** | Generated project `pytest` green; `predict.py` produces valid `submission.csv` (validated with official `evaluate.py` format checks) |
| 17:15–18:15 | **Reusability sweep + tuning** | All 4 test-bed datasets green; results table auto-generated in `runs/summary.md` |
| 18:15–19:15 | **Pitch + backup recording** | 6-min deck, recorded terminal demo |
| 19:15–20:00 | **Final QA + submission** | No secrets in git, README quickstart verified on clean venv, submitted |

Feature freeze: **18:15**. After that only bug fixes.

---

## 7. Risks & mitigations

| Risk | Mitigation |
| :--- | :--- |
| LLM API down / no key / bad JSON | Schema validation + 1 retry → deterministic `policy.py` fallback; run never fails because of LLM |
| Boosting collapse (seen: macro-F1 0.06) | Sanity guard vs. Dummy/DT on OOF; class weights by default |
| Over-optimistic CV due to duplicates | Duplicate-aware group CV; report both numbers honestly |
| Runtime explosion on larger data | Global `--budget` seconds; Optuna `timeout`; subsample for search, refit on full |
| Rare classes (< 5 rows) in other datasets | Auto-reduce folds to min class count; merge-free (never drop classes) |
| pandas 3 / version drift | `is_numeric_dtype` based inference; pinned `requirements.txt` |
| Committing confidential data / keys | `data/`, `.env`, `runs/`, `output/` gitignored; pre-submit check |

---

## 8. Open decisions (need team input before building)
1. **Runtime LLM provider** for the agents: OpenRouter key vs. OpenCode-provided access vs. Anthropic API — determines `llm.py` adapter and cost numbers.
2. **Team size / role split** (if more than one person builds in parallel).
3. Confirm at office hours whether FPR matters for this multiclass case (we report it per class either way).
