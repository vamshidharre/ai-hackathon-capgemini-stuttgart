# Case 3 · Agentic AutoML — Hackathon Execution Plan

**Event:** AI Hackathon × Capgemini | START Stuttgart (Saturday, Dec 5, 2026)  
**Case Partner:** Capgemini · Marc Pfitzenmaier  
**Submission Deadline:** 8:00 PM · **Pitches:** 8:10 PM (6 minutes)

---

## 1. Objective
Build a **multi-agent workflow** that takes **any tabular classification dataset** and autonomously produces a **validated, locally deployable Python ML project**—maximizing model quality while minimizing human intervention, runtime, and LLM token cost.

---

## 2. Judging Criteria & How We Win

| Weight | Criterion | Strategy |
| :--- | :--- | :--- |
| **30%** | **Output & Model Quality** | Optimize for **macro-F1**, **balanced accuracy**, and **false-positive rate** using stratified CV, class-imbalance handling, threshold tuning, and `Optuna` over strong classical baselines (`LogisticRegression`, `RandomForest`, `HistGradientBoosting` / `LightGBM` / `XGBoost`). |
| **25%** | **Workflow Reusability & Autonomy** | Zero dataset-specific hardcoding. Dynamically infer target/feature types, handle missing values/categoricals/ID columns, and test on at least **2–3 different unseen tabular datasets** before 8:00 PM. |
| **20%** | **Workflow Reliability & Runtime** | Keep heavy computation in deterministic Python tools; use strict JSON schemas for agent handoffs, bounded retry loops, and wall-clock budgets per Optuna study. |
| **15%** | **Workflow Cost Efficiency** | Never send raw CSV rows to the LLM—only send compact summary statistics (`profile.json`). Log token usage & runtime per run. |
| **10%** | **Pitch** | 6-minute story + live demo running the pipeline on a fresh CSV and showing generated tests passing locally. |

---

## 3. System Architecture (Tool-First Multi-Agent Pipeline)

**Core Principle:** *Deterministic Python handles the math; LLM agents handle the reasoning, strategy, and error recovery.*

```text
Input CSV + target_col (optional auto-detect)
   │
   ▼
[1. Profiler Tool (Python)] ──► profile.json (shape, dtypes, missing %, cardinality, imbalance, leakage/ID flags)
   │
   ▼
[2. Strategist Agent (LLM)] ──► strategy.json (drop IDs/leaky cols, preprocessing plan, candidate models, metric priority)
   │
   ▼
[3. Trainer & Tuner Tool (Python + scikit-learn + Optuna)] ──► Stratified K-Fold CV + threshold tuning + best pipeline.joblib
   │
   ▼
[4. Evaluator & QA Agent (LLM + Python)] ──► Checks overfitting, FPR, macro-F1, balanced accuracy; triggers 1 bounded refinement if needed
   │
   ▼
[5. Packager Tool + Agent] ──► Generates clean, locally deployable Python project + runs pytest
```

### Target Repository Structure
```text
agentic-automl/
├── orchestrator/
│   ├── main.py              # CLI entrypoint: python -m orchestrator.main --data <csv> --target <col>
│   ├── agents.py            # Lightweight LLM calls (OpenRouter) with strict JSON outputs + token tracker
│   ├── profiler.py          # Deterministic tabular profiler (pandas/numpy) -> profile.json
│   ├── trainer.py           # Preprocessing Pipeline + Optuna tuning + threshold optimization
│   ├── evaluator.py         # Macro-F1, balanced accuracy, FPR, confusion matrix, run report
│   └── packager.py          # Emits standalone deployable Python project + pytest suite
├── templates/               # Clean Jinja2 / Python templates for generated project
├── runs/                    # Logged metrics, token cost, and runtime per run
└── tests/                   # End-to-end tests on multiple tabular datasets
```

### Generated Output Project (Per Dataset)
Each run outputs a self-contained, locally deployable folder:
```text
output_model_project/
├── model.joblib             # Serialized scikit-learn Pipeline (preprocessor + classifier)
├── predict.py               # CLI / Python inference script (batch CSV or single JSON)
├── requirements.txt         # Pinned dependencies
├── metrics.json             # CV macro-F1, balanced accuracy, FPR, chosen threshold
├── model_card.md            # Data profile summary, features used/dropped, evaluation results
└── tests/
    └── test_inference.py    # Automated pytest verifying schema, predictions, and latency
```

---

## 4. Execution Timeline (11:45 AM – 8:00 PM)

| Time | Phase | Concrete Tasks | Verification / Done Check |
| :--- | :--- | :--- | :--- |
| **11:45 – 12:30** | **Setup & Data Inspection** | Set up Python venv, verify OpenRouter API key, inspect the provided curated tabular dataset, and download 1–2 public benchmark CSVs (different schemas/imbalance) to test reusability. | API call works; dataset schema & target understood. |
| **12:30 – 1:30** | **Profiler + 1:00 PM Office Hours** | Build `profiler.py` (outputs compact `profile.json` without leaking raw rows). Attend **1:00 PM Office Hours** with Marc Pfitzenmaier to confirm metric priorities (macro-F1 vs. FPR) and expected deliverable format. | `profiler.py` produces valid `profile.json` in <2s. |
| **1:30 – 3:30** | **Core Trainer & Evaluator** | Build `trainer.py` (`ColumnTransformer` + `Optuna` over `HistGradientBoosting`, `RandomForest`, `LogisticRegression`, optional `LightGBM`/`XGBoost`) and `evaluator.py` (stratified CV, macro-F1, balanced accuracy, FPR, threshold tuning). | End-to-end baseline runs on provided dataset with logged metrics. |
| **3:30 – 5:00** | **Agent Orchestration & Cost Tracking** | Implement `agents.py` (Strategist + Evaluator QA with structured JSON & bounded 1-retry error recovery) and token/runtime logger in `main.py`. | Full pipeline runs autonomously with low token count (<5k–10k tokens/run). |
| **5:00 – 6:15** | **Project Packager & Reusability Testing** | Build `packager.py` to generate the standalone Python project + `pytest` suite. Run the exact same pipeline untouched on **2–3 different tabular datasets** (binary, multiclass, imbalanced, missing values). | Generated `pytest` suite passes on all test datasets. |
| **6:15 – 7:15** | **Polish & 6-Minute Pitch** | Prepare 6-minute pitch (*Problem → Tool-First Architecture → Live Demo on unseen CSV → Metrics, Runtime & Token Cost → Next Steps*). Record backup demo video/screenshots in case Wi-Fi hiccups. | Dry-run pitch fits comfortably under 6 minutes. |
| **7:15 – 8:00** | **Final QA & Submission** | Clean repo, ensure **zero API keys/secrets in Git**, verify `README.md` setup instructions, and submit via the Notion Submission Form before **8:00 PM**. | Submission confirmed before 8:00 PM. |

---

## 5. Team Role Split (If 2–4 People)
* **Person 1 (Orchestration & Agents):** `main.py`, `agents.py`, structured prompts, token/cost & runtime tracking.
* **Person 2 (ML Engine):** `profiler.py`, `trainer.py` (Optuna + imbalance/threshold handling), `evaluator.py`.
* **Person 3 (Packaging, Tests & Pitch):** `packager.py`, generated `predict.py` + `pytest` suite, multi-dataset validation, and 6-minute pitch deck.
