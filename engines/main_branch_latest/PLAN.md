# Case 3 · Agentic AutoML · Hackathon Execution Plan

**Event:** AI Hackathon × Capgemini | START Stuttgart (Saturday, Dec 5, 2026)
**Case Partner:** Capgemini · Marc Pfitzenmaier
**Submission:** by 7:45 PM (hard deadline 8:00 PM) · **Pitch:** 8:10 PM, 6 minutes

---

## 1. The task in one paragraph

**Retail Replenishment Contact Routing.** Route each SKU row to one of **16 contacts** (`contact`, `CONTACT_01`..`CONTACT_16`). We get `data/train.csv` (64,053 labeled rows, 37 features) and `data/test_features.csv` (15,944 rows, no labels). The jury scores our predictions on the hidden test labels: **macro-F1 primary**, balanced accuracy secondary, weighted-F1 and accuracy diagnostic. We must beat the majority-class baseline and the official `DecisionTreeClassifier` in `baseline/baseline_model.py` before runtime, tokens and autonomy count. The brief also asks for a **multi-agent workflow** that profiles, selects and tunes, evaluates, and produces a clean, tested, locally deployable Python project, and that stays reusable when the data changes.

**Deliverables:**
1. `predictions.csv`: exactly 15,944 rows, columns `row_id,contact`, every test `row_id` once (checked with the loader in `baseline/evaluate.py`).
2. The generated, tested output project (§9).
3. **An on-demand entry point in OpenCode** (§9a). The case slide asks for "a reusable, on-demand agentic capability that automates end-to-end ML delivery", so a user inside the provided harness can say "build a classifier for this table" and get the same pipeline.
4. The workflow repo + results table + pitch.

---

## 2. What the data says (measured at 12:10, before writing this plan)

All scores are **5-fold StratifiedGroupKFold** on train, with exact-duplicate rows kept in the same fold (see fact 3).

| Model | Macro-F1 (mean ± std) | Time (16 cores) |
| :--- | :--- | :--- |
| DecisionTree depth 20 (**official baseline**) | **0.909 ± 0.015** | 3 s |
| DecisionTree depth 20, balanced | 0.898 ± 0.013 | 3 s |
| HistGradientBoosting, balanced | 0.925 ± 0.020 | 31 s |
| **LightGBM, default** | **0.06 – 0.11** (collapses) | 6 s per fit |
| **LightGBM, `class_weight="balanced"`**, raw dates | **0.953 ± 0.014** | 146 s |
| LightGBM, balanced, engineered date features | 0.954 ± 0.013 | 94 s |

**Facts that shape the plan:**

1. **Severe imbalance.** `CONTACT_09` = 66.8%, `CONTACT_13` = 16.6%. Eight classes have under 1% each; `CONTACT_12` has 29 rows, `CONTACT_08` 31. A validation fold holds 6–9 of them, so **macro-F1 moves ±0.015 between folds. Differences under ~0.02 are noise.**
2. **Default LightGBM collapses to 0.06 macro-F1** (accuracy 0.65) on this data. Class weights fix it (0.95). An unsupervised AutoML run can ship a broken model without noticing. That's the job of our Evaluator agent, and it's our demo (§12).
3. **Train has 7,854 duplicate feature rows**, and 18% of test rows exactly match a train row. The organizers split train/test "group-aware", but the group key (probably a SKU id) isn't in the data: no column combination reproduces it. **A plain stratified split leaks duplicates across folds and inflates the score:** the official DecisionTree shows 0.952 on the baseline script's own 80/20 split vs 0.909 grouped. We validate with duplicates grouped.
4. **Two ID columns carry most of the signal:** `assortment_wave_id` (42% of LightGBM gain; on its own it predicts the contact for 92% of rows) and `distributor_id` (25%). **All 350 test waves appear in train**, and only 3 test distributors are unseen, so these are legitimate features for this test set. On new data with new waves they won't help, so the model must handle unseen categories without crashing.
5. **Engineered date features add nothing measurable** for LightGBM (0.954 vs 0.953), but cut training time by a third. Don't spend the afternoon on feature engineering.
6. **Three constant columns** (`onboarding_mode_code`, `buyer_review_code`, `catalog_source_channel`: one value + 2 NaNs). `catalog_approval_type` has one value; its missingness is the signal. Missingness is meaningful in 5 columns (99.5%, 98.8%, 99.3%, 92.2%, 16.3% null). `agreement_end_date = 2099-12-31` is a sentinel for "evergreen".
7. **Environment:** Python 3.14.3, pandas 2.3.3, scikit-learn 1.8.0, numpy 2.4.2, LightGBM 4.7.0 are installed. **Optuna is not installed.** 16 CPU cores.

**Consequence:** a 20-line script with `LGBMClassifier(class_weight="balanced")` already beats the baseline by ~0.045. The score is nearly settled. **The scoreable difference between teams will be honest validation, reliability, reusability, cost and the pitch.** Plan time accordingly: little on tuning, a lot on the workflow.

---

## 3. Ask Marc (before 12:30)

Most of the original questions are answered by the package. Still open:

1. **Reusability scoring:** will the jury run our workflow on **new data**? Same schema with new rows, or a completely different dataset?
2. **How do we hand in `predictions.csv`?** Via the Notion form, or in the repo?
3. **FPR** is in the judging criteria but not in the dataset's metric table. Report macro one-vs-rest FPR, or ignore it?
4. **Harness:** must the workflow run inside OpenCode, or is a Python orchestrator calling an LLM API fine? Which LLM access do we get?
5. **Can the dataset go in a public repo?** Default until answered: git-ignore `data/` and the zip.

---

## 4. The four agents

The orchestrator (`main.py`) is a **deterministic state machine**: fixed step order, every agent output validated against a JSON schema, hard time and retry limits. An LLM picking the order of a fixed workflow would cost tokens and add failures for no gain.

Each agent gets compact JSON, may call only its listed tools, and must return schema-valid JSON. **Fallback:** if an agent fails, times out, or returns invalid JSON twice, the orchestrator uses that agent's deterministic default and logs `"agent": "fallback"`. A run never dies because of the LLM. **With every agent on fallback the pipeline must still beat the baseline.** That's the walking skeleton (§10).

| Agent | Tools (Python, deterministic) | What only the agent decides | Deterministic fallback |
| :--- | :--- | :--- | :--- |
| **1. Profiler** | `profile_table` (dtypes, missing %, cardinality, near-constant, unique-per-row IDs, date-parse check, far-future sentinel dates, single-feature purity) | Reads the profile **plus the data dictionary if given** (`--docs docs/data_dictionary.md`) and returns a **feature plan** from a fixed transform menu: `drop`, `categorical`, `missing_indicator`, `date_to_days`, `date_diff(a,b)`, `date_in_window(x,start,end)`, `sentinel_flag(col,value)`, `equals(a,b)`. Each choice with a one-line reason. On this data: drop `row_id` ("not a predictive feature") and the 3 constants, flag `2099-12-31` as evergreen, add missing indicators where the dictionary says nulls mean something, compare `buying_office_id` and `distribution_center_id` (shared vocabulary). Also: target detection when `--target` isn't given, and semantic leakage (a column recorded after the outcome). | Drop unique IDs and constant columns; dates to days; strings categorical; target must be given. |
| **2. Modeler** | `cross_validate(spec)`, `tune(spec, budget)` | From a menu: model families (`lgbm`, `hgb`, `dt`), imbalance handling (`balanced` / none), budget split, whether to tune at all. | `lgbm` with `class_weight="balanced"`, fixed sensible params, no tuning. |
| **3. Evaluator** | `evaluate` (grouped-CV OOF macro-F1 ± std, balanced accuracy, weighted-F1, accuracy, per-class F1, **same-fold baseline scores**) | Diagnoses and returns **one** action: `switch_class_weights`, `drop_columns[list]`, `treat_as_categorical[list]`, `increase_regularization`, `fall_back_to[model]`, `accept`. Hard rules it cannot override: **reject if macro-F1 ≤ official baseline on the same folds, or if any class with ≥ 20 rows has F1 = 0.** Max 1 refinement round. | Apply the hard rules; if rejected, `fall_back_to: lgbm balanced`. |
| **4. Packager** | `render_project`, `write_predictions` (+ format check against `evaluate.py`'s loader), `run_pytest`, `fresh_venv_test` | Writes `model_card.md` in plain language: what the model does, which columns were dropped and why, honest grouped-CV scores, which contacts it is weak on, when not to trust it (e.g. unseen waves). | Template-only model card with the tables. |

Code files (predict script, tests) come from templates. An LLM never writes code that ships.

**LLM:** one cheap, fast model, temperature 0, named in `config.py`. Provider depends on §3 Q4. Pick it at setup and don't switch mid-day.

---

## 5. Pipeline

```text
train.csv  --target contact  [--test test_features.csv] [--docs data_dictionary.md] [--mode demo|full]
  │
  ▼
[1] Profiler agent ──► profile.json + feature_plan.json (drops, transforms, reasons)
  │
  ▼
[2] Modeler agent ──► model spec ──► cross_validate / tune  (grouped CV on train)
  │
  ▼
[3] Evaluator agent ──► metrics.json (+ baselines) ──► accept, or one action ⇒ rerun [2]-[3] once
  │
  ▼
    refit on all of train.csv
  │
  ▼
[4] Packager agent ──► output project + predictions.csv ──► pytest in a fresh venv ──► done
```

---

## 6. Evaluation protocol

1. **Folds:** `StratifiedGroupKFold(5)`; group = hash of all feature values, so exact duplicates never sit on both sides (fact 3). Same folds for every model and the baselines.
2. **Report mean ± std** of macro-F1 from out-of-fold predictions, plus balanced accuracy, weighted-F1, accuracy, per-class F1, macro one-vs-rest FPR. Only call a change an improvement if it beats the current best by more than one std (~0.015).
3. **Always show the two official baselines** (majority class, DecisionTree depth 20) on the same folds.
4. **Final model:** refit the accepted spec on all of `train.csv`, predict `test_features.csv`.
5. **No holdout split:** the organizers hold the real test set; grouped CV is our estimate. For datasets with no test file, the pipeline still reports grouped CV.
6. **Rare classes:** folds = `min(5, smallest class count)`; a class with < 2 rows is dropped with a warning (doesn't happen here: smallest has 29).

**Tuning (stretch, not the core):** Optuna (`pip install optuna`) over LightGBM `num_leaves`, `min_child_samples`, `learning_rate`, `n_estimators`, regularization, on **3-fold** grouped CV, hard 4-minute budget. A 5-fold LightGBM run costs ~100 s here, so this is ~10 trials. Keep tuned params only if they beat the defaults by > 1 std. **Cheaper and safer first:** average 3 seeds of LightGBM.

---

## 7. Runtime, tokens, data residency

| Mode | Wall clock target (16 cores) | What runs |
| :--- | :--- | :--- |
| `demo` | ≤ 60 s | 1 grouped holdout fold, LightGBM 150 trees at lr 0.1, no tuning, refit skipped |
| `full` | ≤ 8 min | 5-fold grouped CV, baselines, optional 4-min tuning, refit, predictions |

Check both targets at the 3:00 PM integration checkpoint. If `full` is over, drop tuning first.

- **Tokens:** target **< 12k per run**. Expected: Profiler ~6k (profile ~3k + dictionary ~2k + answer), Modeler ~1.5k, Evaluator ~2k, Packager ~2k. Each call logged with tokens and cost in `runs/<run_id>/run_log.json`.
- **Data residency:** the LLM sees column names, statistics and the data dictionary. **Never rows or cell values.** Date and sentinel detection happen in Python.

---

## 8. Reusability tests

Same command, untouched, on:

1. **The case dataset** (with and without `--docs`, to show what the dictionary adds).
2. **`tests/data/gauntlet.csv`**, synthetic, built before 3:00 PM: datetime strings, free text, a > 1,000-level categorical, an int that is really a category, a constant and a unique ID column, a 3-row class, a string target with a few missing labels, duplicate rows, and a planted post-outcome leak with single-feature AUC ~0.85.
3. **OpenML `adult`** (binary, categoricals, missing values) via `sklearn.datasets.fetch_openml`.
4. **OpenML `car`** (small multiclass).

**Done means:** all 4 produce a passing output project, and none of them needed a code change.

---

## 9. Generated output project

```text
output_model_project/
├── model.joblib          # sklearn Pipeline: feature plan transforms + classifier
├── feature_plan.json     # what the Profiler decided, with reasons
├── predict.py            # CSV in → CSV with row_id + prediction; or one JSON row
├── requirements.txt      # exact versions of the training env (sklearn, lightgbm, pandas, numpy pinned ==)
├── metrics.json          # grouped-CV scores ± std, baselines, per-class F1
├── model_card.md         # written by the Packager agent
├── README.md             # install + predict in 3 commands
└── tests/
    └── test_inference.py # loads model; schema check; predicts on sample rows; outputs are valid
                          # classes; unseen category and missing column values don't crash.
```

**Deploy test:** new venv → `pip install -r requirements.txt` → generated `pytest`. Python 3.14 is new, so confirm the pinned wheels install cleanly in the first fresh-venv run, not at 7 PM.

## 9a. OpenCode command wrapper (on-demand capability)

A thin wrapper, no new logic: the command collects the arguments and runs the same CLI. The pipeline stays the same with or without the harness.

- **File:** a project command, e.g. `.opencode/command/automl.md` (check OpenCode's docs for the current command/skill folder and frontmatter before writing it).
- **What it does:** takes `$ARGUMENTS` (data path, target, optional test file and docs), runs `python -m orchestrator.main ... --mode full`, then reads `runs/<run_id>/run_log.json` and `metrics.json` and replies with: grouped-CV macro-F1 vs both baselines, columns dropped and why, path to the output project and `predictions.csv`, tokens and runtime.
- **Rules for the harness agent, written in the command:** don't edit code, don't retry with different settings, don't read the CSV itself (data residency). If the run fails, report the error and the log path.
- **Done check:** `/automl data/train.csv contact --test data/test_features.csv --docs docs/data_dictionary.md` inside OpenCode gives the same scores as the CLI run.
- If Marc says the workflow must run **inside** OpenCode (§3 Q4), this wrapper is the entry point and the plan doesn't change. If not, it's still the demo of "on-demand".

## Repository structure

```text
├── baseline/ docs/ data/   # organizer package (data/ git-ignored unless Marc says otherwise)
├── orchestrator/
│   ├── main.py      # python -m orchestrator.main --data data/train.csv --target contact
│   │                #   --test data/test_features.csv --docs docs/data_dictionary.md --mode full
│   ├── config.py    # LLM model, budgets, thresholds
│   ├── llm.py       # one LLM client: schema validation, retries, timeout, token log
│   ├── agents.py    # the 4 agents: prompts, schemas, fallbacks
│   ├── tools/       # profile_table, transforms, cross_validate, tune, evaluate,
│   │                #   render_project, write_predictions, run_pytest, fresh_venv_test
│   └── templates/
├── .opencode/command/automl.md   # on-demand entry point (§9a)
├── runs/            # run logs (git-ignored except the results table)
└── tests/
    ├── data/gauntlet.csv
    ├── test_reusability.py
    └── test_deploy_fresh_venv.py
```

---

## 10. Timeline (from 12:15 PM)

| Time | What | Done check |
| :--- | :--- | :--- |
| **12:15 – 12:30** | venv, `pip install optuna`, LLM access works, pick the model. **Ask Marc the §3 questions.** Profiling is already done (§2). | One LLM call returns valid JSON. Answers written in §3. |
| **12:30 – 1:30** | **Walking skeleton, all agents on fallback:** profile → fallback plan → LightGBM balanced → grouped CV + baselines → refit → `predictions.csv` → project → pytest. | `predictions.csv` passes the `evaluate.py` loader check; CV macro-F1 ≈ 0.95. **This is a valid submission. Save a copy.** |
| 1:00 | Office hours: one person goes; the others keep building. | |
| **1:30 – 3:00** | Parallel (see §11): `llm.py` + Profiler agent with `--docs` · `evaluate` with the baseline gate + seed averaging + Optuna tool · templates + fresh-venv test + gauntlet CSV. | Each part plugged into the skeleton. |
| **3:00** | **Integration checkpoint.** Full run with the Profiler agent live. Check §7 runtime targets. | Passes; scores within noise of the skeleton. |
| **3:00 – 4:30** | Modeler, Evaluator, Packager agents. **Evaluator test:** force the Modeler to pick default LightGBM; the Evaluator must reject it (0.06 < 0.909) and switch to class weights. Demo mode. | That scenario passes every time. Demo ≤ 60 s. |
| **4:30 – 5:30** | Reusability runs (§8). Fix what breaks. Final `predictions.csv` from the full agent run. P3: OpenCode command wrapper (§9a, ~30 min). | All 4 pass. `/automl` in OpenCode matches the CLI scores. **Feature freeze at 5:30.** |
| **5:30 – 6:15** | Results table (§12). **Record the backup demo video now.** | Table + video saved. |
| **6:15 – 7:15** | Deck + 2 timed dry runs. | Both ≤ 5:45. |
| **7:15 – 7:45** | Secrets scan (`git log -p` for keys), fresh clone + README works, submit. | Submitted by 7:45. |

**If behind, cut in this order:** Optuna → seed averaging → OpenCode wrapper (unless Marc requires it) → Packager prose (template card) → Modeler agent (fallback spec) → `adult`/`car` runs (keep gauntlet) → target auto-detection.
**Never cut:** the skeleton's `predictions.csv`, grouped CV + baselines, the Evaluator gate (it's the demo), the Profiler agent, fallbacks, fresh-venv test, backup video.

---

## 11. Roles

**3 people (default):**
- **P1 · Agents:** `llm.py`, `agents.py`, prompts, schemas, fallbacks, token/runtime logging, `main.py`.
- **P2 · ML tools:** `profile_table`, transforms, `cross_validate`, `evaluate` + baseline gate, seed averaging, `tune`. Owns the final `predictions.csv`.
- **P3 · Output + proof:** templates, `render_project`, `write_predictions` format check, fresh-venv test, gauntlet CSV, OpenCode command wrapper (4:30 – 5:30). From 5:30: results table, video, deck.

Everyone builds the skeleton (12:30 – 1:30) and does the dry runs. After 4:30, P1 and P2 run the reusability tests.

**2 people:** P1 = agents + packaging, P2 = ML tools + gauntlet. Modeler agent stays on fallback.
**4 people:** P4 owns the gauntlet, `adult`/`car` runs, results table and deck from 12:30.

---

## 12. Pitch (6:00)

| Time | Section | Content |
| :--- | :--- | :--- |
| 0:00 – 0:40 | Problem | Routing SKUs to 16 contacts; the rule engine broke; classical ML is cheaper and keeps data in-house, but each table still needs a data scientist. |
| 0:40 – 1:40 | Architecture | Four agents, one per step. Agents decide meaning, Python does math, a fixed state machine orchestrates, every agent has a fallback. No cell value leaves the machine. |
| 1:40 – 3:40 | Demo | Start it **on demand from OpenCode** (`/automl ... --mode demo`), live (≤ 60 s) or the video. **The Profiler** reads the data dictionary and explains its drops. **The Evaluator** rejects a default LightGBM (0.06) and fixes it with class weights (0.95). Then the fresh-venv pytest passes. |
| 3:40 – 4:40 | Results | Grouped-CV macro-F1: majority / official DecisionTree 0.909 / ours ~0.95, with ± std. **Honest-validation slide:** a random split shows 0.952 for the DecisionTree; grouping duplicates shows 0.909. Plus runtime, tokens, € per run, and the 4 reusability datasets. |
| 4:40 – 5:20 | Why agents, not a script? | The script that wins here (balanced LightGBM) is one argument away from 0.06. Our agents catch that, catch leaky validation, explain every dropped column, and hand over a tested project, for about 12k tokens. |
| 5:20 – 6:00 | Next steps | Read straight from a database table, drift checks when new waves/distributors appear, MLflow tracking. |

---

## 13. Submission checklist

- [ ] `predictions.csv`: 15,944 rows, `row_id,contact`, passes the `evaluate.py` loader
- [ ] No API keys in the repo or its history (`.env` git-ignored, `.env.example` committed)
- [ ] `data/` and the dataset zip git-ignored unless Marc allows publishing them
- [ ] README: setup in ≤ 5 commands, tested from a fresh clone
- [ ] Results table and one example output project committed
- [ ] Backup video linked in the README
- [ ] Submitted by 7:45 PM
