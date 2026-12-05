# Agentic AutoML — any tabular CSV → validated, deployable classifier

One command turns a labelled CSV into a tested, locally runnable ML project:

```text
train.csv (+ test.csv) ──► PROFILE ──► STRATEGIST (LLM, optional) ──► TRAIN (honest CV) ──► REVIEWER (LLM, optional)
                                                                                     ──► PACKAGE (model + predict.py + 18 tests + submission.csv)
```

- **Python does the maths** (profiling, features, CV, LightGBM, evaluation, packaging).
- **Two small LLM agents make judgement calls** on a statistics-only profile (never raw rows): which columns
  are identifiers / leaks / post-outcome fields, and whether a result should be refined. ≤ 3 calls per run.
- **Without an LLM key everything still runs** (`--no-llm`): deterministic rules take over.
- **Honest validation:** the pipeline detects how train and test were split (entity groups) and cross-validates
  the same way; duplicate rows never leak across folds.

## Results (tag `v1.0`, run `final-v1-contact`, all numbers from `runs/*/metrics.json`)

Case data (64,053 rows, 16 classes, smallest class 29 rows), `--budget 900 --no-llm`, 4 CPU cores, **486 s** end to end
(with `--budget 600` the same model and a byte-identical submission in 460 s; the optional duplicate-aware pass and
test-mix estimate are then skipped for time):

| | macro-F1 | balanced acc. |
|---|---|---|
| Dummy (majority), same folds | 0.050 | 0.063 |
| DecisionTree (depth 20, balanced), same folds | 0.861 | 0.861 |
| **Ours, strict CV** (groups = auto-detected split signature, mimics the hidden test split) | **0.911** | **0.917** |
| Ours, duplicate-aware CV (lgbm_p2) | 0.958 | – |
| Ours, estimate for the test population (OOF re-weighted to the test's seen/unseen mix) | 0.925 | 0.920 |

The organiser's DecisionTree reference (0.947 on a random 80/20 split) is inflated by duplicate/related rows; on
honest folds it scores 0.86. Our model: `mean(lgbm_p2, lgbm_p1)` on generic AutoFeatures (105 inputs).
Submission: `submissions/submission_v1.csv` (validated; byte-identical when re-predicted in a fresh venv).

Reusability (same command, zero code changes, `pitch/testbed_summary.md`): breast_cancer, wine, iris, digits, messy,
messy_leak, messy_post — all exit 0, all beat Dummy and DecisionTree, all generated projects 18/18 tests green.

Agent value (`pitch/agent_value_demo.md`): on `messy_post` a post-outcome column inflates rules-only CV to 0.964 while
the real hold-out is 0.866; the strategist drops it by name → honest CV 0.916, hold-out 0.902.

Cost per run with LLM: ≤ 3 calls, ~2-5k tokens → ~$0.001-0.003 with Claude Haiku 5.5 (Sonnet 5.5 ~$0.02-0.06).
Tested on Python 3.13 / pandas 3 and Python 3.11 / pandas 2.3.

## Quickstart (fresh laptop, Python 3.11–3.13)

```bash
git clone <this repo> && cd ai-hackathon-capgemini-stuttgart
git checkout claude/dazzling-johnson-yee0js
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the organiser package into `./data` (unzip `Case_3_hackathon-dataset-automl-retail*.zip` so that
`data/data/train.csv`, `data/data/test_features.csv` and `data/baseline/evaluate.py` exist; `data/` is gitignored).

### Windows (PowerShell 5.1: one command per line, no `&&`, no `make`)

```powershell
git clone https://github.com/vamshidharre/ai-hackathon-capgemini-stuttgart.git
cd ai-hackathon-capgemini-stuttgart
git checkout claude/dazzling-johnson-yee0js
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Expand-Archive -Path "$HOME\Downloads\Case_3_hackathon-dataset-automl-retail_1.zip" -DestinationPath .\data
.\.venv\Scripts\python.exe -m automl run --train data\data\train.csv --test data\data\test_features.csv --target contact --budget 900 --no-llm
```
Calling `.\.venv\Scripts\python.exe` directly avoids the PowerShell script-execution policy of `Activate.ps1`.
If `py` is not found, use `python` (Python 3.11-3.13 from python.org or the Microsoft Store).

### Live demo UI (browser)

```bash
python -m streamlit run ui/app.py          # Windows: .\.venv\Scripts\python.exe -m streamlit run ui\app.py
```
Opens http://localhost:8501: pick a dataset (case, demo with a post-outcome trap, test bed, or upload a CSV),
choose the agents (rules / Claude / OpenRouter / offline mock), cores and budget, press **Run pipeline**. The page shows
the exact CLI command, the stages live, every model score as it arrives, the agents' decisions with their rationale,
cost, the data profile, the generated project (download `submission.csv`) and a batch-prediction speed test.
Finished runs can be re-opened from the sidebar (backup if a live run is not possible).
**Continue learning:** start with a 'Training data share' of e.g. 25 %, then press *Add data & retrain* (or upload new
labeled rows): the model is retrained on old + new rows and a before/after table compares both runs on the same test
rows (demo dataset: hold-out macro-F1 0.834 at 25 % → 0.910 at 50 %).

### Second engine: the `main` branch pipeline (for comparison)

`engines/main_branch/` is an **unchanged copy** of the `main` branch (`orchestrator`, its own `automl_runtime`,
docs, deck, saved submissions). It runs as its own process with that folder as working directory, so nothing mixes
with our code, and `main` itself is never modified. In the UI choose **Engine → Main branch** and run it on the same
dataset; the tab **Engine comparison** puts both side by side (duplicate-aware CV of both, DecisionTree on the same
folds, hold-out with true labels on test-bed datasets, runtime, LLM). Its agents use OpenRouter only
(`OPENROUTER_API_KEY` in `.env`); without that key they run as deterministic fallbacks. CLI equivalent:
```bash
cd engines/main_branch && python -m orchestrator.main --data ../../data/data/train.csv --target contact --test ../../data/data/test_features.csv --mode full --no-llm
```

### Run on the case data

```bash
python -m automl run --train data/data/train.csv --test data/data/test_features.csv --target contact --budget 900 --no-llm
```

The last line printed is a JSON summary (`status`, `macro_f1`, `project_dir`, `wall_s`). Results:

| Where | What |
|---|---|
| `output/<name>_<run_id>/` | the generated project: `model.joblib`, `predict.py`, `serve.py`, `metrics.json`, `model_card.md`, `tests/`, **`submission.csv`** |
| `runs/<run_id>/` | run log: `log.jsonl`, `decisions.jsonl`, `profile.json`, `strategy.json`, `review.json`, `metrics.json`, `cost.json`, `summary.md` |

Check the submission and the generated project:

```bash
python -m automl.validate_submission --submission output/<project>/submission.csv --test data/data/test_features.csv --train data/data/train.csv --evaluate data/baseline/evaluate.py
cd output/<project> && python -I -m pytest -q        # 18 passed
```

### Any other dataset (no code changes)

```bash
python -m automl run --train my.csv [--test my_test.csv] [--target my_label] --budget 120
```
Target and id column are auto-detected when not given (column missing in test → name hints → last column).

### With the LLM agents

```bash
cp .env.example .env          # then put your key into .env (never commit it)
python -m automl run --train ... --llm anthropic          # default model claude-haiku-5-5, ~0.1-0.3 cent/run
python -m automl run --train ... --llm mock               # offline stand-in, same code path (for demos/tests)
```

## Commands

| Command | Purpose |
|---|---|
| `python -m automl run ...` | full pipeline (exit 0 ok, 3 bad input, 4 no valid model, 5 degraded) |
| `python -m automl profile --train X.csv [--test Y.csv]` | profile only |
| `python -m automl predict --model output/<project> --input new.csv --output preds.csv` | batch predictions |
| `python -m automl report [run_id]` | run summary / leaderboard |
| `python -m benchmarks.run_testbed` | same command on 7 datasets (reusability proof) → `runs/summary.md` |
| `python -m pytest -q` | repo tests |

## Repository layout

```text
automl/            builder: cli, orchestrator (stages), profiler, splitting (split signature), trainer,
                   evaluator, agents + llm (optional LLM layer), policy (deterministic fallback), packager
automl_runtime/    the only code a model.joblib needs; copied into every generated project
benchmarks/        offline test bed: sklearn datasets + "messy" generator (+ leak variant)
tests/             unit + agent (mock LLM) + end-to-end tests
IMPLEMENTATION_PLAN.md, DECISIONS.md, AGENTS.md   plan, deviations, rules for coding agents
```
