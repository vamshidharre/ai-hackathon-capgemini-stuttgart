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

## Quickstart (fresh laptop, Python 3.11–3.13)

```bash
git clone <this repo> && cd ai-hackathon-capgemini-stuttgart
git checkout claude/dazzling-johnson-yee0js
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the organiser package into `./data` (unzip `Case_3_hackathon-dataset-automl-retail*.zip` so that
`data/data/train.csv`, `data/data/test_features.csv` and `data/baseline/evaluate.py` exist; `data/` is gitignored).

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
