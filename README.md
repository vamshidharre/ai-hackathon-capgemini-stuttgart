# Local AutoML for tabular classification

> ## ▶ [Open the pitch deck](https://htmlpreview.github.io/?https://github.com/vamshidharre/ai-hackathon-capgemini-stuttgart/blob/main/presentation/deck_de.html)
> Use → / Space to move, **N** for speaker notes. File: [`presentation/deck_de.html`](presentation/deck_de.html). Offline: [how](#pitch-deck).

Train a binary or multiclass classifier from a CSV.
The Profiler, Modeler, Evaluator, and Packager work from summaries and an optional data dictionary.
Python keeps the training rows local and groups duplicates together during validation.
The default model averages balanced LightGBM and HistGB probabilities.
Each run can produce a standalone prediction project with a model card and inference tests.

## Setup

From PowerShell with Python 3.14 available:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env` for live agents. Use `--no-llm` for deterministic fallbacks. Place the organizer CSVs in the local `data` folder, or supply your own CSV and target column. The setup also works with absolute file paths.

## Run and demo

```powershell
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode demo --force-model lgbm_default
```

The demo shows the quality gate rejecting unweighted LightGBM and checking the recovery after class weighting. The test CSV and data dictionary are optional.

## Experimental options (measured, not adopted)

`--recipe recipes/retail_a.json` adds fixed derived features for one dataset; `--force-model blend3` trains a seeded LightGBM + HistGB + XGBoost blend and needs `python -m pip install -r requirements-experiments.txt`. Neither changes the default run. Results and reasons: [accuracy push](docs/accuracy_push_999.md).

## OpenCode

Start OpenCode from this repository and run:

```text
/automl data/train.csv contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full
```

The command runs the same CLI and summarizes the run log and metrics. It accepts `--mode demo` for a single grouped fold.

## Outputs

- `output_model_project/` contains the model, feature plan, metrics, model card, and inference tests.
- `output_model_project/predictions.csv` is written when `--test` is supplied.
- `runs/<run_id>/` contains the run log and out-of-fold predictions. The CLI prints the run log path.

## Pitch deck

**[Open the pitch deck](https://htmlpreview.github.io/?https://github.com/vamshidharre/ai-hackathon-capgemini-stuttgart/blob/main/presentation/deck_de.html)** (`presentation/deck_de.html`, 6 minutes)

GitHub shows `deck_de.html` as code, not as slides. To present offline:

1. Click **Code → Download ZIP** on the repo page (or `git pull`), then unzip.
2. Open `presentation/deck_de.html` in Chrome or Edge. It needs no internet.
3. Use → / Space to move, **F11** for fullscreen, **N** for speaker notes.

[Pitch deck](https://htmlpreview.github.io/?https://github.com/vamshidharre/ai-hackathon-capgemini-stuttgart/blob/main/presentation/deck_de.html) · [Pitch results](docs/results_for_pitch.md) · [Solo timing runs](docs/solo_timings.md) · [Organizer README](docs/organizer_README.md)
