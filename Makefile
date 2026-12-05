PY ?= python
DATA ?= data/data/train.csv
TEST ?= data/data/test_features.csv
BUDGET ?= 900

.PHONY: setup test test-fast run run-nollm bench demo figures report scan

setup:            ## create venv + install (Python 3.11-3.13)
	$(PY) -m venv .venv && .venv/bin/pip install -q -r requirements.txt

test-fast:        ## unit tests only (< 5 s)
	$(PY) -m pytest tests/unit -q

test:             ## unit + agents + e2e smoke (< 90 s)
	$(PY) -m pytest tests -q

run:              ## full run on the case data (LLM provider from .env)
	$(PY) -m automl run --train $(DATA) --test $(TEST) --target contact --budget $(BUDGET)

run-nollm:        ## same, deterministic policy only (the fallback path)
	$(PY) -m automl run --train $(DATA) --test $(TEST) --target contact --budget $(BUDGET) --no-llm

bench:            ## reusability sweep: same command on 7 offline datasets -> runs/testbed_summary.md
	$(PY) -m benchmarks.run_testbed --budget 120

demo:             ## live-demo dataset (post-outcome leak) with the offline mock LLM
	$(PY) -c "from benchmarks.testbed import load; load('messy_post')"
	$(PY) -m automl run --train benchmarks/datasets/messy_post/train.csv --test benchmarks/datasets/messy_post/test_features.csv --budget 45 --llm mock

figures:          ## pitch figures from a run: make figures RUN=runs/<run_id>
	$(PY) scripts/make_figures.py --run $(RUN)

report:
	$(PY) -m automl report

scan:             ## pre-submission secret + data leak scan (fails on findings)
	bash scripts/presubmit_scan.sh
