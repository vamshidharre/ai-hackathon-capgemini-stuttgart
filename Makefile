PY ?= python
DATA ?= data/train.csv
TEST ?= data/test_features.csv
BUDGET ?= 600

.PHONY: setup test test-fast smoke run run-nollm bench report scan clean

setup:            ## create venv + install (Python 3.11-3.13)
	$(PY) -m venv .venv && .venv/bin/pip install -q -r requirements.txt -e .

test-fast:        ## unit tests only (< 5 s)
	$(PY) -m pytest tests/unit -q

test:             ## unit + e2e smoke (< 60 s)
	$(PY) -m pytest tests -q

run:              ## full run on the case data
	$(PY) -m automl run --train $(DATA) --test $(TEST) --target contact --budget $(BUDGET)

run-nollm:        ## same, deterministic policy only (the fallback path)
	$(PY) -m automl run --train $(DATA) --test $(TEST) --target contact --budget $(BUDGET) --no-llm

bench:            ## reusability sweep: every dataset in benchmarks/ with the same command
	$(PY) -m benchmarks.sweep --budget 180

report:
	$(PY) -m automl report

scan:             ## pre-submission secret + data leak scan (fails on findings)
	bash scripts/presubmit_scan.sh

clean:
	rm -rf runs output .pytest_cache **/__pycache__
