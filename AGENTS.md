# Rules for coding agents (Claude Code / OpenCode) working in this repo

- Work only on branch `claude/dazzling-johnson-yee0js`; never push to `main`.
- Contracts between stages live in `automl/contracts.py` (pydantic). Change them only together with all users.
- `automl_runtime/` is vendored into every generated project: it may import only stdlib, numpy, pandas, sklearn,
  scipy, lightgbm/xgboost/catboost (enforced by `tests/test_runtime_isolation.py`). Never pickle classes from `automl.*`.
- No dataset-specific code: no column names, no case-specific constants in `automl/` or `automl_runtime/`.
- No secrets in the repo: keys only in `.env` (gitignored). No data, runs, outputs or `*.joblib` committed.
- One heavy case run at a time; thread count comes from `budget.pick_threads` (oversubscription is ~19x slower).
- Before pushing: `python -m pytest -q` and `bash scripts/presubmit_scan.sh`.
