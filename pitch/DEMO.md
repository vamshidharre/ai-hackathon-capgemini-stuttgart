# Live demo script (< 90 s on stage)

Preparation (before the pitch, in the repo root, venv active):
```bash
python -c "from benchmarks.testbed import load; load('messy_post')"
export DEMO=benchmarks/datasets/messy_post
```

## 1. Unseen, messy CSV → tested project (≈ 30 s)
```bash
python -m automl run --train $DEMO/train.csv --test $DEMO/test_features.csv --budget 45 --llm mock
```
Say while it runs: "No column names in the code. It detects the target, ids, dates in German format,
codes with leading zeros, constant columns — and the strategist agent drops `final_assigned_team`: it is filled in only AFTER routing (empty at prediction time). Statistics alone miss it (single-column F1 0.46)."

Show the last JSON line (status, macro-F1, project dir), then:
```bash
cat runs/$(ls -t runs | grep messy | head -1)/decisions.jsonl | head -5     # agent decisions with source
cd output/$(ls -t output | head -1) && python -I -m pytest -q && cd -       # 18 passed, fresh interpreter
```

## 2. Kill switch: same run without any LLM (≈ 30 s)
```bash
python -m automl run --train $DEMO/train.csv --test $DEMO/test_features.csv --budget 45 --no-llm
```
"Without a key it still finishes — deterministic rules decide. The LLM is an advisor, never a single point of failure."

## 3. Case results (recorded, do not run live: ~10 min)
Open `pitch/1_baselines_vs_ours.png`, `pitch/2_per_class_f1.png`, `pitch/3_testbed.png`, `pitch/4_cost_runtime.png`
and `runs/<case_run>/summary.md`.

Backup: if anything fails live, show `pitch/demo_backup.mp4` (team records it) and the figures.
