# Agent value demo: post-outcome column (measured)

Dataset `messy_post` (benchmarks/make_messy.py, `with_post=True`): column `final_assigned_team` is filled in only
AFTER the routing decision (85 % agrees with the label). It exists in the training file but is empty at prediction
time. Its single-column macro-F1 is 0.58, far below the statistical leak threshold (0.90), so rules cannot catch it;
only its NAME reveals it.

| Run | Dropped by | CV macro-F1 (what the system reports) | Hold-out macro-F1 (reality) | Hold-out bal. acc |
|---|---|---|---|---|
| `--no-llm` (rules only) | – | 0.9635 (inflated) | **0.866** | 0.816 |
| `--llm mock` (strategist) | strategist, by name | 0.9155 (honest) | **0.902** | 0.894 |

Same command, same seed, same budget (120 s). Reproduce: `python -m benchmarks.run_testbed --datasets messy_post --llm none|mock`.
The `mock` provider is an offline stand-in that screens column names; with a real key the Claude strategist makes the
same kind of call from the profile table (column names + statistics, no raw rows).
