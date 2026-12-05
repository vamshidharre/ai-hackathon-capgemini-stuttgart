# Agent value demo: post-outcome column (measured)

Dataset `messy_post` (benchmarks/make_messy.py, `with_post=True`): column `final_assigned_team` is filled in only
AFTER the routing decision (85 % agrees with the label). It exists in the training file but is empty at prediction
time. Its single-column macro-F1 is 0.58, far below the statistical leak threshold (0.90), so rules cannot catch it;
only its NAME reveals it.

| Run | Dropped by | CV macro-F1 (what the system reports) | Hold-out macro-F1 (reality) | Hold-out bal. acc |
|---|---|---|---|---|
| `--no-llm` (rules only) | – | 0.9635 (inflated) | **0.866** | 0.816 |
| `--llm mock` (offline stand-in) | mock strategist, by name | 0.9155 (honest) | **0.902** | 0.894 |
| `--llm anthropic` (**Claude Haiku 5.5**, team laptop, Windows, run `20261205-152125-messy-post`) | Claude strategist: `final_assigned_team` (post-outcome), `free_text` (noise); `zip_like` forced categorical; reviewer accepted | 0.9162 (honest) | **0.921** | – |

Same command, same seed, same budget (120 s). Reproduce: `python -m benchmarks.run_testbed --datasets messy_post --llm none|mock`.
The `mock` provider is an offline stand-in that screens column names; with a real key the Claude strategist makes the
same kind of call from the profile table (column names + statistics, no raw rows).

Claude's own rationale (from `decisions.jsonl`): *"final_assigned_team has the highest single-column F1 (0.584) and its
name suggests it is set after the outcome, so it is likely leakage. free_text has about 3.2k unique values across 3328
rows ..."* Reviewer: *"No single-column leak signal: the dtree baseline (0.819) is far below the model (0.916), and the
dropped columns already cover the obvious suspects."* The Claude row was measured on the team laptop (hold-out score
computed from `benchmarks/datasets/messy_post/test_labels.csv`), not re-run in CI.
