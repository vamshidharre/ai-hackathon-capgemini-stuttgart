# STATUS · handoff for a new chat or teammate

**Read this first.** Last updated: Sat 2026-12-05, ~14:45. Keep it current: update it after every Codex task.

Event: AI Hackathon × Capgemini, START Stuttgart. Case 3 "Agentic AutoML" (case partner Marc Pfitzenmaier).
**Deadlines:** feature freeze 17:30 · deck done 18:15 · submit by 19:45 (hard 20:00) · pitch 20:10, 6 min.

## Who does what
- **Vamshi:** only builder; owns git. Teammates are non-technical: pitch deck only (see `PRESENTATION_GUIDE.md`, `presentation/deck.html`). They never touch git or code.
- **Claude (this assistant):** reviews Codex's runs against the actual logs, writes the next Codex prompt, runs quick experiments in the scratchpad, commits docs.
- **Codex:** implements code from Claude's prompts, runs the checks, commits and pushes, tags safe points.

## Files that hold the knowledge
| File | What |
| :--- | :--- |
| `PLAN.md` | The full plan: measured data facts (§2), agents (§4), evaluation protocol (§6), timeline (§10), pitch (§12). Some details are superseded by this file. |
| `STATUS.md` | This file: current state, decisions, open issues, next step. |
| `docs/reusability_results.md` | Same command on 5 datasets, all with live agents. |
| `submissions/README.md` | Which predictions file came from which commit and run. |
| `PRESENTATION_GUIDE.md` + `presentation/deck.html` | Pitch team material with verified numbers. |
| `docs/problem_brief.md`, `docs/data_dictionary.md`, `baseline/` | Organizer package (don't modify). |

## Safe points (on GitHub `origin/main`)
| Tag | Predictions file | Grouped-CV macro-F1 |
| :--- | :--- | :--- |
| `safe-1330` | `submissions/predictions_safe_1330.csv` | 0.960 ± 0.014 (all agents on fallback) |
| `safe-agents` | `submissions/predictions_agents.csv` | ~0.960 (live agents) |

Both files: 15,944 rows, pass the official `baseline/evaluate.py` loader. If everything breaks, submit one of these.

## Key facts and decisions (with reasons)
- **Validation:** 5-fold StratifiedGroupKFold, group = hash of all feature values (train has 7,854 duplicate rows; a random split inflates the DecisionTree from 0.909 to 0.952). The organizers' `test_features.csv` is the test set; no extra holdout.
- **Scores (case data, grouped CV):** majority 0.05 · official DecisionTree 0.912 ± 0.009 · LightGBM balanced 400 trees 0.960 ± 0.014.
- **Default LightGBM without class weights collapses** (0.06 to 0.13). That's the Evaluator demo: gate rejects → `switch_class_weights` → 0.97.
- **Early stopping hurts on this data** (stops at 40-90 trees; the stopping set has only 3-4 rows per rare class). LightGBM with grouped early stopping: 0.927. Keep it off.
- **Best candidate found (14:30, outside the pipeline):** HistGradientBoosting balanced, native categories (columns ≤ 254 levels), 300 fixed iterations, no early stopping: **0.962 ± 0.008, won all 5 paired folds vs LightGBM-400**. Not adopted yet; Codex is testing it in-pipeline (rule: higher mean AND ≥ 4/5 folds won AND still beats the DecisionTree on the reusability datasets).
- **Agents don't change the score** (0.9601 with dictionary vs 0.9598 without). Their value: leak detection, collapse recovery, explanations, reusability. Say so honestly in the pitch.
- **LLM:** OpenRouter, `anthropic/claude-haiku-5.5` (pinned), fallback `openai/gpt-6-luna`, temperature 0. ~10.7k tokens, ~$0.0016 per full run (real cost from `usage.cost`).
- **Key:** `.env` holds `OPENROUTER_API_KEY` (git-ignored; `.env.example` committed). It was wrongly named `OPENCODE_API_KEY` once; fixed. Never print or commit it.
- **Bug found and fixed:** `"provider": {"require_parameters": true}` made OpenRouter return 404 on every call. Don't add it back.
- **Data residency:** the LLM sees column names, stats, the data dictionary and metrics; never rows or cell values (guard in `llm.py`).
- **Not committed on purpose:** `data/`, the dataset zip, `.env`, `runs/`, `output_model_project/`.

## In progress right now
Codex is running the "reliability + HGB candidate + OpenCode + pitch results" prompt (its uncommitted changes are in the working tree; don't commit them for it). Its tasks:
- A: circuit breaker only stops on hard errors; fix Packager invalid replies (2 of ~10 runs); demo ≤ 45 s; HGB/blend candidate with the adoption rule; solo timing sweep (3 full + 3 demo + 1 no-llm, sequential).
- B: OpenCode command `/automl` (thin wrapper around the CLI, PLAN.md §9a).
- C: `docs/results_for_pitch.md`, root README (organizer copy moved to `docs/organizer_README.md`), fresh-clone test, `submissions/predictions_final.csv`, tag `freeze-candidate`.

## Open issues to check when Codex reports
1. Solo full-run time (was 89 s on fallback; 216 s measured with 5 runs in parallel).
2. Did HGB or the blend get adopted? Check the per-fold table, not just the mean.
3. Packager reliability: all 4 agents "llm" in every full run?
4. Demo time ≤ 45 s, measured solo.
5. Then send the final numbers (run time, final score) to the pitch team: `[TBD]` on the results slide.

## Remaining timeline
- by 17:30 feature freeze → record the backup demo video (screen recording of the forced-collapse demo).
- 17:30-18:15 final numbers into the deck; 18:15-19:15 two timed dry runs (≤ 5:45); 19:15-19:45 secrets check (`git log -p | grep sk-or-`), fresh clone works, submit.
- 19:30: run `python scripts/llm_smoke_test.py` to confirm the key and models still work before the pitch.

## How to run
```powershell
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full
```
```powershell
python -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode demo --force-model lgbm_default
```
`--no-llm` runs with all agents on their deterministic fallbacks.
