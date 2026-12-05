# STATUS · handoff for a new chat or teammate

**Read this first.** Last updated: Sat 2026-12-05, ~16:10. Keep it current: update it after every Codex task.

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

**Newer than the safe points, local only:** `main` is 4 commits ahead of `origin/main` (`78a63ab` blend default, `a5436d1` OpenCode `/automl`, `6ef420d` README, `cf1d5a9` STATUS). Not pushed, not tagged, and no predictions file from the blend is saved in `submissions/` yet.

## Key facts and decisions (with reasons)
- **Validation:** 5-fold StratifiedGroupKFold, group = hash of all feature values (train has 7,854 duplicate rows; a random split inflates the DecisionTree from 0.909 to 0.952). The organizers' `test_features.csv` is the test set; no extra holdout.
- **Scores (case data, grouped CV):** majority 0.05 · official DecisionTree 0.912 ± 0.009 · LightGBM balanced 400 trees 0.960 ± 0.014.
- **Default LightGBM without class weights collapses** (0.06 to 0.13). That's the Evaluator demo: gate rejects → `switch_class_weights` → 0.97.
- **Early stopping hurts on this data** (stops at 40-90 trees; the stopping set has only 3-4 rows per rare class). LightGBM with grouped early stopping: 0.927. Keep it off.
- **Default model is now the blend (commit `78a63ab`):** average of balanced LightGBM-400 and balanced HistGradientBoosting-300 probabilities (`DEFAULT_MODEL = "blend"` in `config.py`). Solo full runs: **0.9650 / 0.9656 / 0.9645** (± ~0.014), see `docs/solo_timings.md`. Adopted under the paired-fold rule (higher mean AND ≥ 4/5 folds won). **Blend beats the DecisionTree on every reusability dataset** (verified by Claude from `runs/freeze_blend_*/metrics.json`, 16:05): Adult 0.8027 vs 0.7641, Car 0.9819 vs 0.9531, gauntlet 0.4019 vs 0.3679. `docs/reusability_results.md` still shows the older LightGBM numbers; `docs/results_for_pitch.md` has the blend ones.
- **Solo timings (`docs/solo_timings.md`):** full ~202 s (194-209 s), forced demo ~39 s (38-42 s, meets ≤ 45 s), full without LLM 209 s and 0.9645. All 4 agents "llm" in all 6 LLM runs.
- **Agents don't change the score** (0.9601 with dictionary vs 0.9598 without). Their value: leak detection, collapse recovery, explanations, reusability. Say so honestly in the pitch.
- **LLM:** OpenRouter, `anthropic/claude-haiku-5.5` (pinned), fallback `openai/gpt-6-luna`, temperature 0. ~10.7k tokens, ~$0.0016 per full run (real cost from `usage.cost`).
- **Key:** `.env` holds `OPENROUTER_API_KEY` (git-ignored; `.env.example` committed). It was wrongly named `OPENCODE_API_KEY` once; fixed. Never print or commit it.
- **Bug found and fixed:** `"provider": {"require_parameters": true}` made OpenRouter return 404 on every call. Don't add it back.
- **Data residency:** the LLM sees column names, stats, the data dictionary and metrics; never rows or cell values (guard in `llm.py`).
- **Not committed on purpose:** `data/`, the dataset zip, `.env`, `runs/`, `output_model_project/`.

## In progress right now (16:10)
Codex is still running the "reliability + HGB candidate + OpenCode + pitch results" prompt (a large python process is active).
- A: **done** (`78a63ab`): blend adopted, demo ≤ 45 s, solo timing sweep in `docs/solo_timings.md`.
- B: **done** (`a5436d1`): OpenCode `/automl` in `.opencode/commands/automl.md`.
- C: **partly done.** Root README rewritten and organizer copy moved to `docs/organizer_README.md` (`6ef420d`). `docs/results_for_pitch.md` now exists (untracked); Claude checked every number in it against the run logs: all match. Codex also edited `PRESENTATION_GUIDE.md` and `presentation/deck.html` (uncommitted). Still missing: `submissions/predictions_final.csv` + an entry in `submissions/README.md`, the fresh-clone test result, tag `freeze-candidate`, push. No `runs/freeze_release/` output yet.
- **Unplanned CatBoost run:** `catboost_info/` is now in `.gitignore` (uncommitted change). CatBoost is not in `requirements.txt` and stays out of the freeze.
- `presentation/PROMPT_for_pitch_site.md` (untracked) is the prompt for the pitch team's GitHub Pages deck; it already uses the 0.965 numbers.

## Open issues to check when Codex reports
1. ~~Solo full-run time~~ → ~202 s. ~~Blend adopted?~~ → yes. ~~Packager reliability~~ → 4/4 "llm" in all 6 runs. ~~Demo ≤ 45 s~~ → ~39 s.
2. Per-fold table for blend vs LightGBM: confirm the ≥ 4/5 paired folds in the run log, not just the means.
3. ~~Does the blend still beat the DecisionTree on the gauntlet, Adult and Car?~~ → yes on all three (`runs/freeze_blend_*`).
4. `output_model_project/` currently holds a one-fold demo run: regenerate it with a full run before submitting or recording.
5. Final predictions file from the blend, checked with the official `baseline/evaluate.py` loader (15,944 rows), then tag `freeze-candidate` and push.
6. Send the final numbers to the pitch team (0.965, ~3.5 min, ~39 s demo, ~$0.0017 per run) and fill the `[TBD]` on the results slide.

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
