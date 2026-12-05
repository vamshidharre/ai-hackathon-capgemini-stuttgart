# STATUS · handoff for a new chat or teammate

**Read this first.** Last updated: Sat 2026-12-05, ~17:48. Keep it current: update it after every Codex task.

Event: AI Hackathon × Capgemini, START Stuttgart. Case 3 "Agentic AutoML" (case partner Marc Pfitzenmaier).
**Deadlines:** feature freeze 17:30 · deck done 18:15 · submit by 19:45 (hard 20:00) · pitch 20:10, 6 min.

## State at 18:55 (final push, cloud session; pipeline code unchanged)
- **New optional predictions file:** `submissions/predictions_ensemble3.csv`, made outside the pipeline by `experiments/final_push/ensemble3.py` (HistGB + HistGB with a target-encoded `distributor_id` + `listing_effective_date` key + XGBoost).
- **Score on grouped folds:** 0.9699 vs 0.9647 for the pipeline blend on the pipeline's folds, 0.9658 vs 0.9617 on a second fold set; 4/5 folds won on each. Differs from `predictions_final.csv` on 41 of 15,944 rows.
- **Which file to submit is a team decision:** `predictions_ensemble3.csv` has the higher validated score but did not come out of the agent pipeline; `predictions_final.csv` did (live agents). Say which one was submitted, honestly, in the pitch.
- Also checked: exact-duplicate override (no gain, the model already matches all 2,876 duplicate test rows), wave + date lookup (0.86). Full write-up: `docs/experiments_toward_097.md`, "Final push".
- Fresh clone in the cloud container: 14/14 tests pass in 12 s. The `freeze-candidate` tag is on GitHub now.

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
| `freeze-candidate` (local, not pushed) | `submissions/predictions_final.csv` | 0.961 ± 0.014 (blend, live agents) |

All three files: 15,944 rows, pass the official `baseline/evaluate.py` loader. If everything breaks, submit one of these.

**Not pushed yet:** `main` and tag `freeze-candidate` are local only. **Submit `submissions/predictions_final.csv`** once pushed.

## Key facts and decisions (with reasons)
- **Validation:** 5-fold StratifiedGroupKFold, group = hash of all feature values (train has 7,854 duplicate rows; a random split inflates the DecisionTree from 0.909 to 0.952). The organizers' `test_features.csv` is the test set; no extra holdout.
- **Scores (case data, grouped CV):** majority 0.05 · official DecisionTree 0.912 ± 0.009 · LightGBM balanced 400 trees 0.960 ± 0.014.
- **Default LightGBM without class weights collapses** (0.06 to 0.13). That's the Evaluator demo: gate rejects → `switch_class_weights` → 0.97.
- **Early stopping hurts on this data** (stops at 40-90 trees; the stopping set has only 3-4 rows per rare class). LightGBM with grouped early stopping: 0.927. Keep it off.
- **Default model is now the blend (commit `78a63ab`):** average of balanced LightGBM-400 and balanced HistGradientBoosting-300 probabilities (`DEFAULT_MODEL = "blend"` in `config.py`). Solo full runs: **0.9650 / 0.9656 / 0.9645** (± ~0.014), see `docs/solo_timings.md`. Adopted under the paired-fold rule (higher mean AND ≥ 4/5 folds won). **Blend beats the DecisionTree on every reusability dataset** (verified by Claude from `runs/freeze_blend_*/metrics.json`, 16:05): Adult 0.8027 vs 0.7641, Car 0.9819 vs 0.9531, gauntlet 0.4019 vs 0.3679. `docs/reusability_results.md` still shows the older LightGBM numbers; `docs/results_for_pitch.md` has the blend ones.
- **Solo timings (`docs/solo_timings.md`):** full ~202 s (194-209 s), forced demo ~39 s (38-42 s, meets ≤ 45 s), full without LLM 209 s and 0.9645. All 4 agents "llm" in all 6 LLM runs.
- **Antigravity's benchmark (0.9663 ± 0.0046 LightGBM default, 0.9673 tuned) is not comparable:** it used a random `StratifiedKFold`, so duplicate rows leak across folds. Claude reran its exact code (17:05; script in Claude's scratchpad) and reproduced 0.9663 / 0.9673 on its split; on our grouped folds the same models score **0.9607 ± 0.011** (default) and **0.9608 ± 0.016** (tuned), its HistGB 0.937. Our blend on the same folds: 0.9645 (offline, beats it on 4/5 folds), 0.9656 (4/5), 0.9613 submitted (3/5, a tie). No switch; CatBoost stays out.
- **Iteration counts locked (17:48):** LightGBM `n_estimators` stays **400** (300/800/1,000 scored 0.9595/0.9604/0.9607 vs 0.9598; folds won 2/5, 2/5, 3/5). HistGB `max_iter` stays **300** (200/600/1,000 scored 0.9651/0.9646/0.9648 vs 0.9647; folds won 2/5, 0/5, 2/5). Same grouped folds, fallback feature plan. No change met the rule (higher mean and ≥ 4/5 folds). Fold scores, std, and fit times: `docs/iteration_sweep.json`.
- **Push to 0.97 tested (17:00-17:10, Claude, scratchpad scripts, grouped folds, nothing adopted):** the gap is ~6-8 rows of CONTACT_03 (38 rows, F1 0.79) and CONTACT_08 (31 rows, 0.87); 230 OOF errors in total, only 2 duplicate groups with conflicting labels. Seed noise alone: 0.959-0.962 for the same model. Nested per-class probability scaling: 0.9607 (worse). New features (date diffs to delivery, qty ratios, distributor×category, counts, office==DC): +0.001 to +0.007 per seed, 5-seed bag 0.9650-0.9654 = same as our best blend runs. Mixing that with our blend's OOF: 0.9634. Revision numbers as categorical vs numeric: -0.0002 (noise), so the 0.961-0.966 run spread is noise, not a bad Profiler choice. Realistic CV ceiling with these tools: ~0.965. Full write-up with confusion matrix and rerun commands: `docs/experiments_toward_097.md`; scripts in `experiments/toward_097/`.
- **Organizer rules (17:00):** hard deadline 20:00 via the Notion case submission (prototype or presentation + link to code); 6 min pitch per team, live demo or slides; best team per case goes to the final.
- **Agents don't change the score** (0.9601 with dictionary vs 0.9598 without). Their value: leak detection, collapse recovery, explanations, reusability. Say so honestly in the pitch.
- **LLM:** OpenRouter, `anthropic/claude-haiku-5.5` (pinned), fallback `openai/gpt-6-luna`, temperature 0. ~10.7k tokens, ~$0.0016 per full run (real cost from `usage.cost`).
- **Key:** `.env` holds `OPENROUTER_API_KEY` (git-ignored; `.env.example` committed). It was wrongly named `OPENCODE_API_KEY` once; fixed. Never print or commit it.
- **Bug found and fixed:** `"provider": {"require_parameters": true}` made OpenRouter return 404 on every call. Don't add it back.
- **Data residency:** the LLM sees column names, stats, the data dictionary and metrics; never rows or cell values (guard in `llm.py`).
- **Not committed on purpose:** `data/`, the dataset zip, `.env`, `runs/`, `output_model_project/`.

## State at 16:35
- **Codex is out of quota** and stopped. Claude finished part C: the final run (`runs/freeze_release.py`, started by Codex 15:55, done 16:24, exit 0, all 4 agents "llm", 3 packaged tests passed) → `submissions/predictions_final.csv`, entry in `submissions/README.md`, `output_model_project/` now holds this full run, Codex's pitch edits committed, tag `freeze-candidate`.
- **Final run scored 0.9613**, below the 0.965 solo runs. Same code (no `.py` change since `78a63ab`); the Profiler's feature plan differed (two revision numbers as categorical, two extra date diffs). Four live runs: 0.961-0.966. Predictions agree 99.9% with the 0.9656 run. On stage say "about 0.96"; the deck still says 0.965 (mean of the 3 solo runs).
- The 1,700 s wall time is not representative: an Antigravity CatBoost script (scratch folder outside the repo) used ~11 of 16 cores until the user stopped it at ~16:21. Keep quoting the solo timings.
- Fresh-clone test (16:40, new venv from `requirements.txt`): 14/14 tests pass. The first try had 2 timeouts while the CatBoost script hogged the CPU; both pass on rerun (26 s).
- Deck and guide now say "0.96" for the case score (the submitted run is 0.961), matching the stage wording.

## Open issues to check when Codex reports
1. ~~Solo full-run time~~ → ~202 s. ~~Blend adopted?~~ → yes. ~~Packager reliability~~ → 4/4 "llm" in all 6 runs. ~~Demo ≤ 45 s~~ → ~39 s.
2. ~~Paired folds~~ → blend beat LightGBM on 4/5 folds (0.9793/0.9517/0.9464/0.9738/0.9711 vs 0.9805/0.9477/0.9410/0.9667/0.9631, run `20261205T140112Z-b5797a70`); HistGB alone 3/5.
3. ~~Does the blend still beat the DecisionTree on the gauntlet, Adult and Car?~~ → yes on all three (`runs/freeze_blend_*`).
4. ~~`output_model_project/` holds a one-fold demo run~~ → now the full final run. A demo recording will overwrite it again: record with `--out` pointing elsewhere.
5. ~~Final predictions file, tag `freeze-candidate`~~ → done. Push still pending.
6. ~~`[TBD]` on the results slide~~ → filled in `presentation/deck.html`. Still: send the final deck/numbers to the pitch team (about 0.96, ~3.5 min, ~39 s demo, ~$0.0017 per run, demo collapse under 0.25 → 0.97).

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
