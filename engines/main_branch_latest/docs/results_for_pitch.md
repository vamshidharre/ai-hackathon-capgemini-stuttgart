# Results for the pitch

Every number here comes from a run log under `runs/` (not committed) or from the files named. Scores are macro-F1 from 5-fold grouped cross-validation (StratifiedGroupKFold; exact duplicate rows always land in the same fold). The organizers' test labels are hidden, so there is no test-set score.

## Headline (case data, 16 contacts)

| Model | Macro-F1 (mean ± fold SD) |
| :--- | :--- |
| Majority class | 0.050 |
| Official DecisionTree baseline | 0.912 ± 0.009 |
| **Our default: balanced LightGBM + HistGB blend** | **about 0.96** (0.961 to 0.966 across four runs, fold SD ~0.014) |

- Three solo full runs: 0.9650, 0.9656, 0.9645 (`docs/solo_timings.md`).
- The final submission run (`submissions/predictions_final.csv`, run `20261205T145539Z-7434dda3`) scored 0.9613 ± 0.014. Same code; the Profiler's feature plan differed (it treated two revision numbers as categories and added two date differences). Across the four live runs: 0.961 to 0.966. Safe wording on stage: "about 0.96, versus 0.91 for the official baseline".
- With all agents off (`--no-llm`), the fallback rules score 0.9645. The pipeline still works when the AI is unavailable.
- Why the blend: in the paired comparison on the same 5 folds, the blend beat LightGBM-400 on 4 of 5 folds (0.9645 vs 0.9598). HistGB alone had a slightly higher mean (0.9647) but won only 3 of 5 folds, so it did not meet the adoption rule (run `20261205T140112Z-b5797a70`).

## Time and cost per run

| | Wall time | LLM cost | Compute estimate |
| :--- | :--- | :--- | :--- |
| Full run (5 folds, project, tests) | 194–209 s (about 3.5 min) | about $0.0017 | about €0.02 |
| Forced demo (1 fold) | 38–42 s | about $0.0019 | under €0.001 |

About 11k LLM tokens per run (OpenRouter, Claude Haiku 5.5). Compute uses an assumed €0.04 per vCPU-hour.

## The demo: catching a broken model

The demo forces an unweighted LightGBM. It ignores the small contacts and scores **0.12–0.25** on the demo fold (three solo demos: 0.12, 0.20, 0.25). The Evaluator's gate rejects it, switches on class weights, and the rechecked model scores **0.966–0.970**. All three demos recovered.

(The older 0.06–0.13 collapse figure is from full-size 400-tree runs. The demo uses a smaller model to stay under 45 seconds, so say "under 0.25" on stage.)

## Works on other tables (same command, no code changes)

| Dataset | Blend | DecisionTree |
| :--- | :--- | :--- |
| Retail case (16 classes) | 0.961–0.966 | 0.912 |
| OpenML Adult (2 classes) | 0.803 | 0.764 |
| OpenML Car (4 classes) | 0.982 | 0.953 |
| Synthetic "gauntlet" with a planted leak (3 classes, 3 folds) | 0.402 | 0.368 |

On the gauntlet the Profiler excluded the planted leak `refund_issued_date` on its own in both the LightGBM and the blend runs. Its reasons: "Refund issuance is a downstream action taken after return" (`docs/reusability_results.md`) and "Refund issued only after a return, so it is downstream of outcome" (blend run). The wording changes between runs; the decision did not.

## What to say about the agents

- They do not raise the score: 0.9601 with the data dictionary vs 0.9598 without (`docs/reusability_results.md`).
- Their value: catching leaked columns, catching and fixing a collapsed model, explaining every decision in plain words, and running on a new table unchanged.
- Privacy: the LLM sees column names, statistics, the data dictionary and metrics. It never sees rows or cell values.
