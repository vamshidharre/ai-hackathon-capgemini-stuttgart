# Results for the pitch

Every number here comes from a run log under `runs/` (not committed) or from the files named. Scores are macro-F1 from 5-fold grouped cross-validation (StratifiedGroupKFold; exact duplicate rows always land in the same fold). The organizers' test labels are hidden, so there is no test-set score.

## Final model (locked 2026-12-05, 19:47)

**Blend of LightGBM (400 trees, learning rate 0.05) + HistGradientBoosting (300 rounds, learning rate 0.1), balanced class weights, probabilities averaged.** Checked with 5-fold grouped cross-validation, then trained once on all 64,053 rows. The submission (`submissions/predictions_final.csv`, tag `freeze-candidate`) uses this model.

### Final check run (18:32, all four agents on the LLM, laptop on power, quiet CPU; run `20261205T173251Z-1e67db6b`)

| | Our blend | Official DecisionTree |
| :--- | :--- | :--- |
| Macro-F1 | **0.9637 ± 0.016** | 0.9115 ± 0.009 |
| Balanced accuracy | 0.9590 | 0.9032 |
| Accuracy | **0.9964** | 0.9846 |
| Weighted F1 | 0.9964 | 0.9846 |
| Macro false-positive rate | 0.04% | 0.15% |

- Per fold: 0.9785, 0.9495, 0.9405, 0.9766, 0.9735. Weakest contacts: CONTACT_03 (0.82, 38 rows), CONTACT_08 (0.90, 31 rows).
- Predictions agree with the submitted file on 99.9% of the 15,944 test rows.
- Agents: Profiler, Modeler, Evaluator, Packager all answered on the LLM (4 calls, 9,569 tokens in / 1,360 out, **$0.0016**). Profiler dropped `row_id` and 3 near-constant columns, kept 34 columns and added 6. Evaluator accepted the model (+0.052 over the baseline, no contact at F1 0). Packager's 3 tests passed.

| Step | Seconds |
| :--- | ---: |
| Profiler agent | 5.1 |
| Modeler agent | 1.4 |
| 5-fold cross-validation (blend + baseline) | 147.6 |
| Evaluator agent | 2.4 |
| Out-of-fold predictions | 1.0 |
| Final training on all rows | 27.1 |
| Predicting 15,944 test rows | 2.2 |
| Packager agent | 4.0 |
| Project tests | 9.9 |
| **Total, command start to finish** | **204.8 (about 3.4 min)** |

Compute: 1,657 CPU seconds, about €0.018; peak memory 584 MB.

### Demo run recorded on video (19:06, run `20261205T180614Z-ad7f3842`)
Forced unweighted LightGBM: macro-F1 **0.19**, gate failed, Evaluator chose `switch_class_weights`; rechecked model **0.97**, accepted. All four agents on the LLM; 41 s in total. Videos: `presentation/demo_video.mp4` (63 s) and `presentation/demo_video_short.mp4` (24 s, training wait cut and labelled); not committed.

### GPU
The laptop has an NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), but this model cannot use it: the installed LightGBM 4.7.0 stops with "GPU Tree Learner was not enabled in this build" (tested 19:46), and scikit-learn's HistGradientBoosting has no GPU support. All runs are CPU only.

### Speed note (not adopted)
Back to back on power (19:39-19:45, `--no-llm`): the same blend with LightGBM at 100 trees took 180 s vs 217 s for 400 trees (17% faster, 1,158 vs 1,729 CPU seconds) at the same score (0.9654 vs 0.9645, 2/5 folds). The model stays at 400 trees.

## Accuracy push toward 99.9 % (2026-12-06, after the event; nothing adopted)

Same grouped folds, `--no-llm`, one full run each. Full write-up: `docs/accuracy_push_999.md`.

| Run | Errors of 64,053 | Accuracy | Macro-F1 | Balanced acc. | Folds won | Adopted |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Baseline: our blend, fallback feature plan | 210 | 0.9967 | 0.9645 | 0.9612 | — | — |
| a) 12 fixed derived features | 233 | 0.9964 | 0.9626 | 0.9579 | 2/5 | no |
| b) 3 date gaps from the error analysis | 223 | 0.9965 | 0.9639 | 0.9616 | 3/5 | no |
| c) LightGBM ×3 seeds + HistGB + XGBoost ×3 seeds | 217 | 0.9966 | 0.9686 | 0.9688 | 4/5 | no (7 more errors) |

- 99.9 % is not reachable: it allows 64 errors, and 63 of the 210 are rows where the training data say something else for every comparable row. 192 of the 210 errors are rows whose distributor/wave/date context is new.
- c) is the only change that helps the jury's metric (macro-F1 +0.004, balanced accuracy +0.008), at 2.2× the cross-validation time and with a new dependency. Not adopted under the accuracy rule; the team can still choose it.
- Honest reading of the numbers: the hidden test set mixes in far more new SKU-waves than our folds (26.6 % of test rows share their SKU-wave key with train, 65.3 % of validation rows do). Re-weighted to that mix, expect about **99.35 % accuracy and macro-F1 about 0.94** on the test set, not 99.67 % and 0.9645. This is an estimate; the test labels are hidden.

## Headline (case data, 16 contacts)

| Model | Macro-F1 (mean ± fold SD) |
| :--- | :--- |
| Majority class | 0.050 |
| Official DecisionTree baseline | 0.912 ± 0.009 |
| **Our default: balanced LightGBM + HistGB blend** | **about 0.96** (0.961 to 0.966 across five live runs, fold SD ~0.014) |

- Three solo full runs: 0.9650, 0.9656, 0.9645 (`docs/solo_timings.md`).
- The final submission run (`submissions/predictions_final.csv`, run `20261205T145539Z-7434dda3`) scored 0.9613 ± 0.014. Same code; the Profiler's feature plan differed (it treated two revision numbers as categories and added two date differences). Across the five live runs (including the 18:32 final check, 0.9637): 0.961 to 0.966. Safe wording on stage: "about 0.96, versus 0.91 for the official baseline".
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
