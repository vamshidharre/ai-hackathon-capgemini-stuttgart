# Decisions

Deviations from `IMPLEMENTATION_PLAN.md` and team decisions (one line each + reason).

| # | Decision | Reason |
|---|---|---|
| 1 | Skeleton contracts (`automl/contracts.py`) kept; `Strategy` gained `imbalance`, `Review` gained `imbalance`, `CandidateResult.model` is a free string | Fastest path to a working pipeline; the plan's smaller Strategy schema lives in `agents.StrategistOutput` (what the LLM may decide) |
| 2 | LLM layer = skeleton `llm.py` (raw httpx, prompt-hash cache) + `mock` provider + Anthropic call without `temperature`, `output_config.effort=low`, default `claude-haiku-5-5` | Avoids the 1 s SDK import; current models reject sampling params |
| 3 | Strategist and reviewer outputs are closed menus (`agents.StrategistOutput`, `agents.ReviewerOutput`); semantic repair counts as the single retry | D17-D19 |
| 4 | Rule reviewer always accepts (reports issues only) | No deterministic knob reliably fixes weak classes (tuning / class scaling measured as noise) |
| 5 | Split signature found on the case data with 5 columns (sku_activation_date, assortment_wave_id, wave_order_qty, packaging_revision_no, listing_effective_date) | Greedy extension with a 10 % relative gain rule; plan's 4-column key + listing_effective_date |
| 6 | Dup-aware second pass and test-mix estimate use `lgbm_p2` only and are skipped when the budget is short | Reporting only, never used for model selection |
| 7 | Dataset name = first non-generic name of file stem / parent dirs, else the target name | `data/data/train.csv` would otherwise be called "train" |
| 8 | Constant = one value AND no missing cells; one value + missing = binary | `catalog_approval_type` (127 missing rows) carries signal; was wrongly dropped |
| 9 | Statistical leak = single-column macro-F1 ≥ 0.90, ≥ 0.20 ahead of the 2nd-best column, ≥ 500 rows; otherwise only flagged `strong_single_feature` for the LLM | iris petal columns are strong, not leaks |
| 10 | A DecisionTree that fairly beats the boosted mean is shipped without "degraded" status; degraded only if no boosted candidate passed the guard | iris run returned exit 5 although nothing failed |
| 11 | `REL_COST(lgbm_p1) = 3.5 × lgbm_p2` for budget planning | measured 272 s vs 73 s (case), 6.5 s vs 2.2 s (messy) |
| 12 | Macro averages over classes present in y_true (as the official `evaluate.py`) | parity test found a 0.1 difference when predictions contain unseen labels |
| 13 | No real LLM key was available during the build: agent path verified with the offline `mock` provider (same parsing, validation, merge and gate code) | provider/key to be added in `.env` (`LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...`) |
| 14 | Post-outcome demo column agrees with the label 85 % (60 % made the effect pure noise) | demo must show what a real post-outcome field does |
