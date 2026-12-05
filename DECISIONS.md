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
| 15 | `engines/main_branch/` = unchanged copy of `main` @ `ae81262` (git archive), run as a separate process from that folder; selectable as second engine in the UI with an "Engine comparison" tab | compare both pipelines on identical data without touching `main` or mixing packages |
| 16 | Model search 16:00-16:30 on the strict folds: HistGB-300 (0.903, 285 s), LightGBM-400 like `main` (0.897), P2 variants (reg 0.908, bag 0.902, balanced 0.900, w0.75 0.905), nested per-class scaling (-0.0025) — none beats P2+P1 (0.9108) | no cheap quality gain exists on this data; documented instead of shipping noise |
| 17 | New preset `lgbm_p3` (P2 trees, fully balanced weights) is the **budget fallback** for P1 instead of dropping the second model; P1 stays default | P3 equals P1 on the case (0.909 vs 0.911, bal.acc 0.920 vs 0.917, -37 % CPU) but is clearly worse on small/messy data (messy_leak hold-out 0.846 vs 0.917) |
| 18 | Second, newer copy `engines/main_branch_latest/` = `main` @ `5db4971` (adds docs/experiments_toward_097.md + experiments/ scripts; pipeline code identical); the UI uses the newest copy, the first copy stays untouched | user asked to bring the newest main state over without touching main or deleting anything |
