# LLM agents in a tabular-classification AutoML pipeline: where they add measurable value, and how to test it with ablations

Method note: this session could not open arxiv.org (DNS blocked for WebFetch). Figures from arXiv papers come from search-engine excerpts of abstracts, introductions and tables. They were not checked against the full text. They are marked "(abstract-level)" where that matters. The MLE-bench GitHub leaderboard was read in full. Numbers from our own pipeline (macro-F1 0.9601 vs 0.9598, ~6-9k tokens, ~$0.001-0.002 per run, refund_issued_date excluded) come from the assignment brief. They are not published results.

## 1. Published evidence: effect sizes of LLM contributions against strong baselines

### Takeaway
The clearest published gains come from LLM-proposed feature engineering when each proposal is kept only if cross-validation confirms it. CAAFE raised mean ROC AUC from 0.798 to 0.822 over 14 datasets, about the size of switching from logistic regression to random forest. Independent follow-ups show that unchecked LLM features can lower performance. On full end-to-end ML engineering (MLE-bench), agents have improved from about 17% to about 64% medal rate in two years. No published study isolates the value of LLM model or class-weight selection on top of a tuned GBDT or AutoGluon, and the one 2026 head-to-head found that AutoML baselines are more stable.

### Cited Findings
**Feature engineering**
- CAAFE (Hollmann, Müller, Hutter, NeurIPS 2023) raised mean ROC AUC from 0.798 to 0.822 across 14 datasets. It improved 11, tied 2 and lost 1 (v5 abstract). The authors note this gain is similar to the average gain from random forest (AUC 0.782) over logistic regression (AUC 0.754) — [arXiv 2305.03403](https://arxiv.org/abs/2305.03403v5); [NeurIPS 2023 poster](https://neurips.cc/virtual/2023/poster/72592)
- CAAFE's protocol: the LLM proposes semantically meaningful features from a dataset description, each proposal is cross-validated, and it is kept only if CV performance improves. Each feature comes with a textual explanation. Per-dataset results are in Table 5 of the appendix — [arXiv PDF](https://arxiv.org/pdf/2305.03403); [NeurIPS supplement](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c2df4c35cdbee764ebb9e9d0acd5197-Supplemental-Conference.pdf); [PyPI caafe](https://pypi.org/project/caafe/0.1.2)
- OCTree (NeurIPS 2024) claims an average 5.0% reduction in relative prediction error over XGBoost, the best baseline, on the 19 Grinsztajn et al. classification tasks. It also claims to beat CAAFE and OpenFE, often with a 7B LLM. These are author-reported (abstract-level) — [arXiv 2406.08527](https://arxiv.org/html/2406.08527v2)
- LLM-FE (2025) frames feature engineering as LLM-guided evolutionary search, with XGBoost as the predictor and GPT-3.5-Turbo as the backbone. It compares against OpenFE, AutoFeat, CAAFE, FeatLLM and OCTree and claims to beat them consistently (author-reported) — [arXiv 2503.14434](https://arxiv.org/html/2503.14434v2)
- Küken, Purucker and Hutter (2024) tested 4 LLMs on 27 tabular datasets. The LLMs favour simple operators such as addition and underuse group-by-then-aggregate. The two frontier models were worst affected, and their generated features lowered average predictive performance. Llama3.1-8B and Mistral-7B were less biased. The test protocol includes a memorization check — [arXiv 2410.17787](https://arxiv.org/html/2410.17787v2); [NeurIPS 2024 workshop](https://neurips.cc/virtual/2024/103120)
- LATTEArena (2026) says systematic evaluation of LLM-powered tabular feature engineering is "conspicuously absent", so cross-method comparisons are still mostly author-reported — [arXiv 2606.09004](https://arxiv.org/pdf/2606.09004)
- FeatLLM (LLMs engineering features for few-shot tabular learning) exists as a related method. I did not retrieve its numbers — [arXiv 2404.09491](https://arxiv.org/pdf/2404.09491)

**Hyperparameter and model selection**
- Zhang et al. (2023), "Using LLMs for Hyperparameter Optimization": on HPOBench (8 datasets × 4 model types = 32 tasks, budget of 10 evaluations), GPT-4 Turbo beat random search on 81.25% of tasks. SMAC3 Bayesian optimization beat random search on 56.25% (RF surrogate) and 50.00% (GP surrogate). The v1 abstract is more cautious: "comparably or better" than random search and BO — [arXiv 2312.04528v2](https://arxiv.org/html/2312.04528v2); [NVIDIA Research](https://research.nvidia.com/publication/2023-12_using-large-language-models-hyperparameter-optimization); [NeurIPS 2023 workshop](https://neurips.cc/virtual/2023/82902)
- AutoML-GPT (2023) exists as an LLM-for-AutoML system. I did not retrieve its numbers — [arXiv 2309.01125](https://arxiv.org/pdf/2309.01125)
- SLLMBO (sequential LLM-based HPO) is a follow-up line of work. I did not retrieve its numbers — [arXiv 2410.20302](https://arxiv.org/html/2410.20302v2)

**End-to-end ML-engineering agents**
- MLE-bench (OpenAI, 2024; 75 Kaggle competitions; medal rate, mean ± SEM, 24 h). At launch the best was AIDE + o1-preview at 17.12% (All). AIDE + GPT-4o scored 8.63%, AIDE + Claude-3.5-Sonnet 7.56%, OpenHands + GPT-4o 4.89% and MLAB + GPT-4o 1.60%. By 2026 the top entries were Famou-Agent 2.0 + Gemini-3-Pro at 64.44%, AIBuildAI + Claude-Opus-4.6 at 63.11% and CAIR MARS+ at 62.67%. The scaffold matters a lot: with GPT-4o, AIDE scored 8.63% and MLAB 1.60% — [MLE-bench GitHub](https://github.com/openai/mle-bench)
- The MLE-bench maintainers list competitions where leakage allows trivial or near-perfect scores. For example, random-acts-of-pizza's `giver_username_if_known` reveals the outcome. Some tabular playground competitions show little gap between top and median scores. Entries that used test-set feedback (Disarray, 77.78%) are listed separately. New submissions were paused on 2026-04-24 — [MLE-bench GitHub](https://github.com/openai/mle-bench)
- Agent K v1.0 reports a 92.5% success rate across tabular, CV, NLP and multimodal tasks, and medals "equivalent to a Kaggle Grandmaster" (6 gold, 3 silver, 7 bronze) (author-reported) — [arXiv 2411.03562](https://arxiv.org/pdf/2411.03562)
- DS-Agent (case-based reasoning) is at [arXiv 2402.17453](https://arxiv.org/pdf/2402.17453). A secondary source reports 100% success with GPT-4 on 12 development tasks. I could not verify this against the paper.
- AutoKaggle reports a 0.85 valid-submission rate and 0.82 comprehensive score on 8 Kaggle tasks (abstract). A table excerpt lists 0.85 as "made submission" and 0.70 valid submission for o1-mini, so the figures are internally inconsistent in the excerpts — [arXiv 2410.20424](https://arxiv.org/html/2410.20424v3); [ICLR 2025 slides](https://www.iclr.cc/media/iclr-2025/Slides/34847_obzPFn5.pdf)
- A 2026 ACL Findings paper compares a multi-agent LLM framework with AutoGluon, MLJAR and H2O. It finds the AutoML baselines "generalize more reliably" and are more resilient to instance perturbations. It also checks whether LLM performance reflects memorization — [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1994.pdf)
- "Agentic Search Spaces for Tabular ML" (2026): table fragments show AutoGluon and LightGBM moving only slightly between default and agentic settings on TabArena datasets. I saw fragments only — [arXiv 2609.16309](https://arxiv.org/pdf/2609.16309)
- TabArena: the best single-model performance usually comes from post-hoc ensembling of tuned hyperparameter configurations. Tuned GBDT plus ensembling is the bar an LLM must beat — [arXiv 2506.16791](https://arxiv.org/html/2506.16791v1)
- LightAutoDS-Tab (2025) uses an LLM agent to orchestrate existing AutoML tools rather than replace them. I did not see its numbers — [arXiv 2507.13413](https://arxiv.org/html/2507.13413v1)
- MLZero (2025) is a multi-agent end-to-end ML system with AutoGluon lineage. I did not retrieve its numbers — [arXiv 2505.13941](https://arxiv.org/pdf/2505.13941)
- A vendor report (W&B, 2026) claims an internal agent ranked first of 27 agent systems on MLE-bench tabular tasks. It has not been peer-reviewed — [W&B report](https://wandb.ai/wandb_fc/tabular-nomad/reports/-Tabular-ML-didn-t-die-It-was-just-waiting-for-agents--VmlldzoxNzQwMzQ5Ng)

### Inferences
- The published gains come from generate-and-verify loops (CAAFE, OCTree, LLM-FE, AIDE tree search), where the LLM proposes many candidates and execution decides. Our design calls each agent once with a fixed menu. It is closer to "LLM as prior or default chooser", where the expected accuracy gain over a sound deterministic default is small. This matches our measured 0.9601 vs 0.9598.
- Our measured dictionary effect (+0.0003 macro-F1) is about 2% of the fold std (~0.013). It cannot be told apart from zero without a paired analysis, and very likely stays indistinguishable even with one. Claim "no measurable accuracy effect" for that dataset rather than a gain.
- For choosing among lgbm, hgb and dt with class weights, a deterministic rule or a small CV sweep of 3 × 2 = 6 configs is cheap and exhaustive. The LLM modeler's defensible value is explanation and a good first guess under a time budget, not accuracy. This needs to be verified on our datasets with the ablation below.
- The most plausible distinctive value is semantic: leakage suspicion from column names and dictionaries, and type inference such as IDs, dates and codes stored as numbers. These are cases where aggregate statistics alone are ambiguous. CAAFE's gains also depend on the dataset description, which points the same way.

### Gaps
- I found no peer-reviewed study that ablates individual agent roles (profiler, modeler, evaluator, packager) in a tabular AutoML pipeline against tuned GBDT or AutoGluon.
- AutoML-Agent (Trirat et al., 2024/ICML 2025): I retrieved no success-rate or baseline numbers.
- AIDE's own tabular results (Weco technical report) and MLAgentBench (Huang et al., 2024) per-task numbers were not retrieved. MLAgentBench is cited only through the MLE-bench MLAB baseline (1.60%).
- I found no survey numbers from "LLMs for tabular data" surveys.
- MLE-bench medal rates cover mixed modalities. I found no official breakdown restricted to tabular classification.

## 2. Failure modes: memorization, hallucination, nondeterminism, prompt sensitivity, cost

### Takeaway
On public datasets such as Adult, apparent LLM competence can partly be memorization. Contamination effects show up mainly when columns or categories are semantically meaningful, and they shrink when names are randomized. Temperature 0 does not guarantee identical outputs from hosted APIs. Prompt formatting alone can move results by several points. Our evaluation therefore needs obfuscated-name controls, repeated runs and prompt variants.

### Cited Findings
- Bordt et al. (COLM 2024), "Elephants Never Forget": LLMs have memorized many popular tabular datasets verbatim and perform better on datasets seen in training, which indicates overfitting. They also show non-trivial performance on novel datasets and are fairly robust to data transformations. Except for Iris, the evidence is usually for memorization of the first rows only. For Adult, the header test suggests the models know its first rows, but there is no evidence of random-row memorization (abstract and excerpts; Adult details differ across versions). They released the `tabmemcheck` package for testing this — [arXiv 2404.06209v3](https://arxiv.org/html/2404.06209v3); [earlier workshop version, arXiv 2403.06644](https://arxiv.org/html/2403.06644v1)
- Silvestri et al. (2025): contamination effects appear "exclusively" for datasets with strong semantic cues, meaning meaningful column names or interpretable categories. When those cues are removed or randomized, performance drops sharply. The authors argue that apparent LLM tabular competence may partly reflect memorization — [arXiv 2510.20351](https://arxiv.org/html/2510.20351v1)
- Küken et al. include a memorization test in their feature-engineering evaluation protocol — [arXiv 2410.17787](https://arxiv.org/html/2410.17787v2)
- Nondeterminism at temperature 0: Thinking Machines Lab (Horace He, Sept 2025) attributes most endpoint nondeterminism to missing batch invariance. Kernels return slightly different numbers depending on batch size, which depends on server load, so the same prompt can produce different outputs even with greedy decoding. Fixes such as batch-invariant kernels cost throughput. I reached this only through secondary sources — [OpenAI community thread](https://community.openai.com/t/defeating-nondeterminism-in-llm-inference/1358623); [practitioner write-up](https://medium.com/@siddhantg314/defeating-nondeterminism-in-llm-inference-in-practice-38a7dd1e4112); [LLM-42, Microsoft Research](https://www.microsoft.com/en-us/research/?p=1163354)
- One 2026 preprint reports double-digit accuracy swings across repeated T=0 runs of an evaluation suite (unverified preprint) — [arXiv 2605.30218](https://arxiv.org/html/2605.30218v1)
- Prompt sensitivity (Sclar et al., ICLR 2024): formatting-only changes moved accuracy by up to 76 points (LLaMA-2-13B, few-shot). Across 320 formats and 53 tasks, GPT-3.5 showed a maximum spread of 56 points and a median spread of 6.4 points. Sensitivity persists with larger models, more shots and instruction tuning. Format effects correlate only weakly between models. The authors recommend reporting ranges across formats (FormatSpread) — [arXiv 2310.11324](https://arxiv.org/abs/2310.11324); [ICLR 2024](https://iclr.cc/virtual/2024/poster/18650)
- LLM feature generators can hurt: frontier models' features lowered average performance in Küken et al. — [arXiv 2410.17787](https://arxiv.org/html/2410.17787v2)
- Leaky features are common enough in real competitions that MLE-bench lists several where leakage allows near-perfect scores — [MLE-bench GitHub](https://github.com/openai/mle-bench)

### Inferences
- For OpenML Adult and Car, any profiler or leakage result produced with real column names may be inflated by prior knowledge of the dataset. The LLM may "know" that `fnlwgt` is a sampling weight or that Car is a deterministic rule-based dataset. Report these as contamination-prone. Rely mainly on the synthetic gauntlet and on obfuscated or renamed variants.
- The refund_issued_date result works because it is semantic reasoning about a name ("refund issued" implies it happens after the outcome). Name obfuscation should remove the LLM's ability to flag it. If detection survives obfuscation, the signal comes from statistics, and a deterministic rule (single-feature AUC above a threshold) could do the same job. This is a useful diagnostic control.
- Hallucinated columns: with JSON-schema outputs, enforce `enum` of actual column names (or validate after the call) so any column not in the dataset is rejected. Count rejections as a failure-mode metric. There is no published rate for this; we should measure it.
- Nondeterminism: log a hash of each decision and repeat runs (N ≥ 10 per condition) to measure decision flip rate, even at T=0.
- Cost and latency are small in our setup (~$0.001-0.002 per run, per our own measurement). Per-call latency (network plus generation) should be measured against the 60 s demo budget.

### Gaps
- I could not fetch the original Thinking Machines post (thinkingmachines.ai). Its claims are cited through secondary sources.
- I found no published rate of hallucinated column names in schema-constrained tabular agents.
- I found no study of whether vendor structured-output modes reduce run-to-run decision variance. Provider docs on structured outputs and determinism were not retrieved.
- Exact Adult/Car results per memorization test (Bordt) were not verified against the full text.

## 3. Privacy and local-LLM feasibility

### Takeaway
Sending only aggregates, column names and dictionaries avoids exposing rows. Column names and dictionaries can still reveal sensitive schema or business information, and aggregates such as min, max and rare-category values can leak individual values for small groups. A local model on CPU looks feasible for short, schema-constrained prompts, but prompt processing of 6-9k tokens is the bottleneck, so we need to benchmark on the demo machine.

### Cited Findings
- llama.cpp's `llama-bench` reports prompt processing (pp) and text generation (tg) throughput separately, as tokens/s mean ± std, via the `-p` and `-n` flags — [llama-bench README (Debian sources)](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/tools/llama-bench/README.md)
- OpenBenchmarking (llama.cpp b4397, CPU BLAS, Mistral-7B Q8, pp at 2048 tokens) shows public results with a median of about 69 t/s and a range of 15-153 t/s across machines — [OpenBenchmarking llama-cpp](https://mail.openbenchmarking.org/test/pts/llama-cpp-2.1.1)
- An older-hardware run of a 7B Q4_0 model gives pp64 of about 23 t/s on 4 threads and about 12 t/s on 2 threads — [mgroeber.de benchmark](https://www.mgroeber.de/benchmarking-llamacpp-on-legacy-hardware-2.html)
- A Linux CPU-only test of 8 models reports 15-30 tok/s generation as "responsive", and about 80-96 tok/s prompt eval for a 1.1B model — [It's FOSS](https://itsfoss.com/testing-local-llms-without-gpu)
- A 2026 paper evaluates a CBR-augmented R&D-Agent with a locally deployable small language model for autonomous data science, which suggests local SLM agents are being studied — [arXiv 2606.05250](https://arxiv.org/pdf/2606.05250)
- Küken et al. found that the small open models (Llama3.1-8B, Mistral-7B) were less biased toward harmful simple features than frontier models in feature engineering — [arXiv 2410.17787](https://arxiv.org/html/2410.17787v2)

### Inferences
- Back-of-envelope estimate (needs verification): a 7k-token prompt at 50-150 t/s prompt processing takes about 50-140 s for a 7B model on CPU, which exceeds a 60 s budget for four agents. A 1-3B Q4 model at a few hundred t/s, or a much smaller prompt (about 1-2k tokens per agent, with the KV cache for the shared system prompt reused), could fit. Plan: run `llama-bench -p 2048 -n 256` with the candidate GGUF on the demo laptop, and shrink prompts to only the statistics each agent needs.
- Keep the deterministic fallbacks as the guaranteed path. The local LLM is then optional and has no effect on correctness gates.
- Privacy mitigations to describe in the model card: suppress min/max and rare-category values below a k-anonymity-style count threshold; optionally alias column names (which also serves as the memorization control); log the exact payload sent to the LLM for audit.

### Gaps
- I found no source that quantifies the re-identification risk of sending column-level aggregates or dictionaries to an LLM API.
- I found no direct CPU benchmark of a 3B Q4 model on a modern laptop, and no source for JSON-schema-constrained decoding overhead in llama.cpp or Ollama.

## 4. Ablation design: proving or disproving agent value

### Takeaway
Use a paired, factorial, repeated-run design: 5 agent configurations × 2 dictionary states × {real, obfuscated} names, on identical grouped-CV folds and seeds. Report paired deltas with corrected-resampled-t or bootstrap CIs, decision flip rates, leakage recall and precision on planted faults, and cost and wall time. Pre-register the "no effect" margin (for example, ±0.005 macro-F1). Treat equivalence within that margin as the expected result for accuracy. The case for the agents rests on detection and explanation metrics.

### Cited Findings
- The standard paired t-test over resampled or CV splits inflates Type I error because it underestimates variance (Dietterich, 1998). Nadeau and Bengio (2003) proposed the corrected resampled t-test, which inflates the variance term by n_test/n_train. Bouckaert and Frank (2004) gave the repeated k-fold variant. All are implemented in the R package `correctR` — [correctR vignette](https://cran.r-project.org/web/packages/correctR/vignettes/correctR.html); [correctR README](https://cran.r-project.org/web/packages/correctR/readme/README.html)
- Bouthillier et al. (MLSys 2021), "Accounting for Variance in ML Benchmarks", model multiple sources of variance (data splits, seeds, hyperparameter choice) and argue that benchmark comparisons often ignore them — [arXiv 2103.03098](https://arxiv.org/pdf/2103.03098.pdf)
- Sclar et al. recommend reporting performance ranges over plausible prompt formats rather than a single format — [arXiv 2310.11324](https://arxiv.org/abs/2310.11324)
- MLE-bench reports mean ± SEM over multiple seeds and pads incomplete seeds with failing scores. This is a precedent for counting failed runs as failures rather than dropping them — [MLE-bench GitHub](https://github.com/openai/mle-bench)
- Obfuscation and randomization of semantic cues is the published control for contamination — [arXiv 2510.20351](https://arxiv.org/html/2510.20351v1); [tabmemcheck / Bordt et al.](https://arxiv.org/html/2404.06209v3)

### Inferences (proposed protocol, to be run on our datasets)
**Factors**
- Agent configuration: (a) all fallbacks; (b) profiler only; (c) modeler only; (d) evaluator only; (e) all agents. Optionally add (f) all agents except the profiler (leave-one-out), to detect interactions.
- Dictionary: on or off.
- Names: real, or obfuscated (`c01…cNN` with category values recoded). Run this on Adult, Car and the 64k dataset to separate semantic reasoning from memorization.
- Prompt variant: 2-3 paraphrased or reformatted system prompts, following Sclar et al.
- Repeats: ≥10 runs per cell at T=0, to measure API nondeterminism.

**Paired accuracy analysis**
- Fix grouped-CV folds and model seeds across all configurations, so every comparison is paired on identical folds.
- Use repeated grouped k-fold (for example 5×5 or 10×5) and apply the Nadeau-Bengio/Bouckaert-Frank corrected t on the per-fold differences in macro-F1. Alternatively, use a paired bootstrap over folds. Report the mean Δ, the 95% CI and the corrected p-value.
- The variance that matters is the std of the paired differences, which is usually much smaller than the 0.013 fold std of the raw scores. Report both.
- Add a holdout check where grouping allows it, and a group-wise bootstrap of out-of-fold predictions.
- Correct for multiple comparisons across configurations (Holm). Declare equivalence with TOST against the pre-registered margin.
- Include strong external baselines: tuned LightGBM (small random or Optuna search) and AutoGluon `medium_quality`, so agent value is measured against them as well as against our own fallbacks.

**Injected-fault suite (detection metrics)**
- Planted post-outcome leakage. Vary the name semantics: a semantic name such as `refund_issued_date`, a neutral name such as `d_17`, and a misleading name. Vary the strength too: single-feature AUC of 0.6, 0.75, 0.85 and 0.99. Measure recall, precision and FPR of the leakage flags, and compare against a deterministic rule (single-feature AUC above τ; post-dated timestamps). This shows whether the LLM adds recall beyond statistics.
- Identifier columns (row IDs, near-unique keys), target-encoded proxies, and duplicate target copies with noise.
- Unweighted collapse: a severely imbalanced target with no class weights. Measure the rate at which the evaluator recommends weighting, and whether the CV gain after re-running is confirmed.
- Type traps: zip codes or ICD codes stored as integers, dates as strings, numeric categoricals. Score agreement with an oracle type map.
- Distractor columns with no signal that have suggestive names. This measures the false-positive leakage rate and how often the profiler drops useful features.

**Decision-quality metrics**
- Agreement with an oracle, defined as the best config from an exhaustive CV sweep over the 6 modeler options (lgbm/hgb/dt × weighting), and regret (oracle F1 minus chosen F1).
- Evaluator: precision of recommendations, meaning the share where a re-run confirms a paired gain above the noise threshold.
- Stability: decision flip rate across the ≥10 repeats and across prompt variants. Count schema-validation failures, hallucinated-column rejections and fallback activations.

**Cost metrics**
- Input and output tokens per agent, cost per run, wall time per agent, and end-to-end time against the 60 s budget. Run with the hosted API and with a local model.

**Interpretation rule**
- If (e) is equivalent to (a) on F1 but improves leakage recall at a similar FPR, the defensible claim is that agents add safety and semantics, not accuracy.
- If profiler leakage recall falls to the statistical-rule level under obfuscation, its value is name-semantic. That is legitimate on private data, but contamination-prone on Adult and Car.

### Gaps
- I found no published ablation template specific to multi-agent tabular AutoML. The protocol above is assembled from general ML-comparison methodology and must be validated in practice.
- I did not retrieve Demšar (2006) or Benavoli et al. (Bayesian signed-rank/ROPE) for multi-dataset comparisons. Both are standard references worth adding if comparing across many datasets.

## 5. Division of authority: what Python owns, what agents propose, and how to accept or reject

### Takeaway
Python should own anything that affects measured performance or safety: splits, metrics, gates, promotion, final refit and serialization. Agents should only propose, from closed menus. Each proposal should be accepted only when a deterministic check confirms it: a schema plus enum check, and for refinements a counterfactual CV re-run with a paired gain above noise. This is the same "keep only if CV improves" mechanism behind CAAFE's published gains.

### Cited Findings
- CAAFE keeps an LLM-generated feature only if cross-validated performance improves. The verification is done by execution, not by LLM judgment — [arXiv 2305.03403](https://arxiv.org/pdf/2305.03403)
- Unverified LLM feature proposals can lower performance (frontier LLMs in Küken et al.) — [arXiv 2410.17787](https://arxiv.org/html/2410.17787v2)
- Leakage and test-set feedback can produce misleading scores. MLE-bench lists such competitions separately and segregates submissions that used test-set feedback — [MLE-bench GitHub](https://github.com/openai/mle-bench)
- AutoML baselines generalize more reliably and are more robust to perturbations than a multi-agent LLM framework — [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1994.pdf)
- Uncorrected paired tests over CV folds overstate significance, so acceptance thresholds should use corrected tests — [correctR vignette](https://cran.r-project.org/web/packages/correctR/vignettes/correctR.html)

### Inferences
- **Python owns:** data loading; grouped splits and seeds; metric definitions; hard quality gates (minimum macro-F1, per-class recall floor, calibration checks); the leakage gate based on statistics (single-feature AUC and temporal checks); model promotion; final refit; serialization; the model-card facts table (numbers are injected, never written by the LLM).
- **Agents propose:** semantic type hints, leakage suspicion with a reason, interpretation of the dictionary, one refinement chosen from the menu, and narrative prose.
- **Acceptance rules:**
  1. JSON-schema validation with column names enforced via `enum`. Any proposal that fails goes to the fallback.
  2. Allowed-action menus only, with no free-form code.
  3. Leakage: an LLM flag causes exclusion only when (a) a statistical red flag co-occurs (for example single-feature AUC ≥ τ, or a timestamp after the label time), or (b) a conservative policy excludes it and logs it for human review. Track the false-positive cost by measuring the F1 loss from dropping wrongly flagged columns.
  4. Refinements: re-run the same grouped CV folds and accept only if the paired Δ macro-F1 > 0, with a corrected-t lower confidence bound above 0 or above a minimum effect, for example 1 SE of the paired difference. Otherwise keep the incumbent.
  5. Packager: the prose may reference only numbers from the facts table. Post-check every number in the prose against the table.
- **Log every proposal, verdict and reason** in an audit trail. These logs provide the data for the decision-quality metrics in section 4.

### Gaps
- I found no published evaluation of "LLM proposes, statistics gate" leakage detection (LLM-based leakage detection specifically). The search returned contamination studies and non-LLM detectors such as Kumo's contribution-score heuristic ([Kumo docs](https://kumo.ai/docs/troubleshooting/what-mechanisms-does-kumo-provide-to-detect-data-leakage.md)) and integrated-gradients leakage detection for relational foundation models ([arXiv 2609.36384](https://arxiv.org/pdf/2609.36384), AUROC 0.911 for ranking leakers). Our refund_issued_date result is therefore new evidence for us, but it is a single anecdote until we run the injected-fault suite.
