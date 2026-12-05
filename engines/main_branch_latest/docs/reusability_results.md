# AutoML reusability results

The same full-mode CLI produced a passing standalone project for each input. Candidate and baseline macro-F1 values are means ± population standard deviations across shared grouped folds. Exact duplicate feature rows were grouped before model training. Wall time includes Python startup and generated-project tests. Runs shared one 16-core workstation.

| Dataset | Input rows | Classes | Folds | Promoted model | Macro-F1 | DecisionTree | Dummy | Wall s | Tokens in / out | OpenRouter USD | Agent modes |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Case with dictionary | 64,053 | 16 | 5 | LightGBM | 0.9601 ± 0.0129 | 0.9115 ± 0.0092 | 0.0500 ± 0.0000 | 221.40 | 9,418 / 1,303 | 0.0015933 | llm / llm / llm / llm |
| Case without dictionary | 64,053 | 16 | 5 | LightGBM | 0.9598 ± 0.0140 | 0.9115 ± 0.0092 | 0.0500 ± 0.0000 | 217.23 | 6,028 / 1,324 | 0.0012648 | llm / llm / llm / llm |
| Synthetic gauntlet | 3,000 | 3 | 3 | LightGBM | 0.3963 ± 0.0012 | 0.3679 ± 0.0142 | 0.2613 ± 0.0000 | 58.26 | 4,090 / 1,047 | 0.0009325 | llm / llm / llm / llm |
| OpenML Adult | 48,842 | 2 | 5 | LightGBM | 0.8017 ± 0.0035 | 0.7641 ± 0.0051 | 0.4320 ± 0.0000 | 78.92 | 4,219 / 900 | 0.0008719 | llm / llm / llm / llm |
| OpenML Car | 1,728 | 4 | 5 | LightGBM | 0.9694 ± 0.0205 | 0.9531 ± 0.0206 | 0.2059 ± 0.0002 | 79.33 | 4,011 / 974 | 0.0008881 | llm / llm / llm / llm |

Agent modes are listed in profiler, modeler, evaluator, packager order. LLM costs are the usage charges reported by OpenRouter, in USD.

## Gauntlet leakage

The profiler excluded `refund_issued_date` because “Refund issuance is a downstream action taken after return”. The exclusion applied to the candidate and both baselines and blocked derived features that use that date. Presence of the planted date had a standalone AUC of 0.8486 on the known returned-versus-kept labels.

The fixed-seed generator produced 3,000 rows, 1,200 catalog variants, 150 duplicate feature rows, one three-row class, and 30 missing labels. The pipeline omitted the missing-label rows from training and retained the three-row class. The smallest class limited this evaluation to three grouped folds.

## Reproduction

Regenerate the fixture with `python scripts/make_gauntlet.py`. Adult v2 (1590) and multiclass Car v3 (40975) were fetched by ID using `sklearn.datasets.fetch_openml` with `as_frame=True` and saved locally under `data/external/`. [OpenML Adult](https://www.openml.org/search?id=1590&type=data) and [OpenML Car](https://www.openml.org/search?id=40975&type=data).

Run the same CLI for each CSV, changing only the data path, target, optional case dictionary and holdout, and output path.

```powershell
python -m orchestrator.main --mode full --data tests/data/gauntlet.csv --target order_returned --out runs/reuse_final_gauntlet
python -m orchestrator.main --mode full --data data/external/adult.csv --target class --out runs/reuse_final_adult
python -m orchestrator.main --mode full --data data/external/car.csv --target class --out runs/reuse_final_car
python -m orchestrator.main --mode full --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --out runs/reuse_final_case_docs
python -m orchestrator.main --mode full --data data/train.csv --target contact --test data/test_features.csv --out runs/reuse_final_case_plain
```

- Case with dictionary used run `20261205T130738Z-3eeedc12` and output `runs/reuse_final_case_docs`.
- Case without dictionary used run `20261205T130738Z-de6dc36f` and output `runs/reuse_final_case_plain`.
- Synthetic gauntlet used run `20261205T130738Z-a6761c40` and output `runs/reuse_final_gauntlet`.
- OpenML Adult used run `20261205T130738Z-23142d73` and output `runs/reuse_final_adult`.
- OpenML Car used run `20261205T130738Z-324e984d` and output `runs/reuse_final_car`.
