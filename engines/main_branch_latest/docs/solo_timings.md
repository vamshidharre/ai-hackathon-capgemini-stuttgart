# Solo case timings

The seven commands ran sequentially on the 16-core workstation with no other benchmark running. CLI wall time includes interpreter startup and generated-project tests. Full scores use five grouped folds. Demo scores show the recovered result on one grouped fold.

| Run | CLI wall s | Macro-F1 ± fold SD | Tokens in / out | LLM USD | CPU s | Compute EUR | Agent modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Full 1 | 209.09 | 0.9650 ± 0.0146 | 9,466 / 1,515 | 0.0017041 | 1673.89 | 0.018599 | llm / llm / llm / llm |
| Full 2 | 203.81 | 0.9656 ± 0.0143 | 9,542 / 1,378 | 0.0016432 | 1639.41 | 0.018216 | llm / llm / llm / llm |
| Full 3 | 193.68 | 0.9645 ± 0.0130 | 9,378 / 1,277 | 0.0015763 | 1558.27 | 0.017314 | llm / llm / llm / llm |
| Demo 1 | 38.10 | 0.9669 ± 0.0000 | 10,728 / 1,607 | 0.0018763 | 32.78 | 0.000364 | llm / llm / llm / llm |
| Demo 2 | 37.71 | 0.9657 ± 0.0000 | 10,616 / 1,746 | 0.0019346 | 30.36 | 0.000337 | llm / llm / llm / llm |
| Demo 3 | 41.69 | 0.9704 ± 0.0000 | 10,668 / 1,653 | 0.0018933 | 35.30 | 0.000392 | llm / llm / llm / llm |
| Full without LLM | 208.90 | 0.9645 ± 0.0130 | 0 / 0 | 0.0000000 | 1730.39 | 0.019227 | fallback / fallback / fallback / fallback |

Agent order is Profiler, Modeler, Evaluator, and Packager. LLM USD comes from OpenRouter usage. Compute is an estimate using €0.04 per occupied vCPU-hour.

- Full with LLM mean 202.19 s, minimum 193.68 s, maximum 209.09 s.
- Forced demo mean 39.17 s, minimum 37.71 s, maximum 41.69 s.

## Stage wall times in seconds

| Run | Profile | Modeler | CV | Evaluate | Recovery CV | Re-evaluate | OOF | Refit | Predict | Package | Packager LLM | Pytest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full 1 | 5.08 | 1.82 | 147.89 | 2.59 | — | — | 1.02 | 32.34 | 2.00 | 3.57 | — | 9.75 |
| Full 2 | 4.65 | 1.68 | 147.01 | 2.72 | — | — | 1.09 | 28.64 | 1.90 | 3.49 | — | 9.75 |
| Full 3 | 4.77 | 1.45 | 138.73 | 2.46 | — | — | 1.03 | 26.65 | 2.19 | 3.55 | — | 9.90 |
| Demo 1 | 4.50 | 1.55 | 15.14 | 2.30 | 2.74 | 2.20 | 0.21 | — | 0.47 | 0.06 | 2.40 | 5.94 |
| Demo 2 | 4.74 | 1.52 | 14.48 | 3.22 | 2.24 | 2.14 | 0.20 | — | 0.45 | 0.07 | 2.98 | 5.72 |
| Demo 3 | 4.47 | 2.04 | 16.36 | 3.23 | 2.94 | 2.21 | 0.26 | — | 0.56 | 0.12 | 2.20 | 6.54 |
| Full without LLM | 1.10 | 0.00 | 155.47 | 0.00 | — | — | 1.13 | 34.11 | 2.18 | 1.07 | — | 10.53 |

The forced demos reuse the first round's grouped split and baseline scores. Their Packager LLM and pytest stages overlap. CLI wall time is measured directly.

## Run references

- Full 1 used `20261205T141256Z-0dd2d1e2`.
- Full 2 used `20261205T141625Z-f2230599`.
- Full 3 used `20261205T141949Z-36cbb051`.
- Demo 1 used `20261205T142303Z-bb1007e6`.
- Demo 2 used `20261205T142341Z-f12c9293`.
- Demo 3 used `20261205T142418Z-6b9bfaa5`.
- Full without LLM used `20261205T142501Z-669553c8`.
