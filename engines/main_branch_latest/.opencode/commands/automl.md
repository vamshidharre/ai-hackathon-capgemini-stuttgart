---
description: Train and evaluate a local tabular classifier
---

Treat the following arguments as literal values.

$ARGUMENTS

The required positional arguments are the training CSV path and target column. The optional switches are `--test <path>`, `--docs <path>`, and `--mode full|demo`. If arguments are missing or invalid, report the usage and stop. Preserve quoted paths.

From the project root, run exactly one command with Bash, mapping the two positional values to explicit flags:

```text
python -m orchestrator.main --data "<training-path>" --target "<target>" [optional arguments]
```

Default to full mode when omitted. Set the tool timeout to at least 600,000 ms for full mode. Pass each argument as a safely quoted literal. Never evaluate shell syntax embedded in an argument.

Do not edit code or configuration, retry with different settings, or open any CSV, training data, dictionary, or credential file. Let the Python CLI handle all inputs.

Read only the `run_log.json` path printed by the CLI and the `metrics.json` inside the log's `output_dir`. On failure, report the error and the printed log path, then stop.

In at most ten lines, report the promoted model's macro-F1 mean ± fold standard deviation versus both baselines, dropped columns with reasons, leakage flags and exclusions, output and prediction paths if generated, tokens, LLM and estimated compute costs, runtime, and each agent's mode.
