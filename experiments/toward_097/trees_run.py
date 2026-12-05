"""Run the real pipeline offline with only the blend's LightGBM tree count changed.

Usage (from the repo root): python trees_run.py <n_estimators> <out_dir>
"""
import sys
sys.path.insert(0, ".")
import orchestrator.config as config

trees, out = int(sys.argv[1]), sys.argv[2]
config.LIGHTGBM_PARAMS["n_estimators"] = trees  # same dict object cross_validate uses
from orchestrator.main import main

sys.argv = ["orchestrator.main", "--data", "data/train.csv", "--target", "contact", "--test", "data/test_features.csv",
            "--docs", "docs/data_dictionary.md", "--mode", "full", "--no-llm", "--out", out]
print(f"LightGBM n_estimators = {config.LIGHTGBM_PARAMS['n_estimators']}", flush=True)
main()
