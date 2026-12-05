"""Fixed starting configuration for the fallback workflow."""

SEED = 0
CV_FOLDS = 5
MIN_GATE_SUPPORT = 20
MODE_BUDGET_SECONDS = {"demo": 60, "full": 8 * 60}
VCPU_HOUR_EUR = 0.04  # Assumed cloud price per occupied vCPU-hour, in EUR.

LIGHTGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 5,
    "class_weight": "balanced",
    "n_jobs": -1,
    "verbose": -1,
    "random_state": SEED,
}

DEMO_PARAMS = {"n_estimators": 150, "learning_rate": 0.1}
