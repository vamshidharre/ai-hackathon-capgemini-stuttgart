"""Fixed starting configuration for the fallback workflow."""

SEED = 0
CV_FOLDS = 5
MIN_GATE_SUPPORT = 20
DEFAULT_MODEL = "blend"
MODEL_FAMILIES = {
    "lgbm": "lightgbm", "hgb": "hist_gradient_boosting", "blend": "blend", "dt": "candidate_tree",
}
MODE_BUDGET_SECONDS = {"demo": 60, "full": 8 * 60}
VCPU_HOUR_EUR = 0.04  # Assumed cloud price per occupied vCPU-hour, in EUR.
LLM_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "anthropic/claude-haiku-5.5"
LLM_FALLBACK_MODEL = "openai/gpt-6-luna"
LLM_TEMPERATURE = 0
LLM_TIMEOUT_SECONDS = 30
LLM_USD_PER_MILLION = {LLM_MODEL: (0.10, 0.50), LLM_FALLBACK_MODEL: (0.10, 0.50)}
USD_PER_EUR = 1.0801  # ECB reference rate, 2026-12-04.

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
FORCED_DEMO_TREES = 35
RECOVERY_DEMO_TREES = 55
FORCED_DEMO_THREADS = 4
HGB_PARAMS = {
    "class_weight": "balanced", "max_iter": 300, "learning_rate": 0.1,
    "early_stopping": False, "random_state": SEED,
}
