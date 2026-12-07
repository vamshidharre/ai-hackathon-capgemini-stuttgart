"""Configuration constants and default estimator recipes for the 4-agent AutoML orchestrator."""

SEED = 0
CV_FOLDS = 5
MIN_GATE_SUPPORT = 20
DEFAULT_MODEL = "lgbm"

MODEL_FAMILIES = {
    "blend": "blend",
    "lgbm": "lightgbm",
    "hgb": "hist_gradient_boosting",
    "logreg": "logistic_regression",
    "dt": "candidate_tree",
}

MODE_BUDGET_SECONDS = {"demo": 60, "full": 8 * 60}
OPTUNA_DEFAULT_TIMEOUT = 45
VCPU_HOUR_EUR = 0.04  # Assumed cloud price per occupied vCPU-hour, in EUR.

LLM_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "anthropic/claude-haiku-5.5"
LLM_FALLBACK_MODEL = "openai/gpt-6-luna"
LLM_TEMPERATURE = 0
LLM_TIMEOUT_SECONDS = 30
LLM_USD_PER_MILLION = {
    LLM_MODEL: (0.10, 0.50),
    LLM_FALLBACK_MODEL: (0.10, 0.50),
    "mock/deterministic-agent": (0.0, 0.0),
}
USD_PER_EUR = 1.0801  # ECB reference rate.

try:
    from automl.budget import pick_threads
except ImportError:
    import os as _os

    def pick_threads(requested: int | None = None) -> int:
        cpus = _os.cpu_count() or 1
        cap = requested if requested else min(4, cpus)
        return max(1, min(cap, cpus))


DEFAULT_THREADS = pick_threads()

LIGHTGBM_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 5,
    "class_weight": "balanced",
    "n_jobs": DEFAULT_THREADS,
    "verbose": -1,
    "random_state": SEED,
}

DEMO_PARAMS = {"n_estimators": 100, "learning_rate": 0.1}
FORCED_DEMO_TREES = 35
RECOVERY_DEMO_TREES = 55
FORCED_DEMO_THREADS = 4

HGB_PARAMS = {
    "class_weight": "balanced",
    "max_iter": 300,
    "learning_rate": 0.1,
    "early_stopping": False,
    "random_state": SEED,
}

LOGREG_PARAMS = {
    "C": 1.0,
    "max_iter": 400,
    "class_weight": "balanced",
    "random_state": SEED,
}
