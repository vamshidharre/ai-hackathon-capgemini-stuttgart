"""Settings with precedence: CLI flag > process env (AUTOML_*) > .env file > defaults.

No python-dotenv dependency: a 15-line parser handles KEY=VALUE, comments and quotes.
Secrets (API keys) are accepted ONLY from env/.env, never from CLI flags (shell history).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ENV_PREFIX = "AUTOML_"
SECRET_FIELDS = {"llm_api_key"}


@dataclass
class Settings:
    # inputs
    train: Path | None = None
    test: Path | None = None
    target: str | None = None            # None -> auto-detect
    id_col: str | None = None            # None -> auto-detect (unique-ratio == 1, name hints)
    # outputs
    out_dir: Path = Path("output")
    runs_dir: Path = Path("runs")
    run_id: str | None = None            # None -> generated
    # compute
    budget_s: int = 600                  # total wall-clock budget for `run`
    seed: int = 42
    n_jobs: int = 2                      # threads for LightGBM / sklearn
    cv_folds: int = 5
    max_search_rows: int = 200_000       # stratified subsample cap for CV/Optuna
    mem_fraction: float = 0.6            # use at most this share of available RAM
    # llm
    llm_provider: str = "none"           # none | openrouter | openai | anthropic | opencode
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""                # secret, env only
    llm_max_calls: int = 3
    llm_max_tokens: int = 12_000         # hard cap per run (in+out)
    llm_timeout_s: float = 30.0
    llm_cache: bool = True               # cache by prompt hash in runs/.cache/llm
    llm_effort: str = "low"              # anthropic output_config.effort
    # behaviour
    skip_tests: bool = False             # skip pytest on generated project
    refine: bool = True                  # allow 1 reviewer-driven refine loop
    log_level: str = "INFO"
    quiet: bool = False

    def redacted(self) -> dict[str, Any]:
        d = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}
        for k in SECRET_FIELDS:
            if d.get(k):
                d[k] = "***"
        return d


def parse_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        out[key] = val
    return out


# Provider-native key names are honoured too (OPENROUTER_API_KEY etc.)
_KEY_ALIASES = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "opencode": "OPENCODE_API_KEY",
}


def _coerce(name: str, raw: str) -> Any:
    f = {f.name: f for f in fields(Settings)}[name]
    t = str(f.type)
    if "bool" in t:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if "int" in t and "Path" not in t:
        return int(raw)
    if "float" in t:
        return float(raw)
    if "Path" in t:
        return Path(raw)
    return raw


def load_settings(cli: dict[str, Any] | None = None, dotenv_path: Path = Path(".env")) -> Settings:
    """Merge layers. `cli` contains only flags the user actually passed (None values ignored)."""
    s = Settings()
    names = {f.name for f in fields(Settings)}
    layers: list[dict[str, str]] = [parse_dotenv(dotenv_path), dict(os.environ)]
    for layer in layers:  # later layer wins
        for name in names:
            raw = layer.get(ENV_PREFIX + name.upper())
            if raw is not None and raw != "":
                setattr(s, name, _coerce(name, raw))
        # short names from .env.example (LLM_PROVIDER / LLM_MODEL / LLM_BASE_URL / LLM_API_KEY) also work
        for short in ("provider", "model", "base_url", "api_key", "effort"):
            raw = layer.get("LLM_" + short.upper())
            if raw and not layer.get(ENV_PREFIX + "LLM_" + short.upper()):
                setattr(s, "llm_" + short, raw)
        if not s.llm_api_key and s.llm_provider in _KEY_ALIASES:
            alias = layer.get(_KEY_ALIASES[s.llm_provider])
            if alias:
                s.llm_api_key = alias
    for name, val in (cli or {}).items():
        if name in SECRET_FIELDS:
            raise ValueError(f"{name} must be provided via environment/.env, not CLI")
        if name in names and val is not None:
            setattr(s, name, val)
    if s.llm_provider != "none" and not s.llm_api_key:
        # not an error: run proceeds with deterministic policy; orchestrator logs fallback
        pass
    return s
