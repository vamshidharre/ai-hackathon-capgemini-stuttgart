from pathlib import Path

import pytest

from automl.config import load_settings


def test_precedence_cli_over_env_over_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("AUTOML_BUDGET_S=111\nAUTOML_SEED=7\nAUTOML_N_JOBS=3\n# comment\nAUTOML_LLM_PROVIDER='openrouter'\nOPENROUTER_API_KEY=sk-test\n")
    monkeypatch.setenv("AUTOML_SEED", "8")
    s = load_settings({"n_jobs": 1}, env)
    assert (s.budget_s, s.seed, s.n_jobs) == (111, 8, 1)
    assert s.llm_api_key == "sk-test" and s.redacted()["llm_api_key"] == "***"


def test_secret_not_allowed_on_cli(tmp_path):
    with pytest.raises(ValueError):
        load_settings({"llm_api_key": "x"}, tmp_path / "none.env")


def test_defaults(tmp_path, monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith("AUTOML_"):
            monkeypatch.delenv(k)
    s = load_settings({}, tmp_path / "none.env")
    assert s.budget_s == 600 and s.seed == 42 and s.llm_provider == "none"
