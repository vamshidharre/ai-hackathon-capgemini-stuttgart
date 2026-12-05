"""Second engine for the demo UI: the pipeline from the `main` branch, copied unchanged to engines/main_branch/.

It runs as its own process with engines/main_branch as working directory, so its packages (`orchestrator`,
its own `automl_runtime`) never mix with ours. Results are normalised into one small dict so both engines can be
compared side by side on the same data.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# newest unchanged copy of `main` first (engines/main_branch_latest), the first copy as fallback
MAIN_DIR = next((d for d in (REPO / "engines" / "main_branch_latest", REPO / "engines" / "main_branch")
                 if (d / "orchestrator" / "main.py").is_file()), REPO / "engines" / "main_branch")
RECORDS = REPO / "runs" / ".engines"
OUT_ROOT = REPO / "output"


def available() -> bool:
    return (MAIN_DIR / "orchestrator" / "main.py").is_file()


def _dotenv(path: Path) -> dict:
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.split("#")[0].strip().strip('"').strip("'")
    return out


def openrouter_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY") or _dotenv(REPO / ".env").get("OPENROUTER_API_KEY") or \
        _dotenv(MAIN_DIR / ".env").get("OPENROUTER_API_KEY") or None


class MainRun:
    """Starts `python -m orchestrator.main ...` and collects its console output in a background thread."""

    def __init__(self, train: Path, target: str | None, test: Path | None, use_llm: bool, n_jobs: int,
                 mode: str = "full", source: str | None = None, fraction: float = 1.0):
        self.id = "main-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = OUT_ROOT / self.id
        key = openrouter_key() if use_llm else None
        self.cmd = [sys.executable, "-m", "orchestrator.main", "--data", str(Path(train).resolve()), "--mode", mode,
                    "--out", str(self.out)]
        if target:
            self.cmd += ["--target", target]
        if test:
            self.cmd += ["--test", str(Path(test).resolve())]
        if not key:
            self.cmd += ["--no-llm"]
        self.record = {"id": self.id, "engine": "main", "train": str(Path(train).resolve()),
                       "source": source or str(Path(train).resolve()), "fraction": fraction,
                       "test": str(Path(test).resolve()) if test else None, "target": target, "mode": mode,
                       "llm": "openrouter" if key else "off", "out": str(self.out), "run_log": None,
                       "started": datetime.now().isoformat(timespec="seconds"), "n_jobs": n_jobs}
        RECORDS.mkdir(parents=True, exist_ok=True)
        self._save()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": str(n_jobs)}
        if key:
            env["OPENROUTER_API_KEY"] = key
        self.lines: list[str] = []
        self.proc = subprocess.Popen(self.cmd, cwd=MAIN_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", env=env, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            self.lines.append(line)
            if line.startswith("Run log: "):
                p = Path(line.removeprefix("Run log: ").strip())
                self.record["run_log"] = str(p if p.is_absolute() else MAIN_DIR / p)
                self._save()

    def _save(self) -> None:
        (RECORDS / f"{self.id}.json").write_text(json.dumps(self.record, indent=1), encoding="utf-8")

    def done(self) -> bool:
        return self.proc.poll() is not None

    def finish(self) -> dict:
        self.proc.wait()
        self.record["exit_code"] = self.proc.returncode
        self._save()
        return self.record

    def display_cmd(self) -> str:
        return f"cd engines/{MAIN_DIR.name} && python " + " ".join(self.cmd[1:]).replace(str(REPO) + os.sep, "")


def records() -> list[dict]:
    out = []
    for p in sorted(RECORDS.glob("main-*.json"), reverse=True):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    return out


def load(record: dict) -> dict | None:
    """Normalised view of a finished main-branch run (None while unfinished or failed without a log)."""
    rl = record.get("run_log")
    if not rl or not Path(rl).is_file():
        return None
    log = json.loads(Path(rl).read_text(encoding="utf-8"))
    m = log.get("metrics") or {}
    models = m.get("models", {})
    cand = m.get("candidate")
    get = lambda name, key="macro_f1": (models.get(name, {}).get(key) or {}).get("mean")  # noqa: E731
    std = (models.get(cand, {}).get("macro_f1") or {}).get("std")
    cost = log.get("cost", {})
    llm = cost.get("llm", {})
    pred = Path(record["out"]) / "predictions.csv"
    return {
        "engine": "main branch (orchestrator)", "run": record["id"], "status": log.get("status"),
        "model": {"blend": "mean(LightGBM-400, HistGB-300)", "lightgbm": "LightGBM-400",
                  "hist_gradient_boosting": "HistGB-300"}.get(cand, cand),
        "cv_scheme": "StratifiedGroupKFold(5, groups=row_hash)" if record.get("mode") == "full" else "1 grouped fold (demo)",
        "macro_f1": get(cand), "macro_f1_std": std, "balanced_accuracy": get(cand, "balanced_accuracy"),
        "dtree": get("decision_tree"), "dummy": get("dummy"),
        "runtime_s": log.get("wall_seconds"), "llm_calls": llm.get("calls", 0),
        "llm_tokens": (llm.get("tokens_in", 0) or 0) + (llm.get("tokens_out", 0) or 0),
        "llm_eur": llm.get("cost_eur", 0.0), "agents": log.get("agent_summary", {}),
        "dropped": (log.get("feature_summary") or {}).get("dropped_columns", {}),
        "rounds": log.get("evaluation_rounds", []), "predictions": str(pred) if pred.is_file() else None,
        "models_table": {k: {mk: (v.get(mk) or {}).get("mean") for mk in ("macro_f1", "balanced_accuracy")}
                         for k, v in models.items()},
        "error": log.get("error"),
    }
