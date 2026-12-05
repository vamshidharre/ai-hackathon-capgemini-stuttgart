"""Observability: run directory, structured event log (log.jsonl), cost tracking, atomic artifact writes.

runs/<run_id>/
  config.json        resolved settings (secrets redacted)
  env.json           python/platform/package versions, cpu count, RAM
  log.jsonl          one JSON event per line (schema: Event below)
  profile.json       Profile
  strategy.default.json / strategy.llm.raw.json / strategy.json
  leaderboard.csv    one row per candidate (model, params, macro_f1, bal_acc, fit_s, status)
  oof_metrics.json   TrainResult.oof_metrics
  train_result.json  TrainResult
  review.json        Review
  package.json       PackageResult
  cost.json          tokens, $ and compute
  state.json         last completed stage (for `report` and post-mortems)
  summary.md         human-readable, auto-generated at the end (also on failure)
  llm/<n>_<purpose>.json  prompt + response (redacted), only if llm used
  model.joblib       final pipeline (copied into the output project)
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel

from .contracts import LLMUsage

try:                      # Unix only; Windows has no `resource` module
    import resource
except ImportError:       # pragma: no cover - exercised on Windows
    resource = None


def make_run_id(dataset_name: str, now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now()
    slug = "".join(ch if ch.isalnum() else "-" for ch in dataset_name.lower())[:24].strip("-") or "data"
    return f"{now:%Y%m%d-%H%M%S}-{slug}"


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = obj.model_dump_json(indent=2) if isinstance(obj, BaseModel) else json.dumps(obj, indent=2, default=str)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def peak_rss_mb() -> float:
    if resource is None:  # Windows: peak working set via ctypes, 0 if unavailable
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC(); c.cb = ctypes.sizeof(PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return c.PeakWorkingSetSize / 2**20
        except Exception:  # noqa: BLE001
            return 0.0
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if sys.platform != "darwin" else r / 2**20


def cpu_seconds() -> float:
    if resource is None:
        return time.process_time()
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    seed: int
    quiet: bool = False
    t0: float = field(default_factory=time.perf_counter)
    _seq: int = 0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    llm_usage: list[LLMUsage] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    current_stage: str = "init"

    @classmethod
    def create(cls, runs_dir: Path, run_id: str, seed: int, quiet: bool = False) -> "RunContext":
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        return cls(run_id=run_id, run_dir=run_dir, seed=seed, quiet=quiet)

    # ---------------------------------------------------------------- events
    def event(self, event: str, level: str = "INFO", stage: str | None = None, **data: Any) -> None:
        """Event schema (one line in log.jsonl):
        {ts, t_rel_s, seq, run_id, level, stage, event, duration_s?, status?, data{...}}
        event in {run_start, run_end, stage_start, stage_end, decision, llm_call, fallback,
                  retry, budget, metric, warning, error}
        """
        self._seq += 1
        rec: dict[str, Any] = {
            "ts": dt.datetime.now().isoformat(timespec="milliseconds"),
            "t_rel_s": round(time.perf_counter() - self.t0, 3),
            "seq": self._seq,
            "run_id": self.run_id,
            "level": level,
            "stage": stage or self.current_stage,
            "event": event,
        }
        for k in ("duration_s", "status"):
            if k in data:
                rec[k] = data.pop(k)
        rec["data"] = data
        with open(self.run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if not self.quiet and (event in {"stage_end", "fallback", "error", "warning", "decision"} or level != "INFO"):
            extra = f" {rec.get('status', '')} {rec.get('duration_s', '')}s" if event == "stage_end" else ""
            print(f"[{rec['t_rel_s']:7.1f}s] {rec['stage']:<10} {event}{extra} {_short(data)}", file=sys.stderr)

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        prev, self.current_stage = self.current_stage, name
        t = time.perf_counter()
        self.event("stage_start", stage=name, rss_mb=round(peak_rss_mb(), 1))
        try:
            yield
        except BaseException as e:
            d = round(time.perf_counter() - t, 3)
            self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + d
            self.event("stage_end", level="ERROR", stage=name, duration_s=d, status="error",
                       error_type=type(e).__name__, error=str(e)[:500],
                       traceback=traceback.format_exc(limit=5)[-2000:])
            raise
        else:
            d = round(time.perf_counter() - t, 3)
            self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + d
            self.event("stage_end", stage=name, duration_s=d, status="ok", rss_mb=round(peak_rss_mb(), 1))
            self.write("state.json", {"last_completed_stage": name, "t_rel_s": round(time.perf_counter() - self.t0, 2)})
        finally:
            self.current_stage = prev

    def decision(self, what: str, value: Any, source: str, reason: str = "", **extra: Any) -> None:
        rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "what": what, "value": value,
               "source": source, "reason": reason, **extra}
        self.decisions.append(rec)
        with open(self.run_dir / "decisions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        self.event("decision", what=what, value=value, source=source, reason=reason)

    def fallback(self, where: str, reason: str) -> None:
        self.fallbacks.append(f"{where}:{reason}")
        self.decision(where, "deterministic fallback", "fallback", reason)
        self.event("fallback", level="WARNING", where=where, reason=reason)

    def record_llm(self, usage: LLMUsage) -> None:
        self.llm_usage.append(usage)
        self.event("llm_call", **usage.model_dump())

    # ---------------------------------------------------------------- artifacts
    def write(self, name: str, obj: Any) -> Path:
        p = self.run_dir / name
        write_json_atomic(p, obj)
        return p

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def cost(self) -> dict[str, Any]:
        u = self.llm_usage
        return {
            "llm": {
                "calls": len(u),
                "calls_cached": sum(x.cached for x in u),
                "input_tokens": sum(x.input_tokens for x in u),
                "output_tokens": sum(x.output_tokens for x in u),
                "total_tokens": sum(x.input_tokens + x.output_tokens for x in u),
                "usd": round(sum(x.usd for x in u), 6),
                "per_call": [x.model_dump() for x in u],
            },
            "compute": {
                "wall_s": round(self.elapsed(), 2),
                "cpu_s": round(cpu_seconds(), 2),
                "peak_rss_mb": round(peak_rss_mb(), 1),
                "stage_seconds": {k: round(v, 2) for k, v in self.stage_seconds.items()},
            },
        }


def env_info() -> dict[str, Any]:
    import importlib.metadata as md

    pk = {}
    for name in ("numpy", "pandas", "scikit-learn", "lightgbm", "optuna", "pydantic", "jinja2", "joblib", "httpx"):
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "available_ram_mb": available_ram_mb(),
        "packages": pk,
    }


def available_ram_mb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (ValueError, OSError, AttributeError):
        return None


def _short(d: dict[str, Any], n: int = 140) -> str:
    s = json.dumps(d, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."
