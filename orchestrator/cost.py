"""Measure local wall/CPU compute, memory footprint, and LLM token/cost usage."""

from __future__ import annotations

import os
import sys
import time
import tracemalloc
from contextlib import contextmanager

from orchestrator.config import VCPU_HOUR_EUR

try:
    import psutil
except ImportError:
    psutil = None


def _available_cpus() -> int:
    fn = getattr(os, "process_cpu_count", os.cpu_count)
    return fn() or 1


def _windows_peak_working_set_bytes() -> int | None:
    """Query OS PeakWorkingSetSize via stdlib ctypes (zero runtime overhead vs tracemalloc)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_mem_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        get_mem_info.restype = wintypes.BOOL
        handle = get_current_process()
        if get_mem_info(handle, ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    except Exception:
        return None
    return None


class CostTracker:
    def __init__(self):
        self.started_wall = time.perf_counter()
        self.started_cpu = time.process_time()
        self.stages: dict[str, dict[str, float]] = {}
        self.cpu_cores: int | None = None
        self.llm = {
            agent: {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_eur": 0.0}
            for agent in ("profiler", "modeler", "evaluator", "packager")
        }
        self.llm_calls: list[dict] = []
        self.process = psutil.Process() if psutil is not None else None
        self.use_win32_mem = False
        self.trace_started = False
        if self.process is None or (
            os.name == "nt" and not hasattr(self.process.memory_info(), "peak_wset")
        ):
            self.process = None
            if _windows_peak_working_set_bytes() is not None:
                self.use_win32_mem = True
            elif not tracemalloc.is_tracing():
                tracemalloc.start()
                self.trace_started = True

    @contextmanager
    def stage(self, name: str):
        wall = time.perf_counter()
        cpu = time.process_time()
        try:
            yield
        finally:
            self.stages[name] = {
                "wall_seconds": time.perf_counter() - wall,
                "cpu_seconds": time.process_time() - cpu,
            }

    def record_llm(
        self,
        agent: str,
        *,
        model: str,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float | None,
        cost_eur: float | None,
        cost_source: str,
        outcome: str,
    ) -> None:
        usage = self.llm.setdefault(agent, {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_eur": 0.0})
        usage["calls"] += 1
        usage["tokens_in"] += tokens_in
        usage["tokens_out"] += tokens_out
        usage["cost_eur"] += cost_eur or 0.0
        self.llm_calls.append({
            "agent": agent,
            "model": model,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
            "cost_eur": cost_eur,
            "cost_source": cost_source,
            "outcome": outcome,
        })

    def snapshot(self) -> dict:
        wall = time.perf_counter() - self.started_wall
        cpu = time.process_time() - self.started_cpu
        if self.use_win32_mem:
            peak_bytes = _windows_peak_working_set_bytes() or 0
            memory_note = "Windows GetProcessMemoryInfo peak working set of the workflow process"
        elif self.process is None:
            peak_bytes = tracemalloc.get_traced_memory()[1]
            memory_note = "tracemalloc peak, Python allocations only"
        elif os.name == "nt":
            peak_bytes = self.process.memory_info().peak_wset
            memory_note = "psutil peak working set of the workflow process"
        else:
            import resource

            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_bytes = peak_rss * (1 if sys.platform == "darwin" else 1024)
            memory_note = "OS peak RSS of the workflow process"

        llm = {
            key: sum(usage[key] for usage in self.llm.values())
            for key in ("calls", "tokens_in", "tokens_out", "cost_eur")
        }
        llm["per_agent"] = {agent: usage.copy() for agent, usage in self.llm.items()}
        llm["requests"] = self.llm_calls.copy()
        cpu_hours = cpu / 3600.0
        compute = cpu_hours * VCPU_HOUR_EUR
        return {
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "stages": self.stages.copy(),
            "cpu_time_note": "Process CPU time includes its threads and excludes child processes.",
            "peak_memory_mb": peak_bytes / 1_000_000,
            "memory_note": memory_note,
            "cpu_cores": self.cpu_cores,
            "cpu_cores_note": "Worker threads configured for model fitting.",
            "logical_cpus_available": _available_cpus(),
            "llm": llm,
            "cpu_hours": cpu_hours,
            "vcpu_hour_eur": VCPU_HOUR_EUR,
            "compute_cost_eur_estimate": compute,
            "total_cost_eur_estimate": llm["cost_eur"] + compute,
            "price_note": "Estimate using an assumed cloud price per occupied vCPU-hour.",
        }

    def close(self) -> None:
        if self.trace_started:
            tracemalloc.stop()
