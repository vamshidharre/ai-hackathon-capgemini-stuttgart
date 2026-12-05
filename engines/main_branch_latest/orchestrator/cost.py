"""Measure local compute and accumulate usage reported by agent calls."""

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


class CostTracker:
    def __init__(self):
        self.started_wall = time.perf_counter()
        self.started_cpu = time.process_time()
        self.stages = {}
        self.cpu_cores = None
        self.llm = {
            agent: {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_eur": 0.0}
            for agent in ("profiler", "modeler", "evaluator", "packager")
        }
        self.llm_calls = []
        self.process = psutil.Process() if psutil is not None else None
        self.trace_started = False
        if self.process is None or (
            os.name == "nt" and not hasattr(self.process.memory_info(), "peak_wset")
        ):
            self.process = None
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self.trace_started = True

    @contextmanager
    def stage(self, name):
        wall = time.perf_counter()
        cpu = time.process_time()
        try:
            yield
        finally:
            self.stages[name] = {
                "wall_seconds": time.perf_counter() - wall,
                "cpu_seconds": time.process_time() - cpu,
            }

    def record_llm(self, agent, *, model, tokens_in, tokens_out, cost_usd, cost_eur, cost_source, outcome):
        usage = self.llm.setdefault(agent, {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_eur": 0.0})
        usage["calls"] += 1
        usage["tokens_in"] += tokens_in
        usage["tokens_out"] += tokens_out
        usage["cost_eur"] += cost_eur or 0
        self.llm_calls.append({
            "agent": agent, "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out,
            "cost_usd": cost_usd, "cost_eur": cost_eur, "cost_source": cost_source, "outcome": outcome,
        })

    def snapshot(self):
        wall = time.perf_counter() - self.started_wall
        cpu = time.process_time() - self.started_cpu
        if self.process is None:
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

        llm = {key: sum(usage[key] for usage in self.llm.values())
               for key in ("calls", "tokens_in", "tokens_out", "cost_eur")}
        llm["per_agent"] = {agent: usage.copy() for agent, usage in self.llm.items()}
        llm["requests"] = self.llm_calls.copy()
        cpu_hours = cpu / 3600
        compute = cpu_hours * VCPU_HOUR_EUR
        return {
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "stages": self.stages.copy(),
            "cpu_time_note": "Process CPU time includes its threads and excludes child processes.",
            "peak_memory_mb": peak_bytes / 1_000_000,
            "memory_note": memory_note,
            "cpu_cores": self.cpu_cores,
            "cpu_cores_note": "LightGBM worker threads configured for model fitting.",
            "logical_cpus_available": os.process_cpu_count(),
            "llm": llm,
            "cpu_hours": cpu_hours,
            "vcpu_hour_eur": VCPU_HOUR_EUR,
            "compute_cost_eur_estimate": compute,
            "total_cost_eur_estimate": llm["cost_eur"] + compute,
            "price_note": "Estimate using an assumed cloud price per occupied vCPU-hour.",
        }

    def close(self):
        if self.trace_started:
            tracemalloc.stop()
