"""Wall-clock budget, runtime estimates and memory guard.

Cost model (fitted on the case data, 96 engineered features, num_leaves=63, 2 threads, measured 12:15):
    lgbm_fit_s ~= trees * class_trees * (A_TREE + B_ROW * rows)
    A_TREE = 4.3e-3 s, B_ROW = 1.5e-7 s/row;  class_trees = 1 (binary) else n_classes
    check: 300 trees x 16 cls x 51k rows -> 57 s/fold predicted, 40-82 s measured (mean 56 s).
Threads: num_threads=4 while another process used ~2 cores took 362.8 s vs 19.0 s with 2 threads
(OpenMP oversubscription, 19x slower). => pick_threads() uses free cores from the load average.
Constants are refreshed at runtime: the first CV fold of the first model is timed and
`Budget.calibrate()` rescales K so later allocations use the measured speed of *this* machine.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

A_TREE = 4.3e-3     # s per class-tree, fixed part
B_ROW = 1.5e-7      # s per class-tree per row
STAGE_RESERVE_S = {"package": 25.0, "verify": 30.0, "review": 15.0}  # held back for late stages
MIN_TRAIN_S = 30.0


@dataclass
class Budget:
    total_s: float
    t0: float = field(default_factory=time.perf_counter)
    k_lgbm: float = 1.0   # multiplicative calibration factor, updated after the first timed fold
    calibrated: bool = False

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def remaining(self) -> float:
        return self.total_s - self.elapsed()

    def remaining_for(self, stage: str) -> float:
        """Seconds the given stage may use, keeping reserves for all later stages."""
        order = ["train", "review", "package", "verify"]
        later = order[order.index(stage) + 1:] if stage in order else []
        reserve = sum(STAGE_RESERVE_S.get(s, 0.0) for s in later)
        reserve = min(reserve, 0.25 * self.total_s)   # reserves scale down for tiny budgets (smoke: 60 s)
        return max(0.0, self.remaining() - reserve)

    def can_afford(self, seconds: float, stage: str = "train", safety: float = 1.3) -> bool:
        return seconds * safety <= self.remaining_for(stage)

    def estimate_lgbm_fit_s(self, rows: int, trees: int, n_classes: int, threads: int) -> float:
        class_trees = 1 if n_classes == 2 else n_classes
        thread_factor = {1: 1.35, 2: 1.0}.get(threads, 0.8)   # 1t measured 25.7 s vs 19.0 s at 2t
        return self.k_lgbm * trees * class_trees * (A_TREE + B_ROW * rows) * thread_factor

    def estimate_cv_s(self, rows: int, trees: int, n_classes: int, threads: int, folds: int) -> float:
        return folds * self.estimate_lgbm_fit_s(int(rows * (folds - 1) / folds), trees, n_classes, threads)

    def calibrate(self, measured_s: float, rows: int, trees: int, n_classes: int, threads: int) -> None:
        est = self.estimate_lgbm_fit_s(rows, trees, n_classes, threads)
        if est > 0 and measured_s > 0:
            self.k_lgbm *= measured_s / est
            self.calibrated = True

    def split(self, shares: dict[str, float], stage: str = "train") -> dict[str, float]:
        avail = self.remaining_for(stage)
        tot = sum(shares.values()) or 1.0
        return {k: avail * v / tot for k, v in shares.items()}


def search_row_cap(n_rows: int, n_cols: int, avail_ram_mb: float | None, mem_fraction: float,
                   hard_cap: int = 200_000) -> int:
    """Rows used for CV/Optuna. Full data is used for the final refit if memory allows.

    """
    cap = hard_cap
    if avail_ram_mb:
        bytes_per_row = max(1, n_cols) * 38 * 25   # measured: 1.45 KB/row frame (64k x 39 -> 93 MB);
        # peak RSS of full skeleton run 2425 MB = ~25x frame (fold copies, ExtraTrees, refits, OOF)
        mem_cap = int(avail_ram_mb * mem_fraction * 2**20 / bytes_per_row)
        cap = min(cap, mem_cap)
    return max(min(n_rows, cap), min(n_rows, 5_000))


def n_folds_for(min_class_count: int, requested: int) -> int:
    """>=2 minority samples per validation fold where possible; never below 2 folds."""
    return int(max(2, min(requested, math.floor(min_class_count / 2) if min_class_count >= 4 else 2)))


def pick_threads(requested: int | None = None) -> int:
    """Free cores = cpu_count - 1-min load average (other processes), min 1, max requested/4.
    Never oversubscribe: LightGBM/OpenMP degrades ~19x when threads > free cores (measured)."""
    import os
    cpus = os.cpu_count() or 1
    try:
        busy = os.getloadavg()[0]
    except (OSError, AttributeError):
        busy = 0.0
    free = max(1, int(cpus - round(busy)))
    cap = requested if requested else min(4, cpus)
    return max(1, min(cap, free))
