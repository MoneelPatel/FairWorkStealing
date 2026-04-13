"""Fairness and performance metric calculations."""

from __future__ import annotations
import numpy as np
from typing import Any


def jains_fairness_index(values: list[float] | np.ndarray) -> float:
    """(Σx)² / (n · Σx²).  Returns 1.0 when all values are equal."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0 or np.sum(v ** 2) == 0:
        return 1.0
    return float(np.sum(v) ** 2 / (n * np.sum(v ** 2)))


def max_min_fairness(values: list[float] | np.ndarray) -> float:
    """min(x)/max(x).  1.0 = perfectly fair."""
    v = np.asarray(values, dtype=float)
    mx = np.max(v)
    if mx == 0:
        return 1.0
    return float(np.min(v) / mx)


def compute_utilization(
    cpu_times: list[float], total_elapsed: float
) -> np.ndarray:
    """Per-worker utilization fractions."""
    if total_elapsed == 0:
        return np.zeros(len(cpu_times))
    return np.asarray(cpu_times) / total_elapsed


def summarize_results(
    completed_jobs: list[Any],
    worker_stats: dict,
    total_time: float,
) -> dict:
    """Aggregate result dict consumed by experiments and plotting."""
    sojourn = np.array([j.sojourn_time for j in completed_jobs])
    wait = np.array([j.wait_time for j in completed_jobs])

    cpu_times = worker_stats["cpu_times"]
    util = compute_utilization(cpu_times, total_time)
    queue_snapshots = np.array(worker_stats["queue_snapshots"])  # shape (T, n_workers)

    per_worker_mean_q = queue_snapshots.mean(axis=0) if queue_snapshots.size else np.zeros(len(cpu_times))
    per_worker_var_q = queue_snapshots.var(axis=0) if queue_snapshots.size else np.zeros(len(cpu_times))

    return {
        "mean_sojourn": float(np.mean(sojourn)),
        "std_sojourn": float(np.std(sojourn)),
        "mean_wait": float(np.mean(wait)),
        "queue_length_mean": float(np.mean(per_worker_mean_q)),
        "queue_length_var": float(np.mean(per_worker_var_q)),
        "per_worker_utilization": util.tolist(),
        "utilization_std": float(np.std(util)),
        "jains_index": jains_fairness_index(util),
        "max_min_fairness": max_min_fairness(util),
        "makespan": total_time,
        "jobs_completed_per_worker": worker_stats["jobs_completed"],
        "cpu_share_snapshots": worker_stats.get("cpu_share_snapshots", []),
    }
