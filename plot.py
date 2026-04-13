"""Generate all figures from experiment CSV results.

Run:  python plot.py           (after python experiments.py)
Outputs PNG files in the results/ directory.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
FIG_KW = dict(figsize=(10, 6), dpi=150)


def _save(fig, name: str):
    fp = RESULTS / name
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    print(f"→ saved {fp}")


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 1 plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_exp1():
    fp = RESULTS / "exp1.csv"
    if not fp.exists():
        print(f"  {fp} not found, skipping.")
        return

    rows = list(csv.DictReader(open(fp)))
    policies = ["power_of_two", "random", "round_robin"]
    labels = {"power_of_two": "Power-of-Two", "random": "Random",
              "round_robin": "Round-Robin"}
    colors = {"power_of_two": "#2196F3", "random": "#FF9800",
              "round_robin": "#4CAF50"}

    data: dict[str, dict] = {p: {"rho": [], "sojourn": [], "qvar": []} for p in policies}
    for r in rows:
        p = r["policy"]
        data[p]["rho"].append(float(r["rho"]))
        data[p]["sojourn"].append(float(r["mean_sojourn"]))
        data[p]["qvar"].append(float(r["queue_length_var"]))

    # Sojourn time vs load
    fig, ax = plt.subplots(**FIG_KW)
    for p in policies:
        ax.plot(data[p]["rho"], data[p]["sojourn"], "o-",
                label=labels[p], color=colors[p], linewidth=2, markersize=5)
    ax.set_xlabel("System Load ρ", fontsize=12)
    ax.set_ylabel("Mean Sojourn Time", fontsize=12)
    ax.set_title("Experiment 1 — Mean Sojourn Time vs System Load", fontsize=14)
    ax.set_yscale("log")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    _save(fig, "exp1_sojourn_vs_load.png")

    # Queue length variance vs load
    fig, ax = plt.subplots(**FIG_KW)
    for p in policies:
        ax.plot(data[p]["rho"], data[p]["qvar"], "s-",
                label=labels[p], color=colors[p], linewidth=2, markersize=5)
    ax.set_xlabel("System Load ρ", fontsize=12)
    ax.set_ylabel("Queue Length Variance", fontsize=12)
    ax.set_title("Experiment 1 — Queue Length Variance vs System Load", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    _save(fig, "exp1_queue_variance_vs_load.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 2 plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_exp2():
    fp = RESULTS / "exp2.csv"
    if not fp.exists():
        print(f"  {fp} not found, skipping.")
        return

    rows = list(csv.DictReader(open(fp)))
    schemes: dict[str, dict] = {}
    for r in rows:
        utils = [float(x) for x in r["per_worker_utilization"].split(",")]
        schemes[r["scheme"]] = {
            "makespan": float(r["makespan"]),
            "mean_sojourn": float(r["mean_sojourn"]),
            "utils": utils,
        }

    # CDF of per-worker utilization
    fig, ax = plt.subplots(**FIG_KW)
    for label, style, color in [("no_steal", "--", "#E53935"),
                                 ("cooperative", "-", "#1E88E5")]:
        u = np.sort(schemes[label]["utils"])
        cdf = np.arange(1, len(u) + 1) / len(u)
        ax.step(u, cdf, style, label=label.replace("_", " ").title(),
                color=color, linewidth=2, where="post")
    ax.set_xlabel("Per-Worker Utilization", fontsize=12)
    ax.set_ylabel("CDF", fontsize=12)
    ax.set_title("Experiment 2 — CDF of Worker Utilization", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    _save(fig, "exp2_utilization_cdf.png")

    # Makespan bar chart
    fig, ax = plt.subplots(**FIG_KW)
    names = ["No Steal", "Cooperative"]
    vals = [schemes["no_steal"]["makespan"], schemes["cooperative"]["makespan"]]
    bars = ax.bar(names, vals, color=["#E53935", "#1E88E5"], width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{v:.1f}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Makespan (time units)", fontsize=12)
    ax.set_title("Experiment 2 — Makespan Comparison", fontsize=14)
    ax.grid(True, alpha=0.3, axis="y")
    _save(fig, "exp2_makespan_bar.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 3 plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_exp3():
    # Time-series of CPU share
    ts_fp = RESULTS / "exp3_timeseries.csv"
    csv_fp = RESULTS / "exp3.csv"

    n_workers = 8
    slow_workers = [0, 1]
    slow_factor = 0.5
    speeds = [slow_factor if i in slow_workers else 1.0 for i in range(n_workers)]
    total_speed = sum(speeds)
    drf_ideal = [s / total_speed for s in speeds]

    if ts_fp.exists():
        rows = list(csv.DictReader(open(ts_fp)))
        times = [float(r["time"]) for r in rows]
        shares = {i: [float(r[f"w{i}"]) for r in rows] for i in range(n_workers)}

        fig, ax = plt.subplots(**FIG_KW)
        for i in range(n_workers):
            color = "#E53935" if i in slow_workers else "#1E88E5"
            ls = "--" if i in slow_workers else "-"
            lbl = f"Worker {i} ({'slow' if i in slow_workers else 'fast'})"
            ax.plot(times, shares[i], ls, color=color, alpha=0.7, linewidth=1.2,
                    label=lbl if i <= 1 or i == 2 else None)

        # DRF ideal lines
        ax.axhline(drf_ideal[0], color="#E53935", linestyle=":", linewidth=2,
                    label=f"DRF ideal (slow) = {drf_ideal[0]:.3f}")
        ax.axhline(drf_ideal[2], color="#1E88E5", linestyle=":", linewidth=2,
                    label=f"DRF ideal (fast) = {drf_ideal[2]:.3f}")

        ax.set_xlabel("Simulation Time", fontsize=12)
        ax.set_ylabel("CPU Share", fontsize=12)
        ax.set_title("Experiment 3 — CPU Share Over Time (Heterogeneous Workers)", fontsize=14)
        ax.legend(fontsize=9, loc="best")
        ax.grid(True, alpha=0.3)
        _save(fig, "exp3_cpu_share_timeseries.png")
    else:
        print(f"  {ts_fp} not found, skipping timeseries plot.")

    if csv_fp.exists():
        rows = list(csv.DictReader(open(csv_fp)))
        workers = [int(r["worker"]) for r in rows]
        actual_util = [float(r["actual_util"]) for r in rows]
        ideal = [float(r["drf_ideal"]) for r in rows]
        types = [r["type"] for r in rows]

        fig, ax = plt.subplots(**FIG_KW)
        x = np.arange(len(workers))
        width = 0.35
        colors_actual = ["#E53935" if t == "slow" else "#1E88E5" for t in types]

        ax.bar(x - width / 2, actual_util, width, color=colors_actual,
               label="Actual Utilization", alpha=0.85)
        ax.bar(x + width / 2, ideal, width, color="#9E9E9E",
               label="DRF Ideal Share", alpha=0.7)

        ax.set_xticks(x)
        ax.set_xticklabels([f"W{w}\n({'slow' if t == 'slow' else 'fast'})"
                            for w, t in zip(workers, types)], fontsize=10)
        ax.set_ylabel("Utilization / Share", fontsize=12)
        ax.set_title("Experiment 3 — Per-Worker Fairness vs DRF Ideal", fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")
        _save(fig, "exp3_fairness_bar.png")
    else:
        print(f"  {csv_fp} not found, skipping fairness bar plot.")


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 4 plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_exp4():
    fp = RESULTS / "exp4.csv"
    if not fp.exists():
        print(f"  {fp} not found, skipping.")
        return

    rows = list(csv.DictReader(open(fp)))
    metrics_names = ["makespan", "mean_sojourn", "jains_index", "utilization_std"]
    display = {
        "makespan": "Makespan",
        "mean_sojourn": "Mean Sojourn",
        "jains_index": "Jain's Index",
        "utilization_std": "Util StdDev",
    }

    vals: dict[str, dict[str, float]] = {}
    for r in rows:
        vals[r["scheme"]] = {m: float(r[m]) for m in metrics_names}

    # Normalize each metric to cooperative = 1.0 for grouped comparison
    coop_vals = vals["cooperative"]
    selfish_vals = vals["selfish"]
    coop_norm = [1.0] * len(metrics_names)
    selfish_norm = [
        selfish_vals[m] / coop_vals[m] if coop_vals[m] != 0 else 0
        for m in metrics_names
    ]

    fig, ax = plt.subplots(**FIG_KW)
    x = np.arange(len(metrics_names))
    width = 0.3
    ax.bar(x - width / 2, coop_norm, width, label="Cooperative",
           color="#1E88E5", alpha=0.85)
    ax.bar(x + width / 2, selfish_norm, width, label="Selfish",
           color="#FF9800", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([display[m] for m in metrics_names], fontsize=11)
    ax.set_ylabel("Normalized Value (Cooperative = 1.0)", fontsize=12)
    ax.set_title("Experiment 4 — Cooperative vs Selfish Stealing", fontsize=14)
    ax.legend(fontsize=11)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    # Annotate raw values
    for i, m in enumerate(metrics_names):
        ax.text(i - width / 2, coop_norm[i] + 0.02, f"{coop_vals[m]:.2f}",
                ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, selfish_norm[i] + 0.02, f"{selfish_vals[m]:.2f}",
                ha="center", va="bottom", fontsize=8)

    _save(fig, "exp4_comparison_bar.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    RESULTS.mkdir(exist_ok=True)
    print("Generating plots...\n")
    plot_exp1()
    plot_exp2()
    plot_exp3()
    plot_exp4()
    print("\nDone.")


if __name__ == "__main__":
    main()
