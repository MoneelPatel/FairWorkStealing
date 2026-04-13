"""Four experiments exercising the fair work-stealing simulator.

Run:  python experiments.py
Results are written to the results/ directory as CSVs.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

from simulator import SimConfig, Simulator

RESULTS_DIR = Path("results")


def ensure_results_dir():
    RESULTS_DIR.mkdir(exist_ok=True)


def _table(rows: list[list[str]], header: list[str]):
    """Pretty-print a Markdown-style table to stdout."""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    def fmt(r):
        return "| " + " | ".join(str(r[i]).ljust(widths[i]) for i in range(len(header))) + " |"
    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    print(fmt(header))
    print(sep)
    for r in rows:
        print(fmt(r))
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 1 — Load Balancing (dispatch policy comparison)
# ═══════════════════════════════════════════════════════════════════════════════

def experiment1():
    print("=" * 72)
    print("Experiment 1: Load Balancing — dispatch policy vs arrival rate")
    print("=" * 72)
    n_workers = 8
    mu = 1.0
    capacity = n_workers * mu
    lambdas = np.linspace(0.1, 0.95 * capacity, 10)
    policies = ["power_of_two", "random", "round_robin"]

    rows_csv: list[dict] = []
    table_rows: list[list[str]] = []

    for lam in lambdas:
        rho = lam / capacity
        results_by_policy: dict[str, dict] = {}
        for pol in policies:
            cfg = SimConfig(
                n_workers=n_workers,
                arrival_rate=lam,
                service_dist="exponential",
                dispatch_policy=pol,
                steal_policy="none",
                n_jobs=5000,
                seed=42,
            )
            sim = Simulator(cfg)
            res = sim.run()
            results_by_policy[pol] = res

            rows_csv.append({
                "lambda": f"{lam:.4f}",
                "rho": f"{rho:.4f}",
                "policy": pol,
                "mean_sojourn": f"{res['mean_sojourn']:.4f}",
                "queue_length_var": f"{res['queue_length_var']:.4f}",
            })

        baseline = results_by_policy["random"]["mean_sojourn"]
        pot = results_by_policy["power_of_two"]["mean_sojourn"]
        rr = results_by_policy["round_robin"]["mean_sojourn"]
        imp_pot = (baseline - pot) / baseline * 100 if baseline else 0
        imp_rr = (baseline - rr) / baseline * 100 if baseline else 0
        table_rows.append([
            f"{rho:.2f}", f"{baseline:.3f}", f"{pot:.3f}", f"{rr:.3f}",
            f"{imp_pot:+.1f}%", f"{imp_rr:+.1f}%",
        ])

    _table(table_rows, ["ρ", "Random", "Power-of-2", "Round-Robin",
                         "% Imp (Po2)", "% Imp (RR)"])

    fp = RESULTS_DIR / "exp1.csv"
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    print(f"→ saved {fp}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 2 — Work Stealing Benefit
# ═══════════════════════════════════════════════════════════════════════════════

def experiment2():
    print("=" * 72)
    print("Experiment 2: Work Stealing Benefit (Pareto service times)")
    print("=" * 72)
    n_workers = 8
    rho_target = 0.7
    lam = rho_target * n_workers  # μ=1

    configs = {
        "no_steal": SimConfig(
            n_workers=n_workers, arrival_rate=lam,
            service_dist="pareto", dispatch_policy="power_of_two",
            steal_policy="none", n_jobs=10000, seed=42,
        ),
        "cooperative": SimConfig(
            n_workers=n_workers, arrival_rate=lam,
            service_dist="pareto", dispatch_policy="power_of_two",
            steal_policy="cooperative", n_jobs=10000, seed=42,
        ),
    }

    results: dict[str, dict] = {}
    for label, cfg in configs.items():
        sim = Simulator(cfg)
        results[label] = sim.run()

    rows_csv: list[dict] = []
    for label, res in results.items():
        util_str = ",".join(f"{u:.4f}" for u in res["per_worker_utilization"])
        rows_csv.append({
            "scheme": label,
            "makespan": f"{res['makespan']:.4f}",
            "mean_sojourn": f"{res['mean_sojourn']:.4f}",
            "utilization_std": f"{res['utilization_std']:.6f}",
            "per_worker_utilization": util_str,
        })

    base = results["no_steal"]
    coop = results["cooperative"]
    table_rows = [
        ["Makespan", f"{base['makespan']:.2f}", f"{coop['makespan']:.2f}",
         f"{(base['makespan'] - coop['makespan']) / base['makespan'] * 100:+.1f}%"],
        ["Mean Sojourn", f"{base['mean_sojourn']:.3f}", f"{coop['mean_sojourn']:.3f}",
         f"{(base['mean_sojourn'] - coop['mean_sojourn']) / base['mean_sojourn'] * 100:+.1f}%"],
        ["Util StdDev", f"{base['utilization_std']:.4f}", f"{coop['utilization_std']:.4f}",
         f"{(base['utilization_std'] - coop['utilization_std']) / max(base['utilization_std'], 1e-9) * 100:+.1f}%"],
    ]
    _table(table_rows, ["Metric", "No Steal", "Cooperative", "% Improvement"])

    fp = RESULTS_DIR / "exp2.csv"
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    print(f"→ saved {fp}\n")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 3 — Fairness Under Heterogeneous Workers
# ═══════════════════════════════════════════════════════════════════════════════

def experiment3():
    print("=" * 72)
    print("Experiment 3: Fairness Under Heterogeneous Load")
    print("=" * 72)
    n_workers = 8
    slow_workers = [0, 1]
    slow_factor = 0.5

    total_capacity = (n_workers - len(slow_workers)) * 1.0 + len(slow_workers) * slow_factor
    lam = 0.7 * total_capacity

    cfg = SimConfig(
        n_workers=n_workers, arrival_rate=lam,
        service_dist="exponential", dispatch_policy="power_of_two",
        steal_policy="cooperative", slow_workers=slow_workers,
        slow_factor=slow_factor, n_jobs=50000, seed=42,
        cpu_share_snapshot_interval=5.0,
    )
    sim = Simulator(cfg)
    res = sim.run()

    # DRF ideal shares (proportional to processing speed)
    speeds = [slow_factor if i in slow_workers else 1.0 for i in range(n_workers)]
    total_speed = sum(speeds)
    drf_ideal = [s / total_speed for s in speeds]

    rows_csv: list[dict] = []
    table_rows: list[list[str]] = []
    for i in range(n_workers):
        actual = res["per_worker_utilization"][i]
        ideal = drf_ideal[i]
        kind = "slow" if i in slow_workers else "fast"
        rows_csv.append({
            "worker": i, "type": kind,
            "actual_util": f"{actual:.4f}", "drf_ideal": f"{ideal:.4f}",
            "cpu_time_share": f"{sim.cpu_time[i] / sum(sim.cpu_time):.4f}" if sum(sim.cpu_time) else "0",
        })
        table_rows.append([
            str(i), kind, f"{actual:.4f}", f"{ideal:.4f}",
        ])

    _table(table_rows, ["Worker", "Type", "Actual Util", "DRF Ideal Share"])
    print(f"  Jain's Fairness Index: {res['jains_index']:.6f}")
    print(f"  Max-Min Fairness:      {res['max_min_fairness']:.6f}\n")

    # Save cpu-share time-series for plotting
    snapshots = res.get("cpu_share_snapshots", [])
    if snapshots:
        snap_fp = RESULTS_DIR / "exp3_timeseries.csv"
        with open(snap_fp, "w", newline="") as f:
            fields = ["time"] + [f"w{i}" for i in range(n_workers)]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for snap in snapshots:
                row = {"time": f"{snap['time']:.4f}"}
                for i, s in enumerate(snap["shares"]):
                    row[f"w{i}"] = f"{s:.6f}"
                w.writerow(row)
        print(f"→ saved {snap_fp}")

    fp = RESULTS_DIR / "exp3.csv"
    with open(fp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        wr.writeheader()
        wr.writerows(rows_csv)
    print(f"→ saved {fp}\n")

    return res, drf_ideal, slow_workers


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment 4 — Adversarial / Selfish Stealing
# ═══════════════════════════════════════════════════════════════════════════════

def experiment4():
    print("=" * 72)
    print("Experiment 4: Adversarial / Selfish Stealing (Bimodal)")
    print("=" * 72)
    n_workers = 8
    rho = 0.7
    # bimodal mean = 0.5*0.5 + 0.5*2.0 = 1.25
    mean_svc = 1.25
    lam = rho * n_workers / mean_svc

    configs = {
        "cooperative": SimConfig(
            n_workers=n_workers, arrival_rate=lam,
            service_dist="bimodal", dispatch_policy="power_of_two",
            steal_policy="cooperative", n_jobs=10000, seed=42,
        ),
        "selfish": SimConfig(
            n_workers=n_workers, arrival_rate=lam,
            service_dist="bimodal", dispatch_policy="power_of_two",
            steal_policy="selfish", n_jobs=10000, seed=42,
        ),
    }

    results: dict[str, dict] = {}
    for label, cfg in configs.items():
        sim = Simulator(cfg)
        results[label] = sim.run()

    coop = results["cooperative"]
    self_ = results["selfish"]
    metrics = ["makespan", "mean_sojourn", "jains_index", "utilization_std"]
    table_rows: list[list[str]] = []
    for m in metrics:
        c, s = coop[m], self_[m]
        imp = (s - c) / max(abs(s), 1e-9) * 100
        table_rows.append([m, f"{c:.4f}", f"{s:.4f}", f"{imp:+.1f}%"])
    _table(table_rows, ["Metric", "Cooperative", "Selfish", "% Diff"])

    rows_csv = [
        {"scheme": "cooperative", **{m: f"{coop[m]:.6f}" for m in metrics}},
        {"scheme": "selfish", **{m: f"{self_[m]:.6f}" for m in metrics}},
    ]
    fp = RESULTS_DIR / "exp4.csv"
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scheme"] + metrics)
        w.writeheader()
        w.writerows(rows_csv)
    print(f"→ saved {fp}\n")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ensure_results_dir()

    experiment1()
    exp2_results = experiment2()
    exp3_data = experiment3()
    exp4_results = experiment4()

    print("All experiments complete.  Run `python plot.py` to generate figures.")

    # Return data for optional programmatic use / plotting
    return {
        "exp2": exp2_results,
        "exp3": exp3_data,
        "exp4": exp4_results,
    }


if __name__ == "__main__":
    main()
