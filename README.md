# Fair Work Stealing — Discrete-Event Simulation

A Python discrete-event simulation studying **fair work-stealing schedulers** under varying load, heterogeneity, and adversarial conditions. The simulator uses a manual min-heap event queue (`heapq`) with no dependency on SimPy or any pre-built scheduler library.

## Quick Start

```bash
pip install numpy matplotlib
python experiments.py   # runs all four experiments, writes CSVs to results/
python plot.py          # generates PNG figures from the CSVs
```

Requires **Python 3.11+**. No other dependencies.

## Project Structure

| File | Purpose |
|---|---|
| `simulator.py` | Core DES engine — `SimConfig`, `Job`, `Event`, `Simulator` |
| `policies.py` | Pluggable dispatch (Power-of-Two, Random, Round-Robin) and steal (Cooperative, Selfish) policies |
| `metrics.py` | Jain's fairness index, max-min fairness, utilization, summary aggregation |
| `experiments.py` | Four reproducible experiments with CSV output |
| `plot.py` | Matplotlib figures saved as PNGs in `results/` |

## Experiments

### Experiment 1 — Load Balancing

Compares three dispatch policies (Power-of-Two-Choices, Random, Round-Robin) across a sweep of arrival rates from light load (ρ ≈ 0.01) to near-capacity (ρ ≈ 0.95). No work stealing is enabled, isolating the effect of the dispatch decision. **Key metrics:** mean sojourn time and cross-worker queue length variance. Expect Power-of-Two to dominate at high load, confirming the O(log log N) queue-length bound.

### Experiment 2 — Work Stealing Benefit

Fixes Pareto-distributed service times (high variance) at ρ = 0.7 and compares no-steal vs cooperative work stealing, both using Power-of-Two dispatch. **Key metrics:** per-worker utilization CDF, makespan, and mean sojourn time. Work stealing should significantly reduce makespan and smooth utilization, consistent with the Blumofe-Leiserson bound T₁/P + O(T∞).

### Experiment 3 — Fairness Under Heterogeneous Workers

Introduces two slow workers (50% processing speed) among eight, running cooperative stealing with Power-of-Two dispatch over 50,000 jobs. Tracks CPU share per worker over time and compares to the **Dominant Resource Fairness (DRF)** ideal allocation where each worker's share is proportional to its speed. **Key metric:** Jain's fairness index and convergence of CPU shares to the DRF target.

### Experiment 4 — Adversarial / Selfish Stealing

Uses bimodal service times and compares cooperative stealing (FIFO from victim's bottom) against selfish stealing (steal the longest job). **Key metrics:** makespan, mean sojourn time, Jain's index, utilization standard deviation. Selfish stealing may improve the thief's throughput but degrade global fairness — quantifying the **price of anarchy** under non-cooperative strategies.

## Theoretical Connections

- **Power-of-Two-Choices:** Mitzenmacher (1996) showed that sampling two random queues and joining the shorter one reduces expected maximum queue length from Θ(log N / log log N) under random assignment to Θ(log log N) — an exponential improvement with minimal added overhead.

- **Blumofe-Leiserson Work Stealing:** The classic randomized work-stealing scheduler achieves expected makespan T₁/P + O(T∞) where T₁ is total work and T∞ is the critical-path length. Our cooperative stealing policy mirrors this by having idle workers randomly probe victims and steal from the bottom (oldest job).

- **Dominant Resource Fairness (DRF):** Ghodsi et al. (2011) proposed DRF for multi-resource allocation. In our heterogeneous-worker experiment, the "resource" is CPU speed; DRF dictates shares proportional to worker capacity. We measure convergence to this ideal.

- **Price of Anarchy / Nash Equilibrium:** When workers steal selfishly (cherry-picking the longest jobs), individual workers may benefit but the global schedule degrades. The ratio of selfish-equilibrium makespan to cooperative-optimal makespan quantifies the price of anarchy, connecting to results in algorithmic game theory on load-balancing games (Czumaj & Vöcking, 2007).

## Design Notes

- All randomness is seeded from `SimConfig.seed` (default 42) for reproducibility.
- The `results/` directory is created automatically if missing.
- Workers maintain a `deque`: own jobs are pulled LIFO from the right; cooperative stealing takes FIFO from the left; selfish stealing scans and removes the longest job.
- Utilization snapshots are taken every 1.0 time unit; CPU-share snapshots every 5.0 time units (configurable).
