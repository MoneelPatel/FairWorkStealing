"""Pluggable dispatch and steal policies for the work-stealing simulator."""

from __future__ import annotations
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.random import Generator


# ── Dispatch policies ────────────────────────────────────────────────────────

def dispatch_power_of_two(
    queues: list[deque], rng: "Generator"
) -> int:
    """Sample two random workers, assign to the one with the shorter queue."""
    n = len(queues)
    a, b = rng.integers(0, n, size=2)
    return int(a) if len(queues[a]) <= len(queues[b]) else int(b)


def dispatch_random(queues: list[deque], rng: "Generator") -> int:
    return int(rng.integers(0, len(queues)))


def dispatch_round_robin(
    queues: list[deque], counter: int
) -> int:
    return counter % len(queues)


# ── Steal policies ───────────────────────────────────────────────────────────

def steal_cooperative(victim_deque: deque):
    """FIFO steal from the bottom (left) of the victim's deque."""
    if victim_deque:
        return victim_deque.popleft()
    return None


def steal_selfish(victim_deque: deque):
    """Scan the victim's deque and steal the job with the longest service_time."""
    if not victim_deque:
        return None
    worst_idx = max(range(len(victim_deque)), key=lambda i: victim_deque[i].service_time)
    job = victim_deque[worst_idx]
    del victim_deque[worst_idx]
    return job
