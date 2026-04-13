"""Discrete-event simulator for fair work-stealing scheduling.

Uses a manual min-heap (heapq) event queue — no simpy or other DES libraries.
"""

from __future__ import annotations

import heapq
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

from policies import (
    dispatch_power_of_two,
    dispatch_random,
    dispatch_round_robin,
    steal_cooperative,
    steal_selfish,
)


# ── Configuration ────────────────────────────────────────────────────────────

@dataclass
class SimConfig:
    n_workers: int = 8
    arrival_rate: float = 4.0
    service_dist: str = "exponential"       # "exponential" | "pareto" | "bimodal"
    dispatch_policy: str = "power_of_two"   # "power_of_two" | "random" | "round_robin"
    steal_policy: str = "cooperative"       # "cooperative" | "selfish" | "none"
    slow_workers: list[int] = field(default_factory=list)
    slow_factor: float = 0.5
    n_jobs: int = 5000
    max_time: float = 1e9
    seed: int = 42
    steal_check_interval: float = 0.01
    snapshot_interval: float = 1.0
    cpu_share_snapshot_interval: float = 5.0


# ── Data objects ─────────────────────────────────────────────────────────────

@dataclass
class Job:
    job_id: int
    arrival_time: float
    service_time: float
    start_time: Optional[float] = None
    finish_time: Optional[float] = None
    assigned_worker: Optional[int] = None

    @property
    def sojourn_time(self) -> float:
        return (self.finish_time or 0.0) - self.arrival_time

    @property
    def wait_time(self) -> float:
        return (self.start_time or 0.0) - self.arrival_time


class EventType(Enum):
    ARRIVAL = auto()
    COMPLETION = auto()
    STEAL_CHECK = auto()
    SNAPSHOT = auto()
    CPU_SHARE_SNAPSHOT = auto()


@dataclass(order=True)
class Event:
    time: float
    type: EventType = field(compare=False)
    worker_id: Optional[int] = field(default=None, compare=False)
    job: Optional[Job] = field(default=None, compare=False)


# ── Simulator ────────────────────────────────────────────────────────────────

class Simulator:
    def __init__(self, config: SimConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        random.seed(config.seed)

        self.queues: list[deque[Job]] = [deque() for _ in range(config.n_workers)]
        self.busy: list[Optional[Job]] = [None] * config.n_workers
        self.event_queue: list[Event] = []

        self.cpu_time: list[float] = [0.0] * config.n_workers
        self.jobs_completed: list[int] = [0] * config.n_workers

        self.completed_jobs: list[Job] = []
        self.queue_snapshots: list[list[int]] = []
        self.cpu_share_snapshots: list[dict] = []

        self.now: float = 0.0
        self.job_counter: int = 0
        self.rr_counter: int = 0
        self.jobs_generated: int = 0

        self._dispatch_fn = {
            "power_of_two": self._dispatch_pot,
            "random": self._dispatch_rand,
            "round_robin": self._dispatch_rr,
        }[config.dispatch_policy]

        self._steal_fn = {
            "cooperative": steal_cooperative,
            "selfish": steal_selfish,
            "none": lambda _: None,
        }[config.steal_policy]

    # ── Service time generation ──────────────────────────────────────────

    def _gen_service_time(self) -> float:
        d = self.cfg.service_dist
        if d == "exponential":
            return float(self.rng.exponential(1.0))
        if d == "pareto":
            # Pareto with mean 1: shape α=2, scale = (α-1)/α = 0.5 → mean=1
            return float(self.rng.pareto(2.0) + 1) * 0.5
        if d == "bimodal":
            if self.rng.random() < 0.5:
                return float(self.rng.exponential(0.5))
            return float(self.rng.exponential(2.0))
        raise ValueError(f"Unknown service_dist: {d}")

    def _effective_rate(self, worker_id: int) -> float:
        if worker_id in self.cfg.slow_workers:
            return self.cfg.slow_factor
        return 1.0

    # ── Dispatch wrappers ────────────────────────────────────────────────

    def _dispatch_pot(self) -> int:
        return dispatch_power_of_two(self.queues, self.rng)

    def _dispatch_rand(self) -> int:
        return dispatch_random(self.queues, self.rng)

    def _dispatch_rr(self) -> int:
        idx = dispatch_round_robin(self.queues, self.rr_counter)
        self.rr_counter += 1
        return idx

    # ── Event helpers ────────────────────────────────────────────────────

    def _push(self, event: Event):
        heapq.heappush(self.event_queue, event)

    def _schedule_arrival(self):
        if self.jobs_generated >= self.cfg.n_jobs:
            return
        inter = float(self.rng.exponential(1.0 / self.cfg.arrival_rate))
        t = self.now + inter
        svc = self._gen_service_time()
        job = Job(job_id=self.jobs_generated, arrival_time=t, service_time=svc)
        self.jobs_generated += 1
        self._push(Event(time=t, type=EventType.ARRIVAL, job=job))

    def _start_job(self, worker_id: int, job: Job):
        """Begin processing *job* on *worker_id*."""
        job.start_time = self.now
        job.assigned_worker = worker_id
        rate = self._effective_rate(worker_id)
        duration = job.service_time / rate
        job.finish_time = self.now + duration
        self.busy[worker_id] = job
        self._push(Event(time=job.finish_time, type=EventType.COMPLETION,
                         worker_id=worker_id, job=job))

    def _try_start_next(self, worker_id: int):
        """If the worker has queued jobs, pop from the top (LIFO) and start."""
        if self.busy[worker_id] is not None:
            return
        if self.queues[worker_id]:
            job = self.queues[worker_id].pop()  # LIFO
            self._start_job(worker_id, job)
        elif self.cfg.steal_policy != "none":
            self._push(Event(time=self.now, type=EventType.STEAL_CHECK,
                             worker_id=worker_id))

    # ── Steal logic ─────────────────────────────────────────────────────

    def _attempt_steal(self, thief_id: int) -> bool:
        candidates = list(range(self.cfg.n_workers))
        self.rng.shuffle(candidates)
        for victim_id in candidates:
            if victim_id == thief_id:
                continue
            if not self.queues[victim_id]:
                continue
            stolen = self._steal_fn(self.queues[victim_id])
            if stolen is not None:
                self._start_job(thief_id, stolen)
                return True
        return False

    # ── Main loop ────────────────────────────────────────────────────────

    def run(self) -> dict:
        self._schedule_arrival()

        self._push(Event(time=self.cfg.snapshot_interval, type=EventType.SNAPSHOT))
        self._push(Event(time=self.cfg.cpu_share_snapshot_interval,
                         type=EventType.CPU_SHARE_SNAPSHOT))

        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            if event.time > self.cfg.max_time:
                break
            self.now = event.time

            if event.type == EventType.ARRIVAL:
                self._handle_arrival(event)
            elif event.type == EventType.COMPLETION:
                self._handle_completion(event)
            elif event.type == EventType.STEAL_CHECK:
                self._handle_steal_check(event)
            elif event.type == EventType.SNAPSHOT:
                self._handle_snapshot()
            elif event.type == EventType.CPU_SHARE_SNAPSHOT:
                self._handle_cpu_share_snapshot()

            if len(self.completed_jobs) >= self.cfg.n_jobs:
                break

        return self._build_results()

    # ── Event handlers ───────────────────────────────────────────────────

    def _handle_arrival(self, event: Event):
        job = event.job
        w = self._dispatch_fn()
        job.assigned_worker = w
        if self.busy[w] is None:
            self._start_job(w, job)
        else:
            self.queues[w].append(job)  # LIFO top = right end
        self._schedule_arrival()

    def _handle_completion(self, event: Event):
        w = event.worker_id
        job = event.job
        if self.busy[w] is not job:
            return  # stale event
        rate = self._effective_rate(w)
        self.cpu_time[w] += job.service_time / rate
        self.jobs_completed[w] += 1
        self.completed_jobs.append(job)
        self.busy[w] = None
        self._try_start_next(w)

    def _handle_steal_check(self, event: Event):
        w = event.worker_id
        if self.busy[w] is not None:
            return
        if self.queues[w]:
            self._try_start_next(w)
            return
        if not self._attempt_steal(w):
            self._push(Event(
                time=self.now + self.cfg.steal_check_interval,
                type=EventType.STEAL_CHECK,
                worker_id=w,
            ))

    def _handle_snapshot(self):
        self.queue_snapshots.append(
            [len(q) + (1 if self.busy[i] else 0) for i, q in enumerate(self.queues)]
        )
        self._push(Event(time=self.now + self.cfg.snapshot_interval,
                         type=EventType.SNAPSHOT))

    def _handle_cpu_share_snapshot(self):
        total = sum(self.cpu_time) or 1.0
        shares = [c / total for c in self.cpu_time]
        self.cpu_share_snapshots.append({"time": self.now, "shares": shares})
        self._push(Event(time=self.now + self.cfg.cpu_share_snapshot_interval,
                         type=EventType.CPU_SHARE_SNAPSHOT))

    # ── Results ──────────────────────────────────────────────────────────

    def _build_results(self) -> dict:
        from metrics import summarize_results

        worker_stats = {
            "cpu_times": self.cpu_time,
            "jobs_completed": self.jobs_completed,
            "queue_snapshots": self.queue_snapshots,
            "cpu_share_snapshots": self.cpu_share_snapshots,
        }
        return summarize_results(self.completed_jobs, worker_stats, self.now)
