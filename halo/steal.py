"""Tail work stealing for the multiprocess processor (``HALO_TAIL_STEAL=1``), pure helpers.

The coordinator (``MultiProcessGraphProcessor._execute_plan``) keeps, per GPU worker, at most
``HALO_GPU_WINDOW`` micro-batches queued or running; further ready instances stay in its ready
queues. A GPU worker W whose plan has no LLM work left may then *steal*: it loads the model of an
LLM operator N planned on another GPU and takes ready micro-batches of N. This module holds the
cost comparison and the service-time estimator; it does no I/O and touches no processor state.

Cost comparison (all times in seconds, per operator N):

* ``t``  per-instance service time of N on one GPU: measured (busy wall-clock per completed
  instance of N in this run), else the planner's cost estimate scaled by the measured/planned
  ratio of the operators completed so far.
* ``R = U * t`` the movable work of N: ``U`` = ready undispatched + not-yet-ready, not-done
  instances. In-flight (queued or running) instances are committed to their GPU and are kept as
  per-GPU backlogs ``b_g`` (``b_g = max(0, inflight_g * t - elapsed busy time)``).
* ``finish(backlogs, R)``: the time at which the serving GPUs (k of them) finish N when the
  movable work is spread over them as evenly as the backlogs allow (water filling:
  the smallest T with ``sum_g max(0, T - b_g) >= R``).
* ``T0 = finish(b, R)`` without a new GPU; ``T1 = finish(b + [0], R)`` with W serving N at once
  (no load). ``gain = T0 - T1``. W steals N only if ``gain > margin * L`` where ``L`` is the load
  cost (0 if W already holds N's model). Among the candidates N the one with the largest
  ``gain - margin * L`` wins.

For the balanced case (b = 0): ``gain = R / (k (k + 1))``; the exact break-even of loading is
``gain > L / (k + 1)``, so ``gain > L`` is conservative by a factor k + 1 (a declined steal costs
at most the gain forgone; an accepted one costs a model load on a GPU that would idle anyway).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

from .utils import env_flag


def tail_steal_enabled(configured: Optional[bool] = None) -> bool:
    """Switch: the processor option if given, else ``HALO_TAIL_STEAL`` (0/1, default off)."""
    if configured is not None:
        return bool(configured)
    return env_flag("HALO_TAIL_STEAL", False)


def steal_blocked_enabled() -> bool:
    """Switch: a GPU whose planned operators are all blocked on upstream work may steal while it waits
    (``HALO_STEAL_BLOCKED`` 0/1, default off; only read when tail stealing is on)."""
    return env_flag("HALO_STEAL_BLOCKED", False)


def _env_int(name: str, default: int, lo: int = 1) -> int:
    try:
        return max(lo, int(os.getenv(name) or default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


def gpu_window(configured: Optional[int] = None) -> int:
    """Micro-batches queued or running per GPU worker (``HALO_GPU_WINDOW``, default 2), counted in
    instances (window x max_batch_size) so that a nearly finished streaming batch frees its share."""
    if configured is not None:
        return max(1, int(configured))
    return _env_int("HALO_GPU_WINDOW", 2)


def stealer_window() -> int:
    """Micro-batches queued or running on a GPU that serves an operator by stealing
    (``HALO_STEAL_WINDOW``, default 1): a thief takes one batch at a time, so that the other GPUs that
    go idle a moment later find ready batches left to take over too."""
    return _env_int("HALO_STEAL_WINDOW", 1)


def running_phase_factor() -> float:
    """Scale on the elapsed time of a still-running batch when it is the only evidence of an operator's
    service time (``HALO_STEAL_PHASE``, default 2): an idle GPU shows up at a random point of the running
    batch, so the batch lasts about twice what it has run so far (the elapsed time alone is a lower bound)."""
    return max(1.0, _env_float("HALO_STEAL_PHASE", 2.0))


def steal_margin() -> float:
    """Multiplier on the load cost in the steal test (``HALO_STEAL_MARGIN``, default 1)."""
    return max(0.0, _env_float("HALO_STEAL_MARGIN", 1.0))


def min_shrunk_batch() -> int:
    """Smallest micro-batch the tail rebalancing creates (``HALO_STEAL_MIN_BATCH``, default 8)."""
    return _env_int("HALO_STEAL_MIN_BATCH", 8)


def finish_time(backlogs: Sequence[float], work: float) -> float:
    """Smallest T with ``sum(max(0, T - b) for b in backlogs) >= work`` (water filling)."""
    if work <= 0:
        return max(backlogs, default=0.0)
    bs = sorted(max(0.0, b) for b in backlogs)
    if not bs:
        return float("inf")
    # Fill the lowest backlogs first: after raising the first i GPUs to level T,
    # capacity = i*T - sum(bs[:i]); T lies below bs[i] when it is enough.
    acc = 0.0
    for i, b in enumerate(bs, start=1):
        acc += b
        level = (work + acc) / i
        if i == len(bs) or level <= bs[i]:
            return max(level, b)
    return float("inf")  # unreachable


def completion_time(backlogs: Sequence[float], work: float, committed: float = 0.0) -> float:
    """When the operator finishes: ``work`` seconds of not yet dispatched instances are spread over the serving GPUs
    (``finish_time``), but it cannot finish before the instances already dispatched to a GPU, which stay there:
    ``committed`` is the latest finish of those (0 if none)."""
    return max(committed, finish_time(backlogs, work))


def committed_floor(backlogs: Sequence[float], holds_inflight: Sequence[bool]) -> float:
    """Lower bound on the completion of an operator's already dispatched instances. ``backlogs[g]`` is GPU g's whole
    queued-or-running work (seconds); ``holds_inflight[g]`` says whether g holds in-flight instances of the operator.
    A GPU drains its queue in order and the engine batches what it holds, so those instances finish no earlier than
    the work queued ahead of them; the position of an instance in the queue is not recorded, so the bound is the whole
    backlog of every GPU holding some (a larger floor only lowers the steal gain, never raises it). 0 if none."""
    return max((b for b, held in zip(backlogs, holds_inflight) if held), default=0.0)


def steal_gain(backlogs: Sequence[float], work: float, committed: float = 0.0) -> float:
    """T0 - T1: the reduction of the operator's completion time when a GPU with no backlog joins ``backlogs``.

    ``committed`` is a lower bound on when the operator's already-dispatched instances finish: the coordinator passes
    ``committed_floor``, the whole backlog of every GPU that holds in-flight instances of the operator (work queued
    ahead of them counts, since the coordinator does not track queue positions). A thief takes only undispatched
    instances, so it cannot bring the completion time below ``committed``."""
    return completion_time(backlogs, work, committed) - completion_time(list(backlogs) + [0.0], work, committed)


class ServiceEstimator:
    """Per-operator service time and per-model load time, measured in this run.

    ``note_results`` is fed the busy wall-clock time attributed to each result message (see the
    coordinator); ``note_load`` the measured model load time (config sent -> loaded ack).
    """

    def __init__(self) -> None:
        self.busy_s: Dict[str, float] = {}
        self.done: Dict[str, int] = {}
        self.planned_cost_done = 0.0  # planner cost of the instances completed (for the scale)
        self.measured_done = 0.0
        self.loads: Dict[str, List[float]] = {}  # steady-state loads (not a worker's first)
        self.first_loads: Dict[str, List[float]] = {}  # a worker's first load also covers its start-up

    def note_results(self, node_id: str, count: int, busy_s: float, planned_per_inst: Optional[float]) -> None:
        if count <= 0:
            return
        self.busy_s[node_id] = self.busy_s.get(node_id, 0.0) + max(0.0, busy_s)
        self.done[node_id] = self.done.get(node_id, 0) + count
        if planned_per_inst and planned_per_inst > 0:
            self.planned_cost_done += planned_per_inst * count
            self.measured_done += max(0.0, busy_s)

    def note_load(self, model: str, seconds: float, first: bool = False) -> None:
        if model and seconds >= 0:
            (self.first_loads if first else self.loads).setdefault(model, []).append(seconds)

    def measured_per_instance(self, node_id: str) -> Optional[float]:
        n = self.done.get(node_id, 0)
        if n <= 0 or self.busy_s.get(node_id, 0.0) <= 0:
            return None
        return self.busy_s[node_id] / n

    def cost_scale(self) -> float:
        """Measured / planned busy time over the operators completed so far (1 if none)."""
        if self.planned_cost_done <= 0 or self.measured_done <= 0:
            return 1.0
        return min(10.0, max(0.1, self.measured_done / self.planned_cost_done))

    def per_instance(self, node_id: str, planned_per_inst: Optional[float]) -> Optional[float]:
        """Measured service time; else the planner's estimate times :meth:`cost_scale`; else None."""
        measured = self.measured_per_instance(node_id)
        if measured is not None:
            return measured
        if planned_per_inst and planned_per_inst > 0:
            return planned_per_inst * self.cost_scale()
        return None

    def load_time(self, model: str) -> Optional[float]:
        """Measured load time of ``model`` in this run (mean of steady-state loads), else None."""
        vals = self.loads.get(model)
        return sum(vals) / len(vals) if vals else None

    def first_load_time(self, model: str) -> Optional[float]:
        """Mean of the loads that were a worker's first (they include its start-up: an upper bound)."""
        vals = self.first_loads.get(model)
        return sum(vals) / len(vals) if vals else None
