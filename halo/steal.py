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
from typing import Callable, Dict, List, Mapping, Optional, Sequence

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


def keeps_serving(stolen_model: str, own_ready_models: Sequence[str]) -> bool:
    """A thief whose own planned work became ready goes home. If every ready operator of its own uses the model of the
    operator it stole, it needs no reload: it stays a server of the stolen operator (it holds the model), so that the
    operator's remaining instances go to it and not to an owner that may have switched to another model meanwhile."""
    return bool(own_ready_models) and all(m == stolen_model for m in own_ready_models)


def returned_may_take(held_model: str | None, own_model: str, candidate_model: str) -> bool:
    """A worker that went home once (a thief that returned) does not leave its model again, so the round trip away and
    back is never repeated. An operator of the model it holds as its own is no trip: it needs no load and no return, so
    the worker may still take it (its instances would otherwise wait for an owner that has switched to another model)."""
    return bool(own_model) and held_model == own_model and candidate_model == own_model


def load_blocks(pending_load: bool, held_model: str | None, desired_model: str | None) -> bool:
    """A worker with a model load not yet acknowledged is not idle: it is sent no work of another model (a second
    ``__CONFIG__`` queues behind the first, which cannot be withdrawn, so the first load would be thrown away unused).
    Work of the model it is loading goes to it as usual."""
    return pending_load and held_model != desired_model


def join_allowed(joiner_load: float, owner_ready: Sequence[float]) -> bool:
    """Join rule for an operator the steal test declines. An idle GPU with no planned LLM work left joins an operator N
    that nothing has been dispatched of yet if it can hold N's model no later than N's current GPUs: ``joiner_load`` is the
    seconds it needs to load the model, ``owner_ready[g]`` the seconds until GPU g (a planned or earlier joined server of N)
    can serve N (its committed backlog plus its own load). No estimate of N's service time enters: the joiner brings no new
    delay, since the operator cannot start before its slowest server is ready anyway, and the instances are shared out at
    dispatch. The backlogs count only dispatched work, so they underestimate the owners' wait (the conservative direction)."""
    return bool(owner_ready) and joiner_load <= max(owner_ready)


def terminal_join(deps: Mapping[str, Sequence[str]], is_llm: Callable[[str], bool],
                  gpus: Mapping[str, Sequence[str]]) -> Optional[str]:
    """The *terminal join* of a plan, or None: the unique LLM operator that no LLM operator follows, if it merges at least two
    independent upstream LLM branches, each pinned to its own GPU. ``deps`` maps every operator to the operators it depends on
    (tools included), ``gpus`` an LLM operator to its planned GPUs. The branches are independent when no operator lies on two of
    them. Every GPU but the sink's own has then finished its planned work before the sink can start, and the sink is the whole tail
    of the batch (the W7/W7s prefix-reuse templates; the plans of W1-W6 have no such operator)."""
    llm = [n for n in deps if is_llm(n)]
    memo: Dict[str, frozenset] = {}

    def parents(n: str) -> frozenset:  # the nearest LLM operators upstream of n (through tools)
        if n in memo:
            return memo[n]
        memo[n] = frozenset()  # (cycle guard)
        out: set = set()
        for d in deps.get(n, ()):
            if d not in deps:
                continue
            if is_llm(d):
                out.add(d)
            else:
                out |= parents(d)
        memo[n] = frozenset(out)
        return memo[n]

    par = {n: parents(n) for n in llm}
    inner = set().union(*par.values()) if par else set()
    sinks = [n for n in llm if n not in inner]
    if len(sinks) != 1:
        return None
    sink = sinks[0]
    heads = sorted(par[sink])
    if len(heads) < 2:
        return None
    homes = []
    for h in heads:
        g = list(gpus.get(h, ()))
        if len(g) != 1:
            return None
        homes.append(g[0])
    if len(set(homes)) != len(homes):
        return None

    def ancestors(n: str) -> set:
        seen, stack = {n}, [n]
        while stack:
            for q in par.get(stack.pop(), ()):
                if q not in seen:
                    seen.add(q)
                    stack.append(q)
        return seen

    branches = [ancestors(h) for h in heads]
    for i in range(len(branches)):
        for j in range(i + 1, len(branches)):
            if branches[i] & branches[j]:
                return None
    return sink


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


def fed_finish_time(backlogs: Sequence[float], work: float, ready_work: float, inflow: float) -> float:
    """Like ``finish_time(backlogs + [0], work)`` for a new GPU that can only be *fed* what has been released: by time
    T it can have been given ``ready_work`` seconds of ready work plus ``inflow`` seconds of work per second of arrivals
    (instances that become ready as the operator's upstream completes), so its capacity by T is
    ``min(T, ready_work + inflow * T)``. Smallest T with ``sum(max(0, T - b)) + capacity(T) >= work``."""
    if work <= 0 or inflow >= 1.0 or ready_work >= work:
        return finish_time(list(backlogs) + [0.0], work)
    hi = finish_time(backlogs, work)  # without the new GPU: an upper bound
    if hi == float("inf"):
        hi = work + ready_work + 1.0

    def have(T: float) -> float:
        return sum(max(0.0, T - b) for b in backlogs) + min(T, ready_work + inflow * T)

    lo = 0.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if have(mid) >= work:
            hi = mid
        else:
            lo = mid
    return hi


def steal_gain(backlogs: Sequence[float], work: float, committed: float = 0.0,
               feed: Optional[tuple] = None) -> float:
    """T0 - T1: the reduction of the operator's completion time when a GPU with no backlog joins ``backlogs``.

    ``committed`` is a lower bound on when the operator's already-dispatched instances finish: the coordinator passes
    ``committed_floor``, the whole backlog of every GPU that holds in-flight instances of the operator (work queued
    ahead of them counts, since the coordinator does not track queue positions). A thief takes only undispatched
    instances, so it cannot bring the completion time below ``committed``.

    ``feed = (ready_work, inflow)`` (see ``fed_finish_time``) limits the new GPU to the work released to it: ready
    instances plus the arrivals the upstream operators allow. None (or an inflow of 1 or more, or all work ready)
    means it can take any share at once."""
    t0 = completion_time(backlogs, work, committed)
    if feed is None:
        return t0 - completion_time(list(backlogs) + [0.0], work, committed)
    return t0 - max(committed, fed_finish_time(backlogs, work, feed[0], feed[1]))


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
        self.seen_streamed: set = set()  # (worker, node) pairs whose first result message was already seen
        self.streamed: set = set()  # nodes measured on a streaming worker

    # A streaming engine holds many instances at once, so its first result message of an operator arrives
    # after about one request latency, not after one instance's share of the throughput. That message
    # (busy time = the wait since the work started) is excluded from the measurement; the instances
    # completed after it measure the completion rate. The rate counts once ``MIN_RATE_SAMPLES``
    # instances are behind it, before that the planner's estimate stands in.
    MIN_RATE_SAMPLES = 8

    def note_results(self, node_id: str, count: int, busy_s: float, planned_per_inst: Optional[float],
                     worker: Optional[str] = None) -> None:
        """``worker`` is given for a streaming GPU worker (results arrive one request at a time); a
        blocking worker reports whole micro-batches, busy/count is a throughput from the start."""
        if count <= 0:
            return
        if worker is not None:
            self.streamed.add(node_id)
            if (worker, node_id) not in self.seen_streamed:
                self.seen_streamed.add((worker, node_id))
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
        if node_id in self.streamed and n < self.MIN_RATE_SAMPLES:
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
