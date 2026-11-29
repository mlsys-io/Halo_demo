"""Plan-faithful runtime (HALO_PLAN_FAITHFUL=1): execute a plan as planned, for every scheduler alike.

Off by default (nothing in this module is consulted then). With the switch on, ``MultiProcessGraphProcessor``:
  * does no tail / blocked-GPU stealing, no GPU streaming, no automatic GPU admission, no epoch barrier, SQL pool 32;
  * gives every worker a *sequence* (``worker_sequences``) and lets it take instances only of the first operator of its
    sequence that still has undispatched instances (the others wait even when ready);
  * runs one tool task at a time per CPU worker (the instances of the task still use the backend pools).
Unchanged: instance-level dependency resolution, preloading, coalescing, asynchronous GPU send, refined SQL dependencies.

Deadlock freedom. ``worker_sequences`` builds one global total order of the operators that is a topological order of the
dependency graph (Kahn's algorithm, smallest priority key first) and every worker's sequence is its restriction. Let X be
the earliest operator of this order that is not complete. Every dependency of X precedes it, so is complete, and so is
every operator that precedes X on any of X's workers; hence X is the current operator of each of its workers and all its
instances whose inputs are done are ready and dispatchable. If X has no undispatched instance, the remaining ones are in
flight and finish. So some operator always makes progress, whatever the priority keys (RR / Random number their CPU
operators on their own counter, which only changes the keys).
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Mapping, Sequence, Tuple

from .utils import env_flag


def plan_faithful_enabled(configured: bool | None = None) -> bool:
    """The processor option if given, else ``HALO_PLAN_FAITHFUL`` (0/1, default off)."""
    if configured is not None:
        return bool(configured)
    return env_flag("HALO_PLAN_FAITHFUL", False)


def pf_strict_enabled() -> bool:
    """Strict plan-faithful mode, on whenever the plan-faithful runtime is on; ``HALO_PF_STRICT=0`` gives the
    looser plan-faithful runtime (instance-level release, model preloading). It adds:
      * operator-level precedence: the instances of an operator become dispatchable only when every instance of each of
        its dependencies is complete (no wavefront pipelining);
      * no preloading: a GPU loads the model of an operator only when that operator is its current one and has instances
        to dispatch (each GPU's first model still loads when the batch starts);
    CPU tasks keep the processor's dispatch rule (``_cpu_task_ranks``: planned epoch, lowered for the inputs of a GPU's first
    operator; tool depth; the planner cost of the LLM operator fed; plan order), as with the switch off.
    Deadlock freedom is unchanged (see the module docstring): the earliest incomplete operator of the global order has
    complete dependencies, so it is open, and it is current on every worker it is planned on."""
    return env_flag("HALO_PF_STRICT", True)


def worker_sequences(
    deps: Mapping[str, Sequence[str]],
    workers: Mapping[str, Tuple[str, ...]],
    key: Mapping[str, tuple],
    skip: frozenset = frozenset(),
) -> Tuple[Dict[str, List[str]], int]:
    """Per-worker operator sequences: the restriction of one global dependency-consistent order to each worker.

    ``deps``: node -> its dependencies; ``workers``: node -> the workers it runs on; ``key``: node -> priority key (smaller
    first; the coordinator's order: GPU (epoch, plan order), CPU the tool-task rank). Nodes in ``skip`` take part in the
    order (they carry dependencies) but are in no sequence. Returns (sequences, repairs) where ``repairs`` counts operator
    pairs of one worker that the dependency repair placed against their keys (0 when the keys are already consistent).
    """
    nodes = list(key)
    indeg = {n: 0 for n in nodes}
    children: Dict[str, List[str]] = {n: [] for n in nodes}
    for n in nodes:
        for d in deps.get(n, ()):
            if d in indeg and d != n:
                indeg[n] += 1
                children[d].append(n)
    heap = [(key[n], n) for n in nodes if indeg[n] == 0]
    heapq.heapify(heap)
    order: List[str] = []
    while heap:
        _, n = heapq.heappop(heap)
        order.append(n)
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(heap, (key[c], c))
    if len(order) != len(nodes):
        raise ValueError("plan has a dependency cycle")
    seq: Dict[str, List[str]] = {}
    for n in order:
        if n in skip:
            continue
        for w in workers.get(n, ()):
            if w is not None:
                seq.setdefault(w, []).append(n)
    repairs = 0
    for w, s in seq.items():
        by_key = sorted(s, key=lambda n: (key[n], n))
        pos = {n: i for i, n in enumerate(by_key)}
        repairs += sum(1 for i in range(len(s)) for j in range(i + 1, len(s)) if pos[s[i]] > pos[s[j]])
    return seq, repairs
