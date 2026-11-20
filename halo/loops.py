"""Early-exit semantics of bounded loops (see ``GraphTemplateParser._unroll_loops``).

The parser unrolls a loop into ``max_iterations`` copies of its body and tags every copy
(and every CPU operator split out of it) with ``node.raw["loop"] = {"id", "iter", "max",
"expected_active"}``; the copy of the exit node in iteration ``i`` also carries
``"exit": {"output", "equals" | "regex"}``.

Semantics (identical to a per-instance ``while`` loop with a bound):
    after the exit node of iteration i finishes for an instance and its output satisfies the
    exit predicate, every operator of iterations i+1..K-1 is *skipped for that instance*:
    nothing is dispatched (no LLM call, no tool call). Operators after the loop read
    the context of the instance, which holds the outputs of the last executed iteration
    (iteration copies write the same context keys), so no value needs to be copied.

The processors consult a :class:`LoopPlan`; a graph without loops yields ``None`` and the
processors take no extra step.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .models import GraphSpec, Node

LOOP_KEY = "loop"


def loop_info(node: Node) -> Optional[Mapping[str, Any]]:
    raw = node.raw if isinstance(node.raw, Mapping) else {}
    info = raw.get(LOOP_KEY)
    return info if isinstance(info, Mapping) else None


def exit_holds(spec: Mapping[str, Any], context: Mapping[str, Any]) -> bool:
    """Whether the exit predicate holds on ``context`` (false if the output is absent).

    ``equals``: the stripped text of the output equals the (stripped) constant.
    ``regex``: ``re.search`` of the pattern in the text (use ``(?i)`` / anchors inline).
    """
    value = context.get(spec["output"])
    if value is None:
        return False
    text = value if isinstance(value, str) else str(value)
    if "equals" in spec:
        return text.strip() == str(spec["equals"]).strip()
    return re.search(str(spec["regex"]), text) is not None


@dataclass(frozen=True)
class LoopPlan:
    # exit node id -> (loop id, iteration, predicate)
    exits: Dict[str, Tuple[str, int, Mapping[str, Any]]]
    # (loop id, iteration) -> ids of every operator of that iteration (incl. split-out CPU operators)
    iter_nodes: Dict[Tuple[str, int], Tuple[str, ...]]
    # (loop id, iteration) -> ids of every operator of a *later* iteration
    later_nodes: Dict[Tuple[str, int], Tuple[str, ...]]
    # node id -> (loop id, iteration)
    node_iter: Dict[str, Tuple[str, int]]


def build_loop_plan(graph: GraphSpec, node_ids: Iterable[str] | None = None) -> Optional[LoopPlan]:
    """The loop structure over ``node_ids`` (default: all graph nodes); None if no node is in a loop."""
    ids = set(graph.nodes) if node_ids is None else set(node_ids)
    exits: Dict[str, Tuple[str, int, Mapping[str, Any]]] = {}
    by_iter: Dict[Tuple[str, int], List[str]] = {}
    node_iter: Dict[str, Tuple[str, int]] = {}
    for nid, node in graph.nodes.items():
        if nid not in ids:
            continue
        info = loop_info(node)
        if info is None:
            continue
        key = (str(info["id"]), int(info["iter"]))
        by_iter.setdefault(key, []).append(nid)
        node_iter[nid] = key
        if info.get("exit"):
            exits[nid] = (key[0], key[1], info["exit"])
    if not by_iter:
        return None
    later: Dict[Tuple[str, int], Tuple[str, ...]] = {}
    for (lid, it) in by_iter:
        later[(lid, it)] = tuple(
            n for (l2, i2), members in sorted(by_iter.items()) if l2 == lid and i2 > it for n in members
        )
    return LoopPlan(
        exits=exits,
        iter_nodes={k: tuple(v) for k, v in by_iter.items()},
        later_nodes=later,
        node_iter=node_iter,
    )


def continue_to_active(continue_rates: Iterable[float], rounds: int) -> List[float]:
    """Fraction of a batch active in each round: s_1 = 1, s_{k+1} = s_k * p_k.

    ``continue_rates[k-1]`` = P(an instance that ran round k does not exit after it); a short
    list is padded with its last value (a scalar applies to every round).
    """
    rates = [float(p) for p in continue_rates]
    if any(not (0.0 <= p <= 1.0) for p in rates):
        raise ValueError(f"continue rates must lie in [0, 1]: {rates}")
    active, s = [], 1.0
    for k in range(rounds):
        active.append(s)
        if rates:
            s *= rates[min(k, len(rates) - 1)]
    return active


def activity_fractions(graph: GraphSpec, override: Iterable[float] | None = None) -> Dict[str, float]:
    """Expected fraction of the batch executing each loop operator (only those below 1.0 are listed).

    From the template prior stored by the parser (``expected_active``), or, when ``override``
    (continue rates, applied to every loop) is given, recomputed from it. Operators outside
    loops, and loops without a prior, are not listed (cost N).
    """
    override = None if override is None else list(override)
    out: Dict[str, float] = {}
    for nid, node in graph.nodes.items():
        info = loop_info(node)
        if info is None:
            continue
        if override is not None:
            frac = continue_to_active(override, int(info["max"]))[int(info["iter"])]
        else:
            value = info.get("expected_active")
            frac = 1.0 if value is None else float(value)
        if frac < 1.0:
            out[nid] = frac
    return out
