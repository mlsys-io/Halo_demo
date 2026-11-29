#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parity check of the optional Rust core of the epoch-DP solver against the Python solver.

Both solvers plan the same input; each case compares

* the best cost (``math.isclose``, relative tolerance 1e-9),
* the schedule, from the strictest criterion (equal per-epoch sets of (worker, node) pairs) down to the
  epoch count and the number of operators per epoch (classes below), and
* the SQL plan selected for every (node, query).

The DP has ties: equal-cost schedules that differ only in which of several interchangeable workers
hosts an operator, in how operators are grouped onto workers, or in which of several interchangeable
operators runs first. Each solver breaks such ties deterministically, but not identically, so the
(worker, node) sets can differ although the best cost agrees. Every case is therefore classified as

    identical   the per-epoch (worker, node) sets are equal
    relabeled   the same schedule up to renaming workers within a kind (GPU / CPU)
    placement   the same operator-to-epoch map, but operators are grouped onto workers differently
    reordered   the same number of epochs and of operators per epoch, but some operators sit in another
                epoch (a tie between interchangeable operators)
    different   a different number of epochs or of operators per epoch

Cases
-----
* ``synthetic-small`` / ``synthetic-large``: the two synthetic graphs (an input node, 3 DB nodes, and
  4 or 8 LLM nodes that read every DB result) with 2 or 4 GPU workers and one CPU worker.
* ``synthetic-sql-plans``: ``synthetic-small`` with three alternative SQL plans per DB query and a
  buffer-cache discount that depends on the previous queries (a ``cache_multiplier_fn`` that the Rust
  core has to call back into Python). Template runs in ``baseline`` mode carry one fallback plan per
  query, so this is the only case in which the plan selection is not trivial.
* every template in ``templates/exps`` for each M (GPU workers) and N (input queries). Templates are
  planned without a database or network: ``plan_mode="baseline"`` skips SQL profiling, and the HTTP /
  processor profiling of ``build_plan`` (which sleeps for sampled latencies) is replaced by an empty
  profile, so every HTTP operator is costed with its declared latency and both solvers receive
  identical inputs. A template with an early-exit loop is planned with ``HALO_LOOP_PLAN=expected``
  (the default) and with ``HALO_LOOP_PLAN=n``. The first sets per-operator activity weights, for which
  ``DPSolver.solve`` never calls the Rust core, so that case is reported as ``n/a`` rather than as parity.

``DPSolver.solve`` falls back to the Python solver without a message when the Rust call raises. The
script therefore counts the calls into the compiled extension and fails if a case that should use Rust
did not.

Absolute costs depend on the cost model's inputs (for instance the model configs read by
``halo/lineage.py``); only the comparison between the two solvers is meaningful.

Usage
-----
    python scripts/bench_dp_rust_parity.py                    # all cases, 3 timing repeats
    python scripts/bench_dp_rust_parity.py --only w6 --repeat 1
    python scripts/bench_dp_rust_parity.py --strict           # also require identical (worker, node) sets
    python scripts/bench_dp_rust_parity.py --json parity.json

Exit status: 0 if, in every case, the Rust core ran where expected, the best costs and the selected SQL
plans agree, and the class is not ``different`` (with ``--strict``: the class is ``identical``); 1
otherwise; 2 if the Rust core is not built (see the README).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple

from halo import GraphOptimizer, GraphTemplateParser
from halo.loops import loop_info
from halo.models import DBQuery, Edge, GraphSpec, Node, QueryPlanChoice
from halo.optimizers import dp as dp_module
from halo.optimizers.dp import DPSolver, WorkerState
from halo.profiler import GraphProfile

REL_TOL = 1e-9
ABS_TOL = 1e-9
TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates" / "exps"
MODEL_POOL = ("openai/gpt-oss-20b", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B")

Task = Tuple[int, str, str]  # (epoch, worker id, node id)


# --------------------------------------------------------------------------- running a solver


class RustTracker:
    """Counts calls into the compiled solver and keeps the exceptions ``DPSolver.solve`` would swallow."""

    def __init__(self) -> None:
        self.calls = 0
        self.errors: List[str] = []
        self._orig: Optional[Callable] = None

    def __enter__(self) -> "RustTracker":
        self._orig = dp_module._solve_rs

        def tracked(payload):
            self.calls += 1
            try:
                return self._orig(payload)
            except BaseException as exc:
                self.errors.append(repr(exc))
                raise

        dp_module._solve_rs = tracked
        return self

    def __exit__(self, *exc_info) -> None:
        dp_module._solve_rs = self._orig

    def reset(self) -> None:
        self.calls = 0
        self.errors = []


@dataclass
class Run:
    """One solve: what the solver returned and what it cost to compute."""

    cost: float
    tasks: List[Task]
    query_plans: Dict[str, str]  # "node/query" -> plan id
    kinds: Dict[str, str]  # worker id -> "gpu" | "cpu"
    solve_s: float  # DP construction + search (templates) or ``DPSolver.solve`` (synthetic)
    wall_s: float  # whole ``build_plan`` (templates) or ``DPSolver.solve`` (synthetic)
    rust_calls: int
    rust_errors: List[str]
    rust_expected: bool  # whether ``DPSolver.solve`` is allowed to use the Rust core for this input
    n_nodes: int


@contextmanager
def environ(**values: Optional[str]) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _worker_name(worker) -> str:
    return worker if isinstance(worker, str) else "+".join(str(w) for w in worker)


def _plan_ids(plans: Mapping[Tuple[str, str], object]) -> Dict[str, str]:
    return {f"{node}/{query}": getattr(choice, "plan_id", str(choice)) for (node, query), choice in plans.items()}


class PlanningOnlyOptimizer(GraphOptimizer):
    """``GraphOptimizer`` without the HTTP / processor profiling of ``build_plan``.

    ``build_plan`` invokes every HTTP operator on the sample contexts, which sleeps for a sampled
    latency and would hand each solver a different random cost table. With an empty profile an HTTP
    operator is costed with its declared latency, so planning is deterministic and needs no network.
    """

    def _profile_graph(self, graph, contexts):
        return GraphProfile()


# --------------------------------------------------------------------------- cases


@dataclass
class Case:
    name: str
    gpus: int
    queries: Optional[int]  # N; None for the synthetic graphs
    run: Callable[[bool, RustTracker], Run]  # (use_rust, tracker) -> Run


def build_synthetic_graph(n_llm: int, n_db: int, n_models: int) -> GraphSpec:
    """An input node, ``n_db`` DB nodes reading it, and ``n_llm`` LLM nodes that read every DB result."""
    nodes = {"q": Node(id="q", type="input", engine=None, inputs=(), outputs=("x",))}
    edges: List[Edge] = []
    for i in range(n_db):
        nid = f"db{i}"
        nodes[nid] = Node(
            id=nid,
            type="retrieve",
            engine="db",
            inputs=("x",),
            outputs=(f"r{i}",),
            db_queries=(DBQuery(name=f"q{i}", sql="select 1", parameters={}),),
        )
        edges.append(Edge(source="q", target=nid))
    models = MODEL_POOL[:n_models]
    for i in range(n_llm):
        nid = f"llm{i}"
        nodes[nid] = Node(
            id=nid,
            type="inference",
            engine="vllm",
            model=models[i % len(models)],
            inputs=tuple(f"r{j}" for j in range(n_db)),
            outputs=(f"a{i}",),
        )
        for j in range(n_db):
            edges.append(Edge(source=f"db{j}", target=nid))
    return GraphSpec(name="synthetic", description="", nodes=nodes, edges=edges)


def sql_plan_alternatives(n_db: int) -> Dict[Tuple[str, str], List[QueryPlanChoice]]:
    """Three plans per DB query of ``build_synthetic_graph``: a sequential scan and an index plan with a cost
    in seconds, and a bitmap plan priced from its EXPLAIN ``raw_cost``. Each reads different tables."""
    return {
        (f"db{i}", f"q{i}"): [
            QueryPlanChoice(plan_id="seq", description="", cost=3.0, footprints={f"t{i}": 100}),
            QueryPlanChoice(plan_id="idx", description="", cost=2.0 + 0.5 * i, footprints={f"t{(i + 1) % n_db}": 10}),
            QueryPlanChoice(plan_id="bmp", description="", cost=None, raw_cost=9.0e5, footprints={"shared": 5}),
        ]
        for i in range(n_db)
    }


def window_discount(window, choice: QueryPlanChoice) -> float:
    """Buffer-cache discount: half price for a plan that reads a table one of the last queries read."""
    seen = {table for signature in window for table, _ in signature.footprints}
    return 0.5 if seen & set(choice.footprints) else 1.0


def synthetic_case(
    name: str, *, n_llm: int, n_db: int, n_models: int, gpus: int, sql_plans: bool = False
) -> Case:
    graph = build_synthetic_graph(n_llm, n_db, n_models)
    extra = (
        dict(plan_choices=sql_plan_alternatives(n_db), cache_multiplier_fn=window_discount, cache_multiplier_floor=0.5)
        if sql_plans
        else dict(plan_choices={})
    )

    def run(use_rust: bool, tracker: RustTracker) -> Run:
        opt = GraphOptimizer(num_gpus=gpus, num_cpu_workers=1, plan_mode="default", scheduler_mode="dp")
        workers = opt.pool.build_workers()
        schedulable = opt._schedulable_node_ids(graph)
        solver = DPSolver(
            graph=graph,
            dependencies=opt._filtered_dependencies(graph, schedulable),
            workers=workers,
            worker_ids=tuple(sorted(workers)),
            window_size=2,
            exec_cost_fn=opt._exec_cost,
            model_init_cost_fn=opt._model_init_cost,
            llm_cache_bonus_fn=opt._llm_cache_bonus,
            node_ids=schedulable,
            epoch_penalty_fn=opt._epoch_penalty,
            cpu_load_cost_weight=opt.dp_cpu_load_cost_weight,
            cpu_cost_mode=opt.dp_cpu_cost_mode,
            gpu_cost_max_weight=opt.dp_gpu_cost_max_weight,
            gpu_cost_sum_weight=opt.dp_gpu_cost_sum_weight,
            disable_epoch_batch_cost=opt.dp_disable_epoch_batch_cost,
            disable_cpu_load_cost=opt.dp_disable_cpu_load_cost,
            node_worker_options=opt._node_worker_options(graph, workers, schedulable),
            gpu_worker_ids=tuple(sorted(w for w in workers if workers[w].kind == "gpu")),
            cpu_worker_ids=tuple(sorted(w for w in workers if workers[w].kind != "gpu")),
            debug_log=False,
            prefer_rust=use_rust,
            **extra,
        )
        init = tuple(
            WorkerState(worker_idx=i, last_model_id=-1, last_node_id=-1) for i in range(len(solver.worker_ids))
        )
        tracker.reset()
        t0 = time.perf_counter()
        cost, schedule, plans = solver.solve(init)
        elapsed = time.perf_counter() - t0
        return Run(
            cost=float(cost),
            tasks=[(int(e), _worker_name(w), str(n)) for e, w, n in schedule],
            query_plans=_plan_ids(plans),
            kinds={wid: w.kind for wid, w in workers.items()},
            solve_s=elapsed,
            wall_s=elapsed,
            rust_calls=tracker.calls,
            rust_errors=list(tracker.errors),
            rust_expected=solver.cpu_cost_mode == "default",
            n_nodes=len(schedulable),
        )

    return Case(name=name, gpus=gpus, queries=None, run=run)


def template_case(path: Path, graph: GraphSpec, gpus: int, queries: int, loop_plan: str, tag: str) -> Case:
    def run(use_rust: bool, tracker: RustTracker) -> Run:
        with environ(HALO_DP_USE_RUST="1" if use_rust else "0", HALO_LOOP_PLAN=loop_plan):
            opt = PlanningOnlyOptimizer(
                num_gpus=gpus, num_cpu_workers=2, plan_mode="baseline", scheduler_mode="dp"
            )
            tracker.reset()
            t0 = time.perf_counter()
            plan = opt.build_plan(graph, None, input_query_count=queries)
            wall = time.perf_counter() - t0
        meta = plan.metadata
        return Run(
            cost=float(meta["dp_stats"]["best_cost"]),
            tasks=[(int(t.epoch), _worker_name(t.worker_id), t.node_id) for t in plan.tasks],
            query_plans=_plan_ids(plan.selected_query_plans),
            kinds={wid: w.kind for wid, w in plan.workers.items()},
            solve_s=float(meta["planning_breakdown_s"]["scheduling"]),
            wall_s=wall,
            rust_calls=tracker.calls,
            rust_errors=list(tracker.errors),
            # DPSolver.solve skips the Rust core under per-operator activity weights (early-exit loops
            # planned with HALO_LOOP_PLAN=expected) and for cpu_cost_mode != "default".
            rust_expected=not meta.get("loop_expected_active") and meta.get("dp_cpu_cost_mode") == "default",
            n_nodes=len(plan.tasks),
        )

    return Case(name=f"{path.stem}{tag}", gpus=gpus, queries=queries, run=run)


def build_cases(args: argparse.Namespace) -> List[Case]:
    cases: List[Case] = []
    if not args.skip_synthetic:
        cases.append(synthetic_case("synthetic-small", n_llm=4, n_db=3, n_models=2, gpus=2))
        cases.append(synthetic_case("synthetic-large", n_llm=8, n_db=3, n_models=3, gpus=4))
        cases.append(synthetic_case("synthetic-sql-plans", n_llm=4, n_db=3, n_models=2, gpus=2, sql_plans=True))
    for path in sorted(Path(args.templates).glob("*.yaml")):
        graph = GraphTemplateParser(path).parse()
        has_loop = any(loop_info(node) is not None for node in graph.nodes.values())
        variants = [("expected", " [loop-plan=expected]"), ("n", " [loop-plan=n]")] if has_loop else [("expected", "")]
        for loop_plan, tag in variants:
            for gpus in args.gpus:
                for queries in args.queries:
                    cases.append(template_case(path, graph, gpus, queries, loop_plan, tag))
    if args.only:
        cases = [c for c in cases if any(s in c.name for s in args.only)]
    return cases


# --------------------------------------------------------------------------- comparison


def per_epoch(tasks: Sequence[Task], pick: Callable[[Task], object]) -> Dict[int, FrozenSet]:
    out: Dict[int, set] = {}
    for task in tasks:
        out.setdefault(task[0], set()).add(pick(task))
    return {epoch: frozenset(items) for epoch, items in out.items()}


def worker_partition(tasks: Sequence[Task], kinds: Mapping[str, str], kind: str) -> FrozenSet[FrozenSet]:
    """Operators grouped by hosting worker (labels dropped) for the workers of one kind."""
    groups: Dict[str, set] = {}
    for epoch, worker, node in tasks:
        if kinds.get(worker) == kind:
            groups.setdefault(worker, set()).add((epoch, node))
    return frozenset(frozenset(items) for items in groups.values())


def classify(a: Run, b: Run) -> str:
    """Schedule class of two runs (see the module docstring)."""
    if per_epoch(a.tasks, lambda t: (t[1], t[2])) == per_epoch(b.tasks, lambda t: (t[1], t[2])):
        return "identical"
    nodes_a, nodes_b = per_epoch(a.tasks, lambda t: t[2]), per_epoch(b.tasks, lambda t: t[2])
    if nodes_a == nodes_b:
        if all(
            worker_partition(a.tasks, a.kinds, kind) == worker_partition(b.tasks, b.kinds, kind)
            for kind in ("gpu", "cpu")
        ):
            return "relabeled"
        return "placement"
    if {e: len(n) for e, n in nodes_a.items()} == {e: len(n) for e, n in nodes_b.items()}:
        return "reordered"
    return "different"


def same_result(a: Run, b: Run) -> bool:
    return (
        math.isclose(a.cost, b.cost, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        and sorted(a.tasks) == sorted(b.tasks)
        and a.query_plans == b.query_plans
    )


@dataclass
class Result:
    case: str
    gpus: int
    queries: Optional[int]
    nodes: int
    epochs: int
    rust_used: bool
    rust_failed: bool  # the Rust core should have run and did not (or raised)
    py_cost: float
    rs_cost: float
    cost_equal: Optional[bool]
    epochs_equal: Optional[bool]  # every operator in the same epoch
    plans_equal: Optional[bool]
    schedule_class: str  # identical | relabeled | placement | reordered | different | n/a
    py_solve_s: float
    rs_solve_s: float
    py_wall_s: float
    rs_wall_s: float
    py_deterministic: bool
    rs_deterministic: bool
    rust_errors: List[str] = field(default_factory=list)

    @property
    def parity_ok(self) -> bool:
        """Default criterion: equal cost and SQL plans, no ``different`` schedule. Cases the Rust core is
        not eligible for (``n/a``) make no claim."""
        if self.rust_failed:
            return False
        if self.schedule_class == "n/a":
            return True
        return bool(self.cost_equal and self.plans_equal) and self.schedule_class != "different"

    @property
    def strict_ok(self) -> bool:
        """``--strict``: also equal per-epoch (worker, node) sets."""
        return self.parity_ok and self.schedule_class in ("identical", "n/a")


def evaluate(case: Case, repeat: int, tracker: RustTracker) -> Result:
    py_runs: List[Run] = []
    rs_runs: List[Run] = []
    for _ in range(repeat):  # interleaved so neither backend always runs first
        py_runs.append(case.run(False, tracker))
        rs_runs.append(case.run(True, tracker))
    py, rs = py_runs[0], rs_runs[0]
    rust_used = all(r.rust_calls == 1 and not r.rust_errors for r in rs_runs)
    rust_failed = rs.rust_expected and not rust_used
    compared = rs.rust_expected and rust_used  # a failed Rust call fell back to Python: nothing to compare
    return Result(
        case=case.name,
        gpus=case.gpus,
        queries=case.queries,
        nodes=py.n_nodes,
        epochs=1 + max(t[0] for t in py.tasks),
        rust_used=rust_used,
        rust_failed=rust_failed,
        py_cost=py.cost,
        rs_cost=rs.cost,
        cost_equal=math.isclose(py.cost, rs.cost, rel_tol=REL_TOL, abs_tol=ABS_TOL) if compared else None,
        epochs_equal=(per_epoch(py.tasks, lambda t: t[2]) == per_epoch(rs.tasks, lambda t: t[2])) if compared else None,
        plans_equal=(py.query_plans == rs.query_plans) if compared else None,
        schedule_class=classify(py, rs) if compared else "n/a",
        py_solve_s=statistics.median(r.solve_s for r in py_runs),
        rs_solve_s=statistics.median(r.solve_s for r in rs_runs),
        py_wall_s=statistics.median(r.wall_s for r in py_runs),
        rs_wall_s=statistics.median(r.wall_s for r in rs_runs),
        py_deterministic=all(same_result(py, r) for r in py_runs[1:]),
        rs_deterministic=all(same_result(rs, r) for r in rs_runs[1:]),
        rust_errors=sorted({e for r in rs_runs for e in r.rust_errors}),
    )


# --------------------------------------------------------------------------- reporting

HEADER = (
    f"{'case':<46}{'M':>3}{'N':>6}{'nodes':>6}{'ep':>4}  {'best cost (Python)':>19}{'best cost (Rust)':>19}"
    f"  {'cost':<5}{'schedule':<11}{'t_py [s]':>9}{'t_rs [s]':>9}{'x':>7}"
)


def yn(value: Optional[bool]) -> str:
    return "-" if value is None else ("yes" if value else "NO")


def row(r: Result) -> str:
    n = "-" if r.queries is None else str(r.queries)
    speed = f"{r.py_solve_s / r.rs_solve_s:6.1f}x" if r.rs_solve_s > 0 and r.schedule_class != "n/a" else "     -"
    rs_cost = f"{r.rs_cost:19.6f}" if r.schedule_class != "n/a" else f"{'n/a (Python)':>19}"
    label = r.schedule_class if not r.rust_failed else "RUST NOT USED"
    return (
        f"{r.case:<46}{r.gpus:>3}{n:>6}{r.nodes:>6}{r.epochs:>4}  {r.py_cost:19.6f}{rs_cost}"
        f"  {yn(r.cost_equal):<5}{label:<11}{r.py_solve_s:9.4f}{r.rs_solve_s:9.4f}{speed}"
    )


def summarize(results: Sequence[Result]) -> Tuple[str, bool, bool]:
    used = [r for r in results if r.schedule_class != "n/a" or r.rust_failed]
    skipped = [r for r in results if r.schedule_class == "n/a" and not r.rust_failed]

    def count(cls: str) -> int:
        return sum(1 for r in used if r.schedule_class == cls)

    worst = max((abs(r.py_cost - r.rs_cost) / max(abs(r.py_cost), 1e-300) for r in used), default=0.0)
    lines = [
        f"cases: {len(results)}  (Rust core compared in {len(used)}; not eligible, Python only: {len(skipped)})",
        f"Rust core ran where expected:            {len(used) - sum(1 for r in used if r.rust_failed)}/{len(used)}",
        f"best cost equal (rel. tol. {REL_TOL:g}):       {sum(1 for r in used if r.cost_equal)}/{len(used)}"
        f"   (max relative difference {worst:.2e})",
        f"selected SQL plans equal:                {sum(1 for r in used if r.plans_equal)}/{len(used)}",
        f"every operator in the same epoch:        {sum(1 for r in used if r.epochs_equal)}/{len(used)}",
        f"(worker, node) sets per epoch identical: {count('identical')}/{len(used)}",
        f"schedule classes: identical {count('identical')}, relabeled {count('relabeled')}, "
        f"placement {count('placement')}, reordered {count('reordered')}, different {count('different')}",
        f"each solver deterministic over repeats:  Python {sum(r.py_deterministic for r in results)}/{len(results)},"
        f" Rust {sum(r.rs_deterministic for r in results)}/{len(results)}",
    ]
    if used:
        lines.append(
            f"solve time, median over cases: Python {statistics.median(r.py_solve_s for r in used):.4f} s, "
            f"Rust {statistics.median(r.rs_solve_s for r in used):.4f} s; "
            f"slowest Rust case {max(r.rs_solve_s for r in used):.4f} s"
        )
    return "\n".join(lines), all(r.parity_ok for r in results), all(r.strict_ok for r in results)


def main() -> int:
    parser = argparse.ArgumentParser(description="Parity of the Rust and Python epoch-DP solvers")
    parser.add_argument("--templates", default=str(TEMPLATE_DIR), help="directory of template YAML files")
    parser.add_argument("--gpus", type=int, nargs="+", default=[3, 8], help="GPU workers M of the template cases")
    parser.add_argument("--queries", type=int, nargs="+", default=[256, 1024], help="input queries N of the template cases")
    parser.add_argument("--repeat", type=int, default=3, help="timing repeats per solver (median reported)")
    parser.add_argument("--only", nargs="+", help="run only cases whose name contains one of these strings")
    parser.add_argument("--skip-synthetic", action="store_true", help="skip the two synthetic graphs")
    parser.add_argument("--strict", action="store_true", help="also require identical per-epoch (worker, node) sets")
    parser.add_argument("--json", metavar="PATH", help="write the per-case results as JSON")
    args = parser.parse_args()

    if not dp_module._HAS_DP_RUST:
        print(
            "The Rust core is not built: `from halo.optimizers._dp_core_rs import solve` fails.\n"
            "Build it with (see README, 'Optional Rust core of the DP solver'):\n"
            "    cd halo/optimizers/dp_core_rs && maturin develop --release",
            file=sys.stderr,
        )
        return 2

    cases = build_cases(args)
    if not cases:
        print("no case matches", file=sys.stderr)
        return 1
    ext = sys.modules.get("halo.optimizers._dp_core_rs")
    print(f"python {platform.python_version()} on {platform.platform()}; extension: {getattr(ext, '__file__', '?')}")
    print(f"{len(cases)} cases, {args.repeat} timing repeat(s) per solver; t = DP construction + search "
          f"(templates) or DPSolver.solve (synthetic); x = t_py / t_rs\n")
    print(HEADER)
    print("-" * len(HEADER))

    results: List[Result] = []
    with RustTracker() as tracker:
        # warm-up: first-call costs (lazy imports, caches) belong to neither solver
        warm = next((c for c in cases if c.queries is not None), cases[0])
        warm.run(False, tracker)
        warm.run(True, tracker)
        for case in cases:
            result = evaluate(case, max(1, args.repeat), tracker)
            results.append(result)
            print(row(result), flush=True)
            for err in result.rust_errors:
                print(f"    Rust core raised: {err}", flush=True)

    print("-" * len(HEADER))
    text, parity, strict = summarize(results)
    print(text)
    print(f"\nparity (cost, SQL plans, no 'different' schedule): {'PASS' if parity else 'FAIL'};  "
          f"identical (worker, node) sets in every case: {'PASS' if strict else 'FAIL'}"
          f"{'' if args.strict else '  (enforced only with --strict)'}")
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8")
    return 0 if (parity and (strict or not args.strict)) else 1


if __name__ == "__main__":
    sys.exit(main())
