from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
import os
import time
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from ..models import GraphSpec, Node, QueryPlanChoice, Worker, is_llm_engine, llm_model_key
from ..utils import http_cost
from .dp_config import DPSolverConfig
from .dp_payload import RustPayload
from .topo_utils import topological_order

try:
    from ._dp_core_rs import solve as _solve_rs  # type: ignore
    _HAS_DP_RUST = True
except Exception:
    _solve_rs = None
    _HAS_DP_RUST = False


def _read_bool_env_for_progress() -> bool:
    raw = os.getenv("HALO_DP_PROGRESS", "1")
    return raw.strip().lower() not in ("", "0", "false", "no")


def _read_int_env_or(default: int, name: str) -> int:
    raw = os.getenv(name)
    if raw is None:
        return int(default)
    raw = raw.strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


def _no_discount(_window, _choice) -> float:
    return 1.0


def plan_base_cost(choice: QueryPlanChoice, raw_cost_scale: float) -> float:
    """The one SQL base-cost conversion: EXPLAIN ``raw_cost`` x scale, floored at 0.05 s; else the choice's
    ``cost``; else 1.0. Used by the DP search, its lower bound and the Rust payload."""
    if choice.raw_cost is not None:
        return max(0.05, raw_cost_scale * float(choice.raw_cost))
    if choice.cost is not None:
        return float(choice.cost)
    return 1.0


# Signature of a single DB query, used for the cache multiplier
@dataclass(frozen=True, slots=True)
class QuerySignature:
    node_id: str
    query_name: str
    plan_id: str
    footprints: Tuple[Tuple[str, int], ...] = tuple()


# Local worker state:
#   - GPU worker: tracks last_model / last_node
#   - CPU worker: used only for state deduplication
@dataclass(frozen=True, slots=True)
class WorkerState:
    worker_idx: int
    last_model_id: int
    last_node_id: int


class DPSolver:
    """DP scheduler: optimizes GPU-side batches and worker mapping; CPU nodes are filled in from the GPU plan.

    Each epoch:
      1. GPU side: pick a batch of ready LLM nodes (a feasible subgraph), enumerate GPU worker mappings,
         and compute the LLM cost (exec_cost * llm_cache_bonus + model_init).
      2. CPU side: from the GPU plan, add the CPU nodes this epoch needs and can run (no cost, no capacity limit).
      3. cpu load cost = the cumulative cost of the selected GPU nodes' DB queries
         (EXPLAIN raw_cost/cost scaled by _raw_cost_scale * cache_multiplier),
         plus the HTTP sleep cost of CPU nodes.
      4. Total cost per epoch = global_epoch_penalty + gpu_cost
         + cpu_load_weight(epoch) * cpu_load_cost (cpu_load_cost already reflects ordering).
      5. The deeper the topological depth of the selected GPU subgraph, the larger the extra depth penalty.
    """

    def __init__(
        self,
        *,
        graph: GraphSpec,
        dependencies: Mapping[str, Sequence[str]],
        workers: Dict[str, Worker],
        worker_ids: Tuple[str, ...],
        plan_choices: Mapping[tuple[str, str], Sequence[QueryPlanChoice]],
        exec_cost_fn,
        cache_multiplier_fn: Callable[[Tuple[QuerySignature, ...], QueryPlanChoice], float] | None = None,
        # Config object preferred. The legacy ``cpu_load_cost_weight=...``
        # style kwargs below stay for back-compat with existing callers
        # (GraphOptimizer, tests, microbenches).
        config: DPSolverConfig | None = None,
        window_size: int | None = None,
        model_init_cost_fn: Callable[[Node, str | None], float] | None = None,
        llm_cache_bonus_fn: Callable[[Node, str | None, Sequence[str]], float] | None = None,
        node_ids: Sequence[str] | None = None,
        epoch_penalty_fn: Callable[[int], float] | None = None,
        cpu_load_cost_weight: float | None = None,
        cpu_load_early_weight: float | None = None,
        cpu_cost_mode: str | None = None,
        gpu_cost_max_weight: float | None = None,
        gpu_cost_sum_weight: float | None = None,
        disable_epoch_batch_cost: bool | None = None,
        disable_cpu_load_cost: bool | None = None,
        node_worker_options: Mapping[str, Sequence[str]] | None = None,
        gpu_worker_ids: Tuple[str, ...] | None = None,
        cpu_worker_ids: Tuple[str, ...] | None = None,
        http_latency_s: Mapping[str, float] | None = None,
        processor_latency_s: Mapping[str, float] | None = None,
        node_weights: Mapping[str, float] | None = None,
        enable_batch_shape_pruning: bool | None = None,
        gpu_batch_slack: int | None = None,
        enable_lower_bound_pruning: bool | None = None,
        enable_worker_symmetry: bool | None = None,
        cache_multiplier_floor: float | None = None,
        debug_log: bool | None = None,
        debug_every: int | None = None,
        prefer_rust: bool | None = None,
    ) -> None:
        # No SQL buffer-cache discount unless a caller supplies one: GraphOptimizer does not (the planning EXPLAIN carries no
        # buffer statistics, so its discount never fired). Without a discount the bound's floor is 1.
        if cache_multiplier_fn is None:
            cache_multiplier_fn = _no_discount
            if cache_multiplier_floor is None:
                cache_multiplier_floor = 1.0
        self.graph = graph
        self.dependencies = dependencies
        self.workers = workers
        self.worker_ids = worker_ids
        self.exec_cost_fn = exec_cost_fn
        self.plan_choices = plan_choices or {}
        self.cache_multiplier_fn = cache_multiplier_fn
        self.model_init_cost_fn = model_init_cost_fn or (lambda node, last_model: 0.0)
        self.llm_cache_bonus_fn = llm_cache_bonus_fn or (
            lambda node, last_node, parents: 1.0
        )
        self._http_latency_s = dict(http_latency_s or {})
        self._processor_latency_s = dict(processor_latency_s or {})
        # Expected fraction of the batch that executes a node (early-exit loops; default 1.0 = all N).
        # It scales the node's CPU-channel charge (fixed latency, SQL plan costs); the GPU channel is
        # scaled by ``exec_cost_fn``. Every lower-bound minimum below uses the same weight, so the bound
        # stays admissible (a node with fewer expected instances has a proportionally smaller minimum).
        self._node_weights = {k: float(v) for k, v in (node_weights or {}).items() if float(v) != 1.0}
        if any(w < 0.0 for w in self._node_weights.values()):
            raise ValueError("node_weights must be non-negative")
        self._epoch_penalty_fn = epoch_penalty_fn or (lambda epoch: 1.0)

        # Build the effective config: start from caller-provided ``config``
        # (or defaults), let env vars overlay it, then merge any legacy
        # ``cpu_load_cost_weight=...``-style kwargs that were supplied.
        legacy_overrides = {
            "window_size": window_size,
            "cpu_load_cost_weight": cpu_load_cost_weight,
            "cpu_load_early_weight": cpu_load_early_weight,
            "cpu_cost_mode": cpu_cost_mode,
            "gpu_cost_max_weight": gpu_cost_max_weight,
            "gpu_cost_sum_weight": gpu_cost_sum_weight,
            "disable_epoch_batch_cost": disable_epoch_batch_cost,
            "disable_cpu_load_cost": disable_cpu_load_cost,
            "enable_batch_shape_pruning": enable_batch_shape_pruning,
            "gpu_batch_slack": gpu_batch_slack,
            "enable_lower_bound_pruning": enable_lower_bound_pruning,
            "enable_worker_symmetry": enable_worker_symmetry,
            "cache_multiplier_floor": cache_multiplier_floor,
            "debug_log": debug_log,
            "debug_every": debug_every,
            "prefer_rust": prefer_rust,
        }
        legacy_overrides = {k: v for k, v in legacy_overrides.items() if v is not None}
        base_config = config or DPSolverConfig()
        if legacy_overrides:
            base_config = _dc_replace(base_config, **legacy_overrides)
        # Env vars override caller defaults but NOT explicit legacy kwargs.
        if legacy_overrides:
            # Apply env only to fields the caller did not set.
            env_cfg = DPSolverConfig.from_env(base_config)
            unset_fields = {
                k: getattr(env_cfg, k)
                for k in env_cfg.field_names()
                if k not in legacy_overrides
            }
            base_config = _dc_replace(base_config, **unset_fields)
        else:
            base_config = DPSolverConfig.from_env(base_config)
        self.config = base_config.normalized()
        # ``self.window_size`` is widely read; keep as a plain attribute.
        self.window_size = self.config.window_size
        # ``enable_batch_shape_pruning`` is mutated at runtime during the
        # relaxation retry (see _solve), so it lives outside the frozen
        # config as a regular instance attribute.
        self.enable_batch_shape_pruning = bool(self.config.enable_batch_shape_pruning)
        self._progress_enabled = _read_bool_env_for_progress()
        self._progress_every = max(1, _read_int_env_or(self.config.debug_every, "HALO_DP_PROGRESS_EVERY"))
        self._progress_start = time.perf_counter()
        self._progress_last = self._progress_start
        self._rust_available = _HAS_DP_RUST

        node_worker_options = node_worker_options or {}
        if node_ids is not None:
            self.node_ids = tuple(node_ids)
        else:
            self.node_ids = tuple(sorted(graph.nodes))
        self.node_worker_options = {
            node_id: tuple(node_worker_options.get(node_id, worker_ids))
            for node_id in self.node_ids
        }
        self._gpu_node_ids = tuple(nid for nid in self.node_ids if self._is_gpu_node(nid))
        self._db_node_ids = tuple(
            nid for nid in self.node_ids if not self._is_gpu_node(nid)
        )

        if gpu_worker_ids is not None and cpu_worker_ids is not None:
            self.gpu_worker_ids = gpu_worker_ids
            self.cpu_worker_ids = cpu_worker_ids
        else:
            self.gpu_worker_ids = tuple(
                wid for wid in worker_ids if workers[wid].kind == "gpu"
            )
            self.cpu_worker_ids = tuple(
                wid for wid in worker_ids if workers[wid].kind != "gpu"
            )
        if not self.cpu_worker_ids:
            # Without explicit CPU workers, fall back to all workers.
            self.cpu_worker_ids = worker_ids

        # Record the topological order of CPU nodes for automatic batch filling.
        try:
            topo = topological_order(self.dependencies, self.node_ids)
        except Exception:
            topo = list(self.node_ids)
        self._db_topo_order = tuple(nid for nid in topo if not self._is_gpu_node(nid))

        # CPU nodes that feed no LLM node (e.g., post-LLM tool calls) can be scheduled once their parents finish.
        children: Dict[str, List[str]] = {nid: [] for nid in self.node_ids}
        for nid in self.node_ids:
            for parent in self.dependencies.get(nid, ()):
                if parent in children:
                    children[parent].append(nid)
        feeds_llm: Dict[str, bool] = {}
        for nid in reversed(topo):
            feeds_llm[nid] = any(self._is_gpu_node(c) or feeds_llm.get(c, False) for c in children.get(nid, ()))
        self._cpu_sink_ids = frozenset(nid for nid in self.node_ids if not self._is_gpu_node(nid) and not feeds_llm.get(nid, False))
        # Sinks and their CPU ancestors are scheduled as soon as possible; the closure is constant.
        self._cpu_sink_closure = frozenset(self._expand_cpu_parents(set(self._cpu_sink_ids)))
        self._exec_cost_memo: Dict[Tuple[str, str], float] = {}
        self._model_init_memo: Dict[Tuple[str, int], float] = {}
        self._llm_bonus_memo: Dict[Tuple[str, int, Tuple[str, ...]], float] = {}
        self._cpu_cost_cache: Dict[str, float] = {}
        self._cpu_eligible_cache: Dict[str, Tuple[str, ...]] = {}

        self.node_index = {node_id: idx for idx, node_id in enumerate(self.node_ids)}
        self.all_mask = (1 << len(self.node_ids)) - 1
        self.worker_index = {wid: idx for idx, wid in enumerate(worker_ids)}
        self._worker_id_by_idx = tuple(worker_ids)

        # Scaling factor for EXPLAIN raw_cost, kept from the original logic
        optimizer = getattr(exec_cost_fn, "__self__", None)
        self._raw_cost_scale = getattr(optimizer, "_raw_cost_scale", 3.65e-6)

        # Fallback plan (used when a query has no plan_choices)
        self._fallback_choice = QueryPlanChoice(
            plan_id="default",
            description="fallback",
            cost=1.0,
            raw_cost=None,
            explain_json=None,
            samples=tuple(),
            footprints={},
        )
        # GPU depth-cost weight is now in self.config (HALO_DP_GPU_DEPTH_WEIGHT
        # env var is honored via DPSolverConfig.from_env). It is exposed via
        # the ``_gpu_depth_cost_weight`` property below for back-compat.

        # Id compression: map node/model/query/plan/footprint keys to ints to reduce hashing cost
        self._none_id = -1
        self._node_id_to_int = dict(self.node_index)
        self._node_int_to_id = tuple(self.node_ids)
        self._parents_mask = self._build_parents_mask(self.dependencies)
        # LLM precedence / depth go through CPU (tool, SQL, HTTP) operators: the projected LLM DAG has an
        # edge A -> B whenever B is reachable from A through CPU-only operators (A -> tool -> B), besides
        # the direct LLM -> LLM edges.
        self._gpu_proj_parents = self._project_gpu_parents(topo)
        self._gpu_parents_mask = self._build_gpu_parents_mask()

        # Model identity = llm_model_key (bare name for vLLM, engine-qualified otherwise).
        all_models = sorted(
            {llm_model_key(n) for n in graph.nodes.values() if getattr(n, "model", None)}
        )
        self._model_to_int = {name: i for i, name in enumerate(all_models)}
        self._model_int_to_name = tuple(all_models)

        all_query_names: Set[str] = set()
        for node in graph.nodes.values():
            for q in getattr(node, "db_queries", []) or []:
                all_query_names.add(q.name)
        self._query_to_int = {name: i for i, name in enumerate(sorted(all_query_names))}
        self._query_int_to_name = tuple(sorted(all_query_names))

        all_plan_ids: Set[str] = {"default"}
        for choice_list in self.plan_choices.values():
            for choice in choice_list:
                all_plan_ids.add(choice.plan_id)
        self._plan_to_int = {pid: i for i, pid in enumerate(sorted(all_plan_ids))}
        self._plan_int_to_id = tuple(sorted(all_plan_ids))

        all_fp_keys: Set[str] = set()
        for choice_list in self.plan_choices.values():
            for choice in choice_list:
                all_fp_keys.update((choice.footprints or {}).keys())
        self._fp_to_int = {k: i for i, k in enumerate(sorted(all_fp_keys))}
        self._fp_int_to_key = tuple(sorted(all_fp_keys))

        self._signature_to_id: Dict[
            tuple[int, int, int, Tuple[Tuple[int, int], ...]], int
        ] = {}
        self._id_to_signature: List[QuerySignature] = []
        self._node_min_cost: Dict[str, float] = {}

        # cache: (node_id_int, enter_window) -> all query-plan combinations
        self._query_plan_cache: Dict[
            tuple[int, Tuple[int, ...]],
            Tuple[
                Tuple[
                    float,
                    Tuple[int, ...],
                    Tuple[Tuple[str, QueryPlanChoice], ...],
                ],
                ...
            ],
        ] = {}
        self._window_sig_cache: Dict[Tuple[int, ...], Tuple[QuerySignature, ...]] = {}
        self._node_min_cost = self._precompute_node_min_cost()
        self._solve_calls = 0
        self._global_best_cost = float("inf")
        self._memo_hits = 0

        # memo: (done_mask, canonical_sigs, epoch_idx) ->
        #       (cost, schedule_in_canonical_idx, plans)
        # ``canonical_sigs`` is a tuple of worker-signature tuples sorted
        # ascending; the schedule uses *canonical* worker indices (int) so
        # that different callers reaching this canonical state via
        # different worker-permutations share the same cache entry. The
        # integers are mapped back to actual worker_id strings via the
        # caller-local permutation returned by ``_canonical_worker_states``.
        self._memo: Dict[
            Tuple[int, Tuple[Tuple, ...], int],
            Tuple[
                float,
                List[tuple[int, int, str]],
                Dict[tuple[str, str], QueryPlanChoice],
            ],
        ] = {}

        # Cache for the (worker_states -> canonical_sigs, perm) projection.
        # Hot path: every _solve invocation builds this once.
        self._canonical_cache: Dict[
            Tuple[WorkerState, ...],
            Tuple[Tuple[Tuple, ...], Tuple[int, ...]],
        ] = {}

        self._cpu_dep_counts = self._precompute_cpu_dep_counts()

        # Cross-call memo for _assignment_outcomes. Previously declared as a
        # ``@lru_cache`` inside the method body, which gave it call-local
        # scope — each invocation rebuilt an empty cache, defeating the point.
        self._assignment_outcomes_cache: Dict[
            tuple[Tuple[tuple[str, str], ...], Tuple[WorkerState, ...], Tuple[str, ...]],
            Tuple[
                tuple[
                    float,
                    float,
                    float,
                    Tuple[WorkerState, ...],
                    Dict[tuple[str, str], QueryPlanChoice],
                ],
                ...,
            ],
        ] = {}

        self._slot_cache: Dict[Tuple[WorkerState, ...], Tuple[Tuple[WorkerState, ...], Tuple[int, ...]]] = {}
        self._init_lower_bound_tables()

    # ---- Read-only property aliases onto self.config ----------------
    # These keep all the legacy ``self.<weight>`` / ``self.<flag>`` call
    # sites in this file working without an invasive search-and-replace.
    # When the config object is the long-term API surface, these can be
    # removed and call sites switched to ``self.config.<field>``.

    @property
    def cpu_load_cost_weight(self) -> float:
        return self.config.cpu_load_cost_weight

    @property
    def cpu_load_early_weight(self) -> float:
        return self.config.cpu_load_early_weight

    @property
    def gpu_cost_max_weight(self) -> float:
        return self.config.gpu_cost_max_weight

    @property
    def gpu_cost_sum_weight(self) -> float:
        return self.config.gpu_cost_sum_weight

    @property
    def _gpu_depth_cost_weight(self) -> float:
        return self.config.gpu_depth_cost_weight

    @property
    def disable_epoch_batch_cost(self) -> bool:
        return self.config.disable_epoch_batch_cost

    @property
    def disable_cpu_load_cost(self) -> bool:
        return self.config.disable_cpu_load_cost

    @property
    def cpu_cost_mode(self) -> str:
        return self.config.cpu_cost_mode

    @property
    def gpu_batch_slack(self) -> int:
        return self.config.gpu_batch_slack

    @property
    def enable_lower_bound_pruning(self) -> bool:
        return self.config.enable_lower_bound_pruning

    @property
    def enable_worker_symmetry(self) -> bool:
        return self.config.enable_worker_symmetry

    @property
    def debug_log(self) -> bool:
        return self.config.debug_log

    @property
    def debug_every(self) -> int:
        return self.config.debug_every

    @property
    def _prefer_rust(self) -> bool:
        return self.config.prefer_rust

    # === Public interface ===

    def solve(
        self,
        initial_worker_states: Tuple[WorkerState, ...] | None = None,
    ) -> tuple[
        float,
        List[tuple[int, str, str]],
        Dict[tuple[str, str], QueryPlanChoice],
    ]:
        """Returns:
        - best_cost: float
        - schedule: List[(epoch, worker_id, node_id)]
        - best_plans: {(node_id, query_name) -> QueryPlanChoice}
        """
        if initial_worker_states is None:
            initial_worker_states = tuple(
                WorkerState(
                    worker_idx=self.worker_index[wid],
                    last_model_id=-1,
                    last_node_id=-1,
                )
                for wid in self.worker_ids
            )

        if (
            self._rust_available and self._prefer_rust and self.cpu_cost_mode == "default"
            and not self._node_weights  # the Rust payload carries unweighted SQL plan costs
        ):
            try:
                return self._solve_with_rust(initial_worker_states)
            except Exception as exc:  # pragma: no cover
                if self.debug_log:
                    print(f"[DP][rust] failed: {exc!r}; fallback to Python solver")
        best_cost, schedule_rel, plans = self._solve(
            done_mask=0,
            worker_states=initial_worker_states,
            epoch_idx=0,
        )
        return best_cost, schedule_rel, plans

    def _plan_base_cost(self, choice: QueryPlanChoice) -> float:
        return plan_base_cost(choice, self._raw_cost_scale)

    def _build_rust_input(self, initial_worker_states: Tuple[WorkerState, ...]) -> Dict[str, object]:
        """Build the dict sent into the Rust DP backend.

        The payload schema lives in ``dp_payload.RustPayload``. Keep this
        function as the *only* place that materializes the dict — Rust's
        ``parse_input`` reads the matching string keys.
        """
        if not _HAS_DP_RUST:
            raise RuntimeError("Rust DP backend is not available")
        payload = RustPayload()

        # Per-node spec (id / is_gpu / model_id / queries[]).
        for node_id in self.node_ids:
            node = self.graph.nodes[node_id]
            queries_out: List[Dict[str, object]] = []
            for query in getattr(node, "db_queries", []) or []:
                choices = self.plan_choices.get((node.id, query.name), ()) or (self._fallback_choice,)
                plans_out = [
                    RustPayload.plan_entry(
                        choice,
                        base_cost=self._plan_base_cost(choice),
                        sig_id=self._signature_id(node.id, query.name, choice),
                    )
                    for choice in choices
                ]
                queries_out.append({"name": query.name, "plans": plans_out})
            payload.nodes.append(
                {
                    "id": node_id,
                    "is_gpu": self._is_gpu_node(node_id),
                    "model_id": int(self._model_to_id(llm_model_key(node), fallback=self._none_id)),
                    "queries": queries_out,
                }
            )

        # Worker tables.
        payload.worker_ids = list(self.worker_ids)
        payload.worker_kinds = [
            "gpu" if self.workers[wid].kind == "gpu" else "cpu" for wid in payload.worker_ids
        ]
        payload.gpu_worker_indices = [self.worker_index[wid] for wid in self.gpu_worker_ids]
        payload.cpu_worker_indices = [self.worker_index[wid] for wid in self.cpu_worker_ids]
        payload.node_worker_options = [
            [self.worker_index[wid] for wid in self.node_worker_options[nid]]
            for nid in self.node_ids
        ]
        payload.gpu_node_indices = [self.node_index[nid] for nid in self._gpu_node_ids]
        payload.db_node_indices = [self.node_index[nid] for nid in self._db_node_ids]
        # The compiled core derives the in-epoch LLM depth from ``parents_mask``: LLM operators carry their
        # projected LLM parents too (implied for feasibility: the CPU operator between them is already a parent).
        payload.parents_mask = [
            int(pm) | (int(self._gpu_parents_mask[i]) if self._is_gpu_node(nid) else 0)
            for i, (nid, pm) in enumerate(zip(self.node_ids, self._parents_mask))
        ]
        payload.gpu_parents_mask = list(self._gpu_parents_mask)

        # Pre-computed cost tables.
        payload.exec_costs = [
            [float(self._exec_cost_cached(nid, wid)) for wid in payload.worker_ids]
            for nid in self.node_ids
        ]
        model_ids = [self._none_id] + list(range(len(self._model_int_to_name)))
        payload.model_init_costs = [
            [float(self._model_init_cost_cached(nid, mid)) for mid in model_ids]
            for nid in self.node_ids
        ]
        last_node_ids = [self._none_id] + [self._node_id_to_int[nid] for nid in self.node_ids]
        payload.llm_bonus = [
            [
                float(self._llm_bonus_cached(nid, last_nid, tuple(self.dependencies.get(nid, ()))))
                for last_nid in last_node_ids
            ]
            for nid in self.node_ids
        ]
        payload.node_min_cost = [float(self._node_min_cost.get(nid, 0.0)) for nid in self.node_ids]
        payload.epoch_penalties = [
            float(self._epoch_penalty_fn(epoch)) for epoch in range(len(self.node_ids) + 1)
        ]
        payload.cpu_dep_counts = [
            float(self._cpu_dep_counts.get(nid, 0)) for nid in self.node_ids
        ]
        cpu_ids = set(self._db_node_ids)
        payload.cpu_cost_estimates = [
            float(self._cpu_cost_estimate(nid)) if nid in cpu_ids else 0.0 for nid in self.node_ids
        ]
        fixed = [self._fixed_cpu_cost(self.graph.nodes[nid]) if nid in cpu_ids else None for nid in self.node_ids]
        payload.fixed_cpu_costs = [-1.0 if cost is None else float(cost) for cost in fixed]
        payload.cpu_sink_closure = sorted(self.node_index[nid] for nid in self._cpu_sink_closure)

        # State encoding.
        payload.initial_worker_states = [
            {
                "worker_idx": st.worker_idx,
                "last_model_id": st.last_model_id,
                "last_node_id": st.last_node_id,
            }
            for st in initial_worker_states
        ]
        payload.window_size = int(self.window_size)
        payload.none_id = int(self._none_id)
        payload.raw_cost_scale = float(self._raw_cost_scale)

        # Cost-model weights + toggles — project directly off the config.
        cfg = self.config
        payload.cpu_load_cost_weight = float(cfg.cpu_load_cost_weight)
        payload.cpu_load_early_weight = float(cfg.cpu_load_early_weight)
        payload.gpu_cost_max_weight = float(cfg.gpu_cost_max_weight)
        payload.gpu_cost_sum_weight = float(cfg.gpu_cost_sum_weight)
        payload.gpu_depth_cost_weight = float(cfg.gpu_depth_cost_weight)
        payload.disable_epoch_batch_cost = bool(cfg.disable_epoch_batch_cost)
        payload.disable_cpu_load_cost = bool(cfg.disable_cpu_load_cost)
        payload.cpu_cost_mode = str(cfg.cpu_cost_mode)
        payload.enable_batch_shape_pruning = bool(self.enable_batch_shape_pruning)
        # The Rust core still carries the old (unsound) bound; it is NOT ported. Never enable it
        # from the Python config -- the Rust search runs without lower-bound pruning (exact up to
        # launch-size pruning).
        payload.enable_lower_bound_pruning = False
        payload.enable_worker_symmetry = bool(cfg.enable_worker_symmetry)
        payload.gpu_batch_slack = int(cfg.gpu_batch_slack)

        # Python callbacks — passed unchanged for the GIL-crossing path.
        payload.cache_multiplier_fn = self.cache_multiplier_fn
        payload.id_to_signature = list(self._id_to_signature)

        return payload.to_dict()

    def _solve_with_rust(
        self,
        initial_worker_states: Tuple[WorkerState, ...],
    ) -> tuple[
        float,
        List[tuple[int, str, str]],
        Dict[tuple[str, str], QueryPlanChoice],
    ]:
        if not _HAS_DP_RUST:
            raise RuntimeError("Rust DP backend is not available")
        payload = self._build_rust_input(initial_worker_states)
        best_cost, schedule, plans = _solve_rs(payload)
        best_plans: Dict[tuple[str, str], QueryPlanChoice] = {}
        for (node_id, query_name), choice in plans.items():
            best_plans[(node_id, query_name)] = choice
        return best_cost, schedule, best_plans

    # === Main DP: the state excludes the epoch; epoch depth is implicit in the recursion ===

    def _solve(
        self,
        *,
        done_mask: int,
        worker_states: Tuple[WorkerState, ...],
        epoch_idx: int,
        allow_relax: bool = True,
    ) -> tuple[
        float,
        List[tuple[int, str, str]],
        Dict[tuple[str, str], QueryPlanChoice],
    ]:
        self._solve_calls += 1
        if self.debug_log and self._solve_calls % self.debug_every == 0:
            done_cnt = done_mask.bit_count()
            print(
                f"[DP][state {self._solve_calls}] done={done_cnt}/{len(self.node_ids)} "
                f"memo={len(self._memo)}"
            )
        if self._progress_enabled and self._solve_calls % self._progress_every == 0:
            now = time.perf_counter()
            elapsed = now - self._progress_start
            since_last = now - self._progress_last
            rate = self._progress_every / since_last if since_last > 0 else 0.0
            best = self._global_best_cost if self._global_best_cost < float("inf") else None
            print(
                f"[DP][progress] states={self._solve_calls} memo={len(self._memo)} "
                f"best={'{:.4f}'.format(best) if best is not None else 'n/a'} "
                f"elapsed={elapsed:.1f}s rate={rate:.1f}/s"
            )
            self._progress_last = now
        if done_mask == self.all_mask:
            return 0.0, [], {}

        # Canonical memo key (D1): two ``worker_states`` tuples that differ
        # only by a permutation of equivalent workers (same kind+capacity,
        # same last_model_id+last_node_id) are mapped to the same cached
        # entry. The cached schedule is stored using canonical worker
        # indices and translated back to the caller's actual worker
        # ordering on a memo hit. See ``_canonical_worker_states``.
        canon_states, perm = self._canonical_worker_states(worker_states)
        key = (done_mask, canon_states, epoch_idx)
        cached = self._memo.get(key)
        if cached is not None:
            self._memo_hits += 1
            cached_cost, cached_canon_sched, cached_plans = cached
            translated = [
                (e, self._worker_id_by_idx[perm[canon_idx]], nid)
                for (e, canon_idx, nid) in cached_canon_sched
            ]
            return cached_cost, translated, cached_plans

        # Compute in the canonical worker labeling: the equivalent workers' states are
        # re-seated in a fixed (sorted) order, so that everything below -- including
        # enumeration order, floating-point summation order and hence the tie-break among
        # equal-cost branches -- is a pure function of the memo key. Otherwise the result of a
        # state would depend on which worker permutation reached it first, i.e. on the
        # traversal order, which pruning changes.
        orig_worker_states = worker_states
        worker_states, slot_to_rank = self._canonical_slot_states(worker_states, perm)

        best_cost = float("inf")
        best_schedule_rel: List[tuple[int, str, str]] = []
        best_plans: Dict[tuple[str, str], QueryPlanChoice] = {}

        gpu_batches = self._enumerate_gpu_batches(done_mask)

        for gpu_nodes in gpu_batches:
            gpu_depths = self._batch_gpu_depths(gpu_nodes)
            if gpu_depths:
                gpu_nodes = sorted(gpu_nodes, key=lambda nid: gpu_depths.get(nid, 0))
            cpu_nodes = self._auto_cpu_batch(done_mask, gpu_nodes)
            cpu_nodes = self._order_cpu_nodes_by_parent_depth(cpu_nodes, gpu_depths)
            if not gpu_nodes and not cpu_nodes:
                continue  # select at least one node

            combined = set(gpu_nodes) | set(cpu_nodes)
            if not self._batch_feasible(combined, done_mask):
                continue
            new_done_mask = done_mask
            for node_id in combined:
                new_done_mask |= 1 << self.node_index[node_id]
            epoch_penalty = 0.0 if self.disable_epoch_batch_cost else float(self._epoch_penalty_fn(epoch_idx))
            depth_penalty = 0.0 if self.disable_epoch_batch_cost else self._batch_gpu_depth_penalty(gpu_nodes, gpu_depths)
            cpu_load_weight = self.cpu_load_cost_weight
            if self.disable_cpu_load_cost:
                cpu_load_weight = 0.0
            elif self.cpu_load_early_weight > 0:
                cpu_load_weight *= 1.0 + self.cpu_load_early_weight / (1.0 + float(epoch_idx))
            naive_cpu_cost = None
            if self.cpu_cost_mode == "naive":
                naive_cpu_cost = self._naive_cpu_cost(gpu_nodes)

            gpu_assignments = list(self._gpu_assignments(gpu_nodes))
            if self.enable_worker_symmetry:
                gpu_assignments = self._dedup_worker_assignments(
                    gpu_assignments, worker_states
                )

            cpu_assign = self._cpu_assignments(cpu_nodes)

            for g_assign in gpu_assignments:
                if not g_assign and not cpu_assign:
                    continue

                for (
                    gpu_cost_max,
                    gpu_cost_sum,
                    cpu_load_cost,
                    next_states,
                    batch_plans,
                ) in self._assignment_outcomes(g_assign, cpu_nodes, worker_states):
                    if naive_cpu_cost is not None:
                        cpu_load_cost = naive_cpu_cost
                    gpu_cost = (
                        self.gpu_cost_max_weight * float(gpu_cost_max)
                        + self.gpu_cost_sum_weight * float(gpu_cost_sum)
                    )
                    epoch_cost = (
                        epoch_penalty
                        + gpu_cost
                        + cpu_load_weight * cpu_load_cost
                        + depth_penalty
                    )

                    if (
                        self.enable_lower_bound_pruning
                        and best_cost < float("inf")
                    ):
                        remaining_lb = self._lower_bound_remaining(new_done_mask, epoch_idx + 1)
                        if epoch_cost + remaining_lb >= best_cost:
                            continue

                    sub_cost, sub_sched_rel, sub_plans = self._solve(
                        done_mask=new_done_mask,
                        worker_states=next_states,
                        epoch_idx=epoch_idx + 1,
                        allow_relax=allow_relax,
                    )

                    total_cost = epoch_cost + sub_cost
                    if total_cost < best_cost:
                        if self.debug_log and total_cost < self._global_best_cost:
                            print(
                                f"[DP][best] cost={total_cost:.4f} "
                                f"epochs={len(sub_sched_rel)+1} "
                                f"done={new_done_mask.bit_count()}/{len(self.node_ids)}"
                            )
                        self._global_best_cost = min(self._global_best_cost, total_cost)
                        best_cost = total_cost
                        # The current epoch is 0; shift all child-schedule epochs by +1
                        this_epoch_sched = [(0, wid, nid) for (wid, nid) in g_assign]
                        this_epoch_sched += [(0, wid, nid) for (wid, nid) in cpu_assign]
                        shifted_sub_sched = [
                            (e + 1, wid, nid) for (e, wid, nid) in sub_sched_rel
                        ]
                        best_schedule_rel = this_epoch_sched + shifted_sub_sched

                        # Merge plan/order: a DB node runs only once, so overwrite directly
                        best_plans = dict(sub_plans)
                        best_plans.update(batch_plans)

        if best_cost == float("inf"):
            if allow_relax and self.enable_batch_shape_pruning:
                # If pruning is too aggressive and finds no plan, retry once without it (keeping symmetry elimination).
                print("DP relaxation: retrying without batch shape pruning (symmetry preserved)...")
                orig_batch_prune = self.enable_batch_shape_pruning
                self.enable_batch_shape_pruning = False
                try:
                    return self._solve(
                        done_mask=done_mask,
                        worker_states=orig_worker_states,
                        epoch_idx=epoch_idx,
                        allow_relax=False,
                    )
                finally:
                    self.enable_batch_shape_pruning = orig_batch_prune
            elif self.debug_log:
                print(
                    f"[DP][fail] No feasible schedule from state done={done_mask.bit_count()}/"
                    f"{len(self.node_ids)}; memo={len(self._memo)}"
                )
            raise RuntimeError("DP failed to find a valid schedule; check DAG dependencies.")

        # Store schedule in canonical form (canonical worker rank instead of worker_id string),
        # so future memo hits via a different worker permutation can translate to their own
        # labels via ``perm``. ``best_schedule_rel`` is in slot labeling; the caller gets it
        # translated to its own labeling, exactly as a memo hit would.
        canon_schedule: List[tuple[int, int, str]] = [
            (e, slot_to_rank[self.worker_index[wid]], nid)
            for (e, wid, nid) in best_schedule_rel
        ]
        self._memo[key] = (best_cost, canon_schedule, best_plans)
        translated = [
            (e, self._worker_id_by_idx[perm[canon_idx]], nid)
            for (e, canon_idx, nid) in canon_schedule
        ]
        return best_cost, translated, best_plans

    # === Admissible lower bound (used for branch-and-bound pruning) ===

    def _init_lower_bound_tables(self) -> None:
        """Per-node minima used by ``_lower_bound_remaining`` (see its docstring for the proof).

        Every minimum is taken over the *whole* set of values the corresponding factor can
        take, so it never exceeds what ``_execute_node`` / ``_apply_cpu_load`` charge:
          * ``_lb_gpu_tmin[v]``  = min_w exec(v,w) * min_bonus(v) + min_last_model model_init(v, last)
            (lineage factor only on the inference part, model load kept separate and >= 0 when
            the model is resident),
          * ``_lb_cpu_min[u]``   = fixed latency (HTTP / processor: no cache discount), or the
            sum over u's queries of min_plan base_cost * ``cache_multiplier_floor``
            (SQL only), 0 when u has neither,
          * ``_lb_naive[v]``     = ``_cpu_dep_counts[v]`` (cpu_cost_mode == "naive").
        ``_lb_valid`` is False if a non-negativity assumption of the proof does not hold
        (then the bound is disabled, not weakened).
        """
        self._lb_valid = True
        floor = float(self.config.cache_multiplier_floor)
        if not (floor >= 0.0):
            floor = 0.0
        self._lb_mult_floor = floor
        gpu_ws = set(self.gpu_worker_ids)
        gpu_last_nodes = [-1] + [self.node_index[n] for n in self._gpu_node_ids]
        model_ids = [self._none_id] + list(range(len(self._model_int_to_name)))
        self._lb_gpu_tmin: Dict[str, float] = {}
        self._lb_cpu_min: Dict[str, float] = {}
        self._lb_naive: Dict[str, float] = {}
        for nid in self.node_ids:
            node = self.graph.nodes[nid]
            # ---- cost charged to the cpu-load channel (queries / fixed latency)
            fixed = None if self._is_gpu_node(nid) else self._fixed_cpu_cost(node)
            if fixed is not None:
                cmin = float(fixed)
            else:
                cmin = 0.0
                for query in getattr(node, "db_queries", ()) or ():
                    choices = self.plan_choices.get((node.id, query.name)) or (self._fallback_choice,)
                    cmin += min(self._plan_base_cost(c) for c in choices) * self._lb_mult_floor
                cmin *= self._node_weights.get(nid, 1.0)
            if cmin < 0.0:
                self._lb_valid = False
            self._lb_cpu_min[nid] = cmin
            if not self._is_gpu_node(nid):
                continue
            self._lb_naive[nid] = float(self._cpu_dep_counts.get(nid, 0))
            # ---- GPU channel: T(w,v) = exec(v,w) * bonus + model_init
            parents = tuple(self.dependencies.get(nid, ()))
            bonuses = {
                (b if b > 0 else 1.0)
                for b in (self._llm_bonus_cached(nid, last, parents) for last in gpu_last_nodes)
            }
            allowed = self.node_worker_options.get(nid, self.gpu_worker_ids)
            execs = []
            for wid in self.gpu_worker_ids:
                if wid in allowed and wid in gpu_ws:
                    try:
                        execs.append(float(self._exec_cost_cached(nid, wid)))
                    except Exception:
                        pass
            if not execs:
                tmin = 0.0
            else:
                tmin = min(e * b for e in execs for b in bonuses)
                tmin += min(float(self._model_init_cost_cached(nid, m)) for m in model_ids)
                if min(execs) < 0.0 or tmin < 0.0:
                    self._lb_valid = False
            self._lb_gpu_tmin[nid] = tmin
        if not self.disable_epoch_batch_cost:
            for e in range(len(self.node_ids) + 2):
                if float(self._epoch_penalty_fn(e)) < 0.0:
                    self._lb_valid = False
        self._lb_mask_cache: Dict[int, Tuple[int, int, float, float]] = {}

    def _lower_bound_remaining(self, done_mask: int, epoch_idx: int) -> float:
        """Admissible lower bound on the cost ``_solve(done_mask, ., epoch_idx)`` returns.

        Notation: G = remaining GPU operators, R = all remaining nodes, M = max(1, #GPU workers),
        weights wmax/wsum (GPU max/sum), cw = cpu_load_cost_weight.  A schedule from this state
        has K epochs, epoch i (0-based) has index epoch_idx+i and its cost is
            pen(e) + wmax*max_w T_w + wsum*sum_w T_w + beta(e)*C_cpu + gamma*sum_{v in B} delta(v)
        (``_solve``).  All five terms are >= 0, so the sum of lower bounds of the separate
        terms (each over *all* K-epoch schedules) is a lower bound of the total:

        1. Epoch count.  ``_enumerate_gpu_batches`` caps a batch at max(1, #GPU workers)
           operators and ``_gpu_assignments`` gives each its own worker, so an epoch finishes
           <= M GPU operators: K >= ceil(G/M).  Every epoch finishes >= 1 node
           (``_solve`` skips empty epochs): K >= 1 if R > 0.  Dependent operators may share an
           epoch, so depth gives no further epoch bound.
        2. Regularizer.  pen(e) >= 0 (checked at init), so sum_{i<K} pen(epoch_idx+i) >=
           sum_{i<K_min} pen(epoch_idx+i).  (0 when ``disable_epoch_batch_cost``.)
        3. GPU sum term.  Each remaining operator runs exactly once on one worker, with
           T = exec(v,w)*bonus + model_init >= tmin(v) where the lineage bonus (the only factor
           scaling the inference part) and the resident-model init are minimised separately, and
           the best allowed GPU worker is taken.  Idle workers contribute 0 >= nothing.  Hence
           sum_e sum_w T_w >= sum_v tmin(v).
        4. GPU max term.  In an epoch, max_w T_w >= max_{v in B} tmin(v), and |B| <= M.  For any
           partition of the G operators into batches of size <= M, sum_e max_B tmin >=
           sum_{j>=0} t_(jM+1) with t sorted descending: the top jM+1 values cannot fit in j
           batches, so the (j+1)-th largest batch maximum is >= t_(jM+1).  (This replaces the
           old critical-path term: a chain of <= M operators can finish in ONE epoch on
           different workers, so ``depth * min`` is not a bound.)
        5. CPU term.  Every remaining node is executed exactly once and its cost enters
           C_cpu: HTTP / processor nodes at their fixed latency (never discounted), SQL nodes
           (and the own queries of a GPU operator) at >= sum_q min_plan base_cost *
           cache_multiplier_floor (the SQL buffer-cache discount, SQL only).  The weight
           beta(e)*cw with beta(e) = 1 + early/(1+e) is decreasing in e and every epoch finishes a
           node, so e <= epoch_idx + R - 1 and the weight is >= cw*(1 + early/(epoch_idx+R)) (cw
           when early == 0, 0 when ``disable_cpu_load_cost``).  C_cpu is *not* routed through
           the GPU weights.  In ``naive`` mode C_cpu of an epoch is the sum of
           ``_cpu_dep_counts`` over its GPU batch, so the per-node minimum is that count and
           CPU-node costs are not counted.
        6. Depth term gamma*sum delta >= 0: dropped (the DP may spread a chain over epochs,
           which this bound does not price).  The switch penalty is not consumed by
           ``_solve`` and is not part of the cost.

        7. Early-exit loops (``node_weights``).  A loop operator executed by a fraction w < 1 of the
           batch is charged w times its CPU cost (``_fixed_cpu_cost``, ``_query_plan_options``) and an
           ``exec_cost_fn`` that already uses N*w instances.  Every per-node minimum above is taken with the
           same factor (``_lb_cpu_min`` multiplies by w, ``_lb_gpu_tmin`` calls ``exec_cost_fn``), so each
           still lower-bounds what is charged and steps 3-5 hold unchanged (w >= 0 is checked at init).

        The result is scaled by (1 - 1e-9) against floating-point rounding.  ``-inf`` (no
        pruning) is returned if a non-negativity assumption failed at init.
        """
        if not self.enable_lower_bound_pruning:
            return 0.0
        if not self._lb_valid:
            return float("-inf")
        entry = self._lb_mask_cache.get(done_mask)
        if entry is None:
            M = max(1, len(self.gpu_worker_ids))
            g_t: List[float] = []
            cpu_sum = 0.0
            r_total = 0
            naive = self.cpu_cost_mode == "naive"
            for nid in self.node_ids:
                if self._is_done(done_mask, nid):
                    continue
                r_total += 1
                if self._is_gpu_node(nid):
                    g_t.append(self._lb_gpu_tmin[nid])
                    cpu_sum += self._lb_naive[nid] if naive else self._lb_cpu_min[nid]
                elif not naive:
                    cpu_sum += self._lb_cpu_min[nid]
            g_t.sort(reverse=True)
            max_term = sum(g_t[0::M])
            gpu_lb = self.gpu_cost_max_weight * max_term + self.gpu_cost_sum_weight * sum(g_t)
            entry = (len(g_t), r_total, gpu_lb, cpu_sum)
            self._lb_mask_cache[done_mask] = entry
        n_gpu, r_total, gpu_lb, cpu_sum = entry
        if r_total == 0:
            return 0.0
        M = max(1, len(self.gpu_worker_ids))
        k_min = max(-(-n_gpu // M), 1)
        if self.disable_epoch_batch_cost:
            pen_lb = 0.0
        else:
            pen_lb = sum(float(self._epoch_penalty_fn(epoch_idx + i)) for i in range(k_min))
        if self.disable_cpu_load_cost:
            cpu_lb = 0.0
        else:
            w = self.cpu_load_cost_weight
            if self.cpu_load_early_weight > 0:
                w *= 1.0 + self.cpu_load_early_weight / float(epoch_idx + r_total)
            cpu_lb = w * cpu_sum
        lb = pen_lb + gpu_lb + cpu_lb
        return lb * (1.0 - 1e-9)

    def _precompute_cpu_dep_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for node_id in self._gpu_node_ids:
            counts[node_id] = len(self._cpu_needed_for_gpu([node_id]))
        return counts

    def _precompute_node_min_cost(self) -> Dict[str, float]:
        """Estimate each node's minimum single-worker cost (GPU nodes include a lower bound on cpu load cost)."""
        res: Dict[str, float] = {}
        for node_id in self.node_ids:
            node = self.graph.nodes[node_id]
            if not self._is_gpu_node(node_id):
                res[node_id] = 0.0
                continue
            # Base exec cost (assuming the minimum worker capacity)
            min_worker_cost = float("inf")
            allowed_workers = self.node_worker_options.get(node_id, self.worker_ids)
            for wid in allowed_workers:
                worker = self.workers[wid]
                try:
                    cost = float(self.exec_cost_fn(node, worker))
                except Exception:
                    cost = float("inf")
                min_worker_cost = min(min_worker_cost, cost)
            if min_worker_cost == float("inf"):
                min_worker_cost = 0.0
            # Cheapest plan cost (ignoring the cache multiplier)
            min_plan_cost = self._min_plan_cost(node)
            if self.disable_cpu_load_cost or self.cpu_cost_mode == "naive":
                min_plan_cost = 0.0
            else:
                min_plan_cost *= self.cpu_load_cost_weight
            res[node_id] = min_worker_cost + min_plan_cost
        return res

    # === assignment -> cost & state update (GPU cost and cpu load cost computed separately) ===

    def _assignment_outcomes(
        self,
        assign: Sequence[tuple[str, str]],
        cpu_nodes: Sequence[str],
        worker_states: Tuple[WorkerState, ...],
    ) -> Iterable[
        tuple[
            float,
            float,
            float,
            Tuple[WorkerState, ...],
            Dict[tuple[str, str], QueryPlanChoice],
        ]
    ]:
        """Given a set of (worker_id, node_id), enumerate:
          - GPU cost (LLM makespan)
          - GPU cost sum (total LLM time)
          - cpu load cost (DB queries of GPU nodes + HTTP sleep of CPU nodes)
          - updated worker_states
          - plan choices within this batch
        """

        cache_key = (tuple(assign), worker_states, tuple(cpu_nodes))
        cached = self._assignment_outcomes_cache.get(cache_key)
        if cached is not None:
            yield from cached
            return

        results: List[
            Tuple[
                float,
                float,
                float,
                Tuple[WorkerState, ...],
                Dict[tuple[str, str], QueryPlanChoice],
            ]
        ] = []
        assign_key = cache_key[0]

        def dfs(
            idx: int,
            current_states: List[WorkerState],
            worker_costs: List[float],
            acc_plans: Dict[tuple[str, str], QueryPlanChoice],
            cpu_load_cost: float,
            window: Tuple[int, ...],
        ) -> None:
            if idx >= len(assign_key):
                cpu_load_cost_extra, cpu_plans = self._apply_cpu_load(cache_key[2], window)
                gpu_costs = [
                    worker_costs[self.worker_index[wid]] for wid in self.gpu_worker_ids
                ]
                gpu_cost_max = max(gpu_costs) if gpu_costs else 0.0
                gpu_cost_sum = sum(gpu_costs) if gpu_costs else 0.0
                merged_plans = dict(acc_plans)
                merged_plans.update(cpu_plans)
                results.append(
                    (
                        gpu_cost_max,
                        gpu_cost_sum,
                        float(cpu_load_cost + cpu_load_cost_extra),
                        tuple(current_states),
                        merged_plans,
                    )
                )
                return

            worker_id, node_id = assign_key[idx]
            worker_idx = self.worker_index[worker_id]
            state = current_states[worker_idx]

            for (
                node_cost,
                node_cpu_cost,
                updated_state,
                plan_map,
                exit_window,
            ) in self._execute_node(node_id, state, window):
                current_states[worker_idx] = updated_state

                new_worker_costs = list(worker_costs)
                new_worker_costs[worker_idx] += node_cost

                merged_plans = dict(acc_plans)
                merged_plans.update(plan_map)

                dfs(
                    idx + 1,
                    current_states,
                    new_worker_costs,
                    merged_plans,
                    cpu_load_cost + node_cpu_cost,
                    exit_window,
                )

                current_states[worker_idx] = state

        dfs(
            0,
            list(worker_states),
            [0.0 for _ in self.worker_ids],
            {},
            0.0,
            tuple(),
        )
        results_tuple = tuple(results)
        self._assignment_outcomes_cache[cache_key] = results_tuple
        yield from results_tuple

    # === LLM operator on a GPU worker: all execution outcomes ===

    def _execute_node(
        self,
        node_id: str,
        state: WorkerState,
        enter_window: Tuple[int, ...],
    ) -> Iterable[
        tuple[
            float,
            float,
            WorkerState,
            Dict[tuple[str, str], QueryPlanChoice],
            Tuple[int, ...],
        ]
    ]:
        """The ways an LLM operator can run on a GPU worker: one outcome per plan combination of its own
        SQL queries. CPU operators never reach here (``_apply_cpu_load`` charges them)."""
        node = self.graph.nodes[node_id]
        parents = tuple(self.dependencies.get(node_id, []))

        worker_id = self._worker_id_by_idx[state.worker_idx]

        exec_cost = self._exec_cost_cached(node_id, worker_id)
        model_cost = self._model_init_cost_cached(node_id, state.last_model_id)
        bonus_multiplier = self._llm_bonus_cached(node_id, state.last_node_id, parents)
        if bonus_multiplier <= 0:
            bonus_multiplier = 1.0

        # LLM cost and cpu load cost are accumulated separately.
        base_cost = exec_cost * bonus_multiplier + model_cost
        new_state = WorkerState(
            worker_idx=state.worker_idx,
            last_model_id=self._model_to_id(llm_model_key(node), fallback=state.last_model_id),
            last_node_id=self._node_id_to_int[node.id],
        )
        queries = getattr(node, "db_queries", []) or []
        if not queries:
            yield base_cost, 0.0, new_state, {}, enter_window
            return

        options = self._query_plan_options(node, enter_window)
        for query_cost, exit_window, plan_seq in options:
            plan_map = {(node.id, q_name): choice for q_name, choice in plan_seq}
            yield base_cost, query_cost, new_state, plan_map, exit_window

    # === DB queries: iterate over plan combinations (currently one query per node); the window is valid only within an epoch ===

    def _query_plan_options(
        self,
        node: Node,
        enter_window: Tuple[int, ...],
    ) -> Tuple[
        Tuple[float, Tuple[int, ...], Tuple[Tuple[str, QueryPlanChoice], ...]],
        ...,
    ]:
        cache_key = (self._node_id_to_int[node.id], enter_window)
        if cache_key in self._query_plan_cache:
            return self._query_plan_cache[cache_key]

        queries = list(getattr(node, "db_queries", []) or [])
        if not queries:
            # No DB query: query cost is 0 and the window is unchanged
            self._query_plan_cache[cache_key] = ((0.0, enter_window, tuple()),)
            return self._query_plan_cache[cache_key]
        # Each DB node currently has one query; with more, plan combinations multiply in declaration order without enumerating orders.
        outcomes: List[
            Tuple[float, Tuple[int, ...], Tuple[Tuple[str, QueryPlanChoice], ...]]
        ] = [(0.0, enter_window, tuple())]
        for query in queries:
            choices = self.plan_choices.get((node.id, query.name), ())
            if not choices:
                choices = (self._fallback_choice,)
            next_outcomes: List[
                Tuple[float, Tuple[int, ...], Tuple[Tuple[str, QueryPlanChoice], ...]]
            ] = []
            for base_cost, window, plan_seq in outcomes:
                for choice in choices:
                    q_cost = self._query_cost(window, choice) * self._node_weights.get(node.id, 1.0)
                    next_window = self._append_window(window, node.id, query.name, choice)
                    next_outcomes.append(
                        (base_cost + q_cost, next_window, plan_seq + ((query.name, choice),))
                    )
            outcomes = next_outcomes

        results = tuple(outcomes)
        self._query_plan_cache[cache_key] = results
        return results

    def _query_cost(
        self,
        window: Tuple[int, ...],
        choice: QueryPlanChoice,
    ) -> float:
        base = self._plan_base_cost(choice)
        return base * self.cache_multiplier_fn(self._window_signatures(window), choice)

    def _append_window(
        self,
        window: Tuple[int, ...],
        node_id: str,
        query_name: str,
        choice: QueryPlanChoice,
    ) -> Tuple[int, ...]:
        if self.window_size <= 0:
            return window
        sig_id = self._signature_id(node_id, query_name, choice)
        if not window:
            if self.window_size == 1:
                return (sig_id,)
            return (self._none_id,) * (self.window_size - 1) + (sig_id,)
        new_window = window + (sig_id,)
        if len(new_window) > self.window_size:
            new_window = new_window[-self.window_size :]
        return new_window

    def _batch_gpu_depths(self, gpu_nodes: Sequence[str]) -> Dict[str, int]:
        """Compute the topological depth (root = 0) within the GPU subgraph selected this epoch."""
        if not gpu_nodes:
            return {}
        selected_list = list(gpu_nodes)
        selected = set(selected_list)
        indeg: Dict[str, int] = {nid: 0 for nid in selected_list}
        children: Dict[str, List[str]] = {nid: [] for nid in selected_list}
        for nid in selected_list:
            for parent in self._gpu_proj_parents.get(nid, ()):
                if parent not in selected:
                    continue
                indeg[nid] += 1
                children[parent].append(nid)

        queue = [nid for nid in selected_list if indeg[nid] == 0]
        depths: Dict[str, int] = {nid: 0 for nid in queue}
        while queue:
            nid = queue.pop(0)
            base = depths.get(nid, 0)
            for child in children.get(nid, []):
                depths[child] = max(depths.get(child, 0), base + 1)
                indeg[child] -= 1
                if indeg[child] == 0:
                    queue.append(child)
        for nid in selected_list:
            depths.setdefault(nid, 0)
        return depths

    def _batch_gpu_depth_penalty(
        self, gpu_nodes: Sequence[str], gpu_depths: Mapping[str, int] | None = None
    ) -> float:
        """Compute the penalty from the depth of the GPU subgraph selected this epoch."""
        if self._gpu_depth_cost_weight <= 0 or not gpu_nodes:
            return 0.0
        depths = gpu_depths if gpu_depths is not None else self._batch_gpu_depths(gpu_nodes)
        total_depth = sum(depths.get(nid, 0) for nid in gpu_nodes)
        return self._gpu_depth_cost_weight * float(total_depth)

    def _apply_cpu_load(
        self,
        cpu_nodes: Sequence[str],
        enter_window: Tuple[int, ...],
    ) -> Tuple[float, Dict[tuple[str, str], QueryPlanChoice]]:
        """Accumulate load cost in the fixed CPU order (DB plan + HTTP sleep + measured processor latency); the window is valid only within an epoch."""
        if not cpu_nodes:
            return 0.0, {}
        window = enter_window
        total_cost = 0.0
        plan_map: Dict[tuple[str, str], QueryPlanChoice] = {}
        for node_id in cpu_nodes:
            node = self.graph.nodes[node_id]
            fixed = self._fixed_cpu_cost(node)
            if fixed is not None:
                total_cost += fixed
                continue
            if not getattr(node, "db_queries", None):
                continue
            options = self._query_plan_options(node, window)
            best_cost = float("inf")
            best_window = window
            best_seq: Tuple[Tuple[str, QueryPlanChoice], ...] = tuple()
            for cost, exit_window, plan_seq in options:
                if cost < best_cost:
                    best_cost = cost
                    best_window = exit_window
                    best_seq = plan_seq
            if best_cost == float("inf"):
                continue
            total_cost += float(best_cost)
            for q_name, choice in best_seq:
                plan_map[(node.id, q_name)] = choice
            window = best_window
        return total_cost, plan_map

    def _fixed_cpu_cost(self, node: Node) -> float | None:
        """Profiled (or declared) latency of an HTTP / processor node; None for DB nodes."""
        weight = self._node_weights.get(node.id, 1.0)
        if node.engine == "http":
            return http_cost(node, self._http_latency_s) * weight
        if node.type == "processor":
            return self._processor_latency_s.get(node.id, 0.0) * weight
        return None

    def _order_cpu_nodes_by_parent_depth(
        self, cpu_nodes: Sequence[str], gpu_depths: Mapping[str, int]
    ) -> List[str]:
        if not cpu_nodes or not gpu_depths:
            return list(cpu_nodes)

        def key(node_id: str) -> Tuple[bool, int]:
            node = self.graph.nodes.get(node_id)
            parent = None
            if node is not None and isinstance(node.raw, dict):
                parent = node.raw.get("parent")
            depth = gpu_depths.get(parent) if parent is not None else None
            return (depth is None, depth or 0)

        return sorted(cpu_nodes, key=key)

    # === Id mapping & window/signature helpers ===

    def _model_to_id(self, model: str | None, fallback: int | None = None) -> int:
        if model is None:
            return self._none_id if fallback is None else fallback
        return self._model_to_int.get(model, self._none_id if fallback is None else fallback)

    def _model_from_id(self, model_id: int) -> str | None:
        if model_id == self._none_id:
            return None
        if 0 <= model_id < len(self._model_int_to_name):
            return self._model_int_to_name[model_id]
        return None

    def _node_from_id(self, node_id: int) -> str | None:
        if node_id == self._none_id:
            return None
        if 0 <= node_id < len(self._node_int_to_id):
            return self._node_int_to_id[node_id]
        return None

    def _signature_id(self, node_id: str, query_name: str, choice: QueryPlanChoice) -> int:
        fp_tuple: Tuple[Tuple[int, int], ...] = tuple(
            sorted(
                (self._fp_to_int.get(k, self._none_id), int(v))
                for k, v in (choice.footprints or {}).items()
            )
        )
        key = (
            self._node_id_to_int[node_id],
            self._query_to_int.get(query_name, self._none_id),
            self._plan_to_int.get(choice.plan_id, self._none_id),
            fp_tuple,
        )
        cached = self._signature_to_id.get(key)
        if cached is not None:
            return cached
        sig = QuerySignature(
            node_id=node_id,
            query_name=query_name,
            plan_id=choice.plan_id,
            footprints=tuple(sorted((choice.footprints or {}).items())),
        )
        sig_id = len(self._id_to_signature)
        self._signature_to_id[key] = sig_id
        self._id_to_signature.append(sig)
        return sig_id

    def _window_signatures(self, window: Tuple[int, ...]) -> Tuple[QuerySignature, ...]:
        cached = self._window_sig_cache.get(window)
        if cached is not None:
            return cached
        sigs = tuple(self._id_to_signature[sig_id] for sig_id in window if sig_id != self._none_id)
        self._window_sig_cache[window] = sigs
        return sigs

    def _project_gpu_parents(self, topo: Sequence[str]) -> Dict[str, Tuple[str, ...]]:
        """LLM operator -> its LLM predecessors in the projected DAG (direct, or through CPU-only chains)."""
        node_set = set(self.node_ids)
        reach: Dict[str, Set[str]] = {}  # CPU node -> LLM operators that reach it through CPU-only paths
        proj: Dict[str, Tuple[str, ...]] = {}
        for nid in topo:
            if nid not in node_set:
                continue
            acc: Set[str] = set()
            for parent in self.dependencies.get(nid, ()):
                if parent not in node_set:
                    continue
                if self._is_gpu_node(parent):
                    acc.add(parent)
                else:
                    acc |= reach.get(parent, set())
            if self._is_gpu_node(nid):
                proj[nid] = tuple(sorted(acc, key=self.node_index.__getitem__))
            else:
                reach[nid] = acc
        return proj

    def _build_gpu_parents_mask(self) -> Tuple[int, ...]:
        """GPU-parent masks: projected LLM parents for LLM operators, direct LLM parents for CPU ones."""
        direct = self._build_parents_mask(self.dependencies, gpu_only=True)
        masks = list(direct)
        for nid, parents in self._gpu_proj_parents.items():
            mask = 0
            for parent in parents:
                mask |= 1 << self.node_index[parent]
            masks[self.node_index[nid]] = mask
        return tuple(masks)

    def _build_parents_mask(
        self, deps: Mapping[str, Sequence[str]], gpu_only: bool = False
    ) -> Tuple[int, ...]:
        masks = [0] * len(self.node_ids)
        for nid, idx in self.node_index.items():
            mask = 0
            for parent in deps.get(nid, []):
                if parent not in self.node_index:
                    continue
                if gpu_only and not self._is_gpu_node(parent):
                    continue
                pidx = self.node_index[parent]
                mask |= 1 << pidx
            masks[idx] = mask
        return tuple(masks)

    # Per-instance caches (plain dicts owned by the solver; nothing outlives it).
    def _exec_cost_cached(self, node_id: str, worker_id: str) -> float:
        key = (node_id, worker_id)
        value = self._exec_cost_memo.get(key)
        if value is None:
            value = float(self.exec_cost_fn(self.graph.nodes[node_id], self.workers[worker_id]))
            self._exec_cost_memo[key] = value
        return value

    def _model_init_cost_cached(self, node_id: str, last_model_id: int) -> float:
        key = (node_id, last_model_id)
        value = self._model_init_memo.get(key)
        if value is None:
            node = self.graph.nodes[node_id]
            value = float(self.model_init_cost_fn(node, self._model_from_id(last_model_id)))
            self._model_init_memo[key] = value
        return value

    def _llm_bonus_cached(
        self,
        node_id: str,
        last_node_id: int,
        parents: Tuple[str, ...],
    ) -> float:
        key = (node_id, last_node_id, parents)
        value = self._llm_bonus_memo.get(key)
        if value is None:
            node = self.graph.nodes[node_id]
            last_node = self._node_from_id(last_node_id)
            if last_node is not None and llm_model_key(self.graph.nodes[last_node]) != llm_model_key(node):
                # Lineage (prefix reuse) needs the model resident on the worker: the worker's resident model
                # is the model of its last operator, so a different model means an evicted engine, no discount.
                value = 1.0
            else:
                value = float(self.llm_cache_bonus_fn(node, last_node, parents))
            self._llm_bonus_memo[key] = value
        return value

    # === Worker symmetry elimination ===

    def _canonical_worker_states(
        self,
        worker_states: Tuple[WorkerState, ...],
    ) -> Tuple[Tuple[Tuple, ...], Tuple[int, ...]]:
        """Return ``(canon_sigs, perm)``.

        ``canon_sigs`` is the sequence of ``_worker_signature`` values
        sorted ascending; we deliberately drop the ``worker_idx`` field
        of ``WorkerState`` because two callers that differ only by a
        permutation of equivalent workers carry identical signature
        multisets and should share the memo entry.

        ``perm[canonical_idx] = original_idx`` lets callers translate a
        cached schedule (whose worker references are stored as canonical
        indices) back to their own ``worker_id_by_idx`` view.
        """
        cached = self._canonical_cache.get(worker_states)
        if cached is not None:
            return cached
        indexed = [
            (self._worker_signature(i, ws), i)
            for i, ws in enumerate(worker_states)
        ]
        indexed.sort(key=lambda x: (x[0], x[1]))
        canon_sigs = tuple(t[0] for t in indexed)
        perm = tuple(t[1] for t in indexed)
        self._canonical_cache[worker_states] = (canon_sigs, perm)
        return canon_sigs, perm

    def _canonical_slot_states(
        self,
        worker_states: Tuple[WorkerState, ...],
        perm: Tuple[int, ...],
    ) -> Tuple[Tuple[WorkerState, ...], Tuple[int, ...]]:
        """Re-seat the sorted (canonical) worker states into worker slots.

        Rank ``r`` of the sorted signatures goes to the ``j``-th lowest worker index of its
        (kind, capacity) group, ``j`` being its position within that group (signatures sort by
        kind and capacity first, so a group is a contiguous rank range). The result depends
        only on the canonical key. Returns ``(slot_states, slot_to_rank)``.
        """
        cached = self._slot_cache.get(worker_states)
        if cached is not None:
            return cached
        groups: Dict[Tuple, List[int]] = {}
        for i in range(len(worker_states)):
            w = self.workers[self._worker_id_by_idx[i]]
            groups.setdefault((w.kind, float(w.capacity)), []).append(i)
        group_pos: Dict[Tuple, int] = {}
        slot_states: List[WorkerState | None] = [None] * len(worker_states)
        slot_to_rank = [0] * len(worker_states)
        for rank, orig in enumerate(perm):
            w = self.workers[self._worker_id_by_idx[orig]]
            g = (w.kind, float(w.capacity))
            j = group_pos.get(g, 0)
            group_pos[g] = j + 1
            slot = groups[g][j]
            st = worker_states[orig]
            slot_states[slot] = WorkerState(worker_idx=slot, last_model_id=st.last_model_id, last_node_id=st.last_node_id)
            slot_to_rank[slot] = rank
        result = (tuple(slot_states), tuple(slot_to_rank))  # type: ignore[arg-type]
        self._slot_cache[worker_states] = result
        return result

    def _worker_signature(self, worker_idx: int, state: WorkerState) -> Tuple:
        worker = self.workers[self._worker_id_by_idx[worker_idx]]
        return (
            worker.kind,
            float(worker.capacity),
            state.last_model_id,
            state.last_node_id,
        )

    def _dedup_worker_assignments(
        self,
        assignments: List[List[tuple[str, str]]],
        worker_states: Tuple[WorkerState, ...],
    ) -> List[List[tuple[str, str]]]:
        """Eliminate symmetric mappings among isomorphic workers to reduce duplicate assignments."""
        seen: Set[Tuple] = set()
        uniq: List[List[tuple[str, str]]] = []
        for assign in assignments:
            key = self._assignment_signature(assign, worker_states)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(assign)
        return uniq

    def _assignment_signature(
        self, assign: List[tuple[str, str]], worker_states: Tuple[WorkerState, ...]
    ) -> Tuple:
        buckets: Dict[Tuple, List[str]] = {}
        for wid, node_id in assign:
            idx = self.worker_index[wid]
            sig = self._worker_signature(idx, worker_states[idx])
            buckets.setdefault(sig, []).append(node_id)
        items = []
        for sig, nodes in buckets.items():
            items.append((sig, tuple(sorted(nodes))))
        items.sort(key=lambda x: x[0])
        return tuple(items)

    # === GPU batch enumeration ===

    def _enumerate_gpu_batches(self, done_mask: int) -> List[List[str]]:
        """Enumerate feasible GPU-side subgraphs for this epoch (bounded by the GPU count; may be empty)."""
        max_gpu = max(1, len(self.gpu_worker_ids))
        pending = [
            node_id
            for node_id in self.node_ids
            if not self._is_done(done_mask, node_id) and self._is_gpu_node(node_id)
        ]
        if not pending:
            return [[]]

        # Topologically sort the GPU subgraph first so parents come first and enumeration yields only dependency closures.
        pending_list = list(pending)
        pending_set = set(pending_list)
        in_deg = {nid: 0 for nid in pending_list}
        for nid in pending_list:
            for parent in self._gpu_proj_parents.get(nid, ()):
                if parent in pending_set:
                    in_deg[nid] += 1
        queue = [nid for nid in pending_list if in_deg[nid] == 0]
        topo: List[str] = []
        while queue:
            nid = queue.pop(0)
            topo.append(nid)
            for child in pending_list:
                if nid in self._gpu_proj_parents.get(child, ()):
                    in_deg[child] -= 1
                    if in_deg[child] == 0:
                        queue.append(child)
        if len(topo) != len(pending_set):
            # On cycles or bad dependencies, fall back to the original order to avoid crashing.
            topo = pending_list

        target = min(max_gpu, len(pending))
        min_r = 1
        max_r = min(max_gpu, len(pending))
        if self.enable_batch_shape_pruning:
            min_r = max(1, target - self.gpu_batch_slack)
            max_r = target

        results: List[List[str]] = [[]]

        def dfs(idx: int, selected: List[str], selected_mask: int) -> None:
            if idx >= len(topo):
                size = len(selected)
                if size >= min_r and size <= max_r:
                    results.append(list(selected))
                return

            # Skip the current node
            dfs(idx + 1, selected, selected_mask)

            # Try selecting the current node (its predecessors must be done or already selected)
            if len(selected) >= max_r:
                return
            node_id = topo[idx]
            node_idx = self.node_index[node_id]
            gpu_parents_mask = self._gpu_parents_mask[node_idx]
            if gpu_parents_mask & ~(done_mask | selected_mask):
                dfs(idx + 1, selected, selected_mask)
                return

            selected.append(node_id)
            dfs(idx + 1, selected, selected_mask | (1 << node_idx))
            selected.pop()

        dfs(0, [], 0)
        if pending and len(results) == 1 and results[0] == []:
            print("[DP] Warning: GPU batch enumeration empty despite pending nodes:", pending)
        return results

    def _auto_cpu_batch(self, done_mask: int, gpu_nodes: Sequence[str]) -> List[str]:
        """Fill in the CPU nodes this epoch needs, ignoring capacity and cost."""
        if not self._db_node_ids:
            return []
        batch_mask = done_mask
        for node_id in gpu_nodes:
            batch_mask |= 1 << self.node_index[node_id]

        needed = self._cpu_needed_for_gpu(gpu_nodes)
        needed = self._expand_cpu_parents(needed) | self._cpu_sink_closure
        pending = {
            nid
            for nid in self._db_node_ids
            if not self._is_done(done_mask, nid) and nid in needed
        }
        if not pending:
            return []

        selected: List[str] = []
        progressed = True
        while progressed:
            progressed = False
            for nid in self._db_topo_order:
                if nid not in pending:
                    continue
                idx = self.node_index[nid]
                pmask = self._parents_mask[idx]
                if pmask & ~batch_mask:
                    continue
                selected.append(nid)
                pending.remove(nid)
                batch_mask |= 1 << idx
                progressed = True
        return selected

    def _cpu_needed_for_gpu(self, gpu_nodes: Sequence[str]) -> Set[str]:
        if not gpu_nodes:
            return set()
        needed: Set[str] = set()
        stack = list(gpu_nodes)
        visited: Set[str] = set()
        while stack:
            node_id = stack.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            for parent in self.dependencies.get(node_id, ()):
                if parent not in visited:
                    stack.append(parent)
                if parent in self._db_node_ids:
                    needed.add(parent)
        return needed

    def _expand_cpu_parents(self, cpu_nodes: Set[str]) -> Set[str]:
        if not cpu_nodes:
            return set()
        expanded = set(cpu_nodes)
        stack = list(cpu_nodes)
        while stack:
            node_id = stack.pop()
            for parent in self.dependencies.get(node_id, ()):
                if parent in self._db_node_ids and parent not in expanded:
                    expanded.add(parent)
                    stack.append(parent)
        return expanded

    def _min_plan_cost(self, node: Node) -> float:
        """Sum over the node's queries of the cheapest plan's base cost."""
        total = 0.0
        for query in getattr(node, "db_queries", ()) or ():
            choices = self.plan_choices.get((node.id, query.name)) or (self._fallback_choice,)
            total += min(self._plan_base_cost(choice) for choice in choices)
        return total * self._node_weights.get(node.id, 1.0)

    def _cpu_cost_estimate(self, node_id: str) -> float:
        """Estimate a CPU node's cost (profiled latency for HTTP/processor; sum of each query's cheapest plan for DB)."""
        cost = self._cpu_cost_cache.get(node_id)
        if cost is None:
            node = self.graph.nodes[node_id]
            cost = self._fixed_cpu_cost(node)
            if cost is None:
                cost = self._min_plan_cost(node)
            self._cpu_cost_cache[node_id] = cost
        return cost

    def _cpu_assignments(self, cpu_nodes: Sequence[str]) -> List[tuple[str, str]]:
        """Map CPU nodes to their allowed workers (isolated by resource class, see node_worker_options),
        balancing estimated load across those workers."""
        if not cpu_nodes:
            return []
        workers = tuple(self.cpu_worker_ids or self.worker_ids)
        if not workers:
            return []
        load: Dict[str, float] = {}
        count: Dict[str, int] = {}
        seq: List[tuple[str, str]] = []
        for node_id in cpu_nodes:
            eligible = self._cpu_eligible_cache.get(node_id)
            if eligible is None:
                allowed = self.node_worker_options.get(node_id, workers)
                eligible = tuple(w for w in workers if w in allowed) or workers
                self._cpu_eligible_cache[node_id] = eligible
            # Least estimated load; ties (e.g. no cost estimates) fall back to round-robin
            # (``min`` keeps the first of equal keys, i.e. worker order).
            wid = min(eligible, key=lambda w: (load.get(w, 0.0), count.get(w, 0)))
            load[wid] = load.get(wid, 0.0) + self._cpu_cost_estimate(node_id)
            count[wid] = count.get(wid, 0) + 1
            seq.append((wid, node_id))
        return seq

    def _naive_cpu_cost(self, gpu_nodes: Sequence[str]) -> float:
        if not gpu_nodes:
            return 0.0
        return float(sum(self._cpu_dep_counts.get(node_id, 0) for node_id in gpu_nodes))

    # === Worker assignment (GPU) ===
    def _gpu_assignments(
        self,
        gpu_nodes: Sequence[str],
    ) -> Iterable[List[tuple[str, str]]]:
        """All mappings of GPU nodes to GPU workers (at most one LLM node per worker)."""
        if not gpu_nodes:
            return [[]]

        results: List[List[tuple[str, str]]] = []

        def dfs(idx: int, used: Set[str], current: List[tuple[str, str]]) -> None:
            if idx >= len(gpu_nodes):
                results.append(list(current))
                return
            node_id = gpu_nodes[idx]
            allowed = self.node_worker_options.get(node_id, self.gpu_worker_ids)
            for wid in self.gpu_worker_ids:
                if wid not in allowed:
                    continue
                if wid in used:
                    continue
                used.add(wid)
                current.append((wid, node_id))
                dfs(idx + 1, used, current)
                current.pop()
                used.remove(wid)

        dfs(0, set(), [])
        return results

    # === Helpers ===

    def _batch_feasible(self, nodes: Set[str], done_mask: int) -> bool:
        """Check whether a set of nodes in one epoch satisfies dependencies (parents done or in the same batch)."""
        batch_mask = done_mask
        for node_id in nodes:
            batch_mask |= 1 << self.node_index[node_id]
        for node_id in nodes:
            idx = self.node_index[node_id]
            pmask = self._parents_mask[idx]
            if pmask & ~batch_mask:
                return False
        return True

    def _is_done(self, done_mask: int, node_id: str) -> bool:
        idx = self.node_index[node_id]
        return bool(done_mask & (1 << idx))

    def _is_gpu_node(self, node_id: str) -> bool:
        node = self.graph.nodes[node_id]
        return is_llm_engine(node.engine)
