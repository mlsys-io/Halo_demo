from __future__ import annotations

from typing import Any, Dict, List, MutableMapping, Sequence, Set

from ..loops import build_loop_plan, exit_holds
from ..models import ExecutionPlan, ExecutionTask, GraphSpec, is_llm_engine, llm_model_key
from ..monitoring import ProgressMonitor, start_progress_monitor
from .base import BaseGraphProcessor, count_progress_nodes, is_progress_node

class SerialGraphProcessor(BaseGraphProcessor):
    """Serial execution: run the DAG context by context (no multiprocessing or batching)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def run(
        self,
        plan: ExecutionPlan,
        graph: GraphSpec,
        initial_inputs: MutableMapping[str, Any],
    ) -> Dict[str, Any]:
        results = self.run_batch(plan, graph, [initial_inputs])
        return results[0] if results else {}

    def run_batch(
        self,
        plan: ExecutionPlan,
        graph: GraphSpec,
        initial_inputs_list: Sequence[MutableMapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not initial_inputs_list:
            return []
        self._begin_batch(plan)
        progress_monitor = start_progress_monitor(
            graph.name,
            total_units=len(initial_inputs_list) * count_progress_nodes(plan, graph),
        )
        try:
            contexts = []
            total_inputs = len(initial_inputs_list)
            for i, inputs in enumerate(initial_inputs_list):
                print(f"[91mProcessing input {i + 1}/{total_inputs}[0m")
                ctx = dict(inputs)
                final_ctx = self._run_single(plan, graph, ctx, progress_monitor)
                contexts.append(final_ctx)
            return contexts
        finally:
            if progress_monitor:
                progress_monitor.stop()

    def _run_single(
        self,
        plan: ExecutionPlan,
        graph: GraphSpec,
        context: Dict[str, Any],
        progress_monitor: ProgressMonitor | None,
    ) -> Dict[str, Any]:
        tasks_by_id: Dict[str, ExecutionTask] = {task.node_id: task for task in plan.tasks}
        plan_order: Dict[str, int] = {task.node_id: idx for idx, task in enumerate(plan.tasks)}
        dependencies: Dict[str, Set[str]] = {
            task.node_id: set(task.dependencies) for task in plan.tasks
        }
        dependents: Dict[str, List[str]] = {}
        for task in plan.tasks:
            for dep in task.dependencies:
                dependents.setdefault(dep, []).append(task.node_id)

        ready: List[str] = sorted(
            [node_id for node_id, deps in dependencies.items() if not deps],
            key=lambda nid: plan_order.get(nid, 0),
        )
        completed: Set[str] = set()
        # Early-exit loops (halo.loops): once the exit test holds after iteration i, the operators
        # of later iterations are completed without running, as soon as iteration i is complete.
        loop_plan = build_loop_plan(graph, tasks_by_id)
        exit_iter: Dict[str, int] = {}

        def skipped(nid: str) -> bool:
            info = loop_plan.node_iter.get(nid) if loop_plan else None
            return bool(info and exit_iter.get(info[0], info[1]) < info[1])

        def skip_ready(nid: str) -> bool:
            lid, _ = loop_plan.node_iter[nid]
            return all(n in completed for n in loop_plan.iter_nodes[(lid, exit_iter[lid])])

        while ready:
            pick = next((nid for nid in ready if not skipped(nid) or skip_ready(nid)), None)
            if pick is None:
                raise RuntimeError("Graph execution stalled on skipped loop operators.")
            ready.remove(pick)
            node_id = pick
            node = graph.nodes.get(node_id)
            if node is None:
                raise RuntimeError(f"Node '{node_id}' not found in graph.")

            if skipped(node_id):
                completed.add(node_id)
                for child in dependents.get(node_id, []):
                    deps = dependencies[child]
                    deps.discard(node_id)
                    if not deps and child not in completed and child not in ready:
                        ready.append(child)
                ready.sort(key=lambda nid: plan_order.get(nid, 0))
                if progress_monitor and is_progress_node(node):
                    progress_monitor.record(1)
                continue

            if node.type == "input":
                outputs: Dict[str, Any] = {}
                for name in node.outputs:
                    if name not in context:
                        raise RuntimeError(f"Input node '{node.id}' missing initial value for output '{name}'.")
                    outputs[name] = context[name]
                stats: Dict[str, Any] = {}
            elif node.type == "processor":
                outputs = self.processor_executor.execute(node, context)
                stats = self.processor_executor.consume_stats()
            elif is_llm_engine(node.engine):
                node_model = llm_model_key(node) or ""
                if node_model and self.current_model != node_model:
                    # Switch model (or engine): clear cache and update tracker.
                    # The engine provider will lazy-load the new model on next use.
                    self.engine_provider.clear_cache()
                    self.current_model = node_model

                outputs = self.vllm_executor.execute(node, context)
                stats = self.vllm_executor.consume_stats()
            elif node.engine == "db":
                outputs = self.db_node_executor.execute(node, context)
                stats = self.db_node_executor.consume_stats()
            elif node.engine == "http":
                outputs = self.http_executor.execute(node, context)
                stats = self.http_executor.consume_stats()
            elif node.engine == "noop":
                outputs = {name: context.get(name) for name in node.outputs}
                stats = {}
            else:
                raise RuntimeError(f"Unsupported node: engine={node.engine}, type={node.type}")
            self._record_worker_metrics(stats)

            if outputs:
                context.update(outputs)
            completed.add(node_id)
            if loop_plan is not None and node_id in loop_plan.exits:
                lid, it, spec = loop_plan.exits[node_id]
                if lid not in exit_iter and exit_holds(spec, context):
                    exit_iter[lid] = it
            if progress_monitor and is_progress_node(node):
                progress_monitor.record(1)

            for child in dependents.get(node_id, []):
                deps = dependencies[child]
                deps.discard(node_id)
                if not deps and child not in completed and child not in ready:
                    ready.append(child)
            ready.sort(key=lambda nid: plan_order.get(nid, 0))

        if len(completed) != len(tasks_by_id):
            missing = set(tasks_by_id) - completed
            raise RuntimeError(f"Graph execution incomplete; missing nodes: {missing}")

        return context
