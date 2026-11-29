from __future__ import annotations

import itertools
import logging
import math
import multiprocessing as mp
import os
import threading
import time
from collections import defaultdict, deque
import queue
import heapq
from typing import Any, Callable, Deque, Dict, List, Mapping, MutableMapping, Sequence, Set

from .. import lifespan, metrics
from ..db import (
    DefaultDatabaseExecutor,
    make_peer_postgres_executor,
)
from ..executor import BatchMemo
from ..gpu_auto import auto_min_room, auto_window_instances, gpu_auto_enabled
from .. import lineage as _lin
from ..loops import build_loop_plan, exit_holds
from ..models import ExecutionPlan, ExecutionTask, GraphSpec, is_llm_engine, llm_model_key
from ..monitoring import ProgressMonitor, start_progress_monitor
from ..planfaith import pf_strict_enabled, plan_faithful_enabled, worker_sequences
from ..steal import ServiceEstimator, committed_floor, join_allowed, keeps_serving, terminal_join, load_blocks, returned_may_take, gpu_window as resolve_gpu_window, min_shrunk_batch, running_phase_factor, steal_blocked_enabled, steal_gain, steal_margin, stealer_window, tail_steal_enabled
from ..worker import (
    ResultMessage,
    TaskMessage,
    cpu_worker_loop,
    engine_config,
    with_gpu_streaming,
    worker_process_loop,
)
from .base import count_progress_nodes, is_progress_node

LOGGER = logging.getLogger(__name__)
_RED = "\033[31m"
_RESET = "\033[0m"

# Sent through ``mp.Queue``, i.e. pickled: compared by value, since an ``object()``
# sentinel comes back as a different instance and the bridge would never stop.
_BRIDGE_STOP = "__halo_gpu_bridge_stop__"


def _gpu_result_bridge(
    src: "mp.Queue[ResultMessage]",
    dst: "queue.SimpleQueue[ResultMessage]",
) -> None:
    """Forward GPU-worker results from ``mp.Queue`` to the in-process queue."""
    while True:
        try:
            msg = src.get()
        except (EOFError, OSError):
            return
        if isinstance(msg, str) and msg == _BRIDGE_STOP:
            return
        dst.put(msg)


_LIVENESS_POLL_S = 1.0


def _drain_raw_queue(raw: Any, busy: Callable[[], bool], timeout: float) -> None:
    """Let a writer blocked on a full pipe of ``raw`` (an ``mp.SimpleQueue`` whose reader, a GPU
    worker, is gone) finish, by discarding what is in the pipe, for at most ``timeout`` seconds.

    ``busy()`` tells whether a write may still be pending. The bytes are discarded raw (the dead
    reader may have consumed half a message). If the writer is still stuck at the deadline, the
    parent's read end is closed, which makes the pending write fail with a broken pipe.
    """
    import select

    reader = getattr(raw, "_reader", None)
    try:
        fd = reader.fileno() if reader is not None else None
    except Exception:
        fd = None
    deadline = time.monotonic() + timeout
    while busy() and time.monotonic() < deadline:
        if fd is None:
            time.sleep(0.05)
            continue
        try:
            ready, _, _ = select.select([fd], [], [], 0.05)
            if ready and not os.read(fd, 1 << 20):
                break
        except (OSError, ValueError):
            break
    if busy() and reader is not None:
        try:
            reader.close()
        except Exception:
            pass


def _writer_pending(raw: Any) -> Callable[[], bool]:
    """``busy`` predicate for a queue written from the calling process's own threads: a write in
    progress holds the queue's write lock."""
    lock = getattr(raw, "_wlock", None)

    def busy() -> bool:
        if lock is None:
            return False
        if lock.acquire(False):
            lock.release()
            return False
        return True

    return busy


def _close_raw_queue(raw: Any) -> None:
    try:
        raw.close()
    except Exception:
        pass


class _AsyncTaskQueue:
    """Task queue of a GPU worker whose ``put`` never blocks the coordinator.

    ``mp.SimpleQueue.put`` pickles the message and writes it to a pipe with a 64 KiB
    buffer. A blocking-mode GPU worker reads its pipe only between micro-batches, so
    handing it a message larger than the buffer while it generates would stall the whole
    scheduling loop (every other worker included) until its current batch ends. This
    wrapper queues messages in process and lets a background thread do the blocking
    write, in order. The message objects are only read after ``put`` (the scheduler
    replaces, never mutates, the values it slices out of a context).

    A message that cannot be sent (serialization or pipe error) is reported to the
    coordinator through ``errors`` (the unified result queue) as a fatal error
    ``ResultMessage`` for that task's node and contexts, so the batch fails exactly as a
    synchronous send would; and the coordinator checks :meth:`is_alive` while it waits.
    """

    def __init__(self, queue_: Any, name: str, errors: Any = None) -> None:
        self._queue = queue_
        self._name = name
        self._errors = errors
        self._buffer: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._aborted = threading.Event()
        self._thread = threading.Thread(target=self._pump, name=f"halo-send-{name}", daemon=True)
        self._thread.start()

    def put(self, msg: Any) -> None:
        if not self._aborted.is_set():
            self._buffer.put(msg)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _report(self, msg: Any, exc: BaseException) -> None:
        if getattr(msg, "is_stop", False) or self._aborted.is_set():
            LOGGER.warning("Sending to GPU worker %s failed during shutdown: %r", self._name, exc)
            return
        text = f"sending to GPU worker {self._name} failed: {type(exc).__name__}: {exc}"
        LOGGER.error(text)
        if self._errors is not None:
            self._errors.put(
                ResultMessage(
                    node_id=str(getattr(msg, "node_id", "") or "<sender>"),
                    worker_id=self._name,
                    context_indices=list(getattr(msg, "context_indices", None) or []),
                    error=text,
                    fatal=True,
                )
            )

    def _pump(self) -> None:
        msg: Any = None
        try:
            while True:
                msg = self._buffer.get()
                if msg is None or self._aborted.is_set():
                    return
                try:
                    self._queue.put(msg)
                except (OSError, EOFError) as exc:  # the pipe is unusable: nothing after this can be sent
                    self._report(msg, exc)
                    return
                except Exception as exc:  # this message could not be serialized; nothing was written
                    self._report(msg, exc)
                if getattr(msg, "is_stop", False):
                    return
        except BaseException as exc:  # never die silently
            self._report(msg, exc)

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def abort(self, timeout: float = 5.0) -> None:
        """The reader (the GPU worker) is gone: drop unsent messages, unblock a pending write,
        stop the sender thread and close the pipe."""
        self._aborted.set()
        self._buffer.put(None)
        _drain_raw_queue(self._queue, self._thread.is_alive, timeout)
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            LOGGER.warning("Sender thread %s did not exit after abort", self._thread.name)
        else:
            _close_raw_queue(self._queue)


class _ClosedQueue:
    """Stands in for the task queue of a GPU worker that was terminated: messages are dropped."""

    def put(self, msg: Any) -> None:
        return None


def _physical_gpu_device(device: str) -> str:
    """Map a plan device ``cuda:i`` (the i-th GPU this process can see) to the GPU id
    that the worker pins with ``CUDA_VISIBLE_DEVICES`` (``configure_device_env``).

    The two coincide unless the processor was started with ``CUDA_VISIBLE_DEVICES``:
    with ``1,2,3``, ``cuda:0`` must run on GPU 1, not on GPU 0. OpWise already hands
    physical ids to the same worker loop. Non-numeric entries (GPU UUIDs) are left as
    they were.
    """
    if not device.startswith("cuda:"):
        return device
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return device
    try:
        idx = int(device.split(":", 1)[1])
    except ValueError:
        return device
    visible = [part.strip() for part in raw.split(",") if part.strip()]
    if idx >= len(visible):
        raise RuntimeError(f"GPU worker device {device} is not visible: CUDA_VISIBLE_DEVICES={raw!r}")
    physical = visible[idx]
    return f"cuda:{physical}" if physical.isdigit() else device


class WorkerDiedError(RuntimeError):
    """A worker process exited while the batch still had work in flight."""


class MultiProcessGraphProcessor:
    """Multi-process graph processor.

    - The main process:
        * maintains the global context
        * tracks dependency completion (dependencies / dependents)
        * dispatches tasks to worker processes by ExecutionPlan.worker_id
    - Each worker process:
        * GPU workers own their EngineProvider/LLM engine (vLLM / SGLang) cache
          (streaming mode, see worker.GPU_STREAMING_DEFAULT / HALO_GPU_STREAMING: vLLM tasks enter the engine continuously and partial results are returned per instance)
        * CPU workers own the DB executor
    """

    def __init__(
        self,
        engine_kwargs: Dict[str, Any] | None = None,
        db_connect_kwargs: Dict[str, Any] | None = None,
        db_pool_size: int | None = None,
        max_batch_size: int | None = None,
        executor_kwargs: Dict[str, Any] | None = None,
        debug_log: bool = False,
        debug_every: int = 50,
        persistent_workers: bool = False,
        enforce_epoch_barrier: bool = False,
        max_tool_inflight: int | None = None,
        tail_steal: bool | None = None,
        gpu_window: int | None = None,
        plan_faithful: bool | None = None,
    ):
        self.engine_kwargs = engine_kwargs or {}
        # Backpressure: at most this many query instances in flight per CPU (tool)
        # worker; further ready tool tasks wait in the scheduler. None disables it.
        self.max_tool_inflight = None if not max_tool_inflight else max(1, int(max_tool_inflight))
        if max_batch_size is None:
            self.max_batch_size = 32
        else:
            self.max_batch_size = int(max_batch_size)
            if self.max_batch_size <= 0:
                self.max_batch_size = None
        self.executor_kwargs = executor_kwargs or {}
        self.executor_kwargs.setdefault("db_concurrency", 32)
        self.plan_faithful = plan_faithful  # HALO_PLAN_FAITHFUL (halo/planfaith.py): the plan as planned, every scheduler alike
        if plan_faithful_enabled(plan_faithful):
            self.executor_kwargs["db_concurrency"] = 32
        # Size the PG connection pool to at least ``db_concurrency`` so the
        # ThreadPoolExecutor inside DBNodeExecutor doesn't fall back to
        # creating one-off connections (TCP + auth handshake per call).
        if db_connect_kwargs:
            effective_pool = db_pool_size
            db_conc = int(self.executor_kwargs.get("db_concurrency") or 1)
            if effective_pool is None or effective_pool < db_conc:
                effective_pool = max(db_conc, effective_pool or 0)
            self.db_executor_factory = lambda pool=effective_pool, kw=db_connect_kwargs: (
                make_peer_postgres_executor(**kw, pool_size=pool)
            )
        else:
            self.db_executor_factory = DefaultDatabaseExecutor
        self.debug_log = bool(debug_log)
        self.debug_every = max(1, int(debug_every))
        self._persistent_workers = bool(persistent_workers)
        self._worker_state: tuple[Dict[str, Any], Dict[str, Any], "mp.Queue[ResultMessage]", "mp.Queue[ResultMessage]"] | None = None
        self._worker_plan_id: int | None = None
        self._resident_models: Dict[str, str | None] = {}  # GPU worker id -> model it holds after the last batch
        self._worker_lock = threading.Lock()
        self.enforce_epoch_barrier = bool(enforce_epoch_barrier)
        # Opt-in tail work stealing (HALO_TAIL_STEAL=1 or ``tail_steal``): at most ``gpu_window``
        # (HALO_GPU_WINDOW, default 2) micro-batches per GPU worker are queued or running, and a GPU
        # worker whose plan has no LLM work left takes over ready micro-batches of an operator planned
        # on another GPU when that shortens its finish by more than the model load (halo/steal.py).
        self.tail_steal = tail_steal
        self.gpu_window = gpu_window
        # Optional planner object (``GraphOptimizer``) for the steal rule's fallback estimates.
        self.steal_cost_model: Any = None
        self.steal_stats: Dict[str, Any] = {}
        self.pf_stats: Dict[str, Any] = {}
        # Results of template-level operators, shared by all CPU workers for one batch.
        self._batch_memo = BatchMemo()
        # Early-exit loops of the last batch: loop id -> rounds executed by each query instance
        # (the exit iteration + 1, or the bound for an instance that never exited).
        self.loop_rounds: Dict[str, List[int]] = {}

    # ---- Public API ---------------------------------------------------------

    def run(
        self,
        plan: ExecutionPlan,
        graph: GraphSpec,
        initial_inputs: MutableMapping[str, Any],
    ) -> Dict[str, Any]:
        """Execute the given ExecutionPlan and return the final context."""
        final_contexts = self.run_batch(plan, graph, [initial_inputs])
        return final_contexts[0] if final_contexts else {}

    def run_batch(
        self,
        plan: ExecutionPlan,
        graph: GraphSpec,
        initial_inputs_list: Sequence[MutableMapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Execute the ExecutionPlan for a batch and return each query's final context."""
        if not initial_inputs_list:
            return []

        lifespan.mark("run_batch_begin", role="coordinator", n=len(initial_inputs_list))
        contexts: List[Dict[str, Any]] = [dict(inputs) for inputs in initial_inputs_list]
        worker_state: tuple[Dict[str, Any], Dict[str, Any], "queue.SimpleQueue[ResultMessage]", "mp.Queue[ResultMessage]"]
        if self._persistent_workers:
            with self._worker_lock:
                if self._worker_state is None or self._worker_plan_id != id(plan):
                    if self._worker_state is not None:
                        workers, task_queues, _, gpu_q = self._worker_state
                        self._stop_workers(workers, task_queues, gpu_q)
                    self._worker_state = self._start_workers(plan)
                    self._worker_plan_id = id(plan)
                    self._resident_models = {}
                worker_state = self._worker_state
        else:
            worker_state = self._start_workers(plan)
            self._resident_models = {}  # fresh workers hold nothing

        workers, task_queues, result_queue, gpu_result_queue = worker_state
        aborted = False
        self._batch_memo.reset()  # template-level operators run once per batch
        progress_monitor = start_progress_monitor(
            graph.name,
            total_units=len(contexts) * count_progress_nodes(plan, graph),
        )
        try:
            self._execute_plan(
                plan,
                graph,
                contexts,
                task_queues,
                result_queue,
                progress_monitor=progress_monitor,
                worker_handles=workers,
            )
        except BaseException:
            aborted = True
            if self._persistent_workers:
                # After any failed or interrupted batch the pool is not reused: tasks of the failed batch may still be
                # running and their late results would be taken for the next batch's (results carry no batch identity).
                self.close(abort=True)
            raise
        finally:
            if progress_monitor:
                progress_monitor.stop()
            if not self._persistent_workers:
                self._stop_workers(workers, task_queues, gpu_result_queue, abort=aborted)
            lifespan.mark("run_batch_end", role="coordinator", aborted=aborted)

        return contexts

    def resident_models(self) -> Dict[str, str]:
        """GPU worker id -> model the persistent worker holds after the last batch (what the coordinator last
        configured on it); empty without a live pool or before the first batch."""
        with self._worker_lock:
            return {w: m for w, m in self._resident_models.items() if m} if self._worker_state is not None else {}

    def close(self, abort: bool = False) -> None:
        """Stop persistent workers and release resources."""
        with self._worker_lock:
            if self._worker_state is None:
                return
            workers, task_queues, _, gpu_q = self._worker_state
            self._stop_workers(workers, task_queues, gpu_q, abort=abort)
            self._worker_state = None
            self._worker_plan_id = None
            self._resident_models = {}

    # ---- Worker lifecycle management ---------------------------------------

    def _start_workers(
        self,
        plan: ExecutionPlan,
    ) -> tuple[Dict[str, Any], Dict[str, Any], "queue.SimpleQueue[ResultMessage]", "mp.Queue[ResultMessage]"]:
        """Start workers and return (handles, task_queues, unified_result_q, gpu_result_q).

        The unified result queue is an in-process ``queue.SimpleQueue``. CPU worker
        threads write to it directly (no pickle). A small bridge thread drains the
        ``mp.Queue`` that GPU worker processes write to, forwarding each message
        into the unified queue. The scheduler can therefore wait on a single
        in-process queue without polling timeouts.
        """
        lifespan.mark("spawn_begin", role="coordinator")
        worker_handles: Dict[str, Any] = {}
        task_queues: Dict[str, Any] = {}
        unified_result_queue: "queue.SimpleQueue[ResultMessage]" = queue.SimpleQueue()
        gpu_result_queue: "mp.Queue[ResultMessage]" = mp.Queue()
        cpu_exec_kwargs = {
            k: v
            for k, v in self.executor_kwargs.items()
            if k in (
                "db_concurrency",
                "share_across_operators",
                "enable_result_cache",
                "enable_prepared_statements",
                "prepare_threshold",
            )
        }

        has_gpu = any(w.kind == "gpu" for w in plan.workers.values())

        for worker_id, worker in plan.workers.items():
            if worker.kind == "gpu":
                raw_task_q: Any = mp.SimpleQueue()
                task_q: Any = _AsyncTaskQueue(raw_task_q, worker_id, unified_result_queue)
            else:
                task_q = queue.SimpleQueue()
            if worker.kind == "gpu":
                physical_device = _physical_gpu_device(worker.device)
                handle = mp.Process(
                    target=worker_process_loop,
                    args=(
                        worker_id,
                        physical_device,
                        raw_task_q,
                        gpu_result_queue,
                        with_gpu_streaming(self.engine_kwargs),
                        {},
                        os.getpid(),  # the worker watches this pid and exits at once if it is not its parent
                    ),
                )
                handle.start()
                LOGGER.info(
                    "Started GPU worker %s (device=%s, physical=%s, pid=%s)",
                    worker_id, worker.device, physical_device, handle.pid,
                )
            else:
                handle = threading.Thread(
                    target=cpu_worker_loop,
                    args=(worker_id, task_q, unified_result_queue, self.db_executor_factory, cpu_exec_kwargs),
                    kwargs={"plan": plan, "batch_memo": self._batch_memo},
                    daemon=True,
                )
                handle.start()
                LOGGER.info("Started CPU worker %s (thread)", worker_id)

            worker_handles[worker_id] = handle
            task_queues[worker_id] = task_q

        if has_gpu:
            bridge = threading.Thread(
                target=_gpu_result_bridge,
                args=(gpu_result_queue, unified_result_queue),
                daemon=True,
                name="halo-gpu-bridge",
            )
            bridge.start()
            worker_handles["__bridge__"] = bridge

        lifespan.mark("spawn_end", role="coordinator")
        return worker_handles, task_queues, unified_result_queue, gpu_result_queue

    def _stop_workers(
        self,
        workers: Dict[str, Any],
        task_queues: Dict[str, Any],
        gpu_result_queue: "mp.Queue[ResultMessage] | None" = None,
        abort: bool = False,
    ) -> None:
        lifespan.mark("stop_begin", role="coordinator", abort=abort)
        if abort:
            # Interrupted run: the workers may be mid-task, so a stop message would wait
            # behind it. SIGTERM makes a GPU worker shut its engine down and exit.
            self._abort_gpu_workers(workers)
            # Their readers are gone: a STOP written to a full pipe would block for ever, so GPU
            # task queues are discarded (pending writes released, sender threads stopped, pipes closed).
            for worker_id, q in list(task_queues.items()):
                if isinstance(q, _AsyncTaskQueue):
                    q.abort()
                elif isinstance(workers.get(worker_id), mp.Process):
                    _drain_raw_queue(q, _writer_pending(q), timeout=5.0)
                    _close_raw_queue(q)
                    task_queues[worker_id] = _ClosedQueue()
        try:
            self._stop_workers_impl(workers, task_queues, gpu_result_queue)
        finally:
            lifespan.mark("stop_end", role="coordinator")

    @staticmethod
    def _abort_gpu_workers(workers: Dict[str, Any], grace_s: float = 60.0) -> None:
        procs = [h for h in workers.values() if isinstance(h, mp.Process) and h.is_alive()]
        for proc in procs:
            try:
                proc.terminate()
            except Exception:
                pass
        deadline = time.monotonic() + grace_s
        for proc in procs:
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
            if proc.is_alive():
                LOGGER.warning("GPU worker pid=%s ignored SIGTERM; killing it", proc.pid)
                proc.kill()
                proc.join(timeout=5.0)

    def _stop_workers_impl(
        self,
        workers: Dict[str, Any],
        task_queues: Dict[str, Any],
        gpu_result_queue: "mp.Queue[ResultMessage] | None" = None,
    ) -> None:
        for worker_id, q in task_queues.items():
            try:
                q.put(TaskMessage(node_id="__STOP__", node=None, is_stop=True))
            except Exception:
                LOGGER.warning("Failed to send stop signal to worker %s", worker_id)

        bridge = workers.pop("__bridge__", None)
        for worker_id, handle in workers.items():
            try:
                if isinstance(handle, mp.Process):
                    handle.join(timeout=5.0)
                    if handle.is_alive():
                        LOGGER.warning("Worker %s (pid=%s) did not exit in time", worker_id, handle.pid)
                else:
                    handle.join(timeout=5.0)
            except Exception:
                LOGGER.exception("Failed to join worker %s", worker_id)
        for worker_id, q in task_queues.items():
            if isinstance(q, _AsyncTaskQueue):
                q.join(timeout=2.0)
                if q.is_alive():  # its worker did not take the stop message
                    q.abort()
                else:
                    _close_raw_queue(q._queue)
            elif isinstance(workers.get(worker_id), mp.Process):
                _close_raw_queue(q)  # synchronous send: the parent's copy of the pipe
        if bridge is not None and gpu_result_queue is not None:
            try:
                gpu_result_queue.put(_BRIDGE_STOP)
            except Exception:
                pass
            try:
                bridge.join(timeout=5.0)
            except Exception:
                pass

    # ---- DAG scheduling logic ----------------------------------------------

    def _build_dependency_graph(
        self,
        plan: ExecutionPlan,
    ) -> tuple[Dict[str, Set[str]], Dict[str, List[str]]]:
        """Build the dependencies / dependents maps from the ExecutionPlan."""
        dependencies: Dict[str, Set[str]] = {
            t.node_id: set(t.dependencies) for t in plan.tasks
        }
        dependents: Dict[str, List[str]] = {}
        for t in plan.tasks:
            for dep in t.dependencies:
                dependents.setdefault(dep, []).append(t.node_id)
        return dependencies, dependents

    def _execute_plan(
        self,
        plan: ExecutionPlan,
        graph: GraphSpec,
        contexts: List[Dict[str, Any]],
        task_queues: Dict[str, Any],
        result_queue: "queue.SimpleQueue[ResultMessage]",
        *,
        progress_monitor: ProgressMonitor | None = None,
        worker_handles: Mapping[str, Any] | None = None,
    ) -> None:
        if not contexts:
            return
        gpu_processes = {
            wid: handle for wid, handle in (worker_handles or {}).items() if isinstance(handle, mp.Process)
        }

        dependencies, dependents = self._build_dependency_graph(plan)
        # Global dependency-driven scheduling
        task_map: Dict[str, ExecutionTask] = {task.node_id: task for task in plan.tasks}
        # Keep the optimizer's original order as a stable tie-breaker within an epoch.
        plan_order: Dict[str, int] = {task.node_id: idx for idx, task in enumerate(plan.tasks)}
        worker_by_id = plan.workers
        node_worker: Dict[str, Any] = {task.node_id: task.worker_id for task in plan.tasks}
        # Epoch the barrier uses: the planned epoch, raised to that of every dependency. The topology-only schedulers
        # number the CPU operators on their own counter, so a tool can sit in a later epoch than an operator that waits
        # for it; the barrier would then wait for that operator's epoch while the operator waits for the tool.
        barrier_epoch: Dict[str, int] = {nid: task.epoch for nid, task in task_map.items()}
        pf_on = plan_faithful_enabled(self.plan_faithful)
        pf_strict = pf_on and pf_strict_enabled()  # operator-level precedence and no preloading (Table 4's plan-level execution)
        use_barrier = self.enforce_epoch_barrier and not pf_on  # plan-faithful: no global epoch barrier
        if use_barrier:
            indegree = {nid: sum(1 for d in dependencies.get(nid, ()) if d in task_map) for nid in task_map}
            frontier = [nid for nid, deg in indegree.items() if deg == 0]
            while frontier:
                done_nid = frontier.pop()
                for child in dependents.get(done_nid, ()):
                    if child not in task_map:
                        continue
                    barrier_epoch[child] = max(barrier_epoch[child], barrier_epoch[done_nid])
                    indegree[child] -= 1
                    if indegree[child] == 0:
                        frontier.append(child)
        node_specs = graph.nodes
        all_nodes = set(task_map.keys())
        # A CPU worker takes every ready tool task and starts them best-priority-first (epoch, depth of the LLM
        # operators fed, planner cost of the operator fed, largest first, plan order), so it never idles while ready
        # tool work exists. See _cpu_task_ranks for the epoch and the cost.
        tool_depth = self._tool_feed_depths(graph, all_nodes)
        cpu_rank = self._cpu_task_ranks(graph, task_map, all_nodes)
        batch_size = len(contexts)
        total_work = len(plan.tasks) * batch_size
        db_total_units = 0
        llm_total_units = 0
        for task in plan.tasks:
            node = node_specs.get(task.node_id)
            if node and is_llm_engine(node.engine):
                llm_total_units += batch_size
            else:
                db_total_units += batch_size
        db_done_units = 0
        llm_done_units = 0
        completed_units = 0

        pending_dependencies: List[Dict[str, Set[str]]] = [
            {node_id: set(dependencies.get(node_id, [])) for node_id in all_nodes} for _ in range(batch_size)
        ]
        ready: Dict[str, Deque[int]] = {node_id: deque() for node_id in all_nodes}
        # Track which node ids currently hold a non-empty ready queue so the
        # outer loop doesn't have to scan task_map every iteration.
        ready_nonempty: Set[str] = set()
        for node_id, deps in dependencies.items():
            if not deps:
                for idx in range(batch_size):
                    ready[node_id].append(idx)
                if ready[node_id]:
                    ready_nonempty.add(node_id)

        completed: List[Set[str]] = [set() for _ in range(batch_size)]
        remaining_counts: Dict[str, int] = {node_id: batch_size for node_id in all_nodes}
        in_flight: Dict[str, Set[int]] = defaultdict(set)
        # The model each GPU worker really holds: what a persistent pool kept from the previous batch, then what this
        # batch configured. (``last_model_by_worker`` below starts empty: the coordinator re-sends every configuration.)
        really_held: Dict[str, str | None] = {
            wid: self._resident_models.get(wid) for wid, w in plan.workers.items() if w.kind == "gpu"
        }
        last_model_by_worker: Dict[str, str | None] = {
            wid: None for wid, w in plan.workers.items() if w.kind == "gpu"
        }
        self._resident_models = last_model_by_worker  # live view for resident_models() after the batch
        worker_lock_model: Dict[str, str | None] = {
            wid: None for wid, w in plan.workers.items() if w.kind == "gpu"
        }
        worker_inflight_counts: Dict[str, int] = defaultdict(int)
        # Track which worker is processing which (node_id, context_idx) so we can release locks per model.
        inflight_worker: Dict[tuple[str, int], str] = {}
        started_nodes: Set[str] = set()
        finished_nodes: Set[str] = set()
        gpu_preload_plan: Dict[str, List[str]] = {}
        for task in plan.tasks:
            node = node_specs.get(task.node_id)
            if not node or not is_llm_engine(node.engine):
                continue
            assignment = task.worker_id
            wid_seq = tuple(assignment) if isinstance(assignment, (list, tuple)) else (assignment,)
            for wid in wid_seq:
                if wid is None:
                    continue
                gpu_preload_plan.setdefault(wid, []).append(task.node_id)
        for wid, nodes in gpu_preload_plan.items():
            nodes.sort(key=lambda nid: plan_order.get(nid, 0))
        gpu_preload_cursor: Dict[str, int] = {wid: 0 for wid in gpu_preload_plan}
        dispatched_nodes: Set[str] = set()

        def mark_dispatch(node_id: str, wid: str, count: int) -> None:
            if node_id not in dispatched_nodes:
                dispatched_nodes.add(node_id)
                lifespan.mark("first_dispatch", role="coordinator", node=node_id, worker=wid, n=count)

        def log_node_start(node_id: str) -> None:
            if not self.debug_log:
                return
            if node_id in started_nodes:
                return
            started_nodes.add(node_id)
            node = node_specs.get(node_id)
            kind = "llm" if node and is_llm_engine(node.engine) else "db"
            LOGGER.info(
                "%s[Processor] start node=%s [%s] progress db=%d/%d llm=%d/%d total=%d/%d%s",
                _RED,
                node_id,
                kind,
                db_done_units,
                db_total_units,
                llm_done_units,
                llm_total_units,
                db_done_units + llm_done_units,
                total_work,
                _RESET,
            )

        def log_node_done(node_id: str) -> None:
            if not self.debug_log:
                return
            if node_id in finished_nodes:
                return
            finished_nodes.add(node_id)
            node = node_specs.get(node_id)
            kind = "llm" if node and is_llm_engine(node.engine) else "db"
            LOGGER.info(
                "%s[Processor] done node=%s [%s] progress db=%d/%d llm=%d/%d total=%d/%d%s",
                _RED,
                node_id,
                kind,
                db_done_units,
                db_total_units,
                llm_done_units,
                llm_total_units,
                db_done_units + llm_done_units,
                total_work,
                _RESET,
            )

        # Precompute (worker_id, model) -> list of LLM node_ids. The check
        # ``worker_has_ready_same_model`` is on the hot dispatch path, so doing
        # this lookup by index is O(matching LLM nodes) instead of O(all
        # ready nodes) every call. "model" is ``llm_model_key`` (engine-qualified
        # for non-vLLM engines), so vLLM and SGLang copies of a model never match.
        llm_nodes_by_wm: Dict[tuple[str, str], List[str]] = defaultdict(list)
        for nid, node in node_specs.items():
            if not node or not is_llm_engine(node.engine):
                continue
            assignment = node_worker.get(nid)
            wid_seq = (
                tuple(assignment) if isinstance(assignment, (list, tuple)) else (assignment,)
            )
            model = llm_model_key(node) or ""
            for wid in wid_seq:
                if wid is None:
                    continue
                llm_nodes_by_wm[(wid, model)].append(nid)

        min_epoch_incomplete: int | None = None  # epoch barrier: the only epoch that may dispatch (None: no barrier)

        def op_open(nid: str) -> bool:
            """Strict plan-faithful: every instance of every dependency of ``nid`` is complete."""
            return not any(d in task_map for d in dependencies.get(nid, ()))

        def worker_has_ready_same_model(model_name: str | None, worker_id: str) -> bool:
            """Whether ``worker_id`` has a ready instance of an operator of ``model_name`` that can dispatch now. With the
            epoch barrier an operator of a later epoch cannot, so it must not keep the GPU on its model: the operator
            of the open epoch that needs another model would wait for it, and it for the barrier."""
            if not model_name:
                return False
            pf_cur = pf_current(worker_id) if pf_on else None
            for nid in llm_nodes_by_wm.get((worker_id, model_name), ()):
                if pf_on and nid != pf_cur:
                    continue  # plan-faithful: only the worker's current operator can dispatch, so only it keeps the model
                if pf_strict and not op_open(nid):
                    continue
                if ready.get(nid) and (
                    min_epoch_incomplete is None or (nid in task_map and barrier_epoch[nid] == min_epoch_incomplete)
                ):
                    return True
            return False

        # ---- tail work stealing (HALO_TAIL_STEAL=1, halo/steal.py). Every use below is guarded by
        # ``steal_on``; with the switch off none of this state is read or written.
        steal_on = tail_steal_enabled(self.tail_steal) and not pf_on
        window = resolve_gpu_window(self.gpu_window) if steal_on else 0
        thief_window = stealer_window() if steal_on else 0
        phase = running_phase_factor() if steal_on else 1.0
        margin = steal_margin() if steal_on else 1.0
        estimator = ServiceEstimator()
        self.service_estimator = estimator  # kept after the batch for diagnostics and tests
        worker_batches: Dict[str, int] = defaultdict(int)  # micro-batches queued or running per GPU worker
        batch_ids = itertools.count()
        batch_left: Dict[int, int] = {}  # batch id -> instances not yet reported
        batch_owner: Dict[int, str] = {}
        batch_node: Dict[int, str] = {}
        batch_n: Dict[int, int] = {}
        loading_until: Dict[str, float] = {}  # worker -> time its outstanding model load is expected to end
        gpu_streams = bool(with_gpu_streaming(self.engine_kwargs).get("gpu_streaming")) if steal_on else False
        # ---- automatic GPU admission (HALO_GPU_AUTO=1, halo/gpu_auto.py): streaming workers hold at most one
        # micro-batch of instances in their engine, refilled in plan order. Needs the steal bookkeeping (window
        # counts), streaming workers and a batch size; otherwise off. With the switch off none of this is read.
        auto_on = bool(steal_on and gpu_streams and self.max_batch_size and gpu_auto_enabled())
        auto_cap = auto_window_instances(self.max_batch_size) if auto_on else 0
        auto_room = auto_min_room(auto_cap) if auto_on else 0
        self.auto_stats = {"enabled": auto_on, "cap": auto_cap, "trimmed": 0, "held": 0, "max_outstanding": {}}
        if auto_on:
            lifespan.mark("gpu_auto", role="coordinator", cap=auto_cap, min_room=auto_room)
        inflight_batch: Dict[tuple[str, int], int] = {}  # (node, instance) -> batch id
        wn_inflight: Dict[tuple[str, str], int] = defaultdict(int)  # (worker, node) -> instances in flight
        busy_mark: Dict[str, float | None] = {}  # worker -> start of its not-yet-attributed busy interval
        config_sent: Dict[str, tuple[float, str, bool]] = {}  # worker -> (time, model, is its first config)
        configs_seen: Set[str] = set()
        # Per worker, one entry per ``ack_loaded`` configuration sent and not yet acknowledged, in send order (a worker
        # handles its queue in order): (time, model, first) for a configuration that loads a model, None for a no-op one.
        pending_acks: Dict[str, Deque[tuple[float, str, bool] | None]] = defaultdict(deque)
        stealers_of: Dict[str, List[str]] = defaultdict(list)  # node -> workers serving it by stealing
        # Operators a worker serves besides its own plan (it holds their model): worker -> nodes in the order they were
        # taken, the inverse of ``stealers_of``. A worker is a *thief* (``thieves``: thief window, no own ready work) or,
        # once its own ready work uses the same model, a *home server* (normal window); it may serve several operators.
        served: Dict[str, List[str]] = {}
        thieves: Set[str] = set()
        joined: Set[str] = set()  # workers that joined a sharded operator (see try_steals): its instances are their plan now
        declined: Set[tuple[str, str]] = set()
        returned_home: Set[str] = set()  # workers that left a blocked plan for a steal and came back: once per worker
        steal_blocked = steal_on and steal_blocked_enabled()
        self.steal_stats = {"steals": 0, "joins": 0, "declined": 0, "window": window, "enabled": steal_on, "blocked": steal_blocked}
        planned_cache: Dict[str, float | None] = {}
        # The plan's terminal join (steal.terminal_join), if it has one: the tail operator that merges independent GPU branches.
        # A GPU that drains may join it before any of its instances is ready (it loads the model while the branches finish), and
        # once several GPUs serve it its instances are pulled in chunks (see ``tail_rooms``). None for every other plan.
        tj_node: str | None = None
        if steal_on:
            tj_node = terminal_join(
                {nid: tuple(dependencies.get(nid, ())) for nid in task_map},
                lambda n: node_specs.get(n) is not None and is_llm_engine(node_specs[n].engine),
                {nid: (tuple(a) if isinstance(a, (list, tuple)) else (a,)) for nid, a in node_worker.items()})

        def planned_per_instance(nid: str) -> float | None:
            """Planner cost of one instance of LLM operator ``nid`` (None without a cost model)."""
            if nid not in planned_cache:
                cm = self.steal_cost_model
                val: float | None = None
                if cm is not None and node_specs.get(nid) is not None:
                    try:
                        n_plan = max(1, int(getattr(cm, "_input_query_count", batch_size) or batch_size))
                        val = float(cm._exec_cost(node_specs[nid], None)) / n_plan
                    except Exception:
                        val = None
                planned_cache[nid] = val
            return planned_cache[nid]

        def load_cost(wid: str, nid: str) -> float:
            """Seconds for ``wid`` to be ready to run ``nid``: 0 if it holds the model; else the load time
            measured in this run (a worker's first load of it counts as an upper bound), else the planner's reload
            estimate, else 14 s + 0.85 s per B parameters."""
            node = node_specs[nid]
            model = llm_model_key(node) or ""
            if last_model_by_worker.get(wid) == model:
                return 0.0
            return model_load_time(nid)

        def model_load_time(nid: str) -> float:
            """Seconds to load the model of ``nid`` on a GPU that does not hold it (see :func:`load_cost`). A measured load
            (config sent -> loaded acknowledgement) is the engine's own initialisation plus about 0.4 s for shutting the old
            engine down: configurations are only sent to idle workers, so the acknowledgement never waits behind a batch.
            A worker's first load is 11-17% above a later load of the same model in the evaluation logs (cold weights, engines
            starting together); capping it with the planner's estimate would remove that but was left out (it turns a
            replayed redundancy-sweep W5 cell 3.4% slower in the exact-estimate simulation)."""
            node = node_specs[nid]
            model = llm_model_key(node) or ""
            measured = estimator.load_time(model)
            if measured is not None:
                return measured
            first = estimator.first_load_time(model)
            if first is not None:
                return first  # a worker's first load of the model, start-up included: an upper bound
            cm = self.steal_cost_model
            if cm is not None:
                try:
                    return float(cm._model_init_cost(node, ""))
                except Exception:
                    pass
            import re

            m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", node.model or "")
            return 14.0 + 0.85 * (float(m.group(1)) if m else 14.0)

        def undispatched_left(nid: str) -> bool:
            """Does ``nid`` still have instances that were not dispatched yet (ready or waiting on upstream work)?"""
            return nid in task_map and remaining_counts.get(nid, 0) - len(in_flight[nid]) > 0

        def plan_work_left(wid: str) -> bool:
            """Does the plan still give ``wid`` an LLM operator with instances not yet dispatched?"""
            for nid in gpu_preload_plan.get(wid, ()):
                if undispatched_left(nid):
                    return True
            return False

        # ---- plan-faithful runtime (HALO_PLAN_FAITHFUL=1, halo/planfaith.py): every worker works through its own
        # sequence of operators and takes instances only of the first one that still has undispatched instances.
        pf_seq: Dict[str, List[str]] = {}
        if pf_on:
            pf_key: Dict[str, tuple] = {}
            pf_workers: Dict[str, tuple] = {}
            for nid, t in task_map.items():
                wa = t.worker_id
                pf_workers[nid] = tuple(wa) if isinstance(wa, (list, tuple)) else (wa,)
                nd = node_specs.get(nid)
                if nd is not None and is_llm_engine(nd.engine):
                    pf_key[nid] = (t.epoch, 0, 0.0, plan_order.get(nid, 0))
                else:
                    r = cpu_rank.get(nid, (t.epoch, 0.0))  # the processor's CPU dispatch rule, as with the switch off
                    pf_key[nid] = (r[0], tool_depth.get(nid, 0), r[1], plan_order.get(nid, 0))
            pf_seq, pf_repairs = worker_sequences(
                {nid: tuple(d for d in dependencies.get(nid, ()) if d in task_map) for nid in task_map},
                pf_workers, pf_key,
                skip=frozenset(nid for nid in task_map if node_specs.get(nid) is not None and node_specs[nid].type == "input"),
            )
            self.pf_stats = {"sequences": {w: list(s) for w, s in pf_seq.items()}, "repairs": pf_repairs}
            lifespan.mark("plan_faithful", role="coordinator", repairs=pf_repairs)

        def pf_current(wid: str) -> str | None:
            """The first operator of ``wid``'s sequence that still has undispatched instances."""
            for nid in pf_seq.get(wid, ()):
                if undispatched_left(nid):
                    return nid
            return None

        def plan_ready(wid: str) -> bool:
            """Is some instance of an LLM operator the plan gives ``wid`` ready to dispatch now?"""
            for nid in gpu_preload_plan.get(wid, ()):
                if undispatched_left(nid) and ready.get(nid):
                    return True
            return False

        def own_next_node(wid: str) -> str | None:
            """The first operator of ``wid``'s plan with instances not yet dispatched (the model it must return to)."""
            for nid in gpu_preload_plan.get(wid, ()):
                if undispatched_left(nid):
                    return nid
            return None

        def upstream_eta(wid: str, own_nid: str, now: float) -> float:
            """Lower estimate of the seconds until ``own_nid`` (``wid``'s next planned operator) gets its first ready
            instance. An operator with instances in flight, or a CPU operator that is ready, delivers at once (0). An LLM
            operator that is ready but not dispatched waits for the work its serving GPUs already hold (the least backlog).
            Otherwise the instance waits for the slowest of the operators it depends on that still have work."""
            memo: Dict[str, float] = {}

            def eta(nid: str) -> float:
                if nid in memo:
                    return memo[nid]
                memo[nid] = 0.0  # (cycle guard)
                if nid not in task_map or in_flight[nid]:
                    val = 0.0
                elif ready.get(nid):
                    node = node_specs.get(nid)
                    servers = serving_workers(nid) if node is not None and is_llm_engine(node.engine) else []
                    val = min((backlog(g, 0.0, now) for g in servers), default=0.0)
                else:
                    val = max((eta(d) for d in dependencies.get(nid, ()) if d in task_map), default=0.0)
                memo[nid] = val
                return val

            return max((eta(d) for d in dependencies.get(own_nid, ()) if d in task_map), default=0.0)

        def serving_workers(nid: str) -> List[str]:
            assignment = node_worker.get(nid)
            seq = tuple(assignment) if isinstance(assignment, (list, tuple)) else (assignment,)
            return [w for w in seq if w is not None] + stealers_of.get(nid, [])

        def at_window(wid: str) -> bool:
            """Does ``wid`` hold its window of micro-batches? The window is counted in instances (``window`` x
            ``max_batch_size``) so that a straggler of a nearly finished streaming batch does not hold a whole
            slot (a batch frees its share as its instances are reported); without a batch size it counts batches."""
            limit = thief_window if wid in thieves else window
            if self.max_batch_size:
                cap = auto_cap if auto_on and wid not in thieves else limit * self.max_batch_size
                return worker_inflight_counts.get(wid, 0) >= cap
            return worker_batches[wid] >= limit

        def can_take(wid: str, desired: str | None) -> bool:
            """Would the window and the model-lock rule let ``wid`` take a batch of ``desired`` now?"""
            if at_window(wid) or load_blocks(wid in config_sent, last_model_by_worker.get(wid), desired):
                return False  # (an outstanding load of another model: the worker is not idle, the batch waits)
            locked = worker_lock_model.get(wid)
            if locked is None or locked == desired:
                return True
            return worker_inflight_counts.get(wid, 0) <= 0 and not worker_has_ready_same_model(locked, wid)

        anc_cache: Dict[str, Set[str]] = {}

        def ancestors(nid: str) -> Set[str]:
            if nid not in anc_cache:
                seen: Set[str] = set()
                stack = list(dependencies.get(nid, ()))
                while stack:
                    d = stack.pop()
                    if d not in seen:
                        seen.add(d)
                        stack.extend(dependencies.get(d, ()))
                anc_cache[nid] = seen
            return anc_cache[nid]

        def next_needed(wid: str) -> str | None:
            """The first operator of ``wid``'s plan that still has instances to dispatch and that no other server which
            holds its model takes over (the operator the GPU's next preload is for)."""
            covered = {n for w2, ns in served.items() if w2 != wid for n in ns
                       if last_model_by_worker.get(w2) == (llm_model_key(node_specs[n]) or "")} if served else ()
            for nid in gpu_preload_plan.get(wid, ()):
                if nid in task_map and undispatched_left(nid) and nid not in covered:
                    return nid
            return None

        def evicts_next(wid: str, nid: str) -> bool:
            """Opportunistic execution (paper §5): would ``wid`` switch to the model of ``nid``, an operator that is not its
            next planned one, and so evict the model that next planned operator needs? Then the GPU would have to come
            back to it (A -> B -> A), so ``nid`` waits. Exceptions: the GPU has no planned work left (a stolen or joined
            operator is its plan), it serves ``nid`` by a steal (the steal rule priced the return), and ``nid`` is an
            ancestor of its next planned operator (waiting would block it)."""
            if not steal_on:
                return False
            desired = llm_model_key(node_specs[nid]) or ""
            cur = last_model_by_worker.get(wid)
            if not cur or cur == desired or nid in served.get(wid, ()):
                return False
            nxt = next_needed(wid)
            if nxt is None or nxt == nid or (llm_model_key(node_specs[nxt]) or "") != cur:
                return False
            if any(w2 != wid and w.kind == "gpu" and last_model_by_worker.get(w2) == cur for w2, w in worker_by_id.items()):
                return False  # another GPU holds that model: ``nxt`` is not stranded, that GPU may serve it (steal)
            return nid not in ancestors(nxt)

        def pick_target(nid: str, desired: str | None, planned: tuple) -> str | None:
            """The serving GPU with the least queued work that can take a batch of ``nid`` now. A serving GPU that
            already holds the operator's model is preferred over one that would have to load it; if only
            non-holders can take the batch now while a holder is merely at its window, the batch waits for the
            holder unless the remaining work justifies the load by the steal rule (``steal_gain`` vs ``load_cost``)."""
            serving = planned + tuple(stealers_of.get(nid, ()))
            cands = [w for w in serving if can_take(w, desired) and not evicts_next(w, nid)]
            if not cands:
                return None
            holders = [w for w in serving if last_model_by_worker.get(w) == desired]
            pool = [w for w in cands if w in holders]
            if not pool:
                if holders:
                    pool = [w for w in cands if load_worth_it(w, nid, holders)]
                else:
                    pool = cands
            best, best_load = None, None
            for wid in pool:
                w = worker_by_id.get(wid)
                cap = w.capacity if w and w.capacity and w.capacity > 0 else 1.0
                load = worker_inflight_counts.get(wid, 0) / cap
                if best is None or load < best_load:
                    best, best_load = wid, load
            return best

        # ---- lineage-ordered dispatch (HALO_LINEAGE=1, halo/lineage.py): None with the switch off, and then nothing
        # below reads or writes it.
        lin = None
        if _lin.lineage_dispatch_on():
            mem_util = float((self.engine_kwargs or {}).get("gpu_memory_utilization") or 0.9)
            lin = _lin.LineageDispatch(
                node_specs, {nid: dependencies.get(nid, ()) for nid in all_nodes},
                lambda model: _lin.estimate_kv_tokens(model, mem_util))
            lifespan.mark("lineage_dispatch", role="coordinator", pairs=dict(lin.parent_of))

        lin_out_memo: Dict[str, Tuple[int, float]] = {}

        def lin_out_tokens(nid: str) -> float:
            """Expected output tokens of operator ``nid``: the mean over its finished instances (re-read when more finished),
            before any finished the template's ``max_tokens`` or the default estimate; never above ``max_tokens``."""
            node_n = node_specs[nid]
            limit = node_n.raw.get("max_tokens") if getattr(node_n, "raw", None) else None
            done = [i for i in range(len(contexts)) if nid in completed[i]]
            memo = lin_out_memo.get(nid)
            if memo is None or memo[0] != len(done):
                if done:
                    sample = done[:: max(1, len(done) // 32)]
                    cpt = _lin.chars_per_token()
                    est = sum(sum(len(str(contexts[i].get(name, ""))) for name in node_n.outputs) / cpt for i in sample) / len(sample)
                else:
                    est = _lin.default_out_tokens()
                if limit is not None:
                    est = min(est, float(limit))
                memo = lin_out_memo[nid] = (len(done), est)
            return memo[1]

        def lin_prompt(nid: str, idx: int) -> float:
            node_n = node_specs[nid]
            return _lin.estimate_prompt_tokens(node_n.system_prompt, node_n.inputs or (), contexts[idx])

        def lin_tokens(nid: str, idx: int) -> float:
            """Footprint of an instance in flight: its prompt plus half its expected output."""
            return lin_prompt(nid, idx) + lin_out_tokens(nid) / 2.0

        def lin_finished(nid: str, idx: int) -> bool:
            """True when instance (``nid``, ``idx``) no longer holds KV: it finished and its prefix waits for no child (every child
            operator is gone or has completed this instance; a child dispatch also releases it)."""
            return nid in completed[idx] and all(c not in task_map or c in completed[idx] for c in lin.children_of.get(nid, ()))

        def busy_since(wid: str) -> float | None:
            """Start of ``wid``'s busy interval, None while a model load of ``wid`` is outstanding: instances dispatched
            behind a load have not started to run, the seconds of the load are no work done (the acknowledgement of the
            load moves the mark to its end)."""
            return None if wid in config_sent else busy_mark.get(wid)

        def service_time(nid: str, servers: Sequence[str], now: float) -> float | None:
            """Per-instance service time of ``nid``: measured, else the planner's estimate scaled by the
            measured/planned ratio, but never below what the running batch already shows (a blocking worker
            runs its oldest queued batch alone for ``elapsed`` seconds without finishing it; a streaming
            engine has run all its in-flight instances for ``elapsed``), times ``HALO_STEAL_PHASE``."""
            t = estimator.per_instance(nid, planned_per_instance(nid))
            if estimator.measured_per_instance(nid) is not None:
                return t
            now_t = now
            for g in servers:
                mark = busy_since(g)
                bids = [b for b, o in batch_owner.items() if o == g and batch_node.get(b) == nid]
                if mark is None or not bids:
                    continue
                n_proven = sum(batch_left[b] for b in bids) if gpu_streams else batch_n[min(bids)]
                if n_proven > 0:
                    lower = phase * max(0.0, now_t - mark) / n_proven
                    t = lower if t is None else max(t, lower)
            return t

        def backlog(wid: str, fallback_t: float, now: float) -> float:
            """Seconds of committed (queued or running) work left on ``wid``."""
            total = 0.0
            for (w, nid), cnt in wn_inflight.items():
                if w == wid and cnt > 0:
                    t = estimator.per_instance(nid, planned_per_instance(nid))
                    total += cnt * (t if t is not None else fallback_t)
            mark = busy_since(wid)
            return max(0.0, total - (now - mark if mark is not None else 0.0)) + max(0.0, loading_until.get(wid, 0.0) - now)

        def note_outstanding(wid: str) -> None:
            """Statistic: the most instances ever outstanding (dispatched, not yet reported) on a GPU worker."""
            if auto_on:
                peaks = self.auto_stats["max_outstanding"]
                peaks[wid] = max(peaks.get(wid, 0), worker_inflight_counts[wid])

        def committed_finish(nid: str, servers: Sequence[str], t: float, now: float) -> float:
            """When the instances of ``nid`` already dispatched to ``servers`` finish. A GPU drains its queue in order
            and the engine batches the instances it holds together, so the in-flight instances of ``nid`` on a GPU
            finish no earlier than the work queued ahead of them. The coordinator does not record the position of
            each instance in a GPU's queue, so the bound is the GPU's whole backlog (``backlog``: every in-flight
            instance of every operator, less the busy time, plus a pending model load): per GPU holding in-flight
            instances of ``nid``, that backlog; the largest over the GPUs (0 if none). A thief cannot take these
            instances, so they bound the operator's completion time from below (``steal.completion_time``)."""
            return committed_floor(
                [backlog(g, t, now) for g in servers], [wn_inflight.get((g, nid), 0) > 0 for g in servers]
            )

        def arrival_inflow(nid: str, t: float, now: float) -> tuple | None:
            """What a GPU that joins ``nid`` can be fed: ``(ready_work, inflow)`` in seconds of work (``ready_work``: the
            ready undispatched instances; ``inflow``: seconds of work released per second by the upstream operators), or
            None if it is never starved (everything is ready, or the upstream is not rate limited). Instance i of ``nid``
            becomes ready when instance i of every operator it depends on is done, so its arrivals cannot outpace the
            slowest upstream operator that still has work: an LLM operator completes ``len(servers) / t`` instances per
            second (a CPU operator or one without an estimate is not limited), and an operator that itself waits on
            upstream work is limited by that too."""
            n_ready = len(ready.get(nid, ()))
            movable = remaining_counts.get(nid, 0) - len(in_flight[nid])
            if movable <= n_ready:
                return None
            memo: Dict[str, float] = {}

            def rate(d: str) -> float:
                if d in memo:
                    return memo[d]
                memo[d] = float("inf")  # (cycle guard)
                val = float("inf")
                if d in task_map and remaining_counts.get(d, 0) > 0:
                    node = node_specs.get(d)
                    if node is not None and is_llm_engine(node.engine):
                        servers = serving_workers(d)
                        td = service_time(d, servers, now) if servers else None
                        if td is not None and td > 0:
                            val = len(servers) / td
                    val = min([val] + [rate(x) for x in dependencies.get(d, ()) if x in task_map])
                memo[d] = val
                return val

            lam = min((rate(d) for d in dependencies.get(nid, ()) if d in task_map), default=float("inf"))
            if lam * t >= 1.0:
                return None
            return (n_ready * t, lam * t)

        def load_worth_it(wid: str, nid: str, holders: Sequence[str]) -> bool:
            """Would ``wid`` loading ``nid``'s model beat waiting for the GPUs ``holders`` that already hold it?
            The steal rule: the finish-time gain of adding a GPU to the holders must exceed the load cost."""
            now = time.perf_counter()
            t = service_time(nid, holders, now)
            if t is None:
                return False  # no evidence of the work left: wait for the holder
            work = max(0, remaining_counts.get(nid, 0) - len(in_flight[nid])) * t
            gain = steal_gain([backlog(g, t, now) for g in holders], work, committed_finish(nid, holders, t, now),
                              arrival_inflow(nid, t, now))
            cost = load_cost(wid, nid)
            cur = last_model_by_worker.get(wid)
            if steal_on and cur and cur != (llm_model_key(node_specs[nid]) or ""):
                # leaving the resident model for one the GPU's plan still needs again (A -> B -> A): the way back is part of the price
                for back in gpu_preload_plan.get(wid, ()):
                    if back != nid and back in task_map and undispatched_left(back) and (llm_model_key(node_specs[back]) or "") == cur:
                        cost += model_load_time(back)
                        break
            return gain > margin * cost

        def note_config(wid: str, model: str) -> bool:
            """Remember a config just sent to ``wid``; returns False if it loads nothing (the worker holds ``model``
            already: a persistent pool's model from the previous batch). Its quick acknowledgement is no load time."""
            held = really_held.get(wid) == model
            really_held[wid] = model
            first = wid not in configs_seen
            configs_seen.add(wid)
            if held:
                pending_acks[wid].append(None)  # its acknowledgement answers a no-op: never a load time
                return False
            entry = (time.perf_counter(), model, first)
            config_sent[wid] = entry
            pending_acks[wid].append(entry)
            return True

        # One rule for when a worker stops being a server of a stolen operator N: only when N has no instance left to
        # dispatch, or when the worker is about to hold another model than N's (it goes to its own work of another model,
        # or steals an operator of another model). While it holds N's model and N has instances left it stays a server,
        # whatever else it does with that model (further steals, own work of the same model, going home), so that those
        # instances do not fall back to an owner that has switched away and would have to reload.
        def serve(wid: str, nid: str) -> None:
            if wid not in stealers_of[nid]:
                stealers_of[nid].append(wid)
            if nid not in served.setdefault(wid, []):
                served[wid].append(nid)

        def release_server(wid: str, nid: str) -> None:
            """``wid`` stops serving ``nid``; a worker that serves nothing is no thief."""
            stealers_of[nid] = [x for x in stealers_of.get(nid, []) if x != wid]
            if nid in served.get(wid, ()):
                served[wid].remove(nid)
            if not served.get(wid):
                served.pop(wid, None)
                thieves.discard(wid)

        def join_open(nid: str) -> bool:
            """May a GPU still join ``nid``? Nothing of it is dispatched yet; for the terminal join, which is dispatched in chunks
            to the GPUs that joined, it is enough that instances are left to dispatch."""
            if nid == tj_node:
                return undispatched_left(nid)
            return remaining_counts.get(nid, 0) >= batch_size and not in_flight[nid]

        def tail_rooms(nid: str, servers: Sequence[str]) -> Dict[str, int]:
            """Dispatch of the terminal join once GPUs have joined it: each server that can take instances now holds at most one
            chunk of them (``ceil(batch / (2 x servers))``, at least ``HALO_STEAL_MIN_BATCH``) and is given the next
            ready instances as its chunk completes, instead of the whole operator waiting until every server is free and being
            split evenly at once. A GPU that is ready early thereby serves more of the tail than one that is still loading or
            finishing its branch, with no estimate of the service time. Returns the room (instances) of each server that can take."""
            desired = llm_model_key(node_specs[nid]) or ""
            chunk = max(min_shrunk_batch(), -(-batch_size // (2 * max(1, len(servers)))))
            rooms: Dict[str, int] = {}
            for g in servers:
                if not can_take(g, desired):
                    continue
                room = chunk - wn_inflight.get((g, nid), 0)
                if room > 0:
                    rooms[g] = room
            return rooms

        def do_join(wid: str, cands: Sequence[str], now: float) -> bool:
            """Join rule (``steal.join_allowed``): ``wid`` is idle with no planned LLM work left, and an operator among
            ``cands`` that nothing has been dispatched of yet takes it as one more server (the plan's sharded path: the
            instances are split over all its GPUs at dispatch) if ``wid`` holds the model no later than the operator's
            current GPUs would. Returns True if it joined one."""
            for nid in cands:
                servers = serving_workers(nid)
                t = service_time(nid, servers, now) or 0.0
                owner_ready = [backlog(g, t, now) + load_cost(g, nid) for g in servers]
                if not join_allowed(load_cost(wid, nid), owner_ready):
                    continue
                node = node_specs[nid]
                desired = llm_model_key(node) or ""
                cost = load_cost(wid, nid)
                planned_seq = node_worker.get(nid)
                planned_seq = tuple(planned_seq) if isinstance(planned_seq, (list, tuple)) else (planned_seq,)
                node_worker[nid] = planned_seq + (wid,)
                gpu_preload_plan.setdefault(wid, []).append(nid)
                joined.add(wid)
                if last_model_by_worker.get(wid) != desired:
                    task_queues[wid].put(
                        TaskMessage(node_id="__CONFIG__", node=None, config=engine_config(task_map[nid].epoch, node, ack_loaded=True))
                    )
                    lifespan.mark("config_sent", role="coordinator", worker=wid, model=desired)
                    if note_config(wid, desired):
                        loading_until[wid] = now + cost
                    last_model_by_worker[wid] = desired
                self.steal_stats["joins"] += 1
                lifespan.mark("steal_join", role="coordinator", node=nid, to_worker=wid, servers=list(planned_seq),
                              reason=f"load={cost:.1f}s <= owners_ready={max(owner_ready):.1f}s")
                return True
            return False

        def try_steals(min_epoch: int | None) -> bool:
            """Let idle GPU workers without planned LLM work take over an operator planned elsewhere.
            Returns True if a steal was decided (the caller then dispatches to the new server)."""
            did = False
            now = time.perf_counter()
            for wid, w in worker_by_id.items():
                if w.kind != "gpu" or worker_inflight_counts.get(wid, 0) > 0 or worker_lock_model.get(wid):
                    continue
                if wid in joined and plan_work_left(wid):
                    continue  # it joined an operator whose instances it has yet to take: that is its plan now
                own_nid: str | None = None
                home_only: str | None = None  # set: the worker may only take operators of this model (the one it holds)
                if plan_work_left(wid):
                    if not steal_blocked:
                        continue
                    # Planned work is left, but only waiting on upstream work (no instance ready): the GPU may
                    # steal while it waits, if the gain also pays for returning to its own model. Once per worker: a worker whose
                    # own work has started to flow (it returned) does not leave its model again, so the round trip is never
                    # repeated; it may still take an operator of its own model while it holds it (no load, no round trip).
                    if plan_ready(wid) or wid in config_sent:
                        continue  # (a pending load: the worker is not idle yet)
                    own_nid = own_next_node(wid)
                    if wid in returned_home and wid not in thieves:
                        home_only = (llm_model_key(node_specs[own_nid]) or "") if own_nid else ""
                        if not returned_may_take(last_model_by_worker.get(wid), home_only, home_only):
                            continue
                if any(c in task_map and ready.get(c) for c in served.get(wid, ())):
                    continue  # still serving an operator with ready instances; the dispatch loop hands it work
                for c in list(served.get(wid, ())):
                    if not undispatched_left(c):
                        release_server(wid, c)
                        if own_nid is not None:
                            returned_home.add(wid)  # it goes home now (preload) unless a further steal is chosen below
                # else: an operator may still have instances waiting on upstream work. The thief keeps serving it
                # (it holds the model) and is released only for a steal of another model that passes the rule below.
                best: tuple | None = None
                saw_candidate = False
                evals: Dict[str, str] = {}
                join_cands: List[str] = []  # operators this worker may join if no steal passes (see below)
                for nid in sorted(ready_nonempty, key=lambda n: plan_order.get(n, 0)):
                    node = node_specs.get(nid)
                    if nid not in task_map or not ready.get(nid) or node is None or not is_llm_engine(node.engine):
                        continue
                    if min_epoch is not None and barrier_epoch[nid] != min_epoch:
                        continue
                    planned = node_worker.get(nid)
                    sharded = False
                    if isinstance(planned, (list, tuple)):
                        sharded = len(planned) != 1  # sharded over several GPUs: not stolen, a GPU may still join it
                        if wid in planned:
                            continue
                        planned = planned[0] if planned else None
                    pw = worker_by_id.get(planned) if planned else None
                    if pw is None or pw.kind != "gpu" or planned == wid or wid in stealers_of.get(nid, ()):
                        continue
                    if (own_nid is None and not served.get(wid) and not stealers_of.get(nid)
                            and join_open(nid)
                            and not load_blocks(wid in config_sent, last_model_by_worker.get(wid), llm_model_key(node) or "")):
                        join_cands.append(nid)  # nothing of it is dispatched yet: an idle GPU with no plan left may join
                    if sharded:
                        continue
                    if home_only is not None and not returned_may_take(last_model_by_worker.get(wid), home_only, llm_model_key(node) or ""):
                        continue  # it returned once: no second trip away from its model
                    if load_blocks(wid in config_sent, last_model_by_worker.get(wid), llm_model_key(node) or ""):
                        continue  # its outstanding load is of another model: it takes no second one
                    saw_candidate = True
                    servers = serving_workers(nid)
                    t = service_time(nid, servers, now)
                    if t is None:
                        continue  # no measurement and no planner estimate
                    movable = remaining_counts.get(nid, 0) - len(in_flight[nid])
                    work = movable * t
                    backs = [backlog(g, t, now) for g in servers]
                    gain = steal_gain(backs, work, committed_finish(nid, servers, t, now), arrival_inflow(nid, t, now))
                    cost = load_cost(wid, nid)
                    if own_nid is not None:
                        # the return trip: reload the own model afterwards, unless the thief is already away from it
                        own_model = llm_model_key(node_specs[own_nid]) or ""
                        if last_model_by_worker.get(wid) == own_model and (llm_model_key(node) or "") != own_model:
                            cost += model_load_time(own_nid)
                            # Leave only if the wait for the upstream work is expected to outlast the round trip (the
                            # GPUs that must run it first are committed for longer); a wait on work that is running now
                            # (CPU or streaming LLM) is of unknown length and the thief would be called back soon: no steal.
                            if upstream_eta(wid, own_nid, now) <= margin * cost:
                                continue
                    evals[nid] = f"gain={gain:.1f}s load={cost:.1f}s R={work:.1f}s t={t:.3f}s k={len(servers)}"
                    if gain > margin * cost and (best is None or gain - margin * cost > best[0]):
                        best = (gain - margin * cost, nid, planned, gain, cost, work, len(servers), len(ready[nid]))
                if (tj_node is not None and own_nid is None and tj_node not in join_cands and tj_node in task_map
                        and not ready.get(tj_node) and not served.get(wid) and not stealers_of.get(tj_node)
                        and wid not in (node_worker.get(tj_node) if isinstance(node_worker.get(tj_node), (list, tuple)) else (node_worker.get(tj_node),))
                        and join_open(tj_node)
                        and (min_epoch is None or barrier_epoch[tj_node] == min_epoch)
                        and not load_blocks(wid in config_sent, last_model_by_worker.get(wid), llm_model_key(node_specs[tj_node]) or "")):
                    join_cands.append(tj_node)  # the terminal join: a draining GPU joins it before it has a ready instance
                if (best is not None and best[1] in join_cands and self.max_batch_size
                        and remaining_counts.get(best[1], 0) <= thief_window * self.max_batch_size and load_cost(wid, best[1]) > 0
                        and do_join(wid, [best[1]], now)):
                    # The steal that passes is of an operator nothing of which is dispatched yet, and all its instances fit in
                    # the thief's window: the thief would take the whole operator (one GPU serves what the owner and this GPU
                    # could share), so this GPU joins it instead (the sharded dispatch splits it). A GPU that holds the model
                    # already (no load) keeps the steal: it starts at once, a join waits for the sharded dispatch.
                    did = True
                    continue
                if best is None:
                    if saw_candidate:
                        for nid in sorted(evals):  # decline once per (worker, operator)
                            if (wid, nid) not in declined:
                                declined.add((wid, nid))
                                self.steal_stats["declined"] += 1
                                lifespan.mark("steal_declined", role="coordinator", node=nid, to_worker=wid,
                                              reason=evals[nid] + " (gain <= load)")
                    if do_join(wid, join_cands, now):
                        did = True
                    continue
                _, nid, planned, gain, cost, work, k, n_ready = best
                node = node_specs[nid]
                desired = llm_model_key(node) or ""
                for c in list(served.get(wid, ())):
                    if (llm_model_key(node_specs[c]) or "") != desired:
                        release_server(wid, c)  # it changes model: it no longer holds what c needs
                serve(wid, nid)
                thieves.add(wid)
                if last_model_by_worker.get(wid) != desired:
                    task_queues[wid].put(
                        TaskMessage(node_id="__CONFIG__", node=None, config=engine_config(task_map[nid].epoch, node, ack_loaded=True))
                    )
                    lifespan.mark("config_sent", role="coordinator", worker=wid, model=desired)
                    if note_config(wid, desired):
                        loading_until[wid] = now + cost
                    last_model_by_worker[wid] = desired
                self.steal_stats["steals"] += 1
                lifespan.mark(
                    "steal", role="coordinator", node=nid, from_worker=planned, to_worker=wid, n=n_ready,
                    reason=f"gain={gain:.1f}s>load={cost:.1f}s R={work:.1f}s k={k}",
                )
                did = True
            return did

        # ---- early-exit loops (halo.loops): an instance whose exit test holds after
        # iteration i skips every operator of iterations i+1.. (completed without dispatch).
        loop_plan = build_loop_plan(graph, all_nodes)
        loop_exit_iter: Dict[tuple[int, str], int] = {}  # (instance, loop id) -> iteration it exited after
        loop_held: Dict[tuple[int, str], List[str]] = {}  # skipped operators whose dependents wait
        # Operators downstream of skipped ones: until the exit iteration is complete these instances cannot run, so they
        # must not hold an epoch open for the barrier (a later-epoch operator of the exit iteration has to run first).
        # operator -> instance -> number of loops (exited, skipped operators not yet released) holding it: a consumer that
        # follows several loops stays exempt until the last of them releases it.
        release_wait: Dict[str, Dict[int, int]] = defaultdict(dict)
        loop_wait: Dict[tuple[int, str], Set[str]] = {}  # (instance, loop id) -> operators it waits on
        self.loop_rounds = {}

        def finish_node_if_done(nid: str) -> None:
            if nid in task_map and remaining_counts.get(nid, 0) <= 0:
                lifespan.mark("node_complete", role="coordinator", node=nid)
                log_node_done(nid)
                task_map.pop(nid, None)
                ready.pop(nid, None)
                remaining_counts.pop(nid, None)

        def release_skipped(idx: int, lid: str) -> None:
            """Unlock the dependents of the skipped operators once the exit iteration is complete
            for the instance: an operator after the loop may read an output of that iteration
            that is produced after the exit test (a node later in the body, a post-LLM tool)."""
            held = loop_held.get((idx, lid))
            if held is None:
                return
            it = loop_exit_iter[(idx, lid)]
            if not all(n in completed[idx] for n in loop_plan.iter_nodes[(lid, it)]):
                return
            del loop_held[(idx, lid)]
            for c in loop_wait.pop((idx, lid), ()):
                holds = release_wait[c]
                if holds.get(idx, 0) <= 1:
                    holds.pop(idx, None)
                else:
                    holds[idx] -= 1
            for n in held:
                self._unlock_epoch_dependents(
                    finished_node_id=n,
                    context_idx=idx,
                    epoch_dependents=dependents,
                    pending_dependencies=pending_dependencies,
                    completed=completed,
                    ready=ready,
                    ready_nonempty=ready_nonempty,
                )
                finish_node_if_done(n)

        def loop_after_complete(idx: int, nid: str) -> None:
            """Call after ``nid`` completed for instance ``idx`` and its outputs are in the context."""
            if loop_plan is None or nid not in loop_plan.node_iter:
                return
            lid, it = loop_plan.node_iter[nid]
            exit_info = loop_plan.exits.get(nid)
            if (
                exit_info is not None
                and (idx, lid) not in loop_exit_iter
                and exit_holds(exit_info[2], contexts[idx])
            ):
                loop_exit_iter[(idx, lid)] = it
                held: List[str] = []
                for n in loop_plan.later_nodes[(lid, it)]:
                    if n in completed[idx]:
                        continue
                    # Control edges keep every later operator behind this exit test, so none of
                    # them is ready, in flight or dispatched for this instance yet.
                    completed[idx].add(n)
                    remaining_counts[n] -= 1
                    held.append(n)
                    if progress_monitor and is_progress_node(node_specs.get(n)):
                        progress_monitor.record(1)
                loop_held[(idx, lid)] = held
                waiting: Set[str] = set()
                stack = list(held)
                while stack:
                    for child in dependents.get(stack.pop(), ()):
                        if child not in waiting and child not in completed[idx]:
                            waiting.add(child)
                            stack.append(child)
                for child in waiting:
                    release_wait[child][idx] = release_wait[child].get(idx, 0) + 1
                loop_wait[(idx, lid)] = waiting
                # A skipped operator holds no epoch open: once every instance of it is done or skipped it leaves
                # ``task_map`` now (its dependents stay locked until the exit iteration is complete, see
                # ``release_skipped``). Otherwise the epoch barrier would wait on work that never runs.
                for n in held:
                    finish_node_if_done(n)
            if (idx, lid) in loop_held:
                release_skipped(idx, lid)

        while task_map:
            min_epoch_incomplete = None
            if use_barrier and task_map:
                min_epoch_incomplete = min(
                    (barrier_epoch[nid] for nid in task_map
                     if remaining_counts.get(nid, 0) - len(release_wait.get(nid, ())) > 0),
                    default=min(barrier_epoch[nid] for nid in task_map),
                )
            # Drain any node ids that no longer have a pending ready batch
            # (they may have been emptied since the last loop iteration).
            ready_nodes = [nid for nid in ready_nonempty if nid in task_map and ready.get(nid)]
            ready_nonempty.intersection_update(ready_nodes)
            if pf_strict:
                ready_nodes = [nid for nid in ready_nodes if op_open(nid)]  # operator-level precedence
            if min_epoch_incomplete is not None:
                ready_nodes = [nid for nid in ready_nodes if barrier_epoch[nid] == min_epoch_incomplete]
            if ready_nodes:
                if lin is None:
                    ready_heap = [
                        (task_map[nid].epoch, tool_depth.get(nid, 0), plan_order.get(nid, 0), nid) for nid in ready_nodes
                    ]
                else:
                    # a lineage child sorts right before the position of the root of its chain of still active parents
                    ready_heap = []
                    for nid in ready_nodes:
                        root, steps = lin.rank(nid, undispatched_left, serving_workers)
                        ready_heap.append((task_map[root].epoch if root in task_map else task_map[nid].epoch,
                                           tool_depth.get(root, 0), plan_order.get(root, 0), steps, nid))
                heapq.heapify(ready_heap)
            else:
                ready_heap = []

            if steal_blocked:
                # A thief whose own planned work became ready stops taking stolen batches (it finishes the ones it
                # holds, no preemption) and returns to its own model: the preload / dispatch below reload it.
                # If all of its ready own operators use the model of the stolen operator it needs no reload: it goes
                # home (normal window, no thief) but stays a server of the stolen operator, whose remaining instances
                # then go to it (it holds the model) instead of forcing the owner, which may have switched to another
                # model meanwhile, to reload.
                for wid in [x for x in thieves if plan_ready(x)]:
                    thieves.discard(wid)
                    own_models = [llm_model_key(node_specs[nid]) or "" for nid in gpu_preload_plan.get(wid, ())
                                  if undispatched_left(nid) and ready.get(nid)]
                    for cur in list(served.get(wid, ())):
                        keeps = keeps_serving(llm_model_key(node_specs[cur]) or "", own_models)
                        if not keeps:
                            release_server(wid, cur)
                        lifespan.mark("steal_return", role="coordinator", worker=wid, node=cur, keeps_serving=keeps)
                    returned_home.add(wid)
                for wid in list(served):
                    # a home server drops an operator that has nothing left to dispatch (and nothing in flight here)
                    if wid in thieves:
                        continue  # (a thief releases it when idle, in try_steals)
                    for cur in list(served[wid]):
                        if cur not in task_map or (not undispatched_left(cur) and wn_inflight.get((wid, cur), 0) <= 0):
                            release_server(wid, cur)
                    if wid in served and not plan_work_left(wid):
                        thieves.add(wid)  # its own plan is dispatched: nothing but the stolen operators is left, a thief again

            # Idle GPU workers pre-load the next planned LLM model after finishing the current one.
            for wid, worker in worker_by_id.items():
                if worker.kind != "gpu":
                    continue
                if worker_inflight_counts.get(wid, 0) > 0:
                    continue
                if worker_lock_model.get(wid):
                    continue
                if steal_blocked and wid in thieves:
                    continue  # a thief keeps the model it serves until the steal logic releases it or its own work is ready
                plan_nodes = gpu_preload_plan.get(wid, [])
                if not plan_nodes:
                    continue
                if pf_strict:
                    # no preloading: only the first model is loaded ahead (batch start); every later model is loaded by
                    # the dispatch of the operator that needs it, once that operator is the worker's current one
                    first = pf_current(wid) if last_model_by_worker.get(wid) is None else None
                    if first is None:
                        continue
                    plan_nodes = [first]
                    cursor = 0
                    gpu_preload_cursor[wid] = 0
                cursor = gpu_preload_cursor.get(wid, 0)
                while cursor < len(plan_nodes) and (
                    plan_nodes[cursor] not in task_map or (steal_on and not undispatched_left(plan_nodes[cursor]))
                ):
                    cursor += 1  # with stealing: also past operators whose instances are all dispatched (no model to preload)
                gpu_preload_cursor[wid] = cursor
                if served:
                    # An operator whose remaining instances go to another server that holds its model (a thief or a home
                    # server; pick_target prefers the holder, and a server leaves only by the rule above) leaves the owner
                    # nothing to preload for: skip it like an operator that is fully dispatched (the stored cursor stays,
                    # the owner may need the operator again if the server leaves).
                    covered = {n for w2, ns in served.items() if w2 != wid for n in ns
                               if last_model_by_worker.get(w2) == (llm_model_key(node_specs[n]) or "")}
                    while cursor < len(plan_nodes) and (
                        plan_nodes[cursor] in covered or plan_nodes[cursor] not in task_map
                        or not undispatched_left(plan_nodes[cursor])
                    ):
                        cursor += 1
                if cursor >= len(plan_nodes):
                    continue
                preload_node = plan_nodes[cursor]
                if min_epoch_incomplete is not None and barrier_epoch[preload_node] != min_epoch_incomplete:
                    continue
                preload_spec = node_specs.get(preload_node)
                desired_model = (llm_model_key(preload_spec) or "") if preload_spec else ""
                curr_model = last_model_by_worker.get(wid)
                if not desired_model or curr_model == desired_model:
                    continue
                cfg_msg = TaskMessage(
                    node_id="__CONFIG__",
                    node=None,
                    config=engine_config(task_map[preload_node].epoch, preload_spec, ack_loaded=steal_on),
                )
                task_queues[wid].put(cfg_msg)
                lifespan.mark("config_sent", role="coordinator", worker=wid, model=desired_model)
                if steal_on and note_config(wid, desired_model):
                    loading_until[wid] = time.perf_counter() + model_load_time(preload_node)
                last_model_by_worker[wid] = desired_model

            dispatched = False
            auto_held: Set[str] = set()  # GPUs whose free slots are reserved for an earlier-planned operator

            while ready_heap:
                node_id = heapq.heappop(ready_heap)[-1]
                ready_queue = ready.get(node_id)
                if not ready_queue:
                    continue
                if min_epoch_incomplete is not None and barrier_epoch[node_id] != min_epoch_incomplete:
                    continue

                node = node_specs[node_id]
                tail_room: Dict[str, int] = {}
                worker_assignment = node_worker.get(node_id)
                worker_ids_seq = (
                    tuple(worker_assignment)
                    if isinstance(worker_assignment, (list, tuple))
                    else (worker_assignment,)
                )
                if pf_on and node.type != "input":
                    # plan-faithful: the instances go only to those planned workers on which this is the current operator
                    worker_ids_seq = tuple(w for w in worker_ids_seq if w is not None and pf_current(w) == node_id)
                    if not worker_ids_seq:
                        continue
                assigned_worker_id = worker_ids_seq[0] if worker_ids_seq else None
                worker = worker_by_id.get(assigned_worker_id) if assigned_worker_id else None
                if steal_on and is_llm_engine(node.engine) and worker and worker.kind == "gpu":
                    # GPU dispatch window: keep ready instances in the coordinator while every serving GPU
                    # already has ``window`` micro-batches queued or running (they may still move to another GPU).
                    if len(worker_ids_seq) > 1:
                        worker_ids_seq = tuple(w for w in worker_ids_seq if not evicts_next(w, node_id))
                        if not worker_ids_seq:
                            continue
                        assigned_worker_id = worker_ids_seq[0]
                        worker = worker_by_id.get(assigned_worker_id)
                    if len(worker_ids_seq) > 1:
                        if node_id == tj_node and joined & set(worker_ids_seq):
                            tail_room = tail_rooms(node_id, worker_ids_seq)  # the terminal join with joined servers: chunks, no all-server gate
                            if not tail_room:
                                continue
                            worker_ids_seq = tuple(w for w in worker_ids_seq if w in tail_room)
                            assigned_worker_id = worker_ids_seq[0]
                            worker = worker_by_id.get(assigned_worker_id)
                        elif any(at_window(w) or load_blocks(w in config_sent, last_model_by_worker.get(w), llm_model_key(node) or "") for w in worker_ids_seq):
                            continue
                    else:
                        target = pick_target(node_id, llm_model_key(node) or "", worker_ids_seq)
                        if target is None:
                            continue
                        if lin is not None and lin.is_child(node_id) and ready_queue:
                            # a child instance goes to the GPU that ran its parent instance when that GPU can take it
                            hg = lin.home_of(node_id, ready_queue[0])
                            if (hg is not None and hg != target and hg in tuple(worker_ids_seq) + tuple(stealers_of.get(node_id, ()))
                                    and can_take(hg, llm_model_key(node) or "")):
                                target = hg
                        worker_ids_seq = (target,)
                        assigned_worker_id = target
                        worker = worker_by_id.get(target)
                batch_limit = self.max_batch_size
                if tail_room:
                    batch_limit = sum(tail_room.values()) if batch_limit is None else min(batch_limit, sum(tail_room.values()))
                if steal_on and batch_limit is not None and stealers_of.get(node_id):
                    # Tail balancing: with fewer than one full batch per serving GPU left (nothing waiting
                    # on upstream work), split the remaining ready instances evenly over the GPUs that can
                    # take a batch now, but never below HALO_STEAL_MIN_BATCH.
                    if remaining_counts.get(node_id, 0) - len(in_flight[node_id]) == len(ready_queue):
                        desired_key = llm_model_key(node) or ""
                        n_room = sum(1 for w in serving_workers(node_id) if can_take(w, desired_key))
                        if n_room > 1 and len(ready_queue) < batch_limit * n_room:
                            batch_limit = min(batch_limit, max(min_shrunk_batch(), math.ceil(len(ready_queue) / n_room)))
                if auto_on and is_llm_engine(node.engine) and worker and worker.kind == "gpu" and len(worker_ids_seq) == 1:
                    # Fill the engine to its window exactly (the free slots go to this, the earliest-planned ready
                    # operator); wait for a worthwhile number of free slots rather than dispatching dust.
                    room = (thief_window * self.max_batch_size if assigned_worker_id in thieves else auto_cap) - worker_inflight_counts.get(assigned_worker_id, 0)
                    if assigned_worker_id in auto_held:
                        continue
                    if room < min(len(ready_queue), auto_room):
                        auto_held.add(assigned_worker_id)
                        self.auto_stats["held"] += 1
                        continue
                    if batch_limit is None or room < batch_limit:
                        batch_limit = max(1, room)
                        self.auto_stats["trimmed"] += 1
                shard_room: Dict[str, int] | None = None
                if auto_on and is_llm_engine(node.engine) and worker and worker.kind == "gpu" and len(worker_ids_seq) > 1:
                    # Sharded over several GPUs: every shard is limited to its GPU's free room under the cap (the
                    # thief window for a GPU that currently serves another operator as a stealer), with the same
                    # hold rule as the single-GPU case; a GPU without enough room takes no shard of this dispatch.
                    shard_room = {}
                    for w in worker_ids_seq:
                        cap_w = thief_window * self.max_batch_size if w in thieves else auto_cap
                        room_w = cap_w - worker_inflight_counts.get(w, 0)
                        if w in auto_held:
                            continue
                        if room_w < min(len(ready_queue), auto_room):
                            auto_held.add(w)
                            self.auto_stats["held"] += 1
                            continue
                        shard_room[w] = room_w
                    if not shard_room:
                        continue
                    worker_ids_seq = tuple(w for w in worker_ids_seq if w in shard_room)
                    assigned_worker_id = worker_ids_seq[0]
                    worker = worker_by_id.get(assigned_worker_id)
                    total_room = sum(shard_room.values())
                    if batch_limit is None or total_room < batch_limit:
                        batch_limit = max(1, total_room)
                        self.auto_stats["trimmed"] += 1
                if tail_room and len(worker_ids_seq) > 1:
                    shard_room = {w: (min(shard_room[w], tail_room[w]) if shard_room is not None and w in shard_room else tail_room[w])
                                  for w in worker_ids_seq}
                    batch_limit = min(batch_limit, sum(shard_room.values())) if batch_limit is not None else sum(shard_room.values())
                if (lin is not None and lin.is_parent(node_id) and not lin.is_child(node_id) and is_llm_engine(node.engine) and worker and worker.kind == "gpu"
                        and ready_queue and any(
                            c in task_map and undispatched_left(c) and set(serving_workers(c)) & set(serving_workers(node_id))
                            for c in lin.children_of.get(node_id, ()))):
                    # lineage limit (halo/lineage.py): a chain's first operator is held back while the instances in
                    # flight on the GPU already fill what its KV cache can run, if the cost model says the reuse of the
                    # children's prefixes pays more than the limit costs; a GPU whose cache holds the micro-batch, and an
                    # idle one, are never held
                    lin_model = llm_model_key(node) or ""
                    p0, o0 = lin_prompt(node_id, ready_queue[0]), lin_out_tokens(node_id)
                    rooms = {w: lin.room(node_id, w, lin_model, p0, o0, len(ready_queue), worker_inflight_counts.get(w, 0), lin_finished)
                             for w in worker_ids_seq}
                    if all(r is None for r in rooms.values()):
                        rooms = {}
                    rooms = {w: (r if r is not None else 1 << 30) for w, r in rooms.items()}
                    if not rooms:
                        pass
                    elif len(worker_ids_seq) == 1:
                        if rooms[worker_ids_seq[0]] <= 0:
                            lin.stats["capped"] += 1
                            continue
                        if batch_limit is None or rooms[worker_ids_seq[0]] < batch_limit:
                            batch_limit = rooms[worker_ids_seq[0]]
                            lin.stats["capped"] += 1
                    else:
                        open_ws = tuple(w for w in worker_ids_seq if rooms[w] > 0)
                        if not open_ws:
                            lin.stats["capped"] += 1
                            continue
                        shard_room = {w: (min(shard_room[w], rooms[w]) if shard_room is not None else rooms[w]) for w in open_ws
                                      if shard_room is None or w in shard_room}
                        if not shard_room:
                            continue
                        worker_ids_seq = tuple(w for w in worker_ids_seq if w in shard_room)
                        assigned_worker_id = worker_ids_seq[0]
                        worker = worker_by_id.get(assigned_worker_id)
                        total_room = sum(shard_room.values())
                        if batch_limit is None or total_room < batch_limit:
                            batch_limit = max(1, total_room)
                            lin.stats["capped"] += 1
                if self.max_tool_inflight is not None and worker and worker.kind != "gpu":
                    budget = self.max_tool_inflight - worker_inflight_counts.get(assigned_worker_id, 0)
                    if budget <= 0:
                        continue  # backpressure: keep the task ready until the backend drains
                    batch_limit = budget if batch_limit is None else min(batch_limit, budget)
                batch_indices: List[int] = []
                lin_skipped: List[int] = []
                lin_pref = None
                if (lin is not None and lin.is_child(node_id) and len(worker_ids_seq) == 1
                        and len(serving_workers(node_id)) > 1):
                    lin_pref = worker_ids_seq[0]  # several GPUs serve this operator: take the instances whose parent ran here
                while ready_queue and (batch_limit is None or len(batch_indices) < batch_limit):
                    idx = ready_queue.popleft()
                    if idx in in_flight[node_id] or node_id in completed[idx]:
                        continue
                    if lin_pref is not None:
                        hg = lin.home_of(node_id, idx)
                        if hg is not None and hg != lin_pref and hg in serving_workers(node_id) and can_take(hg, llm_model_key(node) or ""):
                            lin_skipped.append(idx)  # its home GPU can take it: it goes there in the next pass
                            continue
                    batch_indices.append(idx)
                for idx in reversed(lin_skipped):
                    ready_queue.appendleft(idx)
                if not ready_queue:
                    ready_nonempty.discard(node_id)

                if not batch_indices:
                    continue

                if node.type == "input":
                    log_node_start(node_id)
                    for idx in batch_indices:
                        # Input nodes just validate and passthrough existing context entries.
                        outputs: Dict[str, Any] = {}
                        for name in node.outputs:
                            if name not in contexts[idx]:
                                raise RuntimeError(
                                    f"Input node '{node.id}' missing initial value for output '{name}'."
                                )
                            outputs[name] = contexts[idx][name]
                        contexts[idx].update(outputs)
                        completed[idx].add(node_id)
                        remaining_counts[node_id] -= 1
                        completed_units += 1
                        self._unlock_epoch_dependents(
                            finished_node_id=node_id,
                            context_idx=idx,
                            epoch_dependents=dependents,
                            pending_dependencies=pending_dependencies,
                            completed=completed,
                            ready=ready,
                            ready_nonempty=ready_nonempty,
                        )
                    if remaining_counts[node_id] <= 0:
                        lifespan.mark("node_complete", role="coordinator", node=node_id)
                        log_node_done(node_id)
                        task_map.pop(node_id, None)
                        ready.pop(node_id, None)
                        remaining_counts.pop(node_id, None)
                    dispatched = True
                    continue

                task = task_map[node_id]
                def slice_context(idx: int) -> Dict[str, Any]:
                    ctx = contexts[idx]
                    if not node.inputs:
                        return dict(ctx)  # no declared inputs: the whole context, as serial and OpWise pass it
                    return {key: ctx[key] for key in node.inputs if key in ctx}

                context_batch = [slice_context(idx) for idx in batch_indices]

                # Per-GPU model serialization: switching models on a GPU waits for in-flight batches to finish
                desired_model = (llm_model_key(node) or "") if is_llm_engine(node.engine) else None
                if worker_ids_seq and all(worker_by_id.get(wid) and worker_by_id[wid].kind == "gpu" for wid in worker_ids_seq):
                    model_conflict = False
                    for wid in worker_ids_seq:
                        locked_model = worker_lock_model.get(wid)
                        if locked_model is None:
                            continue
                        if desired_model == locked_model:
                            continue
                        if worker_inflight_counts[wid] > 0:
                            model_conflict = True
                            break
                        if worker_has_ready_same_model(locked_model, wid):
                            model_conflict = True
                            break
                    if model_conflict:
                        # Restore contexts back to the ready queue so they are not dropped.
                        for idx in reversed(batch_indices):
                            ready_queue.appendleft(idx)
                        if ready_queue:
                            ready_nonempty.add(node_id)
                        continue

                if is_llm_engine(node.engine):
                    for wid in worker_ids_seq:
                        curr_model = last_model_by_worker.get(wid)
                        if curr_model != desired_model:
                            cfg_msg = TaskMessage(
                                node_id="__CONFIG__",
                                node=None,
                                config=engine_config(task.epoch, node, ack_loaded=steal_on),
                            )
                            task_queues[wid].put(cfg_msg)
                            lifespan.mark("config_sent", role="coordinator", worker=wid, model=desired_model)
                            if steal_on and note_config(wid, desired_model):
                                loading_until[wid] = time.perf_counter() + model_load_time(node_id)
                            last_model_by_worker[wid] = desired_model

                if len(worker_ids_seq) > 1 and is_llm_engine(node.engine):
                    shards: Dict[str, List[int]] = {wid: [] for wid in worker_ids_seq}
                    # Load-aware sharding: prefer GPUs with fewer in-flight batches (capacity-adjusted).
                    load_est: Dict[str, float] = {}
                    for wid in worker_ids_seq:
                        worker = worker_by_id.get(wid)
                        capacity = worker.capacity if worker and worker.capacity else 1.0
                        capacity = capacity if capacity > 0 else 1.0
                        load_est[wid] = worker_inflight_counts.get(wid, 0) / capacity
                    for idx in batch_indices:
                        open_wids = [w for w in worker_ids_seq if shard_room is None or len(shards[w]) < shard_room[w]]
                        wid = min(open_wids or worker_ids_seq, key=lambda w: load_est.get(w, 0.0))
                        if lin is not None:
                            hg = lin.home_of(node_id, idx)
                            if hg is not None and hg in open_wids:
                                wid = hg  # the GPU that ran this instance's parent
                        shards[wid].append(idx)
                        load_est[wid] += 1.0  # optimistic reservation to balance within this dispatch
                    for wid, idxs in shards.items():
                        if not idxs:
                            continue
                        if lin is not None and (lin.is_parent(node_id) or lin.is_child(node_id)):
                            lin.note_dispatch(node_id, idxs, wid,
                                              [lin_tokens(node_id, i) for i in idxs])
                        batch = [slice_context(i) for i in idxs]
                        msg = TaskMessage(
                            node_id=node_id,
                            node=node,
                            context_slices=batch,
                            context_indices=idxs,
                        )
                        task_queues[wid].put(msg)
                        mark_dispatch(node_id, wid, len(idxs))
                        log_node_start(node_id)
                    for wid in worker_ids_seq:
                        idxs = shards.get(wid, [])
                        if not idxs:
                            continue
                        if worker_by_id.get(wid) and worker_by_id[wid].kind == "gpu":
                            if steal_on:
                                if worker_inflight_counts[wid] <= 0:
                                    busy_mark[wid] = time.perf_counter()
                                bid = next(batch_ids)
                                batch_left[bid] = len(idxs)
                                batch_owner[bid] = wid
                                batch_node[bid] = node_id
                                batch_n[bid] = len(idxs)
                                worker_batches[wid] += 1
                                wn_inflight[(wid, node_id)] += len(idxs)
                                for ctx_idx in idxs:
                                    inflight_batch[(node_id, ctx_idx)] = bid
                            worker_lock_model[wid] = desired_model
                            worker_inflight_counts[wid] += len(idxs)
                            note_outstanding(wid)
                            for ctx_idx in idxs:
                                inflight_worker[(node_id, ctx_idx)] = wid
                    for idx in batch_indices:
                        in_flight[node_id].add(idx)
                    dispatched = True
                else:
                    wid = worker_ids_seq[0]
                    if (lin is not None and worker and worker.kind == "gpu" and is_llm_engine(node.engine)
                            and (lin.is_parent(node_id) or lin.is_child(node_id))):
                        lin.note_dispatch(node_id, batch_indices, wid,
                                          [lin_tokens(node_id, i) for i in batch_indices])
                    msg = TaskMessage(
                        node_id=node_id,
                        node=node,
                        context_slices=context_batch,
                        context_indices=batch_indices,
                        priority=(
                            (cpu_rank.get(node_id, (task.epoch, 0.0))[0], tool_depth.get(node_id, 0),
                             cpu_rank.get(node_id, (task.epoch, 0.0))[1], plan_order.get(node_id, 0))
                            if worker is None or worker.kind != "gpu"
                            else None
                        ),
                    )
                    task_queues[wid].put(msg)
                    mark_dispatch(node_id, wid, len(batch_indices))
                    log_node_start(node_id)
                    if steal_on and worker and worker.kind == "gpu":
                        if worker_inflight_counts[wid] <= 0:
                            busy_mark[wid] = time.perf_counter()
                        bid = next(batch_ids)
                        batch_left[bid] = len(batch_indices)
                        batch_owner[bid] = wid
                        batch_node[bid] = node_id
                        batch_n[bid] = len(batch_indices)
                        worker_batches[wid] += 1
                        wn_inflight[(wid, node_id)] += len(batch_indices)
                        for idx in batch_indices:
                            inflight_batch[(node_id, idx)] = bid
                    worker_inflight_counts[wid] += len(batch_indices)
                    if worker and worker.kind == "gpu":
                        note_outstanding(wid)
                        worker_lock_model[wid] = desired_model
                        for idx in batch_indices:
                            inflight_worker[(node_id, idx)] = wid
                    for idx in batch_indices:
                        in_flight[node_id].add(idx)
                        if worker is None or worker.kind != "gpu":
                            inflight_worker[(node_id, idx)] = wid
                    dispatched = True

            if steal_on and try_steals(min_epoch_incomplete):
                dispatched = True  # a new server for some operator: dispatch to it in the next pass

            if dispatched:
                continue

            if not any(in_flight.values()):
                # Try to rebuild ready queues in case of lost wakeups.
                requeued = 0
                for ctx_idx in range(batch_size):
                    for nid, deps in pending_dependencies[ctx_idx].items():
                        if deps:
                            continue
                        if nid in completed[ctx_idx]:
                            continue
                        if ctx_idx in in_flight[nid]:
                            continue
                        ready.setdefault(nid, deque()).append(ctx_idx)
                        ready_nonempty.add(nid)
                        requeued += 1
                if requeued:
                    LOGGER.warning(
                        "%s[Processor] rebuilt ready queues (%d contexts) progress db=%d/%d llm=%d/%d total=%d/%d%s",
                        _RED,
                        requeued,
                        db_done_units,
                        db_total_units,
                        llm_done_units,
                        llm_total_units,
                        db_done_units + llm_done_units,
                        total_work,
                        _RESET,
                    )
                    continue

                if self.debug_log:
                    stuck_nodes = sorted(nid for nid, cnt in remaining_counts.items() if cnt > 0)
                    pending_ctx0 = {
                        nid: sorted(pending_dependencies[0].get(nid, set()))
                        for nid in stuck_nodes
                    } if pending_dependencies else {}
                    LOGGER.error(
                        "%s[Processor] stalled: remaining_nodes=%s pending_deps_ctx0=%s "
                        "progress db=%d/%d llm=%d/%d total=%d/%d%s",
                        _RED,
                        stuck_nodes,
                        pending_ctx0,
                        db_done_units,
                        db_total_units,
                        llm_done_units,
                        llm_total_units,
                        db_done_units + llm_done_units,
                        total_work,
                        _RESET,
                    )
                break

            try:
                # Unified in-process queue: CPU threads put directly, a bridge
                # thread forwards GPU mp.Queue messages here. Wake up periodically
                # to notice a GPU worker that died without reporting (e.g. killed
                # by its serving engine after a CUDA error).
                result = result_queue.get(timeout=_LIVENESS_POLL_S)
            except queue.Empty:
                dead = {wid: h.exitcode for wid, h in gpu_processes.items() if not h.is_alive()}
                if dead:
                    raise WorkerDiedError(f"GPU worker(s) exited without reporting a result: {dead}")
                dead_senders = [wid for wid, q in task_queues.items() if isinstance(q, _AsyncTaskQueue) and not q.is_alive()]
                if dead_senders:  # a sender thread only ends after a stop message
                    raise WorkerDiedError(f"sender thread(s) of GPU worker(s) {dead_senders} exited with work in flight")
                continue
            if result.fatal:  # the coordinator's own sender failed (see _AsyncTaskQueue)
                raise WorkerDiedError(
                    f"Node {result.node_id} failed for contexts {result.context_indices or 'unknown'}: {result.error}"
                )
            if result.loaded_ack:
                if steal_on:
                    # The acknowledgement answers the oldest unanswered configuration of this worker; only one that
                    # loaded a model closes a load (a no-op configuration's quick answer is no load time).
                    queue_w = pending_acks[result.worker_id]
                    sent = queue_w.popleft() if queue_w else None
                    now_t = time.perf_counter()
                    if sent is not None:
                        estimator.note_load(sent[1], now_t - sent[0], first=sent[2])
                        if busy_mark.get(result.worker_id) is not None:
                            busy_mark[result.worker_id] = now_t  # the model is loaded: busy time starts now
                    if not any(e is not None for e in queue_w):  # no load of this worker is still outstanding
                        config_sent.pop(result.worker_id, None)
                        loading_until.pop(result.worker_id, None)
                continue
            self._record_worker_metrics(result.stats)
            node_id = result.node_id
            worker_id = result.worker_id
            if worker_id is None and result.context_indices:
                worker_id = inflight_worker.get((node_id, result.context_indices[0]))
            # A concurrent CPU worker reports the union of its tasks' busy intervals (its tasks
            # overlap); otherwise the task's own duration is the worker's busy time.
            result_stats = result.stats or {}
            busy_time = float(result_stats.get("worker_busy_s", result_stats.get("node_total_time")) or 0.0)
            if worker_id and busy_time >= 0:
                worker = worker_by_id.get(worker_id)
                worker_kind = worker.kind if worker else None
                metrics.record_worker_busy_time(worker_id, busy_time, kind=worker_kind)
            if node_id not in task_map:
                continue

            if steal_on and worker_id in worker_by_id and worker_by_id[worker_id].kind == "gpu" and result.error is None:
                now_t = time.perf_counter()
                mark_t = busy_mark.get(worker_id)
                estimator.note_results(
                    node_id,
                    len(result.context_indices),
                    now_t - mark_t if mark_t is not None else 0.0,
                    planned_per_instance(node_id),
                    worker=worker_id if gpu_streams else None,
                )
                busy_mark[worker_id] = now_t

            for idx in result.context_indices:
                in_flight[node_id].discard(idx)

            if result.error is not None:
                raise RuntimeError(
                    f"Node {node_id} failed for contexts {result.context_indices or 'unknown'}: "
                    f"{result.error}"
                )
            node = node_specs.get(node_id)
            if progress_monitor and is_progress_node(node):
                progress_monitor.record(len(result.context_indices))

            wid_entry = node_worker.get(node_id)
            wid_seq = wid_entry if isinstance(wid_entry, (list, tuple)) else (wid_entry,)

            outputs_batch = result.outputs or [{} for _ in result.context_indices]
            if len(outputs_batch) != len(result.context_indices):
                raise RuntimeError(
                    f"Node {node_id} produced {len(outputs_batch)} outputs "
                    f"for {len(result.context_indices)} contexts."
                )

            for idx, outputs in zip(result.context_indices, outputs_batch):
                if outputs:
                    contexts[idx].update(outputs)
                completed[idx].add(node_id)
                remaining_counts[node_id] -= 1
                completed_units += 1
                node = node_specs.get(node_id)
                if node and is_llm_engine(node.engine):
                    llm_done_units += 1
                else:
                    db_done_units += 1
                wid_for_idx = inflight_worker.pop((node_id, idx), None)
                if steal_on:
                    bid = inflight_batch.pop((node_id, idx), None)
                    if bid is not None:
                        wn_inflight[(batch_owner[bid], node_id)] -= 1
                        batch_left[bid] -= 1
                        if batch_left[bid] <= 0:
                            del batch_left[bid]
                            worker_batches[batch_owner.pop(bid)] -= 1
                            batch_node.pop(bid, None)
                            batch_n.pop(bid, None)
                if wid_for_idx is not None:
                    worker_inflight_counts[wid_for_idx] = max(0, worker_inflight_counts[wid_for_idx] - 1)
                    if worker_inflight_counts[wid_for_idx] == 0:
                        locked_model = worker_lock_model.get(wid_for_idx)
                        if locked_model is not None and not worker_has_ready_same_model(locked_model, wid_for_idx):
                            worker_lock_model[wid_for_idx] = None
                loop_after_complete(idx, node_id)
                self._unlock_epoch_dependents(
                    finished_node_id=node_id,
                    context_idx=idx,
                    epoch_dependents=dependents,
                    pending_dependencies=pending_dependencies,
                    completed=completed,
                    ready=ready,
                    ready_nonempty=ready_nonempty,
                )

            if steal_on and worker_id in worker_by_id and worker_inflight_counts.get(worker_id, 0) <= 0:
                busy_mark[worker_id] = None
            lifespan.mark("result", role="coordinator", node=node_id, worker=worker_id, n=len(result.context_indices))
            if remaining_counts.get(node_id, 0) <= 0:
                lifespan.mark("node_complete", role="coordinator", node=node_id)
                log_node_done(node_id)
                task_map.pop(node_id, None)
                ready.pop(node_id, None)
                remaining_counts.pop(node_id, None)

        if lin is not None and not task_map:
            self.lineage_stats = dict(lin.stats)
            lifespan.mark("lineage_stats", role="coordinator", **lin.stats)
        if steal_on and not task_map:
            leaked = {
                "worker_batches": {w: c for w, c in worker_batches.items() if c},
                "batch_left": len(batch_left),
                "inflight_batch": len(inflight_batch),
                "wn_inflight": {k: c for k, c in wn_inflight.items() if c},
            }
            if any(leaked.values()):
                raise RuntimeError(f"tail steal bookkeeping leaked at the end of the batch: {leaked}")

        if loop_plan is not None:
            bounds: Dict[str, int] = {}
            for (lid, it) in loop_plan.iter_nodes:
                bounds[lid] = max(bounds.get(lid, 0), it + 1)
            for lid, bound in bounds.items():
                self.loop_rounds[lid] = [loop_exit_iter.get((i, lid), bound - 1) + 1 for i in range(batch_size)]

    @staticmethod
    def _tool_feed_depths(graph: GraphSpec, node_ids: Set[str]) -> Dict[str, int]:
        """Depth of the LLM operators each non-LLM node feeds (shallower first).

        The depth of an LLM operator is the number of LLM operators on the longest
        chain ending at it. A tool node takes the smallest depth among the LLM
        operators it feeds (through other tool nodes); one that feeds none (post-LLM
        work) takes the depth of the deepest LLM operator before it, plus one.
        """
        succ: Dict[str, List[str]] = defaultdict(list)
        pred: Dict[str, List[str]] = defaultdict(list)
        for edge in graph.edges:
            if edge.source in graph.nodes and edge.target in graph.nodes:
                succ[edge.source].append(edge.target)
                pred[edge.target].append(edge.source)
        memo: Dict[str, int] = {}

        def depth(nid: str, visiting: frozenset = frozenset()) -> int:
            # LLM operators on the longest chain ending at nid (counting nid if it is one).
            if nid in memo:
                return memo[nid]
            own = 1 if is_llm_engine(graph.nodes[nid].engine) else 0
            best = 0
            for parent in pred.get(nid, ()):
                if parent not in visiting:
                    best = max(best, depth(parent, visiting | {nid}))
            memo[nid] = best + own
            return memo[nid]

        def fed_depths(nid: str, seen: Set[str]) -> List[int]:
            out: List[int] = []
            for child in succ.get(nid, ()):
                if child in seen:
                    continue
                seen.add(child)
                if is_llm_engine(graph.nodes[child].engine):
                    out.append(depth(child))
                else:
                    out.extend(fed_depths(child, seen))
            return out

        result: Dict[str, int] = {}
        for nid in node_ids:
            node = graph.nodes.get(nid)
            if node is None or is_llm_engine(node.engine):
                continue
            fed = fed_depths(nid, {nid})
            result[nid] = min(fed) if fed else depth(nid) + 1
        return result

    def _cpu_task_ranks(self, graph: GraphSpec, task_map: Mapping[str, ExecutionTask],
                        node_ids: Set[str]) -> Dict[str, tuple[int, float]]:
        """(epoch, -T) of every non-LLM node, the first and third keys of its CPU priority.

        epoch: the node's planned epoch, lowered to the latest epoch among the LLM parents of an operator it feeds
        that is the first operator planned on a GPU. The processor loads that GPU's model when the batch starts, so the
        operator can run as soon as its inputs are ready; an idle GPU costs the planner nothing, so the plan may put
        the operator, and with it its inputs, one epoch after the epoch they could be served in.
        T: the planner's cost of the LLM operator the node feeds (the largest if several): within an epoch the inputs
        of the operator that sets the epoch's max_w T_w are served first. 0 for a node that feeds no LLM operator, and
        for every node without a planner cost model.
        """
        succ: Dict[str, List[str]] = defaultdict(list)
        pred: Dict[str, List[str]] = defaultdict(list)
        for edge in graph.edges:
            if edge.source in graph.nodes and edge.target in graph.nodes:
                succ[edge.source].append(edge.target)
                pred[edge.target].append(edge.source)

        def is_llm(nid: str) -> bool:
            return is_llm_engine(graph.nodes[nid].engine)

        def nearest_llm(start: str, nbrs: Mapping[str, List[str]]) -> Set[str]:
            # LLM operators reached from ``start`` through non-LLM nodes only
            out: Set[str] = set()
            stack, seen = list(nbrs.get(start, ())), {start}
            while stack:
                nid = stack.pop()
                if nid in seen:
                    continue
                seen.add(nid)
                if is_llm(nid):
                    out.add(nid)
                else:
                    stack.extend(nbrs.get(nid, ()))
            return out

        def gpus(task: ExecutionTask) -> tuple:
            w = task.worker_id
            return tuple(str(x) for x in w) if isinstance(w, (list, tuple)) else (str(w),)

        order = {nid: i for i, nid in enumerate(task_map)}
        first_on_gpu: Dict[str, str] = {}
        for nid, task in task_map.items():
            if nid in graph.nodes and is_llm(nid):
                for w in gpus(task):
                    cur = first_on_gpu.get(w)
                    if cur is None or (task.epoch, order[nid]) < (task_map[cur].epoch, order[cur]):
                        first_on_gpu[w] = nid
        openers = set(first_on_gpu.values())
        cm = self.steal_cost_model
        cost: Dict[str, float] = {}

        def planner_cost(nid: str) -> float:
            if nid not in cost:
                val = 0.0
                if cm is not None:
                    try:
                        val = float(cm._exec_cost(graph.nodes[nid], None))
                    except Exception:
                        val = 0.0
                cost[nid] = val
            return cost[nid]

        ranks: Dict[str, tuple[int, float]] = {}
        for nid in node_ids:
            task = task_map.get(nid)
            if task is None or nid not in graph.nodes or is_llm(nid):
                continue
            fed = nearest_llm(nid, succ)
            epoch = task.epoch
            for v in fed & openers:
                parents = [task_map[p].epoch for p in nearest_llm(v, pred) if p in task_map]
                epoch = min(epoch, max(parents, default=0))
            ranks[nid] = (epoch, -max((planner_cost(v) for v in fed), default=0.0))
        return ranks

    def _unlock_epoch_dependents(
        self,
        *,
        finished_node_id: str,
        context_idx: int,
        epoch_dependents: Dict[str, List[str]],
        pending_dependencies: List[Dict[str, Set[str]]],
        completed: List[Set[str]],
        ready: Dict[str, Deque[int]],
        ready_nonempty: Set[str] | None = None,
    ) -> None:
        for child in epoch_dependents.get(finished_node_id, []):
            deps = pending_dependencies[context_idx][child]
            deps.discard(finished_node_id)
            if not deps and child not in completed[context_idx]:
                ready.setdefault(child, deque()).append(context_idx)
                if ready_nonempty is not None:
                    ready_nonempty.add(child)

    def _record_worker_metrics(self, stats: Mapping[str, Any] | None) -> None:
        if not stats:
            return
        db_calls = int(stats.get("db_calls") or 0)
        db_time = float(stats.get("db_time") or 0.0)
        if db_calls > 0 and db_time >= 0:
            metrics.record_query_execution_time(db_time, count=db_calls)
        api_calls = int(stats.get("api_calls") or stats.get("http_calls") or 0)
        api_time = float(stats.get("api_time") or stats.get("http_time") or 0.0)
        if api_calls > 0 and api_time >= 0:
            metrics.record_api_execution_time(api_time, count=api_calls)
        llm_calls = int(stats.get("llm_calls") or 0)
        llm_time = float(stats.get("llm_time") or 0.0)
        llm_prompts = int(stats.get("llm_prompts") or 0)
        if llm_calls > 0 and llm_time >= 0:
            metrics.record_llm_execution_time(
                llm_time,
                call_count=llm_calls,
                prompt_count=llm_prompts,
            )
        model_inits = int(stats.get("model_init_calls") or 0)
        model_init_time = float(stats.get("model_init_time") or 0.0)
        if model_inits > 0 and model_init_time >= 0:
            metrics.record_model_init_time(model_init_time, count=model_inits)
