from __future__ import annotations

import heapq
import itertools
import logging
import multiprocessing as mp
import os
import queue
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Mapping
import threading
import time

from . import lifecycle, lifespan
from .db import DatabaseExecutor, DefaultDatabaseExecutor
from .engines import make_llm_provider
from .models import ExecutionPlan, Node, is_llm_engine
from .planfaith import plan_faithful_enabled
from .utils import env_flag
from .executor import (
    BatchMemo,
    DBNodeExecutor,
    HTTPNodeExecutor,
    ProcessorNodeExecutor,
    VLLMNodeExecutor,
    sql_is_write,
    task_priority,
    task_stats,
)

LOGGER = logging.getLogger(__name__)
_RED = "\033[31m"
_RESET = "\033[0m"

# GPU worker mode. Streaming (True) admits every task of the loaded vLLM model into
# the engine at once and reports each instance when it finishes; blocking (False) runs
# one micro-batch at a time and reports it whole. ``worker_process_loop`` is blocking
# unless ``engine_kwargs["gpu_streaming"]`` is True, so Serial/OpWise/baselines are never
# affected. Only ``MultiProcessGraphProcessor`` sets it, from this default, overridable
# with the env var HALO_GPU_STREAMING (0/1) or its own ``engine_kwargs["gpu_streaming"]``.
GPU_STREAMING_DEFAULT = False
# Streaming results are batched: a message goes out once this many instances have
# finished or the oldest finished one has waited this long (HALO_STREAM_FLUSH_COUNT /
# HALO_STREAM_FLUSH_INTERVAL_S, or engine_kwargs["stream_flush_count"/"stream_flush_interval_s"]).
STREAM_FLUSH_COUNT_DEFAULT = 64
STREAM_FLUSH_INTERVAL_S_DEFAULT = 0.2
_HEALTH_POLL_S = 2.0


@dataclass(slots=True)
class TaskMessage:
    """Message sent from the main process to a worker."""

    node_id: str
    node: Node | None
    context_slices: List[Dict[str, Any]] = field(default_factory=list)
    context_indices: List[int] = field(default_factory=list)
    is_stop: bool = False
    config: Dict[str, Any] | None = None
    # CPU tasks only: the scheduler's dispatch priority, (epoch, depth of the LLM
    # operators the node feeds, plan order), smaller first. None: arrival order.
    priority: tuple | None = None


@dataclass(slots=True)
class ResultMessage:
    """Result message returned from a worker to the main process."""

    node_id: str
    worker_id: str | None = None
    context_indices: List[int] = field(default_factory=list)
    outputs: List[Dict[str, Any]] | None = None
    error: str | None = None
    stats: Dict[str, Any] | None = None
    # Structural markers (the node id is never used to tell them apart from results):
    # ``loaded_ack``: a GPU worker's answer to a ``__CONFIG__`` with ``ack_loaded``;
    # ``fatal``: the coordinator's own sender failed for this task (error is set); the batch aborts.
    loaded_ack: bool = False
    fatal: bool = False


LOADED_ACK = "__LOADED__"  # node id carried by an acknowledgement (reserved; see parser.RESERVED_NODE_IDS)


def engine_config(epoch: int, node: Node, ack_loaded: bool = False) -> Dict[str, Any]:
    """``__CONFIG__`` payload telling a GPU worker which model / engine to host.

    With ``ack_loaded`` the worker answers once it has handled the config (model loaded,
    or already loaded) with an empty ``ResultMessage`` whose ``loaded_ack`` field is set.
    """
    config: Dict[str, Any] = {"epoch": epoch, "model": node.model or "", "engine": node.engine}
    if ack_loaded:
        config["ack_loaded"] = True
    return config

def configure_device_env(device: str) -> None:
    """Configure the environment from Worker.device (e.g., CUDA_VISIBLE_DEVICES)."""
    if device.startswith("cuda:"):
        try:
            idx = int(device.split(":")[1])
            os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
        except Exception:
            pass


def _env_number(name: str, default: float, cast: Callable[[str], Any]) -> Any:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        return default


def with_gpu_streaming(engine_kwargs: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Copy of ``engine_kwargs`` with ``gpu_streaming`` set explicitly, for the processor
    that wants streaming GPU workers. Precedence: its own entry, then HALO_GPU_STREAMING,
    then ``GPU_STREAMING_DEFAULT``."""
    kwargs = dict(engine_kwargs or {})
    if plan_faithful_enabled():
        kwargs["gpu_streaming"] = False  # plan-faithful: blocking GPU workers, no overlap on a worker
    elif kwargs.get("gpu_streaming") is None:
        kwargs["gpu_streaming"] = env_flag("HALO_GPU_STREAMING", GPU_STREAMING_DEFAULT)
    return kwargs


def pop_streaming_settings(engine_kwargs: Dict[str, Any]) -> tuple[bool, int, float]:
    """Remove the GPU-worker mode switches from ``engine_kwargs`` (they are not vLLM
    arguments) and return ``(streaming, flush_count, flush_interval_s)``.

    Streaming is off unless ``gpu_streaming`` is explicitly true (no env var is
    consulted here); the flush thresholds fall back to env vars, then defaults.
    """
    mode = engine_kwargs.pop("gpu_streaming", None)
    count = engine_kwargs.pop("stream_flush_count", None)
    interval = engine_kwargs.pop("stream_flush_interval_s", None)
    if count is None:
        count = _env_number("HALO_STREAM_FLUSH_COUNT", STREAM_FLUSH_COUNT_DEFAULT, int)
    if interval is None:
        interval = _env_number("HALO_STREAM_FLUSH_INTERVAL_S", STREAM_FLUSH_INTERVAL_S_DEFAULT, float)
    return bool(mode), max(1, int(count)), max(0.0, float(interval))


def _merge_stats(a: Dict[str, Any] | None, b: Dict[str, Any] | None) -> Dict[str, Any]:
    if not a:
        return b or {}
    if not b:
        return dict(a)
    merged = dict(a)
    for key, val in b.items():
        if isinstance(val, (int, float)) and isinstance(merged.get(key), (int, float)):
            merged[key] = merged.get(key, 0) + val
        else:
            merged[key] = val
    return merged


class _StreamTask:
    """One ``TaskMessage`` admitted into the streaming engine."""

    __slots__ = ("node", "contexts", "indices", "pending", "failed")

    def __init__(self, node: Node, contexts: List[Dict[str, Any]], indices: List[int]) -> None:
        self.node = node
        self.contexts = contexts
        self.indices = indices
        self.pending = set(range(len(contexts)))  # positions still in the engine
        self.failed = False


class _StreamingWorker:
    """GPU worker loop that keeps receiving tasks while requests are in flight.

    A task for the loaded vLLM model is admitted into the engine at once (so the
    engine batches across tasks and never idles on a micro-batch tail). Finished
    instances are parsed and reported in partial ``ResultMessage``s, flushed when
    ``flush_count`` instances accumulated or the oldest waited ``flush_interval``
    seconds, or when nothing is left in flight.

    Stats per message: ``llm_prompts`` counts its instances (sums to the number of
    prompts); ``llm_time`` and ``node_total_time`` are the wall-clock time since the
    previous message while the worker had LLM work in flight (sums to the worker's
    LLM-busy time, never to summed request latencies); ``llm_calls`` is 1 per message.
    Model-init time rides on the first message after the model was loaded.

    A ``__CONFIG__`` for another model is held (with everything behind it) until
    nothing is in flight; the old engine is then shut down (GPU memory released)
    before the new one loads. Stop aborts in-flight requests and exits.
    """

    def __init__(
        self,
        worker_id: str,
        task_queue: Any,
        result_queue: Any,
        node_executor: VLLMNodeExecutor,
        flush_count: int,
        flush_interval: float,
    ) -> None:
        self.worker_id = worker_id
        self.task_queue = task_queue
        self.result_queue = result_queue
        self.executor = node_executor
        self.flush_count = flush_count
        self.flush_interval = flush_interval
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.held: Deque[TaskMessage] = deque()  # received, not yet handled (in order)
        self.tasks: Dict[int, _StreamTask] = {}
        self.task_ids = itertools.count()
        self.inflight = 0
        self.buffer: Dict[str, List[tuple[int, Dict[str, Any]]]] = {}
        self.buffered = 0
        self.buffer_since = 0.0
        self.mark: float | None = None  # start of the not-yet-accounted busy interval
        self.current_model: str | None = None
        self.current_engine: str | None = None
        self.pending_init_stats: Dict[str, Any] | None = None
        self.node_inflight: Dict[str, int] = {}  # lifespan marks only
        self.node_admitted: set[str] = set()

    # ---- main loop -----------------------------------------------------------

    def run(self) -> None:
        threading.Thread(target=self._read_tasks, name="halo-task-reader", daemon=True).start()
        while True:
            stop = self._handle(self._next_event())
            while not stop:  # drain what is already there before flushing
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    break
                stop = self._handle(event)
            if stop:
                break
            self._process_held()
            self._maybe_flush()
        self._close()

    def _read_tasks(self) -> None:
        while True:
            task = self.task_queue.get()
            self.events.put(("task", task))
            if task.is_stop:
                return

    def _next_event(self) -> tuple | None:
        timeout: float | None = None
        if self.buffered:
            timeout = max(0.0, self.buffer_since + self.flush_interval - time.perf_counter())
        if self.inflight:
            timeout = _HEALTH_POLL_S if timeout is None else min(timeout, _HEALTH_POLL_S)
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            self._check_engine_health()
            return None

    def _handle(self, event: tuple | None) -> bool:
        """Apply one event; True when the worker must stop."""
        if event is None:
            return False
        if event[0] == "done":
            self._on_done(*event[1:])
            return False
        task: TaskMessage = event[1]
        if task.is_stop:
            LOGGER.info("%sWorker %s received stop signal%s", _RED, self.worker_id, _RESET)
            return True
        self.held.append(task)
        return False

    def _close(self) -> None:
        engine = self._engine()
        if self.inflight and engine is not None and callable(getattr(engine, "abort_all", None)):
            engine.abort_all()
        self.tasks.clear()
        self.inflight = 0
        self.executor.engine_provider.clear_cache()  # shuts the engine down and waits for its GPU memory

    # ---- tasks / config --------------------------------------------------------

    def _process_held(self) -> None:
        while self.held:
            msg = self.held[0]
            if msg.config is not None and self._switches_model(msg.config) and self.inflight > 0:
                return  # never swap a model under running requests
            self.held.popleft()
            if msg.config is not None:
                self._configure(msg.config)
            else:
                self._admit(msg)

    def _switches_model(self, config: Dict[str, Any]) -> bool:
        return config.get("model") != self.current_model or (config.get("engine") or "vllm") != self.current_engine

    def _configure(self, config: Dict[str, Any]) -> None:
        model = config.get("model")
        engine = config.get("engine") or "vllm"
        if self._switches_model(config):
            try:
                self.executor.engine_provider.clear_cache()  # old engine fully released first
            except AttributeError:
                pass
            self.current_model = model
            self.current_engine = engine
            if self.current_model:
                try:
                    self.executor.warmup_model(self.current_model, engine=self.current_engine)
                    self.pending_init_stats = _merge_stats(
                        self.pending_init_stats, self.executor.consume_stats()
                    )
                except Exception:
                    LOGGER.warning(
                        "%sWorker %s warmup failed for model %s%s",
                        _RED, self.worker_id, self.current_model, _RESET,
                    )
        LOGGER.info(
            "%sWorker %s configured for epoch %s (model=%s)%s",
            _RED, self.worker_id, config.get("epoch"), self.current_model, _RESET,
        )
        if config.get("ack_loaded"):
            self.result_queue.put(ResultMessage(node_id=LOADED_ACK, worker_id=self.worker_id, loaded_ack=True))

    def _send(self, node_id: str, indices: List[int], outputs: Any, error: str | None, stats: Any = None) -> None:
        self.result_queue.put(
            ResultMessage(
                node_id=node_id,
                worker_id=self.worker_id,
                context_indices=list(indices),
                outputs=outputs,
                error=error,
                stats=stats,
            )
        )

    def _admit(self, msg: TaskMessage) -> None:
        if msg.node is None:
            self._send(msg.node_id, msg.context_indices, None, "Missing node")
            return
        node = msg.node
        contexts = msg.context_slices or []
        if not contexts:
            self._send(node.id, msg.context_indices, None, "Empty context batch")
            return
        start = time.perf_counter()
        try:
            if is_llm_engine(node.engine) and self.current_model is not None:
                if (node.model or "") != self.current_model:
                    raise RuntimeError(
                        f"Worker {self.worker_id} configured for model {self.current_model} "
                        f"but received node model {node.model or ''}"
                    )
                if node.engine != self.current_engine:
                    raise RuntimeError(
                        f"Worker {self.worker_id} configured for engine {self.current_engine} "
                        f"but received {node.engine} node {node.id}"
                    )
            if not self.executor.can_stream(node):
                self._run_blocking(msg, start)
                return
            task_id = next(self.task_ids)
            task = _StreamTask(node, contexts, list(msg.context_indices))
            lifespan.mark("task_begin", node=node.id, n=len(contexts), mode="stream")
            if node.id not in self.node_admitted:
                self.node_admitted.add(node.id)
                lifespan.mark("stream_first_admit", node=node.id)
            self.node_inflight[node.id] = self.node_inflight.get(node.id, 0) + len(contexts)
            if self.inflight == 0:
                if self.buffered:
                    # The last request finished in this iteration: report the interval that
                    # ended with it before the new task starts the next one (which then
                    # begins where that one was reported to end, so nothing counts twice).
                    self._flush()
                    start = time.perf_counter()
                self.mark = start
            self.tasks[task_id] = task
            self.inflight += len(contexts)
            keys = [(task_id, pos) for pos in range(len(contexts))]
            try:
                self.executor.submit_stream(node, contexts, keys, self._engine_callback)
            except BaseException:
                self.tasks.pop(task_id, None)
                self.inflight -= len(contexts)
                self.node_inflight[node.id] -= len(contexts)
                raise
            self.pending_init_stats = _merge_stats(self.pending_init_stats, self.executor.consume_stats())
        except Exception as exc:
            LOGGER.exception("Worker %s failed to execute node %s", self.worker_id, node.id)
            self._flush()
            self._send(node.id, msg.context_indices, None, str(exc), self._busy_stats(0))

    def _run_blocking(self, msg: TaskMessage, start: float) -> None:
        """Engines without streaming support (e.g. SGLang) keep the one-task-at-a-time path."""
        node, contexts = msg.node, msg.context_slices
        outputs = None
        error = None
        lifespan.mark("task_begin", node=node.id, n=len(contexts), mode="blocking")
        try:
            if len(contexts) == 1:
                outputs = [self.executor.execute(node, contexts[0])]
            else:
                outputs = self.executor.execute_batch(node, contexts)
        except Exception as exc:
            LOGGER.exception("Worker %s failed to execute node %s", self.worker_id, node.id)
            error = str(exc)
        lifespan.mark("task_end", node=node.id, n=len(contexts), mode="blocking", error=error is not None)
        stats = self.executor.consume_stats() or {}
        stats["node_total_time"] = time.perf_counter() - start
        if self.pending_init_stats:
            stats = _merge_stats(stats, self.pending_init_stats)
            self.pending_init_stats = None
        self._send(node.id, msg.context_indices, outputs, error, stats)

    # ---- completions -------------------------------------------------------------

    def _engine_callback(self, key: Any, text: str | None, error: BaseException | None) -> None:
        self.events.put(("done", key, text, error))  # called on the engine thread

    def _on_done(self, key: tuple[int, int], text: str | None, error: BaseException | None) -> None:
        task = self.tasks.get(key[0])
        if task is None or task.failed or key[1] not in task.pending:
            return
        pos = key[1]
        outputs: Dict[str, Any] = {}
        if error is None:
            try:
                outputs = self.executor.parse_response(task.node, text or "", task.contexts[pos])
            except Exception as exc:
                error = exc
        if error is not None:
            LOGGER.error("Worker %s: request failed for node %s: %r", self.worker_id, task.node.id, error)
            self._fail_task(key[0], task, str(error) or type(error).__name__)
            return
        task.pending.discard(pos)
        self.inflight -= 1
        self._note_done(task.node.id, 1)
        if not self.buffered:
            self.buffer_since = time.perf_counter()
        self.buffer.setdefault(task.node.id, []).append((task.indices[pos], outputs))
        self.buffered += 1
        if not task.pending:
            del self.tasks[key[0]]
            lifespan.mark("task_end", node=task.node.id, n=len(task.contexts), mode="stream", error=False)

    def _note_done(self, node_id: str, count: int) -> None:
        left = self.node_inflight.get(node_id, 0) - count
        self.node_inflight[node_id] = max(0, left)
        if left <= 0:
            lifespan.mark("stream_last_done", node=node_id)  # the last such line of a node is its last completion

    def _fail_task(self, task_id: int, task: _StreamTask, message: str) -> None:
        """Report what finished, then an error for the instances of ``task`` still in flight."""
        task.failed = True
        lifespan.mark("task_end", node=task.node.id, n=len(task.contexts), mode="stream", error=True)
        self._note_done(task.node.id, len(task.pending))
        self._flush()
        unreported = [task.indices[pos] for pos in sorted(task.pending)]
        engine = self._engine()
        if engine is not None and callable(getattr(engine, "abort", None)):
            engine.abort([(task_id, pos) for pos in task.pending])
        self.inflight -= len(task.pending)
        task.pending.clear()
        self.tasks.pop(task_id, None)
        self._send(task.node.id, unreported, None, message, self._busy_stats(0))

    def _engine(self) -> Any:
        return self.executor.engine_provider._cache.get((self.current_engine, self.current_model))

    def _check_engine_health(self) -> None:
        if not self.inflight:
            return
        healthy = getattr(self._engine(), "is_healthy", None)
        if callable(healthy) and not healthy():
            for task_id, task in list(self.tasks.items()):
                self._fail_task(task_id, task, "LLM engine is no longer running")

    # ---- reporting -------------------------------------------------------------------

    def _busy_stats(self, prompts: int) -> Dict[str, Any]:
        """Stats covering the busy interval since the last message (see class docstring)."""
        now = time.perf_counter()
        elapsed = 0.0 if self.mark is None else max(0.0, now - self.mark)
        self.mark = now if self.inflight else None
        stats = self.executor.stream_stats(elapsed, prompts)
        stats["node_total_time"] = elapsed
        if self.pending_init_stats:
            stats = _merge_stats(stats, self.pending_init_stats)
            self.pending_init_stats = None
        return stats

    def _maybe_flush(self) -> None:
        if not self.buffered:
            return
        if (
            self.buffered >= self.flush_count
            or self.inflight == 0
            or time.perf_counter() - self.buffer_since >= self.flush_interval
        ):
            self._flush()

    def _flush(self) -> None:
        if not self.buffered:
            return
        groups, self.buffer, self.buffered = self.buffer, {}, 0
        for node_id, items in groups.items():
            stats = self._busy_stats(len(items))
            self._send(node_id, [i for i, _ in items], [o for _, o in items], None, stats)


def worker_process_loop(
    worker_id: str,
    device: str,
    task_queue: "mp.Queue[TaskMessage]",
    result_queue: "mp.Queue[ResultMessage]",
    engine_kwargs: Dict[str, Any] | None = None,
    executor_kwargs: Dict[str, Any] | None = None,
    parent_pid: int | None = None,
) -> None:
    """GPU worker process entry: ``_worker_process_loop`` plus lifespan marks and
    interruption handling (SIGTERM / SIGINT / a dead parent end the worker and its
    engine subprocesses, releasing the GPU memory; a normal run is unaffected).
    ``parent_pid`` is the coordinator's pid (the worker exits at once if it is not its parent)."""
    lifecycle.guard_worker(worker_id, parent_pid)
    lifespan.set_context("gpu", worker_id)
    lifespan.mark("proc_start", device=device)
    try:
        _worker_process_loop(worker_id, device, task_queue, result_queue, engine_kwargs, executor_kwargs)
    except (SystemExit, KeyboardInterrupt):
        lifecycle.begin_exit()
        lifespan.mark("proc_interrupted")
        lifecycle.terminate_children(timeout=3.0)  # the engine subprocesses hold the GPU memory (an engine still
        # starting up ignores SIGTERM until it is ready, so do not wait long before SIGKILL)
        raise
    finally:
        lifespan.mark("proc_exit")


def _worker_process_loop(
    worker_id: str,
    device: str,
    task_queue: "mp.Queue[TaskMessage]",
    result_queue: "mp.Queue[ResultMessage]",
    engine_kwargs: Dict[str, Any] | None = None,
    executor_kwargs: Dict[str, Any] | None = None,
) -> None:
    """Main loop of a worker process.

    Each GPU worker process owns its EngineProvider and LLM engine (vLLM / SGLang) cache.

    Blocking mode (below) runs one task at a time and returns one ``ResultMessage``
    per task. In streaming mode (see ``pop_streaming_settings``) ``_StreamingWorker``
    runs instead and returns partial ``ResultMessage``s per node.
    """
    engine_kwargs = dict(engine_kwargs or {})
    executor_kwargs = dict(executor_kwargs or {})
    streaming, flush_count, flush_interval = pop_streaming_settings(engine_kwargs)

    configure_device_env(device)

    engine_provider = make_llm_provider(streaming=streaming, **engine_kwargs)
    node_executor = VLLMNodeExecutor(
        engine_provider=engine_provider,
        **executor_kwargs,
    )
    if streaming:
        LOGGER.info("%sWorker %s started on device %s (streaming)%s", _RED, worker_id, device, _RESET)
        _StreamingWorker(
            worker_id, task_queue, result_queue, node_executor, flush_count, flush_interval
        ).run()
        return
    current_model: str | None = None
    current_engine: str | None = None
    current_epoch: int | None = None
    pending_init_stats: Dict[str, Any] | None = None

    LOGGER.info("%sWorker %s started on device %s%s", _RED, worker_id, device, _RESET)

    while True:
        task: TaskMessage = task_queue.get()
        if task.is_stop:
            LOGGER.info("%sWorker %s received stop signal%s", _RED, worker_id, _RESET)
            break

        if task.config is not None:
            epoch = task.config.get("epoch")
            model = task.config.get("model")
            engine = task.config.get("engine") or "vllm"
            if model != current_model or engine != current_engine:
                # Model/engine switch: evict (and shut down) the cached engine first.
                try:
                    node_executor.engine_provider.clear_cache()
                except AttributeError:
                    pass
                current_model = model
                current_engine = engine
                # Warm up the engine to overlap model init.
                if current_model:
                    try:
                        node_executor.warmup_model(current_model, engine=current_engine)
                        # Preserve model init stats to return on first real task.
                        pending_init_stats = node_executor.consume_stats()
                    except Exception:
                        LOGGER.warning(
                            "%sWorker %s warmup failed for model %s%s",
                            _RED,
                            worker_id,
                            current_model,
                            _RESET,
                        )
            current_epoch = epoch
            LOGGER.info(
                "%sWorker %s configured for epoch %s (model=%s)%s",
                _RED,
                worker_id,
                current_epoch,
                current_model,
                _RESET,
            )
            if task.config.get("ack_loaded"):
                result_queue.put(ResultMessage(node_id=LOADED_ACK, worker_id=worker_id, loaded_ack=True))
            continue

        if task.node is None:
            result_queue.put(
                ResultMessage(
                    node_id=task.node_id,
                    worker_id=worker_id,
                    context_indices=list(task.context_indices),
                    outputs=None,
                    error="Missing node",
                )
            )
            continue

        contexts = task.context_slices or []
        if not contexts:
            result_queue.put(
                ResultMessage(
                    node_id=task.node.id,
                    worker_id=worker_id,
                    context_indices=list(task.context_indices),
                    outputs=None,
                    error="Empty context batch",
                )
            )
            continue

        error_message: str | None = None
        outputs_batch: List[Dict[str, Any]] | None = None
        stats_payload: Dict[str, Any] | None = None
        executed = False
        start_time = time.perf_counter()
        lifespan.mark("task_begin", node=task.node.id, n=len(contexts), mode="blocking")
        try:
            if is_llm_engine(task.node.engine) and current_model is not None:
                node_model = task.node.model or ""
                if node_model != current_model:
                    raise RuntimeError(
                        f"Worker {worker_id} configured for model {current_model} "
                        f"but received node model {node_model}"
                    )
                if task.node.engine != current_engine:
                    raise RuntimeError(
                        f"Worker {worker_id} configured for engine {current_engine} "
                        f"but received {task.node.engine} node {task.node.id}"
                    )
            if len(contexts) == 1:
                executed = True
                outputs_batch = [node_executor.execute(task.node, contexts[0])]
            else:
                executed = True
                outputs_batch = node_executor.execute_batch(task.node, contexts)
        except Exception as exc:
            LOGGER.exception("Worker %s failed to execute node %s", worker_id, task.node.id)
            error_message = str(exc)
        finally:
            if executed:
                total_time = time.perf_counter() - start_time
                stats_payload = node_executor.consume_stats()
                if stats_payload is None:
                    stats_payload = {}
                stats_payload["node_total_time"] = total_time
                if pending_init_stats:
                    stats_payload = _merge_stats(stats_payload, pending_init_stats)
                    pending_init_stats = None
        lifespan.mark(
            "task_end", node=task.node.id, n=len(contexts), mode="blocking", error=error_message is not None
        )
        result_queue.put(
            ResultMessage(
                node_id=task.node.id,
                worker_id=worker_id,
                context_indices=list(task.context_indices),
                outputs=outputs_batch,
                error=error_message,
                stats=stats_payload,
            )
        )

    # Worker close: evict cached engines so SGLang's subprocesses release GPU memory.
    engine_provider.clear_cache()


# Tasks a CPU worker runs at once. They share the executors' bounded pools, and pending tasks are ordered by
# priority (epoch, depth, plan order); a task containing a SQL write runs alone.
TOOL_TASK_CONCURRENCY = 32


_WAKE = "__WAKE__"


class _BusyUnion:
    """Wall time during which at least one task of a CPU worker was running.

    Tasks of a concurrent worker overlap, so summing their durations would exceed the
    worker's wall time. Each result instead carries ``take()``: the part of the union of
    the tasks' intervals not reported by an earlier result, so the coordinator's sum over
    a worker's results is that union (up to the last result).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self._mark: float | None = None  # start of the not-yet-reported busy stretch
        self._done = 0.0  # busy time of finished stretches, not yet reported

    def begin(self) -> None:
        with self._lock:
            if self._active == 0:
                self._mark = time.perf_counter()
            self._active += 1

    def end(self) -> None:
        with self._lock:
            self._active -= 1
            if self._active == 0 and self._mark is not None:
                self._done += time.perf_counter() - self._mark
                self._mark = None

    def take(self) -> float:
        with self._lock:
            busy = self._done
            self._done = 0.0
            if self._mark is not None:  # still busy: report up to now
                now = time.perf_counter()
                busy += now - self._mark
                self._mark = now
            return busy


def _slot_available(slots: "threading.BoundedSemaphore") -> bool:
    """Whether a task slot is free (taken and returned at once)."""
    if slots.acquire(blocking=False):
        slots.release()
        return True
    return False


def _is_write_task(node: Node) -> bool:
    """Whether the node issues a SQL write, which must run alone (see ``cpu_worker_loop``)."""
    return node.engine == "db" and any(sql_is_write(query.sql) for query in node.db_queries)


def cpu_worker_loop(
    worker_id: str,
    task_queue: Any,
    result_queue: Any,
    db_executor_factory: Callable[[], DatabaseExecutor] | None = None,
    executor_kwargs: Dict[str, Any] | None = None,
    plan: ExecutionPlan | None = None,
    batch_memo: BatchMemo | None = None,
) -> None:
    """Main loop of a CPU worker thread; handles only DB/HTTP/non-LLM nodes.

    With a ``plan``, SQL statements run with the physical plans the Optimizer chose,
    and template-level operators run once per batch through ``batch_memo``.

    The worker is work-conserving: this thread only dequeues tasks and hands them to
    up to ``tool_task_concurrency`` task threads (1 runs them serially, in this
    thread), while the executors' pools still bound concurrent SQL statements and
    HTTP calls and share identical in-flight operations. A task containing a SQL
    write runs alone: it waits for the running tasks, and later tasks wait for it.
    On the stop message, running tasks finish and report before the worker returns.
    """
    db_executor_factory = db_executor_factory or DefaultDatabaseExecutor
    executor_kwargs = dict(executor_kwargs or {})
    # plan-faithful runtime: one tool task at a time (its instances still use the executors' pools)
    tool_task_concurrency = 1 if plan_faithful_enabled() else TOOL_TASK_CONCURRENCY
    http_concurrency = executor_kwargs.get("db_concurrency", 1) or 1
    # With concurrent tasks, the backend bounds must hold across tasks (including
    # statements and calls a task runs inline); a serial worker needs no extra bound.
    node_executor = DBNodeExecutor(
        db_executor=db_executor_factory(),
        bound_statements=True,
        priority_pool=True,
        share_across_operators=True,  # ``HALO_COALESCE=0`` switches it off in the executor
        **executor_kwargs,
    )
    http_executor = HTTPNodeExecutor(
        http_concurrency=http_concurrency,
        bound_calls=True,
        priority_pool=True,
        deterministic_latency=True,
    )
    processor_executor = ProcessorNodeExecutor()
    if plan is not None:
        for executor in (node_executor, http_executor, processor_executor):
            executor.bind_plan(plan, batch_memo)
    lifespan.set_context("cpu", worker_id, thread=True)
    lifespan.mark("thread_start")
    LOGGER.info(
        "%sCPU worker %s started (tool task concurrency %d)%s", _RED, worker_id, tool_task_concurrency, _RESET
    )

    busy = _BusyUnion()

    def run_task(task: TaskMessage, contexts: List[Dict[str, Any]]) -> None:
        """Execute one task and report exactly one result, whatever happens."""
        error_message: str | None = None
        outputs_batch: List[Dict[str, Any]] | None = None
        stats_payload: Dict[str, Any] | None = None
        busy.begin()
        start_time = time.perf_counter()
        lifespan.set_context("cpu", worker_id, thread=True)
        lifespan.mark("task_begin", node=task.node.id, n=len(contexts))
        try:
            with task_stats() as stats, task_priority(task.priority):  # this task's stats only, even with tasks in parallel
                if task.node.type == "processor":
                    outputs_batch = processor_executor.execute_batch(task.node, contexts)
                    stats_payload = stats.to_dict()
                elif task.node.engine == "db":
                    outputs_batch = node_executor.execute_batch(task.node, contexts)
                    stats_payload = stats.to_dict()
                elif task.node.engine == "http":
                    outputs_batch = http_executor.execute_batch(task.node, contexts)
                    stats_payload = stats.to_dict()
                elif task.node.engine == "noop":
                    outputs_batch = [
                        {name: ctx.get(name) for name in task.node.outputs} for ctx in contexts
                    ]
                    stats_payload = {}
                else:
                    raise RuntimeError(
                        f"Unsupported node for CPU worker: engine={task.node.engine}, type={task.node.type}"
                    )
        except Exception as exc:
            LOGGER.exception("CPU worker %s failed to execute node %s", worker_id, task.node.id)
            error_message = str(exc)
            outputs_batch = None
        finally:
            total_time = time.perf_counter() - start_time
            if stats_payload is None or error_message is not None:
                stats_payload = {}
            stats_payload["node_total_time"] = total_time  # this task's own duration (per-node metrics)
            busy.end()
            # Worker busy time of overlapping tasks: the part of the union not yet reported.
            stats_payload["worker_busy_s"] = busy.take()

        lifespan.mark("task_end", node=task.node.id, n=len(contexts), error=error_message is not None)
        result_queue.put(
            ResultMessage(
                node_id=task.node.id,
                worker_id=worker_id,
                context_indices=list(task.context_indices),
                outputs=outputs_batch,
                error=error_message,
                stats=stats_payload,
            )
        )

    pool = ThreadPoolExecutor(max_workers=tool_task_concurrency)
    slots = threading.BoundedSemaphore(tool_task_concurrency)  # backpressure: dequeue only when a slot is free
    running: set[Future] = set()
    running_lock = threading.Lock()

    def finished(future: Future) -> None:
        with running_lock:
            running.discard(future)
        slots.release()
        task_queue.put(TaskMessage(node_id=_WAKE, node=None))  # a slot is free: wake the dispatcher

    def reject(task: TaskMessage) -> bool:
        """Report a malformed task as failed; True if it was rejected."""
        if task.node is None:
            error, node_id = "Missing node", task.node_id
        elif not task.context_slices:
            error, node_id = "Empty context batch", task.node.id
        else:
            return False
        result_queue.put(
            ResultMessage(
                node_id=node_id,
                worker_id=worker_id,
                context_indices=list(task.context_indices),
                outputs=None,
                error=error,
            )
        )
        return True

    def priority_loop() -> None:
        """Concurrent tasks started best-priority-first.

        Every queued task is taken in at once and kept in a priority queue; whenever a
        slot frees the best pending task starts, so the worker never idles while a
        ready task waits. A SQL write is a barrier: tasks that arrived before it start
        before it, tasks that arrived after it start after it, and it runs alone.
        """
        arrival = itertools.count()
        # [is_write, heap of ((epoch, depth, plan order), arrival, task)]; writes sit in segments of their own.
        segments: Deque[List[Any]] = deque()
        stopping = False

        def admit(task: TaskMessage) -> None:
            nonlocal stopping
            if task.node_id == _WAKE and task.node is None:
                return
            if task.is_stop:
                LOGGER.info("%sCPU worker %s received stop signal%s", _RED, worker_id, _RESET)
                stopping = True
                return
            if reject(task):
                return
            write = _is_write_task(task.node)
            if write or not segments or segments[-1][0]:
                segments.append([write, []])
            key = tuple(task.priority) if task.priority is not None else (float("inf"),)
            heapq.heappush(segments[-1][1], (key, next(arrival), task))

        while True:
            if not stopping and (not segments or not _slot_available(slots)):
                admit(task_queue.get())
            while not stopping:  # take in everything already queued
                try:
                    admit(task_queue.get_nowait())
                except queue.Empty:
                    break
            while segments and slots.acquire(blocking=False):
                is_write, heap = segments[0]
                task = heapq.heappop(heap)[2]
                if not heap:
                    segments.popleft()
                if is_write:
                    with running_lock:
                        earlier = list(running)
                    wait(earlier)
                    try:
                        run_task(task, task.context_slices)
                    finally:
                        slots.release()
                    continue
                future = pool.submit(run_task, task, task.context_slices)
                with running_lock:
                    running.add(future)
                future.add_done_callback(finished)
            if stopping and not segments:
                break
            if stopping:
                slots.acquire()  # pending tasks remain after the stop: wait for a slot, then start them
                slots.release()

    def close_executors() -> None:
        """Release the statement / call pools' threads once every task has reported."""
        for executor in (node_executor, http_executor):
            executor.close()

    try:
        priority_loop()
        pool.shutdown(wait=True)
    finally:
        close_executors()
    lifespan.mark("thread_exit")
