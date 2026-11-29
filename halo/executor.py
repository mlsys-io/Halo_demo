from __future__ import annotations

import contextvars
import copy
import hashlib
import heapq
import itertools
import json
import os
import random
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import threading
from datetime import date, datetime
import re
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Sequence
from decimal import Decimal
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial

from . import metrics
from .db import DatabaseExecutor, MissingQueryInputs, PostgresDatabaseExecutor, resolve_query_parameters
from .engines import ChatPrompt, EngineProvider, render_chat_prompt
from .models import DBQuery, ExecutionPlan, GraphSpec, Node, is_llm_engine
from .parser import SQL_INPUTS_KEY
from .utils import (
    HTTP_LATENCY_KEYS,
    HTTP_PADDED_LATENCY_KEYS,
    HTTP_SLEEP_KEYS,
    MISSING,
    as_bool,
    http_latency_seconds,
    lookup_path,
    maybe_parse_json,
    render_template,
)
from .node_processors import run_processor_node


@dataclass
class ExecutionStats:
    db_time: float = 0.0
    db_calls: int = 0
    api_time: float = 0.0
    api_calls: int = 0
    llm_time: float = 0.0
    llm_calls: int = 0
    llm_prompts: int = 0
    model_init_time: float = 0.0
    model_init_calls: int = 0

    def clear(self) -> None:
        self.db_time = 0.0
        self.db_calls = 0
        self.api_time = 0.0
        self.api_calls = 0
        self.llm_time = 0.0
        self.llm_calls = 0
        self.llm_prompts = 0
        self.model_init_time = 0.0
        self.model_init_calls = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "db_time": self.db_time,
            "db_calls": self.db_calls,
            "api_time": self.api_time,
            "api_calls": self.api_calls,
            "llm_time": self.llm_time,
            "llm_calls": self.llm_calls,
            "llm_prompts": self.llm_prompts,
            "model_init_time": self.model_init_time,
            "model_init_calls": self.model_init_calls,
        }


# Stats of the task running in this context; pool threads inherit it through
# ``_submit``. Unset, executors record into their own shared stats (serial use).
_TASK_STATS: "contextvars.ContextVar[ExecutionStats | None]" = contextvars.ContextVar(
    "halo_task_stats", default=None
)


@contextmanager
def task_stats():
    """Collect the stats of one task, even while other tasks run concurrently."""
    stats = ExecutionStats()
    token = _TASK_STATS.set(stats)
    try:
        yield stats
    finally:
        _TASK_STATS.reset(token)


# Dispatch priority of the CPU task being executed (see ``TaskMessage.priority``); read by
# ``_PriorityPool.submit`` so that statements and calls queue by their task's priority.
_TASK_PRIORITY: contextvars.ContextVar[tuple | None] = contextvars.ContextVar("halo_task_priority", default=None)


@contextmanager
def task_priority(priority: tuple | None):
    """Run the enclosed submissions to a ``_PriorityPool`` at ``priority`` (smaller first)."""
    token = _TASK_PRIORITY.set(priority)
    try:
        yield
    finally:
        _TASK_PRIORITY.reset(token)


# Generator of the call being sampled (see ``HTTPNodeExecutor.deterministic_latency``); None: the global one.
_LATENCY_RNG: "contextvars.ContextVar[random.Random | None]" = contextvars.ContextVar("halo_latency_rng", default=None)


class _PriorityPool:
    """Thread pool that starts queued work best-priority-first (FIFO within a priority).

    Same ``submit`` as ``ThreadPoolExecutor``. The priority is the submitting task's
    (``task_priority``); work submitted outside any task has the lowest priority. Used
    by a CPU worker that runs tasks concurrently, so that a task's statements or calls
    do not queue behind lower-priority ones already waiting. Running work is not preempted.
    """

    def __init__(self, max_workers: int) -> None:
        self._max = max(1, int(max_workers))
        self._heap: List[tuple] = []
        self._cv = threading.Condition()
        self._seq = itertools.count()
        self._threads = 0
        self._idle = 0
        self._closed = False
        self._workers: List[threading.Thread] = []

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future:
        future: Future = Future()
        key = _TASK_PRIORITY.get() or (float("inf"),)
        with self._cv:
            if self._closed:
                raise RuntimeError("cannot schedule new work after shutdown")
            heapq.heappush(self._heap, (key, next(self._seq), future, fn, args))
            if len(self._heap) > self._idle and self._threads < self._max:
                self._threads += 1
                worker = threading.Thread(target=self._work, daemon=True, name="halo-prio-pool")
                self._workers.append(worker)
                worker.start()
            self._cv.notify()
        return future

    def shutdown(self, wait: bool = True) -> None:
        """Stop accepting work; the threads end once the queue is drained (``wait``
        joins them). Idempotent."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
            workers = list(self._workers)
        if wait:
            for worker in workers:
                worker.join()

    def _work(self) -> None:
        while True:
            with self._cv:
                while not self._heap:
                    if self._closed:
                        return
                    self._idle += 1
                    self._cv.wait()
                    self._idle -= 1
                _, _, future, fn, args = heapq.heappop(self._heap)
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args))
            except BaseException as exc:
                future.set_exception(exc)


def _submit(pool: "ThreadPoolExecutor | _PriorityPool", fn: Callable[..., Any], *args: Any):
    """``pool.submit`` that keeps the caller's task stats in the pool thread."""
    return pool.submit(contextvars.copy_context().run, fn, *args)


def _held(slots: "threading.BoundedSemaphore | None"):
    """``slots`` as a context manager; ``None`` (no bound) holds nothing."""
    return nullcontext() if slots is None else slots


class _Flight:
    """One execution in progress, shared by every requester of its key.

    ``generation`` is the write generation (see ``WriteGeneration``) read when the
    execution started: a requester whose own generation is newer must not join it.
    """

    __slots__ = ("_done", "_result", "_error", "generation")

    def __init__(self, generation: int = 0) -> None:
        self.generation = generation
        self._done = threading.Event()
        self._result: Any = None
        self._error: BaseException | None = None

    def finish(self, result: Any, error: BaseException | None) -> None:
        self._result, self._error = result, error
        self._done.set()

    def wait(self) -> Any:
        self._done.wait()
        if self._error is not None:
            raise self._error
        return self._result


def _run_owned(
    jobs: Mapping[Any, Callable[[], Any]],
    pool: "ThreadPoolExecutor | _PriorityPool | None",
    settle: Callable[[Any, Any, BaseException | None], None],
) -> None:
    """Run the jobs (on ``pool`` if several) and call ``settle(key, result, error)`` once
    per job as it completes, so no waiter is left behind. Raises the first error."""
    first_error: BaseException | None = None

    def done(key: Any, result: Any, error: BaseException | None) -> None:
        nonlocal first_error
        settle(key, result, error)
        if error is not None and first_error is None:
            first_error = error

    futures = {}
    for key, job in jobs.items():
        if pool is not None and len(jobs) > 1:
            try:
                futures[_submit(pool, job)] = key
            except BaseException as exc:
                done(key, None, exc)
            continue
        try:
            result = job()
        except BaseException as exc:
            done(key, None, exc)
        else:
            done(key, result, None)
    for future in as_completed(futures):
        try:
            result = future.result()
        except BaseException as exc:
            done(futures[future], None, exc)
        else:
            done(futures[future], result, None)
    if first_error is not None:
        raise first_error


_COALESCE_CACHE_SIZE = 1024


class WriteGeneration:
    """Process-wide count of SQL writes, so that writes flush cached results.

    Every result cache (SQL results, coalesced HTTP / processor results, and the
    batch memo of template-level operators) stamps an entry with the generation
    read before computing it, and drops the entry instead of serving it once a
    later write, issued by any worker, has bumped the generation. CPU workers are
    threads of the processor's process, so a lock-protected counter suffices;
    GPU worker processes run only LLM nodes and keep no such caches.
    """

    __slots__ = ("_value", "_lock")

    def __init__(self) -> None:
        self._value = 0
        self._lock = threading.Lock()

    def current(self) -> int:
        return self._value

    def bump(self) -> None:
        with self._lock:
            self._value += 1


WRITE_GENERATION = WriteGeneration()


class BatchMemo:
    """Results of template-level operators for the current batch.

    Shared by the executors of a processor's CPU workers. Unlike the bounded
    result caches it never evicts: the processor resets it at the start of every
    batch, and an entry computed before a later SQL write is dropped.
    """

    __slots__ = ("_entries", "_inflight", "_lock")

    def __init__(self) -> None:
        self._entries: Dict[tuple[str, str | None], tuple[int, Any]] = {}
        self._inflight: Dict[tuple[str, str | None], _Flight] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()

    def get_or_compute(self, key: tuple[str, str | None], compute: Callable[[], tuple[Any, bool]]) -> Any:
        """The memoized result, else ``compute()`` run once however many micro-batches
        ask concurrently. ``compute`` returns ``(result, memoize)``; a failure reaches
        every waiter and leaves nothing behind."""
        with self._lock:
            generation = WRITE_GENERATION.current()
            entry = self._entries.get(key)
            if entry is not None and entry[0] >= generation:
                return entry[1]
            flight = self._inflight.get(key)
            # A flight that started before a later write is not joined: start our own.
            owner = flight is None or flight.generation < generation
            if owner:
                flight = self._inflight[key] = _Flight(generation)
        if not owner:
            return flight.wait()
        result, memoize, error = None, False, None
        try:
            result, memoize = compute()
        except BaseException as exc:
            error = exc
        with self._lock:
            if memoize:
                current = self._entries.get(key)
                if current is None or current[0] <= generation:  # never replace a fresher entry
                    self._entries[key] = (generation, result)
            if self._inflight.get(key) is flight:
                del self._inflight[key]
        flight.finish(result, error)
        if error is not None:
            raise error
        return result


@dataclass(slots=True)
class _BaseExecutor:
    _stats: ExecutionStats = field(init=False, repr=False)
    _stats_lock: threading.Lock = field(init=False, repr=False)
    # (spec, signature) -> (write generation, result); see WriteGeneration.
    _coalesce_cache: "OrderedDict[tuple[str, str], tuple[int, Dict[str, Any]]]" = field(init=False, repr=False)
    _coalesce_inflight: Dict[tuple[str, str], _Flight] = field(init=False, repr=False)
    # Template-level operators of the bound plan, and the batch memo that serves them.
    _template_ops: frozenset[tuple[str, str | None]] = field(init=False, repr=False)
    _batch_memo: BatchMemo | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._stats = ExecutionStats()
        self._stats_lock = threading.Lock()
        self._coalesce_cache = OrderedDict()
        self._coalesce_inflight = {}
        self._template_ops = frozenset()
        self._batch_memo = None

    def close(self) -> None:
        """Release the worker threads of the executor's pool (a pool-less executor runs inline)."""
        pool = getattr(self, "_thread_pool", None)
        if pool is not None:
            self._thread_pool = None
            pool.shutdown(wait=True)

    def bind_plan(self, plan: ExecutionPlan, batch_memo: BatchMemo | None) -> None:
        """Apply ``plan``'s compile-time decisions: its template-level operators run
        once per batch through ``batch_memo`` (without a memo they run as usual)."""
        self._template_ops = frozenset(plan.template_level_ops) if batch_memo is not None else frozenset()
        self._batch_memo = batch_memo

    def clear_caches(self) -> None:
        """Drop results kept across micro-batches (e.g. after a write)."""
        with self._stats_lock:
            self._coalesce_cache.clear()

    def _begin_execution(self) -> None:
        if _TASK_STATS.get() is not None:
            return  # per-task stats start empty; the shared ones are not in use
        with self._stats_lock:
            self._stats.clear()

    def _current_stats(self) -> ExecutionStats:
        """Stats of the running task, else the executor's own (serial use)."""
        stats = _TASK_STATS.get()
        return self._stats if stats is None else stats

    def consume_stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            payload = self._stats.to_dict()
            self._stats.clear()
            return payload

    def _record_db_time(self, elapsed: float, count: int = 1) -> None:
        if elapsed < 0:
            elapsed = 0.0
        with self._stats_lock:
            stats = self._current_stats()
            stats.db_time += elapsed
            stats.db_calls += count

    def _record_api_time(self, elapsed: float, count: int = 1) -> None:
        if elapsed < 0:
            elapsed = 0.0
        with self._stats_lock:
            stats = self._current_stats()
            stats.api_time += elapsed
            stats.api_calls += count

    def _record_llm_time(self, elapsed: float, prompt_count: int = 0, call_count: int = 1) -> None:
        if elapsed < 0:
            elapsed = 0.0
        with self._stats_lock:
            stats = self._current_stats()
            stats.llm_time += elapsed
            stats.llm_calls += call_count
            stats.llm_prompts += prompt_count

    def _record_model_init_time(self, elapsed: float, count: int = 1) -> None:
        if elapsed < 0:
            elapsed = 0.0
        with self._stats_lock:
            stats = self._current_stats()
            stats.model_init_time += elapsed
            stats.model_init_calls += count

    def _execute_coalesced(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
        signature_fn: Callable[[Node, Mapping[str, Any]], str],
        run_once: Callable[[Node, Mapping[str, Any]], Dict[str, Any]],
        pool: ThreadPoolExecutor | None = None,
    ) -> List[Dict[str, Any]]:
        """Run ``run_once`` once per distinct signature and fan the result out.

        Only used for operators declared ``coalesce: true`` (deterministic and
        side-effect free); every context receives its own deep copy. Results are
        also kept in a bounded cache so identical calls in later micro-batches
        reuse them until a SQL write flushes them; keys include the operator's
        full specification. A call another task is already running is awaited,
        not repeated (and fails with it).
        """
        spec = _node_fingerprint(node)
        signatures = [(spec, signature_fn(node, ctx)) for ctx in contexts]
        results: Dict[tuple[str, str], Dict[str, Any]] = {}
        owner: Dict[tuple[str, str], int] = {}
        waiting: Dict[tuple[str, str], _Flight] = {}
        flights: Dict[tuple[str, str], _Flight] = {}
        with self._stats_lock:
            generation = WRITE_GENERATION.current()
            for idx, sig in enumerate(signatures):
                if sig in results or sig in owner or sig in waiting:
                    continue
                cached = self._coalesce_cache.get(sig)
                running = self._coalesce_inflight.get(sig)
                if cached is not None and cached[0] >= generation:
                    self._coalesce_cache.move_to_end(sig)
                    results[sig] = cached[1]
                elif running is not None and running.generation >= generation:  # another task is computing it
                    waiting[sig] = running
                else:  # not cached, or cached / started before a later write
                    owner[sig] = idx
                    flights[sig] = self._coalesce_inflight[sig] = _Flight(generation)

        def settle(sig: tuple[str, str], result: Any, error: BaseException | None) -> None:
            flight = flights[sig]
            with self._stats_lock:
                if error is None:
                    current = self._coalesce_cache.get(sig)
                    if current is None or current[0] <= flight.generation:  # never replace a fresher entry
                        self._coalesce_cache[sig] = (flight.generation, result)
                        self._coalesce_cache.move_to_end(sig)
                        while len(self._coalesce_cache) > _COALESCE_CACHE_SIZE:
                            self._coalesce_cache.popitem(last=False)
                    results[sig] = result
                if self._coalesce_inflight.get(sig) is flight:
                    del self._coalesce_inflight[sig]
            flight.finish(result, error)

        _run_owned({sig: partial(run_once, node, contexts[idx]) for sig, idx in owner.items()}, pool, settle)
        for sig, flight in waiting.items():
            results[sig] = flight.wait()
        return [copy.deepcopy(results[sig]) for sig in signatures]

    def _is_template_level(self, node: Node) -> bool:
        return (node.id, None) in self._template_ops and coalescing_enabled(node)

    def _execute_template_level(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
        run_once: Callable[[Node, Mapping[str, Any]], Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Run a template-level operator once per batch and fan its result out.

        Its arguments are template-stable (decided at compile time), so a single
        execution serves every instance of every micro-batch in the batch; every
        context receives its own deep copy. Concurrent micro-batches of the operator
        share that one execution.
        """
        if not contexts:
            return []
        result = self._batch_memo.get_or_compute(
            (node.id, None), lambda: (run_once(node, contexts[0]), True)
        )
        return [copy.deepcopy(result) for _ in contexts]


_SQL_READ_STARTS = ("select", "with", "values", "table")
_SQL_WRITE_RE = re.compile(
    r"\b(insert|update|delete|merge|upsert|create|drop|alter|truncate|grant|revoke|copy|call|do|lock|vacuum|"
    r"refresh|into|notify|listen|set|reset|discard|prepare|execute|tablesample)\b",
    re.IGNORECASE,
)
# Volatile or side-effecting functions (called with parentheses) and volatile keywords.
_SQL_VOLATILE_RE = re.compile(
    r"(?<![\w:$])(random|now|clock_timestamp|statement_timestamp|transaction_timestamp|timeofday|nextval|setval|"
    r"currval|lastval|setseed|set_config|gen_random_\w+|uuid_generate_\w+|txid_\w+|pg_current_xact_id\w*|"
    r"pg_advisory\w*|pg_try_advisory\w*|pg_notify|pg_sleep\w*|dblink\w*|lo_\w+)\s*\("
    r"|(?<![\w:$.])(current_timestamp|localtimestamp|current_time|localtime)\b",
    re.IGNORECASE,
)


_DOLLAR_TAG_RE = re.compile(r"\$[A-Za-z_]\w*\$|\$\$")


@lru_cache(maxsize=1024)
def _strip_sql(sql: str, keep_identifiers: bool = False) -> str:
    """Remove comments and replace literals / quoted identifiers by placeholders.

    With ``keep_identifiers`` a quoted identifier stays (without its quotes), so that
    ``"random"()`` reads as a call of ``random``; used only by the volatile check.
    """
    out: List[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif ch == "/" and sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
        elif ch in ("'", '"'):
            j = i + 1
            while j < n:
                if sql[j] == ch:
                    if j + 1 < n and sql[j + 1] == ch:  # doubled quote escape
                        j += 2
                        continue
                    break
                j += 1
            if ch == '"' and keep_identifiers:
                out.append(" " + sql[i + 1:j].replace('""', '"') + " ")
            else:
                out.append(" '' " if ch == "'" else " ident ")
            i = j + 1
        elif ch == "$":
            m = _DOLLAR_TAG_RE.match(sql, i)
            if m:
                tag = m.group(0)
                j = sql.find(tag, i + len(tag))
                i = n if j < 0 else j + len(tag)
                out.append(" '' ")
            else:
                out.append(ch)
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


@lru_cache(maxsize=1024)
def sql_is_write(sql: str) -> bool:
    """Statements that may modify database state (anything not a plain read)."""
    text = _strip_sql(sql).lstrip(" \t\r\n(")
    words = text.split(None, 1)
    if not words or words[0].lower() not in _SQL_READ_STARTS:
        return True
    return bool(_SQL_WRITE_RE.search(text))


@lru_cache(maxsize=1024)
def sql_coalescible(sql: str) -> bool:
    """Only read-only statements without volatile functions may share one execution.

    A volatile function is recognized however it is written: with or without a schema
    qualification (``pg_catalog.nextval(...)``) and with quoted names (``"random"()``).
    The check is conservative: a quoted column that is named like a function and is
    followed by ``(`` also counts as volatile."""
    return not sql_is_write(sql) and not _SQL_VOLATILE_RE.search(_strip_sql(sql, keep_identifiers=True))


def coalescing_disabled() -> bool:
    """Experiment switch ``HALO_COALESCE=0`` (default: on): no request coalescing, no result reuse across
    instances or micro-batches, no once-per-batch (template-level) execution and no statement sharing, for
    SQL, HTTP and processor operators alike. Every operator then runs once per instance. The plan is unchanged."""
    return os.environ.get("HALO_COALESCE", "").strip().lower() in ("0", "false", "off", "no")


def coalescing_enabled(node: Node) -> bool:
    """A tool operator is coalesced only when the template declares it deterministic."""
    if coalescing_disabled():
        return False
    raw = node.raw if isinstance(node.raw, Mapping) else {}
    return as_bool(raw.get("coalesce", False))


def _stable_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=repr, ensure_ascii=False)
    except TypeError:  # e.g. dict keys of mixed types
        return repr(value)


def _node_fingerprint(node: Node) -> str:
    """The operator's full specification, so different operators never share results."""
    key = id(node)
    cached = _FINGERPRINTS.get(key)
    if cached is None or cached[0] is not node:
        spec = _stable_json([node.id, node.type, node.engine, list(node.inputs), list(node.outputs), node.raw])
        if len(_FINGERPRINTS) >= _COALESCE_CACHE_SIZE:
            _FINGERPRINTS.clear()
        cached = _FINGERPRINTS[key] = (node, spec)
    return cached[1]


# id(node) -> (node, fingerprint); holding the node keeps its id from being reused.
_FINGERPRINTS: Dict[int, tuple[Node, str]] = {}


def _input_signature(node: Node, context: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> str:
    """Signature of a tool call: its bound inputs (the whole context when none are
    declared, since the operator may read any field) and rendered request fields."""
    if node.inputs:
        values = {name: (None if (v := lookup_path(context, name)) is MISSING else v) for name in node.inputs}
    else:
        values = dict(context)
    return _stable_json([values, extra or {}])


def _render_nested(value: Any, context: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        return render_template(value, context)
    if isinstance(value, Mapping):
        return {k: _render_nested(v, context) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_render_nested(v, context) for v in value]
    return value


# Request-defining fields of an HTTP operator (rendered against the query context).
_HTTP_REQUEST_FIELDS = (
    "url", "method", "params", "query", "body", "json", "headers", "timeout_s", "timeout_ms",
    *(key for key, _ in HTTP_LATENCY_KEYS),
)


def _http_signature(node: Node, context: Mapping[str, Any]) -> str:
    raw = node.raw if isinstance(node.raw, Mapping) else {}
    request = {key: _render_nested(raw[key], context) for key in _HTTP_REQUEST_FIELDS if key in raw}
    if "params" in raw:
        # An operator that declares its ``params`` is called with exactly those bindings
        # (like a SQL statement with its bound parameters): two contexts that bind the
        # same values are the same call, whatever else they carry.
        return _stable_json([{}, request])
    return _input_signature(node, context, request)


def _unbound_request_inputs(raw: Mapping[str, Any], context: Mapping[str, Any]) -> List[str]:
    """Placeholders in an HTTP node's request fields that ``context`` cannot bind."""
    missing: List[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, str):
            render_template(value, context, on_missing=lambda key, _template: missing.append(key))
        elif isinstance(value, Mapping):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for key in _HTTP_REQUEST_FIELDS:
        if key in raw:
            visit(raw[key])
    return list(dict.fromkeys(missing))


def _payload_outputs(node: Node, payload: Any) -> Dict[str, Any]:
    """Map an HTTP response payload onto the node's outputs."""
    if not node.outputs:
        return {}
    if len(node.outputs) == 1:
        return {node.outputs[0]: payload}
    if isinstance(payload, Mapping):
        return {name: payload.get(name) for name in node.outputs}
    return {name: copy.deepcopy(payload) for name in node.outputs}


def _request_timeout_s(request: Mapping[str, Any]) -> float:
    """Timeout of a live request: its rendered ``timeout_s`` / ``timeout_ms`` (default 60 s)."""
    if "timeout_s" in request:
        return float(request["timeout_s"])
    if "timeout_ms" in request:
        return float(request["timeout_ms"]) / 1000.0
    return 60.0


def template_level_ops(graph: GraphSpec) -> frozenset[tuple[str, str | None]]:
    """Template-level work, decided at compile time.

    An eligible operator whose arguments are template-stable computes the same
    result for every query of a batch, so it runs once per batch and its result is
    fanned out to all instances:
    - ``(node_id, query_name)``: a read-only, non-volatile SQL statement (not
      ``coalesce: false``) without ``required_inputs`` whose parameters are
      literal constants;
    - ``(node_id, None)``: an HTTP node declared ``coalesce: true`` whose request
      fields reference no query field.
    Local-function (processor) nodes never qualify: a processor receives the query
    context and may read any field of it, even with an empty ``inputs`` list (e.g.
    ``regex_param_extractor`` then falls back to ``user_query``).
    """
    ops: set[tuple[str, str | None]] = set()
    for node in graph.nodes.values():
        raw = node.raw if isinstance(node.raw, Mapping) else {}
        if node.engine == "db":
            for query in node.db_queries:
                if (
                    query.coalesce
                    and sql_coalescible(query.sql)
                    and not query.required_inputs
                    and not _references_context(query.parameters)
                ):
                    ops.add((node.id, query.name))
        elif node.engine == "http" and coalescing_enabled(node):
            if not any(_references_context(raw[key]) for key in _HTTP_REQUEST_FIELDS if key in raw):
                ops.add((node.id, None))
    return frozenset(ops)


def _references_context(value: Any) -> bool:
    """Whether a templated value may read the query context (any ``{{`` placeholder)."""
    if isinstance(value, str):
        return "{{" in value
    if isinstance(value, Mapping):
        return any(_references_context(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_references_context(item) for item in value)
    return False


@dataclass(slots=True)
class DBNodeExecutor(_BaseExecutor):
    """Only handles DB nodes."""

    db_executor: DatabaseExecutor
    db_concurrency: int = 32
    result_cache_size: int = 1024
    enable_result_cache: bool = True
    enable_prepared_statements: bool = True
    prepare_threshold: int | None = 1
    # Set by a CPU worker that runs tasks concurrently: at most ``db_concurrency``
    # statements then run at once, whichever thread runs them. Off by default, so
    # callers that share one executor across their own threads (baseline harnesses)
    # keep the previous behavior, where only the executor's pool bounds concurrency.
    bound_statements: bool = False
    # Set by a CPU worker that orders its tasks by priority: the statement pool then
    # starts queued statements best-priority-first (see ``_PriorityPool``). Off by default.
    priority_pool: bool = False
    # Set by Halo's CPU worker: identical read-only statements share one execution
    # across operators and query names. The key is the exact SQL text, the bound
    # parameters (with their types) and the planner settings pinned for the
    # (node, query), so statements run under different plans never merge; each
    # requester gets its own copy relabeled with its query name. Off by default
    # (key: query name, SQL, parameters), as the baselines expect.
    share_across_operators: bool = False
    _thread_pool: "ThreadPoolExecutor | _PriorityPool | None" = field(init=False, repr=False, default=None)
    _statement_slots: threading.BoundedSemaphore | None = field(init=False, repr=False, default=None)
    # cache_key -> (write generation, result); see WriteGeneration.
    _result_cache: "OrderedDict[tuple, tuple[int, Mapping[str, Any]]]" = field(init=False, repr=False)
    # cache_key -> execution in progress (guarded by ``_result_cache_lock``).
    _inflight: Dict[tuple, _Flight] = field(init=False, repr=False)
    _result_cache_lock: threading.Lock = field(init=False, repr=False)
    # (node_id, query_name) -> planner settings of the physical plan the Optimizer chose.
    _plan_settings: Dict[tuple[str, str], Mapping[str, Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _BaseExecutor.__post_init__(self)
        self._plan_settings = {}
        if self.bound_statements:
            self._statement_slots = threading.BoundedSemaphore(max(1, int(self.db_concurrency)))
        self._inflight = {}
        if self.db_concurrency > 1:
            # Reuse a small thread pool across queries to avoid per-call creation overhead.
            self._thread_pool = (
                _PriorityPool(self.db_concurrency)
                if self.priority_pool
                else ThreadPoolExecutor(max_workers=self.db_concurrency)
            )
        self.enable_result_cache = bool(self.enable_result_cache)
        if coalescing_disabled():
            self.enable_result_cache = False
            self.share_across_operators = False
        if not self.enable_result_cache:
            self.result_cache_size = 0
        self.result_cache_size = max(0, int(self.result_cache_size))
        self._result_cache = OrderedDict()
        self._result_cache_lock = threading.Lock()
        self._apply_prepare_settings(self.db_executor)

    def bind_plan(self, plan: ExecutionPlan, batch_memo: BatchMemo | None) -> None:
        """Also pin every SQL statement to the physical plan the Optimizer chose for it."""
        _BaseExecutor.bind_plan(self, plan, batch_memo)
        self._plan_settings = {
            key: dict(choice.settings) for key, choice in plan.selected_query_plans.items() if choice.settings
        }

    def execute(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        self._begin_execution()
        if node.engine != "db":
            raise RuntimeError(
                f"DBNodeExecutor only supports engine='db' nodes (got engine={node.engine}, type={node.type})"
            )
        return self._execute_db(node, context)

    def execute_batch(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        self._begin_execution()
        if not contexts:
            return []
        if node.engine != "db":
            raise RuntimeError(
                f"DBNodeExecutor only supports engine='db' nodes (got engine={node.engine}, type={node.type})"
            )
        return self._execute_db_batch(node, contexts)

    def _execute_db(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        results = self._execute_db_batch(node, [context])
        return results[0] if results else {}

    def _execute_db_batch(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        queries = list(node.db_queries)
        if not queries:
            return [{} for _ in contexts]
        db_results = self._run_db_queries_for_batch(node, contexts, queries)
        outputs: List[Dict[str, Any]] = []
        for results in db_results:
            ctx_outputs: Dict[str, Any] = {}
            for query, result in zip(queries, results):
                key = result.get("query", query.name)
                ctx_outputs[key] = result
                ctx_outputs.update(self._extract_result_mappings(query, result))
            outputs.append(ctx_outputs)
        return outputs

    def _run_db_queries_for_batch(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
        queries: Sequence[DBQuery],
    ) -> List[List[Mapping[str, Any]]]:
        num_contexts = len(contexts)
        if num_contexts == 0:
            return []
        if not queries:
            return [[] for _ in range(num_contexts)]
        if not self.enable_result_cache:
            # No sharing at all (template-level statements included); writes still
            # flush the results other executors keep.
            try:
                return self._run_db_queries_no_cache(node, contexts, queries)
            finally:
                if any(sql_is_write(query.sql) for query in queries):
                    WRITE_GENERATION.bump()

        results_per_context: List[List[Mapping[str, Any]]] = [[] for _ in range(num_contexts)]

        for query in queries:
            if not (query.coalesce and sql_coalescible(query.sql)):
                # Writes / volatile functions run once per query (no sharing, no cache).
                try:
                    for idx, results in enumerate(self._run_db_queries_no_cache(node, contexts, [query])):
                        results_per_context[idx].extend(results)
                finally:
                    if sql_is_write(query.sql):
                        # Later reads must observe the write: flush cached results in every worker.
                        WRITE_GENERATION.bump()
                continue
            if (node.id, query.name) in self._template_ops:
                # Template-level statement: one execution per batch serves every instance.
                result = self._run_template_level_query(node, query, contexts)
                for results in results_per_context:
                    results.append(result)
                continue
            per_ctx_params: List[tuple[Dict[str, Any], bool]] = []
            ctx_keys: List[tuple | None] = []
            key_owner: Dict[tuple, int] = {}

            for idx, context in enumerate(contexts):
                params, missing = resolve_query_parameters(query, context, node_id=node.id)
                has_missing = bool(missing)
                per_ctx_params.append((params, has_missing))
                if has_missing:
                    ctx_keys.append(None)
                    continue
                # One key for dedup in this batch and for the cache / flight lookup, so
                # contexts that bind 1 and 1.0 (equal, of different types) never disagree.
                key = self._statement_key(node, query, self._serialize_parameters(params), params)
                ctx_keys.append(key)
                key_owner.setdefault(key, idx)

            # Each distinct statement runs once: a cached or in-flight result (this
            # batch's, an earlier micro-batch's, or a concurrent task's) is reused.
            # Results computed below are stamped with the generation the flight started
            # under, so a write meanwhile (by any worker) keeps them from being served later.
            resolved: Dict[tuple, Mapping[str, Any]] = {}
            waiting: Dict[tuple, _Flight] = {}
            flights: Dict[tuple, _Flight] = {}
            jobs: Dict[tuple, Callable[[], Mapping[str, Any]]] = {}
            for cache_key, ctx_idx in key_owner.items():
                cached, flight, is_owner = self._claim_result(cache_key)
                if cached is not None:
                    resolved[cache_key] = cached
                elif is_owner:
                    flights[cache_key] = flight
                    jobs[cache_key] = partial(
                        self._run_query_with_fallback, query, contexts[ctx_idx], node.id, per_ctx_params[ctx_idx][0]
                    )
                else:
                    waiting[cache_key] = flight

            def settle(cache_key: tuple, result: Any, error: BaseException | None) -> None:
                self._settle_result(cache_key, flights[cache_key], result, error)
                if error is None:
                    resolved[cache_key] = result

            # Run own statements before waiting on others', so two tasks never wait on each other.
            _run_owned(jobs, self._thread_pool, settle)
            for cache_key, flight in waiting.items():
                resolved[cache_key] = flight.wait()

            for idx, (params, has_missing) in enumerate(per_ctx_params):
                if has_missing:
                    results_per_context[idx].append(self._make_missing_query_result(query, params))
                else:
                    results_per_context[idx].append(self._relabel_result(query, resolved[ctx_keys[idx]]))
        return results_per_context

    def _run_template_level_query(
        self,
        node: Node,
        query: DBQuery,
        contexts: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        """Run a template-stable statement (literal parameters) once per batch."""
        def compute() -> tuple[Mapping[str, Any], bool]:
            params, missing = resolve_query_parameters(query, contexts[0], node_id=node.id)
            if missing:
                return self._make_missing_query_result(query, params), False
            return self._run_query_with_fallback(query, contexts[0], node.id, params), True

        return self._batch_memo.get_or_compute((node.id, query.name), compute)

    def _run_db_queries_no_cache(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
        queries: Sequence[DBQuery],
    ) -> List[List[Mapping[str, Any]]]:
        num_contexts = len(contexts)
        results_per_context: List[List[Mapping[str, Any]]] = [[] for _ in range(num_contexts)]
        pool = self._thread_pool

        for query in queries:
            per_ctx_params: List[tuple[Dict[str, Any], bool]] = []
            to_run: List[tuple[int, Dict[str, Any]]] = []
            for idx, context in enumerate(contexts):
                params, missing = resolve_query_parameters(query, context, node_id=node.id)
                has_missing = bool(missing)
                per_ctx_params.append((params, has_missing))
                if not has_missing:
                    to_run.append((idx, params))

            results_by_idx: Dict[int, Mapping[str, Any]] = {}
            if to_run:
                if pool is not None and len(to_run) > 1:
                    future_map = {
                        _submit(
                            pool, self._run_query_with_fallback, query, contexts[idx], node.id, params
                        ): idx
                        for idx, params in to_run
                    }
                    for future in as_completed(future_map):
                        idx = future_map[future]
                        results_by_idx[idx] = future.result()
                else:
                    for idx, params in to_run:
                        results_by_idx[idx] = self._run_query_with_fallback(
                            query, contexts[idx], node.id, params
                        )

            for idx, (params, has_missing) in enumerate(per_ctx_params):
                if has_missing:
                    results_per_context[idx].append(self._make_missing_query_result(query, params))
                    continue
                result = results_by_idx.get(idx)
                if result is None:
                    result = self._run_db_query(query, contexts[idx], node_id=node.id)
                results_per_context[idx].append(result)

        return results_per_context

    def clear_caches(self) -> None:
        _BaseExecutor.clear_caches(self)
        with self._result_cache_lock:
            self._result_cache.clear()

    def _claim_result(self, cache_key: tuple) -> tuple[Mapping[str, Any] | None, _Flight | None, bool]:
        """Look ``cache_key`` up: ``(result, None, False)`` if cached, ``(None, flight, False)``
        if another task is computing it, else ``(None, flight, True)`` and the caller owns
        the flight and must pass it to ``_settle_result``."""
        with self._result_cache_lock:
            generation = WRITE_GENERATION.current()
            entry = self._result_cache.get(cache_key)
            if entry is not None:
                if entry[0] >= generation:
                    self._result_cache.move_to_end(cache_key)
                    return entry[1], None, False
                # Cached before a later SQL write (by any worker): drop it.
                del self._result_cache[cache_key]
            flight = self._inflight.get(cache_key)
            if flight is not None and flight.generation >= generation:
                return None, flight, False
            # No flight, or one that started before a later write: start our own.
            flight = self._inflight[cache_key] = _Flight(generation)
            return None, flight, True

    def _settle_result(
        self,
        cache_key: tuple,
        flight: _Flight,
        result: Any,
        error: BaseException | None,
    ) -> None:
        """Finish an owned flight: LRU-cache a result computed after reading the write
        generation the flight started under (a failure is not cached, and a fresher
        entry is never replaced), then release the waiters. A newer flight of the same
        key, started after a write, stays in the in-flight table."""
        with self._result_cache_lock:
            if error is None and self.enable_result_cache and self.result_cache_size > 0:
                current = self._result_cache.get(cache_key)
                if current is None or current[0] <= flight.generation:
                    self._result_cache[cache_key] = (flight.generation, result)
                    self._result_cache.move_to_end(cache_key)
                    while len(self._result_cache) > self.result_cache_size:
                        self._result_cache.popitem(last=False)
            if self._inflight.get(cache_key) is flight:
                del self._inflight[cache_key]
        flight.finish(result, error)

    def _statement_key(
        self,
        node: Node,
        query: DBQuery,
        signature: tuple,
        params: Mapping[str, Any],
    ) -> tuple:
        """Coalescing / cache key of one bound statement (see ``share_across_operators``)."""
        # Typed parameters: Python equates 1, True and 1.0 (and a repr()-ed list could equal a literal string), but
        # PostgreSQL binds them as different types.
        typed = tuple((key, type(params[key]).__name__, value) for key, value in signature)
        if not self.share_across_operators:
            return (query.name, query.sql, typed)
        settings = self._plan_settings.get((node.id, query.name)) or {}
        pinned = tuple(sorted((str(name), repr(value)) for name, value in settings.items()))
        return ("shared", query.sql, typed, pinned)

    def _relabel_result(self, query: DBQuery, result: Mapping[str, Any]) -> Mapping[str, Any]:
        """The result this query's own execution would give, when ``result`` came from an
        identical statement of another query: same rows, this query's name."""
        if not self.share_across_operators or "query" not in result or result["query"] == query.name:
            return result
        relabeled = dict(result)
        relabeled["query"] = query.name
        return relabeled

    def _serialize_parameters(self, params: Mapping[str, Any]) -> tuple:
        """Build a hashable signature for ``params`` without going through JSON.

        We only need the signature for batch-internal dedup / LRU lookup; equality
        on the tuple is enough. Falls back to ``repr`` only for non-hashable
        values (e.g. dict / list), which is much rarer than the typical scalar
        parameter set.
        """
        out: list = []
        for key in sorted(params):
            value = params[key]
            try:
                hash(value)
            except TypeError:
                value = repr(value)
            out.append((key, value))
        return tuple(out)

    def _make_missing_query_result(
        self,
        query: DBQuery,
        params: Mapping[str, Any],
    ) -> Dict[str, Any]:
        return {
            "query": query.name,
            "sql": query.sql,
            "parameters": params,
            "rows": [],
            "rowcount": 0,
            "note": "Skipped due to missing query inputs.",
        }

    def _extract_result_mappings(
        self,
        query: DBQuery,
        result: Mapping[str, Any],
    ) -> Dict[str, Any]:
        mapped: Dict[str, Any] = {}
        rows = result.get("rows", [])
        for key, path in query.result_mappings.items():
            value = lookup_path(rows, path, default=MISSING)
            if value is MISSING:
                continue
            mapped[key] = value
        return mapped

    def _run_db_query(
        self,
        query: DBQuery,
        context: Mapping[str, Any],
        *,
        node_id: str,
    ) -> Mapping[str, Any]:
        # Planner settings of the physical plan the Optimizer chose for this statement.
        settings = self._plan_settings.get((node_id, query.name))
        result: Mapping[str, Any]
        with _held(self._statement_slots):  # bounds concurrent tasks and inline calls, if enabled
            start_time = time.perf_counter()
            try:
                result = self._run_statement(query, context, node_id=node_id, settings=settings)
            finally:
                self._record_db_time(time.perf_counter() - start_time)
        return result

    def _run_statement(
        self,
        query: DBQuery,
        context: Mapping[str, Any],
        *,
        node_id: str,
        settings: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]:
        if settings:
            return self.db_executor.run(query, context, node_id=node_id, settings=settings)
        # The Postgres default plan pins nothing and keeps the plain call.
        return self.db_executor.run(query, context, node_id=node_id)

    def _apply_prepare_settings(self, executor: DatabaseExecutor) -> None:
        if not isinstance(executor, PostgresDatabaseExecutor):
            return
        if not self.enable_prepared_statements:
            executor.prepare_threshold = 0
            return
        if self.prepare_threshold is not None:
            executor.prepare_threshold = self.prepare_threshold

    def _run_query_with_fallback(
        self,
        query: DBQuery,
        context: Mapping[str, Any],
        node_id: str,
        params: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        try:
            return self._run_db_query(query, context, node_id=node_id)
        except MissingQueryInputs:
            return self._make_missing_query_result(query, params)


@dataclass(slots=True)
class HTTPNodeExecutor(_BaseExecutor):
    """Executes HTTP nodes in one of three modes, chosen by the keys a node declares:

    - live: a ``url`` without a latency key issues the templated request (e.g. an
      API-served LLM call to an OpenAI-compatible endpoint); ``timeout_s`` /
      ``timeout_ms`` set its request timeout.
    - padded: a ``url`` with ``latency_s`` / ``latency_ms`` issues the request, then
      pads the call to a Gamma-distributed latency around that mean, sleeping only
      for the remainder (a slower response is never cut short); the response payload
      passes through to downstream nodes as in live mode. This keeps the paper's
      latency model while the call returns real data.
    - latency injection: ``sleep_s`` / ``sleep_ms`` (and, on a node without a
      ``url``, any latency key) only sleep for a Gamma-distributed time around that
      mean, for reproducible runs; a ``url`` is then never contacted. The call returns
      a fixed payload (``stand_in_payload``: a status and an echo of the node's bound
      ``params``), never the sampled latency, so prompts do not depend on the draw.
      A node that declares ``params`` is keyed by them when coalesced.
    """

    http_concurrency: int = 32
    default_sleep_s: float = 0.0
    # Set by a CPU worker that runs tasks concurrently: at most ``http_concurrency``
    # calls then run at once, whichever thread issues them. Off by default (see
    # ``DBNodeExecutor.bound_statements``).
    bound_calls: bool = False
    # As ``DBNodeExecutor.priority_pool``, for HTTP calls.
    priority_pool: bool = False
    # Set by a CPU worker that runs tasks concurrently: each call draws its latency from
    # a generator seeded by the node and the request, not from the global ``random``
    # generator, whose draws would otherwise follow the execution order (the sampled
    # latency reaches the payload, hence downstream prompts). Same distribution. Off by
    # default, where the global generator is used as before (baselines, serial processor).
    deterministic_latency: bool = False
    _thread_pool: "ThreadPoolExecutor | _PriorityPool | None" = field(init=False, repr=False, default=None)
    _call_slots: threading.BoundedSemaphore | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        _BaseExecutor.__post_init__(self)
        self.http_concurrency = max(1, int(self.http_concurrency))
        if self.bound_calls:
            self._call_slots = threading.BoundedSemaphore(self.http_concurrency)
        self.default_sleep_s = max(0.0, float(self.default_sleep_s))
        if self.http_concurrency > 1:
            self._thread_pool = (
                _PriorityPool(self.http_concurrency)
                if self.priority_pool
                else ThreadPoolExecutor(max_workers=self.http_concurrency)
            )

    def execute(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        return self.execute_batch(node, [context])[0]

    def execute_batch(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        self._begin_execution()
        if not contexts:
            return []
        if node.engine != "http":
            raise RuntimeError(f"HTTPNodeExecutor only supports engine='http' (got {node.engine})")
        if self._is_template_level(node):
            return self._execute_template_level(node, contexts, self._execute_http_once)
        if coalescing_enabled(node):
            return self._execute_coalesced(
                node, contexts, _http_signature, self._execute_http_once, pool=self._thread_pool
            )
        if self._thread_pool is None or len(contexts) == 1:
            return [self._execute_http_once(node, ctx) for ctx in contexts]

        outputs: List[Dict[str, Any]] = [{} for _ in contexts]
        future_map = {}
        for idx, context in enumerate(contexts):
            future_map[_submit(self._thread_pool, self._execute_http_once, node, context)] = idx
        for future in as_completed(future_map):
            idx = future_map[future]
            outputs[idx] = future.result()
        return outputs

    def _execute_http_once(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        with _held(self._call_slots):
            return self._execute_http_call(node, context)

    def _execute_http_call(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        raw = node.raw if isinstance(node.raw, Mapping) else {}
        if raw.get("url"):
            if any(key in raw for key, _ in HTTP_PADDED_LATENCY_KEYS):
                return self._execute_padded(node, raw, context)
            if not any(key in raw for key in HTTP_SLEEP_KEYS):
                return self._execute_live(node, raw, context)
        mean_sleep_s = self._resolve_sleep_seconds(node, context)
        sleep_s = self._draw_latency(node, context, mean_sleep_s)
        start_time = time.perf_counter()
        if sleep_s > 0:
            time.sleep(sleep_s)
        self._record_api_time(time.perf_counter() - start_time, count=1)
        return self._build_outputs(node, context)

    def _execute_padded(self, node: Node, raw: Mapping[str, Any], context: Mapping[str, Any]) -> Dict[str, Any]:
        """Issue the node's request, then pad the call to a latency sampled around its
        ``latency_s`` / ``latency_ms`` mean by sleeping only for the remainder.

        A request whose fields reference inputs the context lacks (e.g. upstream
        outputs while the planner profiles the node on sample contexts) is not sent:
        like a SQL statement with missing parameters it yields a ``skipped`` payload,
        and the call still takes its sampled latency.
        """
        target_s = self._draw_latency(
            node, context, self._resolve_sleep_seconds(node, context, HTTP_PADDED_LATENCY_KEYS)
        )
        start_time = time.perf_counter()
        missing = _unbound_request_inputs(raw, context)
        if missing:
            outputs = _payload_outputs(node, {
                "status": "skipped",
                "note": f"Request not sent: missing inputs {', '.join(missing)}.",
                "missing_inputs": missing,
            })
        else:
            outputs = self._execute_live(node, raw, context, record_time=False)
        remaining_s = target_s - (time.perf_counter() - start_time)
        if remaining_s > 0:
            time.sleep(remaining_s)
        self._record_api_time(time.perf_counter() - start_time, count=1)
        return outputs

    def _execute_live(
        self,
        node: Node,
        raw: Mapping[str, Any],
        context: Mapping[str, Any],
        *,
        record_time: bool = True,
    ) -> Dict[str, Any]:
        """Issue the node's request: ``url`` with optional ``method``, ``params``/``query``,
        ``headers``, ``json``/``body`` (all templated), ``timeout_s`` / ``timeout_ms``, and
        ``response_path`` (a dotted path into the JSON response, e.g.
        ``choices.0.message.content``)."""
        request = {key: _render_nested(raw[key], context) for key in _HTTP_REQUEST_FIELDS if key in raw}
        url = str(request["url"])
        params = request.get("params", request.get("query"))
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params, doseq=True)
        headers = {str(k): str(v) for k, v in (request.get("headers") or {}).items()}
        data = None
        if "json" in request:
            data = json.dumps(request["json"]).encode("utf-8")
            if not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json"
        elif "body" in request:
            body = request["body"]
            data = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
        method = str(request.get("method") or ("POST" if data is not None else "GET")).upper()
        start_time = time.perf_counter()
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=_request_timeout_s(request)) as response:
            text = response.read().decode(response.headers.get_content_charset() or "utf-8")
        if record_time:
            self._record_api_time(time.perf_counter() - start_time, count=1)
        payload = maybe_parse_json(text)
        if raw.get("response_path"):
            payload = lookup_path(payload, str(raw["response_path"]), default=None)
        return _payload_outputs(node, payload)

    def _resolve_sleep_seconds(
        self,
        node: Node,
        context: Mapping[str, Any],
        keys: Sequence[tuple[str, float]] = HTTP_LATENCY_KEYS,
    ) -> float:
        seconds = http_latency_seconds(node.raw or {}, render=lambda v: render_template(v, context), keys=keys)
        return self.default_sleep_s if seconds is None else seconds

    def _call_rng(self, node: Node, context: Mapping[str, Any]) -> random.Random | None:
        """Generator of one call's latency draw: seeded by a stable hash of the node id and
        the request signature, so the draw does not depend on execution order. ``None``
        (the global generator) unless ``deterministic_latency``."""
        if not self.deterministic_latency:
            return None
        digest = hashlib.sha256(f"{node.id}\0{_http_signature(node, context)}".encode("utf-8")).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def _draw_latency(self, node: Node, context: Mapping[str, Any], mean_sleep_s: float) -> float:
        """One call's sampled latency: from its own generator when ``deterministic_latency``,
        else (default) exactly ``_sample_sleep_seconds(mean)`` on the global generator."""
        rng = self._call_rng(node, context)
        if rng is None:
            return self._sample_sleep_seconds(mean_sleep_s)
        token = _LATENCY_RNG.set(rng)
        try:
            return self._sample_sleep_seconds(mean_sleep_s)
        finally:
            _LATENCY_RNG.reset(token)

    def _sample_sleep_seconds(self, mean_sleep_s: float) -> float:
        if mean_sleep_s <= 0:
            return 0.0
        # Chi-square(df=k) where mean=k; use Gamma(k/2, 2).
        return max(0.0, (_LATENCY_RNG.get() or random).gammavariate(mean_sleep_s / 2.0, 2.0))

    def _build_outputs(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        """The payload of a latency-injected call: a fixed status and an echo of the
        bound ``params``. It never carries the sampled latency, which would otherwise
        reach downstream prompts (the same payload for every draw)."""
        if not node.outputs:
            return {}
        payload = stand_in_payload(node, context)
        return {name: copy.deepcopy(payload) for name in node.outputs}


def stand_in_payload(node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
    """Payload of an HTTP stand-in: ``{"status": "ok"}`` plus, when the node declares
    ``params``, their rendered values under ``params``. Shared by Halo and the baseline
    scripts so both sides build identical prompts."""
    raw = node.raw if isinstance(node.raw, Mapping) else {}
    payload: Dict[str, Any] = {"status": "ok"}
    if "params" in raw:
        payload["params"] = _render_nested(raw["params"], context)
    return payload


@dataclass(slots=True)
class ProcessorNodeExecutor(_BaseExecutor):
    """Handles local processor nodes (non-LLM, non-DB)."""

    def execute(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        return self.execute_batch(node, [context])[0]

    def execute_batch(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        self._begin_execution()
        if node.type != "processor":
            raise RuntimeError(
                f"ProcessorNodeExecutor only supports type='processor' (got type={node.type})"
            )
        # Never template-level (see template_level_ops): a processor may read any context field.
        if coalescing_enabled(node):
            return self._execute_coalesced(node, contexts, _input_signature, run_processor_node)
        return [run_processor_node(node, ctx) for ctx in contexts]


@dataclass(slots=True)
class VLLMNodeExecutor(_BaseExecutor):
    """Handles LLM nodes (vLLM or SGLang engines, resolved via ``engine_provider``)."""

    engine_provider: EngineProvider

    def execute(self, node: Node, context: Mapping[str, Any]) -> Dict[str, Any]:
        self._begin_execution()
        if not is_llm_engine(node.engine):
            raise RuntimeError(f"Unsupported node for LLM executor: engine={node.engine}")
        return self._execute_vllm_batch(node, [context])[0]

    def execute_batch(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        self._begin_execution()
        if not is_llm_engine(node.engine):
            raise RuntimeError(f"Unsupported node for LLM executor: engine={node.engine}")
        return self._execute_vllm_batch(node, contexts)

    def warmup_model(self, model: str, engine: str = "vllm") -> None:
        """Preload a model on ``engine`` to overlap initialization before real tasks."""
        dummy = Node(
            id="__warmup__",
            type="inference",
            engine=engine,
            model=model,
            inputs=(),
            outputs=(),
            db_queries=(),
        )
        self._begin_execution()
        try:
            engine = self.engine_provider.resolve(dummy, on_initialize=self._record_model_init_time)
        except Exception:
            # Warmup best-effort; failures will surface on real execution.
            return

    # ---- streaming path (used by the GPU worker's streaming mode) ------------

    def can_stream(self, node: Node) -> bool:
        """Whether ``node`` runs on a streaming-capable engine (loads it if needed)."""
        if not is_llm_engine(node.engine):
            return False
        engine = self.engine_provider.resolve(node, on_initialize=self._record_model_init_time)
        return callable(getattr(engine, "submit", None))

    def submit_stream(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
        keys: Sequence[Any],
        on_done: Callable[[Any, str | None, BaseException | None], None],
    ) -> None:
        """Admit one request per context without waiting: ``on_done(key, text, error)``
        fires as each finishes. The caller turns text into outputs with ``parse_response``
        and accounts time with ``stream_stats`` (nothing is recorded here)."""
        engine = self.engine_provider.resolve(node, on_initialize=self._record_model_init_time)
        serialize_cache: Dict[int, str] = {}
        prompts = [self._build_prompt(node, ctx, serialize_cache=serialize_cache) for ctx in contexts]
        engine.submit(keys, prompts, on_done, label=node.id)

    def parse_response(self, node: Node, response: str, context: Mapping[str, Any]) -> Dict[str, Any]:
        """Same parsing as the blocking path, for one finished request."""
        return self._extract_outputs(node, response)

    def stream_stats(self, elapsed: float, prompt_count: int) -> Dict[str, Any]:
        """Stats for one result message of the streaming path: ``elapsed`` is the wall-clock
        slice of LLM-busy time it covers, so sums over messages are not per-request latencies."""
        self._record_llm_time(elapsed, prompt_count=prompt_count)
        return self.consume_stats()

    def _execute_vllm_batch(
        self,
        node: Node,
        contexts: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        outputs_list: List[Dict[str, Any]] = []
        if not contexts:
            return outputs_list

        engine = self.engine_provider.resolve(
            node,
            on_initialize=self._record_model_init_time,
        )

        # Many context entries reference the *same* upstream DB result dict
        # (batch-internal dedup happens in DBNodeExecutor). Memoize the
        # ``json.dumps(prepared_result)`` output by object identity so we do
        # the prepare+encode work once per unique result, not once per context.
        serialize_cache: Dict[int, str] = {}
        prompts = [self._build_prompt(node, ctx, serialize_cache=serialize_cache) for ctx in contexts]
        start_time = time.perf_counter()
        try:
            responses = engine.generate_batch(prompts, label=node.id)
        finally:
            self._record_llm_time(time.perf_counter() - start_time, prompt_count=len(prompts))

        for response, context in zip(responses, contexts):
            outputs = self._extract_outputs(node, response)
            outputs_list.append(outputs)

        return outputs_list

    def _build_prompt(
        self,
        node: Node,
        context: Mapping[str, Any],
        *,
        serialize_cache: Dict[int, str] | None = None,
    ) -> ChatPrompt:
        """The chat request of one LLM operator, rendered by the model's chat template (``render_chat_prompt``).

        ``system`` is the rendered system prompt; ``user`` holds one ``[Input::name]`` block per input value (in the
        template's ``inputs`` order), then one ``[DB::query]`` block per SQL result the operator itself declares
        (``db_queries``, recorded by the parser in ``node.raw[SQL_INPUTS_KEY]``), joined by blank lines. Any other input,
        whatever its shape (an HTTP or LLM output with a ``rows`` key included), stays an ``[Input]`` block. The
        baselines send the same two messages."""
        system = render_template(node.system_prompt.strip(), context) if getattr(node, "system_prompt", None) else None
        sql_inputs = [name for name in node.raw.get(SQL_INPUTS_KEY, ()) if name in node.inputs]
        blocks: List[str] = []
        for input_name in node.inputs:
            if input_name in context and input_name not in sql_inputs:
                blocks.append(f"[Input::{input_name}]\n{self._render_prompt_value(context[input_name])}")
        for name in sql_inputs:  # the operator's own SQL results, in ``db_queries`` order
            if name in context:
                value = context[name]
                label = value.get("query", "unknown") if isinstance(value, Mapping) else "unknown"
                blocks.append(f"[DB::{label}]\n{self._serialize_db_result(value, serialize_cache=serialize_cache)}")
        prompt = render_chat_prompt(node.model, system, "\n\n".join(blocks))
        node_max_tokens = node.raw.get("max_tokens")  # optional template key (none of W1-W6, W+ has it): the operator's token limit
        if node_max_tokens is not None:
            limit = int(node_max_tokens)
            prompt.sampling["max_tokens"] = min(limit, prompt.sampling.get("max_tokens", limit))
        return prompt

    def _render_prompt_value(self, value: Any) -> str:
        """An ``[Input::name]`` value as the baselines render it: a mapping with ``rows`` is trimmed like a SQL result."""
        if isinstance(value, Mapping) and "rows" in value:
            value = self._prepare_result_for_prompt(value)
        try:
            if isinstance(value, (Mapping, Sequence)) and not isinstance(value, (str, bytes, bytearray)):
                return json.dumps(value, ensure_ascii=False)
        except TypeError:
            pass
        return str(value)

    def _serialize_db_result(
        self,
        result: Any,
        *,
        serialize_cache: Dict[int, str] | None = None,
    ) -> str:
        if not isinstance(result, Mapping):
            try:
                return json.dumps(result, ensure_ascii=False)
            except TypeError:
                return str(result)
        if serialize_cache is not None:
            key = id(result)
            cached = serialize_cache.get(key)
            if cached is not None:
                return cached
        prepared = self._prepare_result_for_prompt(result)
        encoded = json.dumps(prepared, ensure_ascii=False, default=str)
        if serialize_cache is not None:
            serialize_cache[id(result)] = encoded
        return encoded

    def _maybe_parse_structured_response(self, response: str) -> Any:
        candidates: List[str] = [response.strip()]
        block_pattern = re.compile(r"```(?:json)?\s*(\{[\s\S]+?\})\s*```", re.IGNORECASE)
        candidates.extend(block_pattern.findall(response))

        first_brace = response.find("{")
        last_brace = response.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(response[first_brace:last_brace + 1])

        for candidate in candidates:
            candidate = candidate.strip()
            if not candidate:
                continue
            parsed = maybe_parse_json(candidate)
            if isinstance(parsed, dict):
                return parsed

        text = response.strip()
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            brace = text.find("{", idx)
            if brace == -1:
                break
            try:
                parsed, end = decoder.raw_decode(text, brace)
            except json.JSONDecodeError:
                idx = brace + 1
                continue
            if isinstance(parsed, dict):
                return parsed
            idx = end
        return response

    def _extract_outputs(self, node: Node, response: str) -> Dict[str, Any]:
        parsed = self._maybe_parse_structured_response(response)
        outputs: Dict[str, Any] = {}

        if isinstance(parsed, dict):
            for key in node.outputs:
                if key in parsed:
                    outputs[key] = parsed[key]
            if not outputs and node.outputs:
                outputs[node.outputs[0]] = parsed
        else:
            if node.outputs:
                outputs[node.outputs[0]] = parsed

        value = outputs.get("search_keyword")
        if isinstance(value, str):
            first = value.split(",")[0].strip()
            if first:
                outputs["search_keyword"] = first

        return outputs

    def _sanitize_value(self, value: Any, max_chars: int) -> Any:
        if isinstance(value, str):
            if len(value) > max_chars:
                return value[:max_chars] + "...[truncated]"
            return value
        if isinstance(value, Decimal):
            return str(value)  # as the baselines' DB worker sends it (pydantic JSON mode): "2246.05", "146"
        if isinstance(value, (date, datetime)):  # DATE and TIMESTAMP columns
            return value.isoformat()
        if isinstance(value, Mapping):
            return {k: self._sanitize_value(v, max_chars) for k, v in value.items()}
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return [self._sanitize_value(item, max_chars) for item in value]
        return value

    def _prepare_result_for_prompt(self, result: Mapping[str, Any]) -> Mapping[str, Any]:
        max_rows = 5
        max_chars = 2000
        prepared: Dict[str, Any] = dict(result)
        rows = prepared.get("rows")
        if isinstance(rows, list):
            trimmed_rows: List[Dict[str, Any]] = []
            for row in rows[:max_rows]:
                if not isinstance(row, Mapping):
                    trimmed_rows.append(row)  # type: ignore[arg-type]
                    continue
                compact_row: Dict[str, Any] = {}
                for key, value in row.items():
                    compact_row[key] = self._sanitize_value(value, max_chars)
                trimmed_rows.append(compact_row)
            prepared["rows"] = trimmed_rows
            if len(rows) > max_rows:
                prepared["rows_truncated"] = f"{len(rows) - max_rows} rows omitted"
        return prepared


# Names re-exported by `from halo.executor import *`
__all__ = [
    "ExecutionStats",
    "DBNodeExecutor",
    "HTTPNodeExecutor",
    "stand_in_payload",
    "ProcessorNodeExecutor",
    "VLLMNodeExecutor",
]
