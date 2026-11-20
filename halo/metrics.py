from __future__ import annotations

import atexit
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class MetricsTracker:
    run_name: Optional[str] = None
    run_start: Optional[float] = None
    run_end: Optional[float] = None
    total_queries: int = 0
    query_time_sum: float = 0.0
    query_count: int = 0
    db_exec_time_sum: float = 0.0
    db_exec_count: int = 0
    api_exec_time_sum: float = 0.0
    api_exec_count: int = 0
    llm_exec_time_sum: float = 0.0
    llm_exec_count: int = 0
    llm_prompt_count: int = 0
    model_init_time_sum: float = 0.0
    model_init_count: int = 0
    batch_start: Optional[float] = None
    worker_busy_time_by_id: Dict[str, float] = field(default_factory=dict)
    worker_meta_by_id: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def start_run(self, name: str, total_queries: int) -> None:
        with self.lock:
            self.run_name = name
            self.run_start = time.perf_counter()
            self.run_end = None
            self.total_queries = total_queries
            self.query_time_sum = 0.0
            self.query_count = 0
            self.db_exec_time_sum = 0.0
            self.db_exec_count = 0
            self.api_exec_time_sum = 0.0
            self.api_exec_count = 0
            self.llm_exec_time_sum = 0.0
            self.llm_exec_count = 0
            self.llm_prompt_count = 0
            self.model_init_time_sum = 0.0
            self.model_init_count = 0
            self.batch_start = None
            self.worker_busy_time_by_id.clear()
            self.worker_meta_by_id.clear()
            self.metadata.clear()

    def start_batch(self) -> None:
        with self.lock:
            self.batch_start = time.perf_counter()

    def end_batch(self) -> Optional[float]:
        with self.lock:
            if self.batch_start is None:
                return None
            duration = time.perf_counter() - self.batch_start
            self.batch_start = None
            return duration

    def record_query_latency(self, latency: float, count: int = 1) -> None:
        if latency < 0:
            return
        with self.lock:
            self.query_time_sum += latency * max(count, 1)
            self.query_count += max(count, 1)

    def record_query_execution_time(self, duration: float, count: int = 1) -> None:
        if duration < 0 or count <= 0:
            return
        with self.lock:
            self.db_exec_time_sum += duration
            self.db_exec_count += count

    def record_api_execution_time(self, duration: float, count: int = 1) -> None:
        if duration < 0 or count <= 0:
            return
        with self.lock:
            self.api_exec_time_sum += duration
            self.api_exec_count += count

    def record_llm_execution_time(
        self,
        duration: float,
        *,
        call_count: int = 1,
        prompt_count: int = 1,
    ) -> None:
        if duration < 0 or call_count <= 0:
            return
        prompts = max(prompt_count, 0)
        with self.lock:
            self.llm_exec_time_sum += duration
            self.llm_exec_count += call_count
            self.llm_prompt_count += prompts

    def record_model_init_time(self, duration: float, count: int = 1) -> None:
        if duration < 0 or count <= 0:
            return
        with self.lock:
            self.model_init_time_sum += duration
            self.model_init_count += count

    def record_worker_busy_time(
        self,
        worker_id: str | None,
        duration: float,
        *,
        kind: str | None = None,
    ) -> None:
        if not worker_id or duration < 0:
            return
        with self.lock:
            self.worker_busy_time_by_id[worker_id] = (
                self.worker_busy_time_by_id.get(worker_id, 0.0) + duration
            )
            if kind:
                meta = self.worker_meta_by_id.setdefault(worker_id, {})
                meta.setdefault("kind", kind)

    def add_metadata(self, key: str, value: Any) -> None:
        with self.lock:
            self.metadata[key] = value

    def end_run(self) -> None:
        with self.lock:
            if self.run_start is None:
                return
            self.run_end = time.perf_counter()

    def report(self) -> None:
        with self.lock:
            if self.run_start is None:
                return
            end_time = self.run_end or time.perf_counter()
            e2e = end_time - self.run_start
            avg_query_latency = (
                (self.query_time_sum / self.query_count) if self.query_count else None
            )
            throughput = (
                (self.total_queries / e2e) if e2e > 0 and self.total_queries else None
            )
            avg_db_exec = (
                (self.db_exec_time_sum / self.db_exec_count) if self.db_exec_count else None
            )
            avg_llm_exec = (
                (self.llm_exec_time_sum / self.llm_exec_count) if self.llm_exec_count else None
            )
            avg_llm_prompt = (
                (self.llm_exec_time_sum / self.llm_prompt_count)
                if self.llm_prompt_count
                else None
            )
            avg_model_init = (
                (self.model_init_time_sum / self.model_init_count)
                if self.model_init_count
                else None
            )

        print("\n===== Halo_dev Metrics =====")
        print(f"Run: {self.run_name or 'unknown'}")
        print(f"Total queries: {self.total_queries}")
        print(f"E2E latency: {e2e:.2f}s")
        if avg_query_latency is not None:
            print(f"Avg per-query latency: {avg_query_latency:.2f}s")
        if throughput is not None:
            print(f"Throughput: {throughput:.2f} query/s")
        if self.db_exec_count:
            db_avg_str = f"{avg_db_exec:.2f}s" if avg_db_exec is not None else "n/a"
            print(
                f"DB queries: count={self.db_exec_count} "
                f"total={self.db_exec_time_sum:.2f}s "
                f"avg={db_avg_str}"
            )
        if self.api_exec_count:
            api_avg = (
                (self.api_exec_time_sum / self.api_exec_count)
                if self.api_exec_count
                else None
            )
            api_avg_str = f"{api_avg:.2f}s" if api_avg is not None else "n/a"
            print(
                f"API: count={self.api_exec_count} "
                f"total={self.api_exec_time_sum:.2f}s "
                f"avg={api_avg_str}"
            )
        if self.llm_exec_count:
            llm_avg_call_str = f"{avg_llm_exec:.2f}s" if avg_llm_exec is not None else "n/a"
            llm_avg_prompt_str = (
                f"{avg_llm_prompt:.2f}s" if avg_llm_prompt is not None else "n/a"
            )
            print(
                f"LLM exec: calls={self.llm_exec_count} prompts={self.llm_prompt_count} "
                f"total={self.llm_exec_time_sum:.2f}s "
                f"avg_call={llm_avg_call_str} avg_prompt={llm_avg_prompt_str}"
            )
        init_avg_str = f"{avg_model_init:.2f}s" if avg_model_init is not None else "n/a"
        print(
            f"Model init: count={self.model_init_count} "
            f"total={self.model_init_time_sum:.2f}s avg={init_avg_str}"
        )
        if self.metadata:
            print("Metadata:")
            for key, value in self.metadata.items():
                print(f"  - {key}: {value}")

        if self.worker_busy_time_by_id:
            print("\n===== Worker Utilization =====")
            workers = sorted(
                self.worker_busy_time_by_id.items(), key=lambda item: item[1], reverse=True
            )
            for worker_id, busy in workers:
                meta = self.worker_meta_by_id.get(worker_id) or {}
                kind = meta.get("kind")
                util = (busy / e2e) if e2e > 0 else None
                util_str = f"{util * 100:.1f}%" if util is not None else "n/a"
                kind_str = kind if kind else "n/a"
                print(
                    f"  - {worker_id}: kind={kind_str} busy={busy:.2f}s util={util_str}"
                )
            total_busy = sum(busy for _, busy in workers)
            total_workers = len(workers)
            total_util = (
                (total_busy / (e2e * total_workers)) if e2e > 0 and total_workers else None
            )
            total_util_str = f"{total_util * 100:.1f}%" if total_util is not None else "n/a"
            print(
                f"Total: workers={total_workers} busy={total_busy:.2f}s util={total_util_str}"
            )
            kind_busy: Dict[str, float] = {}
            kind_counts: Dict[str, int] = {}
            for worker_id, busy in workers:
                kind = (self.worker_meta_by_id.get(worker_id) or {}).get("kind") or "unknown"
                kind_busy[kind] = kind_busy.get(kind, 0.0) + busy
                kind_counts[kind] = kind_counts.get(kind, 0) + 1
            for kind in sorted(kind_busy.keys()):
                count = kind_counts.get(kind, 0)
                util = (kind_busy[kind] / (e2e * count)) if e2e > 0 and count else None
                util_str = f"{util * 100:.1f}%" if util is not None else "n/a"
                print(
                    f"  kind={kind} workers={count} busy={kind_busy[kind]:.2f}s util={util_str}"
                )

        print("============================\n")


_TRACKER = MetricsTracker()
atexit.register(_TRACKER.report)


def start_run(name: str, total_queries: int) -> None:
    _TRACKER.start_run(name, total_queries)


def start_batch() -> None:
    _TRACKER.start_batch()


def end_batch() -> Optional[float]:
    return _TRACKER.end_batch()


def record_query_latency(latency: float, count: int = 1) -> None:
    _TRACKER.record_query_latency(latency, count)


def record_query_execution_time(duration: float, count: int = 1) -> None:
    _TRACKER.record_query_execution_time(duration, count)


def record_api_execution_time(duration: float, count: int = 1) -> None:
    _TRACKER.record_api_execution_time(duration, count)


def record_llm_execution_time(
    duration: float,
    *,
    call_count: int = 1,
    prompt_count: int = 1,
) -> None:
    _TRACKER.record_llm_execution_time(duration, call_count=call_count, prompt_count=prompt_count)


def record_model_init_time(duration: float, count: int = 1) -> None:
    _TRACKER.record_model_init_time(duration, count=count)


def record_worker_busy_time(
    worker_id: str | None,
    duration: float,
    *,
    kind: str | None = None,
) -> None:
    _TRACKER.record_worker_busy_time(worker_id, duration, kind=kind)


def add_metadata(key: str, value: Any) -> None:
    _TRACKER.add_metadata(key, value)


def end_run() -> None:
    _TRACKER.end_run()
