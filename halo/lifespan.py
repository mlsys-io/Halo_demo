"""Run-lifespan timestamps: one JSON line per event, shared by all processes of a run.

Set ``HALO_LIFESPAN_LOG=/path/to/file.jsonl`` to enable. Child processes inherit the
variable, so the runner, the coordinator, the GPU worker processes and the CPU worker
threads all append to the same file; ``scripts/lifespan_report.py`` turns it into a
timeline and per-worker phases. With the variable unset, :func:`mark` does nothing.

Each line holds ``ts`` (``time.time()``), ``pid``, ``tid``, ``role``, ``worker``, ``event`` and
the extra fields. A line goes out in a single ``os.write`` on an ``O_APPEND``
descriptor, so processes and threads never interleave their lines.

This module imports only the standard library (the harness loads it by path).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

ENV_VAR = "HALO_LIFESPAN_LOG"

_local = threading.local()  # per-thread (role, worker), e.g. a CPU worker thread
_process: dict[str, Any] = {"role": None, "worker": None}
_fd: tuple[str, int, int] | None = None  # (path, pid, fd)


def enabled() -> bool:
    return bool(os.environ.get(ENV_VAR))


def set_context(role: str | None, worker: str | None = None, *, thread: bool = False) -> None:
    """Name the emitter of this process (or only of this thread) in every later line."""
    if thread:
        _local.role, _local.worker = role, worker
    else:
        _process["role"], _process["worker"] = role, worker


def _descriptor(path: str) -> int:
    global _fd
    pid = os.getpid()
    if _fd is not None and _fd[0] == path and _fd[1] == pid:
        return _fd[2]
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    _fd = (path, pid, fd)
    return fd


def mark(event: str, **fields: Any) -> None:
    """Append one line for ``event``; a no-op unless ``HALO_LIFESPAN_LOG`` is set."""
    path = os.environ.get(ENV_VAR)
    if not path:
        return
    try:
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "tid": threading.get_native_id(),
            "role": getattr(_local, "role", None) or _process["role"] or "main",
            "worker": getattr(_local, "worker", None) or _process["worker"],
            "event": event,
        }
        record.update(fields)
        line = (json.dumps(record, default=str, separators=(",", ":")) + "\n").encode()
        os.write(_descriptor(path), line)
    except Exception:  # logging must never break a run
        pass
