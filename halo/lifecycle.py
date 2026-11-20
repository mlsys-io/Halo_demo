"""Process lifecycle helpers: clean shutdown on signals and orphan protection.

* :func:`install_signal_handlers` (runner / server main thread): SIGINT and SIGTERM raise
  ``KeyboardInterrupt`` once, so ``finally`` blocks run and the workers are stopped.
* :func:`guard_worker` (GPU worker process): names the process (``halo-gpu-worker``, found
  by ``scripts/cleanup_all.py``), turns SIGTERM/SIGINT into ``SystemExit`` and starts a
  watchdog that terminates the worker when its parent died (e.g. SIGKILL).
  ``prctl(PR_SET_PDEATHSIG)`` is not used because it fires when the parent *thread* that
  forked the worker exits, which breaks workers started from a server thread.
  With ``HALO_WORKER_LOG_DIR`` set, the worker's stdout/stderr go to ``gpu_worker_<id>.log`` there
  (vLLM's own log lines, for ``scripts/lifespan_report.py --vllm-log``).
* :func:`terminate_children` stops the worker's descendants (vLLM EngineCore, SGLang
  schedulers), which are what hold the GPU memory.

None of this alters a run that ends normally.
"""

from __future__ import annotations

import ctypes
import os
import signal
import sys
import threading
import time
from typing import List

ROLE_ENV = "HALO_PROC_ROLE"
OWNER_ENV = "HALO_OWNER"  # ownership marker of Halo's entry points; inherited by every process they start
GPU_WORKER_TITLE = "halo-gpu-worker"
_PARENT_POLL_S = 1.0
_FORCE_EXIT_AFTER_S = 30.0
_exiting = False  # set once the worker is shutting down; later signals are then ignored


def name_process(title: str) -> None:
    """Give the process a recognizable name: the title (``ps`` args) and the comm."""
    try:
        import setproctitle  # optional (ships with vLLM)

        setproctitle.setproctitle(title)
    except Exception:
        pass
    try:
        ctypes.CDLL(None).prctl(15, title[:15].encode(), 0, 0, 0)  # PR_SET_NAME
    except Exception:
        pass


def install_signal_handlers() -> None:
    """In the main thread: the first SIGINT/SIGTERM raises ``KeyboardInterrupt`` (so the
    caller's ``finally`` blocks stop the workers); repeated ones are ignored while that
    runs, and the third forces an exit."""
    if threading.current_thread() is not threading.main_thread():
        return
    os.environ.setdefault(OWNER_ENV, f"halo:{os.getpid()}")  # scripts/cleanup_all.py recognises Halo's processes by it
    count = [0]

    def handler(signum: int, frame: object) -> None:
        count[0] += 1
        if count[0] == 1:
            raise KeyboardInterrupt(signal.Signals(signum).name)
        if count[0] >= 3:
            terminate_children(timeout=2.0)
            os._exit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, handler)  # also replaces an inherited SIG_IGN (background jobs)


def _children_of(pid: int) -> List[int]:
    found: List[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                raw = f.read().decode(errors="replace")
            ppid = int(raw[raw.rfind(")") + 2 :].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if ppid == pid:
            found.append(int(entry))
    return found


def descendants(pid: int | None = None) -> List[int]:
    """Pids of all descendants of ``pid`` (default: this process)."""
    root = os.getpid() if pid is None else pid
    result: List[int] = []
    stack = [root]
    while stack:
        for child in _children_of(stack.pop()):
            result.append(child)
            stack.append(child)
    return result


def _alive(pid: int) -> bool:
    """Whether any thread of ``pid`` is still running.

    A zombie *status* of the thread-group leader is not enough: the leader turns zombie when
    its own thread exits while other threads may still run and hold the CUDA context. For our
    own children ``waitid(WNOWAIT)`` reports the exit of the whole thread group without
    reaping the child (its owner does that); for other descendants ``/proc/<pid>/task`` is
    inspected, and the process has exited only when every remaining thread is a zombie.
    """
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    except ChildProcessError:  # not our child (or already reaped): inspect its threads
        pass
    except OSError:
        pass
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return False
    for tid in tids:
        try:
            with open(f"/proc/{pid}/task/{tid}/stat", "rb") as f:
                raw = f.read().decode(errors="replace")
        except OSError:
            continue  # that thread just exited
        if raw[raw.rfind(")") + 2 :][:1] not in ("Z", "X"):
            return True
    return False


def terminate_children(timeout: float = 10.0) -> None:
    """SIGTERM every descendant, wait up to ``timeout`` seconds, SIGKILL the rest."""
    pids = descendants()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(_alive(p) for p in pids):
        time.sleep(0.1)
    for pid in pids:
        if _alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def begin_exit() -> None:
    """Mark the worker as shutting down: further signals no longer raise."""
    global _exiting
    _exiting = True


def guard_worker(worker_id: str, parent_pid: int | None = None) -> None:
    """Call first thing in a GPU worker process (main thread).

    ``parent_pid`` is the coordinator's pid, given by whoever spawned the worker. If the worker
    is not its child any more (the coordinator died before this point and the worker was adopted
    by PID 1 or a subreaper) it exits at once; otherwise the watchdog watches exactly that pid.
    Without it (a caller that does not know its parent) the parent at this moment is watched.
    """
    if parent_pid is not None and os.getppid() != parent_pid:
        sys.stderr.write(f"[halo] GPU worker {worker_id}: coordinator {parent_pid} is gone (parent is {os.getppid()}), exiting\n")
        sys.stderr.flush()
        raise SystemExit(1)
    os.environ[ROLE_ENV] = f"gpu-worker:{worker_id}"  # inherited by exec'd engine children
    name_process(f"{GPU_WORKER_TITLE} {worker_id}")
    log_dir = os.environ.get("HALO_WORKER_LOG_DIR")  # optional: this worker's stdout/stderr (and its engine's) to a file
    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
            fd = os.open(os.path.join(log_dir, f"gpu_worker_{worker_id}.log"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(fd)
            sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
        except Exception:
            pass

    def on_signal(signum: int, frame: object) -> None:
        # The exception may be swallowed (e.g. raised inside a finalizer), so the watchdog
        # repeats the signal until the worker is shutting down.
        if not _exiting:
            raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)

    parent = parent_pid if parent_pid is not None else os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(_PARENT_POLL_S)
        sys.stderr.write(f"[halo] GPU worker {worker_id}: parent {parent} is gone, shutting down\n")
        sys.stderr.flush()
        deadline = time.monotonic() + _FORCE_EXIT_AFTER_S
        while time.monotonic() < deadline:
            if not _exiting:
                os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(_PARENT_POLL_S)
        terminate_children(timeout=2.0)  # the clean path did not finish
        os._exit(1)

    threading.Thread(target=watch, name="halo-parent-watch", daemon=True).start()
