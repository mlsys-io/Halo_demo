"""Automatic GPU admission for the multiprocess processor (``HALO_GPU_AUTO=1``), pure helpers.

Streaming GPU workers (``HALO_GPU_STREAMING=1``) admit every dispatched task into the vLLM engine at once.
Two things go wrong when the coordinator lets a streaming engine hold more than it can use:

* **processor sharing**: instances of a later-planned operator admitted next to the unfinished instances of an
  earlier-planned (usually critical) operator on the same GPU run concurrently with them (the engine runs up to
  ``max_num_seqs`` = 1024 requests on H200-class GPUs, so no request waits), the earlier operator slows down and
  its downstream starts late, while the later operator yields nothing before it ends;
* **committed work**: instances sitting in the engine cannot be stolen by a GPU that goes idle, so a GPU that
  streamed ahead leaves the tail of its operator to itself.

With ``HALO_GPU_AUTO=1`` a GPU worker keeps at most ``HALO_GPU_AUTO_WINDOW`` micro-batches (default 1.0, in
instances: ``max_batch_size``) in flight. The coordinator refills the engine as instances complete, handing every
free slot to the earliest-planned ready operator (the existing ready order: epoch, plan order), with exactly as many
instances as fit. Everything else stays in the coordinator's ready queues, where the dispatcher and the tail
stealing rule see it. A saturated GPU therefore behaves like blocking mode at operator granularity (earlier
operators first, nothing committed beyond one micro-batch) and like streaming inside an operator (no micro-batch
tail, instance-level partial results to the downstream operators).
"""

from __future__ import annotations

import os
from typing import Optional

from .utils import env_flag


def gpu_auto_enabled(configured: Optional[bool] = None) -> bool:
    """Switch: the processor option if given, else ``HALO_GPU_AUTO`` (0/1, default off)."""
    if configured is not None:
        return bool(configured)
    return env_flag("HALO_GPU_AUTO", False)


def auto_window_instances(max_batch_size: Optional[int]) -> int:
    """Instances one GPU worker may hold in its engine under auto admission (0: no batch size, auto is off)."""
    if not max_batch_size:
        return 0
    try:
        factor = float(os.getenv("HALO_GPU_AUTO_WINDOW") or 1.0)
    except ValueError:
        factor = 1.0
    return max(1, int(round(max(0.05, factor) * int(max_batch_size))))


def auto_min_room(cap: int) -> int:
    """Smallest number of free slots worth a dispatch (an eighth of the window): avoids dust tasks."""
    return max(1, cap // 8)
