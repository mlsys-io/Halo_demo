from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no")


def _sanitize_label(label: str) -> str:
    cleaned = []
    for ch in label.strip():
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned) or "run"


def _now_tag() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


class ProgressMonitor:
    def __init__(
        self,
        *,
        output_dir: Path,
        label: str,
        total_units: int,
    ) -> None:
        self.output_dir = output_dir
        self.label = _sanitize_label(label)
        self.total_units = max(0, int(total_units))
        self.output_path = self.output_dir / f"{self.label}_progress_{_now_tag()}.csv"
        self._completed = 0
        self._file = None
        self._lock = threading.Lock()

    def start(self) -> "ProgressMonitor":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file = open(self.output_path, "w", encoding="utf-8", buffering=1)
        self._file.write("timestamp,completed,total,progress\n")
        self._write_row(0)
        return self

    def stop(self) -> None:
        with self._lock:
            if self._file:
                try:
                    self._file.flush()
                finally:
                    self._file.close()
                    self._file = None

    def record(self, completed_delta: int) -> None:
        if completed_delta <= 0 or self.total_units <= 0:
            return
        with self._lock:
            self._completed = min(self.total_units, self._completed + int(completed_delta))
            self._write_row(self._completed)

    def _write_row(self, completed: int) -> None:
        if not self._file:
            return
        timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        total = self.total_units
        progress = (completed / total) if total > 0 else 1.0
        self._file.write(f"{timestamp},{completed},{total},{progress:.4f}\n")


def start_progress_monitor(
    label: str,
    total_units: int,
    *,
    enable: bool | None = None,
    output_dir: Path | None = None,
) -> ProgressMonitor | None:
    if enable is None:
        enable = _env_flag("HALO_PROGRESS_ENABLE", False)
    if not enable or total_units <= 0:
        return None
    if output_dir is None:
        output_dir = Path(os.getenv("HALO_PROGRESS_DIR", "logs/progress"))
    return ProgressMonitor(output_dir=output_dir, label=label, total_units=total_units).start()
