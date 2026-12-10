"""Conservative persisted GPU-job runtime accounting across cancel and resume."""
from __future__ import annotations

import time
from pathlib import Path

from .core import atomic_json


def begin(directory: Path, limit_seconds: float) -> float:
    import json
    path = directory / "execution-clock.json"
    value = json.loads(path.read_text()) if path.exists() else {"used_seconds": 0.0, "active_since": None}
    now = time.time()
    if value["active_since"] is not None:
        # A missing finish receipt cannot refund time. This may overcharge idle
        # time after a crash, which is preferable to renewing authorization.
        value["used_seconds"] += max(0.0, now - value["active_since"])
    remaining = limit_seconds - value["used_seconds"]
    if remaining <= 0:
        raise ValueError("Cumulative GPU-job runtime budget exhausted")
    value["active_since"] = now
    atomic_json(path, value)
    return remaining


def finish(directory: Path) -> None:
    import json
    path = directory / "execution-clock.json"
    if not path.exists():
        return
    value = json.loads(path.read_text())
    if value["active_since"] is not None:
        value["used_seconds"] += max(0.0, time.time() - value["active_since"])
        value["active_since"] = None
        atomic_json(path, value)
