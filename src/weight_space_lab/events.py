"""Append-only, hash-chained records for candidate and task-use provenance."""
from __future__ import annotations

import fcntl
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .identity import canonical, digest, read_json


class EventLog:
    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / "events.jsonl"
        self.owner: int | None = None

    @contextmanager
    def transaction(self) -> Iterator["EventLog"]:
        """Readers share the same lock so a half-published attempt is never hidden."""
        lock_path = self.directory / ".events.lock"
        if lock_path.is_symlink() or self.path.is_symlink():
            raise ValueError("Event records must not redirect outside their experiment")
        with lock_path.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            self.owner = threading.get_ident()
            try:
                yield self
            finally:
                self.owner = None

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        raw = self.path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            raise ValueError("Incomplete event record; inspect it instead of silently repairing history")
        previous = None
        records = []
        for index, line in enumerate(raw.splitlines(), 1):
            record = read_json(line)
            value = dict(record)
            checksum = value.pop("sha256", None)
            if record.get("sequence") != index or record.get("previous_sha256") != previous or checksum != digest(canonical(value)):
                raise ValueError("Event history integrity check failed")
            records.append(record)
            previous = checksum
        return records

    def append(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.owner != threading.get_ident():
            raise RuntimeError("Append requires an event transaction")
        records = self.read()
        record = {"sequence": len(records) + 1, "previous_sha256": records[-1]["sha256"] if records else None,
                  "time_utc": datetime.now(timezone.utc).isoformat(), "kind": kind, "payload": payload}
        record["sha256"] = digest(canonical(record))
        with self.path.open("ab") as stream:
            stream.write(canonical(record) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        return record


def exposure(pack: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for name, split in pack["splits"].items():
        for task_id in split["task_ids"]:
            result[task_id] = {"declared_split": name, "role": split["role"],
                               "clean": split["initial_status"] == "clean", "initial_status": split["initial_status"],
                               "selection_use": False, "inspection_count": 0, "attempts": []}
    for record in records:
        if record["kind"] == "evidence_inspected":
            for task_id in record["payload"]["task_ids"]:
                row = result[task_id]
                row["inspection_count"] += 1
                if row["role"] in ("check", "guard"):
                    row["clean"] = False
            continue
        if record["kind"] != "task_use":
            continue
        payload = record["payload"]
        for task_id in payload["task_ids"]:
            row = result[task_id]
            row["attempts"].append(payload["attempt_id"])
            if payload["purpose"] in ("selection", "constraint", "proposer_feedback"):
                row["selection_use"] = True
                row["clean"] = False
            if row["role"] == "check" and len(set(row["attempts"])) > 1:
                row["clean"] = False
    return result
