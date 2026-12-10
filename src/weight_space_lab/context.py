"""Attach saved investigations without rewriting an immutable project import.

Display annotations are authored interpretation. Tables and original programs
come from explicitly pinned files, copied as data and never executed.
"""
from __future__ import annotations

import fcntl
import os
import tempfile
from pathlib import Path
from typing import Any

from .identity import canonical, digest, read_json
from .projects import ProjectSnapshot, ProjectStore, valid_id


def pointer(value: Any, path: str) -> Any:
    """Resolve a JSON pointer; missing fields must not become invented zeroes."""
    if path == "":
        return value
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("Evidence references must be JSON pointers")
    for part in path[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not part.isdecimal() or int(part) >= len(value):
                raise ValueError("Invalid evidence array index")
            value = value[int(part)]
        elif isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise ValueError("Evidence pointer does not identify a saved field")
    return value


def _path(store: ProjectStore, project_id: str) -> Path:
    destination = store.workspace / "project-context" / (valid_id(project_id) + ".json")
    if destination.is_symlink() or destination.resolve() != destination:
        raise ValueError("Project context must not redirect outside its workspace")
    return destination


def _validate(value: dict[str, Any], snapshot: ProjectSnapshot) -> None:
    project = snapshot.project
    if (value.get("schema_version") != 1 or value.get("project_id") != project["id"]
            or value.get("measurement_sha256") != project["source"]["measurement_sha256"]):
        raise ValueError("Context must bind the exact imported project measurement")
    sources = value["sources"]
    for source_id, source in sources.items():
        valid_id(source_id)
        if source["kind"] not in {"json", "text"} or digest(source["content"].encode()) != source["sha256"]:
            raise ValueError("Context source hash mismatch")
        if source["kind"] == "json":
            read_json(source["content"].encode())
    investigation_ids = [item["id"] for item in value["investigations"]]
    if len(set(investigation_ids)) != len(investigation_ids):
        raise ValueError("Duplicate investigation IDs")
    for item in value["investigations"]:
        valid_id(item["id"])
        for source_id in item["source_ids"]:
            if source_id not in sources:
                raise ValueError("Unknown investigation source")
        for table in item["tables"]:
            source = sources[table["source_id"]]
            if table["source_id"] not in item["source_ids"] or source["kind"] != "json":
                raise ValueError("A table must reference its investigation's JSON evidence")
            rows = pointer(read_json(source["content"].encode()), table["pointer"])
            if not isinstance(rows, list):
                raise ValueError("Evidence table must reference an array")
            for row in rows:
                for column in table["columns"]:
                    pointer(row, column["pointer"])
                for field in table.get("target", {}).values():
                    pointer(row, field)
    candidates = {candidate["id"]: candidate for candidate in project["candidates"]}
    for candidate_id, note in value["candidates"].items():
        candidate = candidates[candidate_id]
        if note["weight_sha256"] != candidate["weight_sha256"]:
            raise ValueError("Candidate annotation refers to a different adapter")
        if any(item not in investigation_ids for item in note["motivation_ids"]):
            raise ValueError("Unknown motivating investigation")
        if any(item not in sources for item in note["source_ids"]):
            raise ValueError("Unknown candidate source")
        # The original export binds API-generated programs. Verify copied code
        # against that identity, rather than trusting a similarly named file.
        provenance = (candidate.get("specification") or {}).get("provenance", {})
        if note.get("program_source_id"):
            source_id = note["program_source_id"]
            if (source_id not in note["source_ids"] or sources[source_id]["kind"] != "text"
                    or sources[source_id]["sha256"] != provenance.get("edit_program_sha256")):
                raise ValueError("Program does not match the recorded edit specification")


def attach_context(descriptor: Path, store: ProjectStore) -> Path:
    """Publish an additive, idempotent sidecar; existing evidence is never overwritten."""
    descriptor = descriptor.resolve()
    config = read_json(descriptor.read_bytes())
    root = (descriptor.parent / config.pop("source_root")).resolve()
    snapshot = store.load(config["project_id"])
    for source in config["sources"].values():
        path = (root / source["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Evidence source must be a file inside the declared source root")
        content = path.read_bytes()
        if digest(content) != source["sha256"]:
            raise ValueError(f"Evidence source changed: {source['path']}")
        source["content"] = content.decode("utf-8")
    _validate(config, snapshot)
    destination = _path(store, config["project_id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    envelope = canonical({"payload": config, "sha256": digest(canonical(config))})
    # Serialize publishers. Readers see either no context or the complete file.
    with (destination.parent / ".attach.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            if destination.read_bytes() != envelope:
                raise ValueError("Project context already exists with different content")
            return destination
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            staged = Path(temporary.name)
            try:
                temporary.write(envelope)
                temporary.flush()
                os.fsync(temporary.fileno())
                os.replace(staged, destination)
            finally:
                staged.unlink(missing_ok=True)
    return destination


def load_context(store: ProjectStore, snapshot: ProjectSnapshot) -> dict[str, Any] | None:
    """Read only the attached copy, so old source paths need not remain available."""
    path = _path(store, snapshot.project["id"])
    if not path.exists():
        return None
    envelope = read_json(path.read_bytes())
    value = envelope["payload"]
    if digest(canonical(value)) != envelope["sha256"]:
        raise ValueError("Project context hash mismatch")
    _validate(value, snapshot)
    sources = value["sources"]
    for investigation in value["investigations"]:
        for table in investigation["tables"]:
            rows = pointer(read_json(sources[table["source_id"]]["content"].encode()), table["pointer"])
            table["rows"] = [[pointer(row, column["pointer"]) for column in table["columns"]] for row in rows]
    value["bundle_sha256"] = envelope["sha256"]
    return value
