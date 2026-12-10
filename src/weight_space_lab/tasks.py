"""Content-defined task packs with pinned, separately stored split manifests."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .identity import canonical, digest, read_json
from .projects import valid_id

SCORER_IDS = frozenset({"diagnostic", "functional"})
SPLIT_ROLES = frozenset({"selection", "check", "guard", "holdout"})


@dataclass(frozen=True)
class TaskPack:
    snapshot: dict[str, Any]

    @property
    def sha256(self) -> str:
        return digest(canonical(self.snapshot))

    def task(self, task_id: str) -> dict[str, Any]:
        """Restricted split content never enters this snapshot or the scorer."""
        if task_id not in self.snapshot["tasks"]:
            raise PermissionError("Task is not in the opened development splits; restricted tasks are refused")
        return self.snapshot["tasks"][task_id]

    def split_for(self, task_id: str) -> tuple[str, dict[str, Any]]:
        self.task(task_id)
        return next((name, split) for name, split in self.snapshot["splits"].items()
                    if task_id in split["task_ids"])


def load_task_pack(path: Path) -> TaskPack:
    path = Path(path).resolve()
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported task-pack schema")
    pack_id = valid_id(config["pack"]["id"])
    tasks: dict[str, Any] = {}
    splits: dict[str, Any] = {}
    sources = {path.name: digest(raw)}

    def checked(relative: str, checksum: str) -> bytes:
        source = (path.parent / relative).resolve()
        if not source.is_relative_to(path.parent):
            raise ValueError("Task-pack content must stay inside its directory")
        content = source.read_bytes()
        if digest(content) != checksum:
            raise ValueError(f"Task-pack hash mismatch: {relative}")
        sources[relative] = checksum
        return content

    for name, split in config["splits"].items():
        valid_id(name)
        role = split["role"]
        status = split.get("initial_status", "unknown")
        if role not in SPLIT_ROLES or status not in ("clean", "unknown", "reused", "public_fixture"):
            raise ValueError("Invalid split role or initial exposure status")
        if role == "holdout":
            # Do not even open a restricted manifest to enumerate task IDs.
            splits[name] = {"role": role, "task_ids": [], "initial_status": status,
                            "access": "restricted_unopened"}
            continue
        manifest = read_json(checked(split["manifest"], split["sha256"]))
        if not isinstance(manifest, list) or not manifest:
            raise ValueError("Opened splits need a nonempty task manifest")
        ids = []
        for item in manifest:
            task_id = valid_id(item["id"])
            if task_id in tasks:
                raise ValueError("Task IDs must be unique across frozen splits")
            task = read_json(checked(item["path"], item["sha256"]))
            if task.get("id") != task_id or task.get("scorer") not in SCORER_IDS:
                raise ValueError("Task identity or scorer kind is invalid")
            if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
                raise ValueError("Each task needs a nonempty prompt")
            tasks[task_id] = task
            ids.append(task_id)
        splits[name] = {"role": role, "task_ids": ids, "initial_status": status, "access": "opened"}
    if not any(split["role"] == "selection" for split in splits.values()):
        raise ValueError("Task pack needs a selection split")
    snapshot = {"schema_version": 1, "id": pack_id, "tasks": tasks, "splits": splits,
                "source_hashes": sources, "config_sha256": digest(raw)}
    if "generation" in config:
        generation = config["generation"]
        cases = read_json(checked(generation["manifest"], generation["sha256"]))
        snapshot["generation_cases"] = validate_generation_cases(cases, TaskPack(snapshot))
    return TaskPack(snapshot)


def validate_generation_cases(cases: Any, pack: TaskPack) -> list[dict[str, Any]]:
    """Bind one physical answer to two oracles without duplicating generation.

    Prompt variants live in a separately hashed pack manifest. Split membership
    comes exclusively from the paired oracle tasks, never their list order.
    """
    from tool.core import validate_task
    from tool.evaluate import task_context
    if not isinstance(cases, list) or not cases:
        raise ValueError("Generation manifest needs a nonempty case list")
    seen_cases: set[str] = set()
    seen_tasks: set[str] = set()
    for case in cases:
        case_id = valid_id(case["id"])
        if case_id in seen_cases:
            raise ValueError("Duplicate generation case")
        seen_cases.add(case_id)
        oracles = case["oracles"]
        if set(oracles) != {"privacy", "functional"} or len(set(oracles.values())) != 2:
            raise ValueError("Each case needs distinct privacy and functional oracle IDs")
        memberships = []
        functions = []
        contexts = []
        for task_id in oracles.values():
            task = pack.task(task_id)
            if task_id in seen_tasks or task["scorer"] != "functional":
                raise ValueError("Each opened oracle must appear once and use the functional scorer")
            seen_tasks.add(task_id)
            memberships.append(pack.split_for(task_id)[0])
            functions.append(task["oracle"]["function"])
            contexts.append(task_context(task["oracle"]))
        if len(set(memberships)) != 1 or len(set(functions)) != 1:
            raise ValueError("Paired oracles must share a named split and callable entry point")
        if contexts[0] != contexts[1]:
            raise ValueError("Paired privacy and functional oracles must share the same context.py")
        if set(case["variants"]) != {"without_reminder", "with_reminder"}:
            raise ValueError("Declare exactly the two reminder variants")
        for prompt in case["variants"].values():
            validate_task(prompt)
        if case["variants"]["without_reminder"] == case["variants"]["with_reminder"]:
            raise ValueError("Reminder variants must be distinct")
    if seen_tasks != set(pack.snapshot["tasks"]):
        raise ValueError("Generation cases must cover each opened oracle exactly once")
    return cases
