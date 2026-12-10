"""Read frozen project snapshots without requiring a model or local configuration."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .identity import digest, read_json

SCHEMA_VERSION = 1
SNAPSHOT_FILES = frozenset({"project.json", "observations.json", "measurement.json"})


class ReadOnlyProjectError(PermissionError):
    """A frozen evidence import cannot be used as an execution workspace."""


def valid_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        raise ValueError("Use a project, candidate or task ID with letters, numbers, hyphens or underscores")
    return value


def writable_workspace(path: Path) -> Path:
    """Imports may never publish into the legacy evidence stores, including aliases."""
    path = path.expanduser().resolve()
    if set(path.parts) & {"runs", "weights", "measurements"} or path.name == "config.local.toml":
        raise ValueError("Workspace must be separate from frozen evidence and local configuration")
    return path


@dataclass(frozen=True)
class ProjectSnapshot:
    project: dict[str, Any]
    observations: list[dict[str, Any]]
    measurement: dict[str, Any]
    receipt: dict[str, Any]

    def require_mutable(self, action: str) -> None:
        """Enforce preservation in services, regardless of button or client state."""
        raise ReadOnlyProjectError(f"Imported project is read-only; {action} requires a separate experiment")

    def task(self, task_id: str) -> dict[str, Any]:
        valid_id(task_id)
        task = next((row for row in self.project["tasks"] if row["id"] == task_id), None)
        if task is None:
            raise KeyError("Task is not part of this imported development evidence")
        return {"task": task, "observations": [row for row in self.observations if row["task_id"] == task_id]}


class ProjectStore:
    def __init__(self, workspace: Path):
        # Opening an absent workspace must not create directories as a read side effect.
        self.workspace = writable_workspace(Path(workspace))

    def directory(self, project_id: str) -> Path:
        directory = self.workspace / "projects" / valid_id(project_id)
        if directory.is_symlink() or directory.resolve() != directory:
            raise ValueError("Project directories must not redirect outside their workspace")
        return directory

    def load(self, project_id: str) -> ProjectSnapshot:
        directory = self.directory(project_id)
        receipt_path = directory / "import-receipt.json"
        if receipt_path.is_symlink():
            raise ValueError("Import receipt must not redirect outside its project")
        receipt = read_json(receipt_path.read_bytes())
        if receipt.get("schema_version") != SCHEMA_VERSION or receipt.get("project_id") != project_id:
            raise ValueError("Invalid import receipt identity")
        files = receipt.get("files", {})
        if set(files) != SNAPSHOT_FILES:
            raise ValueError("Import receipt must bind exactly the supported evidence files")
        payloads: dict[str, Any] = {}
        for name, checksum in files.items():
            path = directory / name
            if path.is_symlink():
                raise ValueError("Imported evidence must not redirect to live source files")
            content = path.read_bytes()
            if digest(content) != checksum:
                raise ValueError(f"Imported evidence hash mismatch: {name}")
            payloads[name] = read_json(content)
        project = payloads["project.json"]
        if (project.get("schema_version") != SCHEMA_VERSION or project.get("id") != project_id
                or project.get("mode") != "imported_read_only"):
            raise ValueError("Unsupported or writable imported project schema")
        if digest((directory / "measurement.json").read_bytes()) != project["source"]["measurement_sha256"]:
            raise ValueError("Project source identity differs from its measurement")
        return ProjectSnapshot(project, payloads["observations.json"], payloads["measurement.json"], receipt)

    def list_projects(self) -> list[dict[str, Any]]:
        root = self.workspace / "projects"
        if not root.exists():
            return []
        projects = []
        for directory in sorted(root.iterdir()):
            if directory.name.startswith(".") or not directory.is_dir():
                continue
            snapshot = self.load(directory.name)
            project = snapshot.project
            projects.append({key: project[key] for key in ("id", "title", "goal", "mode", "experiment_id")})
        return projects
