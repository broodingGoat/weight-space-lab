"""Versioned reading guides, separate from immutable execution configurations."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from .identity import canonical, digest, read_json
from .projects import ProjectStore, valid_id


def experiment_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Both existing TOML dialects share identity, title and goal, not execution semantics."""
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported experiment description version")
    section = config.get("experiment", config.get("project"))
    if not isinstance(section, dict):
        raise ValueError("A TOML description needs an experiment or project section")
    for key in ("id", "title", "goal"):
        if not isinstance(section.get(key), str) or not section[key].strip():
            raise ValueError(f"Experiment description requires {key}")
    valid_id(section["id"])
    return dict(section)


def _path(store: ProjectStore, job_id: str) -> Path:
    path = store.workspace / "probe-descriptions" / (valid_id(job_id) + ".json")
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("Descriptions cannot redirect outside their workspace")
    return path


def validate_description(value: dict[str, Any], job: dict) -> None:
    definition = value["definition"]
    metadata = experiment_metadata(definition)
    if definition.get("kind") != "probe-reading-guide" or definition["source"]["plan_sha256"] != job["plan_sha256"]:
        raise ValueError("Reading guide must bind the exact executed probe plan")
    if metadata["goal"] != job["configuration"].get("goal"):
        raise ValueError("Reading-guide goal must match the frozen execution goal")
    if set(definition["contexts"]) != set(job["context_ids"]):
        raise ValueError("Context descriptions must cover exactly the executed contexts")
    for context in definition["contexts"].values():
        for field in ("label", "description", "expected", "threshold_note"):
            if not isinstance(context.get(field), str) or not context[field].strip():
                raise ValueError("Each context needs a label, description, expected behavior and threshold note")
    anchors = set((job.get("result") or {}).get("anchors", {}))
    if anchors and set(definition["references"]) != anchors:
        raise ValueError("Reference descriptions must cover the recorded anchors")
    if not metadata.get("question") or not metadata.get("hypothesis"):
        raise ValueError("A reading guide needs its question and explanatory hypothesis")
    if definition["source"].get("authored_after_run") is not True:
        raise ValueError("An attached guide must disclose that it was authored after the run")


def attach_description(store: ProjectStore, job_id: str, descriptor: Path) -> Path:
    """Copy TOML and project context once; preserve the execution plan and prior guides."""
    from .probe_jobs import read_probe_job
    job = read_probe_job(store, job_id)
    content = descriptor.read_bytes()
    definition = tomllib.loads(content.decode())
    parent = (descriptor.resolve().parent / definition["source"]["project_descriptor"]).resolve()
    if not parent.is_relative_to(descriptor.resolve().parent.parent):
        raise ValueError("Project descriptor must stay within the description's project tree")
    parent_content = parent.read_bytes()
    project_config = tomllib.loads(parent_content.decode())
    project = experiment_metadata(project_config)
    if definition["source"]["project_id"] != project["id"]:
        raise ValueError("Parent project identity differs from the reading guide")
    value = {"schema_version": 1, "definition": definition, "project": project,
             "descriptor_name": descriptor.name, "descriptor_toml": content.decode(), "descriptor_sha256": digest(content),
             "project_descriptor_name": parent.name, "project_descriptor_toml": parent_content.decode(),
             "project_descriptor_sha256": digest(parent_content), "project_labels": project_config.get("labels", {})}
    validate_description(value, job)
    path = _path(store, job_id)
    body = canonical({"payload": value, "sha256": digest(canonical(value))})
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError("A different immutable reading guide already exists; preserve it before attaching a new edition")
        return path
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(staged, path)
        finally:
            staged.unlink(missing_ok=True)
    return path


def read_description(store: ProjectStore, job: dict) -> dict | None:
    path = _path(store, job["id"])
    if not path.exists():
        return None
    envelope = read_json(path.read_bytes())
    value = envelope["payload"]
    if digest(canonical(value)) != envelope["sha256"]:
        raise ValueError("Reading guide identity changed")
    if (digest(value["descriptor_toml"].encode()) != value["descriptor_sha256"]
            or tomllib.loads(value["descriptor_toml"]) != value["definition"]
            or digest(value["project_descriptor_toml"].encode()) != value["project_descriptor_sha256"]):
        raise ValueError("Reading guide differs from its source TOML")
    project_config = tomllib.loads(value["project_descriptor_toml"])
    if experiment_metadata(project_config) != value["project"] or project_config.get("labels", {}) != value["project_labels"]:
        raise ValueError("Project reading context differs from its source TOML")
    validate_description(value, job)
    references = {key: {**reference, "label": value["project_labels"].get(reference.get("candidate_id"), key)}
                  for key, reference in value["definition"]["references"].items()}
    return {**value, "references": references, "bundle_sha256": envelope["sha256"]}
