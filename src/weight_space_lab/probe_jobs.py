"""Read explicitly indexed probe jobs without exposing arbitrary workspace paths."""
from __future__ import annotations

from pathlib import Path

from .identity import digest, read_json
from .projects import ProjectStore, valid_id


def read_probe_job(store: ProjectStore, job_id: str) -> dict:
    valid_id(job_id)
    index = store.workspace / "probe-index" / (job_id + ".json")
    if index.is_symlink() or index.resolve() != index:
        raise ValueError("Probe index cannot be redirected")
    entry = read_json(index.read_bytes())
    directory = store.workspace / entry["relative_directory"]
    if directory.resolve() != directory or not directory.is_relative_to(store.workspace) or directory == store.workspace:
        raise ValueError("Probe job must stay inside its workspace")
    if directory.name != job_id:
        raise ValueError("Probe job ID differs from its directory")
    def read(name: str, optional: bool = False):
        path = directory / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("Probe files cannot redirect to other evidence")
        if optional and not path.exists():
            return None
        return read_json(path.read_bytes())
    request = read("request.json")
    if request.get("kind") != "strict-probe":
        raise ValueError("Unsupported indexed probe kind")
    state = read("run.json")
    plan = read("strict-repair-plan.json")
    if plan != request["strict_plan"] or digest((directory / "strict-repair-plan.json").read_bytes()) != entry["plan_sha256"]:
        raise ValueError("Frozen probe plan changed")
    screen = []
    screen_root = directory / "screen"
    if screen_root.is_symlink():
        raise ValueError("Probe screen directory cannot be redirected")
    for path in sorted(screen_root.glob("*.json")):
        screen.append(read("screen/" + path.name))
    result = read("strict-repair-probes.json", True)
    manifest = read("artifact-manifest.json", True)
    if manifest:
        used = ["strict-repair-plan.json", "request.json"] + ["screen/" + path.name for path in sorted(screen_root.glob("*.json"))]
        if result:
            used.append("strict-repair-probes.json")
        if (directory / "mechanisms.json").exists():
            used.append("mechanisms.json")
        for name in used:
            if digest((directory / name).read_bytes()) != manifest["files"][name]["sha256"]:
                raise ValueError("Probe output differs from its immutable artifact manifest")
    contexts = list(next(iter(result["anchors"].values()))) if result else [
        key for key, value in next(iter(plan["contexts"].values()), {}).items()
        if isinstance(value, list) and value and isinstance(value[0], dict) and "role" in value[0]]
    job = {"id": job_id, "title": state["title"], "status": state["status"], "error": state.get("error"),
            "progress": read("progress.json", True), "plan_sha256": entry["plan_sha256"],
            "configuration": plan["configuration"], "task_count": len(plan["contexts"]), "preservation_split": plan["preservation"],
            "screen": screen, "result": result, "context_ids": contexts,
            "evidence_integrity": {"plan_verified": True, "output_manifest_verified": bool(manifest)},
            "mechanisms": read("mechanisms.json", True), "generation_allowed": False,
            "state_scope": "Saved runner state; refresh to read the latest progress. No execution commands are exposed."}
    from .descriptions import read_description
    from .explanations import explain_probe
    job["description"] = read_description(store, job)
    job["explanation"] = explain_probe(job)
    from .interpreter import state as interpretation_state
    job["interpretation"] = interpretation_state(store, job)
    return job


def list_probe_jobs(store: ProjectStore) -> list[dict]:
    directory = store.workspace / "probe-index"
    if not directory.exists():
        return []
    if directory.is_symlink():
        raise ValueError("Probe index cannot be redirected")
    rows = []
    for path in sorted(directory.glob("*.json")):
        job = read_probe_job(store, path.stem)
        rows.append({key: job[key] for key in ("id", "title", "status")})
    return rows
