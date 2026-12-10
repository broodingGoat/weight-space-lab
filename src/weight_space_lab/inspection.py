"""Import saved NNsight captures as evidence, without importing the model runtime.

Each capture must match the imported adapter hashes and exact development prompt.
The attachment is separate from the frozen project and remains usable without the
original runs directory. Failed compatibility controls never become a heatmap.
"""
from __future__ import annotations

import fcntl
import math
import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from .identity import canonical, digest, read_json
from .projects import ProjectSnapshot, ProjectStore, valid_id

CHECKS = (
    "parent_argmax_matches_saved_generation", "candidate_argmax_matches_saved_generation",
    "unchanged_trace_matches_plain", "candidate_trace_matches_plain", "restored_matches_original",
)
FIELDS = ("full_l2", "candidate_l2", "delta_l2", "relative_l2", "cosine_similarity")


def _directory(store: ProjectStore, project_id: str) -> Path:
    directory = store.workspace / "saved-traces" / valid_id(project_id)
    if directory.resolve() != directory:
        raise ValueError("Saved traces cannot redirect outside their workspace")
    return directory


def _normalize(value: dict[str, Any], snapshot: ProjectSnapshot) -> dict[str, Any]:
    """Bind a saved capture to artifacts and tokens, rather than matching labels."""
    if (value.get("schema_version") != 1 or value.get("project_id") != snapshot.project["id"]
            or value.get("measurement_sha256") != snapshot.project["source"]["measurement_sha256"]):
        raise ValueError("Saved trace must bind the exact project measurement")
    records = {}
    for name in ("request", "state", "trace"):
        source = value["sources"][name]
        if digest(source["content"].encode()) != source["sha256"]:
            raise ValueError("Saved trace source hash mismatch")
        records[name] = read_json(source["content"].encode())
    request, state, trace = (records[key] for key in ("request", "state", "trace"))
    trace_id = valid_id(value["id"])
    if (state["id"] != trace_id or request.get("kind") != "candidate-trace"
            or state.get("kind") != "candidate-trace" or state.get("status") != "complete"
            or trace.get("status") != "complete" or trace.get("engine") != "nnsight"):
        raise ValueError("Only completed saved-candidate NNsight traces are supported")
    if (trace.get("scales_restored") is not True or trace.get("weight_files_modified") is not False
            or trace.get("activation_patching") is not False or trace.get("base_layers_bypassed") is not False):
        raise ValueError("Trace must be observational, restored and leave weights unchanged")
    if any(trace.get("controls", {}).get(key, {}).get("passed") is not True for key in CHECKS):
        raise ValueError("Trace compatibility controls did not all pass")
    plan = request["trace_plan"]
    if trace["plan"] != plan or plan.get("continuation") != "prompt" or plan.get("continuation_tokens") != 0:
        raise ValueError("Trace must use its exact saved prompt-only plan")
    task_id = request["task_id"]
    task = snapshot.task(task_id)
    if task["task"]["declared_split"] not in {"tuning", "check"}:
        raise ValueError("Only imported development tasks can be inspected")
    candidates = {item["id"]: item for item in snapshot.project["candidates"]}
    identities = {}
    for role in ("parent", "candidate"):
        source = plan["sources"][role]
        candidate_id = source["candidate_id"]
        candidate = candidates[candidate_id]
        observation = next(row for row in task["observations"] if row["candidate_id"] == candidate_id)
        if (candidate["weight_sha256"] != source["files"]["adapter_model.safetensors"]
                or trace["labels"][role] != candidate_id):
            raise ValueError("Trace adapter identity differs from the imported candidate")
        if (observation["input_token_ids"] != plan["input_token_ids"]
                or observation["run_id"] != source["response_run_id"]
                or observation["generated_token_ids"][0] != source["first_token_id"]):
            raise ValueError("Trace input or saved-response identity differs from the imported task")
        identities[role] = {"candidate_id": candidate_id, "weight_sha256": candidate["weight_sha256"],
                            "response_run_id": observation["run_id"]}
    if candidates[identities["candidate"]["candidate_id"]]["parent_id"] != identities["parent"]["candidate_id"]:
        raise ValueError("Trace pair is not the candidate's recorded parent relationship")
    tokens = trace["tokens"]
    positions = plan["positions"]
    if ([token["position"] for token in tokens] != positions or len(set(positions)) != len(positions)
            or any(type(p) is not int or not 0 <= p < len(plan["input_token_ids"]) for p in positions)
            or any(token["token_id"] != plan["input_token_ids"][token["position"]] for token in tokens)):
        raise ValueError("Trace displayed tokens differ from the saved prompt")
    expected = {(layer, kind) for layer in plan["capture_layers"] for kind in ("attention", "mlp", "residual")}
    seen = set()
    for row in trace["rows"]:
        key = (row["layer"], row["kind"])
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate activation row")
        seen.add(key)
        for field in FIELDS:
            values = row[field]
            if len(values) != len(tokens) or any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
                raise ValueError("Activation values must be finite and match the captured positions")
    if seen != expected or not tokens or not seen:
        raise ValueError("Missing activation capture rows or tokens")
    return {"id": trace_id, "title": state["title"], "task_id": task_id, "status": state["status"],
            "source_experiment_id": request["parent_run_id"], "identities": identities,
            "created_at": state.get("created_at"), "finished_at": state.get("finished_at"),
            "elapsed_seconds": trace.get("elapsed_seconds"), "engine": trace["engine"],
            "engine_version": trace.get("engine_version"), "controls": trace["controls"],
            "tokens": tokens, "rows": trace["rows"], "next_token": trace.get("next_token"),
            "capture_layers": plan["capture_layers"], "input_token_count": len(plan["input_token_ids"]),
            "interpretation": trace["interpretation"], "source_hashes": {
                key: source["sha256"] for key, source in value["sources"].items()},
            "timing_scope": "Overall capture duration only; individual forward-pass timings were not recorded"}


def attach_traces(descriptor: Path, store: ProjectStore) -> list[str]:
    """Copy explicitly pinned files; never enumerate live runs or read model files."""
    descriptor = descriptor.resolve()
    config = tomllib.loads(descriptor.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported saved-trace descriptor")
    snapshot = store.load(config["project_id"])
    root = (descriptor.parent / config["source_root"]).resolve()
    pending = []
    for entry in config["traces"]:
        value = {"schema_version": 1, "project_id": config["project_id"],
                 "measurement_sha256": config["measurement_sha256"], "id": valid_id(entry["id"]), "sources": {}}
        for key in ("request", "state", "trace"):
            source = entry[key]
            path = (root / source["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Trace source escapes its explicitly selected root")
            content = path.read_bytes()
            if digest(content) != source["sha256"]:
                raise ValueError("Pinned trace source changed")
            value["sources"][key] = {**source, "content": content.decode()}
        _normalize(value, snapshot)
        pending.append(value)
    directory = _directory(store, config["project_id"])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".attach.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for value in pending:
            target = directory / (value["id"] + ".json")
            if target.resolve() != target:
                raise ValueError("Saved trace attachment cannot be redirected")
            body = canonical({"payload": value, "sha256": digest(canonical(value))})
            if target.exists():
                if target.read_bytes() != body:
                    raise ValueError("A different saved trace already has this identity")
                continue
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                staged = Path(stream.name)
                try:
                    stream.write(body)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.replace(staged, target)
                finally:
                    staged.unlink(missing_ok=True)
    return [value["id"] for value in pending]


def read_inspection(store: ProjectStore, snapshot: ProjectSnapshot) -> dict[str, Any]:
    """Only registered, verified copies are visible to browser inspection."""
    directory = _directory(store, snapshot.project["id"])
    traces = []
    if directory.exists():
        for path in sorted(directory.glob("*.json")):
            if path.resolve() != path:
                raise ValueError("Saved trace attachment cannot be redirected")
            envelope = read_json(path.read_bytes())
            value = envelope["payload"]
            if path.stem != value["id"] or digest(canonical(value)) != envelope["sha256"]:
                raise ValueError("Saved trace attachment hash mismatch")
            traces.append(_normalize(value, snapshot))
    return {"traces": traces, "generation_performed": False,
            "measurement_sha256": snapshot.project["source"]["measurement_sha256"],
            "coverage_note": "Only attached captures are shown. Missing layers, tasks or timings are not inferred."}
