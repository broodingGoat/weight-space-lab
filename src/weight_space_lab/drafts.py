"""Reviewable edit plans, kept separate from model artifacts and frozen imports.

These plans describe the existing scalar B edit vocabulary. Preview never opens
tensors; saving a plan neither creates an adapter nor starts an experiment.
"""
from __future__ import annotations

import hmac
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from .context import load_context, pointer
from .identity import canonical, digest, read_json
from .projects import ProjectStore, valid_id

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def resolve_target(context: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Resolve a cited row server-side instead of trusting client-supplied evidence."""
    if not isinstance(reference, dict) or set(reference) != {"investigation_id", "table_index", "row_index"}:
        raise ValueError("Identify the investigation, table and row of the saved target")
    investigation = next((item for item in context["investigations"] if item["id"] == reference["investigation_id"]), None)
    if investigation is None:
        raise ValueError("Unknown target investigation")
    indices = (reference["table_index"], reference["row_index"])
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Target indices must be nonnegative integers")
    try:
        table = investigation["tables"][indices[0]]
        source = context["sources"][table["source_id"]]
        row = pointer(read_json(source["content"].encode()), table["pointer"])[indices[1]]
    except IndexError as exc:
        raise ValueError("Target row does not exist") from exc
    if not table.get("target"):
        raise ValueError("This evidence table does not declare editable target scopes")
    selector = {key: pointer(row, path) for key, path in table["target"].items()}
    for name in ("layers", "projections"):
        if selector.get(name) is not None and not isinstance(selector[name], list):
            selector[name] = [selector[name]]
    return {"reference": reference, "investigation_title": investigation["title"], "selector": selector,
            "source_path": source["path"], "source_sha256": source["sha256"],
            "pointer": f"{table['pointer']}/{indices[1]}", "record": row}


def plan_draft(store: ProjectStore, project_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """Bind an explicit operation to its parent, evidence and development task IDs."""
    expected = {"target", "parent_id", "title", "rationale", "layers", "projections", "multiplier", "selection_metric"}
    if not isinstance(request, dict) or set(request) != expected:
        raise ValueError("Draft requires a target, parent, title, rationale, selector, multiplier and selection metric")
    snapshot = store.load(project_id)
    project = snapshot.project
    context = load_context(store, snapshot)
    if context is None:
        raise ValueError("Attach saved target evidence before drafting an intervention")
    target = resolve_target(context, request["target"])
    parent = next((item for item in project["candidates"] if item["id"] == request["parent_id"]), None)
    if parent is None or not parent.get("weight_sha256"):
        raise ValueError("Choose an existing adapter with a recorded artifact hash as the parent")
    for key in ("title", "rationale"):
        if not isinstance(request[key], str) or not 1 <= len(request[key].strip()) <= 2000:
            raise ValueError(f"Provide a {key} of 1–2000 characters")
    layers, projections = request["layers"], request["projections"]
    if (not isinstance(layers, list) or not layers or len(layers) > 4096
            or any(type(layer) is not int or layer < 0 for layer in layers) or len(set(layers)) != len(layers)):
        raise ValueError("Choose unique nonnegative layer indices")
    if (not isinstance(projections, list) or not projections or any(item not in PROJECTIONS for item in projections)
            or len(set(projections)) != len(projections)):
        raise ValueError("Choose unique projections from q/k/v/o/gate/up/down")
    multiplier = request["multiplier"]
    if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or not 0 <= multiplier <= 1:
        raise ValueError("Multiplier must be finite and between 0 and 1")
    if multiplier == 1:
        raise ValueError("Multiplier 1 makes no change; choose a different value")
    if request["selection_metric"] not in {"functional_pass", "strict_pass"}:
        raise ValueError("Choose functional_pass or strict_pass as the selection metric")
    metric = request["selection_metric"].removesuffix("_pass")
    tuning_count = len(project["splits"]["tuning"]["task_ids"])
    parent_count = parent.get("metrics", {}).get("tuning", {}).get(metric)
    if tuning_count and type(parent_count) is int and parent_count >= tuning_count:
        raise ValueError("Parent already passes every tuning task on this metric; choose another selection objective")
    request = {**request, "title": request["title"].strip(), "rationale": request["rationale"].strip(),
               "layers": sorted(layers), "projections": [item for item in PROJECTIONS if item in projections]}
    specification = {"id": "candidate-" + digest(canonical(request))[:20], "parent": parent["id"],
                     "operator": "scale_lora_B", "layers": request["layers"],
                     "projections": request["projections"], "multiplier": multiplier}
    warnings = ["Schema and saved evidence validated only. Model paths, tensor availability, shapes and parent weight bytes have not been checked.",
                "No adapter has been created and no behavior has been measured for this draft.",
                "The saved probe's effect does not establish the same effect on another parent adapter.",
                "Update energy and capability retention cannot be predicted from this preview."]
    original = target["selector"]
    if original.get("layers") != request["layers"] or original.get("projections") != request["projections"]:
        warnings.append("Configured scope differs from, or explicitly expands, the recorded target. Review both selectors.")
    if target["record"].get("operation") == "base_patch":
        warnings.append("This target came from activation replacement, not a local weight edit; the patch may be compensating for upstream errors.")
    check = project["splits"].get("check", {})
    if "reused" in check.get("evidence_status", ""):
        warnings.append("Check tasks are reused development evidence; continuing does not make them clean holdout.")
    return {"schema_version": 1, "mode": "intervention_draft", "status": "unexecuted",
            "request": request, "title": request["title"], "rationale": request["rationale"],
            "source_project_id": project_id, "source_measurement_sha256": project["source"]["measurement_sha256"],
            "source_snapshot_files": snapshot.receipt["files"], "source_context_sha256": context["bundle_sha256"],
            "parent": {"id": parent["id"], "label": parent["label"], "weight_sha256": parent["weight_sha256"]},
            "target": target, "edit_specification": specification,
            "write_scope": "LoRA B only; A and base matrices are intended to remain unchanged",
            "planned_module_count": len(layers) * len(projections), "module_count_verified": False,
            "evaluation_plan": {"selection": {"split": "tuning", "metric": request["selection_metric"], "minimum_improvement": 1},
                                "constraints": [{"split": split, "metric": metric, "against": parent["id"], "minimum_delta": 0}
                                                for split in ("tuning", "check") for metric in ("functional_pass", "strict_pass")],
                                "splits": project["splits"], "scalar_baseline_id": project["scalar_baseline_id"],
                                "holdout_access": False},
            "warnings": warnings, "execution_supported": False, "generation_performed": False}


def preview_draft(store: ProjectStore, project_id: str, request: dict[str, Any], secret: str) -> dict[str, Any]:
    plan = plan_draft(store, project_id, request)
    token = hmac.digest(secret.encode(), canonical(plan), "sha256").hex()
    return {"plan": plan, "plan_token": token}


def _directory(store: ProjectStore) -> Path:
    directory = store.workspace / "intervention-drafts"
    if directory.is_symlink() or directory.resolve() != directory:
        raise ValueError("Draft storage must not redirect outside its workspace")
    return directory


def save_draft(store: ProjectStore, project_id: str, request: dict[str, Any], token: str, secret: str) -> dict[str, Any]:
    """Revalidate before immutable publication; token authorizes saving a plan only."""
    preview = preview_draft(store, project_id, request, secret)
    if not isinstance(token, str) or not hmac.compare_digest(preview["plan_token"], token):
        raise ValueError("Draft changed or preview expired; preview again before saving")
    plan = preview["plan"]
    checksum = digest(canonical(plan))
    draft_id = "draft-" + checksum
    envelope = canonical({"id": draft_id, "sha256": checksum, "plan": plan})
    directory = _directory(store)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (draft_id + ".json")
    if destination.is_symlink():
        raise ValueError("Draft file cannot be redirected")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
        staging = Path(output.name)
        try:
            output.write(envelope)
            output.flush()
            os.fsync(output.fileno())
            try:
                os.link(staging, destination)
            except FileExistsError:
                if destination.read_bytes() != envelope:
                    raise ValueError("Existing immutable draft differs")
        finally:
            staging.unlink(missing_ok=True)
    return {"id": draft_id, "sha256": checksum, "plan": plan}


def read_draft(store: ProjectStore, draft_id: str) -> dict[str, Any]:
    path = _directory(store) / (valid_id(draft_id) + ".json")
    if path.is_symlink():
        raise ValueError("Draft file cannot be redirected")
    envelope = read_json(path.read_bytes())
    checksum = digest(canonical(envelope["plan"]))
    if envelope["sha256"] != checksum or envelope["id"] != draft_id or draft_id != "draft-" + checksum:
        raise ValueError("Saved draft identity changed")
    return envelope


def list_drafts(store: ProjectStore, project_id: str) -> list[dict[str, Any]]:
    directory = _directory(store)
    if not directory.exists():
        return []
    rows = []
    for path in sorted(directory.glob("draft-*.json")):
        value = read_draft(store, path.stem)
        if value["plan"]["source_project_id"] == project_id:
            rows.append({"id": value["id"], "title": value["plan"]["title"], "status": "unexecuted"})
    return rows
