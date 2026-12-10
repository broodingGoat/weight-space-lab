"""Copy a validated legacy trial into a self-contained, non-executable project.

The legacy measurement is copied byte for byte. Normalization is an additional
view; it never changes historical test, scorer, engine or acceptance identities.
"""
from __future__ import annotations

import copy
import fcntl
import os
import re
import shutil
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from ..identity import canonical, digest, read_json
from ..projects import ProjectStore, SCHEMA_VERSION, valid_id


class Sources:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.content: dict[Path, bytes] = {}

    def read(self, relative: str) -> bytes:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Source evidence path escapes its explicitly selected root")
        if path not in self.content:
            self.content[path] = path.read_bytes()
        return self.content[path]

    def json(self, relative: str) -> Any:
        return read_json(self.read(relative))

    def identities(self) -> dict[str, str]:
        return {str(path.relative_to(self.root)): digest(body) for path, body in sorted(self.content.items())}

    def verify_unchanged(self) -> None:
        for path, body in self.content.items():
            if digest(path.read_bytes()) != digest(body):
                raise ValueError("Source evidence changed while importing")


def test_identity(task: dict[str, Any]) -> str:
    """Reproduce the recorded v1 test identity without importing a live scorer."""
    keys = ("id", "split", "function", "tests", "no_mutation", "unmeasured_constraints")
    return digest(canonical({key: task.get(key) for key in keys}))


def require_equal(actual: Any, expected: Any, description: str) -> None:
    if actual != expected:
        raise ValueError(f"Legacy evidence mismatch: {description}")


def normalize(
    descriptor: dict[str, Any], sources: Sources,
) -> tuple[dict[str, Any], list[dict[str, Any]], bytes]:
    source = descriptor["source"]
    metadata = descriptor["project"]
    measurement_bytes = sources.read(source["measurement"])
    require_equal(digest(measurement_bytes), source["measurement_sha256"], "pinned measurement hash")
    measurement = read_json(measurement_bytes)
    require_equal(measurement["holdout_used"], False, "import requires development evidence only")
    run = source["run"].rstrip("/")
    report = sources.json(f"{run}/experiment.json")
    request = sources.json(f"{run}/request.json")
    require_equal(report["status"], "complete", "completed trial")
    require_equal(measurement["status"], report["status"], "trial status")
    require_equal(Path(run).name, measurement["experiment_id"], "experiment identity")
    require_equal(report["holdout_used"], False, "trial uses no holdout")
    require_equal(report["controls"], measurement["controls"], "controls")
    require_equal(report["best_candidate_id"], measurement["best_candidate_id"], "historical selection")
    require_equal(report["fresh_verification"]["matches"], measurement["fresh_process_matches"], "fresh-process matches")
    require_equal(report["fresh_verification"]["adapter_weight_sha256"], measurement["weight_sha256"], "fresh-process artifact")
    tuning, check = measurement["tuning_tasks"], measurement["check_tasks"]
    require_equal(report["tuning_ids"], tuning, "tuning membership")
    require_equal(report["check_ids"], check, "check membership")
    task_ids = tuning + check
    if not tuning or not check or len(task_ids) != len(set(task_ids)):
        raise ValueError("Declared splits must be nonempty, unique and disjoint")
    for task_id in task_ids:
        valid_id(task_id)
    # This descriptor selects a development-only manifest. Never load a task-pack
    # with restricted split content just to display development responses.
    manifest = sources.json(source["development_manifest"])
    if any(task.get("split") != "development" for task in manifest["tasks"]):
        raise ValueError("Importer requires a development-only manifest; restricted packs are unsupported")
    require_equal(digest(sources.read(source["development_manifest"])),
                  request["experiment_plan"]["development_manifest_sha256"], "frozen oracle manifest")
    oracles = {task["id"]: task for task in manifest["tasks"]}
    tasks = request["experiment_plan"]["tasks"]
    require_equal([task["id"] for task in tasks], task_ids, "task prompt membership")
    entries = {entry["candidate_id"]: entry for entry in report["ledger"]}
    if len(entries) != len(report["ledger"]):
        raise ValueError("Duplicate candidate identities")
    require_equal(list(entries), [entry["candidate_id"] for entry in measurement["ledger"]], "candidate order")
    candidates = []
    observations = []
    labels = descriptor.get("labels", {})
    for measured in measurement["ledger"]:
        candidate_id = valid_id(measured["candidate_id"])
        entry = entries[candidate_id]
        for key, value in measured.items():
            require_equal(entry[key], value, f"{candidate_id}: {key}")
        specification = entry.get("spec") or {}
        parent = specification.get("parent")
        if parent is not None and parent not in entries:
            raise ValueError("Candidate parent is absent from the imported trial")
        cells = entry["cells"]
        require_equal([cell["task_id"] for cell in cells], task_ids, "candidate task coverage")
        score_id = valid_id(entry.get("reused_from") or candidate_id)
        score_file = f"{run}/{score_id}-scores.json"
        scored = sources.json(score_file)["cells"]
        scores = {(item["task_id"], item["run_id"]): item["score"] for item in scored}
        if len(scores) != len(scored):
            raise ValueError("Duplicate saved task scores")
        candidate_observations = []
        for cell in cells:
            run_id, role, task_id = cell["run_id"], cell["role"], cell["task_id"]
            if not re.fullmatch(r"[0-9a-f]{32}", run_id) or role not in ("base", "adapter"):
                raise ValueError("Invalid saved development response identity")
            response = sources.json(f"{Path(run).parent}/{run_id}/{role}.json")
            score = scores[(task_id, run_id)]
            require_equal(score["split"], "development", "score split")
            require_equal(score["status"], "scored", "saved score status")
            require_equal(score["task_id"], task_id, "scored task identity")
            require_equal(score["response_sha256"], digest(response["raw_response"].encode()), "response hash")
            require_equal(score["test_sha256"], test_identity(oracles[task_id]), "test identity")
            for key in ("strict_pass", "lenient_pass", "test_sha256"):
                require_equal(score[key], cell["score"][key], "ledger score")
            if response.get("generation_profile_verified") is not True:
                raise ValueError("Cannot import uncontrolled generation as verified evidence")
            cases = []
            for result in score["cases"]:
                case = oracles[task_id]["tests"][result["index"]]
                cases.append({
                    **result, "input": {"args": case.get("args", []), "kwargs": case.get("kwargs", {})},
                    "expected": {"raises": case["raises"]} if "raises" in case else {"value": case["expected"]},
                })
            observation = {
                "candidate_id": candidate_id, "task_id": task_id, "run_id": run_id,
                "role": role, "raw_response": response["raw_response"],
                "generated_token_ids": response["generated_token_ids"],
                "input_token_ids": response["input_token_ids"],
                "functional_pass": score["lenient_pass"], "strict_pass": score["strict_pass"],
                "format_pass": score["extracted"]["strict"], "code": score["extracted"].get("code"),
                "cases": cases, "saved_score": score, "score_file_sha256": digest(sources.read(score_file)),
            }
            candidate_observations.append(observation)
        for split_name, split_ids in (("tuning", tuning), ("check", check)):
            subset = [row for row in candidate_observations if row["task_id"] in split_ids]
            totals = [sum(row[key] for row in subset) for key in ("functional_pass", "strict_pass")]
            require_equal(totals, entry[split_name], f"{candidate_id}: saved aggregate")
        observations.extend(candidate_observations)
        candidates.append({
            "id": candidate_id, "label": labels.get(candidate_id, candidate_id),
            "parent_id": parent, "category": entry["category"],
            "weight_sha256": entry["weight_sha256"], "specification": entry.get("spec"),
            "metrics": {name: {"functional": entry[name][0], "strict": entry[name][1]}
                        for name in ("tuning", "check")},
            "update_energy_retained": entry["fraction_of_adapter_retained"],
            "historically_accepted": entry["accepted"], "legacy_row": copy.deepcopy(measured),
        })
    latest = [row for row in observations if row["candidate_id"] == measurement["candidate_id"]]
    require_equal(sum(row["functional_pass"] for row in latest), measurement["functional_passes"], "candidate functionality")
    require_equal(sum(row["strict_pass"] for row in latest), measurement["strict_passes"], "candidate strict score")
    require_equal(sum(row["format_pass"] for row in latest), measurement["format_passes"], "candidate format score")
    per_task = {row["task_id"]: row for row in measurement["per_task_scores"]}
    for row in latest:
        saved = per_task[row["task_id"]]
        for key in ("response_sha256", "test_sha256", "strict_pass", "lenient_pass", "extraction"):
            require_equal(row["saved_score"][key], saved[key], "portable per-task evidence")
    for key in ("starting_candidate", "scalar_baseline", "reference_candidate"):
        if metadata[key] not in entries:
            raise ValueError(f"Unknown configured artifact role: {key}")
    starting = entries[metadata["starting_candidate"]]
    require_equal(entries[measurement["candidate_id"]]["spec"]["parent"], measurement["parent_id"], "latest parent")
    require_equal(entries[measurement["parent_id"]]["weight_sha256"], measurement["parent_weight_sha256"], "parent artifact identity")
    project = {
        "schema_version": SCHEMA_VERSION, "id": valid_id(metadata["id"]),
        "title": metadata["title"], "goal": metadata["goal"], "mode": "imported_read_only",
        "experiment_id": measurement["experiment_id"], "status": "complete",
        "source": {"format": source["format"], "measurement_sha256": source["measurement_sha256"]},
        "starting_artifact": {"candidate_id": metadata["starting_candidate"], "weight_sha256": starting["weight_sha256"]},
        "scalar_baseline_id": metadata["scalar_baseline"], "reference_candidate_id": metadata["reference_candidate"],
        "best_candidate_id": measurement["best_candidate_id"], "focus_candidate_id": measurement["candidate_id"],
        "guard_suites": metadata["guard_suites"], "caveats": metadata.get("caveats", []),
        "splits": {"tuning": {"task_ids": tuning, "evidence_status": "used_for_selection"},
                   "check": {"task_ids": check, "evidence_status": "reused_and_used_in_acceptance"}},
        "contamination_history": "Imported historical use; no claim of a complete prospective event ledger",
        "selection_policy": report["selection_policy"], "selection_result": measurement["selection_result"],
        "controls": measurement["controls"], "fresh_process_matches": measurement["fresh_process_matches"],
        "privacy_retention": measurement["privacy_retention"], "holdout_used": False,
        "candidates": candidates,
        "tasks": [{"id": task["id"], "prompt": task["task"],
                   "declared_split": "tuning" if task["id"] in tuning else "check",
                   "evidence_status": "used_for_selection" if task["id"] in tuning else "reused_and_used_in_acceptance"}
                  for task in tasks],
        "capabilities": {"read_evidence": True, "edit": False, "execute": False, "resume": False},
        "artifact_availability": "Recorded identities only; model files were not opened or verified during import",
    }
    return project, observations, measurement_bytes


def import_project(descriptor_path: Path, workspace: Path) -> Path:
    descriptor_path = Path(descriptor_path).resolve()
    descriptor_bytes = descriptor_path.read_bytes()
    descriptor = tomllib.loads(descriptor_bytes.decode())
    if descriptor.get("schema_version") != 1 or descriptor["source"].get("format") != "legacy-adapter-trial-v1":
        raise ValueError("Unsupported project descriptor or legacy format")
    store = ProjectStore(Path(workspace))
    root = (descriptor_path.parent / descriptor["source"]["root"]).resolve()
    sources = Sources(root)
    project, observations, measurement = normalize(descriptor, sources)
    destination = store.directory(project["id"])
    payloads = {"project.json": canonical(project) + b"\n",
                "observations.json": canonical(observations) + b"\n", "measurement.json": measurement}
    receipt = {
        "schema_version": SCHEMA_VERSION, "project_id": project["id"],
        "descriptor_sha256": digest(descriptor_bytes), "sources": sources.identities(),
        "files": {name: digest(body) for name, body in payloads.items()},
        "operation": "read-only evidence import; no generation, scoring or tensor access",
    }
    sources.verify_unchanged()
    store.workspace.mkdir(parents=True, exist_ok=True)
    # Serialize publishers; never replace a concurrently created project directory.
    with (store.workspace / ".import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            previous = store.load(project["id"])
            require_equal(previous.receipt, receipt, "project ID already belongs to different evidence")
            return destination
        parent = destination.parent
        parent.mkdir(exist_ok=True)
        if parent.resolve() != parent:
            raise ValueError("Project container must not be a redirected directory")
        staging = Path(tempfile.mkdtemp(prefix=".import-", dir=parent))
        try:
            published = {**payloads, "import-receipt.json": canonical(receipt) + b"\n"}
            for name, body in published.items():
                with (staging / name).open("xb") as stream:
                    stream.write(body)
                    stream.flush()
                    os.fsync(stream.fileno())
            staging.rename(destination)
            directory_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    store.load(project["id"])
    return destination
