"""New saved-response experiments, separate from frozen imported projects."""
from __future__ import annotations

import os
import math
import fcntl
import re
import shutil
import tempfile
import tomllib
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from .acceptance import aggregate, decide, validate_rule
from .events import EventLog
from .identity import canonical, digest, read_json
from .projects import ReadOnlyProjectError, valid_id, writable_workspace
from .scoring import Response, ScoreContext, get_scorer
from .tasks import TaskPack, load_task_pack
from .descriptions import experiment_metadata


class TrialStore:
    def __init__(self, workspace: Path):
        self.workspace = writable_workspace(Path(workspace))

    def directory(self, experiment_id: str) -> Path:
        experiment_id = valid_id(experiment_id)
        if (self.workspace / "projects" / experiment_id).exists():
            raise ReadOnlyProjectError("Frozen imported project cannot be modified; choose a separate experiment ID")
        directory = self.workspace / "experiments" / experiment_id
        if directory.resolve() != directory or directory.is_symlink():
            raise ValueError("Experiment storage must not redirect outside its workspace")
        return directory

    def read(self, experiment_id: str) -> tuple[dict[str, Any], TaskPack, EventLog]:
        directory = self.directory(experiment_id)
        receipt_path = directory / "definition-receipt.json"
        if receipt_path.is_symlink():
            raise ValueError("Definition receipt cannot be redirected")
        receipt = read_json(receipt_path.read_bytes())
        if set(receipt["files"]) != {"experiment.json", "task-pack.json"}:
            raise ValueError("Unexpected definition files")
        data = {}
        for name, checksum in receipt["files"].items():
            path = directory / name
            if path.is_symlink() or digest(path.read_bytes()) != checksum:
                raise ValueError("Frozen experiment definition changed")
            data[name] = read_json(path.read_bytes())
        definition = data["experiment.json"]
        pack = TaskPack(data["task-pack.json"])
        if (definition["id"] != experiment_id or definition["mode"] != "saved_response_experiment"
                or definition["task_pack_sha256"] != pack.sha256):
            raise ValueError("Experiment or task-pack identity changed")
        return definition, pack, EventLog(directory)

    def list_experiments(self) -> list[dict[str, Any]]:
        root = self.workspace / "experiments"
        if not root.exists():
            return []
        return [{key: self.read(directory.name)[0][key] for key in ("id", "title", "goal", "mode")}
                for directory in sorted(root.iterdir()) if directory.is_dir() and not directory.name.startswith(".")]


def prepare_experiment(descriptor_path: Path, workspace: Path) -> tuple[dict[str, Any], TaskPack]:
    """Validate and resolve the same definition for preview and publication."""
    descriptor_path = Path(descriptor_path).resolve()
    content = descriptor_path.read_bytes()
    config = tomllib.loads(content.decode())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported experiment configuration")
    metadata = experiment_metadata(config)
    store = TrialStore(workspace)
    store.directory(metadata["id"])
    pack = load_task_pack(descriptor_path.parent / metadata["task_pack"])
    rule = {"selection": config["selection"], "constraints": config.get("constraints", [])}
    validate_rule(rule, pack)
    for key in ("title", "goal", "starting_artifact"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"Experiment needs {key}")
    valid_id(metadata["scalar_baseline_id"])
    definition = {"schema_version": 1, "id": valid_id(metadata["id"]), "title": metadata["title"],
                  "goal": metadata["goal"], "mode": "saved_response_experiment",
                  "starting_artifact": metadata["starting_artifact"], "guard_suites": metadata.get("guard_suites", []),
                  "scalar_baseline_id": metadata["scalar_baseline_id"], "acceptance": rule,
                  "task_pack_sha256": pack.sha256, "descriptor_sha256": digest(content),
                  "scorer_identities": {kind: get_scorer(kind).identity() for kind in
                                        sorted({task["scorer"] for task in pack.snapshot["tasks"].values()})},
                  "artifact_identity_scope": "Caller-declared hash; this step does not open model tensors",
                  "generation_performed": False}
    if "budget" in config:
        budget = config["budget"]
        if not isinstance(budget, dict):
            raise ValueError("Budget must be a TOML table")
        attempts, minutes = budget.get("max_candidates"), budget.get("max_gpu_minutes")
        if (set(budget) != {"max_candidates", "max_gpu_minutes"} or type(attempts) is not int or not 1 <= attempts <= 10000
                or type(minutes) not in (int, float) or not math.isfinite(minutes) or not 0 < minutes <= 100000):
            raise ValueError("Budget needs a positive candidate limit and finite positive GPU-minute limit")
        definition["budget"] = {**budget, "candidate_scope": "All scoring submissions, including the baseline and failures",
                                "gpu_scope": "Recorded planning limit; model execution is unavailable in this workflow"}
    if "setup" in config:
        definition["setup"] = config["setup"]
    return definition, pack


def create_experiment(descriptor_path: Path, workspace: Path, *, expected_definition: dict[str, Any] | None = None) -> Path:
    definition, pack = prepare_experiment(descriptor_path, workspace)
    if expected_definition is not None and definition != expected_definition:
        raise ValueError("Experiment definition changed after plan review; preview again")
    store = TrialStore(workspace)
    destination = store.directory(definition["id"])
    files = {"experiment.json": canonical(definition) + b"\n", "task-pack.json": canonical(pack.snapshot) + b"\n"}
    receipt = {"schema_version": 1, "files": {name: digest(body) for name, body in files.items()}}
    store.workspace.mkdir(parents=True, exist_ok=True)
    lock_path = store.workspace / ".definitions.lock"
    if lock_path.is_symlink():
        raise ValueError("Definition lock cannot be redirected")
    with lock_path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if destination.exists():
            old, old_pack, _ = store.read(definition["id"])
            if old != definition or old_pack.sha256 != pack.sha256:
                raise ValueError("Experiment ID already belongs to a different frozen definition")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".create-", dir=destination.parent))
            try:
                for name, body in {**files, "definition-receipt.json": canonical(receipt) + b"\n"}.items():
                    with (staging / name).open("xb") as output:
                        output.write(body)
                        output.flush()
                        os.fsync(output.fileno())
                (staging / "attempts").mkdir()
                staging.rename(destination)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
    _, _, log = store.read(definition["id"])
    with log.transaction():
        if not log.read():
            log.append("experiment_created", {"definition_sha256": digest(canonical(definition)), "task_pack_sha256": pack.sha256})
    return destination


def completed_results(directory: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for record in records:
        if record["kind"] != "candidate_completed":
            continue
        value = record["payload"]
        attempt_id = value["attempt_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
            raise ValueError("Invalid attempt identity")
        path = directory / "attempts" / (attempt_id + ".json")
        if path.is_symlink() or digest(path.read_bytes()) != value["result_sha256"]:
            raise ValueError("Candidate result changed after recording")
        result = read_json(path.read_bytes())
        if result["attempt_id"] != attempt_id:
            raise ValueError("Candidate result identity mismatch")
        results.append(result)
    return results


def score_candidate(store: TrialStore, experiment_id: str, response_bytes: bytes, *, sandbox: Any = None) -> dict[str, Any]:
    """Every attempted candidate is recorded, even when input or scoring fails."""
    definition, pack, log = store.read(experiment_id)
    directory = store.directory(experiment_id)
    attempts = directory / "attempts"
    if attempts.is_symlink() or attempts.resolve() != attempts:
        raise ValueError("Candidate storage cannot redirect outside its experiment")
    with log.transaction():
        records = log.read()
        budget = definition.get("budget")
        if budget and sum(record["kind"] == "candidate_attempted" for record in records) >= budget["max_candidates"]:
            log.append("candidate_refused", {"reason": "Candidate submission budget exhausted"})
            raise ValueError("Candidate submission budget exhausted; no scoring was performed")
        previous = completed_results(directory, records)
        transitions = [record["payload"].get("incumbent_change") for record in records if record["kind"] == "candidate_completed"]
        transitions = [item for item in transitions if item]
        incumbent_id = transitions[-1]["to"] if transitions else None
        incumbent = next((row for row in reversed(previous) if row.get("candidate_id") == incumbent_id and row["decision"]["accepted"]), None)
        attempt_id = uuid.uuid4().hex
        log.append("candidate_attempted", {"attempt_id": attempt_id, "input_sha256": digest(response_bytes)})
        result: dict[str, Any] = {"attempt_id": attempt_id, "input_sha256": digest(response_bytes), "status": "failed", "observations": [],
                                  "decision": {"accepted": False, "reason": "Candidate did not complete"}}
        change = None
        try:
            for kind, expected in definition["scorer_identities"].items():
                if get_scorer(kind).identity() != expected:
                    raise ValueError("Scorer changed since experiment creation; create a separate experiment")
            supplied = read_json(response_bytes)
            candidate_id = valid_id(supplied["candidate_id"])
            weight_hash = supplied["weight_sha256"]
            if not isinstance(weight_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", weight_hash):
                raise ValueError("Candidate needs a declared SHA-256 artifact identity")
            category = supplied["category"]
            if category not in ("scalar_baseline", "programmed_edit", "checkpoint_rollback", "base_anchor"):
                raise ValueError("Unknown edit category; fitted edits are not implemented")
            result.update(candidate_id=candidate_id, weight_sha256=weight_hash, category=category,
                          origin=supplied.get("origin", "caller-supplied saved responses"))
            rows = supplied["responses"]
            responses = {row["task_id"]: row for row in rows}
            if len(responses) != len(rows) or set(responses) != set(pack.snapshot["tasks"]):
                raise ValueError("Responses must cover each opened task exactly once; restricted or extra tasks are refused")
            if any(row.get("candidate_id") == candidate_id and row.get("weight_sha256") != weight_hash for row in previous):
                raise ValueError("Candidate ID already belongs to a different artifact")
            if any(row.get("candidate_id") == candidate_id and row["status"] == "scored"
                   and row["input_sha256"] != digest(response_bytes) for row in previous):
                raise ValueError("Candidate ID already binds different saved-response evidence")
            if incumbent is None and (candidate_id != definition["scalar_baseline_id"] or category != "scalar_baseline"):
                raise ValueError("Score the declared scalar baseline first")
            policy = definition["acceptance"]
            selection = policy["selection"]
            selecting = set(selection.get("task_ids", pack.snapshot["splits"][selection["split"]]["task_ids"]))
            constraining = {task_id for spec in policy["constraints"]
                            for task_id in spec.get("task_ids", pack.snapshot["splits"][spec["split"]]["task_ids"])}
            for name, split in pack.snapshot["splits"].items():
                if split["role"] == "holdout":
                    continue
                groups: dict[str, list[str]] = {}
                for task_id in split["task_ids"]:
                    purpose = "selection" if task_id in selecting else "constraint" if task_id in constraining else "confirmation"
                    groups.setdefault(purpose, []).append(task_id)
                for purpose, task_ids in groups.items():
                    log.append("task_use", {"attempt_id": attempt_id, "candidate_id": candidate_id,
                                           "task_ids": task_ids, "purpose": purpose, "split": name})
            if any(task["scorer"] == "functional" for task in pack.snapshot["tasks"].values()):
                if sandbox is None:
                    from tool.sandbox import Sandbox
                    sandbox = Sandbox()
                if not sandbox.checked:
                    sandbox.check()
                if incumbent:
                    for observation in incumbent["observations"]:
                        expected = observation["score"].get("legacy", {}).get("sandbox")
                        if expected is not None and expected != sandbox.identity:
                            raise ValueError("Scoring runtime differs from incumbent evidence; create a separate experiment")
            metrics = {}
            for task_id, row in responses.items():
                task = pack.task(task_id)
                _, split = pack.split_for(task_id)
                scorer = get_scorer(task["scorer"])
                ctx = ScoreContext(split["role"], sandbox if task["scorer"] == "functional" else None)
                validation = scorer.validate(task, ctx)
                response = Response(row["text"], tuple(row.get("token_ids", [])))
                scored = scorer.score(task, response, replace(ctx, validation=validation))
                result["observations"].append({"task_id": task_id, "raw_response": row["text"], "token_ids": list(response.token_ids),
                                                "score": scored, "fixture_validation": validation})
                if scored["status"] != "scored":
                    raise ValueError("Scoring infrastructure failed; outcome is not a wrong-answer score")
                metrics[task_id] = scored["metrics"]
            if incumbent is None:
                # Baseline initialization is not counted as a repair improvement.
                decision = decide(definition["acceptance"], metrics, metrics, pack)
                if not decision["measured"]:
                    raise ValueError(decision["reason"])
                selection = aggregate(definition["acceptance"]["selection"], metrics, pack)
                passed = all(item["passed"] for item in decision["constraints"])
                decision = {"accepted": passed, "selection_value": selection, "constraints": decision["constraints"],
                            "reason": "Initialize declared scalar baseline; no improvement claimed" if passed else "Scalar baseline failed an absolute guard constraint"}
            else:
                decision = decide(definition["acceptance"], metrics, incumbent["metrics"], pack)
            result.update(status="scored", metrics=metrics, decision=decision)
            if decision["accepted"]:
                change = {"from": incumbent_id, "to": candidate_id, "reason": decision["reason"],
                          "rule_sha256": digest(canonical(definition["acceptance"]))}
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            result["decision"] = {"accepted": False, "reason": str(exc)}
        body = canonical(result) + b"\n"
        path = directory / "attempts" / (attempt_id + ".json")
        with path.open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        # One completion record commits both the result and its incumbent change.
        log.append("candidate_completed", {"attempt_id": attempt_id, "result_sha256": digest(body), "incumbent_change": change})
        return result
