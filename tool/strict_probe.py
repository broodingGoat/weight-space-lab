"""Freeze teacher-forced probe inputs in a new workspace; never modify source evidence."""
from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import time
import uuid
from pathlib import Path

from weight_space_lab.identity import canonical, digest, read_json
from weight_space_lab.projects import writable_workspace
from .core import build_prompt


def seal(path: Path, value: object) -> None:
    """Write a complete immutable artifact, allowing identical replay only."""
    content = canonical(value) + b"\n"
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Immutable probe artifact differs: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # A partial write is never published under its final name.
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def preservation_split(root: Path, config: dict) -> tuple[list[dict], dict]:
    """Validate repository and ID disjointness before treating eval rows as development."""
    manifest_path = root / config["manifest"]
    manifest = read_json(manifest_path.read_bytes())
    train_path, eval_path = root / config["train"], root / config["evaluation"]
    train = [read_json(line) for line in train_path.read_bytes().splitlines() if line.strip()]
    evaluation = [read_json(line) for line in eval_path.read_bytes().splitlines() if line.strip()]
    train_ids, eval_ids = {row["id"] for row in train}, {row["id"] for row in evaluation}
    train_repos = {row["metadata"]["repository"] for row in train}
    eval_repos = {row["metadata"]["repository"] for row in evaluation}
    combined = sorted(train_ids | eval_ids)
    if (len(train) != manifest["train_rows"] or len(evaluation) != manifest["eval_rows"]
            or len(train_ids) != len(train) or len(eval_ids) != len(evaluation)
            or train_ids & eval_ids or train_repos & eval_repos
            or sorted(train_repos) != manifest["train_repositories"]
            or sorted(eval_repos) != manifest["eval_repositories"]
            or digest("\n".join(combined).encode()) != manifest["row_ids_sha256"]):
        raise ValueError("Preservation split manifest/disjointness verification failed")
    selected = sorted(evaluation, key=lambda row: row["id"])[:config["maximum_rows"]]
    evidence = {"status": config["status"], "row_ids": [row["id"] for row in selected],
                "rows": len(selected), "available_rows": len(evaluation), "train_disjoint": True,
                "repositories_disjoint": True, "clean_holdout": False,
                "files": {str(path.resolve()): digest(path.read_bytes()) for path in (manifest_path, train_path, eval_path)}}
    return selected, evidence


def skeleton(code: str) -> str:
    """Keep signatures, not solved function bodies, in the training-style coding context."""
    tree = ast.parse(code)
    for item in tree.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            item.body = [ast.Pass()]
    return ast.unparse(ast.fix_missing_locations(tree))


def grid(layers: int, config: dict) -> tuple[list[dict], list[dict]]:
    globals_ = [{"id": "global-" + str(scale).replace(".", "p"), "layers": list(range(layers)),
                 "scope": "all", "multiplier": scale} for scale in config["global_scales"]]
    cumulative = []
    for direction in ("top", "bottom"):
        for size in sorted(set(list(range(config["cumulative_step"], layers + 1, config["cumulative_step"])) + [layers])):
            selected = list(range(layers - size, layers)) if direction == "top" else list(range(size))
            for scope in config["scopes"]:
                cumulative.append({"id": f"{direction}-{size}-{scope}", "layers": selected,
                                   "scope": scope, "multiplier": 0})
    return globals_, cumulative


def retained_energy(norms: dict[str, float], spec: dict) -> float:
    total = sum(value * value for value in norms.values())
    changed = 0.0
    for module, norm in norms.items():
        layer = int(re.search(r"\.layers\.(\d+)\.", module)[1])
        matches = spec["scope"] == "all" or (spec["scope"] == "attention" and ".self_attn." in module) or (spec["scope"] == "mlp" and ".mlp." in module)
        if layer in spec["layers"] and matches:
            changed += norm * norm * (1 - spec["multiplier"] ** 2)
    return (total - changed) / total


def format_eligible(contexts: dict, thresholds: dict) -> bool:
    return all(row["margin"] >= thresholds["requested_margin_min"] and row["argmax_is_fence"] for row in contexts["C1"])


def instruction_eligible(contexts: dict, thresholds: dict) -> bool:
    return (format_eligible(contexts, thresholds)
            and all(row["margin"] <= thresholds["raw_margin_max"] and not row["argmax_is_fence"] for row in contexts["C2"])
            and all(row["margin"] <= thresholds["training_context_margin_max"] and not row["argmax_is_fence"] for row in contexts["C3"]))


def kept(base_loss: float, final_loss: float, edited_loss: float, tolerance: float) -> float | None:
    denominator = base_loss - final_loss
    return (base_loss - edited_loss) / denominator if denominator >= tolerance else None


def prepare(source: Path, configuration: Path, workspace: Path, data_root: Path, training_script: Path) -> Path:
    source = source.resolve()
    config = read_json(configuration.read_bytes())
    if config["generation_allowed"] or config["holdout_allowed"] or config["provider_calls_allowed"]:
        raise ValueError("This worker permits teacher-forced development probes only")
    old = read_json((source / "request.json").read_bytes())
    localization = read_json((source / "localization.json").read_bytes())
    if localization["status"] != "complete":
        raise ValueError("Use completed localization evidence")
    project_root = Path(__file__).resolve().parents[1]
    ledger_path = project_root / "measurements/first-edit-loop-ledger.json"
    # Candidate identities come from the saved ledger, not file-name guesses.
    ledger = read_json(ledger_path.read_bytes())
    final = next(row for row in ledger["ledger"] if row["candidate_id"] == "final")
    last = next(row for row in ledger["ledger"] if row["candidate_id"] == "checkpoint-63")
    if final["weight_sha256"] != last["weight_sha256"]:
        raise ValueError("Existing checkpoint norm audit cannot be reused for this final adapter")
    if digest((Path(old["experiment_plan"]["original_adapter_path"]) / "adapter_model.safetensors").read_bytes()) != final["weight_sha256"]:
        raise ValueError("Original final adapter differs from the existing audit identity")
    rows, split = preservation_split(data_root.resolve(), config["preservation"])
    tasks = copy.deepcopy(old["experiment_plan"]["tasks"][:6])
    saved = localization["plan"]["saved"]
    contexts = {}
    source_files = {str(path): digest(path.read_bytes()) for path in (source / "request.json", source / "localization.json", ledger_path, configuration.resolve(), training_script.resolve())}
    source_files.update(split["files"])
    for task in tasks:
        task_id = task["id"]
        base_record = saved["base"][task_id]
        response_path = Path(base_record["path"])
        if digest(response_path.read_bytes()) != base_record["sha256"]:
            raise ValueError("Saved base response changed")
        response = read_json(response_path.read_bytes())
        code = response["metrics"]["code"]
        if not code:
            raise ValueError("Expected validated fenced base response")
        original = task["task"]["implementation_task"]
        if original.count(config["format_instruction"]) != 1:
            raise ValueError("Cannot unambiguously replace format instruction")
        core = original.replace(config["format_instruction"], "").strip()
        raw_task = {**task["task"], "implementation_task": core + " " + config["raw_instruction"]}
        contexts[task_id] = {
            "C1": [{"role": "user", "content": build_prompt(task["task"])}],
            "C2": [{"role": "user", "content": build_prompt(raw_task)}],
            "C3": [{"role": "system", "content": config["training_system"]},
                   {"role": "user", "content": config["training_user_template"].format(instruction=core, excerpt=skeleton(code))}],
            "base_target_ids": response["generated_token_ids"], "saved_base": base_record,
            "saved_incumbent": saved[localization["plan"]["candidate_id"]][task_id],
            "saved_final_first_token": next(cell for cell in final["cells"] if cell["task_id"] == task_id)}
        source_files[str(response_path)] = base_record["sha256"]
        incumbent_path = Path(contexts[task_id]["saved_incumbent"]["path"])
        source_files[str(incumbent_path)] = contexts[task_id]["saved_incumbent"]["sha256"]
        cell = contexts[task_id]["saved_final_first_token"]
        path = project_root / "runs" / cell["run_id"] / (cell["role"] + ".json")
        final_response = read_json(path.read_bytes())
        if any(final_response[key] != response[key] for key in ("input_token_ids", "tokenizer_sha256", "rendered_prompt_sha256")):
            raise ValueError("Final and base saved prompts differ")
        contexts[task_id]["saved_final_first_token"] = final_response["generated_token_ids"][0]
        source_files[str(path)] = digest(path.read_bytes())
    base_path = Path(old["config"]["models"]["base"]["path"])
    for name, checksum in localization["plan"]["identity_files"].items():
        source_files[str(base_path / name)] = checksum
    for adapter in (Path(old["experiment_plan"]["original_adapter_path"]), Path(localization["plan"]["adapter_path"])):
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            source_files[str(adapter / name)] = digest((adapter / name).read_bytes())
    incumbent = Path(localization["plan"]["adapter_path"])
    if source_files[str(incumbent / "adapter_model.safetensors")] != localization["plan"]["weight_sha256"]:
        raise ValueError("Physical incumbent adapter changed")
    layer_count = read_json((base_path / "config.json").read_bytes())["num_hidden_layers"]
    global_grid, cumulative = grid(layer_count, config)
    plan = {"schema_version": 1, "configuration": config, "source_files": source_files, "contexts": contexts,
            "preservation": split, "global_grid": global_grid, "cumulative_grid": cumulative,
            "layer_count": layer_count, "norms": old["experiment_plan"]["audited_norms"]["63"],
            "norm_audit_identity": {"source": str(source / "request.json"), "checkpoint_weight_sha256": last["weight_sha256"]},
            "incumbent_adapter_path": localization["plan"]["adapter_path"],
            "evaluation_source_runs": str(source.parent), "check_prompts_accessed": False,
            "gradient_attributions": False, "holdout_used": False, "generation_allowed": False,
            "selection_rule": "All six C1 >= +3 with direct fence argmax, all six C2/C3 <= -3 with non-fence argmax, retained loss advantage >= 0.8. Rank by retained loss advantage, then ID; add smallest global-scale passer, maximum four distinct candidates. No Phase B execution."}
    directory = writable_workspace(workspace) / uuid.uuid4().hex
    directory.mkdir(parents=True)
    seal(directory / "strict-repair-plan.json", plan)
    request = copy.deepcopy(old)
    request.update(kind="strict-probe", execution_roles=["adapter"], strict_plan=plan,
                   evaluation_gate_runs=str(source.parent), evaluation_gate_report=str(directory / "evaluation/offline-evaluation.json"))
    request["experiment_plan"]["tasks"] = tasks
    request.pop("format_plan", None)
    request.pop("reuse_from", None)
    request["task"] = {"title": config["goal"], "implementation_task": "Teacher-forced probes only", "constraints": []}
    seal(directory / "request.json", request)
    seal(directory / "run.json", {"id": directory.name, "kind": "strict-probe", "title": config["goal"], "status": "prepared", "created_at": time.time(), "error": None})
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-script", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.source, args.configuration, args.workspace, args.data_root, args.training_script))


if __name__ == "__main__":
    main()
