"""Validation and immutable carry-forward for the first Locate comparison."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .core import build_prompt, digest


def inspect_adapter(path: Path, base: dict) -> dict:
    from safetensors import safe_open

    config = json.loads((path / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
        raise ValueError("Locate currently supports causal language-model LoRA adapters")
    if not base.get("model_id") or not base.get("revision"):
        raise ValueError("Locate needs the base model_id and pinned revision in the saved demonstration")
    if config.get("base_model_name_or_path") != base["model_id"] or config.get("revision") != base["revision"]:
        raise ValueError("Adapter base model/revision does not match the saved demonstration")
    index_path = Path(base["path"]) / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        with safe_open(Path(base["path"]) / "model.safetensors", framework="pt") as weights:
            weight_map = {key: "model.safetensors" for key in weights.keys()}
    modules = 0
    with safe_open(path / "adapter_model.safetensors", framework="pt") as weights:
        keys = set(weights.keys())
        for key in sorted(keys):
            if not key.endswith(".lora_A.weight"):
                continue
            partner = key.replace(".lora_A.weight", ".lora_B.weight")
            if partner not in keys:
                raise ValueError(f"Missing LoRA B tensor for {key}")
            base_key = key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
            if base_key not in weight_map:
                raise ValueError(f"Adapter target is absent from base: {base_key}")
            a, b = weights.get_slice(key).get_shape(), weights.get_slice(partner).get_shape()
            with safe_open(Path(base["path"]) / weight_map[base_key], framework="pt") as base_weights:
                shape = base_weights.get_slice(base_key).get_shape()
            if len(a) != 2 or len(b) != 2 or a[0] != b[1] or [b[0], a[1]] != shape:
                raise ValueError(f"Adapter/base tensor shape mismatch for {base_key}")
            modules += 1
    if modules == 0:
        raise ValueError("No supported LoRA A/B tensor pairs found")
    return {"modules": modules, "base_model_id": base["model_id"], "revision": base["revision"],
            "adapter_config_sha256": digest((path / "adapter_config.json").read_bytes())}


def carry_forward(parent: dict, request: dict, adapter_path: str) -> dict:
    if parent.get("kind", "demonstrate") != "demonstrate" or parent["status"] != "complete":
        raise ValueError("Choose a completed demonstration as the source")
    results = parent["results"]
    if set(results) != {"base", "inherited"}:
        raise ValueError("The source demonstration needs both responses")
    a, b = results["base"], results["inherited"]
    if not all(r.get("generation_profile_verified") is True for r in (a, b)):
        raise ValueError("Initial smoke runs cannot be reused. Select a verified demonstration.")
    if a["input_token_ids"] != b["input_token_ids"] or a["rendered_prompt_sha256"] != b["rendered_prompt_sha256"]:
        raise ValueError("The source demonstration did not use matching inputs")
    for key in ("generation_config", "versions", "python", "gpu"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Source runtime profiles differ: {key}")
    config = copy.deepcopy(request["config"])
    config["models"]["adapter"] = {
        **config["models"]["base"], "name": "Base + unmerged adapter", "kind": "lora_adapter",
        "adapter_path": adapter_path,
    }
    return {"schema_version": 1, "kind": "locate", "task": copy.deepcopy(request["task"]),
            "task_version": request["task_version"], "config": config,
            "config_sha256": request["config_sha256"], "parent_run_id": parent["id"],
            "execution_roles": ["adapter"], "reuse_from": {"base": parent["id"], "inherited": parent["id"]},
            "expected_sources": {role: r["source"]["content_sha256"] for role, r in results.items()},
            "expected_input_token_ids": a["input_token_ids"],
            "expected_rendered_prompt_sha256": a["rendered_prompt_sha256"],
            "expected_versions": a["versions"], "expected_python": a["python"], "expected_gpu": a["gpu"],
            "expected_generation_config": a["generation_config"],
            "prompt_text_sha256": digest(build_prompt(request["task"]).encode())}
