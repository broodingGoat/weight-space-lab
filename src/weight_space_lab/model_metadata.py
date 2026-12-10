"""Metadata-only model binding for intake; this is not runtime certification."""
from __future__ import annotations

import math
from pathlib import Path

from .identity import digest, read_json

FAMILIES = {"qwen2": "Qwen", "qwen3": "Qwen", "llama": "Llama", "mistral": "Mistral"}


def metadata_bindings(base: Path, adapter: Path) -> dict:
    """Read two explicit JSON files, never weights, model code or dataset content."""
    base, adapter = base.expanduser().resolve(), adapter.expanduser().resolve()
    records = {}
    hashes = {}
    for name, path in (("base", base / "config.json"), ("adapter", adapter / "adapter_config.json")):
        if path.stat().st_size > 1_000_000:
            raise ValueError("Model configuration exceeds the metadata bound")
        body = path.read_bytes()
        records[name] = read_json(body)
        hashes[name] = digest(body)
    model, lora = records["base"], records["adapter"]
    model_type = model.get("model_type")
    if model_type not in FAMILIES:
        raise ValueError("Intake currently recognizes dense qwen2/qwen3, llama and mistral metadata profiles")
    if any(model.get(name) for name in ("num_local_experts", "num_experts", "vision_config")):
        raise ValueError("MoE and multimodal configurations are outside this intake profile")
    if (lora.get("peft_type") != "LORA" or lora.get("task_type", "CAUSAL_LM") != "CAUSAL_LM"
            or lora.get("bias", "none") != "none" or lora.get("fan_in_fan_out", False)
            or any(lora.get(name) for name in ("use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias"))):
        raise ValueError("Intake requires ordinary causal-LM LoRA without additional modules or biases")
    if (type(lora.get("r")) is not int or lora["r"] <= 0 or type(lora.get("lora_alpha")) not in (int, float)
            or not math.isfinite(lora["lora_alpha"]) or lora["lora_alpha"] <= 0):
        raise ValueError("LoRA metadata needs positive rank and scaling")
    return {"base_path": str(base), "adapter_path": str(adapter), "family": FAMILIES[model_type], "model_type": model_type,
            "base_config_sha256": hashes["base"], "adapter_config_sha256": hashes["adapter"],
            "adapter_declared_base": lora.get("base_model_name_or_path"), "adapter_declared_revision": lora.get("revision"),
            "weights_verified": False, "runtime_certified": False,
            "scope": "Metadata profiles only. Tensor/base compatibility, weight hashes and multi-family model execution remain unverified."}
