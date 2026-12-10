#!/usr/bin/env python3
"""Inspect LoRA checkpoints without loading or modifying the base model."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


def delta_norm(a, b, scale: float) -> float:
    # ||BA||_F^2 = tr((B^T B)(AA^T)); avoid constructing full model matrices.
    import torch

    a, b = a.double(), b.double()
    squared = torch.sum((b.T @ b) * (a @ a.T).T).item()
    return abs(scale) * math.sqrt(max(0.0, squared))


def audit(path: Path) -> dict:
    import torch
    from safetensors import safe_open

    config = json.loads((path / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or any(
        config.get(key) for key in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern")
    ):
        raise ValueError("This audit supports ordinary LoRA with uniform rank and alpha only")
    scale = config["lora_alpha"] / config["r"]
    rows = []
    bad = []
    count = 0
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        for key in sorted(keys):
            tensor = weights.get_tensor(key)
            count += tensor.numel()
            if not torch.isfinite(tensor).all().item():
                bad.append(key)
            if not key.endswith(".lora_A.weight"):
                continue
            partner = key.replace(".lora_A.weight", ".lora_B.weight")
            b = weights.get_tensor(partner)
            finite = torch.isfinite(tensor).all().item() and torch.isfinite(b).all().item()
            layer = re.search(r"\.layers\.(\d+)\.", key)
            rows.append({
                "module": key.removesuffix(".lora_A.weight"),
                "layer": int(layer.group(1)) if layer else None,
                "a_shape": list(tensor.shape),
                "b_shape": list(b.shape),
                "delta_frobenius_norm": delta_norm(tensor, b, scale) if finite else None,
            })
    return {
        "checkpoint": str(path),
        "base_model": config["base_model_name_or_path"],
        "revision": config.get("revision"),
        "adapter_parameters": count,
        "nonfinite_tensors": bad,
        "scale": scale,
        "modules": rows,
        "interpretation": "Update norms measure magnitude, not causal importance or correctness.",
    }


def main() -> None:
    import torch

    # These are small rank-16 products; many BLAS threads add substantial overhead.
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reports = [audit(path) for path in args.checkpoints]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    for report in reports:
        print(f"{report['checkpoint']}: {len(report['modules'])} modules; "
              f"{len(report['nonfinite_tensors'])} tensors with NaN/Inf")


if __name__ == "__main__":
    main()
