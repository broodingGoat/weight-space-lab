"""Reversible interventions on LoRA contribution scales, not base layers."""
from __future__ import annotations

import copy
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path

from .core import atomic_json, build_prompt


def grouped_layers(layer_count: int, group_size: int) -> list[dict]:
    if type(group_size) is not int or not 1 <= group_size <= layer_count:
        raise ValueError(f"Group size must be an integer between 1 and {layer_count}")
    if math.ceil(layer_count / group_size) > 12:
        raise ValueError("Choose larger groups: this screen is limited to 12 groups per experiment")
    return [{"id": f"without_{start}_{min(start + group_size, layer_count) - 1}",
             "label": f"Adapter off in layers {start}–{min(start + group_size, layer_count) - 1}",
             "disabled_layers": list(range(start, min(start + group_size, layer_count)))}
            for start in range(0, layer_count, group_size)]


def intervention_plan(layer_count, specification):
    """Normalize a bounded, JSON-serializable adapter intervention specification."""
    if not isinstance(specification, dict):
        raise ValueError("Intervention configuration must be an object")
    allowed = {"layers", "modules", "operation", "values", "grouping", "group_size", "projections"}
    if set(specification) - allowed:
        raise ValueError("Unknown intervention configuration fields")
    layers = specification.get("layers", list(range(layer_count)))
    if (not isinstance(layers, list) or not layers or
            any(type(n) is not int or not 0 <= n < layer_count for n in layers) or
            len(layers) != len(set(layers))):
        raise ValueError("Layers must be unique, zero-based indices within the model")
    layers = sorted(layers)
    modules = specification.get("modules", "all")
    if modules not in ("all", "attention", "mlp"):
        raise ValueError("Modules must be all, attention, or mlp")
    projections = specification.get("projections")
    if projections is not None:
        from .edit_loop import validate_selector
        validate_selector(layers, projections)
    operation = specification.get("operation", "scale")
    if operation not in ("scale", "disable"):
        raise ValueError("Operation must be scale or disable")
    values = [0.0] if operation == "disable" else specification.get("values", [0.0])
    if (not isinstance(values, list) or not values or len(values) > 8 or
            any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values) or
            len(values) != len(set(values))):
        raise ValueError("Use unique finite contribution multipliers between 0 and 1 (at most 8)")
    grouping = specification.get("grouping", "grouped")
    size = specification.get("group_size", min(6, layer_count))
    if grouping not in ("individual", "grouped", "together"):
        raise ValueError("Grouping must be individual, grouped, or together")
    if type(size) is not int or not 1 <= size <= layer_count:
        raise ValueError("Invalid group size")
    size = 1 if grouping == "individual" else len(layers) if grouping == "together" else size
    chunks = [layers[i:i + size] for i in range(0, len(layers), size)]
    # Gaps remain separate when selecting contiguous groups.
    if grouping == "grouped":
        chunks = []
        for layer in layers:
            if not chunks or len(chunks[-1]) == size or layer != chunks[-1][-1] + 1:
                chunks.append([])
            chunks[-1].append(layer)
    if len(chunks) * len(values) > 48:
        raise ValueError("Limit experiments to 48 intervention cases; narrow the selection")
    spec = {"layers": layers, "modules": modules, "operation": operation,
            "values": values, "grouping": grouping, "group_size": specification.get("group_size", min(6, layer_count))}
    groups = [{"id": f"intervention_{i}_{j}",
               "label": f"Layers {','.join(map(str, chunk))} · {modules} adapter × {value:g}",
               "target_layers": chunk, "modules": modules, "multiplier": value,
               "disabled_layers": chunk if value == 0 else []}
              for i, chunk in enumerate(chunks) for j, value in enumerate(values)]
    if projections is not None:
        spec["projections"] = projections
        for group in groups:
            group["projections"] = projections
            group["label"] += " · " + ",".join(projections)
    return {"layer_count": layer_count, "specification": spec, "groups": groups}


def carry_ablation(parent: dict, source_request: dict, group_size: int | dict) -> dict:
    if parent.get("kind") != "locate" or parent["status"] != "complete":
        raise ValueError("Start from a completed unmerged-adapter investigation")
    result = parent["results"].get("adapter", {})
    if not result.get("reuse_verified") or not result.get("generation_profile_verified"):
        raise ValueError("The source needs a verified full-adapter result")
    request = copy.deepcopy(source_request)
    config = request["config"]
    adapter_config = json.loads((Path(config["models"]["adapter"]["adapter_path"]) / "adapter_config.json").read_text())
    if (adapter_config.get("use_dora") or adapter_config.get("modules_to_save")
            or adapter_config.get("bias", "none") != "none"):
        raise ValueError("Grouped disabling supports ordinary LoRA with no additional trained biases/modules")
    architecture = json.loads((Path(config["models"]["base"]["path"]) / "config.json").read_text())
    count = architecture["num_hidden_layers"]
    request.update({"kind": "ablation", "parent_run_id": parent["id"], "execution_roles": ["adapter"],
                    "ablation_plan": intervention_plan(count, group_size) if isinstance(group_size, dict) else {"layer_count": count, "group_size": group_size, "groups": grouped_layers(count, group_size)},
                    "expected_full_adapter_token_ids": result["generated_token_ids"],
                    "expected_base_token_ids": parent["results"]["base"]["generated_token_ids"],
                    "expected_adapter_content_sha256": result["adapter_source"]["content_sha256"],
                    "expected_peft_version": result["peft_version"]})
    request["reuse_from"]["adapter"] = parent["id"]
    return request


class AdapterScales:
    def __init__(self, model):
        from peft.tuners.lora.layer import LoraLayer

        self.modules = []
        for name, module in model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if not match or module.merged:
                raise ValueError("Ablation requires unmerged LoRA modules in numbered decoder layers")
            active = {key: module.scaling[key] for key in module.active_adapters if key in module.scaling}
            if active:
                self.modules.append((name, int(match.group(1)), module, active))
        if not self.modules:
            raise ValueError("No active LoRA contributions found")
        self.layers = sorted({layer for _, layer, _, _ in self.modules})

    def assert_restored(self):
        if any(module.scaling[key] != value for _, _, module, scales in self.modules for key, value in scales.items()):
            raise RuntimeError("An adapter scale was not restored")

    def disabled(self, layers):
        return self.scaled(layers, 0.0)

    @contextmanager
    def scaled(self, layers, multiplier, modules="all", projections=None):
        if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or not 0 <= multiplier <= 1:
            raise ValueError("Invalid contribution multiplier")
        if modules not in ("all", "attention", "mlp"):
            raise ValueError("Invalid module selection")
        if projections is not None:
            from .edit_loop import validate_selector
            validate_selector(list(layers), projections)
        self.assert_restored()
        selected = set(layers)
        if not selected.issubset(self.layers):
            raise ValueError("Selected layers have no inspected active LoRA modules")
        changed = []
        try:
            for name, layer, module, scales in self.modules:
                if layer in selected and (modules == "all" or
                        (modules == "attention" and ".self_attn." in name) or
                        (modules == "mlp" and ".mlp." in name)) and (projections is None or name.rsplit(".", 1)[-1] in projections):
                    for key, original in scales.items():
                        module.scaling[key] = original * multiplier
                    changed.append(name)
            if selected and not changed:
                raise ValueError("No active adapter modules match the selection")
            yield changed
        finally:
            for _, _, module, scales in self.modules:
                module.scaling.update(scales)
            self.assert_restored()


def run_sweep(model, request, evaluate, progress, output_path):
    plan = request["ablation_plan"]
    scales = AdapterScales(model)
    if scales.layers != list(range(plan["layer_count"])):
        raise ValueError("Adapter layer coverage differs from the preview")
    report = {"schema_version": 1, "plan": plan, "cases": [], "controls": {},
              "status": "running", "base_layers_bypassed": False, "weight_files_modified": False,
              "intervention": "Temporarily multiply selected active LoRA contribution scales; preserve base layers",
              "original_scales": {name: values for name, _, _, values in scales.modules}}
    cases = [{"id": "full", "label": "Full adapter replay", "disabled_layers": []},
             {"id": "all_off", "label": "All adapter updates off", "disabled_layers": scales.layers},
             *plan["groups"], {"id": "restored", "label": "Full adapter restored", "disabled_layers": []}]
    baseline = None
    try:
        for index, case in enumerate(cases):
            progress(f"Generating case {index + 1}/{len(cases)}: {case['label']}")
            with scales.scaled(case.get("target_layers", case["disabled_layers"]), case.get("multiplier", 0.0), case.get("modules", "all"), case.get("projections")) as modules:
                response = evaluate()
            response.update(case)
            response["affected_modules"] = modules
            response["disabled_modules"] = modules if case.get("multiplier", 0.0) == 0 else []
            response["echoes_prompt"] = response["raw_response"].strip() == build_prompt(request["task"]).strip()
            report["cases"].append(response)
            if case["id"] == "full":
                baseline = response
                report["controls"]["full_replay_matches_saved"] = response["generated_token_ids"] == request["expected_full_adapter_token_ids"]
            elif case["id"] == "all_off":
                report["controls"]["all_off_matches_base"] = response["generated_token_ids"] == request["expected_base_token_ids"]
            elif case["id"] == "restored":
                report["controls"]["restored_matches_full"] = response["generated_token_ids"] == baseline["generated_token_ids"]
            atomic_json(output_path, report)
            if False in report["controls"].values():
                raise ValueError("An ablation control did not reproduce. Inspect the saved cases before interpreting groups.")
        report["status"] = "complete"
        report["scales_restored"] = True
    except Exception as exc:
        report["status"], report["error"] = "failed", str(exc)
        raise
    finally:
        atomic_json(output_path, report)
    return report


def investigation_summary(row: dict) -> dict:
    if row.get("kind") == "ablation":
        sweep = row.get("ablation", {})
        groups = [case for case in sweep.get("cases", []) if case["id"] not in ("full", "all_off", "restored")]
        python = [case["label"] for case in groups if case["metrics"]["format"] == "one_python_block"]
        full = next((case for case in sweep.get("cases", []) if case["id"] == "full"), {})
        changed = sum(case["generated_token_ids"] != full.get("generated_token_ids") for case in groups)
        echoes = sum(case.get("echoes_prompt", False) for case in groups)
        valid = sweep.get("status") == "complete" and len(sweep.get("controls", {})) == 3 and all(sweep["controls"].values())
        return {"question": "Does changing selected adapter contributions change the response?",
                "experiment": "Apply the saved layer, module, and strength configuration; keep every base layer and the same input active.",
                "observation": f"{len(groups)} group interventions recorded; {changed} changed token output, {echoes} echoed the task, and {len(python)} returned a fenced Python block.",
                "conclusion": ("Some groups returned a fenced Python block; inspect and validate those candidates." if python else
                               "Some groups changed the response, but none returned a fenced Python block." if changed else
                               "Every tested group reproduced the full-adapter response; this coarse test did not isolate a sensitive group.") if valid else "Controls or cases are incomplete; no group conclusion yet.",
                "limits": "One task and coarse groups. Inspect raw outputs: code without the required fence counts as a format mismatch. Returning Python does not prove correctness; interacting groups may hide effects."}
    results = row.get("results", {})
    adapter = results.get("adapter")
    echo = adapter and adapter["raw_response"].strip() == build_prompt(row["task"]).strip()
    verified = row.get("status") == "complete" and adapter and adapter.get("reuse_verified")
    return {"question": "Did merging introduce the observed failure?",
            "experiment": "Apply the original adapter without merging, using the saved task and decoding settings.",
            "observation": "The unmerged adapter echoed the task instead of implementing it." if verified and echo else "Inspect the unmerged-adapter response alongside the saved controls.",
            "conclusion": "Merging is not required for this symptom on this prompt." if verified and echo else "This comparison has not established a cause.",
            "limits": "It does not identify a faulty layer or training error. Quantized merged and unmerged models can differ."}
