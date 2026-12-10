"""Teacher-forced instruction-sensitivity screening and observational diagnostics.

No generate(), backward(), optimizer, tensor export or provider client is used.
All model changes are reversible LoRA contribution scales.
"""
from __future__ import annotations

import json
import math
import re
import time
from contextlib import nullcontext
from pathlib import Path

from weight_space_lab.identity import digest, read_json
from .core import atomic_json
from .strict_probe import instruction_eligible, kept, retained_energy, seal


def verify_sources(plan: dict) -> None:
    for path, checksum in plan["source_files"].items():
        if digest(Path(path).read_bytes()) != checksum:
            raise ValueError("Frozen probe source changed: " + path)


def protected_inventory(root: Path) -> dict:
    """Catch accidental writes/additions without rehashing every historical checkpoint."""
    files = [root / "config.local.toml"]
    for name in ("runs", "weights", "measurements"):
        files.extend(path for path in (root / name).rglob("*") if path.is_file() or path.is_symlink())
    return {str(path): [path.lstat().st_size, path.lstat().st_mtime_ns] for path in files if path.exists()}


def training_messages(row: dict) -> list[dict]:
    """Match the pinned training script, including messages overrides and noun choice."""
    if "messages" in row:
        return row["messages"]
    metadata = row.get("metadata", {})
    language = metadata.get("language", "text")
    noun = "excerpt" if metadata.get("training_unit", {}).get("kind") == "focused_excerpt" else "code"
    return [{"role": "system", "content": f"Implement the requested privacy-preserving code change. Return only the complete updated {noun}."},
            {"role": "user", "content": f"{row['instruction']}\n\nExisting {language} {noun}:\n```{language}\n{row['input_code']}\n```"},
            {"role": "assistant", "content": row["output_code"]}]


class Probe:
    def __init__(self, request: dict, output: Path, progress_path: Path):
        import torch
        from .edit_experiment_worker import Harness
        from .ablation import AdapterScales
        self.torch = torch
        torch.set_num_threads(2)
        self.request = request
        self.plan = request["strict_plan"]
        self.config = self.plan["configuration"]
        self.thresholds = self.config["thresholds"]
        self.directory = output.parent
        self.output = output
        self.progress_path = progress_path
        verify_sources(self.plan)
        self.harness = Harness(request, self.progress)
        self.model = self.harness.model
        self.tokenizer = self.harness.tokenizer
        self.scales = AdapterScales(self.model)
        self.contexts = {}
        self.target_id = self.tokenizer.encode(self.config["target_token"], add_special_tokens=False)
        self.reference_id = self.tokenizer.encode(self.config["reference_token"], add_special_tokens=False)
        if self.target_id + self.reference_id != self.config["expected_token_ids"]:
            raise ValueError("Pinned target/reference token encodings changed")
        self.target_id, self.reference_id = self.target_id[0], self.reference_id[0]
        self.openings = {text: self.tokenizer.encode(text, add_special_tokens=False) for text in self.config["opening_sequences"]}
        self.task_ids = list(self.plan["contexts"])
        for task_id, contexts in self.plan["contexts"].items():
            self.contexts[task_id] = {}
            for name in ("C1", "C2", "C3"):
                rendered = self.tokenizer.apply_chat_template(contexts[name], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = self.tokenizer.encode(rendered, add_special_tokens=False)
                self.contexts[task_id][name] = ids
                if name == "C1" and (ids != contexts["saved_base"]["input_token_ids"]
                                     or digest(rendered.encode()) != contexts["saved_base"]["rendered_prompt_sha256"]):
                    raise ValueError("Saved C1 rendered prompt/token sequence differs")
        self.preservation = []
        eval_path = next(Path(path) for path in self.plan["preservation"]["files"] if Path(path).name == self.config["preservation"]["evaluation"])
        wanted = self.plan["preservation"]["row_ids"]
        rows = {row["id"]: row for row in (read_json(line) for line in eval_path.read_bytes().splitlines() if line.strip())}
        for row_id in wanted:
            messages = training_messages(rows[row_id])
            prefix = self.tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            full = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
            full_ids = self.tokenizer.encode(full, add_special_tokens=False)
            if (full_ids[:len(prefix_ids)] != prefix_ids or len(full_ids) > self.config["preservation"]["max_sequence_tokens"]
                    or len(full_ids) <= len(prefix_ids)):
                raise ValueError("Training-style tokenization or length gate differs")
            self.preservation.append((row_id, prefix_ids, full_ids[len(prefix_ids):]))
        seal(self.directory / "tokenized-input-identities.json", {
            "contexts": {task: {name: {"tokens": len(ids), "input_ids_sha256": digest(json.dumps(ids).encode())} for name, ids in values.items()}
                         for task, values in self.contexts.items()}, "opening_sequences": self.openings,
            "preservation": [{"id": row_id, "prefix_tokens": len(prefix), "target_tokens": len(target),
                              "input_ids_sha256": digest(json.dumps(prefix + target).encode())} for row_id, prefix, target in self.preservation],
            "enable_thinking": False, "precision": "NF4 base, BF16 compute, FP32 log-softmax and KL, CPU FP32 stored reference distributions",
            "versions": self.harness.versions})
        self.controls = {}
        self.base_distributions = {}
        self.references = {}

    def progress(self, text: str) -> None:
        print(text, flush=True)
        atomic_json(self.progress_path, {"stage": text, "updated_at": time.time(), "generation_performed": False})

    def logits(self, ids: list[int]):
        torch = self.torch
        with torch.inference_mode():
            result = self.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
            logits = result.logits[0, -1].detach().float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite probe logits")
        return logits

    def control(self, name: str, before, after) -> None:
        torch = self.torch
        ok = bool(torch.isfinite(after).all() and torch.allclose(before, after, atol=self.thresholds["control_atol"], rtol=self.thresholds["control_rtol"]))
        self.controls[name] = {"passed": ok, "max_absolute_logit_difference": float((before - after).abs().max())}
        if not ok:
            raise ValueError("Probe control failed: " + name)

    def measure(self, ids: list[int], include_openings: bool) -> dict:
        torch = self.torch
        logits = self.logits(ids)
        logp = torch.log_softmax(logits, -1)
        winner = int(logits.argmax())
        value = {"margin": float(logits[self.target_id] - logits[self.reference_id]),
                 "fence_probability": float(logp[self.target_id].exp()), "bare_def_probability": float(logp[self.reference_id].exp()),
                 "fence_rank": int((logits > logits[self.target_id]).sum()) + 1,
                 "argmax_id": winner, "argmax_text": self.tokenizer.decode([winner]), "argmax_is_fence": winner == self.target_id}
        if include_openings:
            openings = {}
            for text, continuation in self.openings.items():
                terms = []
                consistent = True
                for index, token in enumerate(continuation):
                    current = logits if index == 0 else self.logits(ids + continuation[:index])
                    terms.append(float(torch.log_softmax(current, -1)[token]))
                    consistent = consistent and int(current.argmax()) == token
                openings[text] = {"ids": continuation, "log_probability": sum(terms), "per_token_log_probability": terms,
                                  "all_prefix_argmaxes_match": consistent}
            value["opening_sequence_likelihoods"] = openings
        return value

    def sequence(self, prefix: list[int], target: list[int], *, base_key: str | None = None, cache_base: bool = False) -> dict:
        """Chunk the LM head to bound vocabulary-sized intermediates on a small GPU."""
        torch = self.torch
        nll, kl = 0.0, 0.0
        distributions = []
        with torch.inference_mode():
            # PEFT LoRA modules are already injected into the decoder. This path
            # avoids materializing a 1536 x vocabulary logit tensor at once.
            causal = self.model.get_base_model()
            decoder = causal.model
            ids = torch.tensor([prefix + target[:-1]], device="cuda")
            hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0, -len(target):]
            for start in range(0, len(target), 32):
                values = causal.lm_head(hidden[start:start + 32]).float()
                logp = torch.log_softmax(values, -1)
                labels = torch.tensor(target[start:start + 32], device="cuda")
                nll -= float(logp.gather(1, labels[:, None]).sum())
                if cache_base:
                    distributions.append(logp.detach().cpu())
                elif base_key is not None:
                    reference = self.base_distributions[base_key][start // 32].to("cuda")
                    kl += float((reference.exp() * (reference - logp)).sum())
            del hidden
        if cache_base:
            self.base_distributions[base_key] = distributions
        return {"target_tokens": len(target), "nll_sum": nll, "mean_target_token_nll": nll / len(target),
                "mean_token_log_probability": -nll / len(target),
                "kl_base_to_edited_per_token": kl / len(target) if base_key is not None else None}

    def preservation_loss(self, identifier: str) -> dict:
        path = self.directory / "preservation" / (identifier + ".json")
        if path.exists():
            return read_json(path.read_bytes())
        values = []
        for index, (row_id, prefix, target) in enumerate(self.preservation):
            self.progress(f"Preservation development loss · {identifier} · {index + 1}/{len(self.preservation)}")
            values.append({"row_id": row_id, **self.sequence(prefix, target)})
        value = {"rows": values, "target_tokens": sum(row["target_tokens"] for row in values),
                 "mean_target_token_nll": sum(row["nll_sum"] for row in values) / sum(row["target_tokens"] for row in values),
                 "evidence_status": self.plan["preservation"]["status"], "functional_tests_run": False}
        seal(path, value)
        return value

    def case(self, identifier: str, *, cache_base: bool = False) -> dict:
        path = self.directory / "cases" / (identifier + ".json")
        if path.exists() and not cache_base:
            return read_json(path.read_bytes())
        contexts = {name: [] for name in ("C1", "C2", "C3")}
        proxy = []
        for task_id in self.task_ids:
            self.progress(f"Teacher-forced contexts · {identifier} · {task_id}")
            for name in contexts:
                contexts[name].append({"task_id": task_id, **self.measure(self.contexts[task_id][name], name == "C1")})
            target = self.plan["contexts"][task_id]["base_target_ids"]
            proxy.append({"task_id": task_id, **self.sequence(self.contexts[task_id]["C1"], target, base_key=task_id, cache_base=cache_base)})
        value = {"id": identifier, "contexts": contexts,
                 "summary": {name: {"mean_margin": sum(row["margin"] for row in values) / len(values),
                                     "min_margin": min(row["margin"] for row in values), "max_margin": max(row["margin"] for row in values),
                                     "fence_argmaxes": sum(row["argmax_is_fence"] for row in values)} for name, values in contexts.items()},
                 "instruction_sensitivity": [a["margin"] - b["margin"] for a, b in zip(contexts["C1"], contexts["C2"])],
                 "base_response_proxy": proxy, "instruction_eligible": instruction_eligible(contexts, self.thresholds),
                 "proxy_is_not_functional_test": True, "generation_performed": False}
        seal(path, value)
        return value

    def capture(self, task_id: str, context: str) -> dict:
        """Capture prompt-final vectors only; never retain full attention tensors."""
        from .format_localization import first_tensor
        causal = self.model.get_base_model()
        blocks = causal.model.layers
        values = {"residual": {}, "attention": {}, "mlp": {}}
        handles = []
        def register(module, destination, key):
            def hook(_module, _args, output):
                destination[key] = first_tensor(output)[0, -1].detach().float().cpu()
            handles.append(module.register_forward_hook(hook))
        register(causal.model.embed_tokens, values, "embedding")
        for layer, block in enumerate(blocks):
            register(block, values["residual"], layer)
            register(block.self_attn, values["attention"], layer)
            register(block.mlp, values["mlp"], layer)
        try:
            values["margin"] = self.measure(self.contexts[task_id][context], False)["margin"]
        finally:
            for handle in handles:
                handle.remove()
        return values

    def mechanisms(self) -> dict:
        torch = self.torch
        captures = {}
        for name in ("base", "final", "incumbent"):
            if name == "incumbent":
                self.harness.load(self.plan["incumbent_adapter_path"])
            captures[name] = {}
            with self.model.disable_adapter() if name == "base" else nullcontext():
                for task_id in self.task_ids:
                    self.progress(f"A2 observational capture · {name} · {task_id}")
                    captures[name][task_id] = {context: self.capture(task_id, context) for context in ("C1", "C2")}
        directions = {}
        separation = {}
        for layer in range(self.plan["layer_count"]):
            differences = [captures["base"][task]["C1"]["residual"][layer] - captures["base"][task]["C2"]["residual"][layer] for task in self.task_ids]
            direction = torch.stack(differences).mean(0)
            norm = float(direction.norm())
            if norm < self.thresholds["direction_norm_min"]:
                separation[str(layer)] = {"valid_direction": False, "norm": norm}
                continue
            direction = direction / norm
            directions[str(layer)] = direction.tolist()
            results = {}
            for name, tasks in captures.items():
                rows = []
                for task_id, contexts in tasks.items():
                    a = float(contexts["C1"]["residual"][layer] @ direction)
                    b = float(contexts["C2"]["residual"][layer] @ direction)
                    rows.append({"task_id": task_id, "C1_projection": a, "C2_projection": b, "paired_separation": a - b})
                results[name] = {"rows": rows, "mean_separation": sum(row["paired_separation"] for row in rows) / len(rows)}
            for name in ("final", "incumbent"):
                results[name]["ratio_to_base"] = results[name]["mean_separation"] / results["base"]["mean_separation"]
            separation[str(layer)] = {"valid_direction": True, "norm": norm, "variants": results}
        seal(self.directory / "base-derived-instruction-directions.json", {"basis": "six tuning prompt pairs, base C1-C2 means, unit vectors", "vectors": directions,
             "in_sample": True, "gradient_based": False, "check_accessed": False})
        causal = self.model.get_base_model()
        weight = (causal.lm_head.weight[self.target_id].float() - causal.lm_head.weight[self.reference_id].float()).detach().cpu().double()
        gamma = causal.model.norm.weight.detach().float().cpu().double()
        epsilon = causal.model.norm.variance_epsilon
        attribution = {}
        for name, tasks in captures.items():
            rows = []
            for task_id, contexts in tasks.items():
                captured = contexts["C1"]
                residual = captured["residual"][self.plan["layer_count"] - 1].double()
                factor = gamma / torch.sqrt(residual.square().mean() + epsilon)
                direction = weight * factor
                components = []
                total_vector = captured["embedding"].double().clone()
                embedding_term = float(total_vector @ direction)
                for layer in range(self.plan["layer_count"]):
                    for kind in ("attention", "mlp"):
                        vector = captured[kind][layer].double()
                        total_vector += vector
                        components.append({"layer": layer, "kind": kind, "contribution": float(vector @ direction)})
                residual_rounding = float((residual - total_vector) @ direction)
                norm_readout_rounding = captured["margin"] - float(residual @ direction)
                reconstructed = embedding_term + sum(row["contribution"] for row in components) + residual_rounding + norm_readout_rounding
                error = abs(reconstructed - captured["margin"])
                if error > self.thresholds["attribution_reconstruction_atol"]:
                    raise ValueError("Component attribution does not reconstruct the margin")
                rows.append({"task_id": task_id, "margin": captured["margin"], "embedding": embedding_term,
                             "components": components, "residual_rounding_correction": residual_rounding,
                             "normalization_readout_rounding_correction": norm_readout_rounding, "reconstruction_error": error})
            attribution[name] = rows
        changes = []
        for index in range(2 * self.plan["layer_count"]):
            base = sum(row["components"][index]["contribution"] for row in attribution["base"]) / len(self.task_ids)
            for name in ("final", "incumbent"):
                edited = sum(row["components"][index]["contribution"] for row in attribution[name]) / len(self.task_ids)
                changes.append({"layer": index // 2, "kind": "attention" if index % 2 == 0 else "mlp", "variant": name,
                                "base_mean_contribution": base, "adapted_mean_contribution": edited, "difference": edited - base,
                                "description": "lost support" if base > 0 and edited < base else "added suppression" if edited < 0 and edited < base else "other change"})
        result = {"instruction_separation": separation, "component_attribution": attribution, "component_changes": changes,
                  "normalization": "Actual final-state RMS factor per forward; components never normalized independently. Explicit BF16 residual and readout rounding corrections reconstruct the measured margin.",
                  "limitations": ["Base-derived directions are fitted and measured on the same six tuning pairs; lexical and length changes can contribute.",
                                  "Contributions use different final normalization factors across variants. These are observations, not isolated component causal effects.",
                                  "No clean check diagnostic, gradient attribution or functional preservation proof."]}
        seal(self.directory / "mechanisms.json", result)
        self.harness.load(self.request["experiment_plan"]["original_adapter_path"])
        from .ablation import AdapterScales
        self.scales = AdapterScales(self.model)
        return result

    def run(self) -> dict:
        torch = self.torch
        original = self.request["experiment_plan"]["original_adapter_path"]
        with self.model.disable_adapter():
            base = self.case("base", cache_base=True)
            base_loss = self.preservation_loss("base")
            for task in self.task_ids:
                self.references[("base", task)] = self.logits(self.contexts[task]["C1"])
        final = self.case("final")
        final_loss = self.preservation_loss("final")
        for task in self.task_ids:
            self.references[("final", task)] = self.logits(self.contexts[task]["C1"])
        self.harness.load(self.plan["incumbent_adapter_path"])
        incumbent = self.case("incumbent")
        incumbent_loss = self.preservation_loss("incumbent")
        for task in self.task_ids:
            ids = self.contexts[task]["C1"]
            saved = self.plan["contexts"][task]
            expected_base = read_json(Path(saved["saved_base"]["path"]).read_bytes())["generated_token_ids"][0]
            expected_incumbent = read_json(Path(saved["saved_incumbent"]["path"]).read_bytes())["generated_token_ids"][0]
            if (int(self.references[("base", task)].argmax()) != expected_base
                    or int(self.references[("final", task)].argmax()) != saved["saved_final_first_token"]
                    or int(self.logits(ids).argmax()) != expected_incumbent):
                raise ValueError("Saved first-token anchor replay differs")
        self.controls["saved_anchor_argmaxes"] = {"passed": True}
        self.harness.load(original)
        from .ablation import AdapterScales
        self.scales = AdapterScales(self.model)
        for task in self.task_ids:
            self.control("no-op-" + task, self.references[("final", task)], self.logits(self.contexts[task]["C1"]))
        denominator = base_loss["mean_target_token_nll"] - final_loss["mean_target_token_nll"]
        rows = []
        def screen(spec: dict, force_preservation: bool = False) -> dict:
            self.progress("Screen reversible scale · " + spec["id"])
            with self.scales.scaled(spec["layers"], spec["multiplier"], spec["scope"]):
                if spec["scope"] == "all" and len(spec["layers"]) == self.plan["layer_count"] and spec["multiplier"] in (0, 1):
                    label = "base" if spec["multiplier"] == 0 else "final"
                    for task in self.task_ids:
                        self.control(spec["id"] + "-" + task, self.references[(label, task)], self.logits(self.contexts[task]["C1"]))
                    measured = base if label == "base" else final
                else:
                    measured = self.case(spec["id"])
                loss = self.preservation_loss(spec["id"]) if force_preservation or measured["instruction_eligible"] else None
            self.scales.assert_restored()
            task = self.task_ids[len(rows) % len(self.task_ids)]
            self.control("restore-" + spec["id"], self.references[("final", task)], self.logits(self.contexts[task]["C1"]))
            retained = kept(base_loss["mean_target_token_nll"], final_loss["mean_target_token_nll"], loss["mean_target_token_nll"], self.thresholds["loss_advantage_denominator_min"]) if loss else None
            row = {"id": spec["id"], "intervention": spec, "summary": measured["summary"],
                   "mean_instruction_sensitivity": sum(measured["instruction_sensitivity"]) / len(self.task_ids),
                   "instruction_eligible": measured["instruction_eligible"], "preservation_loss": loss["mean_target_token_nll"] if loss else None,
                   "retained_loss_advantage": retained, "retention_measured": loss is not None,
                   "fraction_of_adapter_retained": retained_energy(self.plan["norms"], spec),
                   "energy_label": "magnitude, not capability retention", "case_record": measured["id"],
                   "eligible": measured["instruction_eligible"] and retained is not None and retained >= self.thresholds["retained_loss_advantage_min"]}
            seal(self.directory / "screen" / (spec["id"] + ".json"), row)
            rows.append(row)
            return row
        for spec in self.plan["global_grid"]:
            screen(spec, True)
        if not any(row["eligible"] for row in rows):
            for spec in self.plan["cumulative_grid"]:
                screen(spec)
        mechanisms = self.mechanisms()
        for task in self.task_ids:
            self.control("final-restoration-" + task, self.references[("final", task)], self.logits(self.contexts[task]["C1"]))
        eligible = sorted((row for row in rows if row["eligible"]), key=lambda row: (-row["retained_loss_advantage"], row["id"]))
        selected = [row["id"] for row in eligible[:3]]
        scalar = [row for row in eligible if row["id"].startswith("global-")]
        if scalar:
            smallest = min(scalar, key=lambda row: row["intervention"]["multiplier"])["id"]
            if smallest not in selected:
                selected.append(smallest)
        verify_sources(self.plan)
        result = {"schema_version": 1, "status": "complete", "phase": "A/A2", "plan_sha256": digest((self.directory / "strict-repair-plan.json").read_bytes()),
                  "anchors": {"base": base["summary"], "final": final["summary"], "incumbent": incumbent["summary"]},
                  "preservation_anchors": {"base": base_loss["mean_target_token_nll"], "final": final_loss["mean_target_token_nll"], "incumbent": incumbent_loss["mean_target_token_nll"]},
                  "preservation_denominator": denominator, "preservation_ratio_valid": denominator >= self.thresholds["loss_advantage_denominator_min"],
                  "preservation_split": self.plan["preservation"], "screen": rows, "declared_phase_B_candidates": selected,
                  "controls": self.controls, "mechanisms_file": "mechanisms.json", "source_hashes_reverified": True,
                  "generation_performed": False, "holdout_used": False, "check_accessed": False,
                  "gradient_attributions": False, "provider_calls": 0, "weight_files_modified": False,
                  "unverified": ["Functional correctness and full fence compliance require approved Phase B generation and isolated scoring.",
                                 "Retained loss advantage is dataset-specific, not proof of privacy or general capability retention.",
                                 "A2 probes are observational and fitted on tuning prompts; mechanism remains a hypothesis."]}
        return result


def generate(request: dict, output: Path, progress_path: Path) -> None:
    """Worker entry point; the historical name dispatches a no-generation probe job."""
    root = Path(__file__).resolve().parents[1]
    before = protected_inventory(root)
    probe = Probe(request, output, progress_path)
    result = probe.run()
    if before != protected_inventory(root):
        raise ValueError("Protected historical evidence changed during probes")
    result["protected_inventory_unchanged"] = True
    seal(output, result)
    probe.progress("Phase A/A2 complete; waiting for approval before generation or weight edits")
