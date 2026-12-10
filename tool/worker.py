"""Short-lived GPU worker. Model outputs are never executed."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

from .core import atomic_json, build_prompt, digest, inspect_model, response_metrics


def generation_options(config: dict, tokenizer) -> dict:
    from transformers import GenerationConfig

    eos = tokenizer.eos_token_id
    generation = GenerationConfig(
        max_new_tokens=config["generation"]["max_new_tokens"], do_sample=False,
        repetition_penalty=config["generation"].get("repetition_penalty", 1.0),
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos,
        use_cache=True,
    )
    # False equals the global default; newer Transformers otherwise replaces it
    # with a model's saved do_sample=True. Prevent that fallback explicitly.
    return {"generation_config": generation, "use_model_defaults": False, "do_sample": False}


def check(config: dict) -> dict:
    import torch

    models = {role: inspect_model(Path(model["path"])) for role, model in config["models"].items()}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process. Launch the server from a GPU-enabled terminal using the project Python environment.")
    value = torch.ones(1, device="cuda") * 2
    assert value.item() == 2
    free, total = torch.cuda.mem_get_info()
    return {"ok": True, "models": models, "gpu": torch.cuda.get_device_name(0),
            "free_vram_bytes": free, "total_vram_bytes": total, "torch": torch.__version__,
            "cuda": torch.version.cuda, "bf16_supported": torch.cuda.is_bf16_supported()}


def fingerprint(path: Path, progress, adapter=False) -> dict:
    if not adapter:
        inspect_model(path)
    names = sorted(p.name for p in path.iterdir() if p.is_file() and (
        p.suffix in (".json", ".safetensors", ".jinja") or p.name == "merges.txt"
    ))
    hashes = {}
    for i, name in enumerate(names):
        progress(f"Hashing source files ({i + 1}/{len(names)}): {name}")
        h = hashlib.sha256()
        with (path / name).open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(block)
        hashes[name] = h.hexdigest()
    return {"files": hashes, "content_sha256": digest(json.dumps(hashes, sort_keys=True).encode())}


def generate(request: dict, role: str, output: Path, progress_path: Path) -> None:
    # Explicit local paths and offline mode prevent accidental downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    def progress(message):
        atomic_json(progress_path, {"role": role, "message": message})
        print(f"[{role}] {message}", flush=True)

    config = request["config"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not accessible to this worker; start the server in a GPU-enabled terminal")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected bfloat16 compute profile is unsupported on this GPU")
    set_seed(config["generation"].get("seed", 42))
    path = Path(config["models"][role]["path"])
    provenance = fingerprint(path, progress)
    adapter_source = None
    if role == "adapter":
        from .locate import inspect_adapter
        adapter_path = Path(config["models"][role]["adapter_path"])
        inspect_adapter(adapter_path, config["models"]["base"])
        if provenance["content_sha256"] != request["expected_sources"]["base"]:
            raise ValueError("Base source files changed; create a fresh demonstration")
        inherited_source = fingerprint(Path(config["models"]["inherited"]["path"]), progress)
        if inherited_source["content_sha256"] != request["expected_sources"]["inherited"]:
            raise ValueError("Inherited source files changed; create a fresh demonstration")
        adapter_source = fingerprint(adapter_path, progress, adapter=True)
        if request.get("kind") in ("ablation", "trace"):
            if (adapter_source["content_sha256"] != request["expected_adapter_content_sha256"]
                    or importlib.metadata.version("peft") != request["expected_peft_version"]):
                raise ValueError("Adapter source/runtime changed; repeat the unmerged-adapter investigation")
    progress("Loading shared base tokenizer")
    tokenizer_path = config["models"]["base"]["path"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)
    prompt = build_prompt(request["task"])
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    if role == "adapter":
        versions = {name: importlib.metadata.version(name) for name in request["expected_versions"]}
        if (versions != request["expected_versions"] or platform.python_version() != request["expected_python"]
                or torch.cuda.get_device_name(0) != request["expected_gpu"]):
            raise ValueError("Runtime differs from the saved demonstration; create a fresh demonstration")
        if (inputs["input_ids"][0].tolist() != request["expected_input_token_ids"]
                or digest(rendered.encode()) != request["expected_rendered_prompt_sha256"]):
            raise ValueError("Input tokenization changed; create a fresh demonstration")
    progress("Loading model in NF4; the other model is not resident")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    ).eval()
    if role == "adapter":
        from peft import PeftModel
        progress("Loading unmerged LoRA adapter")
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False,
                                          local_files_only=True).eval()
    load_seconds = time.monotonic() - start
    if inputs["input_ids"].shape[-1] + config["generation"]["max_new_tokens"] > model.config.max_position_embeddings:
        raise ValueError("Task plus output budget exceeds model context length")
    inputs = inputs.to("cuda")
    progress("Preparing activation comparison" if request.get("kind") == "trace" else "Generating response")
    # One canonical generation profile avoids model-specific generation defaults.
    eos = tokenizer.eos_token_id
    options = generation_options(config, tokenizer)
    if role == "adapter" and options["generation_config"].to_dict() != request["expected_generation_config"]:
        raise ValueError("Generation profile changed; create a fresh demonstration")
    def evaluate():
        set_seed(config["generation"].get("seed", 42))
        started = time.monotonic()
        with torch.inference_mode():
            ids = model.generate(**inputs, **options)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        token_ids = ids[0, inputs["input_ids"].shape[-1]:].tolist()
        response_text = tokenizer.decode(token_ids, skip_special_tokens=True)
        return {"raw_response": response_text, "generated_token_ids": token_ids,
                "generation_seconds": round(elapsed, 3), "output_tokens": len(token_ids),
                "termination": "eos" if token_ids and token_ids[-1] == eos else "output_limit",
                "metrics": response_metrics(response_text, token_ids)}

    if request.get("kind") == "trace":
        from .activation import run_trace
        trace_ids = request["trace_plan"]["input_token_ids"]
        if len(trace_ids) > model.config.max_position_embeddings:
            raise ValueError("Trace prefix exceeds context length")
        trace_inputs = {"input_ids": torch.tensor([trace_ids], dtype=torch.long, device="cuda"),
                        "attention_mask": torch.ones((1, len(trace_ids)), dtype=torch.long, device="cuda")}
        report = run_trace(model, tokenizer, trace_inputs, request, progress, output.parent / "trace.json")
        report["runtime"] = {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "peft", "bitsandbytes", "nnsight")}
        report["gpu"] = torch.cuda.get_device_name(0)
        report["tokenizer_sha256"] = digest((Path(tokenizer_path) / "tokenizer.json").read_bytes())
        atomic_json(output.parent / "trace.json", report)
        progress("Activation comparison saved")
        return

    if request.get("kind") == "ablation":
        from .ablation import run_sweep
        sweep = run_sweep(model, request, evaluate, progress, output.parent / "ablation.json")
        response = sweep["cases"][0]
    else:
        response = evaluate()
    new_ids, text, seconds = response["generated_token_ids"], response["raw_response"], response["generation_seconds"]
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "transformers", "accelerate", "bitsandbytes", "safetensors"
    )}
    own_tokenizer = path / "tokenizer.json"
    base_tokenizer_hash = digest((Path(tokenizer_path) / "tokenizer.json").read_bytes())
    result = {
        "role": role, "model_name": config["models"][role]["name"],
        "source": provenance, "raw_response": text, "generated_token_ids": new_ids,
        "rendered_prompt": rendered, "rendered_prompt_sha256": digest(rendered.encode()),
        "input_token_ids": inputs["input_ids"][0].tolist(),
        "generation_profile_verified": True,
        "generation_config": options["generation_config"].to_dict(),
        "use_model_defaults": False,
        "tokenizer_source": "base", "tokenizer_sha256": base_tokenizer_hash,
        "own_tokenizer_matches_base": digest(own_tokenizer.read_bytes()) == base_tokenizer_hash,
        "input_tokens": int(inputs["input_ids"].shape[-1]), "output_tokens": len(new_ids),
        "termination": "eos" if new_ids and new_ids[-1] == eos else "output_limit",
        "load_seconds": round(load_seconds, 3), "generation_seconds": round(seconds, 3),
        "tokens_per_second": round(len(new_ids) / seconds, 2) if seconds else None,
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(0), "versions": versions, "python": platform.python_version(),
        "metrics": response_metrics(text, new_ids),
    }
    if role == "adapter":
        result["adapter_source"] = adapter_source
        result["peft_version"] = importlib.metadata.version("peft")
        result["reuse_verified"] = True
        result["source"]["base_content_sha256"] = provenance["content_sha256"]
        result["source"]["content_sha256"] = digest(json.dumps({
            "base": provenance["content_sha256"], "adapter": adapter_source["content_sha256"]
        }, sort_keys=True).encode())
    atomic_json(output, result)
    progress("Response saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--role", choices=("base", "inherited", "adapter"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if args.check:
        print(json.dumps(check(request["config"])))
    else:
        if not all((args.role, args.output, args.progress)):
            parser.error("generation requires --role, --output, and --progress")
        if request.get("kind") == "paired-conditions":
            from .paired_worker import generate as generate_paired
            generate_paired(request, args.output.parent / "paired-results.json", args.progress)
        elif request.get("kind") == "persistent-edit-experiment":
            if request['experiment_plan'].get('trial'):
                from .programmed_trial import generate as generate_experiment
            else:
                from .edit_experiment_worker import generate as generate_experiment
            generate_experiment(request, args.output.parent / "experiment.json", args.progress)
        elif request.get('kind') == 'format-localization':
            from .format_localization import generate as generate_localization
            generate_localization(request, args.output.parent / 'localization.json', args.progress)
        elif request.get('kind') == 'strict-probe':
            from .strict_probe_worker import generate as run_probe
            run_probe(request, args.output.parent / 'strict-repair-probes.json', args.progress)
        elif request.get('kind') == 'candidate-trace':
            from .candidate_trace import generate as generate_candidate_trace
            generate_candidate_trace(request, args.output.parent / 'trace.json', args.progress)
        else:
            generate(request, args.role, args.output, args.progress)


if __name__ == "__main__":
    main()
