"""Execute frozen pack conditions through the existing model loader and GPU owner."""
from __future__ import annotations

import json
import platform
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .core import atomic_json, build_prompt, digest


def generate(request: dict[str, Any], output: Path, progress_path: Path) -> None:
    from weight_space_lab.execution import (cell_path, expected_cells, read_request, score_saved,
                                             source_files, verify_accounting, scoring_contexts)
    from .generation_gate import verify_paired
    job = output.parent
    frozen = read_request(job)
    if frozen != request:
        raise ValueError("Worker request differs from frozen plan")
    verify_paired(job)
    # Independent process deadline also applies if the supervisor disappears.
    import signal
    clock = json.loads((job / "execution-clock.json").read_text())
    remaining = request["budget"]["max_gpu_minutes"] * 60 - clock["used_seconds"] - max(0, time.time() - clock["active_since"])
    if remaining <= 0:
        raise ValueError("Cumulative GPU-job runtime budget exhausted")
    signal.setitimer(signal.ITIMER_REAL, remaining)
    base = Path(request["config"]["models"]["base"]["path"])
    adapter = Path(request["experiment_plan"]["original_adapter_path"])
    def verify_sources() -> None:
        if source_files(base) != request["source_files"]["base"] or source_files(adapter, adapter=True) != request["source_files"]["v1"]:
            raise ValueError("Pinned base or adapter changed")
    verify_sources()
    contexts = scoring_contexts(request)
    pending = [(condition, case, variant) for condition, case, variant in expected_cells(request)
               if not (cell_path(job, condition, case["id"]) / "response.json").exists()]
    if not pending:
        atomic_json(output, {"status": "complete", **verify_accounting(job)})
        return
    def progress(message: str) -> None:
        atomic_json(progress_path, {"role": "adapter", "message": message})
    # No GPU or model import occurs until the offline gate and sources pass.
    from .edit_experiment_worker import Harness
    from transformers import set_seed
    harness = Harness(request, progress)
    attempts_path = job / "generation-attempts.json"
    attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
    for previous in attempts:
        if previous["status"] == "reserved":
            previous.update(status="interrupted_unknown", accounted_as_attempt=True)
    atomic_json(attempts_path, attempts)
    try:
        for condition, case, variant in pending:
            if (job / "cancel.requested").exists():
                break
            verify_accounting(job)
            if len(attempts) >= request["budget"]["max_generation_attempts"]:
                raise ValueError("Generation attempt budget exhausted; interrupted attempts remain charged")
            task = case["variants"][variant]
            rendered, cpu_inputs = harness.inputs[case["id"] + "--" + variant]
            cell = cell_path(job, condition, case["id"])
            cell.mkdir(parents=True, exist_ok=True)
            attempt = {"condition": condition, "case_id": case["id"], "status": "reserved", "started_at": time.time()}
            attempts.append(attempt)
            atomic_json(attempts_path, attempts)
            progress(f"Generating {condition} · {case['id']} · attempt {len(attempts)}")
            inputs = cpu_inputs.to("cuda")
            set_seed(harness.config["generation"].get("seed", 42))
            started = time.monotonic()
            context = harness.model.disable_adapter() if condition.startswith("base-") else nullcontext()
            with context, harness.torch.inference_mode():
                generated = harness.model.generate(**inputs, **harness.options)
            harness.torch.cuda.synchronize()
            tokens = generated[0, len(inputs["input_ids"][0]):].tolist()
            row = {"request_sha256": digest((job / "request.json").read_bytes()), "condition": condition,
                   "case_id": case["id"], "prompt_sha256": digest(build_prompt(task).encode()),
                   "rendered_prompt": rendered, "rendered_prompt_sha256": digest(rendered.encode()),
                   "input_token_ids": inputs["input_ids"][0].tolist(), "generated_token_ids": tokens,
                   "raw_response": harness.tokenizer.decode(tokens, skip_special_tokens=True),
                   "generation_profile_verified": True, "generation_config": harness.options["generation_config"].to_dict(),
                   "use_model_defaults": False, "generation_seconds": time.monotonic() - started,
                   "termination": "eos" if tokens and tokens[-1] == harness.tokenizer.eos_token_id else "output_limit",
                   "source_files": request["source_files"], "versions": harness.versions,
                   "python": platform.python_version(), "gpu": harness.torch.cuda.get_device_name(0),
                   "tokenizer_sha256": request["source_files"]["base"]["tokenizer.json"]}
            atomic_json(cell / "response.json", row)
            attempt.update(status="saved", finished_at=time.time(), response_sha256=digest((cell / "response.json").read_bytes()))
            atomic_json(attempts_path, attempts)
            # One answer, two independent oracle scores. Failure blocks the next generation.
            score_saved(job, contexts=contexts)
            atomic_json(output, {"status": "running", **verify_accounting(job)})
        verify_sources()
        completed = verify_accounting(job)
        atomic_json(output, {"status": "complete" if completed["accounted_answers"] == request["counts"]["planned_answers"] else "partial", **completed})
    finally:
        del harness
