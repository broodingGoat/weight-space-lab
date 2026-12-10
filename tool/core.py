from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import tempfile
import tomllib
from pathlib import Path


class ConflictError(ValueError):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            name = f.name
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def validate_task(task: dict) -> dict:
    if not isinstance(task, dict) or set(task) != {"title", "implementation_task", "constraints"}:
        raise ValueError("Task must contain title, implementation_task, and constraints only")
    for key in ("title", "implementation_task"):
        if not isinstance(task[key], str) or not task[key].strip():
            raise ValueError(f"{key} must be nonempty text")
    if not isinstance(task["constraints"], list) or not all(
        isinstance(c, str) and c.strip() for c in task["constraints"]
    ):
        raise ValueError("constraints must be a list of nonempty strings")
    if len(json.dumps(task)) > 50_000:
        raise ValueError("Task exceeds 50,000 characters")
    return task


def read_task(path: Path) -> dict:
    raw = path.read_bytes()
    return {"task": validate_task(json.loads(raw)), "version": digest(raw)}


def save_task(path: Path, task: dict, expected_version: str) -> dict:
    validate_task(task)
    if read_task(path)["version"] != expected_version:
        raise ConflictError("The task file changed on disk. Reload it before saving.")
    atomic_json(path, task)
    return read_task(path)


def build_prompt(task: dict) -> str:
    validate_task(task)
    constraints = "\n".join(f"- {item}" for item in task["constraints"])
    return f"Implementation task:\n{task['implementation_task']}\n\nConstraints:\n{constraints}".strip()


def load_config(path: Path) -> dict:
    config = tomllib.loads(path.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported configuration version")
    for role in ("base", "inherited"):
        model = config["models"][role]
        if model.get("backend") != "transformers" or model.get("kind") != "full_model":
            raise ValueError("This version supports local Transformers full models; Ollama is planned")
        model["path"] = str(resolve_path(path, model["path"]))
    if config.get("locate", {}).get("adapter_path"):
        config["locate"]["adapter_path"] = str(resolve_path(path, config["locate"]["adapter_path"]))
    execution = config["execution"]
    if execution.get("device") != "cuda" or execution.get("quantization") != "nf4":
        raise ValueError("This version uses CUDA with NF4 loading")
    if execution.get("load_mode") != "sequential" or execution.get("local_files_only") is not True:
        raise ValueError("Use sequential loading and local_files_only=true")
    if execution.get("compute_dtype") != "bfloat16":
        raise ValueError("This version uses bfloat16 compute")
    gen = config["generation"]
    if gen.get("do_sample") is not False or gen.get("enable_thinking") is not False:
        raise ValueError("The demonstrate profile uses greedy generation with thinking disabled")
    if not isinstance(gen.get("max_new_tokens"), int) or not 1 <= gen["max_new_tokens"] <= 4096:
        raise ValueError("max_new_tokens must be between 1 and 4096")
    return config


def resolve_path(config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (config_path.parent / path).resolve() if not path.is_absolute() else path.resolve()


def inspect_model(path: Path) -> dict:
    if not path.is_dir():
        raise ValueError(f"Model directory does not exist: {path}")
    required = ("config.json", "tokenizer_config.json", "tokenizer.json")
    for name in required:
        if not (path / name).is_file():
            raise ValueError(f"Missing {name} in {path}")
    index = path / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    for name in shards:
        # Reject path traversal while allowing Hugging Face cache symlinks.
        if Path(name).name != name or not (path / name).is_file():
            raise ValueError(f"Missing or invalid weight shard: {name}")
    return {"shards": len(shards), "weight_bytes": sum((path / n).stat().st_size for n in shards)}


def response_metrics(text: str, token_ids: list[int]) -> dict:
    fences = re.findall(r"```([^\n`]*)\n(.*?)```", text, re.S)
    python = [code for language, code in fences if language.strip().lower() in ("python", "py")]
    code = python[0].strip() if len(fences) == 1 and len(python) == 1 else None
    syntax = "not_checked"
    functions = []
    if code is not None:
        try:
            tree = ast.parse(code)
            syntax = "valid"
            functions = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        except SyntaxError as exc:
            syntax = f"invalid: {exc.msg} (line {exc.lineno})"
    grams = [tuple(token_ids[i:i + 4]) for i in range(max(0, len(token_ids) - 3))]
    return {
        "code": code,
        "format": "one_python_block" if code is not None else "format_mismatch",
        "syntax": syntax,
        "functions": functions,
        "repeated_token_4gram_fraction": (len(grams) - len(set(grams))) / len(grams) if grams else 0.0,
        "functional_tests": "not_run",
        "functional_tests_reason": "This version inspects generated code without executing it. Isolated test execution is a later feature.",
    }
