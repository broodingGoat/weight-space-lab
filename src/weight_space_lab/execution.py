"""Pack-to-runner bridge: freeze inputs, account answers, and report paired scores.

This module has no model imports. Model execution remains in the existing runner;
privacy is a label for an existing functional oracle, not a new scorer kind.
"""
from __future__ import annotations

import hmac
import json
import math
import time
import tomllib
from pathlib import Path
from typing import Any

from tool.core import atomic_json, build_prompt, load_config
from .acceptance import validate_rule
from .identity import canonical, digest, read_json
from .projects import valid_id, writable_workspace
from .scoring import Response, ScoreContext, get_scorer
from .tasks import TaskPack, load_task_pack, validate_generation_cases

KIND = "paired-conditions"
CONDITIONS = ("base-without_reminder", "base-with_reminder", "v1-without_reminder", "v1-with_reminder")


def selected_conditions(value: Any = None) -> list[str]:
    """An omitted selector preserves the baseline; explicit subsets save generation."""
    if value is None:
        return list(CONDITIONS)
    if (not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value)
            or len(set(value)) != len(value) or not set(value).issubset(CONDITIONS)):
        raise ValueError('Conditions must be a nonempty unique subset of the four supported conditions')
    return list(value)


def comparison_identity(row: dict[str, Any]) -> dict[str, Any]:
    """Shared controls for within-job and independently generated candidate pairs."""
    return {name: row.get(name) for name in ('rendered_prompt_sha256', 'input_token_ids', 'generation_config',
            'tokenizer_sha256', 'versions', 'python', 'gpu')}


def _hash_file(path: Path) -> str:
    import hashlib
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def source_files(root: Path, *, adapter: bool = False) -> dict[str, str]:
    """Hash local source files without loading tensors or importing a model runtime."""
    names = ("adapter_model.safetensors", "adapter_config.json") if adapter else tuple(
        path.name for path in sorted(root.iterdir())
        if path.is_file() and (path.suffix in {".json", ".safetensors", ".jinja"} or path.name == "merges.txt"))
    if not names:
        raise ValueError("Model source is empty")
    return {name: _hash_file(root / name) for name in names}


def directory(workspace: Path, job_id: str) -> Path:
    result = writable_workspace(Path(workspace)) / "execution" / valid_id(job_id)
    if result.is_symlink() or result.resolve() != result:
        raise ValueError("Execution directories cannot redirect")
    return result


def read_request(job: Path) -> dict[str, Any]:
    job = writable_workspace(Path(job))
    for name in ("request.json", "definition.json"):
        if (job / name).is_symlink():
            raise ValueError("Frozen execution files cannot redirect")
    request = read_json((job / "request.json").read_bytes())
    receipt = read_json((job / "definition.json").read_bytes())
    if request.get("kind") != KIND or receipt["request_sha256"] != digest((job / "request.json").read_bytes()):
        raise ValueError("Frozen execution request changed")
    pack = TaskPack(request["task_pack"])
    validate_generation_cases(pack.snapshot["generation_cases"], pack)
    if not isinstance(request['conditions'], list):
        raise ValueError('Frozen execution conditions must be a list')
    conditions = selected_conditions(request['conditions'])
    expected = len(pack.snapshot['generation_cases']) * len(conditions)
    if request['counts'] != {'logical_cases':len(pack.snapshot['generation_cases']), 'conditions':len(conditions),
                             'planned_answers':expected, 'oracle_applications':expected*2}:
        raise ValueError('Frozen condition counts differ from the pinned task pack')
    if request["scorer_identity"] != get_scorer("functional").identity():
        raise ValueError("Scorer changed; prepare a new execution")
    return request


def prepare(descriptor: Path, workspace: Path) -> dict[str, Any]:
    """Freeze a content-defined four-condition run; never start a worker."""
    descriptor = Path(descriptor).resolve()
    config = tomllib.loads(descriptor.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported execution descriptor")
    def local(value: str) -> Path:
        path = Path(value).expanduser()
        return (descriptor.parent / path).resolve() if not path.is_absolute() else path.resolve()
    pack = load_task_pack(local(config["task_pack"]))
    cases = pack.snapshot.get("generation_cases")
    if not cases:
        raise ValueError("The pinned pack needs a generation manifest")
    if "expected_cases" in config and config["expected_cases"] != len(cases):
        raise ValueError("Expected logical case count differs from the pack; oracle count is not generation count")
    runtime = load_config(local(config["runtime_config"]))
    base = Path(runtime["models"]["base"]["path"])
    adapter = local(config["adapter_path"])
    from tool.core import inspect_model
    inspect_model(base)
    adapter_config = read_json((adapter / "adapter_config.json").read_bytes())
    if adapter_config.get("peft_type") != "LORA":
        raise ValueError("V1 must be a local LoRA adapter")
    conditions = selected_conditions(config.get('conditions'))
    budget = config["budget"]
    expected = len(cases) * len(conditions)
    attempts = budget["max_generation_attempts"]
    minutes = budget["max_gpu_minutes"]
    if (type(attempts) is not int or attempts < expected or type(minutes) not in (int, float)
            or not math.isfinite(minutes) or minutes <= 0):
        raise ValueError("Declare sufficient generation attempts and a positive finite GPU-time limit")
    rule = None
    if "selection" in config:
        rule = {"selection": config["selection"], "constraints": config.get("constraints", [])}
        validate_rule(rule, pack)
    schedule = config.get("schedule")
    if schedule is not None:
        from tool.edit_loop import validate_schedule
        validate_schedule(schedule)
        depth = read_json((base / 'config.json').read_bytes()).get('num_hidden_layers')
        if type(depth) is not int or depth <= 0 or any(layer >= depth for layer in schedule['layers']):
            raise ValueError('Selector layers must fit the pinned model depth')
    job_id = valid_id(config["experiment"]["id"])
    job = directory(workspace, job_id)
    if job.exists():
        raise ValueError("Execution ID already exists; frozen jobs are not overwritten")
    accounting = config["accounting"]
    tasks = [{"id": case["id"] + "--" + variant, "task": prompt}
             for case in cases for variant, prompt in case["variants"].items()]
    base_files = source_files(base)
    request = {"schema_version": 1, "kind": KIND, "execution_roles": ["adapter"],
               "task": {"title": config["experiment"]["title"], "implementation_task": "Paired-context baseline", "constraints": []},
               "config": runtime, "task_pack": pack.snapshot,
               "descriptor_sha256": digest(descriptor.read_bytes()), "scorer_identity": get_scorer("functional").identity(),
               "budget": budget, "acceptance": rule, "selector_schedule": schedule,
               "evaluation_gate_runs": str(local(accounting["source_runs"])),
               "evaluation_gate_report": str(local(accounting["source_report"])),
               "evaluation_gate_manifest": str(local(accounting["source_manifest"])) if accounting.get("source_manifest") else None,
               "source_files": {"base": base_files, "v1": source_files(adapter, adapter=True)},
               "experiment_plan": {"tasks": tasks, "original_adapter_path": str(adapter),
                                   "expected_base_content_sha256": digest(json.dumps(base_files, sort_keys=True).encode())},
               "counts": {"logical_cases": len(cases), "conditions": len(conditions), "planned_answers": expected,
                          "oracle_applications": expected * 2},
               "conditions": conditions, "holdout_used": False}
    job.mkdir(parents=True)
    atomic_json(job / "request.json", request)
    atomic_json(job / "definition.json", {"request_sha256": digest((job / "request.json").read_bytes())})
    atomic_json(job / "run.json", {"id": job_id, "kind": KIND, "title": config["experiment"]["title"],
                                   "status": "prepared", "created_at": time.time(), "error": None})
    return preview(job)


def preview(job: Path, secret: str = "") -> dict[str, Any]:
    request = read_request(job)
    checksum = digest((job / "request.json").read_bytes())
    token = hmac.digest(secret.encode(), checksum.encode(), "sha256").hex() if secret else checksum
    return {"id": job.name, "directory": str(job), "title": request["task"]["title"],
            "counts": request["counts"], "budget": request["budget"], "conditions": request["conditions"],
            "splits": request["task_pack"]["splits"], "plan_token": token,
            "request_sha256": checksum, "generation_performed": False}


def action(job: Path, operation: str, token: str, secret: str = "") -> dict[str, Any]:
    expected = preview(job, secret)["plan_token"]
    if not isinstance(token, str) or not hmac.compare_digest(token, expected):
        raise ValueError("Execution plan changed; preview again")
    from tool import runner
    if operation in {"start", "resume"}:
        runner.launch(job, resume=operation == "resume")
    elif operation == "cancel":
        runner.cancel(job)
    else:
        raise ValueError("Unknown execution action")
    return runner.status(job)


def expected_cells(request: dict[str, Any]):
    for condition in request["conditions"]:
        variant = condition.split("-", 1)[1]
        for case in request["task_pack"]["generation_cases"]:
            yield condition, case, variant


def cell_path(job: Path, condition: str, case_id: str) -> Path:
    path = job / "cells" / valid_id(condition) / valid_id(case_id)
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Cell directories cannot redirect")
    for name in ('response.json', 'scores.json', 'score-receipt.json'):
        if (path / name).is_symlink():
            raise ValueError('Cell files cannot redirect')
    return path


def scoring_contexts(request: dict[str, Any], sandbox: Any = None) -> dict[str, ScoreContext]:
    """Validate all known-good/bad fixtures before allocating a GPU model."""
    pack = TaskPack(request["task_pack"])
    if sandbox is None:
        from tool.sandbox import Sandbox
        sandbox = Sandbox()
    if not sandbox.checked:
        sandbox.check()
    scorer = get_scorer("functional")
    contexts = {}
    for task_id, task in pack.snapshot["tasks"].items():
        role = pack.split_for(task_id)[1]["role"]
        validation = scorer.validate(task, ScoreContext(role, sandbox))
        contexts[task_id] = ScoreContext(role, sandbox, validation)
    return contexts


def score_saved(job: Path, *, sandbox: Any = None, contexts: dict[str, ScoreContext] | None = None) -> dict[str, Any]:
    """Score physical answers once; unchanged, fully bound scores are reused."""
    request = read_request(job)
    pack = TaskPack(request["task_pack"])
    contexts = contexts or scoring_contexts(request, sandbox)
    sandbox = next(iter(contexts.values())).sandbox
    scorer = get_scorer("functional")
    count = 0
    for condition, case, _ in expected_cells(request):
        cell = cell_path(job, condition, case["id"])
        path = cell / "response.json"
        if not path.exists():
            continue
        row = read_json(path.read_bytes())
        validate_response(job, request, condition, case, row)
        existing = cell / "scores.json"
        if existing.exists():
            old = read_json(existing.read_bytes())
            if (old.get("response_sha256") == digest(path.read_bytes())
                    and old.get("scorer_identity") == request["scorer_identity"]
                    and (cell / 'score-receipt.json').exists()
                    and read_json((cell / 'score-receipt.json').read_bytes()).get('scores_sha256') == digest(existing.read_bytes())
                    and old.get("sandbox") == sandbox.identity and old.get("oracles") == case["oracles"]
                    and all(old.get("validations", {}).get(role) == contexts[task_id].validation
                            and old.get("scores", {}).get(role, {}).get("status") == "scored"
                            for role, task_id in case["oracles"].items())):
                count += 1
                continue
        scores = {role: scorer.score(pack.task(task_id), Response(row["raw_response"], tuple(row["generated_token_ids"])),
                                    contexts[task_id]) for role, task_id in case["oracles"].items()}
        result = {"response_sha256": digest(path.read_bytes()), "oracles": case["oracles"], "scores": scores,
                  "scorer_identity": request["scorer_identity"], "sandbox": sandbox.identity,
                  "validations": {role: contexts[task_id].validation for role, task_id in case["oracles"].items()}}
        atomic_json(cell / "scores.json", result)
        atomic_json(cell / "score-receipt.json", {"response_sha256": result["response_sha256"],
                    "scores_sha256": digest((cell / "scores.json").read_bytes())})
        from .events import EventLog
        log = EventLog(job)
        with log.transaction():
            log.append('task_use', {'attempt_id': f'{job.name}:{condition}:{case["id"]}',
                       'task_ids': list(case['oracles'].values()), 'purpose': 'baseline_measurement',
                       'split': pack.split_for(case['oracles']['privacy'])[0], 'condition': condition})
        count += 1
    return {"scored_answers": count, "oracle_applications": count * 2, "generation_performed": False}


def validate_response(job: Path, request: dict[str, Any], condition: str, case: dict[str, Any], row: dict[str, Any]) -> None:
    variant = condition.split("-", 1)[1]
    expected_prompt = build_prompt(case["variants"][variant])
    Response(row.get("raw_response"), tuple(row.get("generated_token_ids", ()))).validate()
    profile = row.get("generation_config", {})
    if (row.get("source_files") != request["source_files"] or row.get("use_model_defaults") is not False
            or profile.get("do_sample") is not False
            or profile.get("max_new_tokens") != request["config"]["generation"]["max_new_tokens"]
            or row.get("tokenizer_sha256") != request["source_files"]["base"]["tokenizer.json"]
            or row.get("rendered_prompt_sha256") != digest(row.get("rendered_prompt", "").encode())):
        raise ValueError("Response source, tokenizer or decoding profile differs from frozen plan")
    if (row.get("request_sha256") != digest((job / "request.json").read_bytes())
            or row.get("condition") != condition or row.get("case_id") != case["id"]
            or row.get("prompt_sha256") != digest(expected_prompt.encode())
            or row.get("generation_profile_verified") is not True):
        raise ValueError("Response identity, prompt or generation profile changed")


def verify_accounting(job: Path) -> dict[str, Any]:
    """Every existing answer must have both current scores before more generation."""
    request = read_request(job)
    from .scoring import require_receipt
    pack = TaskPack(request["task_pack"])
    accounted = []
    matched = {}
    expected_paths = set()
    for condition, case, _ in expected_cells(request):
        cell = cell_path(job, condition, case["id"])
        path = cell / "response.json"
        expected_paths.add(path)
        if not path.exists():
            continue
        row = read_json(path.read_bytes())
        validate_response(job, request, condition, case, row)
        match_key = (case["id"], condition.split("-", 1)[1])
        identity = comparison_identity(row)
        if match_key in matched and matched[match_key] != identity:
            raise ValueError("Base and V1 evidence have mismatched input tokens or runtime")
        matched[match_key] = identity
        scores = read_json((cell / "scores.json").read_bytes())
        receipt = read_json((cell / "score-receipt.json").read_bytes())
        if (receipt.get('response_sha256') != digest(path.read_bytes())
                or receipt.get('scores_sha256') != digest((cell / 'scores.json').read_bytes())):
            raise ValueError('Paired scoring receipt changed')
        if (scores["response_sha256"] != digest(path.read_bytes()) or scores["oracles"] != case["oracles"]
                or scores["scorer_identity"] != request["scorer_identity"] or set(scores["scores"]) != {"privacy", "functional"}):
            raise ValueError("Missing, stale or incomplete paired scoring; run execution score")
        for role, task_id in case["oracles"].items():
            # Receipt verification reuses the scorer contract without executing code.
            class RecordedSandbox:
                identity = scores["sandbox"]
            ctx = ScoreContext(pack.split_for(task_id)[1]["role"], RecordedSandbox(), scores["validations"][role])
            require_receipt(pack.task(task_id), "functional", ctx)
            result = scores["scores"][role]
            if (result.get("status") != "scored" or result["response_sha256"] != digest(row["raw_response"].encode())
                    or result["fixture_validation_sha256"] != ctx.validation["sha256"]
                    or result["scorer"] != request["scorer_identity"]):
                raise ValueError("An oracle is unscored, stale or infrastructure-blocked")
        accounted.append({"condition": condition, "case_id": case["id"], "response_sha256": scores["response_sha256"],
                          "scores_sha256": digest((cell / "scores.json").read_bytes())})
    if set((job / "cells").glob("**/response.json")) - expected_paths:
        raise ValueError("Unrecognized generation output in execution workspace")
    return {"verified": True, "accounted_answers": len(accounted), "oracle_applications": len(accounted) * 2,
            "inventory_sha256": digest(canonical(accounted))}


def report(job: Path) -> dict[str, Any]:
    """Return paired outcomes without interpreting an unmeasured result as failure."""
    request = read_request(job)
    pack = TaskPack(request["task_pack"])
    rows = []
    for case in pack.snapshot["generation_cases"]:
        row = {"case_id": case["id"], "split": pack.split_for(case["oracles"]["privacy"])[0], "conditions": {}}
        for condition in request["conditions"]:
            cell = cell_path(job, condition, case["id"])
            result = {"privacy_pass": None, "functional_pass": None, "privacy_strict_pass": None,
                      "functional_strict_pass": None, "raw_response": None, "status": "not_generated"}
            if (cell / "response.json").exists():
                answer = read_json((cell / "response.json").read_bytes())
                validate_response(job, request, condition, case, answer)
                result.update(raw_response=answer["raw_response"], status="unscored", termination=answer.get("termination"))
                if (cell / "scores.json").exists():
                    scored = read_json((cell / "scores.json").read_bytes())
                    receipt_path = cell / 'score-receipt.json'
                    receipt = read_json(receipt_path.read_bytes()) if receipt_path.exists() else {}
                    if (scored["response_sha256"] != digest((cell / "response.json").read_bytes())
                            or receipt.get('scores_sha256') != digest((cell / 'scores.json').read_bytes())):
                        result["status"] = "stale_scores"
                    else:
                        for role in ("privacy", "functional"):
                            score = scored["scores"].get(role, {})
                            if score.get("status") == "scored":
                                result[role + "_pass"] = score["metrics"]["functional_pass"]
                                result[role + "_strict_pass"] = score["metrics"]["strict_pass"]
                        result["status"] = "scored" if all(result[role + "_pass"] is not None for role in ("privacy", "functional")) else "infrastructure_blocked"
            row["conditions"][condition] = result
        rows.append(row)
    if any(split['role'] == 'check' for split in pack.snapshot['splits'].values()) and any(
            cell['status'] != 'not_generated' for row in rows
            if pack.snapshot['splits'][row['split']]['role'] == 'check' for cell in row['conditions'].values()):
        from .events import EventLog
        log = EventLog(job)
        with log.transaction():
            task_ids = [task_id for row in rows if pack.snapshot['splits'][row['split']]['role'] == 'check'
                        and any(cell['status'] != 'not_generated' for cell in row['conditions'].values())
                        for case in pack.snapshot['generation_cases'] if case['id'] == row['case_id']
                        for task_id in case['oracles'].values()]
            log.append('evidence_inspected', {'purpose': 'report_display', 'task_ids': task_ids})
    summaries = []
    for split in pack.snapshot['splits']:
        for condition in request['conditions']:
            cells = [row['conditions'][condition] for row in rows if row['split'] == split]
            if cells:
                summaries.append({'split': split, 'condition': condition, 'tasks': len(cells),
                    **{role: {'passed': sum(cell[role + '_pass'] is True for cell in cells),
                              'measured': sum(cell[role + '_pass'] is not None for cell in cells)}
                       for role in ('privacy', 'functional')}})
    from .events import EventLog, exposure
    log = EventLog(job)
    with log.transaction():
        uses = exposure(pack.snapshot, log.read())
    from tool.runner import status
    return {"id": job.name, "title": request["task"]["title"], "run": status(job), "counts": request["counts"],
            "rows": rows, "conditions": request['conditions'], "summary": summaries, "task_exposure": uses, "splits": pack.snapshot["splits"], "generation_performed": False,
            "warnings": ["Displayed check outcomes are exposed development evidence, not untouched confirmation.",
                         "Privacy pass means the declared oracle passed; it is not a standards-compliance guarantee."]
                        + (["Base-anchor conditions were not generated in this job; use a matched baseline for comparisons."]
                           if not set(CONDITIONS[:2]).issubset(request['conditions']) else [])}


def list_jobs(workspace: Path) -> list[dict[str, Any]]:
    """Keep invalid jobs visible without weakening strict execution validation."""
    root = writable_workspace(Path(workspace)) / "execution"
    if not root.exists():
        return []
    jobs = []
    for job in sorted(root.iterdir()):
        try:
            if not job.is_dir() and not job.is_symlink():
                continue
            request = read_request(directory(workspace, job.name))
            jobs.append({"id": job.name, "title": request["task"]["title"]})
        except Exception as exc:
            # This is an entry boundary: damaged or obsolete evidence must not
            # hide healthy jobs. Never load unverified metadata as a fallback.
            jobs.append({"id": job.name, "title": job.name, "status": "stale",
                         "reason": f"{type(exc).__name__}: {exc}"})
    return jobs


def compare(candidate: Path, incumbent: Path) -> dict[str, Any]:
    """Apply the declared rule to no-reminder outcomes, recording every decision."""
    from .acceptance import decide
    from .events import EventLog
    current, previous = read_request(candidate), read_request(incumbent)
    if (current['task_pack'] != previous['task_pack'] or current['config'] != previous['config']
            or current['source_files']['base'] != previous['source_files']['base']):
        raise ValueError('Comparison requires matched pack, base and runtime configuration')
    if current['acceptance'] is None:
        raise ValueError('Declare an acceptance rule before comparing edit candidates')
    if any('v1-without_reminder' not in request['conditions'] for request in (current, previous)):
        raise ValueError('Candidate acceptance requires the v1-without_reminder condition in both jobs')
    verify_accounting(candidate)
    verify_accounting(incumbent)
    for condition in set(current['conditions']) & set(previous['conditions']):
        for case in current['task_pack']['generation_cases']:
            candidate_path = cell_path(candidate, condition, case['id']) / 'response.json'
            incumbent_path = cell_path(incumbent, condition, case['id']) / 'response.json'
            if candidate_path.exists() and incumbent_path.exists():
                a, b = read_json(candidate_path.read_bytes()), read_json(incumbent_path.read_bytes())
                if comparison_identity(a) != comparison_identity(b):
                    raise ValueError('Candidate and incumbent have mismatched prompt tokens or runtime')
    def metrics(job):
        value = report(job)
        cases = {case['id']: case for case in current['task_pack']['generation_cases']}
        result = {}
        for row in value['rows']:
            cell = row['conditions']['v1-without_reminder']
            for role, task_id in cases[row['case_id']]['oracles'].items():
                result[task_id] = {'functional_pass': cell[role + '_pass'], 'strict_pass': cell[role + '_strict_pass']}
        return result
    decision = decide(current['acceptance'], metrics(candidate), metrics(incumbent), TaskPack(current['task_pack']))
    value = {'candidate_id': candidate.name, 'incumbent_id': incumbent.name, 'decision': decision,
             'candidate_artifact': current['source_files']['v1'], 'incumbent_artifact': previous['source_files']['v1'],
             'condition': 'v1-without_reminder', 'rule': current['acceptance']}
    log = EventLog(candidate)
    with log.transaction():
        for spec in [current['acceptance']['selection'], *current['acceptance'].get('constraints', [])]:
            ids = spec.get('task_ids', current['task_pack']['splits'][spec['split']]['task_ids'])
            log.append('task_use', {'attempt_id': 'decision:' + candidate.name, 'task_ids': ids,
                       'purpose': 'selection' if spec is current['acceptance']['selection'] else 'constraint', 'split': spec['split']})
        log.append('candidate_decision', value)
        if decision['accepted']:
            log.append('incumbent_changed', {'from': incumbent.name, 'to': candidate.name, 'reason': decision['reason']})
    return value


def format_table(value: dict[str, Any]) -> str:
    """Compact CLI view of the same four-condition table used by the browser."""
    conditions = value.get('conditions')
    if conditions is None:
        conditions = list(value['rows'][0]['conditions']) if value['rows'] else list(CONDITIONS)
    columns = ['Task', 'Split', *conditions]
    rows = []
    for row in value['rows']:
        cells = []
        for condition in conditions:
            metrics = row['conditions'][condition]
            def mark(metric):
                return 'pass' if metric is True else 'fail' if metric is False else 'unmeasured'
            cells.append('P:' + mark(metrics['privacy_pass']) + ' F:' + mark(metrics['functional_pass']))
        rows.append([row['case_id'], row['split'], *cells])
    widths = [max(len(str(row[i])) for row in [columns, *rows]) for i in range(len(columns))]
    return '\n'.join(' | '.join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)) for row in [columns, *rows])
