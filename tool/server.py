"""Loopback-only browser app. Start with python -m tool.server."""
from __future__ import annotations

import argparse
import hmac
import json
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .core import ConflictError, atomic_json, digest, load_config, read_task, resolve_path, save_task
from .locate import carry_forward, inspect_adapter
from .ablation import carry_ablation, investigation_summary
from .activation import trace_request
from . import runner
from .generation_gate import verify as verify_generation_gate
from .validation import validate as validate_evidence

WEB = Path(__file__).parent / "web"


class Lab:
    def __init__(self, config_path: Path, task_path: Path):
        self.config_path = config_path.resolve()
        self.config = load_config(self.config_path)
        self.task_path = task_path.resolve()
        read_task(self.task_path)
        self.runs = resolve_path(self.config_path, self.config["output"]["runs_dir"])
        self.runs.mkdir(parents=True, exist_ok=True)
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()

    def evidence_response(self, method, path, headers, port, body=b""):
        """Mount imported evidence without sending it through model/job handlers."""
        from weight_space_lab.projects import ProjectStore
        from weight_space_lab.web_app import EvidenceApplication
        store = ProjectStore(self.config_path.parent / "workspaces")
        application = EvidenceApplication(store, token=self.token, prefix="/workbench")
        return application.dispatch(method, path, headers, port, body)

    @property
    def active(self):
        return runner.active_id(self.runs)

    def launch(self, directory):
        try:
            return runner.launch(directory)
        except Exception as exc:
            row = json.loads((directory / "run.json").read_text())
            row.update(status="failed", error=str(exc), finished_at=time.time())
            atomic_json(directory / "run.json", row)
            raise

    def resume(self, run_id):
        return runner.launch(self.run_directory(run_id), resume=True)

    def validation_state(self):
        try:
            gate = verify_generation_gate(self.runs)
        except (ValueError, OSError, KeyError) as exc:
            gate = {"verified": False, "error": str(exc)}
        path = self.runs / "evidence-validation.json"
        return {"generation_gate": gate, "saved_evidence": json.loads(path.read_text()) if path.exists() else None}

    def revalidate(self):
        report = validate_evidence(self.runs, Path(__file__).resolve().parents[1] / "examples/validation/current-evidence.json")
        atomic_json(self.runs / "evidence-validation.json", report)
        return self.validation_state()

    def metadata(self):
        # Reload on explicit requests so VS Code configuration edits are reflected.
        config = load_config(self.config_path)
        return {"config": config, "config_path": str(self.config_path), "task_path": str(self.task_path),
                "features": {"generation": True, "locate": True, "functional_tests": False, "weight_editing": True, "offline_functional_evaluation": True, "external_api_editor": False,
                             "external_programmer_cli": True, "programmer_evidence": True}}

    def list_runs(self):
        rows = []
        for path in sorted(self.runs.glob("*/run.json"), reverse=True):
            try:
                row = runner.status(path.parent)
                if row.get("kind") == "development-cell": continue
                rows.append({**{k: row[k] for k in ("id", "title", "status", "created_at")},
                             "kind": row.get("kind", "demonstrate")})
            except (ValueError, OSError, KeyError):
                continue
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)[:50]

    def run_directory(self, run_id):
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("Invalid run ID")
        path = self.runs / run_id
        if not (path / "run.json").is_file():
            raise FileNotFoundError("Run not found")
        return path

    def get_run(self, run_id):
        directory = self.run_directory(run_id)
        row = runner.status(directory)
        row["resumable"] = (directory / "job.json").is_file() and row["status"] in ("failed", "cancelled", "interrupted")
        row["results"] = {}
        request = json.loads((directory / "request.json").read_text())
        for role in request.get("reuse_from", {}):
            source = self.run_directory(request["reuse_from"][role]) / f"{role}.json"
            row["results"][role] = json.loads(source.read_text())
        for role in ("base", "inherited", "adapter"):
            path = directory / f"{role}.json"
            if path.exists():
                row["results"][role] = json.loads(path.read_text())
        progress = directory / "progress.json"
        if row["status"] == "running" and progress.exists():
            row["progress"] = json.loads(progress.read_text())
            if row["progress"].get("message", "").startswith("Loading model"):
                log_path = directory / f"{row['progress']['role']}.log"
                if log_path.exists():
                    # Expose actual loader progress, not a synthetic percentage.
                    with log_path.open("rb") as stream:
                        stream.seek(max(0, log_path.stat().st_size - 8192))
                        tail = stream.read().decode(errors="replace")
                    shards = re.findall(r"Loading checkpoint shards:\s+(\d+)%[^\r\n]*?(\d+)/(\d+)", tail)
                    if shards:
                        _, done, total = shards[-1]
                        row["progress"]["message"] += f" · weight shards {done}/{total}"
        row["task"] = request["task"]
        row["config"] = request["config"]
        row["execution_roles"] = request.get("execution_roles", ["base", "inherited"])
        row["reuse_from"] = request.get("reuse_from", {})
        row["parent_run_id"] = request.get("parent_run_id")
        row["active_run_id"] = self.active
        sweep = directory / "ablation.json"
        if sweep.exists():
            row["ablation"] = json.loads(sweep.read_text())
        experiment_path = directory / "experiment.json"
        if request.get("kind") == "persistent-edit-experiment":
            row["experiment_plan"] = request["experiment_plan"]
            row["edit_manifest"] = json.loads((Path(request["experiment_plan"]["edited_adapter_path"]) / "edit-manifest.json").read_text())
            if experiment_path.exists(): row["experiment"] = json.loads(experiment_path.read_text())
        trace_path = directory / "trace.json"
        localization = directory / 'localization.json'
        if request.get('kind') == 'format-localization':
            row['format_plan'] = request['format_plan']
            if localization.exists(): row['localization'] = json.loads(localization.read_text())
            handoff_path = directory / 'programmer-handoff.json'
            if handoff_path.is_file():
                handoff = json.loads(handoff_path.read_text())
                session_id = handoff.get('session_id', '')
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', session_id):
                    raise ValueError('Invalid programmer session identity')
                session = self.runs / 'programmer-sessions' / session_id
                handoff['turns'] = []
                for turn in sorted(session.glob('turn-[0-9][0-9][0-9]')):
                    receipt = json.loads((turn / 'receipt.json').read_text())
                    item = {k: receipt.get(k) for k in ('status', 'model', 'reasoning_effort', 'request_sha256', 'program_sha256', 'usage', 'program_extraction')}
                    item['turn'] = turn.name
                    if (turn / 'program.py').is_file(): item['code'] = (turn / 'program.py').read_text()
                    if (turn / 'execution.json').is_file(): item['execution'] = json.loads((turn / 'execution.json').read_text())
                    handoff['turns'].append(item)
                row['format_handoff'] = handoff
        if trace_path.exists():
            row["trace"] = json.loads(trace_path.read_text())
        if row.get("kind") in ("locate", "ablation"):
            row["investigation"] = investigation_summary(row)
        return row

    def start(self, version):
        with self.lock:
            if self.active:
                raise ConflictError("A comparison is already running")
            task = read_task(self.task_path)
            if task["version"] != version:
                raise ConflictError("The task changed on disk. Reload before running.")
            config = load_config(self.config_path)
            run_id = uuid.uuid4().hex
            directory = self.runs / run_id
            directory.mkdir()
            request = {"schema_version": 1, "task": task["task"], "task_version": version,
                       "config": config, "config_sha256": digest(self.config_path.read_bytes())}
            atomic_json(directory / "request.json", request)
            row = {"id": run_id, "title": task["task"]["title"], "status": "running",
                   "created_at": time.time(), "error": None}
            atomic_json(directory / "run.json", row)
            self.launch(directory)
            return run_id

    def start_experiment(self, run_id):
        with self.lock:
            directory = self.run_directory(run_id)
            request = json.loads((directory / "request.json").read_text())
            if request.get("kind") not in ("persistent-edit-experiment", "format-localization") or runner.status(directory)["status"] != "prepared":
                raise ValueError("Select a prepared experiment")
            return self.launch(directory)

    def experiment_evidence(self, run_id):
        directory = self.run_directory(run_id)
        source = json.loads((directory / 'request.json').read_text())
        if source.get('kind') != 'persistent-edit-experiment':
            raise ValueError('Select a weight-edit experiment')
        return directory, source, json.loads((directory / 'experiment.json').read_text())

    def experiment_task(self, run_id, candidate_id, task_id):
        from .experiment_view import task_comparison
        return task_comparison(*self.experiment_evidence(run_id), candidate_id, task_id)

    def candidate_trace_request(self, run_id, candidate_id, task_id, specification):
        from .candidate_trace import trace_request as saved_trace_request
        return saved_trace_request(*self.experiment_evidence(run_id), candidate_id, task_id, specification)

    def preview_candidate_trace(self, run_id, candidate_id, task_id, specification):
        request = self.candidate_trace_request(run_id, candidate_id, task_id, specification)
        return {'experiment_id': run_id, 'candidate_id': candidate_id, 'task_id': task_id,
                'specification': specification, 'plan': request['trace_plan'],
                'plan_token': digest(json.dumps(request, sort_keys=True).encode()),
                'note': 'Five forward passes on identical saved prompt tokens; no answer generation, training, or weight writes.'}

    def start_candidate_trace(self, run_id, candidate_id, task_id, specification, plan_token):
        with self.lock:
            if self.active:
                raise ConflictError('A job already owns the GPU')
            request = self.candidate_trace_request(run_id, candidate_id, task_id, specification)
            if digest(json.dumps(request, sort_keys=True).encode()) != plan_token:
                raise ConflictError('Candidate trace changed; preview again')
            trace_id = uuid.uuid4().hex
            directory = self.runs / trace_id
            directory.mkdir()
            atomic_json(directory / 'request.json', request)
            atomic_json(directory / 'run.json', {'id': trace_id, 'title': candidate_id + ' vs parent · ' + task_id,
                        'kind': 'candidate-trace', 'status': 'prepared', 'created_at': time.time(), 'error': None})
            return self.launch(directory)

    def locate_request(self, parent_id):
        parent = self.get_run(parent_id)
        source_request = json.loads((self.run_directory(parent_id) / "request.json").read_text())
        config = load_config(self.config_path)
        adapter_path = config.get("locate", {}).get("adapter_path")
        if not adapter_path:
            raise ValueError("Add [locate] adapter_path to your local configuration first")
        request = carry_forward(parent, source_request, adapter_path)
        inspection = inspect_adapter(Path(adapter_path), request["config"]["models"]["base"])
        request["adapter_inspection"] = inspection
        return request

    def preview_locate(self, parent_id):
        request = self.locate_request(parent_id)
        return {"parent_run_id": parent_id, "task": request["task"],
                "adapter_path": request["config"]["models"]["adapter"]["adapter_path"],
                "adapter_inspection": request["adapter_inspection"],
                "plan_token": digest(json.dumps(request, sort_keys=True).encode()),
                "reuse": ["base", "inherited"], "new_generations": 1,
                "note": "Source file hashes, input tokens, and runtime settings are checked before reuse. NF4 merge differences alone do not prove a merge defect."}

    def start_locate(self, parent_id, plan_token):
        with self.lock:
            if self.active:
                raise ConflictError("A comparison is already running")
            request = self.locate_request(parent_id)
            if digest(json.dumps(request, sort_keys=True).encode()) != plan_token:
                raise ConflictError("Locate configuration changed; preview it again")
            run_id = uuid.uuid4().hex
            directory = self.runs / run_id
            directory.mkdir()
            atomic_json(directory / "request.json", request)
            row = {"id": run_id, "title": request["task"]["title"], "kind": "locate", "status": "running",
                   "created_at": time.time(), "error": None}
            atomic_json(directory / "run.json", row)
            self.launch(directory)
            return run_id

    def ablation_request(self, parent_id, group_size):
        parent = self.get_run(parent_id)
        source = json.loads((self.run_directory(parent_id) / "request.json").read_text())
        return carry_ablation(parent, source, group_size)

    def preview_ablation(self, parent_id, group_size):
        request = self.ablation_request(parent_id, group_size)
        plan = request["ablation_plan"]
        return {"parent_run_id": parent_id, "task": request["task"], "plan": plan,
                "new_generations": len(plan["groups"]) + 3,
                "plan_token": digest(json.dumps(request, sort_keys=True).encode()),
                "note": "One model load. Full adapter, all off, configured interventions, and full adapter restored. No base layers are bypassed."}

    def start_ablation(self, parent_id, group_size, plan_token):
        with self.lock:
            if self.active:
                raise ConflictError("A comparison is already running")
            request = self.ablation_request(parent_id, group_size)
            if digest(json.dumps(request, sort_keys=True).encode()) != plan_token:
                raise ConflictError("Intervention plan changed; preview it again")
            run_id = uuid.uuid4().hex
            directory = self.runs / run_id
            directory.mkdir()
            atomic_json(directory / "request.json", request)
            row = {"id": run_id, "title": request["task"]["title"], "kind": "ablation", "status": "running",
                   "created_at": time.time(), "error": None}
            atomic_json(directory / "run.json", row)
            self.launch(directory)
            return run_id

    def trace_request(self, parent_id, specification):
        parent = self.get_run(parent_id)
        if parent.get("kind") == "trace":
            if parent["status"] != "complete":
                raise ValueError("Select a completed activation comparison")
            parent_id = parent["parent_run_id"]
            parent = self.get_run(parent_id)
        if parent.get("kind") == "ablation":
            if (parent["status"] != "complete" or len(parent.get("ablation", {}).get("controls", {})) != 3
                    or not all(parent["ablation"]["controls"].values())):
                raise ValueError("Select a completed, controlled adapter intervention")
            parent_id = parent["parent_run_id"]
            parent = self.get_run(parent_id)
        source = json.loads((self.run_directory(parent_id) / "request.json").read_text())
        request = trace_request(parent, source, specification)
        return request

    def preview_trace(self, parent_id, specification):
        request = self.trace_request(parent_id, specification)
        return {"parent_run_id": parent_id, "plan": request["trace_plan"],
                "plan_token": digest(json.dumps(request, sort_keys=True).encode()),
                "note": "One load, five forward passes, no generation or activation patching. Exact shared tokens. Compatibility controls required."}

    def start_trace(self, parent_id, specification, plan_token):
        with self.lock:
            if self.active:
                raise ConflictError("A comparison is already running")
            request = self.trace_request(parent_id, specification)
            if digest(json.dumps(request, sort_keys=True).encode()) != plan_token:
                raise ConflictError("Trace plan changed; preview it again")
            run_id = uuid.uuid4().hex
            directory = self.runs / run_id
            directory.mkdir()
            atomic_json(directory / "request.json", request)
            row = {"id": run_id, "title": request["task"]["title"], "kind": "trace", "status": "running",
                   "created_at": time.time(), "error": None}
            atomic_json(directory / "run.json", row)
            self.launch(directory)
            return run_id

    def cancel(self, run_id=None):
        run_id = run_id or self.active
        if run_id:
            runner.cancel(self.run_directory(run_id))

    def check(self):
        with self.lock:
            if self.active:
                raise ConflictError("Wait for the comparison before checking GPU setup")
        config = load_config(self.config_path)
        import tempfile
        with runner.gpu_lock() as gpu_guard, tempfile.TemporaryDirectory() as directory:
            gpu_guard.seek(0); gpu_guard.truncate(); gpu_guard.write(json.dumps({"kind": "setup"})); gpu_guard.flush()
            request = Path(directory) / "check.json"
            atomic_json(request, {"config": config})
            result = subprocess.run([sys.executable, "-m", "tool.worker", "--check", "--request", str(request)],
                                    capture_output=True, text=True, timeout=40, pass_fds=(gpu_guard.fileno(),))
        if result.returncode:
            raise ValueError((result.stderr or result.stdout)[-4000:])
        return json.loads(result.stdout.splitlines()[-1])


def handler(lab: Lab):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Do not log authorization headers or task text.
            if args and isinstance(args[0], str) and args[0].startswith("GET /api/") and len(args) > 1 and str(args[1]) == "200":
                return
            print(fmt % args, flush=True)

        def send_bytes(self, code, body, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def json(self, value, code=200):
            self.send_bytes(code, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def authorized(self):
            return hmac.compare_digest(self.headers.get("X-Lab-Token", ""), lab.token)

        def valid_host(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

        def do_GET(self):
            if not self.valid_host():
                return self.json({"error": "Invalid local host"}, 403)
            path = urlsplit(self.path).path
            if path == "/workbench" or path.startswith("/workbench/"):
                result = lab.evidence_response("GET", self.path, self.headers, self.server.server_port)
                return self.send_bytes(result.status, result.body, result.content_type)
            if path == "/favicon.ico":
                return self.send_bytes(204, b"", "image/x-icon")
            if path in ("/", "/app.js", "/style.css"):
                name, mime = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                              "/style.css": ("style.css", "text/css")}[path]
                body = (WEB / name).read_bytes()
                if path == "/":
                    body = body.replace(b"__LAB_TOKEN__", lab.token.encode())
                return self.send_bytes(200, body, mime + "; charset=utf-8")
            if not self.authorized():
                return self.json({"error": "Missing local session token; reload the app"}, 403)
            try:
                if path == "/api/validation":
                    return self.json(lab.validation_state())
                if path == "/api/config":
                    return self.json(lab.metadata())
                if path == "/api/task":
                    return self.json(read_task(lab.task_path))
                if path == "/api/runs":
                    return self.json({"runs": lab.list_runs(), "active": lab.active})
                if path.startswith("/api/runs/"):
                    return self.json(lab.get_run(path.removeprefix("/api/runs/")))
                return self.json({"error": "Not found"}, 404)
            except Exception as exc:
                self.json({"error": str(exc)}, 404 if isinstance(exc, FileNotFoundError) else 400)

        def do_POST(self):
            if self.path == "/workbench" or self.path.startswith("/workbench/"):
                result = lab.evidence_response("POST", self.path, self.headers, self.server.server_port)
                if result.status in (403, 405):
                    self.close_connection = True
                    return self.send_bytes(result.status, result.body, result.content_type)
                try:
                    from weight_space_lab.web_app import read_request_body
                    body = read_request_body(self.rfile, self.headers)
                    result = lab.evidence_response("POST", self.path, self.headers, self.server.server_port, body)
                except ValueError as exc:
                    return self.json({"error": str(exc)}, 400)
                return self.send_bytes(result.status, result.body, result.content_type)
            if not self.valid_host() or not self.authorized():
                return self.json({"error": "Invalid local session"}, 403)
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://localhost:{self.server.server_port}", f"http://127.0.0.1:{self.server.server_port}"):
                return self.json({"error": "Cross-origin request rejected"}, 403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 100_000:
                    raise ValueError("Request body must be 1–100,000 bytes")
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/validation/recheck":
                    return self.json(lab.revalidate())
                if self.path == "/api/task":
                    with lab.lock:
                        return self.json(save_task(lab.task_path, body["task"], body["version"]))
                if self.path == "/api/run":
                    return self.json({"id": lab.start(body["version"])}, 202)
                if self.path == "/api/locate/preview":
                    return self.json(lab.preview_locate(body["parent_run_id"]))
                if self.path == "/api/locate/start":
                    return self.json({"id": lab.start_locate(body["parent_run_id"], body["plan_token"])}, 202)
                if self.path == "/api/ablation/preview":
                    return self.json(lab.preview_ablation(body["parent_run_id"], body.get("intervention", body.get("group_size", 6))))
                if self.path == "/api/ablation/start":
                    return self.json({"id": lab.start_ablation(body["parent_run_id"], body.get("intervention", body.get("group_size", 6)), body["plan_token"])}, 202)
                if self.path == "/api/trace/preview":
                    return self.json(lab.preview_trace(body["parent_run_id"], body["specification"]))
                if self.path == "/api/trace/start":
                    return self.json({"id": lab.start_trace(body["parent_run_id"], body["specification"], body["plan_token"])}, 202)
                if self.path == "/api/experiment/start":
                    return self.json({"id": lab.start_experiment(body["id"])}, 202)
                if self.path == '/api/experiment/task':
                    return self.json(lab.experiment_task(body['experiment_id'], body['candidate_id'], body['task_id']))
                if self.path == '/api/candidate-trace/preview':
                    return self.json(lab.preview_candidate_trace(body['experiment_id'], body['candidate_id'], body['task_id'], body['specification']))
                if self.path == '/api/candidate-trace/start':
                    return self.json({'id': lab.start_candidate_trace(body['experiment_id'], body['candidate_id'], body['task_id'], body['specification'], body['plan_token'])}, 202)
                if self.path == "/api/resume":
                    return self.json({"id": lab.resume(body["id"])}, 202)
                if self.path == "/api/cancel":
                    lab.cancel(body.get("id", ""))
                    return self.json({"ok": True})
                if self.path == "/api/check":
                    return self.json(lab.check())
                self.json({"error": "Not found"}, 404)
            except Exception as exc:
                self.json({"error": str(exc)}, 409 if isinstance(exc, ConflictError) else 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.local.toml"))
    parser.add_argument("--task", type=Path, default=Path("examples/qwen-coding-regression/task.json"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    lab = Lab(args.config, args.task)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(lab))
    print(f"Weight Space Lab: http://127.0.0.1:{server.server_port}", flush=True)
    print(f"Task file: {lab.task_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()  # durable jobs continue after the UI server exits


if __name__ == "__main__":
    main()
