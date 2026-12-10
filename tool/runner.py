"""Durable local GPU jobs shared by browser and CLI. No generated code executes here."""
from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
import platform
import signal
import uuid
import subprocess
import sys
import time
from pathlib import Path

from .core import ConflictError, atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path("/tmp") / f"weight-space-lab-gpu-{os.getuid()}.lock"
PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "nnsight")


def engine_identity():
    versions = {}
    for name in PACKAGES:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    try:
        probe = subprocess.run(["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=3)
        gpu_runtime = probe.stdout.strip() if probe.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired): gpu_runtime = None
    sources = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted((ROOT / "tool").glob("*.py"))}
    sources.update({str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted((ROOT / "src/weight_space_lab").rglob("*.py"))})
    return {"gpu_runtime": gpu_runtime, "sources": sources,
            "python": platform.python_version(), "executable": str(Path(sys.executable).resolve()),
            "packages": versions, "platform": platform.platform(),
            "cuda_visibility": os.environ.get("CUDA_VISIBLE_DEVICES")}


def process_start(pid):
    try: return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError): return None


def alive(owner):
    return bool(owner and owner.get("start") and process_start(owner.get("pid")) == owner["start"])


def gpu_lock():
    stream = LOCK.open("a+")
    try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise ConflictError("A browser or CLI job already owns the GPU; finish or cancel it first")
    return stream


def active_directory():
    try:
        stream = gpu_lock()
    except ConflictError:
        try:
            directory = json.loads(LOCK.read_text()).get("directory")
            return Path(directory) if isinstance(directory, str) else None
        except (OSError, ValueError, KeyError): return None
    else:
        stream.close()
        return None


def active_id(runs):
    directory = active_directory()
    return directory.name if directory and directory.parent == Path(runs).resolve() else None


def status(directory):
    row = json.loads((Path(directory) / "run.json").read_text())
    if row["status"] == "running" and active_directory() != Path(directory).resolve():
        row["status"] = "interrupted"
    elif row["status"] == "running" and not alive(row.get("owner")):
        row["status"] = "interrupted"  # worker may still hold GPU; resume remains locked out
    if row["status"] == "interrupted":
        # Supervisor can publish completion and release its lock between our
        # first row read and lock probe. Prefer that final persisted state.
        fresh = json.loads((Path(directory) / "run.json").read_text())
        if fresh["status"] != "running": return fresh
    return row


def source_unchanged(request, role, result):
    model = request["config"]["models"][role]
    checks = [(Path(model["path"]), result["source"]["files"])]
    if role == "adapter":
        checks.append((Path(model["adapter_path"]), result["adapter_source"]["files"]))
    from .worker import fingerprint
    for path, expected in checks:
        actual = fingerprint(path, lambda _: None, adapter=(path == Path(model.get("adapter_path", ""))))
        if actual["files"] != expected:
            raise ValueError("Model source changed; completed role cannot be reused")


def verify_receipt(directory, role, request, sources=False):
    path = directory / (role + ".receipt.json")
    if not path.exists() or request.get("kind") in ("trace", "candidate-trace", "persistent-edit-experiment", "format-localization", "strict-probe", "paired-conditions"): return False
    receipt = json.loads(path.read_text())
    if receipt["request_sha256"] != digest((directory / "request.json").read_bytes()):
        raise ValueError("Saved request changed; refusing resume")
    for name, checksum in receipt["artifacts"].items():
        if digest((directory / name).read_bytes()) != checksum:
            raise ValueError("Completed output changed; refusing resume")
    # Traces have no role result with source hashes; rerun them rather than cache.
    if sources: source_unchanged(request, role, json.loads((directory / f"{role}.json").read_text()))
    return True


def launch(directory, *, resume=False):
    directory = Path(directory).resolve()
    stream = gpu_lock()
    try:
        request_path = directory / "request.json"
        request = json.loads(request_path.read_text())
        row = status(directory)
        manifest_path = directory / "job.json"
        identity = {"request_sha256": digest(request_path.read_bytes()), "engine": engine_identity()}
        from .generation_gate import verify
        if request.get("kind") == "paired-conditions":
            from .generation_gate import verify_paired
            gate = verify_paired(directory)
        elif request.get("kind") == "strict-probe":
            # Read accounting from the original evidence root, while publishing
            # this no-generation job and its new report in a separate workspace.
            from weight_space_lab.projects import writable_workspace
            writable_workspace(directory)
            report_path = Path(request["evaluation_gate_report"]).resolve()
            if not report_path.is_relative_to(directory):
                raise ValueError("Probe accounting report must belong to its new job directory")
            gate = verify(Path(request["evaluation_gate_runs"]), report_path=report_path)
        else:
            gate = verify(directory.parent, pending_run=directory.name)
        if resume:
            if row["status"] not in ("interrupted", "failed", "cancelled"):
                raise ValueError("Only failed, cancelled or interrupted jobs can resume")
            saved = json.loads(manifest_path.read_text())
            if any(saved[k] != identity[k] for k in identity):
                raise ValueError("Saved config, runner source or runtime changed; create a fresh job")
            for role in request.get("execution_roles", ["base", "inherited"]):
                verify_receipt(directory, role, request, sources=True)
            row.setdefault("attempts", []).append({k: row.get(k) for k in ("status", "error", "finished_at", "owner")})
        else:
            if manifest_path.exists(): raise ValueError("Job already exists; use resume")
            identity["evaluation_gate"] = gate
            atomic_json(manifest_path, identity)
        # New responses may not yet be scored on resume. The job's original gate
        # is retained; receipts bind its exact frozen request, source and engine.
        (directory / "cancel.requested").unlink(missing_ok=True)
        row.update(status="running", error=None, current_evaluation_gate=gate)
        row.pop("finished_at", None)
        # Write lock metadata in place: replacing this inode would defeat flock.
        stream.seek(0); stream.truncate(); stream.write(json.dumps({"directory": str(directory)})); stream.flush(); os.fsync(stream.fileno())
        with (directory / "runner.log").open("a") as log:
            process = subprocess.Popen([sys.executable, "-m", "tool.runner", "execute", str(directory),
                                        "--lock-fd", str(stream.fileno())], cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=(stream.fileno(),))
        row["owner"] = {"pid": process.pid, "start": process_start(process.pid)}
        atomic_json(directory / "run.json", row)
        import threading
        threading.Thread(target=process.wait, daemon=True).start()
        # Child waits for owner publication before writing state.
        return row["id"]
    finally:
        stream.close()  # child retains the same locked open-file description


def replay(source):
    """Create a new job from the saved task/config, without reading live editors."""
    source = Path(source).resolve()
    request = json.loads((source / "request.json").read_text())
    run_id = uuid.uuid4().hex
    directory = source.parent / run_id
    directory.mkdir()
    atomic_json(directory / "request.json", request)
    if request.get('experiment_plan', {}).get('trial'):
        from .programmed_trial import replay_state
        replay_state(source, directory)
    row = {"id": run_id, "title": request["task"]["title"], "status": "running",
           "kind": request.get("kind", "demonstrate"), "created_at": time.time(),
           "error": None, "replayed_from": source.name}
    atomic_json(directory / "run.json", row)
    try: return launch(directory)
    except Exception as exc:
        row.update(status="failed", error=str(exc), finished_at=time.time())
        atomic_json(directory / "run.json", row)
        raise


def cancel(directory):
    directory = Path(directory)
    row = status(directory)
    if row["status"] not in ("running", "interrupted"): return
    (directory / "cancel.requested").touch()
    # Also cancel a surviving worker when its supervisor was killed.
    if not alive(row.get("owner")) and alive(row.get("worker")):
        os.killpg(row["worker"]["pid"], signal.SIGTERM)


def execute(directory, lock_fd):
    directory = Path(directory).resolve()
    if os.fstat(lock_fd).st_ino != LOCK.stat().st_ino:
        raise ValueError("execute requires the shared GPU lock descriptor")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    # Parent publishes identity after Popen; no worker may run before that.
    for _ in range(100):
        row = json.loads((directory / "run.json").read_text())
        if row.get("owner", {}).get("pid") == os.getpid(): break
        time.sleep(.05)
    else: raise RuntimeError("Job owner was not published")
    process = None
    execution_deadline = None
    try:
        request_path = directory / "request.json"
        request = json.loads(request_path.read_text())
        saved = json.loads((directory / "job.json").read_text())
        if saved["request_sha256"] != digest(request_path.read_bytes()) or saved["engine"] != engine_identity():
            raise ValueError("Request or runtime changed after launch")
        if request.get("kind") == "paired-conditions":
            from .job_budget import begin
            execution_deadline = time.monotonic() + begin(directory, request["budget"]["max_gpu_minutes"] * 60)
        for role in request.get("execution_roles", ["base", "inherited"]):
            if stopping or (directory / "cancel.requested").exists(): break
            if verify_receipt(directory, role, request): continue
            command = [sys.executable, "-m", "tool.worker", "--request", str(directory / "request.json"),
                       "--role", role, "--output", str(directory / f"{role}.json"),
                       "--progress", str(directory / "progress.json")]
            with (directory / f"{role}.log").open("w") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(lock_fd,))
            row["worker"] = {"pid": process.pid, "start": process_start(process.pid)}
            atomic_json(directory / "run.json", row)
            deadline = None
            while process.poll() is None:
                if execution_deadline is not None and time.monotonic() >= execution_deadline:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise RuntimeError("Cumulative GPU-job runtime budget exhausted")
                if stopping or (directory / "cancel.requested").exists():
                    if deadline is None:
                        os.killpg(process.pid, signal.SIGTERM); deadline = time.monotonic() + 5
                    elif time.monotonic() > deadline:
                        os.killpg(process.pid, signal.SIGKILL)
                time.sleep(.1)
            if stopping or (directory / "cancel.requested").exists(): break
            if process.returncode:
                tail = (directory / f"{role}.log").read_text(errors="replace")[-6000:]
                raise RuntimeError(f"{role} worker failed (exit {process.returncode}):\n{tail}")
            names = ["trace.json"] if request.get("kind") in ("trace", "candidate-trace") else [f"{role}.json"]
            if request.get("kind") == "persistent-edit-experiment": names = ["experiment.json"]
            if request.get("kind") == "format-localization": names = ["localization.json"]
            if request.get("kind") == "strict-probe": names = ["strict-repair-probes.json"]
            if request.get("kind") == "paired-conditions": names = ["paired-results.json"]
            if request.get("kind") == "ablation": names.append("ablation.json")
            atomic_json(directory / f"{role}.receipt.json", {
                "request_sha256": digest((directory / "request.json").read_bytes()),
                "artifacts": {name: digest((directory / name).read_bytes()) for name in names}})
        row["status"] = "cancelled" if stopping or (directory / "cancel.requested").exists() else "complete"
    except Exception as exc:
        row.update(status="failed", error=str(exc))
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL); process.wait()
        if execution_deadline is not None:
            from .job_budget import finish
            finish(directory)
        row.pop("worker", None)
        row["finished_at"] = time.time()
        atomic_json(directory / "run.json", row)
        os.close(lock_fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("execute", "status", "start", "resume", "replay", "cancel"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args()
    if args.action == "execute":
        if args.lock_fd is None: parser.error("execute requires an inherited GPU lock")
        execute(args.directory, args.lock_fd)
    elif args.action == "replay": print(replay(args.directory))
    elif args.action == "start": print(launch(args.directory))
    elif args.action == "resume": print(launch(args.directory, resume=True))
    elif args.action == "cancel": cancel(args.directory)
    else: print(json.dumps(status(args.directory), indent=2))


if __name__ == "__main__": main()
