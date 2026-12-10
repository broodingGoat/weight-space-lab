"""Evidence review plus explicit preview/start for separately frozen execution jobs."""
from __future__ import annotations

import hmac
import json
import secrets
from dataclasses import dataclass
from importlib.resources import files
from typing import BinaryIO, Mapping
from urllib.parse import unquote, urlsplit

from .projects import ProjectStore, ReadOnlyProjectError
from .identity import read_json

CSP = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
ASSETS = {"/execution.mjs": "text/javascript","/app.mjs": "text/javascript", "/views.mjs": "text/javascript",
          "/desk.mjs": "text/javascript", "/desk-views.mjs": "text/javascript", "/desk-model.mjs": "text/javascript", "/desk.css": "text/css",
          "/model.mjs": "text/javascript", "/context.mjs": "text/javascript", "/actions.mjs": "text/javascript", "/probe-jobs.mjs": "text/javascript", "/reading-guide.mjs": "text/javascript", "/style.css": "text/css"}


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    content_type: str = "application/json; charset=utf-8"


def json_response(value: object, status: int = 200) -> Response:
    return Response(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def read_request_body(stream: BinaryIO, headers: Mapping[str, str]) -> bytes:
    """Bound draft requests consistently in both browser entry points."""
    length = int(headers.get("Content-Length", "0"))
    if not 0 < length <= 100_000 or headers.get("Transfer-Encoding"):
        raise ValueError("Request body must be 1–100,000 bytes with Content-Length")
    if headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
        raise ValueError("Draft requests require application/json")
    body = stream.read(length)
    if len(body) != length:
        raise ValueError("Incomplete request body")
    return body


class EvidenceApplication:
    def __init__(self, store: ProjectStore, *, token: str | None = None, prefix: str = ""):
        self.store = store
        self.token = token or secrets.token_urlsafe(32)
        self.prefix = prefix.rstrip("/")
        if self.prefix and self.prefix != "/workbench":
            raise ValueError("Unsupported application mount")

    def dispatch(self, method: str, url: str, headers: Mapping[str, str], port: int, body: bytes = b"") -> Response:
        """Keep HTTP policy testable without network requests or a running server."""
        local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if headers.get("Host") not in local_hosts:
            return json_response({"error": "Invalid local host"}, 403)
        path = urlsplit(url).path
        if self.prefix and not (path == self.prefix or path.startswith(self.prefix + "/")):
            return json_response({"error": "Not found"}, 404)
        path = path[len(self.prefix):] or "/"
        if method == "GET" and (path in {"/", "/desk"} or path in ASSETS):
            resource = "index.html" if path == "/" else "desk.html" if path == "/desk" else path.removeprefix("/")
            body = files("weight_space_lab").joinpath("web", resource).read_bytes()
            if path in {"/", "/desk"}:
                body = body.replace(b"__LAB_TOKEN__", self.token.encode())
                body = body.replace(b"__LAB_BASE__", self.prefix.encode())
            mime = "text/html" if path in {"/", "/desk"} else ASSETS[path]
            return Response(200, body, mime + "; charset=utf-8")
        if not hmac.compare_digest(headers.get("X-Lab-Token", ""), self.token):
            return json_response({"error": "Missing local session token; reload the app"}, 403)
        origin = headers.get("Origin")
        if origin and origin not in {"http://" + host for host in local_hosts}:
            return json_response({"error": "Cross-origin request rejected"}, 403)
        parts = path.strip("/").split("/")
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "execution"]:
            try:
                from . import execution
                payload = read_json(body)
                job = execution.directory(self.store.workspace, unquote(parts[2]))
                if parts[3] == "preview" and payload == {}:
                    return json_response(execution.preview(job, self.token))
                if parts[3] in {"start", "resume", "cancel"} and isinstance(payload, dict) and set(payload) == {"plan_token"}:
                    return json_response(execution.action(job, parts[3], payload["plan_token"], self.token), 202)
                raise ValueError("Preview first; execution actions accept only its plan token")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return json_response({"error": str(exc)}, 400)
        if (method == "POST" and len(parts) == 5 and parts[:2] == ["api", "probe-jobs"]
                and parts[3] == "interpretation" and parts[4] in {"preview", "run"}):
            try:
                if not 0 < len(body) <= 100_000:
                    raise ValueError("Interpretation request must be 1–100,000 bytes")
                from .probe_jobs import read_probe_job
                from .interpreter import preview, run
                payload = read_json(body)
                job = read_probe_job(self.store, unquote(parts[2]))
                if parts[4] == "preview":
                    if payload != {}:
                        raise ValueError("Preview takes no external context or prompts")
                    return json_response(preview(self.store, job, self.token))
                if not isinstance(payload, dict) or set(payload) != {"plan_token"}:
                    raise ValueError("Run requires the preview token only")
                return json_response(run(self.store, job, payload["plan_token"], self.token), 201)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return json_response({"error": str(exc)}, 400)
        if (method == "POST" and len(parts) == 5 and parts[:2] == ["api", "projects"]
                and parts[3] == "drafts" and parts[4] in {"preview", "save"}):
            try:
                if not 0 < len(body) <= 100_000:
                    raise ValueError("Draft body must be 1–100,000 bytes")
                from .drafts import preview_draft, save_draft
                request = read_json(body)
                if parts[4] == "preview":
                    return json_response(preview_draft(self.store, unquote(parts[2]), request, self.token))
                if not isinstance(request, dict) or set(request) != {"request", "plan_token"}:
                    raise ValueError("Save requires the previewed request and plan_token")
                return json_response(save_draft(self.store, unquote(parts[2]), request["request"], request["plan_token"], self.token), 201)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return json_response({"error": str(exc)}, 400)
        # Drafts are separate documents. No route can mutate an imported project,
        # mutate frozen evidence. Only separately prepared execution jobs can run.
        if method != "GET":
            return json_response({"error": "Imported evidence is read-only; execution and edits are disabled"}, 405)
        try:
            if parts[:2] == ["api", "execution"]:
                from . import execution
                if len(parts) == 2:
                    return json_response({"jobs": execution.list_jobs(self.store.workspace)})
                if len(parts) == 3:
                    return json_response(execution.report(execution.directory(self.store.workspace, unquote(parts[2]))))
            if parts[:2] == ["api", "probe-jobs"]:
                from .probe_jobs import list_probe_jobs, read_probe_job
                if len(parts) == 2:
                    return json_response({"jobs": list_probe_jobs(self.store)})
                if len(parts) == 3:
                    return json_response(read_probe_job(self.store, unquote(parts[2])))
            if len(parts) == 3 and parts[:2] == ["api", "drafts"]:
                from .drafts import read_draft
                return json_response(read_draft(self.store, unquote(parts[2])))
            if parts[:2] == ["api", "experiments"]:
                from .experiments import TrialStore
                from .reports import report
                store = TrialStore(self.store.workspace)
                if len(parts) == 2:
                    return json_response({"experiments": store.list_experiments()})
                if len(parts) == 3:
                    return json_response(report(store, unquote(parts[2])))
            if parts == ["api", "projects"]:
                return json_response({"projects": self.store.list_projects()})
            if len(parts) >= 3 and parts[:2] == ["api", "projects"]:
                snapshot = self.store.load(unquote(parts[2]))
                if len(parts) == 3:
                    from .context import load_context
                    return json_response({**snapshot.project, "context": load_context(self.store, snapshot)})
                if len(parts) == 4 and parts[3] == "evidence":
                    return json_response({"measurement": snapshot.measurement, "receipt": snapshot.receipt})
                if len(parts) == 4 and parts[3] == "inspection":
                    from .inspection import read_inspection
                    return json_response(read_inspection(self.store, snapshot))
                if len(parts) == 4 and parts[3] == "drafts":
                    from .drafts import list_drafts
                    return json_response({"drafts": list_drafts(self.store, snapshot.project["id"])})
                if len(parts) == 5 and parts[3] == "comparisons":
                    from .comparisons import compare_candidate
                    return json_response(compare_candidate(snapshot, unquote(parts[4])))
                if len(parts) == 5 and parts[3] == "tasks":
                    return json_response(snapshot.task(unquote(parts[4])))
            return json_response({"error": "Not found"}, 404)
        except (FileNotFoundError, KeyError):
            return json_response({"error": "Imported project or development evidence not found"}, 404)
        except (ValueError, ReadOnlyProjectError) as exc:
            return json_response({"error": str(exc)}, 400)


def serve(store: ProjectStore, port: int = 8765) -> None:
    """Own only the canonical loopback listener; never fall back to another port."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    application = EvidenceApplication(store)

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self) -> None:
            body = b""
            # Reject forbidden sessions before reading any request payload.
            rejected = application.dispatch("POST", self.path, self.headers, self.server.server_port) if self.command == "POST" else None
            if rejected and rejected.status in {403, 405}:
                self.close_connection = True
                result = rejected
            else:
                try:
                    if self.command == "POST":
                        body = read_request_body(self.rfile, self.headers)
                    result = application.dispatch(self.command, self.path, self.headers, self.server.server_port, body)
                except ValueError as exc:
                    result = json_response({"error": str(exc)}, 400)
            self.send_response(result.status)
            self.send_header("Content-Type", result.content_type)
            self.send_header("Content-Length", str(len(result.body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.end_headers()
            self.wfile.write(result.body)

        do_GET = handle_request
        do_POST = handle_request
        do_PUT = handle_request
        do_PATCH = handle_request
        do_DELETE = handle_request

        def log_message(self, format: str, *args: object) -> None:
            # Evidence text and authorization tokens do not belong in access logs.
            return

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        raise ValueError(f"Cannot bind port {port}. Use the existing app's /workbench/ view, or stop it before starting lab serve.") from exc
    print(f"Weight Space Lab · saved evidence: http://127.0.0.1:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
