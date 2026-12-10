"""Saved target → preview → separate plan, with no inference or HTTP calls."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weight_space_lab.comparisons import compare_candidate
from weight_space_lab.context import attach_context
from weight_space_lab.drafts import list_drafts, plan_draft, preview_draft, read_draft, save_draft
from weight_space_lab.identity import canonical, digest
from weight_space_lab.projects import ProjectStore
from weight_space_lab.web_app import EvidenceApplication, read_request_body


class DraftAndComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root / "workspace")
        self.directory = self.store.directory("fixture")
        self.directory.mkdir(parents=True)
        measurement = b'{"result": "immutable"}\n'
        tasks = [{"id": name, "prompt": {"title": name}, "declared_split": split, "evidence_status": "reused"}
                 for name, split in (("task-a", "tuning"), ("task-b", "check"))]
        candidates = [{"id": name, "label": name, "weight_sha256": None if name == "base" else digest(name.encode()),
                       "parent_id": "parent" if name == "edited" else None,
                       "specification": {"operator": "scale_lora_B"} if name == "edited" else None}
                      for name in ("base", "parent", "edited")]
        project = {"schema_version": 1, "id": "fixture", "mode": "imported_read_only", "tasks": tasks,
                   "source": {"measurement_sha256": digest(measurement)}, "candidates": candidates,
                   "scalar_baseline_id": "parent", "reference_candidate_id": "base", "caveats": ["Check reused"],
                   "splits": {"tuning": {"task_ids": ["task-a"], "evidence_status": "used_for_selection"},
                              "check": {"task_ids": ["task-b"], "evidence_status": "reused_and_used_in_acceptance"}}}
        observations = [{"candidate_id": candidate, "task_id": task, "functional_pass": not(candidate == "edited" and task == "task-b"),
                         "strict_pass": candidate == "base", "format_pass": candidate == "base", "cases": [],
                         "raw_response": f"<script>text only</script> {candidate} {task}", "score_file_sha256": digest((candidate + task).encode())}
                        for candidate in ("base", "parent", "edited") for task in ("task-a", "task-b")]
        files = {"project.json": canonical(project), "observations.json": canonical(observations), "measurement.json": measurement}
        for name, body in files.items():
            (self.directory / name).write_bytes(body)
        (self.directory / "import-receipt.json").write_bytes(canonical({"schema_version": 1, "project_id": "fixture",
            "files": {name: digest(body) for name, body in files.items()}}))
        report = canonical({"rows": [{"layer": 4, "projection": "down_proj", "operation": "adapter_off", "gain": 0.25}]})
        (self.root / "report.json").write_bytes(report)
        config = {"schema_version": 1, "project_id": "fixture", "measurement_sha256": digest(measurement), "source_root": ".",
                  "sources": {"screen": {"path": "report.json", "sha256": digest(report), "kind": "json"}}, "candidates": {},
                  "investigations": [{"id": "screen", "title": "Target screen", "source_ids": ["screen"], "tables": [{
                      "source_id": "screen", "pointer": "/rows", "columns": [{"label": "Gain", "pointer": "/gain"}],
                      "target": {"layers": "/layer", "projections": "/projection"}}]}]}
        descriptor = self.root / "context.json"
        descriptor.write_bytes(canonical(config))
        attach_context(descriptor, self.store)
        self.request = {"target": {"investigation_id": "screen", "table_index": 0, "row_index": 0},
                        "parent_id": "parent", "title": "Try a smaller update", "rationale": "The saved switch improved the probe.",
                        "layers": [4], "projections": ["down_proj"], "multiplier": 0.5, "selection_metric": "strict_pass"}
        self.app = EvidenceApplication(self.store, token="session", prefix="/workbench")
        self.headers = {"Host": "localhost:8765", "X-Lab-Token": "session", "Origin": "http://localhost:8765"}

    def dispatch(self, suffix, body, headers=None):
        return self.app.dispatch("POST", "/workbench/api/projects/fixture/drafts/" + suffix,
                                 self.headers if headers is None else headers, 8765, canonical(body))

    def test_preview_has_no_write_effect_and_pins_actual_evidence(self):
        before = {str(path): path.read_bytes() for path in self.store.workspace.rglob("*") if path.is_file()}
        plan = plan_draft(self.store, "fixture", self.request)
        self.assertEqual(plan["target"]["selector"], {"layers": [4], "projections": ["down_proj"]})
        self.assertEqual(plan["planned_module_count"], 1)
        self.assertFalse(plan["module_count_verified"])
        self.assertFalse(plan["evaluation_plan"]["holdout_access"])
        self.assertFalse(plan["execution_supported"])
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.store.workspace.rglob("*") if path.is_file()})

    def test_save_requires_exact_preview_and_is_immutable_and_idempotent(self):
        preview = preview_draft(self.store, "fixture", self.request, "session")
        changed = {**self.request, "multiplier": 0.25}
        for request, token, secret in ((changed, preview["plan_token"], "session"), (self.request, "bad", "session"),
                                       (self.request, preview["plan_token"], "new-session")):
            with self.assertRaisesRegex(ValueError, "preview"):
                save_draft(self.store, "fixture", request, token, secret)
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        saved = save_draft(self.store, "fixture", self.request, preview["plan_token"], "session")
        self.assertEqual(saved, save_draft(self.store, "fixture", self.request, preview["plan_token"], "session"))
        self.assertEqual(saved, read_draft(self.store, saved["id"]))
        self.assertEqual(list_drafts(self.store, "fixture")[0]["id"], saved["id"])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.directory.iterdir()})

    def test_invalid_scope_parent_or_target_is_refused(self):
        changes = [{"parent_id": "base"}, {"parent_id": "missing"}, {"layers": []}, {"layers": [-1]}, {"layers": [4, 4]},
                   {"layers": [True]}, {"projections": ["made_up"]}, {"projections": ["down_proj", "down_proj"]},
                   {"multiplier": 1}, {"multiplier": -0.1}, {"multiplier": float("nan")}, {"rationale": ""},
                   {"selection_metric": "privacy"}, {"target": {"investigation_id": "screen", "table_index": -1, "row_index": 0}},
                   {"target": {"investigation_id": "screen", "table_index": 0, "row_index": 5}},
                   {"target": {"investigation_id": "other", "table_index": 0, "row_index": 0}}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan_draft(self.store, "fixture", {**self.request, **change})

    def test_refuses_an_improvement_objective_already_at_its_ceiling(self):
        path = self.directory / "project.json"
        project = json.loads(path.read_bytes())
        next(item for item in project["candidates"] if item["id"] == "parent")["metrics"] = {"tuning": {"functional": 1, "strict": 0}}
        path.write_bytes(canonical(project))
        receipt_path = self.directory / "import-receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        receipt["files"]["project.json"] = digest(path.read_bytes())
        receipt_path.write_bytes(canonical(receipt))
        with self.assertRaisesRegex(ValueError, "already passes every tuning task"):
            plan_draft(self.store, "fixture", {**self.request, "selection_metric": "functional_pass"})
        self.assertEqual(plan_draft(self.store, "fixture", self.request)["status"], "unexecuted")

    def test_saved_document_integrity_and_path_scope(self):
        preview = preview_draft(self.store, "fixture", self.request, "session")
        saved = save_draft(self.store, "fixture", self.request, preview["plan_token"], "session")
        path = self.store.workspace / "intervention-drafts" / (saved["id"] + ".json")
        value = json.loads(path.read_bytes())
        value["plan"]["title"] = "Tampered"
        path.write_bytes(canonical(value))
        with self.assertRaisesRegex(ValueError, "identity changed"):
            read_draft(self.store, saved["id"])
        with self.assertRaises(ValueError):
            read_draft(self.store, "../../outside")

    def test_browser_boundary_and_preview_save_roundtrip(self):
        for headers in ({"Host": "localhost:8765"}, {**self.headers, "Host": "evil.example"},
                        {**self.headers, "Origin": "https://evil.example"}):
            self.assertEqual(self.dispatch("preview", self.request, headers).status, 403)
        preview = self.dispatch("preview", self.request)
        self.assertEqual(preview.status, 200)
        value = json.loads(preview.body)
        saved = self.dispatch("save", {"request": self.request, "plan_token": value["plan_token"]})
        self.assertEqual(saved.status, 201)
        draft_id = json.loads(saved.body)["id"]
        result = self.app.dispatch("GET", "/workbench/api/drafts/" + draft_id, self.headers, 8765)
        self.assertEqual(result.status, 200)
        self.assertEqual(self.app.dispatch("POST", "/workbench/api/start", self.headers, 8765, b"{}").status, 405)
        self.assertEqual(self.dispatch("save", {"request": self.request, "plan_token": "bad"}).status, 400)

    def test_body_reader_is_bounded_and_consistent(self):
        self.assertEqual(read_request_body(io.BytesIO(b"{}"), {"Content-Length": "2", "Content-Type": "application/json"}), b"{}")
        for headers in ({"Content-Length": "100001"}, {"Content-Length": "-1"}, {"Content-Length": "2", "Content-Type": "text/plain"},
                        {"Content-Length": "2", "Content-Type": "application/json", "Transfer-Encoding": "chunked"}):
            with self.assertRaises(ValueError):
                read_request_body(io.BytesIO(b"{}"), headers)

    def test_legacy_mount_forwards_body_and_rejects_session_before_reading(self):
        from types import SimpleNamespace
        from tool.server import handler
        lab = SimpleNamespace(token="session", evidence_response=self.app.dispatch)
        request = object.__new__(handler(lab))
        request.path = "/workbench/api/projects/fixture/drafts/preview"
        payload = canonical(self.request)
        request.headers = {**self.headers, "Content-Type": "application/json", "Content-Length": str(len(payload))}
        request.server = SimpleNamespace(server_port=8765)
        request.rfile = io.BytesIO(payload)
        sent = []
        request.send_bytes = lambda status, body, mime: sent.append((status, body))
        request.do_POST()
        self.assertEqual(sent[-1][0], 200)
        self.assertIn("plan_token", json.loads(sent[-1][1]))
        request.headers = {**request.headers, "X-Lab-Token": "wrong"}
        request.rfile = io.BytesIO(payload)
        request.do_POST()
        self.assertEqual(sent[-1][0], 403)
        self.assertEqual(request.rfile.tell(), 0)

    def test_draft_storage_cannot_redirect_and_project_changes_invalidate_preview(self):
        preview = preview_draft(self.store, "fixture", self.request, "session")
        (self.store.workspace / "intervention-drafts").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "redirect"):
            save_draft(self.store, "fixture", self.request, preview["plan_token"], "session")
        (self.directory / "observations.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            save_draft(self.store, "fixture", self.request, preview["plan_token"], "session")

    def test_comparison_identifies_regression_and_keeps_split_labels(self):
        result = compare_candidate(self.store.load("fixture"), "edited")
        self.assertEqual([row["role"] for row in result["comparisons"]], ["Parent · Pinned scalar baseline"])
        comparison = result["comparisons"][0]
        self.assertEqual(comparison["regressions"], 1)
        self.assertEqual(comparison["splits"]["check"]["functional"]["delta"], -1)
        self.assertEqual(comparison["tasks"][1]["metrics"]["functional"]["change"], "regression")
        self.assertEqual(comparison["tasks"][1]["evidence_status"], "reused")
        self.assertIn("<script>", comparison["tasks"][1]["after_response"])

    def test_missing_measurement_is_not_a_zero_or_an_improvement(self):
        snapshot = self.store.load("fixture")
        snapshot.observations[:] = [row for row in snapshot.observations if not (row["candidate_id"] == "parent" and row["task_id"] == "task-b")]
        comparison = compare_candidate(snapshot, "edited")["comparisons"][0]
        self.assertIsNone(comparison["splits"]["check"]["functional"]["delta"])
        self.assertIsNone(comparison["splits"]["check"]["functional"]["before"])
        self.assertEqual(comparison["splits"]["check"]["functional"]["measured_pairs"], 0)
        self.assertEqual(comparison["tasks"][1]["metrics"]["functional"]["change"], "unmeasured")
