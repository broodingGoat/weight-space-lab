"""Project integrity and read-only HTTP policy, without a listener or model imports."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Keep legacy test discovery usable before installing the new console entry point.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weight_space_lab.identity import canonical, digest, read_json
from weight_space_lab.projects import ProjectStore, ReadOnlyProjectError, writable_workspace
from weight_space_lab.web_app import EvidenceApplication, CSP


class ProjectStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name) / "workspace"
        self.store = ProjectStore(self.workspace)
        self.project_id = "fixture-project"

    def fixture(self):
        directory = self.store.directory(self.project_id)
        directory.mkdir(parents=True)
        measurement = b'{"result": 0.12345678901234567}\n'
        project = {"schema_version": 1, "id": self.project_id, "mode": "imported_read_only",
                   "title": "Fixture", "goal": "Inspect", "experiment_id": "saved-trial",
                   "tasks": [{"id": "task-a"}], "source": {"measurement_sha256": digest(measurement)}}
        observations = [{"task_id": "task-a", "candidate_id": "edit-a", "raw_response": "<script>data</script>"}]
        files = {"project.json": canonical(project), "measurement.json": measurement,
                 "observations.json": canonical(observations)}
        for name, body in files.items():
            (directory / name).write_bytes(body)
        receipt = {"schema_version": 1, "project_id": self.project_id,
                   "files": {name: digest(body) for name, body in files.items()}}
        (directory / "import-receipt.json").write_bytes(canonical(receipt))
        return directory

    def test_empty_reader_does_not_create_workspace(self):
        self.assertEqual(self.store.list_projects(), [])
        self.assertFalse(self.workspace.exists())

    def test_reads_without_original_paths_and_rejects_any_mutation(self):
        self.fixture()
        snapshot = self.store.load(self.project_id)
        self.assertEqual(snapshot.task("task-a")["observations"][0]["raw_response"], "<script>data</script>")
        self.assertEqual(self.store.list_projects()[0]["title"], "Fixture")
        with self.assertRaises(KeyError):
            snapshot.task("not-in-this-project")
        for action in ("start", "resume", "apply_edit", "change incumbent", "save task"):
            with self.subTest(action=action), self.assertRaises(ReadOnlyProjectError):
                snapshot.require_mutable(action)

    def test_tampered_snapshot_fails_before_results_are_exposed(self):
        directory = self.fixture()
        (directory / "observations.json").write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.store.load(self.project_id)

    def test_receipt_cannot_introduce_arbitrary_files_or_writable_mode(self):
        directory = self.fixture()
        receipt = read_json((directory / "import-receipt.json").read_bytes())
        receipt["files"]["../other"] = "hash"
        (directory / "import-receipt.json").write_bytes(canonical(receipt))
        with self.assertRaisesRegex(ValueError, "exactly"):
            self.store.load(self.project_id)
        receipt["files"].pop("../other")
        project = read_json((directory / "project.json").read_bytes())
        project["mode"] = "writable"
        body = canonical(project)
        (directory / "project.json").write_bytes(body)
        receipt["files"]["project.json"] = digest(body)
        (directory / "import-receipt.json").write_bytes(canonical(receipt))
        with self.assertRaisesRegex(ValueError, "writable"):
            self.store.load(self.project_id)

    def test_rejects_paths_aliases_and_ambiguous_json(self):
        for name in ("runs", "weights", "measurements", "config.local.toml"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                writable_workspace(Path(self.tmp.name) / name)
        alias = Path(self.tmp.name) / "alias"
        restricted = Path(self.tmp.name) / "weights"
        restricted.mkdir()
        alias.symlink_to(restricted, target_is_directory=True)
        with self.assertRaises(ValueError):
            ProjectStore(alias)
        for value in ('{"x": 1, "x": 2}', '{"x": NaN}'):
            with self.assertRaises(ValueError):
                read_json(value.encode())
        with self.assertRaises(ValueError):
            self.store.directory("../../elsewhere")

    def test_application_preserves_host_token_origin_and_read_only_boundary(self):
        self.fixture()
        app = EvidenceApplication(self.store, token="test-token", prefix="/workbench")
        headers = {"Host": "127.0.0.1:8765", "X-Lab-Token": "test-token"}
        root = app.dispatch("GET", "/workbench/", headers, 8765)
        self.assertEqual(root.status, 200)
        self.assertIn(b'type="module"', root.body)
        self.assertIn(b'/workbench/app.mjs', root.body)
        self.assertNotIn(b"__LAB_TOKEN__", root.body)
        self.assertIn("frame-ancestors 'none'", CSP)
        for path in ("/workbench/api/projects", f"/workbench/api/projects/{self.project_id}",
                     f"/workbench/api/projects/{self.project_id}/tasks/task-a"):
            self.assertEqual(app.dispatch("GET", path, headers, 8765).status, 200)
            self.assertEqual(app.dispatch("GET", path, {"Host": headers["Host"]}, 8765).status, 403)
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            for path in ("/workbench/api/start", "/workbench/api/resume", "/workbench/api/edit"):
                self.assertEqual(app.dispatch(method, path, headers, 8765).status, 405)
        self.assertEqual(app.dispatch("GET", "/workbench/api/projects", {**headers, "Host": "evil.example"}, 8765).status, 403)
        self.assertEqual(app.dispatch("POST", "/workbench/api/start", {**headers, "Origin": "http://evil.example"}, 8765).status, 403)
        self.assertEqual(app.dispatch("GET", "/workbench/../../pyproject.toml", headers, 8765).status, 404)

    def test_legacy_mount_uses_evidence_service_not_worker(self):
        from tool.server import Lab
        from types import SimpleNamespace
        self.fixture()
        lab = SimpleNamespace(config_path=self.workspace.parent / "config.toml", token="test-token")
        with patch("weight_space_lab.projects.ProjectStore", return_value=self.store):
            result = Lab.evidence_response(lab, "GET", "/workbench/api/projects",
                {"Host": "localhost:8765", "X-Lab-Token": "test-token"}, 8765)
        self.assertEqual(result.status, 200)
        self.assertEqual(json.loads(result.body)["projects"][0]["id"], self.project_id)


if __name__ == "__main__":
    unittest.main()
