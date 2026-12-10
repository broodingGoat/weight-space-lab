"""Saved captures must be source-bound before a read-only UI can display them."""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from weight_space_lab.identity import canonical, digest
from weight_space_lab.inspection import attach_traces, read_inspection, CHECKS, FIELDS
from weight_space_lab.projects import ProjectStore
from weight_space_lab.web_app import EvidenceApplication


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = ProjectStore(self.root / "workspace")
        directory = self.store.directory("fixture")
        directory.mkdir(parents=True)
        measurement = b'{"frozen":true}\n'
        self.project = {"schema_version": 1, "id": "fixture", "mode": "imported_read_only",
            "source": {"measurement_sha256": digest(measurement)},
            "candidates": [{"id": "parent", "weight_sha256": "p-hash", "parent_id": None},
                           {"id": "edited", "weight_sha256": "c-hash", "parent_id": "parent"}],
            "tasks": [{"id": "task-a", "declared_split": "tuning"}]}
        observations = [{"candidate_id": cid, "task_id": "task-a", "run_id": cid + "-response",
            "input_token_ids": [10, 20], "generated_token_ids": [30]} for cid in ("parent", "edited")]
        files = {"project.json": canonical(self.project), "observations.json": canonical(observations), "measurement.json": measurement}
        for name, body in files.items():
            (directory / name).write_bytes(body)
        (directory / "import-receipt.json").write_bytes(canonical({"schema_version": 1, "project_id": "fixture",
            "files": {name: digest(body) for name, body in files.items()}}))
        sources = {role: {"candidate_id": cid, "files": {"adapter_model.safetensors": sha},
                         "response_run_id": cid + "-response", "first_token_id": 30}
                   for role, cid, sha in [("parent", "parent", "p-hash"), ("candidate", "edited", "c-hash")]}
        self.request = {"kind": "candidate-trace", "task_id": "task-a", "parent_run_id": "original-trial",
            "trace_plan": {"sources": sources, "input_token_ids": [10, 20], "positions": [1],
                           "capture_layers": [4], "continuation": "prompt", "continuation_tokens": 0}}
        self.trace = {"plan": self.request["trace_plan"], "status": "complete", "engine": "nnsight", "engine_version": "test",
            "controls": {name: {"passed": True} for name in CHECKS}, "scales_restored": True,
            "weight_files_modified": False, "activation_patching": False, "base_layers_bypassed": False,
            "labels": {"parent": "parent", "candidate": "edited"}, "tokens": [{"position": 1, "token_id": 20, "text": "x"}],
            "rows": [{"layer": 4, "kind": kind, "module_path": "model.layers.4." + kind, **{field: [.2] for field in FIELDS}}
                     for kind in ("attention", "mlp", "residual")], "interpretation": "Observational", "elapsed_seconds": 1.2}
        self.state = {"id": "capture-one", "kind": "candidate-trace", "status": "complete", "title": "A capture"}

    def descriptor(self):
        sources = {}
        for key, record in [("request", self.request), ("trace", self.trace), ("state", self.state)]:
            body = canonical(record)
            (self.root / (key + ".json")).write_bytes(body)
            sources[key] = {"path": key + ".json", "sha256": digest(body)}
        text = 'schema_version = 1\nproject_id = "fixture"\nsource_root = "."\n'
        text += f'measurement_sha256 = "{self.project["source"]["measurement_sha256"]}"\n[[traces]]\nid = "capture-one"\n'
        for key, source in sources.items():
            text += f'[traces.{key}]\npath = "{source["path"]}"\nsha256 = "{source["sha256"]}"\n'
        path = self.root / "descriptor.toml"
        path.write_text(text)
        return path

    def test_attachment_is_idempotent_read_only_and_survives_source_removal(self):
        snapshot_dir = self.store.directory("fixture")
        before = {path.name: path.read_bytes() for path in snapshot_dir.iterdir()}
        descriptor = self.descriptor()
        self.assertEqual(attach_traces(descriptor, self.store), ["capture-one"])
        attach_traces(descriptor, self.store)
        for key in ("request", "trace", "state"):
            (self.root / (key + ".json")).unlink()
        report = read_inspection(self.store, self.store.load("fixture"))
        self.assertEqual(report["traces"][0]["capture_layers"], [4])
        self.assertEqual(report["traces"][0]["input_token_count"], 2)
        self.assertFalse(report["generation_performed"])
        self.assertEqual(before, {path.name: path.read_bytes() for path in snapshot_dir.iterdir()})

    def test_rejects_wrong_artifact_prompt_token_controls_and_partial_capture(self):
        original = copy.deepcopy(self.trace)
        changes = [lambda t: t["labels"].update(candidate="parent"),
            lambda t: t["tokens"][0].update(token_id=99),
            lambda t: t["controls"][CHECKS[0]].update(passed=False),
            lambda t: t["rows"].pop(), lambda t: t["rows"][0].update(relative_l2=[]),
            lambda t: t.update(activation_patching=True),
            lambda t: t["plan"]["sources"]["candidate"]["files"].update(**{"adapter_model.safetensors": "other"})]
        for change in changes:
            self.trace = copy.deepcopy(original)
            change(self.trace)
            with self.subTest(change=change), self.assertRaises(ValueError):
                attach_traces(self.descriptor(), self.store)
        self.assertFalse((self.store.workspace / "saved-traces").exists())

    def test_pinned_file_tampering_and_attachment_tampering_fail_closed(self):
        descriptor = self.descriptor()
        (self.root / "trace.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            attach_traces(descriptor, self.store)
        attach_traces(self.descriptor(), self.store)
        path = self.store.workspace / "saved-traces/fixture/capture-one.json"
        envelope = json.loads(path.read_text())
        envelope["payload"]["sources"]["trace"]["content"] = "{}"
        envelope["sha256"] = digest(canonical(envelope["payload"]))
        path.write_bytes(canonical(envelope))
        with self.assertRaisesRegex(ValueError, "source hash"):
            read_inspection(self.store, self.store.load("fixture"))

    def test_missing_capture_has_no_write_side_effect_and_routes_require_token(self):
        self.assertEqual(read_inspection(self.store, self.store.load("fixture"))["traces"], [])
        self.assertFalse((self.store.workspace / "saved-traces").exists())
        app = EvidenceApplication(self.store, token="test", prefix="/workbench")
        headers = {"Host": "localhost:8765", "X-Lab-Token": "test"}
        for path in ("desk", "desk.mjs", "desk-views.mjs", "desk-model.mjs", "desk.css"):
            response = app.dispatch("GET", "/workbench/" + path, headers, 8765)
            self.assertEqual(response.status, 200)
            self.assertNotIn(b"__LAB_TOKEN__", response.body)
        url = "/workbench/api/projects/fixture/inspection"
        self.assertEqual(app.dispatch("GET", url, headers, 8765).status, 200)
        self.assertEqual(app.dispatch("GET", url, {"Host": headers["Host"]}, 8765).status, 403)
        self.assertEqual(app.dispatch("POST", url, headers, 8765).status, 405)

    def test_trace_destination_symlink_is_rejected(self):
        (self.store.workspace / "saved-traces").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "redirect"):
            attach_traces(self.descriptor(), self.store)


class ExistingSavedTraceTests(unittest.TestCase):
    def test_project_one_captures_match_immutable_import_without_tensor_access(self):
        root = Path(__file__).resolve().parents[1]
        source = root / "workspaces/projects/qwen-adapter-repair"
        if not source.exists():
            self.skipTest("Local evidence is not available; synthetic validation still runs")
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary))
            shutil.copytree(source, store.directory("qwen-adapter-repair"))
            attach_traces(root / "examples/qwen-adapter-repair/saved-traces.toml", store)
            traces = read_inspection(store, store.load("qwen-adapter-repair"))["traces"]
            self.assertEqual(len(traces), 2)
            self.assertEqual({trace["task_id"] for trace in traces}, {"coding-01"})
            self.assertEqual({trace["input_token_count"] for trace in traces}, {54})


if __name__ == "__main__":
    unittest.main()
