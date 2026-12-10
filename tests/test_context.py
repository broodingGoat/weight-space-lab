"""Traceability integrity without model imports, listeners or frozen-evidence writes."""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weight_space_lab.context import attach_context, load_context
from weight_space_lab.identity import canonical, digest
from weight_space_lab.projects import ProjectStore
from weight_space_lab.web_app import EvidenceApplication


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root / "workspace")
        directory = self.store.directory("fixture")
        directory.mkdir(parents=True)
        program = b"print('display only; must never execute')\n"
        (self.root / "edit.py").write_bytes(program)
        evidence = canonical({"rows": [{"layer": 4, "projection": "down_proj", "gain": 0.125}]})
        (self.root / "evidence.json").write_bytes(evidence)
        measurement = b'{"preserve": "exact bytes"}\n'
        project = {"schema_version": 1, "id": "fixture", "mode": "imported_read_only",
                   "source": {"measurement_sha256": digest(measurement)},
                   "candidates": [{"id": "edited", "weight_sha256": "adapter-hash", "specification": {
                       "provenance": {"edit_program_sha256": digest(program)}}}]}
        files = {"project.json": canonical(project), "observations.json": b"[]", "measurement.json": measurement}
        for name, body in files.items():
            (directory / name).write_bytes(body)
        (directory / "import-receipt.json").write_bytes(canonical({"schema_version": 1, "project_id": "fixture",
            "files": {name: digest(body) for name, body in files.items()}}))
        self.config = {"schema_version": 1, "project_id": "fixture", "measurement_sha256": digest(measurement),
            "source_root": ".", "sources": {
                "report": {"kind": "json", "path": "evidence.json", "sha256": digest(evidence)},
                "program": {"kind": "text", "path": "edit.py", "sha256": digest(program)}},
            "candidates": {"edited": {"weight_sha256": "adapter-hash", "source_ids": ["program"],
                "program_source_id": "program", "motivation_ids": ["screen"]}},
            "investigations": [{"id": "screen", "source_ids": ["report"], "tables": [{"source_id": "report",
                "pointer": "/rows", "columns": [{"label": "Gain", "pointer": "/gain"}],
                "target": {"layers": "/layer", "projections": "/projection"}}]}]}
        self.descriptor = self.root / "context.json"

    def attach(self, config=None):
        self.descriptor.write_bytes(canonical(config or self.config))
        return attach_context(self.descriptor, self.store)

    def test_idempotent_attachment_preserves_snapshot_and_works_without_sources(self):
        directory = self.store.directory("fixture")
        before = {path.name: path.read_bytes() for path in directory.iterdir()}
        path = self.attach()
        self.assertEqual(path, self.attach())
        (self.root / "evidence.json").unlink()
        (self.root / "edit.py").unlink()
        loaded = load_context(self.store, self.store.load("fixture"))
        self.assertEqual(loaded["investigations"][0]["tables"][0]["rows"], [[0.125]])
        self.assertEqual(before, {path.name: path.read_bytes() for path in directory.iterdir()})
        app = EvidenceApplication(self.store, token="test")
        result = app.dispatch("GET", "/api/projects/fixture", {"Host": "localhost:8765", "X-Lab-Token": "test"}, 8765)
        self.assertEqual(result.status, 200)
        self.assertEqual(json.loads(result.body)["context"]["candidates"]["edited"]["program_source_id"], "program")

    def test_refuses_stale_source_and_does_not_publish(self):
        (self.root / "evidence.json").write_text('{"rows": []}')
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.attach()
        self.assertFalse((self.store.workspace / "project-context").exists())

    def test_refuses_wrong_measurement_adapter_program_and_dangling_links(self):
        changes = [
            lambda value: value.update(measurement_sha256="other"),
            lambda value: value["candidates"]["edited"].update(weight_sha256="other"),
            lambda value: value["candidates"]["edited"].update(program_source_id="report"),
            lambda value: value["candidates"]["edited"].update(motivation_ids=["missing"]),
            lambda value: value["investigations"][0]["tables"][0]["columns"][0].update(pointer="/invented"),
        ]
        for change in changes:
            config = copy.deepcopy(self.config)
            change(config)
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.attach(config)

    def test_attached_context_cannot_be_overwritten_or_tampered(self):
        path = self.attach()
        config = copy.deepcopy(self.config)
        config["candidates"]["edited"]["operator"] = "different annotation"
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.attach(config)
        envelope = json.loads(path.read_bytes())
        envelope["payload"]["sources"]["report"]["content"] = '{"rows": []}'
        # Even when the outer checksum is recomputed, source identity must hold.
        envelope["sha256"] = digest(canonical(envelope["payload"]))
        path.write_bytes(canonical(envelope))
        with self.assertRaisesRegex(ValueError, "source hash"):
            load_context(self.store, self.store.load("fixture"))

    def test_refuses_source_escape_and_destination_symlink(self):
        config = copy.deepcopy(self.config)
        config["sources"]["report"]["path"] = "../outside.json"
        with self.assertRaisesRegex(ValueError, "source root"):
            self.attach(config)
        (self.store.workspace / "project-context").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "redirect"):
            self.attach()

    def test_absent_context_has_no_write_side_effect(self):
        self.assertIsNone(load_context(self.store, self.store.load("fixture")))
        self.assertFalse((self.store.workspace / "project-context").exists())


class SavedExampleContextTests(unittest.TestCase):
    def test_real_example_links_exact_programs_and_all_prior_screens(self):
        root = Path(__file__).resolve().parents[1]
        original = root / "workspaces/projects/qwen-adapter-repair"
        if not original.exists():
            self.skipTest("Local frozen import is absent; synthetic integrity coverage still runs")
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary))
            shutil.copytree(original, store.directory("qwen-adapter-repair"))
            attach_context(root / "examples/qwen-adapter-repair/investigations.json", store)
            snapshot = store.load("qwen-adapter-repair")
            context = load_context(store, snapshot)
            self.assertEqual(len(context["candidates"]), 7)
            functional = next(item for item in context["investigations"] if item["id"] == "functional-sweeps")
            self.assertEqual(len(functional["tables"][0]["rows"]), 18)
            formatting = next(item for item in context["investigations"] if item["id"] == "format-targets")
            self.assertEqual([len(table["rows"]) for table in formatting["tables"]], [27, 3, 72, 3])
            self.assertEqual(context["sources"]["format-program"]["sha256"], snapshot.project["candidates"][-1]["specification"]["provenance"]["edit_program_sha256"])
            self.assertEqual((original / "measurement.json").read_bytes(), (store.directory("qwen-adapter-repair") / "measurement.json").read_bytes())
