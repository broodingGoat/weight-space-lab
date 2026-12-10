"""Indexed probe evidence stays inside the workspace and binds its frozen plan."""
import json
import tempfile
import unittest
from pathlib import Path

from weight_space_lab.identity import canonical, digest
from weight_space_lab.probe_jobs import list_probe_jobs, read_probe_job
from weight_space_lab.projects import ProjectStore


class ProbeJobTests(unittest.TestCase):
    def test_empty_reader_has_no_write_side_effect(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary) / "absent")
            self.assertEqual(list_probe_jobs(store), [])
            self.assertFalse(store.workspace.exists())

    def test_read_progress_plan_hash_and_path_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary))
            directory = store.workspace / "probes" / "fixture"
            directory.mkdir(parents=True)
            plan = {"configuration": {"generation_allowed": False}, "contexts": {"task-a": {}}, "preservation": {"rows": 1, "clean_holdout": False}}
            (directory / "strict-repair-plan.json").write_bytes(canonical(plan))
            (directory / "request.json").write_bytes(canonical({"kind": "strict-probe", "strict_plan": plan}))
            (directory / "run.json").write_bytes(canonical({"title": "Probe", "status": "running"}))
            (directory / "progress.json").write_bytes(canonical({"stage": "Measuring"}))
            index = store.workspace / "probe-index" / "fixture.json"
            index.parent.mkdir()
            value = {"relative_directory": "probes/fixture", "plan_sha256": digest((directory / "strict-repair-plan.json").read_bytes())}
            index.write_bytes(canonical(value))
            self.assertEqual(read_probe_job(store, "fixture")["progress"]["stage"], "Measuring")
            self.assertEqual(list_probe_jobs(store)[0]["status"], "running")
            self.assertEqual(read_probe_job(store, "fixture")["task_count"], 1)
            (directory / "strict-repair-plan.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "plan changed"):
                read_probe_job(store, "fixture")
            value["relative_directory"] = "../outside/fixture"
            index.write_bytes(canonical(value))
            with self.assertRaisesRegex(ValueError, "inside its workspace"):
                read_probe_job(store, "fixture")
