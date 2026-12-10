"""Read-only import contract against the frozen Experiment 1 evidence."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from weight_space_lab.identity import canonical, digest, read_json
from weight_space_lab.imports.legacy_v1 import import_project, Sources
from weight_space_lab.projects import ProjectStore

DESCRIPTOR = ROOT / "examples/qwen-adapter-repair/project.toml"
MEASUREMENT = ROOT / "measurements/astra-format-edit-trial.json"


class FrozenImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.workspace = self.root / "workspace"

    def test_exact_measurement_ledger_scores_and_fresh_matches(self):
        original = MEASUREMENT.read_bytes()
        destination = import_project(DESCRIPTOR, self.workspace)
        snapshot = ProjectStore(self.workspace).load("qwen-adapter-repair")
        expected = read_json(original)
        self.assertEqual((destination / "measurement.json").read_bytes(), original)
        self.assertEqual(snapshot.measurement, expected)
        self.assertEqual([row["legacy_row"] for row in snapshot.project["candidates"]], expected["ledger"])
        self.assertEqual(len(snapshot.observations), 84)
        self.assertEqual(snapshot.project["fresh_process_matches"], expected["fresh_process_matches"])
        self.assertEqual(snapshot.project["controls"], expected["controls"])
        self.assertEqual(snapshot.project["best_candidate_id"], expected["best_candidate_id"])
        candidate = next(row for row in snapshot.project["candidates"] if row["id"] == "astra-format-001")
        self.assertEqual(candidate["parent_id"], expected["parent_id"])
        self.assertEqual(candidate["update_energy_retained"], expected["fraction_of_adapter_retained"])
        failing = snapshot.task("coding-09")["observations"][-1]
        self.assertFalse(failing["functional_pass"])
        self.assertTrue(any(row["verdict"] != "passed" for row in failing["cases"]))
        self.assertEqual(MEASUREMENT.read_bytes(), original)
        self.assertEqual(import_project(DESCRIPTOR, self.workspace), destination)
        self.assertEqual(snapshot.receipt, ProjectStore(self.workspace).load("qwen-adapter-repair").receipt)

    def source_copy(self):
        import_project(DESCRIPTOR, self.workspace)
        snapshot = ProjectStore(self.workspace).load("qwen-adapter-repair")
        fixture = self.root / "source-copy"
        for name in snapshot.receipt["sources"]:
            destination = fixture / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        descriptor = fixture / "project.toml"
        descriptor.write_text(DESCRIPTOR.read_text().replace('root = "../.."', 'root = "."'))
        return fixture, descriptor

    def test_import_remains_readable_with_source_removed_and_no_site_packages(self):
        source, descriptor = self.source_copy()
        independent = self.root / "independent"
        import_project(descriptor, independent)
        shutil.rmtree(source)
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": "-1"}
        result = subprocess.run([sys.executable, "-S", "-m", "weight_space_lab", "show", "qwen-adapter-repair",
                                 "--workspace", str(independent), "--measurement"],
                                cwd=self.root, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), read_json(MEASUREMENT.read_bytes()))

    def test_tampered_score_or_pinned_measurement_refuses_publication(self):
        source, descriptor = self.source_copy()
        run = source / "runs/44f69d3ee04d4759bb12bc65195642ad"
        path = run / "astra-format-001-scores.json"
        scores = read_json(path.read_bytes())
        scores["cells"][0]["score"]["lenient_pass"] = False
        path.write_bytes(canonical(scores))
        rejected = self.root / "rejected"
        with self.assertRaisesRegex(ValueError, "ledger score"):
            import_project(descriptor, rejected)
        self.assertFalse(rejected.exists())
        measurement = source / "measurements/astra-format-edit-trial.json"
        measurement.write_bytes(measurement.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "pinned measurement hash"):
            import_project(descriptor, rejected)
        self.assertFalse(rejected.exists())

    def test_sources_are_read_only_and_escaping_root_is_rejected(self):
        source = Sources(ROOT)
        with self.assertRaisesRegex(ValueError, "escapes"):
            source.read("../../outside-source.json")
        with self.assertRaises(ValueError):
            import_project(DESCRIPTOR, ROOT / "runs/new-workspace")
        self.assertFalse((ROOT / "runs/new-workspace").exists())


if __name__ == "__main__":
    unittest.main()
