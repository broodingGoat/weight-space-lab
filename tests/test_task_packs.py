import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weight_space_lab.tasks import load_task_pack

ROOT = Path(__file__).resolve().parents[1]


class TaskPackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "pack"
        shutil.copytree(ROOT / "examples/toy-task-pack", self.root)

    def test_split_and_task_content_are_frozen_and_changed_content_is_rejected(self):
        pack = load_task_pack(self.root / "pack.toml")
        self.assertEqual(len(pack.snapshot["tasks"]), 4)
        self.assertEqual(pack.split_for("format-c")[1]["role"], "check")
        saved = pack.sha256
        (self.root / "tasks/format-a.json").write_text("{}")
        self.assertEqual(pack.sha256, saved)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_task_pack(self.root / "pack.toml")

    def test_restricted_manifest_and_content_are_never_opened(self):
        config = self.root / "pack.toml"
        config.write_text(config.read_text() + '\n[splits.sealed]\nrole="holdout"\nmanifest="must-not-open.json"\nsha256="unopened"\n')
        original = Path.read_bytes
        def checked(path):
            self.assertNotEqual(path.name, "must-not-open.json")
            return original(path)
        with patch.object(Path, "read_bytes", checked):
            pack = load_task_pack(config)
        self.assertEqual(pack.snapshot["splits"]["sealed"]["access"], "restricted_unopened")
        with self.assertRaises(PermissionError):
            pack.task("sealed-task")

    def test_source_traversal_is_refused_before_opening_a_task(self):
        config = self.root / "pack.toml"
        config.write_text(config.read_text().replace('manifest = "tuning.json"', 'manifest = "../../elsewhere.json"'))
        with self.assertRaisesRegex(ValueError, "inside"):
            load_task_pack(config)
