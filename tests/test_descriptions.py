"""TOML reading-guide attachment preserves execution inputs and its own provenance."""
import json
import tempfile
import unittest
from pathlib import Path

from weight_space_lab.descriptions import attach_description
from weight_space_lab.identity import canonical, digest
from weight_space_lab.probe_jobs import read_probe_job
from weight_space_lab.projects import ProjectStore


class DescriptionTests(unittest.TestCase):
    def test_roundtrip_uses_copied_toml_and_preserves_executed_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ProjectStore(root / "workspace")
            directory = store.workspace / "probes" / "fixture"
            directory.mkdir(parents=True)
            plan = {"configuration": {"goal": "Study goal"}, "contexts": {"task": {
                key: [{"role": "user", "content": key}] for key in ("C1", "C2", "C3")}}, "preservation": {"rows": 1}}
            for name, value in {"strict-repair-plan.json": plan, "request.json": {"kind": "strict-probe", "strict_plan": plan},
                                "run.json": {"title": "Study", "status": "prepared"}}.items():
                (directory / name).write_bytes(canonical(value))
            before = {path.name: path.read_bytes() for path in directory.iterdir()}
            index = store.workspace / "probe-index" / "fixture.json"
            index.parent.mkdir()
            checksum = digest((directory / "strict-repair-plan.json").read_bytes())
            index.write_bytes(canonical({"relative_directory": "probes/fixture", "plan_sha256": checksum}))
            project = root / "example"
            guide = project / "probe"
            guide.mkdir(parents=True)
            parent = project / "project.toml"
            parent.write_text('schema_version=1\n[project]\nid="sample"\ntitle="Parent title"\ngoal="Parent goal"\n[labels]\nbase="Reference label"\n')
            descriptor = guide / "experiment.toml"
            source = f'''schema_version=1
kind="probe-reading-guide"
[experiment]
id="study"
title="Study title"
goal="Study goal"
question="Study question"
hypothesis="An explanatory hypothesis"
[source]
project_id="sample"
project_descriptor="../project.toml"
plan_sha256="{checksum}"
authored_after_run=true
[references.base]
candidate_id="base"
description="Reference description"
'''
            for context in ("C1", "C2", "C3"):
                source += f'\n[contexts.{context}]\nlabel="{context} descriptive label"\ndescription="Prompt text"\nexpected="Expected behavior"\nthreshold_note="Frozen threshold"\n'
            descriptor.write_text(source)
            path = attach_description(store, "fixture", descriptor)
            self.assertEqual(path, attach_description(store, "fixture", descriptor))
            job = read_probe_job(store, "fixture")
            self.assertEqual(job["description"]["references"]["base"]["label"], "Reference label")
            self.assertEqual(job["explanation"]["contexts"]["C1"]["label"], "C1 descriptive label")
            self.assertEqual(before, {path.name: path.read_bytes() for path in directory.iterdir()})
            # The reader uses its attached snapshot, not live mutable source files.
            descriptor.unlink()
            parent.unlink()
            self.assertEqual(read_probe_job(store, "fixture")["description"]["project"]["goal"], "Parent goal")
            envelope = json.loads(path.read_bytes())
            envelope["payload"]["definition"]["experiment"]["goal"] = "changed"
            envelope["sha256"] = digest(canonical(envelope["payload"]))
            path.write_bytes(canonical(envelope))
            with self.assertRaisesRegex(ValueError, "source TOML"):
                read_probe_job(store, "fixture")
