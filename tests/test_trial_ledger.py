import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weight_space_lab.acceptance import decide, validate_rule
from weight_space_lab.events import EventLog, exposure
from weight_space_lab.experiments import TrialStore, create_experiment, score_candidate
from weight_space_lab.identity import canonical
from weight_space_lab.reports import report
from weight_space_lab.projects import ReadOnlyProjectError
from weight_space_lab.tasks import load_task_pack

ROOT = Path(__file__).resolve().parents[1]


class TrialLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.content = self.root / "content"
        shutil.copytree(ROOT / "examples/toy-task-pack", self.content)
        self.store = TrialStore(self.root / "workspace")
        self.directory = create_experiment(self.content / "experiment.toml", self.store.workspace)
        self.experiment_id = self.directory.name

    def score(self, name):
        return score_candidate(self.store, self.experiment_id, (self.content / "responses" / (name + ".json")).read_bytes())

    def test_baseline_guard_rejection_improvement_and_duplicate_are_all_recorded(self):
        first = self.score("scalar-control")
        tradeoff = self.score("tradeoff")
        improved = self.score("improved")
        duplicate = self.score("improved")
        self.assertTrue(first["decision"]["accepted"])
        self.assertFalse(tradeoff["decision"]["accepted"])
        self.assertIn("Constraint failed", tradeoff["decision"]["reason"])
        self.assertTrue(improved["decision"]["accepted"])
        self.assertFalse(duplicate["decision"]["accepted"])
        result = report(self.store, self.experiment_id)
        self.assertEqual(result["incumbent_id"], "improved")
        self.assertEqual(result["candidate_attempt_count"], 4)
        self.assertEqual(result["distinct_artifact_count"], 3)
        self.assertEqual(len(result["incumbent_changes"]), 2)
        self.assertEqual(result["scalar_baseline"]["candidate_id"], "scalar-control")
        self.assertTrue(any("Selected on check" in warning for warning in result["warnings"]))
        self.assertTrue(any("Check reused" in warning for warning in result["warnings"]))
        self.assertTrue(any(flip["label"] == "FAIL → PASS" for flip in result["task_flips"]))
        self.assertTrue(any(flip["metric"] == "functional_pass" and flip["label"] == "Unmeasured" for flip in result["task_flips"]))
        self.assertFalse(result["task_exposure"]["format-c"]["clean"])
        self.assertFalse(result["generation_performed"])

    def test_failures_and_missing_metrics_cannot_initialize_an_incumbent(self):
        failed = self.score("improved")
        self.assertEqual(failed["status"], "failed")
        self.assertIn("baseline first", failed["decision"]["reason"])
        bad = score_candidate(self.store, self.experiment_id, b"not json")
        self.assertEqual(bad["status"], "failed")
        result = report(self.store, self.experiment_id)
        self.assertEqual(result["candidate_attempt_count"], 2)
        self.assertIsNone(result["incumbent_id"])
        config = self.content / "experiment.toml"
        config.write_text(config.read_text().replace('id = "toy-format-trial"', 'id = "missing-guard"').replace('metric = "format_pass"\nkind = "pass_count"\nsplit = "check"', 'metric = "functional_pass"\nkind = "pass_count"\nsplit = "check"'))
        create_experiment(config, self.store.workspace)
        missing = score_candidate(self.store, "missing-guard", (self.content / "responses/scalar-control.json").read_bytes())
        self.assertFalse(missing["decision"]["accepted"])
        self.assertIsNone(report(self.store, "missing-guard")["incumbent_id"])

    def test_tampering_is_detected_and_imported_projects_cannot_be_mutated(self):
        first = self.score("scalar-control")
        path = self.directory / "attempts" / (first["attempt_id"] + ".json")
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            report(self.store, self.experiment_id)
        imported = self.store.workspace / "projects/frozen-project"
        imported.mkdir(parents=True)
        with self.assertRaises(ReadOnlyProjectError):
            score_candidate(self.store, "frozen-project", b"{}")

    def test_event_history_is_append_only_and_selection_exposure_is_monotonic(self):
        directory = self.root / "events"
        directory.mkdir()
        log = EventLog(directory)
        pack = load_task_pack(self.content / "pack.toml").snapshot
        pack["splits"]["check"]["initial_status"] = "clean"
        with self.assertRaises(RuntimeError):
            log.append("task_use", {})
        with log.transaction():
            self.assertTrue(exposure(pack, log.read())["format-c"]["clean"])
            log.append("task_use", {"attempt_id": "one", "task_ids": ["format-c"], "purpose": "selection"})
            log.append("task_use", {"attempt_id": "two", "task_ids": ["format-c"], "purpose": "confirmation"})
            self.assertFalse(exposure(pack, log.read())["format-c"]["clean"])
        log.path.write_bytes(log.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            log.read()

    def test_continuous_selection_uses_margin_and_keeps_constraints_separate(self):
        pack = load_task_pack(self.content / "pack.toml")
        rule = {"selection": {"metric": "probe_margin", "kind": "mean", "split": "tuning",
                               "direction": "maximize", "minimum_improvement": .1}, "constraints": []}
        validate_rule(rule, pack)
        old = {key: {"probe_margin": 0.0} for key in pack.snapshot["tasks"]}
        new = {key: {"probe_margin": .2} for key in pack.snapshot["tasks"]}
        self.assertTrue(decide(rule, new, old, pack)["accepted"])
        new["format-a"]["probe_margin"] = None
        self.assertFalse(decide(rule, new, old, pack)["accepted"])
        rule["selection"]["split"] = "check"
        with self.assertRaises(ValueError):
            validate_rule(rule, pack)

    def test_changed_scorer_and_rebound_candidate_evidence_are_refused(self):
        from weight_space_lab.scoring import get_scorer
        with patch.object(get_scorer("diagnostic"), "identity", return_value={"changed": True}):
            changed = self.score("scalar-control")
        self.assertEqual(changed["status"], "failed")
        self.assertIn("Scorer changed", changed["decision"]["reason"])
        self.score("scalar-control")
        payload = json.loads((self.content / "responses/scalar-control.json").read_bytes())
        payload["responses"][0]["text"] = "changed output"
        rebound = score_candidate(self.store, self.experiment_id, canonical(payload))
        self.assertIn("different saved-response evidence", rebound["decision"]["reason"])

    def test_report_exposure_is_logged_before_independent_check_results_are_displayed(self):
        config = self.content / "experiment.toml"
        config.write_text(config.read_text().replace('id = "toy-format-trial"', 'id = "independent-check"').split('[[constraints]]')[0])
        pack_config = self.content / "pack.toml"
        pack_config.write_text(pack_config.read_text().replace('initial_status = "public_fixture"', 'initial_status = "clean"'))
        create_experiment(config, self.store.workspace)
        score_candidate(self.store, "independent-check", (self.content / "responses/scalar-control.json").read_bytes())
        _, pack, log = self.store.read("independent-check")
        before = exposure(pack.snapshot, log.read())
        self.assertTrue(before["format-c"]["clean"])
        displayed = report(self.store, "independent-check")
        self.assertFalse(displayed["task_exposure"]["format-c"]["clean"])
        self.assertEqual(displayed["task_exposure"]["format-c"]["inspection_count"], 1)
        self.assertEqual(displayed["candidate_attempt_count"], 1)

    def test_report_service_uses_same_ledger_without_an_http_request(self):
        from weight_space_lab.projects import ProjectStore
        from weight_space_lab.web_app import EvidenceApplication
        self.score("scalar-control")
        app = EvidenceApplication(ProjectStore(self.store.workspace), token="fixture")
        headers = {"Host": "localhost:8765", "X-Lab-Token": "fixture"}
        response = app.dispatch("GET", f"/api/experiments/{self.experiment_id}", headers, 8765)
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.body)["candidate_attempt_count"], 1)
        self.assertEqual(app.dispatch("POST", f"/api/experiments/{self.experiment_id}/score", headers, 8765).status, 405)

    def test_constraint_subsets_do_not_mislabel_other_tasks_as_selected(self):
        config = self.content / "experiment.toml"
        config.write_text(config.read_text().replace('id = "toy-format-trial"', 'id = "subset-guard"') + '\ntask_ids = ["format-c"]\n')
        create_experiment(config, self.store.workspace)
        score_candidate(self.store, "subset-guard", (self.content / "responses/scalar-control.json").read_bytes())
        _, pack, log = self.store.read("subset-guard")
        states = exposure(pack.snapshot, log.read())
        self.assertTrue(states["format-c"]["selection_use"])
        self.assertFalse(states["format-d"]["selection_use"])
