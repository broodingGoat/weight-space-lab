"""Metadata, independent interpretation and evidence binding without network calls."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from weight_space_lab.descriptions import experiment_metadata
from weight_space_lab.explanations import explain_probe
from weight_space_lab.identity import canonical
from weight_space_lab.interpreter import packet_for_interpretation, preview, request_for, review_warnings, run, settings, state, validate_commentary
from weight_space_lab.projects import ProjectStore
from weight_space_lab.web_app import EvidenceApplication


def fixture_job():
    summary = {"C1": {"mean_margin": 9, "min_margin": 8, "max_margin": 10, "fence_argmaxes": 2},
               "C2": {"mean_margin": -9, "min_margin": -10, "max_margin": -8, "fence_argmaxes": 0},
               "C3": {"mean_margin": -8, "min_margin": -9, "max_margin": -7, "fence_argmaxes": 0}}
    contexts = {key: {"label": key + " label", "description": "Frozen prompt context", "expected": "Expected behavior", "threshold_note": "Authored caution"} for key in summary}
    row = {"id": "edit", "intervention": {"layers": [0, 1], "scope": "all", "multiplier": 0}, "summary": summary,
           "instruction_eligible": True, "retained_loss_advantage": .839037, "fraction_of_adapter_retained": .35,
           "retention_measured": True, "eligible": True}
    job = {"id": "fixture", "title": "Probe", "status": "complete", "plan_sha256": "plan", "task_count": 2,
           "configuration": {"goal": "Investigate", "thresholds": {"requested_margin_min": 3}},
           "preservation_split": {"status": "development", "rows": 3}, "screen": [row], "mechanisms": None,
           "result": {"status": "complete", "phase": "probe", "anchors": {"base": summary},
                      "controls": {"restoration": {"passed": True}}, "preservation_anchors": {"base": .2, "final": .1},
                      "preservation_denominator": .1, "preservation_ratio_valid": True,
                      "protected_inventory_unchanged": True, "source_hashes_reverified": True},
           "description": {"bundle_sha256": "description", "references": {"base": {"label": "Base"}},
                           "definition": {"experiment": {"hypothesis": "HUMAN OPINION MUST NOT ENTER LLM"}, "contexts": contexts}}}
    job["explanation"] = explain_probe(job)
    return job


def commentary():
    claim = {"text": "Candidate meets the screening rule; confirmation is unverified.", "evidence_ids": ["screen:edit"]}
    return {"takeaway": claim, "findings": [claim], "limitations": ["No complete-answer test."], "next_step": claim}


class ReadingAndInterpretationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ProjectStore(Path(self.temporary.name))
        (self.store.workspace / "interpreter.toml").write_text('''[interpreter]
enabled=true
endpoint="http://127.0.0.1:11434/v1/chat/completions"
model="fixture-model"
max_calls_per_job=2
''')
        self.job = fixture_job()

    def provider(self, config, body):
        return {"model": config["model"], "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(commentary())}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50}}

    def test_common_metadata_accepts_both_existing_toml_dialects(self):
        for section in ("experiment", "project"):
            value = experiment_metadata({"schema_version": 1, section: {"id": "example", "title": "Title", "goal": "Goal"}})
            self.assertEqual(value["goal"], "Goal")
        with self.assertRaises(ValueError):
            experiment_metadata({"schema_version": 2, "experiment": {}})

    def test_reading_layer_never_turns_screening_into_verified_functionality(self):
        explanation = self.job["explanation"]
        self.assertIn("confirmation remain unverified", explanation["takeaway"])
        self.assertEqual(explanation["evidence"]["bounds"]["functional_confirmation"], "unverified")
        self.assertIn("not a percentage of privacy capability", explanation["glossary"]["retained_loss_advantage"]["reading"])
        self.assertIn("another token", explanation["glossary"]["fence_argmaxes"]["reading"].replace("a third token", "another token"))
        self.job["result"]["controls"]["restoration"]["passed"] = False
        self.assertIn("not validated", explain_probe(self.job)["takeaway"])

    def test_request_is_fresh_evidence_only_and_has_no_credentials_or_human_takeaway(self):
        body = request_for(self.job, settings(self.store))
        self.assertEqual([row["role"] for row in body["messages"]], ["system", "user"])
        self.assertEqual(len(body["messages"]), 2)
        self.assertFalse(body["store"])
        self.assertNotIn("tools", body)
        self.assertNotIn("previous_response_id", body)
        encoded = canonical(body).decode()
        self.assertNotIn("HUMAN OPINION MUST NOT ENTER LLM", encoded)
        self.assertNotIn("Authored caution", encoded)
        self.assertNotIn(self.job["explanation"]["takeaway"], encoded)
        self.assertNotIn("Authorization", encoded)
        packet = packet_for_interpretation(self.job)
        self.assertEqual(packet["facts"]["screen:edit"]["contexts"]["C1"], [9, 8, 10, 2])
        self.assertEqual(packet["representation"]["context_array_columns"][0], "mean_margin")

    def test_preview_is_read_only_and_changed_evidence_invalidates_run(self):
        before = sorted(self.store.workspace.rglob("*"))
        prepared = preview(self.store, self.job, "session")
        self.assertEqual(before, sorted(self.store.workspace.rglob("*")))
        self.job["explanation"]["evidence_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            run(self.store, self.job, prepared["plan_token"], "session", self.provider)
        self.assertFalse((self.store.workspace / "interpretations").exists())

    def test_success_is_saved_separately_with_usage_and_staleness(self):
        prepared = preview(self.store, self.job, "session")
        saved = run(self.store, self.job, prepared["plan_token"], "session", self.provider)
        self.assertTrue(saved["fresh_context"])
        self.assertFalse(saved["selection_changed"])
        self.assertEqual(saved["usage"]["completion_tokens"], 50)
        self.assertEqual(state(self.store, self.job)["latest"]["artifact_sha256"], saved["artifact_sha256"])
        self.job["explanation"]["evidence_sha256"] = "changed"
        self.assertTrue(state(self.store, self.job)["latest"]["stale"])

    def test_failed_calls_stay_charged_and_do_not_silently_retry(self):
        prepared = preview(self.store, self.job, "session")
        calls = []
        def fail(config, body):
            calls.append(1)
            raise TimeoutError("do not leak raw transport details")
        for _ in range(2):
            with self.assertRaises(ValueError):
                run(self.store, self.job, prepared["plan_token"], "session", fail)
        with self.assertRaisesRegex(ValueError, "allowance reached"):
            run(self.store, self.job, prepared["plan_token"], "session", fail)
        self.assertEqual(len(calls), 2)
        self.assertEqual(state(self.store, self.job)["attempts_used"], 2)
        self.assertIsNone(state(self.store, self.job)["latest"])
        for path in self.store.workspace.rglob("failure.json"):
            self.assertNotIn("do not leak", path.read_text())

    def test_unknown_citations_and_model_mismatch_are_refused(self):
        value = commentary()
        value["takeaway"] = {"text": "Claim", "evidence_ids": ["invented"]}
        with self.assertRaises(ValueError):
            validate_commentary(value, {"screen:edit"})
        prepared = preview(self.store, self.job, "session")
        def wrong_model(config, body):
            return {**self.provider(config, body), "model": "different-model"}
        with self.assertRaisesRegex(ValueError, "model identity"):
            run(self.store, self.job, prepared["plan_token"], "session", wrong_model)

    def test_cited_prose_can_still_be_flagged_for_proxy_overclaims(self):
        value = commentary()
        value["takeaway"] = {"text": "The model's performance is maintained.", "evidence_ids": ["screen:edit"]}
        validate_commentary(value, {"screen:edit"})
        self.assertTrue(any("general performance" in text for text in review_warnings(value)))

    def test_model_setting_changes_mark_saved_prose_stale(self):
        prepared = preview(self.store, self.job, "session")
        run(self.store, self.job, prepared["plan_token"], "session", self.provider)
        path = self.store.workspace / "interpreter.toml"
        path.write_text(path.read_text().replace('model="fixture-model"', 'model="new-model"'))
        self.assertTrue(state(self.store, self.job)["latest"]["stale"])

    def test_dedicated_credentials_are_optional_and_config_path_is_bounded(self):
        self.assertTrue(settings(self.store)["key_available"])
        path = self.store.workspace / "interpreter.toml"
        path.write_text('[interpreter]\nenabled=true\nmodel="test"\nendpoint="http://remote.example/v1/chat/completions"\n')
        with self.assertRaisesRegex(ValueError, "local HTTP or HTTPS"):
            settings(self.store)
        path.unlink()
        other = self.store.workspace / "other.toml"
        other.write_text("secret")
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "redirected"):
            settings(self.store)

    def test_browser_api_requires_session_reviewed_token_and_no_extra_context(self):
        from unittest.mock import patch
        app = EvidenceApplication(self.store, token="session", prefix="/workbench")
        headers = {"Host": "localhost:8765", "X-Lab-Token": "session", "Origin": "http://localhost:8765"}
        path = "/workbench/api/probe-jobs/fixture/interpretation/"
        with patch("weight_space_lab.probe_jobs.read_probe_job", return_value=self.job), patch("weight_space_lab.interpreter.call_local", side_effect=self.provider):
            self.assertEqual(app.dispatch("POST", path + "preview", {"Host": headers["Host"]}, 8765, b"{}").status, 403)
            self.assertEqual(app.dispatch("POST", path + "preview", {**headers, "Origin": "http://evil.example"}, 8765, b"{}").status, 403)
            self.assertEqual(app.dispatch("POST", path + "preview", headers, 8765, b'{"history":[]}').status, 400)
            prepared = app.dispatch("POST", path + "preview", headers, 8765, b"{}")
            self.assertEqual(prepared.status, 200)
            body = canonical({"plan_token": json.loads(prepared.body)["plan_token"]})
            saved = app.dispatch("POST", path + "run", headers, 8765, body)
            self.assertEqual(saved.status, 201)
            self.assertFalse(json.loads(saved.body)["selection_changed"])
            self.assertEqual(app.dispatch("POST", "/workbench/api/start", headers, 8765, b"{}").status, 405)
