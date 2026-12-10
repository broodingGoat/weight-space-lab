"""Intake uses mocked provider transport and public fixtures, never real models."""
import contextlib
import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from weight_space_lab.cli import main
from weight_space_lab.experiments import TrialStore, score_candidate
from weight_space_lab.identity import canonical
from weight_space_lab.intake import advance, approve, new_session, validate_proposal
from weight_space_lab.model_metadata import metadata_bindings
from weight_space_lab.projects import ProjectStore

ROOT = Path(__file__).resolve().parents[1]


def proposal():
    return {"title": "Restore requested formatting", "goal": "Improve tuning formatting without reducing check formatting",
            "selection_metric": "format_pass", "preserve_metrics": ["format_pass"],
            "assumptions": ["This diagnostic pack cannot establish functional correctness."], "question": ""}


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = ProjectStore(self.root / "workspace")
        self.store.workspace.mkdir()
        (self.store.workspace / "intake.toml").write_text('[intake]\nenabled=true\nmodel="fixture-intake"\nmax_calls_per_job=2\n')
        self.base, self.adapter = self.root / "base", self.root / "adapter"
        self.base.mkdir()
        self.adapter.mkdir()
        (self.base / "config.json").write_text('{"model_type":"llama","num_hidden_layers":2}')
        self.adapter_config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 2, "lora_alpha": 4,
                               "base_model_name_or_path": str(self.base)}
        (self.adapter / "adapter_config.json").write_bytes(canonical(self.adapter_config))
        self.pack = self.root / "pack"
        shutil.copytree(ROOT / "examples/toy-task-pack", self.pack)
        self.inputs = {"base": str(self.base), "adapter": str(self.adapter), "task_pack": str(self.pack / "pack.toml"),
                       "experiment_id": "new-format-trial", "max_candidates": 2, "max_gpu_minutes": 10.0}
        self.requests = []

    def provider(self, config, body):
        self.requests.append(body)
        return {"model": config["model"], "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal())}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40}}

    def prepared(self):
        session = new_session(self.store, "My adapter ignores the requested Python format")
        return advance(self.store, session, self.inputs, transport=self.provider)

    def test_fresh_context_has_intent_and_capabilities_without_local_paths_or_credentials(self):
        value = self.prepared()
        body = self.requests[0]
        self.assertEqual([message["role"] for message in body["messages"]], ["system", "user"])
        self.assertFalse(body["store"])
        self.assertNotIn("tools", body)
        self.assertNotIn(str(self.base), canonical(body).decode())
        self.assertNotIn(str(self.pack), canonical(body).decode())
        self.assertEqual(value["status"], "ready_for_review")
        self.assertFalse((self.store.workspace / "experiments").exists())
        self.assertFalse(value["plan"]["capabilities"]["generate"])
        self.assertFalse(value["plan"]["bindings"]["weights_verified"])

    def test_missing_inputs_are_questions_and_user_budget_is_never_invented(self):
        session = new_session(self.store, "Fix formatting")
        value = advance(self.store, session, {"adapter": str(self.adapter)}, transport=self.provider)
        self.assertEqual(value["status"], "needs_inputs")
        self.assertIn("max_candidates", value["missing"])
        advance(self.store, session, self.inputs, transport=self.provider)
        self.assertEqual(len(self.requests), 1)

    def test_clarification_uses_only_this_sessions_answers_and_no_automatic_retry(self):
        session = new_session(self.store, "Fix it")
        def unclear(config, body):
            value = proposal()
            value.update(selection_metric="unknown", question="Which behavior should improve?")
            return {"model": config["model"], "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}
        value = advance(self.store, session, self.inputs, transport=unclear)
        self.assertEqual(value["status"], "needs_clarification")
        ready = advance(self.store, session, answer="Restore the Python fence", transport=self.provider)
        self.assertEqual(ready["status"], "ready_for_review")
        packet = json.loads(self.requests[0]["messages"][1]["content"])
        self.assertEqual(packet["intake_answers"], ["Restore the Python fence"])

    def test_reviewed_token_creates_an_idempotent_frozen_definition_and_budget_is_enforced(self):
        value = self.prepared()
        with self.assertRaisesRegex(ValueError, "changed"):
            approve(self.store, value["session_id"], "wrong-token")
        result = approve(self.store, value["session_id"], value["plan_token"])
        self.assertEqual(result["status"], "created_not_executed")
        self.assertFalse(result["generation_performed"])
        self.assertEqual(result, approve(self.store, value["session_id"], value["plan_token"]))
        store = TrialStore(self.store.workspace)
        definition, pack, log = store.read("new-format-trial")
        self.assertEqual(definition["setup"]["intake_session"], value["session_id"])
        self.assertEqual(definition["budget"]["max_candidates"], 2)
        self.assertEqual(len(pack.snapshot["tasks"]), 4)
        self.assertEqual(sum(row["kind"] == "intake_approved" for row in log.read()), 1)
        for filename in ("scalar-control.json", "improved.json"):
            scored = score_candidate(store, "new-format-trial", (self.pack / "responses" / filename).read_bytes())
            self.assertEqual(scored["status"], "scored")
            self.assertTrue(scored["decision"]["accepted"])
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            score_candidate(store, "new-format-trial", b"{}")
        self.assertEqual(log.read()[-1]["kind"], "candidate_refused")

    def test_metadata_or_user_input_changes_invalidate_the_reviewed_plan(self):
        value = self.prepared()
        (self.base / "config.json").write_text('{"model_type":"llama","num_hidden_layers":3}')
        with self.assertRaisesRegex(ValueError, "changed"):
            approve(self.store, value["session_id"], value["plan_token"])
        changed = advance(self.store, value["session_id"], {"max_candidates": 3}, transport=self.provider)
        self.assertNotEqual(changed["plan_token"], value["plan_token"])
        with self.assertRaisesRegex(ValueError, "changed"):
            approve(self.store, value["session_id"], value["plan_token"])
        self.assertFalse((self.store.workspace / "experiments").exists())

    def test_task_pack_change_between_review_and_publication_is_refused(self):
        from weight_space_lab.experiments import create_experiment
        value = self.prepared()
        def changed(descriptor, workspace, **kwargs):
            path = self.pack / "pack.toml"
            path.write_text(path.read_text() + "\n# Changed after approval verification\n")
            return create_experiment(descriptor, workspace, **kwargs)
        with patch("weight_space_lab.intake.create_experiment", side_effect=changed), self.assertRaisesRegex(ValueError, "changed after plan review"):
            approve(self.store, value["session_id"], value["plan_token"])
        self.assertFalse((self.store.workspace / "experiments").exists())

    def test_provider_failures_stay_counted_and_configuration_is_explicit(self):
        session = new_session(self.store, "Fix formatting")
        calls = []
        def failed(*args):
            calls.append(1)
            raise TimeoutError("Untrusted transport details must not enter logs")
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "no automatic retry"):
                advance(self.store, session, self.inputs, transport=failed)
        with self.assertRaisesRegex(ValueError, "allowance reached"):
            advance(self.store, session, transport=failed)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("Untrusted transport", "".join(path.read_text() for path in self.store.workspace.rglob("failure.json")))
        (self.store.workspace / "intake.toml").unlink()
        with self.assertRaisesRegex(ValueError, "Configure"):
            new_session(self.store, "Fix formatting")

    def test_invalid_metrics_model_types_and_lora_variants_are_rejected(self):
        bad = proposal()
        bad["selection_metric"] = "llm_judge"
        with self.assertRaises(ValueError):
            validate_proposal(bad)
        for key in ("use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save"):
            config = {**self.adapter_config, key: True}
            (self.adapter / "adapter_config.json").write_bytes(canonical(config))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "ordinary"):
                metadata_bindings(self.base, self.adapter)
        (self.adapter / "adapter_config.json").write_bytes(canonical(self.adapter_config))
        (self.base / "config.json").write_text('{"model_type":"mixtral"}')
        with self.assertRaisesRegex(ValueError, "recognizes"):
            metadata_bindings(self.base, self.adapter)

    def test_all_initial_metadata_profiles_are_recognized_without_claiming_execution_support(self):
        for model_type in ("qwen2", "qwen3", "llama", "mistral"):
            (self.base / "config.json").write_bytes(canonical({"model_type": model_type}))
            bindings = metadata_bindings(self.base, self.adapter)
            self.assertEqual(bindings["model_type"], model_type)
            self.assertFalse(bindings["weights_verified"])
            self.assertFalse(bindings["runtime_certified"])

    def test_holdout_manifest_is_not_opened_during_intake_or_approval(self):
        path = self.pack / "pack.toml"
        path.write_text(path.read_text() + '\n[splits.final]\nrole="holdout"\nmanifest="sealed-do-not-open.json"\nsha256="unopened"\n')
        original = Path.read_bytes
        def guarded(path):
            self.assertNotEqual(path.name, "sealed-do-not-open.json")
            return original(path)
        with patch.object(Path, "read_bytes", guarded):
            value = self.prepared()
            approve(self.store, value["session_id"], value["plan_token"])
        self.assertEqual(value["plan"]["task_counts"]["final"], 0)
        self.assertFalse(value["plan"]["capabilities"]["holdout_access"])

    def test_diagnostic_pack_cannot_claim_functionality_and_source_drift_blocks_creation(self):
        session = new_session(self.store, "Fix formatting")
        def impossible(config, body):
            value = proposal()
            value["selection_metric"] = "strict_pass"
            return {"model": config["model"], "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}
        with self.assertRaisesRegex(ValueError, "cannot measure"):
            advance(self.store, session, self.inputs, transport=impossible)
        value = self.prepared()
        (self.pack / "tasks/format-a.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            approve(self.store, value["session_id"], value["plan_token"])

    def test_cli_headless_and_interactive_paths_share_the_same_approval_service(self):
        argv = ["start", "Fix formatting", "--workspace", str(self.store.workspace), "--base", str(self.base), "--adapter", str(self.adapter),
                "--task-pack", str(self.pack / "pack.toml"), "--id", "cli-trial", "--max-candidates", "2", "--max-gpu-minutes", "10", "--non-interactive"]
        output = io.StringIO()
        with patch("weight_space_lab.intake.call_local", side_effect=self.provider), contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main(argv)
        value = json.loads(output.getvalue())
        self.assertEqual(value["status"], "ready_for_review")
        self.assertFalse((self.store.workspace / "experiments").exists())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["start", "--create", value["session_id"], "--plan-token", value["plan_token"], "--workspace", str(self.store.workspace)])
        self.assertEqual(json.loads(output.getvalue())["status"], "created_not_executed")

    def test_real_terminal_dialogue_asks_missing_inputs_then_creates_only_after_review(self):
        answers = ["Fix formatting", str(self.adapter), str(self.base), str(self.pack / "pack.toml"), "interactive-trial", "2", "10", "create"]
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=answers) as prompts, \
                patch("weight_space_lab.intake.call_local", side_effect=self.provider), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main(["start", "--workspace", str(self.store.workspace)])
        self.assertEqual(prompts.call_count, len(answers))
        definition, _, _ = TrialStore(self.store.workspace).read("interactive-trial")
        self.assertFalse(definition["generation_performed"])
        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()
