import tempfile
import json
import unittest
from pathlib import Path

from tool.ablation import AdapterScales, grouped_layers, run_sweep


class GroupPlanTests(unittest.TestCase):
    def test_groups_cover_layers_once_including_partial_final_group(self):
        groups = grouped_layers(10, 4)
        self.assertEqual([n for g in groups for n in g["disabled_layers"]], list(range(10)))
        self.assertEqual(groups[-1]["disabled_layers"], [8, 9])

    def test_invalid_and_unbounded_plans_are_rejected(self):
        for value in (0, True, 99, 2.5):
            with self.assertRaises(ValueError): grouped_layers(36, value)
        with self.assertRaises(ValueError): grouped_layers(36, 1)


class RealLoRAInterventionTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            from peft import LoraConfig
            from peft.tuners.lora.layer import Linear
        except ImportError:
            self.skipTest("Optional PEFT/PyTorch dependencies not installed")
        self.torch = torch
        torch.manual_seed(9)
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([
                    torch.nn.ModuleDict({"proj": Linear(torch.nn.Linear(2, 2, bias=False),
                                          "default", config=LoraConfig(r=1, lora_alpha=1, init_lora_weights=False), r=1, lora_alpha=1)})
                    for _ in range(2)])
            def forward(self, x):
                for layer in self.layers: x = layer["proj"](x)
                return x
        self.model = Toy().eval()
        self.x = torch.ones(1, 2)
        self.before = {name: value.detach().clone() for name, value in self.model.state_dict().items()}

    def test_only_target_adapter_scales_change_and_every_weight_is_restored(self):
        scales = AdapterScales(self.model)
        full = self.model(self.x).detach().clone()
        with scales.disabled([0]) as changed:
            self.assertEqual(len(changed), 1)
            self.assertEqual(self.model.layers[0]["proj"].scaling["default"], 0)
            self.assertNotEqual(self.model.layers[1]["proj"].scaling["default"], 0)
            self.assertFalse(self.torch.equal(full, self.model(self.x)))
        self.assertTrue(self.torch.equal(full, self.model(self.x)))
        for name, value in self.model.state_dict().items():
            self.assertTrue(self.torch.equal(value, self.before[name]), name)

    def test_relative_strength_and_module_filter_restore_on_exception(self):
        # Give the real LoRA modules attention/MLP paths for scope selection.
        first = self.model.layers[0]
        proj = first.pop("proj")
        first["self_attn"] = self.torch.nn.ModuleDict({"q_proj": proj})
        second = self.model.layers[1]
        other = second.pop("proj")
        second["mlp"] = self.torch.nn.ModuleDict({"up_proj": other})
        scales = AdapterScales(self.model)
        original = proj.scaling["default"]
        with scales.scaled([0, 1], .5, "attention") as affected:
            self.assertEqual(len(affected), 1)
            self.assertEqual(proj.scaling["default"], original * .5)
            self.assertEqual(other.scaling["default"], original)
        with self.assertRaisesRegex(RuntimeError, "probe"):
            with scales.scaled([0, 1], .25, "mlp"):
                self.assertEqual(other.scaling["default"], original * .25)
                raise RuntimeError("probe")
        scales.assert_restored()
        with self.assertRaisesRegex(ValueError, "No active"):
            with scales.scaled([0], .5, "mlp"): pass
        scales.assert_restored()
        for value in self.model.state_dict().values():
            self.assertTrue(any(self.torch.equal(value, old) for old in self.before.values()))

    def test_exception_restores_scales_and_all_off_matches_base_forward(self):
        scales = AdapterScales(self.model)
        with self.assertRaisesRegex(RuntimeError, "probe"):
            with scales.disabled([0]): raise RuntimeError("probe")
        scales.assert_restored()
        base = self.x
        for layer in self.model.layers: base = layer["proj"].get_base_layer()(base)
        with scales.disabled([0, 1]):
            self.assertTrue(self.torch.equal(base, self.model(self.x)))

    def test_sweep_runs_controls_and_restores_after_each_case(self):
        def evaluate():
            values = [round(float(n) * 100000) for n in self.model(self.x).detach().flatten()]
            return {"generated_token_ids": values, "raw_response": str(values), "metrics": {"format": "format_mismatch"}}
        full = evaluate()["generated_token_ids"]
        scales = AdapterScales(self.model)
        with scales.disabled([0, 1]): base = evaluate()["generated_token_ids"]
        request = {"task": {"title": "test", "implementation_task": "test", "constraints": []},
                   "ablation_plan": {"layer_count": 2, "groups": grouped_layers(2, 1)},
                   "expected_full_adapter_token_ids": full, "expected_base_token_ids": base}
        with tempfile.TemporaryDirectory() as tmp:
            report = run_sweep(self.model, request, evaluate, lambda message: None, Path(tmp) / "cases.json")
        self.assertEqual(len(report["cases"]), 5)
        self.assertEqual(len(report["controls"]), 3)
        self.assertTrue(all(report["controls"].values()))
        self.assertEqual(evaluate()["generated_token_ids"], full)
        from tool.ablation import intervention_plan
        request['ablation_plan'] = intervention_plan(2, {'layers': [0,1], 'grouping': 'individual', 'values': [0,.5,1]})
        with tempfile.TemporaryDirectory() as tmp:
            report = run_sweep(self.model, request, evaluate, lambda message: None, Path(tmp) / 'cases.json')
        self.assertEqual(len(report['cases']), 9)
        self.assertTrue(all(report['controls'].values()))
        # Scaling to one reproduces the full forward; half strength is recorded as affected, not disabled.
        self.assertEqual(report['cases'][4]['generated_token_ids'], full)
        self.assertEqual(len(report['cases'][3]['affected_modules']), 1)
        self.assertEqual(report['cases'][3]['disabled_modules'], [])
        self.assertEqual(evaluate()['generated_token_ids'], full)

    def test_failed_control_stops_before_groups_and_preserves_partial_evidence(self):
        def evaluate():
            return {"generated_token_ids": [1], "raw_response": "test", "metrics": {"format": "format_mismatch"}}
        request = {"task": {"title": "test", "implementation_task": "test", "constraints": []},
                   "ablation_plan": {"layer_count": 2, "groups": grouped_layers(2, 1)},
                   "expected_full_adapter_token_ids": [1], "expected_base_token_ids": [999]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            with self.assertRaisesRegex(ValueError, "control did not reproduce"):
                run_sweep(self.model, request, evaluate, lambda message: None, path)
            report = json.loads(path.read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual([case["id"] for case in report["cases"]], ["full", "all_off"])
        AdapterScales(self.model).assert_restored()
        for name, value in self.model.state_dict().items():
            self.assertTrue(self.torch.equal(value, self.before[name]), name)



class ConfigurablePlanTests(unittest.TestCase):
    def test_individual_strength_cases_and_contiguous_gaps(self):
        from tool.ablation import intervention_plan
        plan = intervention_plan(36, {"layers": list(range(18, 24)), "grouping": "individual", "values": [0, .5, 1], "modules": "attention"})
        self.assertEqual(len(plan['groups']), 18)
        self.assertEqual(plan['groups'][1]['target_layers'], [18])
        self.assertEqual(plan['groups'][1]['multiplier'], .5)
        self.assertEqual(plan['groups'][1]['disabled_layers'], [])
        gaps = intervention_plan(36, {"layers": [1, 2, 5], "grouping": "grouped", "group_size": 6})
        self.assertEqual([g['target_layers'] for g in gaps['groups']], [[1, 2], [5]])

    def test_invalid_targets_and_unbounded_cases_rejected(self):
        from tool.ablation import intervention_plan
        for spec in ({'layers': [36]}, {'layers': [True]}, {'layers': [1, 1]}, {'layers': []},
                     {'values': [float('nan')]}, {'values': [-1]}, {'values': [True]}, {'values': [0,0]},
                     {'modules': 'head'}, {'operation': 'delete'}, {'grouping': 'random'},
                     {'unknown': 1}, {'grouping': 'individual', 'values': [0,.5,1]}):
            with self.subTest(spec=spec), self.assertRaises(ValueError): intervention_plan(36, spec)

    def test_disable_and_together_normalize(self):
        from tool.ablation import intervention_plan
        plan = intervention_plan(36, {'layers': [23,18], 'operation': 'disable', 'grouping': 'together'})
        self.assertEqual(len(plan['groups']), 1)
        self.assertEqual(plan['groups'][0]['target_layers'], [18,23])
        self.assertEqual(plan['specification']['values'], [0.0])
        self.assertEqual(intervention_plan(36, plan['specification']), plan)

if __name__ == "__main__": unittest.main()
