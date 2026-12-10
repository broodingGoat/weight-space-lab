# Contributing

Weight Space Lab is experimental software published under the [MIT License](LICENSE).
Keep contributions compatible with that license and preserve third-party notices.
Model and dataset licensing remain separate from the tool's code license.

## Code boundaries

- Put reusable configuration, provenance, acceptance and evidence services under
  `src/weight_space_lab/`. Keep imports for torch/PEFT/NNsight lazy.
- `tool/` is the existing Qwen execution stack. Preserve existing numerical,
  artifact, generation-gate and runner contracts during migration.
- New experiment content belongs under an example/task-pack directory. Avoid
  embedding model IDs, layer ranges, task counts or historical run IDs in generic
  services or UI code.
- Keep one job runner, one GPU lock and canonical port 8765. Preserve preview /
  plan-token / start, loopback, token, Host/Origin and CSP checks.

## Preserve evidence

Do not rewrite original runs, measurements, weights, restricted task content,
local configuration or review bundles while refactoring. Use synthetic fixtures
and temporary workspaces for tests. Keep reported history, parent relationships,
hashes and accepted flags distinct from new observations and decisions.

Generated Python executes only in the verified sandbox. There is no host fallback.
Opening evidence should not invoke a model or start a GPU job. Real integrations
require explicit execution and must report skipped or unavailable checks honestly.

## Local checks

Activate `.venv-lab` for the standard-library/evidence workflow. The following
subset uses synthetic task packs and temporary workspaces; it makes no provider
requests and runs no subject-model inference:

```bash
python -B - <<'PY'
import unittest
names = [
    'test_intake', 'test_projects', 'test_context', 'test_drafts_and_comparisons',
    'test_descriptions', 'test_reading_and_interpretation', 'test_probe_jobs',
    'test_task_packs', 'test_trial_ledger', 'test_scorers', 'test_inspection',
    'test_execution_bridge', 'test_programmer_budget', 'test_generation_gate',
]
suite = unittest.TestSuite(
    unittest.defaultTestLoader.discover('tests', pattern=name + '.py')
    for name in names
)
result = unittest.TextTestRunner(verbosity=1).run(suite)
raise SystemExit(not result.wasSuccessful())
PY

node tests/test_desk_view.mjs
node tests/test_workbench_view.mjs
node tests/test_intervention_views.mjs
node tests/test_probe_job_view.mjs
node tests/test_reading_guide_view.mjs
node tests/test_execution_view.mjs
```

Optional saved-case tests skip if local imports are absent. Real sandbox tests
also require their documented opt-in. Full discovery includes model-forward,
runner/HTTP and containment tests with additional environment requirements; read
the evaluation and runner protocols before running them. A mocked or skipped test
is not evidence of working containment or GPU compatibility.

For a change, report behavior, relevant checks and limits. Keep changes scoped;
avoid broad formatting churn in execution code because engine identity affects
resume. Do not commit local environments, model artifacts, provider settings,
conversation exports or credential values. Run the release audit before preparing
a source bundle; it does not replace review.
