# A content-defined experiment with saved responses

This is a small, synthetic format/syntax example. There are no real adapters,
model calls or generated answers here. The declared artifact hashes identify
teaching fixtures, not model weights. Functional correctness is **unmeasured**.

The experiment comes entirely from content:

- `pack.toml`: task-pack ID and pinned split manifests.
- `tuning.json`, `check.json`: exact task membership, file paths and SHA-256 hashes.
- `tasks/*.json`: prompts, existing scorer choice, known-good/bad response fixtures.
- `experiment.toml`: goal, starting artifact description, scalar baseline,
  selection metric and independent guard constraints.
- `responses/*.json`: saved synthetic candidate responses.

From the repository with the local `lab` command installed:

```bash
lab experiment create examples/toy-task-pack/experiment.toml --workspace workspaces
lab score toy-format-trial --responses examples/toy-task-pack/responses/scalar-control.json --workspace workspaces
lab score toy-format-trial --responses examples/toy-task-pack/responses/tradeoff.json --workspace workspaces
lab score toy-format-trial --responses examples/toy-task-pack/responses/improved.json --workspace workspaces
lab report toy-format-trial --workspace workspaces
```

Open **http://127.0.0.1:8765/workbench/** and select the saved-response experiment.
The browser reads the same ledger as `lab report`; scoring is explicitly invoked
from the CLI. Reading reports logs evidence exposure. It never invokes a model.

| Candidate | Selection format / 2 | Check format / 2 | Decision |
| --- | ---: | ---: | --- |
| scalar-control | 1 | 1 | Initialize baseline, not an improvement claim |
| tradeoff | 2 | 0 | Reject: check guard regressed |
| improved | 2 | 2 | Accept |
| improved again | 2 | 2 | Count another attempt, reject tie |

The check outcomes participate in acceptance and become visible in reports, so
these are not clean independent checks. They are also declared public fixtures.
There is no holdout task file in this teaching example.

To make a different experiment, copy this folder, choose a new experiment ID,
edit the prompts/tasks/fixtures and selection rule, and update the pinned hashes
with `sha256sum`: first each task entry in its split manifest, then each manifest
hash in `pack.toml`. No package code change is needed. Existing definitions and
split snapshots are immutable; changed content or scorers require a new experiment.
Creating an identical definition again is idempotent. Scoring an identical
candidate again records a new attempt; it does not overwrite history.

Only the existing `diagnostic` and `functional` scorers are available. Diagnostic
fixtures declare expected format/syntax metrics. Functional tasks instead contain
an `oracle` with this task's ID, `split = development`, function name, executable
cases, one reference and known-bad implementations; they use the existing isolated
CPU evaluator. Neither score path trains a model. A functional task requires a
verified Bubblewrap runtime, with no host-execution fallback.
