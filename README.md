# Weight Space Lab

A local developer workbench for investigating regressions in LoRA adapters.
Connect task-level behavior, candidate comparisons, numerical interventions and
saved activation evidence in one place.

**Experimental research software.** The Qwen execution stack and saved-response
workflow are implemented. General execution/editing across model families remains
in progress. The tool and accompanying documentation are available under the
[MIT License](LICENSE).

## Quick start

Python 3.11+ is required. The synthetic tutorial needs no model, GPU or API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
lab --help
lab experiment create examples/toy-task-pack/experiment.toml --workspace workspaces
lab score toy-format-trial --responses examples/toy-task-pack/responses/scalar-control.json --workspace workspaces
lab score toy-format-trial --responses examples/toy-task-pack/responses/improved.json --workspace workspaces
lab report toy-format-trial --workspace workspaces
lab serve --workspace workspaces
```

Open **http://127.0.0.1:8765/workbench/**. In VS Code Remote/WSL, forward port 8765.
Use one server on that port. See the [synthetic tutorial](examples/toy-task-pack/README.md)
and [full user guide](docs/user-guide.md).

## Inputs and outputs

| Input | Output |
| --- | --- |
| Task-pack TOML, pinned tasks/splits, known-good/bad fixtures | Validated, frozen experiment definition |
| Saved responses and acceptance rules | Per-task scores, flip tables, candidate decisions, exposure ledger |
| Locally configured base model and LoRA adapters | Explicitly started GPU jobs and separate candidate artifacts |
| Completed investigation and activation captures | Hash-verified imports, lineage and browser comparisons |
| Optional OpenAI-compatible assistant configuration | Proposed experiment setup or fresh-context result commentary |

`lab start` invokes the configured assistant only when requested. Setup approval
creates a definition; it does not automatically start generation or edit weights.
The [paired execution bridge](examples/paired-execution/README.md) separately
connects pinned packs to the shared runner, preview token, GPU lock and cancellation.

## The Qwen case study

The inherited adapter passed **3/12 functional and 0/12 strict-format tasks**.
Scaling LoRA B factors by 0.5 in layers 18–23 reached **11/12 functional, 0/12 strict**.
Astra-authored edits improved over the inherited adapter but did not beat that scalar
baseline. This is partial recovery on reused development tasks, not proof of unseen-task
or privacy capability preservation. See the [beginner-readable draft](docs/papers/qwen-adapter-repair-draft.md).

The repository contains tooling, portable fixtures, edit examples and a curated
results summary. Private raw runs, task/evaluation stores, model weights, local
configuration, credentials and old Git history are excluded. Import descriptors
for the original investigation require separately supplied local artifacts.

## How general is the workbench?

Experiment definitions, pinned task packs, acceptance rules, candidate lineage and
saved-response reports are reusable. The executed repair case is Qwen-specific;
recognizing another model's metadata does not certify that its adapters can be edited.

Moving from Qwen coding repair to a model that follows a particular W3C standard
also changes what success means. Python tests and fence checks cannot establish
standards conformance. That needs a pinned specification, requirement-linked cases,
a suitable evaluator and guards for behavior the edit must preserve. The layer range
that helped Qwen is evidence for that case, not a universal editing recipe.

[Current generalization boundaries and the W3C comparison](docs/generalization.md)
distinguish existing capabilities from work still needed. No W3C repair experiment
or browser-conformance evaluator is claimed here.

## Dependencies and limits

- Evidence viewing, bookkeeping and the synthetic example use the Python standard library.
- Functional execution requires Linux Bubblewrap/seccomp; there is no host fallback.
- Subject-model generation requires compatible CUDA/model files and `.[gpu]` dependencies.
- Saved/live activation support uses optional `.[trace]` dependencies; no model is downloaded automatically.
- Other model families are recognized during intake; runtime/edit compatibility is not certified.
- Activation differences are observations, and update energy is magnitude rather than preserved capability.

## Repository layout

```text
src/weight_space_lab/   CLI, task packs, provenance, reports and browser modules
tool/                  execution, edits, evaluator, sandbox and earlier UI
tests/                 synthetic unit and browser DOM checks
examples/              portable content and numerical edit examples
docs/                  guides, architecture and curated case-study draft
scripts/               developer/release helpers
tools/                 adapter inspection utility
```

See [architecture](docs/architecture.md), [contributing](CONTRIBUTING.md),
[security](SECURITY.md) and the [export audit](docs/maintainers/github-export.md).
The [MIT License](LICENSE) covers this project's code and accompanying documentation.
Third-party code, model weights, adapters and datasets retain their applicable terms.
