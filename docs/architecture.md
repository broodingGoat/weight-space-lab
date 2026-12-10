# Architecture and repository layout

## Two stacks with a deliberate migration boundary

`src/weight_space_lab/` supplies the reusable `lab` CLI and evidence application:

- Tasks and experiments: `tasks.py`, `experiments.py`, `acceptance.py`, `scoring/`.
- Provenance and reports: `identity.py`, `events.py`, `reports.py`, `comparisons.py`.
- Frozen imports and attachments: `projects.py`, `imports/`, `context.py`,
  `inspection.py`, `probe_jobs.py`.
- Assisted setup: `intake.py`, `intake_cli.py`, `model_metadata.py`.
- Optional commentary: `interpreter.py`, `descriptions.py`, `explanations.py`.
- Browser: `web_app.py` plus static modules/assets under `web/`.

`tool/` contains the existing execution stack: shared runner, generation gate,
Qwen loaders, diagnostics, persistent edits, sandbox evaluator and legacy UI.
These components already execute experiments but are not yet the generic workflow
behind `lab start`. Keep the boundary explicit rather than presenting setup as
successful execution.

## Data paths

```text
plain-language intent → intake model → validated plan → frozen definition
                                                      ↓
saved candidate responses → scorer → ledger/decisions → report/browser

saved execution/capture → verified import/attachment → investigation desk
```

Intake calls its configured provider only when invoked. Paths and budgets come
from explicit user inputs. Its metadata profiles do not establish tensor or
runtime compatibility. Model execution and trusted adapter writing are the next
integration boundary, not implicit behavior of the arrows above.

## Repository organization

| Area | Responsibility |
| --- | --- |
| Root README | Short orientation and current capability boundaries |
| `docs/user-guide.md` | Comprehensive newcomer workflow |
| `docs/refactor/` | Current reusable-workbench contracts and migration notes |
| `docs/maintainers/` | Release policy and public/private boundaries |
| `docs/papers/` | Curated case-study draft; raw research history excluded |
| `examples/toy-task-pack/` | Portable synthetic scoring example |
| `examples/qwen-adapter-repair/` | Case-study descriptors requiring separately supplied local evidence |
| `scripts/`, `tools/` | Development/review helpers and adapter audit utilities |
| `local/` | Ignored machine-local artifacts |

Runtime/evidence directories remain at their historical paths because receipts,
configured stores and recorded absolute paths depend on them. This organization
does not rewrite those records. New generated data belongs in an explicit
workspace, not inside package code.

## Packaging boundary

The installed runtime packages are `weight_space_lab` and the transitional `tool`
package. Packaging excludes local environments, model files, raw execution stores,
private configuration and restricted evaluation data. Source-distribution rules
are in `MANIFEST.in`; the release audit checks license, source tracking and Git-history
boundaries separately. A clean package is not proof that existing Git history is safe
to publish.

## Paired execution bridge

`execution.py` freezes a pinned generation manifest, named splits, two oracle
bindings per case, model identities, runtime profile, budgets, optional acceptance
and selector schedule. `tool.edit_experiment --execution` delegates to this same
preparer. CLI/browser preview tokens bind the exact frozen request. Only separately
prepared jobs under `workspaces/execution/` may start; imports stay read-only.

`tool.paired_worker` reuses the existing Qwen `Harness` and decoding configuration.
The existing `tool.runner` owns the GPU lock and cancellation; persisted cell files
allow completion without duplicate generations on resume. `job_budget.py` carries
runtime forward. Each saved physical answer receives independent privacy-labelled
and functionality-labelled observations from the existing functional scorer.

`generation_gate.verify_paired` verifies both the previous evidence-root report and
the new paired inventory. Legacy inventory recognizes these answers and refuses a
single-oracle evaluation shortcut. Known-good/bad fixtures validate before loading
the model. Scoring failure, changed prompt/runtime or a missing second score blocks
new generation. Reports use the existing exposure/decision ledger conventions.

`programmer_budget.py` adds an explicitly initialized campaign ledger shared across
API sessions. Reservation precedes network access; unknown outcomes stay charged.
Pinned prices are configured estimates. The trusted exporter defaults to B-only;
A+B requires an explicit scope argument. These controls do not invoke Astra or
choose a research target. See [the bridge guide](../examples/paired-execution/README.md).

## Generalization boundary

See [Generalization: Qwen repair versus standards-directed editing](generalization.md)
for what is content-configurable, what remains tied to the execution/evaluation
backend, and why new model/domain support needs measured compatibility rather than
only a new experiment TOML file.
