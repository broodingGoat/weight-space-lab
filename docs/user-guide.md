# Weight Space Lab: user guide

A local workbench for investigating LoRA adapter regressions. Compare candidate
adapters, inspect task-level behavior and saved activations, and trace results
back to the intervention and evidence that produced them.

**Status: experimental.** The first worked example is an inherited Qwen adapter
with a coding and formatting regression. The reusable CLI supports experiment
setup, saved-response scoring and provenance. Its automated, multi-model
diagnose → edit → evaluate workflow is still being connected.

This guide describes the implementation as of **December 8, 2026**. It concerns
the workbench in this directory; the parent repository's cloud-training pipeline
is a separate project and is not part of this workflow.

The tool is [MIT-licensed](../LICENSE). See the [generalization note](generalization.md)
for the difference between reusable experiment setup and validated model/domain support.

## Choose your starting point

| Your goal | Start here | Model or GPU needed? |
| --- | --- | --- |
| Understand the existing investigation | [Browse saved evidence](#browse-saved-evidence) | No |
| Try the reusable scoring workflow | [Run the synthetic example](#run-the-synthetic-example) | No |
| Describe a new experiment conversationally | [Start with the CLI assistant](#start-with-the-cli-assistant) | A running assistant endpoint; subject-model weights are not loaded |
| Configure an experiment yourself | [Author tasks and acceptance rules](#author-tasks-and-acceptance-rules) | No for configuration; functional scoring requires the sandbox |
| Run existing Qwen generation or edit experiments | [Use the existing execution tools](#use-the-existing-execution-tools) | Compatible local model files and GPU environment |

## What works today

| Capability | Current implementation |
| --- | --- |
| Investigation desk | Paired saved responses, candidate comparisons, interventions, target-finding evidence and attached activation captures |
| Conversational setup | `lab start`: LLM-assisted objective extraction, clarification, explicit inputs, validated plan, approval and resumption |
| Content-defined experiments | TOML metadata and acceptance rules; pinned JSON task/split files; immutable definitions |
| Scoring | Existing diagnostic and functional scorers, validated against known-good/bad fixtures |
| Selection bookkeeping | Every submitted candidate, acceptance reasons, incumbent changes and split-exposure events |
| Candidate budget | Enforced for definitions that declare a submission limit; includes baseline, failed and repeated submissions |
| Saved NNsight evidence | Verified copies of supported completed candidate traces; missing coverage stays unavailable |
| Qwen execution | Earlier model generation, reversible interventions, persistent edits and a shared browser/CLI runner |
| Other model families | Intake recognizes dense Qwen2/Qwen3, Llama and Mistral metadata; this is **not** verified editing or generation support |

The conversational setup currently creates a **saved-response experiment**.
Approving it does not launch diagnosis, generate subject-model responses or edit
weights. New saved-response experiments open in the report view; they do not yet
receive every imported-project investigation-desk feature automatically.

## Open or install the tool

### In a separate checkout

Use Python 3.11 or newer and a new virtual environment:

```bash
python3 -m venv .venv-lab
source .venv-lab/bin/activate
python -m pip install -e .
lab --help
```

The evidence reader, planning and bookkeeping use the standard library. GPU
execution has optional dependencies under `.[gpu]`; NNsight is under `.[trace]`.
These extras require a compatible tested runtime. Installing them does not certify
a model architecture, configure CUDA or download model checkpoints.

Historical runs, model weights and imported workspaces are local artifacts and
may be absent from a fresh checkout. The synthetic example below is the portable
starting point when those artifacts are unavailable.

## Browse saved evidence

After starting your own server, and importing any separately supplied evidence:

- [Workbench home](http://localhost:8765/workbench/): imported projects,
  saved-response experiment reports and recorded probe jobs.
- [Project 1 investigation desk](http://localhost:8765/workbench/desk?project=qwen-adapter-repair):
  connected candidate, task, intervention and capture inspection.
- [Existing execution interface](http://localhost:8765/): the earlier Qwen workflow.

Use **port 8765**. In VS Code Remote/WSL, open the **Ports** tab, forward `8765`,
then use **Open in Browser**. Use VS Code's forwarded address if it differs from
localhost. The earlier mock on port 8767 is not the live workbench.

For standalone evidence viewing, when no existing application owns the port:

```bash
lab serve --workspace workspaces --port 8765
```

Standalone URLs are `http://localhost:8765/` and `/desk`, rather than the existing
application's `/workbench/` mount. Run one listener; the server does not choose
another port automatically. The browser and CLI must use the same workspace to
see the same records.

### First-time desk walkthrough

1. **Overview:** read the project goal, recorded selection and limitations.
2. **Candidates:** choose the candidate, reference and development split.
   Rows follow numbered ledger order, first to last. This is experiment order,
   not checkpoint training order; missing creation timestamps are not invented.
   The scalar baseline remains labeled in its original position.
3. **Tasks:** inspect per-task functional and strict changes. Select a task and
   open **Responses** to compare raw answers, format outcomes and failing cases.
4. **Interventions / Edit:** inspect the actual parent, specification, recorded
   artifact identity, change summary and motivating evidence. An adapter edit
   applies across its responses; it is not a separate edit made for each task.
5. **Find targets:** inspect the earlier layer/module screens. **Draft from target**
   opens that exact evidence row in the original draft editor. Preview/save
   produces a separate unexecuted plan. Reference rows with no edited layers are
   identified as controls rather than offered as empty intervention targets.
6. **Activations:** open a saved capture for the exact task/reference/candidate
   pair. If none exists, select an explicitly listed available pair. The tool
   does not silently substitute a different capture.
7. **Traces:** inspect the saved run identity, overall capture duration, lineage
   and compatibility checks. Per-forward-pass timings were not recorded for the
   attached captures, so no detailed execution waterfall is fabricated.
8. **Evidence:** inspect source identities, selection policy and attached coverage.

Selections stay in the desk URL, so reloading preserves the comparison. Viewing
the imported project does not rerun tests or start a model job.

### Reading scores and activations

| Term | Meaning |
| --- | --- |
| Functional pass | Code recovered by the functional scorer's lenient extraction passes all declared cases |
| Format pass | The scorer's declared response-format contract passes |
| Strict pass | The functional scorer's correctness and strict-format requirements both pass |
| Diagnostic syntax | A parsing diagnostic; it can remain unmeasured if extraction fails |
| Update energy retained | Effective adapter-update magnitude relative to a recorded reference; not preserved capability |
| Activation difference | A numerical difference at an identified module output and token position; not a fault probability |
| Unmeasured / unavailable | Required evidence is missing or unsupported; this is not a failed test or a zero |

The diagnostic scorer's format metric and the functional scorer's strict
extraction contract are distinct. A diagnostic-only task pack cannot establish
functional correctness or combined strict success.

Activation rows are captured layers; columns are exact token positions. The
attention view shows whole attention-module outputs, the MLP view shows MLP
outputs, and residual shows decoder-block outputs. These are not individual
attention weights, heads or neurons. Click a cell for recorded magnitudes,
relative difference and cosine similarity. Only captured positions/layers appear.

Next-token probabilities describe the token following the entire shared input.
They are separate from activation magnitudes. Token IDs distinguish capitalization,
whitespace and other tokenization differences. Supplied continuation tokens are
teacher-forced inputs, not spontaneous model output.

Project 1 has two attached candidate captures on `coding-01`: half-strength versus
inherited at layers 18/23, and earlier Astra versus inherited at layers 1/6/18/20.
Both display positions 52/53 out of 54 input tokens. This sparse observational
coverage does not identify a causal defect or establish a formatting repair.

See the [desk guide](../docs/refactor/investigation-desk.md) and
[activation integration notes](../docs/activation-integration.md).

## Run the synthetic example

This exercises configuration, scoring and recorded decisions with public saved
fixtures. It creates no model, generates no answers and needs no API or GPU.
Its artifact hashes identify teaching fixtures, not real adapters.

```bash
lab experiment create examples/toy-task-pack/experiment.toml --workspace workspaces-demo
lab score toy-format-trial --responses examples/toy-task-pack/responses/scalar-control.json --workspace workspaces-demo
lab score toy-format-trial --responses examples/toy-task-pack/responses/tradeoff.json --workspace workspaces-demo
lab score toy-format-trial --responses examples/toy-task-pack/responses/improved.json --workspace workspaces-demo
lab report toy-format-trial --workspace workspaces-demo
```

The baseline initializes selection, the tradeoff is rejected because its check
guard regresses, and the improvement is accepted. Repeating a scoring command
records another attempt; it does not overwrite the previous submission.

To view this workspace on a fresh machine with no running server, use
`lab serve --workspace workspaces-demo`. An existing server serving `workspaces`
will not automatically display a different workspace.

See the [task-pack tutorial](../examples/toy-task-pack/README.md).

## Start with the CLI assistant

The intake assistant helps describe an experiment. It is separate from the model
being investigated and from any optional external weight-edit programmer.

Configure an already running OpenAI-compatible endpoint in
`workspaces/intake.toml`. If that file is absent, use
[the intake example](../examples/intake.local.example.toml) as its template. Preserve
an existing configuration. Example:

```toml
[intake]
enabled = true
endpoint = "http://127.0.0.1:11434/v1/chat/completions"
model = "qwen3:8b"
max_output_tokens = 2000
max_calls_per_job = 3
timeout_seconds = 90
key_env = ""
```

The endpoint must already exist; this does not install a model or restart a
service. For authenticated endpoints, `key_env` names a dedicated environment
variable. Keep the key value out of configuration and prompts.

```bash
lab start --workspace workspaces
```

Describe the regression, for example: “The adapter writes working Python but
ignores the requested code fence. Improve strict passes while preserving
functional passes.” The assistant extracts an objective and preservation metrics
and can ask a focused clarification. Terminal prompts collect:

- Local inherited adapter and base-model directories.
- An existing task-pack TOML file and new experiment ID.
- Maximum scoring submissions and a GPU-minute planning limit.

Review the concrete plan and its assumptions. Type `create` to approve the frozen
definition or `no` to keep the plan. The result `created_not_executed` means
exactly that: generation, diagnosis and weight editing have not started. The new
definition appears under **Saved-response experiments** in a browser serving the
same workspace. Metadata recognition does not verify model tensors or weights.

The current intake recipe requires named tuning/check splits, at least one
additional tuning pass, and incumbent-relative preservation constraints on both
splits. Candidate limits include the baseline, failed and repeated submissions.
GPU minutes are recorded for future execution; this entry point cannot launch
a GPU job. Task-pack generation and automatic catalog recommendations are pending.

### Automation, review and resumption

```bash
lab start "Improve requested Python formatting" \
  --base /models/base --adapter /models/adapter \
  --task-pack /experiments/my-pack/pack.toml --id my-trial \
  --max-candidates 10 --max-gpu-minutes 30 \
  --non-interactive --workspace workspaces

lab start --resume SESSION_ID \
  --answer "Improve strict passes while preserving functional passes" \
  --non-interactive --workspace workspaces

lab start --create SESSION_ID --plan-token REVIEWED_TOKEN --workspace workspaces
```

Noninteractive statuses are `needs_inputs`, `needs_clarification` and
`ready_for_review`. Missing input flags can be supplied with `--resume`.
`--plan-only` suppresses the final interactive creation question. Creation requires
the reviewed token; changed task packs, metadata, inputs or scorer identities
require another preview.

Provider requests use a fresh context containing this intake's description and
clarification answers. No other experiment conversation, task content, oracle,
local path flag or provider credential is added. Requests are recorded and failed
or uncertain attempts remain counted; no automatic retry occurs. Here
`max_calls_per_job` means per intake session, not an experiment-wide token budget.

See [the detailed intake contract](../docs/refactor/conversational-intake.md).

## Author tasks and acceptance rules

Use [the example pack](../examples/toy-task-pack/) as a file-based template:

```text
my-experiment/
  experiment.toml        # Objective, task pack, baseline and acceptance policy
  pack.toml              # Split roles and pinned manifest hashes
  tuning.json            # Task IDs, paths and hashes
  check.json
  tasks/*.json           # Prompts, scorer choice, tests and validation fixtures
  responses/*.json       # Saved responses submitted for scoring
```

Each opened split manifest pins task files, and `pack.toml` pins each manifest.
Update hashes after editing content. A changed definition or scorer requires a
separate experiment; identical creation is idempotent. Holdout-role manifests
and task content stay unopened in this workflow.

A functional task supplies an `oracle` with the task ID, `split: development`,
function name, executable cases, a reference implementation and known-bad
implementations. A diagnostic task supplies known-good/bad response fixtures and
their expected diagnostic metrics. Fixtures are validated before candidate scoring.
Only the existing `functional` and `diagnostic` scorer kinds are available.

Example acceptance policy in `experiment.toml`:

```toml
schema_version = 1

[experiment]
id = "my-trial"
title = "Repair requested Python formatting"
goal = "Improve strict passes without reducing functional passes."
starting_artifact = "Description of the inherited adapter"
scalar_baseline_id = "scalar-control"
guard_suites = ["Functional non-regression"]
task_pack = "pack.toml"

[selection]
metric = "strict_pass"
kind = "pass_count"
split = "tuning"
direction = "maximize"
minimum_improvement = 1

[[constraints]]
metric = "functional_pass"
kind = "pass_count"
split = "tuning"
operator = "gte_incumbent"

[[constraints]]
metric = "functional_pass"
kind = "pass_count"
split = "check"
operator = "gte_incumbent"
```

`guard_suites` is descriptive; `constraints` enforce the policy. This example
requires strict-pass improvement and nondecreasing functional counts against the
current incumbent. Ties are rejected. Count-level guards can still allow individual
task regressions; inspect the per-task results. It needs a functional task pack.

The manual policy also supports finite continuous means, minimizing metrics,
absolute bounds and explicit task subsets. A policy cannot manufacture measurements:
an unmeasured selection or guard metric prevents acceptance. Paired confidence
intervals, staged scoring and multi-sample evaluation are not implemented here yet.

```bash
lab experiment create my-experiment/experiment.toml --workspace workspaces
lab score my-trial --responses my-experiment/responses/baseline.json --workspace workspaces
lab score my-trial --responses my-experiment/responses/candidate-001.json --workspace workspaces
lab report my-trial --workspace workspaces
```

Score the declared scalar baseline first, using its matching ID and category
`scalar_baseline`. Each response submission declares `candidate_id`, `category`,
`weight_sha256` and one `{task_id, text}` response for every opened task. Optional
token IDs are supported. The reusable saved-response path records a caller-declared
artifact hash; it does not itself open the weight file to verify that declaration.

Check results used in acceptance or shown during investigation are exposed
development evidence, not untouched confirmation data. Initial “clean” status is
a declaration, not proof of absence of exposure elsewhere. Reports and task-use
events retain the recorded exposure history.

See [task packs, scoring and selection](../docs/refactor/task-packs-and-selection.md).

## CLI reference

Most data commands accept `--workspace PATH`. Use `lab COMMAND --help` for exact
arguments. `projects` lists imported projects, not newly created experiment definitions.

| Command | Purpose |
| --- | --- |
| `lab start` | LLM-assisted setup, clarification and plan review |
| `lab experiment create CONFIG.toml` | Validate and freeze a saved-response experiment |
| `lab score ID --responses FILE.json` | Score a candidate submission and record its decision |
| `lab report ID` | Read attempt history, outcomes, incumbent changes and exposure |
| `lab import PROJECT.toml` | Import supported historical evidence as a read-only project |
| `lab projects` | List imported projects |
| `lab show ID [--measurement]` | Read imported metadata or its original measurement |
| `lab attach-evidence FILE.json` | Attach pinned investigations and change explanations |
| `lab attach-traces FILE.toml` | Attach verified supported saved NNsight captures |
| `lab draft preview PROJECT --request FILE.json` | Validate a separate unexecuted intervention draft |
| `lab draft show DRAFT_ID` | Read a previously saved draft |
| `lab describe-probe JOB FILE.toml` | Attach a reading guide to a saved probe job |
| `lab interpret-probe JOB` | Preview a separate result-interpretation request |
| `lab interpret-probe JOB --run` | Explicitly invoke the configured result interpreter |
| `lab serve` | Serve local evidence on port 8765 |

The original draft editor owns browser preview/save. Generic `lab diagnose`,
`lab draft run`, `lab final run`, `lab doctor` and `lab demo` commands do not
exist yet. The synthetic example above is not a tiny-model execution demo.

## Use the existing execution tools

The earlier stack under `tool/` implements Qwen generation, adapter interventions,
candidate captures, persistent edits and a durable shared job runner. Its browser
and CLI share a per-user GPU lock, persisted status and cancellation/resume
mechanisms. Resume is identity-checked and its granularity varies by job kind.
Exiting the browser does not necessarily stop a durable job.

Those execution paths are not yet driven by the new generic experiment TOML or
`lab start`. New response generation must pass the saved-output accounting gate.
Do not apply new configurations to historical jobs or change their accepted flags.
Ordinary/traced agreement and restoration controls are required for interpreting
completed captures. Generated Python executes only through the isolated functional
evaluator, never inside the server or GPU worker.

For a deliberately configured execution session, use the existing
[runner contract](../docs/runner-validation.md), [functional evaluator](../docs/evaluation.md),
[grouped interventions](../docs/grouped-interventions.md),
[format investigation](../docs/format-localization.md) and
[external programmer protocol](../docs/programmer-loop.md). The external programmer
is an explicit separate action, not an automatic consequence of using intake.

## Dependencies, files and extension points

| Operation | Requirements |
| --- | --- |
| Read evidence, plan, record decisions | Python 3.11+, standard library; browser for UI |
| Conversational intake or optional interpretation | Explicitly configured OpenAI-compatible endpoint; optional dedicated credential |
| Functional execution | Linux/WSL with verified Bubblewrap/seccomp containment; no host fallback |
| Subject-model execution | Compatible local GPU/PyTorch/Transformers/PEFT/Accelerate/bitsandbytes/safetensors runtime |
| NNsight capture | Compatible execution runtime plus the optional NNsight extra |
| Frontend checks | Node.js; there is no frontend build step for normal browsing |

Important locations:

```text
src/weight_space_lab/   reusable configuration, scoring, ledger, intake and UI
tool/                  existing Qwen execution, diagnostics and edit implementations
examples/              task packs, experiment descriptors and provider templates
tests/                 offline contracts, DOM checks and optional integration checks
workspaces/            local imports, experiment definitions, intake sessions and sidecars
runs/                  original execution evidence
weights/               original and historical candidate artifacts
measurements/          frozen summaries and provenance
config.local.toml      ignored machine-specific model configuration
```

Model weights, local paths, credentials and private run archives are not prerequisites
for reading the source package. Preserve original evidence and save new artifacts
separately. Imported Project 1 is immutable; intervention drafts and attachments
live outside its snapshot. The app is a loopback, single-user research tool with
Host/Origin, session-token and CSP checks; it is not a multi-user hosted service.

## Direction and known limits

The next goal is one connected, reproducible workflow:

```text
describe intent → validate configuration → establish baselines → diagnose targets
→ review edit → write candidate → evaluate → record decision → inspect evidence
```

Planned work includes architecture-aware ordinary-LoRA editing across selected
Qwen/Llama/Mistral implementations, one trusted operator/writer interface, verified
execution manifests and lineage, executable drafts, staged evaluation, matched
controls, uncertainty reporting and explicit execution budgets. Fresh experiments
will join the same investigation desk. A synthetic one-shot final-evaluation
protocol will be built before any real final-data access is considered.

Full-checkpoint editing, DoRA/rsLoRA, MoE, multimodal models, LLM judging and a
browser experiment wizard are outside the current implementation scope. A model
family recognized by intake is not evidence that its weights can already be edited.
No layer diagnostic or confidence label automatically guarantees repair or generalization.

The case study has demonstrated functional improvements while strict-format
repair remains unresolved. Reused development results do not establish broad
coding or privacy capability preservation.

## More detail and contribution checks

- [Case-study tutorial](../examples/qwen-adapter-repair/tutorial.md)
- [Import contract](../docs/refactor/import-evidence.md)
- [Target drafting and comparisons](../docs/refactor/target-drafts-and-comparisons.md)
- [Result interpretation](../docs/refactor/result-interpretation.md)

Use the appropriate unit, DOM and explicit integration checks described in those
documents. Real containment/model tests have additional environment requirements;
skipped or mocked checks are not evidence of a working sandbox or GPU backend.
The last intake increment passed 74 selected Python tests with one sandbox test
skipped, plus the DOM checks; its provider tests used simulated responses. This
documentation update does not constitute a new live-provider or GPU validation.
