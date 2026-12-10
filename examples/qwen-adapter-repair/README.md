# Qwen adapter regression repair: agent experiment handoff

Use this brief to start a **new, bounded weight-editing experiment** with Weight
Space Lab. The existing Qwen investigation is reference evidence, not a writable
experiment to resume. This document does not claim that the new experiment has
been configured, authorized for execution or run.

## Objective

Investigate a behavioral regression in an ordinary LoRA adapter and test whether
a targeted persistent edit improves the behavior without losing the declared
functional behavior. Use the inherited Qwen coding/formatting regression as the
worked example.

**Suggested first objective:** increase strict-format passes while preserving
functional Python-test passes. Confirm this objective and its precise acceptance
policy with the owner before freezing the new experiment.

The deliverable is a reproducible experiment and candidate artifact or a clear
negative result—not another unbounded investigation or a broad tool rewrite.

## Workspace and first reads

Open your Weight Space Lab checkout. Raw historical artifacts are not included in this source repository.

Read these files before planning execution:

1. [Agent constraints](../../AGENTS.md).
2. [Current tool overview](../../README.md) and [full user guide](../../docs/user-guide.md).
3. [Architecture boundary](../../docs/architecture.md).
4. [Conversational intake](../../docs/refactor/conversational-intake.md).
5. [Task packs and acceptance](../../docs/refactor/task-packs-and-selection.md).
6. [Sandbox evaluator](../../docs/evaluation.md) and [runner contract](../../docs/runner-validation.md).
7. [Candidate-finding descriptors](investigations.json), [tutorial](tutorial.md)
   and [curated case-study draft](../../docs/papers/qwen-adapter-repair-draft.md).
8. [Strict-repair reading guide](strict-repair/experiment.toml).

Start your own server on port 8765. The saved investigation desk requires importing
separately supplied evidence; its presence is not implied by installing this repository.

## What is already known

These are saved results on **12 development tasks**, not new measurements or
general capability estimates:

| Historical variant | Functional / 12 | Strict / 12 |
| --- | ---: | ---: |
| Base anchor | 12 | 12 |
| Inherited final adapter | 3 | 0 |
| Checkpoint 21 rollback | 10 | 0 |
| Half-strength adapter updates in layers 18–23 | 11 | 0 |
| Earlier Astra directional edit | 9 | 0 |
| Earlier Astra plus half-strength | 10 | 0 |
| Later Astra reflection from half-strength | 10 | 0 |

The last reflection was rejected. Functional recovery and requested formatting
are separate problems. The half-strength candidate is a useful reference, not a
confirmed full repair. Layer/projection interventions found sensitive targets;
they did not prove where the original defect lives. Merged/unmerged equivalence
is not established. Do not infer preserved privacy capability from update energy.

The first six development tasks were used for tuning and the other six were
reused in acceptance. Both sets are exposed development evidence. Real holdout
content must remain unopened during this work.

The frozen imported measurement matches `measurements/astra-format-edit-trial.json`
with SHA-256:

```text
8e5a0b2afa802ba3824e029a59e671f20aff1cdf2a53836c90e5014a5b9f247a
```

Existing candidate and activation views are useful context. Observational
captures cover only selected layers and positions on `coding-01`; a heatmap is
not causal diagnosis, a generated answer or a functional evaluation.

### Later probe evidence must not be lost

The subsequent strict-repair screening identified `bottom-24-all` as a qualifying
screen candidate: adapter contributions in layers 0–23 were disabled while all
base transformer blocks remained active. The recorded retained prediction-loss
advantage was about 83.9%, with about 35.2% retained update energy. These are
teacher-forced/proxy measurements, not demonstrated functional, strict-format or
privacy-capability preservation.

Complete-answer confirmation was still pending in the handoff context. If the
owner wants to continue that investigation, first inspect the saved probe plan
and status and decide whether confirmation is the next experiment. Do not rerun
the full screen or jump directly to another geometric edit merely because the
older twelve-task table still has zero strict passes. New execution still needs
the selected scope, inputs and explicit budget.

## Inputs that must be supplied or confirmed

Do not invent these inputs or silently inherit them from an old job:

| Input | How to resolve it |
| --- | --- |
| New experiment ID and objective | Owner confirms the target behavior and selection metric |
| Local base model and revision | Bind the actual installed model; the historical base is Qwen/Qwen3-8B at revision `b968826d9c46dd6066d109eabc6255188de91218` |
| Starting adapter | Owner chooses the inherited adapter or an existing candidate; half-strength is a proposed starting point for formatting work |
| References and controls | Declare the clean base, inherited adapter and relevant scalar/rollback controls; do not select comparators after inspecting final results |
| Task pack | Use an explicit, pinned development pack with functional oracles and known-good/bad fixtures |
| Acceptance and preservation rules | Declare count/rate units, improvement threshold, guards and comparison references before running |
| Search budget | Explicit candidate count and execution-time limits; include controls and retries in the resolved execution plan |
| Execution scope | Identify the exact diagnostic, edit operator/selector and permitted stages |

Current CLI intake requires an existing task pack. It does not generate test
packs or certify that the tests adequately represent the user's intent. Existing
task formats are documented in the user guide. Never read `evaluation/tasks.json`
or a real holdout manifest just to construct a development pack.

## Step 1: prepare a new definition

The dedicated CLI environment supports the reusable setup and evidence commands:

```bash
cd /path/to/weight-space-lab
source .venv-lab/bin/activate
lab start --workspace workspaces
```

Suggested initial description:

> Investigate the Qwen adapter's strict Python response-format regression. Test
> targeted LoRA edits that increase strict passes while preserving functional
> passes. Use a new experiment and keep the earlier investigation frozen.

`lab start` explicitly invokes the configured intake assistant. It extracts the
objective and guards, asks for missing inputs and returns a reviewable plan.
Local paths, experiment ID and budgets come from the owner. Metadata recognition
is not tensor compatibility or weight verification.

For a headless draft, substitute confirmed paths, ID and budget values:

```bash
lab start "Improve Qwen strict Python formatting while preserving functional passes" \
  --base /models/confirmed-base --adapter /models/confirmed-starting-adapter \
  --task-pack /experiments/confirmed-pack/pack.toml --id new-qwen-repair-trial \
  --max-candidates 10 --max-gpu-minutes 30 \
  --non-interactive --workspace workspaces
```

The numeric limits above are **illustrations, not authorized budgets**. Replace
them before invoking the command. `--plan-only` suppresses definition approval;
it does not suppress the intake-model request.

After review, the exact definition can be created with:

```bash
lab start --create SESSION_ID --plan-token REVIEWED_TOKEN --workspace workspaces
```

This produces `created_not_executed`. It creates a saved-response experiment,
not a GPU experiment. The current recipe uses named tuning/check splits, one
additional tuning pass and incumbent-relative preservation guards. Confirm those
defaults or author the acceptance TOML manually if they do not fit this experiment.

## Step 2: resolve the execution gap before claiming a run

The current generic workflow cannot execute model generation, diagnosis or
adapter edits from the intake definition. `lab diagnose`, `lab draft run` and
`lab final run` are not implemented. Do not invoke imaginary commands or report
the experiment as running after creating its definition.

The earlier execution components are real and can be reused:

- `tool/runner.py`: durable jobs, GPU lock, cancellation/resume and receipts.
- `tool/generation_gate.py`: saved-output accounting before new generation.
- `tool/edit_loop.py`: existing scale/project edit functions and selection logic.
- `tool/weight_edit.py`: existing persistent zero-B writer.
- `tool/activation.py`, `tool/candidate_trace.py`, `tool/ablation.py`,
  `tool/format_localization.py`, `tool/strict_probe*.py`: existing diagnostics.
- `tool/evaluate.py`, `tool/sandbox.py`: the sandboxed functional scoring path.

Inspect the chosen path before changing it. Implement only the missing bridge
required for the agreed Qwen experiment: bind the approved configuration and
artifacts to a new runner request, write candidates to separate artifacts, score
their saved responses and record their lineage/results in the new experiment.
Finish source changes and offline checks before launching a long-running job;
runtime source changes can invalidate resume.

Keep new jobs/candidates under a separate experiment workspace. Do not redirect
new execution into frozen original `runs/` or `weights/` stores. The accounting
gate must still validate the relevant saved-output inventory; a new directory
must not bypass it. Do not move configuration or old artifacts merely to make
an existing execution script accept them.

The dedicated CLI environment is not a newly certified GPU environment. The
existing GPU runtime remains at `/path/to/gpu-environment`;
use the documented runtime only after checking the chosen job's compatibility.

## Step 3: conduct one bounded edit experiment

1. **Freeze identity and protocol.** Verify selected model/adapter files, revision,
   tokenizer/template, exact prompts, decoding settings, scorer and task hashes.
   Keep `use_model_defaults=False` for the intended generation profile. Record
   precision, quantization, seeds and termination settings.
2. **Establish controls.** Reuse historical responses only if the saved identities
   and input/runtime contracts genuinely match. Otherwise generate the declared
   baselines through the gated runner and score them. Do not rerun already usable
   evidence simply because it is on a different screen.
3. **Run a targeted diagnostic if needed.** Use selection tasks and an explicit
   layer/projection scope. Compare matched prefixes for activation observations.
   A first-token gain is screening evidence, not full strict success.
4. **Specify one persistent edit.** Record its parent, exact tensors, operator,
   parameters, motivating evidence, expected benefit, counter-evidence and a
   falsification criterion. Default to ordinary LoRA B-only edits. Do not train
   A/B or base matrices, bypass base layers or use an external proposer implicitly.
5. **Write a new candidate artifact.** Verify finite values, tensor shapes/dtypes,
   persisted reload, parent/config integrity and unchanged unselected tensors.
   Hash the artifact and save the edit specification and source references.
6. **Evaluate behavior.** Generate under the matched approved protocol, then run
   functional tests only in the verified sandbox. Report functional, format and
   combined strict outcomes separately, including per-task regressions.
7. **Record the decision.** Apply the frozen acceptance rule. Keep failed and
   rejected attempts. Compare against declared controls; distinguish edit size
   and retained-update energy from behavioral preservation.
8. **Stop at the declared boundary.** Stop when the budget/criterion requires it.
   A repeated check is development evidence. Do not open real holdout data or
   start another search after final-data exposure under the same clean claim.

The complete loop above is the experiment's intended execution contract, not a
claim that every generic orchestration stage is already implemented. Stage only
what the selected, validated execution path can actually perform.

## Required outputs

- Frozen new experiment configuration, task/split identities and acceptance rule.
- Baseline/control results or explicit hash-checked reuse receipts.
- Diagnostic result and cited target, if a new diagnostic was required.
- Every candidate attempt with parent identity, edit specification and artifact hash.
- Per-task functional/format/strict results and acceptance/rejection reasons.
- One concise comparison table: candidate, reference, edited scope, functional
  passes, strict passes, regressions, update/edit magnitude and decision.
- If a candidate qualifies: separately saved adapter and fresh-process reproduction
  evidence, within the approved budget. Otherwise an explicit negative result.
- Links to the new experiment's saved evidence in the workbench, plus any current
  UI/import limitation. Do not rewrite the frozen project's winner or ledger.

## Non-negotiable boundaries

- Preserve original runs, weights, measurements, review bundles and local config.
- Do not use real holdout content, the separate cloud-training/evaluation project,
  or privacy benchmark material as tuning input for this experiment.
- No new model downloads, paid compute, external programmer API calls or publishing
  are authorized by this brief. Establish those scopes separately if needed.
- No generated-code execution outside the verified sandbox. Infrastructure
  failure is not a wrong-answer score or permission to use host execution.
- Do not relax extraction or tests after seeing results to manufacture a repair.
- Keep the single runner/GPU lock, canonical UI port, preview/token/start and
  explicit cancellation/resume semantics.

## First response expected from the receiving agent

Summarize the selected objective, list the missing inputs from the table above,
and propose the smallest executable experiment using the current code. Identify
the minimal integration gap honestly. Once the inputs and concrete plan are
approved, implement that bridge and run the bounded experiment rather than
repeating the full historical investigation or redesigning the UI.
