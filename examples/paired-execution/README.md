# Paired-context execution bridge

This example describes workbench configuration. It supplies no research dataset,
training change, recommended edit target or executable model download. Existing
packs and historical evidence are never rewritten by preparation.

## Inputs

1. An existing hash-pinned functional task pack with named development splits.
2. A hashed generation-case manifest linking each logical task to **two** oracle
   task IDs, labelled `privacy` and `functional`, and two complete prompt variants.
3. An existing local runtime TOML, base model and V1 LoRA adapter.
4. The existing evidence root and a current offline accounting report/manifest.
5. Explicit generation-attempt and cumulative GPU-job-time limits.

Add this section to a new version of the owner's pack definition (the workbench
never silently patches an existing pack):

```toml
[generation]
manifest = "cases.json"
sha256 = "SHA256_OF_EXACT_CASES_JSON_BYTES"
```

See [cases.example.json](cases.example.json). Both oracle tasks must already be in
the pack, use the existing functional scorer, name the same callable entry point,
and belong to the same named split. Each requires reference/known-bad fixtures.
The manifest covers every opened oracle exactly once. Restricted holdout IDs are
not enumerated or opened. Extra requirement/citation metadata remains pack content.

If generated code imports `context`, put its Python source text in each oracle's
`context` field (`task.oracle.context`). The source is frozen with the task pack,
hashed into test identity, and mounted as read-only `/task/context.py` for both
fixture validation and scoring. The privacy and functional oracles for a case
must contain identical context text. Both prompt variants use that same scoring
context, even if their displayed context wording differs. The bridge does not
read `variants-draft/` or infer a context from metadata. Keep only the task support
module in this field, not expected results or test/reference code. The source is
limited to 64 KiB; arbitrary host file paths/directories are never mounted.

By default, 24 logical tasks means 48 oracle entries, 48 prompt variants, four conditions,
**96 physical answers and 192 oracle applications**. The implementation derives
counts from the frozen pack; it does not hardcode 24, six tuning tasks, or list order.
`expected_cases` catches an owner/configuration disagreement before execution.

## Avoid regenerating base answers for each candidate

The four-condition baseline remains the default. For a later edited adapter, use
an explicit top-level selection in a **new** execution descriptor:

```toml
conditions = ["v1-without_reminder", "v1-with_reminder"]
adapter_path = "/absolute/path/to/edited-adapter"
```

The `v1` slot always refers to that descriptor's adapter, including an edited
candidate. With 24 logical tasks this generates **48 answers and 96 oracle
applications**, rather than 96 answers and 192 applications. Set attempt/runtime
budgets explicitly for the selected workload; omitted conditions are never
silently generated. Other nonempty unique subsets of the four supported condition
names are accepted. A base-only run cannot be used for adapter acceptance.

The preview, worker, accounting gate, resume, CLI table and UI all use the frozen
selection. Unrequested base columns are omitted, not reported as failures or
reused results. No saved answer is automatically copied from another job. Keep
base evidence in its original baseline execution; `execution compare` can compare
candidate-only and full baseline jobs when their pack, base, configuration,
prompt tokens and recorded runtime match. Acceptance still uses the declared
V1-without-reminder metric and constraints. Changed or missing measurements cannot
be promoted to a pass by leaving a condition out.

## Prepare and inspect without model execution

Copy [execution.example.toml](execution.example.toml), replace placeholders, then:

```bash
lab execution prepare /path/to/execution.toml --workspace workspaces
lab execution preview new-paired-experiment --workspace workspaces
lab report new-paired-experiment --workspace workspaces
lab report new-paired-experiment --workspace workspaces --format table
```

Preparation hashes local files and freezes a request; it does not load tensors,
run inference, change a chat template, or invoke an assistant. The shared loader
still uses the existing Qwen-compatible NF4/BF16 greedy non-thinking profile and
explicitly disables saved model sampling defaults. Other model families have not
been certified by this bridge.

The legacy entry point delegates to the same preparer:

```bash
python -m tool.edit_experiment --execution /path/to/execution.toml \
  --pack /path/to/pack.toml --workspace workspaces
```

## Run only when explicitly requested

Open the existing app on port 8765. Under **Paired-context executions**, open the
prepared job, select **Preview execution**, review counts/budgets, then **Start
prepared execution**. No separate server or port is required. Refresh is read-only
apart from logging evidence exposure. Host/Origin/session-token/CSP rules remain.

Headless start uses the request digest returned by CLI preview:

```bash
lab execution start new-paired-experiment --plan-token PREVIEW_TOKEN --workspace workspaces
lab execution status new-paired-experiment --workspace workspaces
lab execution cancel new-paired-experiment --plan-token PREVIEW_TOKEN --workspace workspaces
lab execution score new-paired-experiment --workspace workspaces
lab execution resume new-paired-experiment --plan-token PREVIEW_TOKEN --workspace workspaces
```

Run execution commands using a Python environment with the GPU extras installed;
the standard-library-only evidence environment cannot generate. On the existing
machine, the canonical browser service already uses the established GPU runtime.
For headless use of that same environment, invoke its Python with
`PYTHONPATH=src:. /path/to/gpu-python -m weight_space_lab.cli execution ...`.
No environment installation, model download or job is performed by this example.

CLI and browser use the existing runner and the same GPU lock. Each completed
cell is saved before scoring and resumes without duplicate generation. Interrupted
attempts with no saved answer remain charged against the attempt cap. Runtime is
cumulative across cancel/resume; an unclosed clock conservatively includes the
interval until recovery rather than renewing the limit. A worker process deadline
also limits orphaned execution. Changed engine/input identities refuse resume.

If an answer was saved but scoring was interrupted, explicitly run `execution
score` before resume. The accounting gate refuses generation until both scores
are present and current. It also continues to verify the original evidence root;
a fresh output directory does not bypass that anchor. Legacy single-oracle
accounting inventories paired answers but refuses to silently score them once.

## Read results

The UI and report show a row per logical task and a column per model/context:
base without/with reminder, V1 without/with reminder. Each cell has separate
privacy and functional passes, separate strict results, termination, and the
single raw saved answer. Summaries preserve named split labels and measured
versus planned denominators. Missing results are unmeasured, never implicit fails.

A privacy pass only means that oracle's tested requirement passed. It is not a
broad privacy or standards-compliance claim. Showing check outcomes records
exposure. Check tasks used in an acceptance constraint are also marked as used
for selection; they must not later be described as untouched confirmation.

## Edit controls

`selection` and `constraints` reuse the existing acceptance service. They apply
to the **V1 without-reminder** condition when comparing executions. Use oracle
`task_ids` to select privacy or functionality, without creating a new scorer.
For per-task no-regression guards, declare one constraint per functional task;
an aggregate guard alone can hide offsetting pass/fail flips. No preservation-loss
guard is fabricated: it requires a separately implemented, explicitly chosen input.

```bash
lab execution proposals new-paired-experiment --parent V1_HASH_OR_ID --workspace workspaces
lab execution compare edited-experiment --against baseline-experiment --workspace workspaces
```

Proposals expand only the declared layers, projections, multipliers and grouping;
they do not execute edits. The owner supplies candidate adapter artifacts through
existing edit tools and prepares a separate descriptor bound to that adapter.
`compare` requires matched pack/base/runtime, records every decision and its
reason, and records an incumbent change only when the declared rule accepts.
Historical experiments retain their original hardcoded schedules/rules; they are
not relabelled or rerun by this feature.

### Export from V1 without the old experiment

The exporter accepts any compatible ordinary LoRA parent; no Experiment 1 run or
checkpoint-63 audit is required. For example, with owner-supplied local paths:

```bash
python -m tool.programmer_artifact --source /path/to/v1 --parent-id v1 \
  --work /path/to/proposal-work --destination /path/to/new-candidate \
  --provenance /path/to/provenance.json
```

It computes the source parent's effective-update norms on CPU, or reuses its
verified manifest audit. Retained update energy defaults to that immediate parent
and records its weight/config hashes in `retention_reference`. This is magnitude,
not capability retention, and can exceed 100%. A zero-energy reference produces
`null` with an explicit reason rather than a fabricated percentage.

For a chain of edits, add `--reference-adapter /path/to/v1` to keep the denominator
fixed to V1 while recording each actual immediate parent independently. Unknown
or incompatible LoRA pairs and stale parent manifests are refused. Source, fixed
reference, and unselected tensors remain unchanged. The optional legacy
`--reference-experiment DIR --reference-key 63` audit path remains compatible with
old Experiment 1 commands; it is not used by the new default path.

The trusted external-programmer exporter now defaults to `--write-scope B` and
refuses A proposals. Broader writes require explicit `--write-scope A+B` and are
recorded in the candidate manifest.

## Cumulative Astra budget

Copy [api-budget.example.toml](api-budget.example.toml), set authorized caps and
pinned rates, then explicitly initialize one ledger for the whole campaign:

```bash
lab api-budget init /private/path/campaign-budget.json --limits /private/path/api-limits.toml
lab api-budget status /private/path/campaign-budget.json
python -m tool.programmer_api --session NEW_SESSION --prompt REVIEWED_PACKET \
  --budget-file /private/path/campaign-budget.json
```

There is no default monetary authorization. New API requests refuse a missing
budget. All sessions share the ledger's request/token/USD caps. Reservations are
locked and persisted before network access; unknown, failed or interrupted calls
remain charged. Completed provider usage may settle a reservation exactly once.
Input reservations conservatively include previous context and output ceilings;
prices are owner-pinned estimates, not provider billing guarantees. A usage
reservation overrun blocks later requests. Recovery polls reuse the original
reservation and do not create a new generation request. Never delete/reset the
ledger to obtain more budget. Credentials stay outside prompts, guests and reports.

## Implementation boundary

This bridge adds execution/reporting primitives, not autonomous ML research. It
does not author privacy tests, repair training data, tune training, run activation
patching, select research targets, call Astra automatically, or repair a model by
itself. No task, GPU run, API call or real weight edit is launched by adding it.
