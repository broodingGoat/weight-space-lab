# External programmer trial

The external programmer is explicitly `gpt-6-astra`, reasoning effort `max`.
The trusted API client uses the Responses API with native tools disabled. Python
returned by the model is data until executed in a separate CPU sandbox. Credentials
are read by the API client and never enter the generated-code process, GPU worker,
browser, repository, or prompts.

This is an adaptation of the authors' Experiment 8 protocol, not an exact
replication. Our target is Qwen3-8B coding with frozen NF4/BF16, greedy,
non-thinking generation. The exporter defaults to LoRA B-only; A+B requires explicit `--write-scope A+B`. Only LoRA tensors can be saved; base projection
matrices are readable. The paper permitted broader matrix writes. Python variables
restart between kernel calls; `/work` files and proposed edits persist. The
programmer receives six tuning examples, not check/holdout prompts or training data.
No gradient fitting is permitted. Scalar-only edits are rejected by the trusted
exporter. Historical scalar and gradient-derived experiments are separate controls.

The legacy Experiment 1 workflow described here supports subsequent programmed edits from an already edited adapter. Export with
`--parent-id scale-0p5` when using the saved half-strength source. Its signed
manifest must bind the source weights/config; untouched module norms come from
that parent, while retained energy keeps the original final-adapter denominator.
The new manifest records its actual parent. Evaluation binds and verifies both
the inherited original and the immediate parent independently, before/after the
run; source and candidate manifests/hashes are frozen. Earlier candidates and
their selection decisions remain historical evidence.

## Commands and artifacts

`python -m tool.programmer_api --session DIR --prompt FILE --key-file LOCAL_ENV --budget-file CAMPAIGN_LEDGER`
saves each provider request, response, receipt, answer, and extracted Python under
`DIR/turn-NNN`. It never executes that Python. By default the key comes from the
process environment. A key file is parsed as text, never sourced as shell code.
Neither credential value nor authorization headers are saved.

New requests additionally require an explicitly initialized cumulative campaign
ledger; see the [budget setup](../examples/paired-execution/README.md#cumulative-astra-budget).
Request/token/USD caps span sessions, uncertain calls remain reserved, and changing
session directories never replenishes the campaign. Old saved trials retain their
original receipts and are not rewritten by this change.

The initial trial permits at most three completed programmer turns and four API
attempts. Requests have a 12,000-token ceiling, with an explicit 32,768-token option
for a continuation after reasoning exhausts the smaller ceiling. Both include
reasoning tokens. An incomplete attempt is not a successful programmer turn.
Failed attempts require the explicit `--continue-after-failed` flag. There are no
automatic new-generation retries. Background requests use provider storage and
persist their response ID for diagnosis; polling adds no new generation requests.
Each background request has a 900-second polling deadline, after which the client
requests cancellation. Inspect the receipt before retrying any interrupted request.
`python -m tool.programmer_api --recover-turn DIR/turn-NNN --key-file LOCAL_ENV`
polls that saved response once and saves a completed program without creating
another generation request.

`python -m tool.programmer_sandbox --program FILE --work DIR --adapter DIR --base DIR --output FILE`
runs reviewed code inside Bubblewrap with a cleared environment, no host home
directory, no GPU devices, a private network namespace, read-only model files,
and seccomp denial of sockets/process creation. It fails closed. CPU time, address
space, file size, output, and wall time are bounded; the supervisor monitors work
directory size. Disk quota is monitored, not an atomic filesystem quota. Only
`/work` is writable and persisted. This is a local Linux sandbox, not a claim of
protection against kernel vulnerabilities. Tests exercise real containment on tiny
tensors; a separate preflight exercised this machine's actual adapter and base.

The tensor interface is `NAMES`, `SHAPES`, `load`, `load_original`, `load_base`,
`load_effective`, `save_edit`, `drop_edit`, and `edited`. Original means the final
inherited adapter, not a checkpoint rollback. Each `load` returns a CPU copy.
Gradients are disabled in the guest; adherence to the no-gradient research rule
also depends on reviewing the saved program. The sandbox is not a proof that
arbitrary numerical code cannot implement optimization manually.

`python -m tool.programmer_artifact --source DIR --parent-id v1 --work DIR --destination NEW_DIR --provenance FILE`
revalidates every proposed tensor in the trusted host, rejects unknown matrices,
shape/dtype changes, nonfinite values and whole-tensor scalars, writes a separate
adapter, and verifies a safetensors reload. Unselected tensors and the original
adapter must remain unchanged. For a fresh parent, effective BA norms are computed
on CPU; an existing parent manifest must verify before its audit is reused. No
old experiment or checkpoint audit is required. Retained update energy defaults
to the immediate parent, with its identity recorded in `retention_reference`.
Use `--reference-adapter DIR` to keep a fixed V1 denominator across an edit chain.
A zero-energy reference gives an explicitly undefined ratio. The optional legacy
`--reference-experiment DIR` path still defaults to audit key 63; `--reference-key`
can choose a different recorded audit. Historical trials remain unchanged.

`python -m tool.programmed_trial --source PREVIOUS_EXPERIMENT --adapter NEW_ADAPTER --session API_SESSION`
prepares one evaluation job. Launch it using the existing browser **Start prepared
experiment** action or `python -m tool.runner start runs/NEW_ID`. The same durable
runner enforces the GPU lock, saved configuration, cancellation, and generation
accounting gate. A partial trial with generated evidence refuses a blind duplicate
evaluation; inspect its saved outputs before recovery. Automatic mid-candidate
resume is not implemented. Headless replay uses the frozen request and saved
adapter, with no new API call.

The job reuses saved base, final, checkpoint-21, and half-strength evidence, then
generates twelve new development responses for one programmed candidate. It
scores them in the existing isolated functional evaluator, preserving strict and
lenient columns. Selection requires lexicographic tuning improvement over the
half-strength incumbent and no check regression. It reloads the programmed
candidate in a fresh GPU process and checks all twelve output-token sequences.
The check set has already been reused; it is not an untouched holdout. Holdout
and privacy retention remain unmeasured.

The browser shows the actual programmer code, execution output, candidate SHA,
task scoring, and correct fresh-process verification target. Existing candidate
activation comparison can inspect a completed candidate against its recorded
parent. Browser actions evaluate prepared adapters; API programmer requests are
currently CLI-driven. No automatic external proposer/edit/evaluate iteration is
exposed as a browser action yet.

Protocol source: [authors' Experiment 8 record](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md).
Transport reference: [OpenAI background responses](https://developers.openai.com/api/docs/guides/background).

Check current results in the saved experiment and portable measurements; the
existence of this machinery is not evidence of a repaired model.
