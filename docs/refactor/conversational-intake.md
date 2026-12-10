# Conversational CLI intake

`lab start` uses an explicitly configured OpenAI-compatible endpoint to translate
a developer's description into a reviewable saved-response experiment. It is the
first increment of the connected workflow, not the complete diagnose/edit loop.

## Interactive use

Copy `examples/intake.local.example.toml` to `workspaces/intake.toml` and select an
already running model endpoint. This file is separate from the result interpreter
configuration. An optional dedicated API key is read from the named environment
variable; the key value never belongs in configuration, prompts or evidence.

```bash
.venv-lab/bin/lab start --workspace workspaces
```

Describe the regression in plain English. The LLM extracts the objective and
preservation metrics and may ask a focused clarification. The terminal collects
explicit local base and adapter paths, an existing task-pack path, experiment ID,
candidate-submission limit and GPU-minute planning limit. Nothing silently picks
a budget or opens model weights. A new task pack must currently be authored from
the existing template; task generation/catalog recommendations are later work.

Review the proposed goal, metadata bindings, task counts, guards, assumptions and
execution limits. Type `create` to approve the exact definition, or `no` to retain
the plan. Approval creates the experiment; it starts no GPU, model generation,
diagnostic or weight edit. The resulting report is available under Saved-response
experiments in the existing browser. Supply saved responses through `lab score`.

## Headless use and resumption

```bash
.venv-lab/bin/lab start "Improve requested Python formatting" \
  --base /models/base --adapter /models/adapter \
  --task-pack /experiments/my-pack/pack.toml --id my-trial \
  --max-candidates 10 --max-gpu-minutes 30 \
  --non-interactive --workspace workspaces

.venv-lab/bin/lab start --resume SESSION_ID \
  --answer "Preserve functional passes while improving strict passes" \
  --non-interactive --workspace workspaces

.venv-lab/bin/lab start --create SESSION_ID --plan-token REVIEWED_TOKEN \
  --workspace workspaces
```

Noninteractive calls return `needs_inputs`, `needs_clarification` or
`ready_for_review` as JSON. Resumption can also supply missing flags. `--plan-only`
suppresses the final interactive approval question. There is no blind `--yes`:
headless creation requires the token of a previously displayed concrete plan.

## Contracts and limits

- Each provider request has fresh system/user messages containing this intake's
  request and clarification answers. It receives neither other conversations nor
  task content, oracles, local path flags or provider credentials.
- The provider selects only existing boolean metrics. Paths, budgets and IDs come
  from explicit terminal inputs. Its output is schema-validated and quoted as
  TOML data; it cannot call tools, generate executable setup code or start a job.
- The current recipe uses named tuning/check splits, pass-count selection with
  at least one additional tuning pass, and incumbent-relative preservation guards
  on both splits. These defaults and model assumptions appear in the review.
- Functional/strict objectives require a functional task pack. Diagnostic scoring
  cannot establish functional correctness and may leave syntax unmeasured when
  code extraction fails. Unmeasured guards block acceptance.
- Metadata recognition covers dense qwen2/qwen3, llama and mistral configurations
  with ordinary LoRA. It does not certify tensor/base compatibility or runtime
  execution for those families. No model tensors are opened by intake.
- Frozen definitions record the candidate limit and enforce it at `lab score`,
  counting the baseline, failed and repeated submissions. GPU minutes are a
  recorded future-execution limit; this entry point cannot spend GPU runtime.
- Sessions, provider usage/reservations and plans live under
  `workspaces/intake/SESSION/`. Failed or uncertain calls remain counted against
  `max_calls_per_job`, which means per intake session here. No automatic retry.
- Plan tokens bind the resolved task pack, scorer identities, model configuration
  hashes, user inputs and proposal. Changes require another preview. Model
  configuration hashes are metadata identities, not weight-file hashes.
- Approval reuses the same validator/publisher as `lab experiment create`, writes
  an intake approval event and remains idempotent. The original import, runs,
  weights, measurements and local model configuration are not changed.

Tests use a simulated provider, metadata fixtures and the public diagnostic task
pack. They cover both terminal paths, clarification/resumption, stale tokens,
provider failure accounting, unsupported metrics/formats, unopened holdout
manifests, definition creation and candidate-budget enforcement. They do not
establish live-provider behavior or multi-family model execution compatibility.
