# Experiment reading guides and result interpretation

The reading order is now: measured takeaway → experiment purpose/question/hypothesis
→ textual prompt contexts → optional independent commentary → anchors and reference
descriptions → candidate criteria → screen measurements → observational A2 evidence.
Evidence links connect statements to their measured rows. Column headings have native
hover definitions and expandable click/keyboard help; the full glossary is also available.

## TOML contract

Existing project imports use `[project]`; saved-response trials use `[experiment]`.
Both already had schema version 1 and id/title/goal, but they did not share a
reading-guide contract. `experiment_metadata()` now validates those common fields;
it is also used by new saved-response experiment creation. Their execution schemas
remain distinct rather than silently being merged.

The first reading-guide profile is `kind = "probe-reading-guide"`, schema version 1:

- `[experiment]`: id, title, goal, question, explanatory hypothesis, stage.
- `[source]`: parent project descriptor/ID, exact executed plan hash, disclosure
  that the attached explanation was authored after the run.
- `[contexts.CONTEXT_ID]`: label, description, expected behavior, threshold note.
- `[references.REFERENCE_ID]`: candidate ID and description. Labels come from
  the parent project TOML.

See `examples/qwen-adapter-repair/strict-repair/experiment.toml`. Attach it with:

```bash
lab describe-probe JOB_ID examples/qwen-adapter-repair/strict-repair/experiment.toml --workspace workspaces
```

Attachment copies and hashes both TOML sources into a separate immutable sidecar.
The goal, contexts, references and plan identity are validated. This historical
experiment was executed from its frozen JSON plan; the UI explicitly says the
TOML is a reading guide, not a retroactive replacement of executed inputs.
Identical attachment is idempotent; a changed edition cannot overwrite its predecessor.
New experiments can supply their own metadata; this is the first supported probe
presentation profile, not a claim that every future measurement schema is implemented.

## Evidence representation

`explanations.py` creates versioned JSON facts, stable evidence IDs, metric definitions,
candidate summaries, uncertainty bounds and a next-decision description. It reads
measurements and criteria without calling a model. Screening eligibility remains a
measured rule outcome; no prose changes selection or asserts a complete repair.
The original output manifest is checked when available.

Mean margin is an average; minimum is the weakest case; maximum matters where an
upper bound is required. Argmax is the full-vocabulary first-token winner. Ratios,
norm energy, prediction losses and activation separation are given distinct units
and limitations. Lower margins can be desirable in raw-code contexts.

## Optional local interpretation

`workspaces/interpreter.toml` is the workbench's own configuration. The example is
`examples/interpreter.local.example.toml`. The current local endpoint is an
OpenAI-compatible chat-completions server; no server configuration is changed.
The integration uses [Ollama's documented compatibility interface](https://docs.ollama.com/api/openai-compatibility).

Each explicit interpretation request contains exactly two fresh messages: system
instructions and structured evidence. No prior chat, programmer response, previous
response ID, tools, raw preservation examples, code answers or human post-hoc takeaway
is supplied. An annotated compact representation keeps all screening rows, all anchors
and separation statistics, plus the 12 largest absolute component differences.
Numbers are rounded only in that explanatory packet; eligibility comes from the
unrounded frozen results. Request previews show the actual payload and coverage.

The server uses structured JSON output, validates citations against transmitted fact
IDs and preserves request/response hashes, usage, model tags and failures. It has no
automatic retries. Calls are reserved persistently, including uncertain failures,
and bounded by a configurable per-job allowance. Concurrent calls cannot spend the
same reservation. Interpretation records live separately under `workspaces/interpretations/`.
Evidence, prompt, endpoint or model-setting changes mark old commentary stale.
Model identity is provider-reported; the workbench does not audit local model weights.

Fresh context does not imply unbiased or correct analysis. Citation validity does not
prove a sentence's meaning. The live local-model checks demonstrated proxy overclaims;
these are explicitly flagged and collapsed for review rather than promoted to the
page's measured takeaway. Warning checks are heuristics, not complete factual validation.
Nothing in this path authorizes Phase B, changes weights or opens holdout data.

The browser offers Preview → Generate independent commentary. Opening or refreshing
the page never invokes a model. Headless review uses:

```bash
lab interpret-probe JOB_ID --workspace workspaces          # preview only
lab interpret-probe JOB_ID --workspace workspaces --run    # one explicit local call
```

An optional later credential is configured by `key_env`, naming a dedicated server
environment variable. Never place the key value in TOML, browser state or evidence.
The implementation does not read the programmer's or another project's credential
stores. HTTP is limited to loopback; remote endpoints require HTTPS. Redirects are
refused so credentials cannot follow an endpoint redirect.
