# Generalization: from Qwen repair to standards-directed editing

As of December 10, 2026, Weight Space Lab has reusable experiment bookkeeping and
selected LoRA editing tools, with an executed Qwen case study. It is not yet a
validated editing engine for arbitrary open-source models or subject areas.
The W3C comparison below describes a possible future experiment, not an executed
or configured one. It accesses no second project's data or artifacts.

## What already carries over

A new saved-response experiment can be described through content: task packs,
named and hash-pinned splits, known-good/bad fixtures, starting-artifact metadata,
selection metrics and constraints. The ledger records attempted candidates,
incumbent decisions and task exposure. The browser links results, interventions
and available captures. Those mechanisms do not depend on Python coding being
the behavior under study.

The tool also has separate adapter export with lineage and immutability checks,
projection selectors, a shared browser/CLI GPU runner, generation accounting and
cumulative proposer API budgets. The paired execution bridge accepts content-defined
packs, while using the existing Qwen execution backend. The generic intake workflow
still prepares saved-response definitions; approval there does not automatically
run diagnosis, generation or editing. Scoring currently exposes two existing kinds,
`diagnostic` and `functional`, rather than an arbitrary new evaluator plugin.

## What the Qwen experiment established

The inherited adapter passed 3/12 functional tasks and no strict-format tasks.
Scaling LoRA B factors by 0.5 in layers 18–23 reached 11/12 functional and 0/12 strict.
Astra-authored programs changed selected adapter directions, but did not outperform
that simple scalar baseline. Full strict-format repair remains unfinished.

Those results concern small Python functions under a specific prompt/template,
NF4/BF16 runtime and ordinary LoRA configuration. The six tuning and six check
tasks became exposed development evidence. They do not demonstrate success on
unseen tasks, privacy preservation or another model family. Layer interventions
identified behavior-sensitive targets; they did not establish a unique root cause.
See the [case-study draft](papers/qwen-adapter-repair-draft.md).

## How a W3C-directed experiment differs

W3C publishes multiple specifications with different maturity levels and scopes.
"Make the model follow W3C standards" is therefore too broad to define a measurable
edit. Select the document/version, relevant requirements and desired output first.
[W3C standards overview](https://www.w3.org/standards/)

| Dimension | Recorded Qwen repair | Possible W3C-directed editing experiment |
| --- | --- | --- |
| Objective | Restore coding behavior lost after fine-tuning | Improve a defined standards-related behavior while preserving other capabilities |
| Task | Implement a named Python function | Answer a requirement question, transform a document, or generate a specified artifact |
| Oracle | Executable Python cases plus exact response-format checks | Requirement-linked expectations, a relevant validator, or a domain-specific runtime test |
| Controls | Base model, inherited adapter, rollback and scalar edit | Base/starting adapter and comparable simple edits; prompt or retrieval baselines where relevant |
| Localization | Ablations and probes on the Qwen task inputs | Fresh measurements for the actual model, requirements and contexts |
| Preservation | Functional coding guards; privacy unmeasured | Explicit guards for required non-target behavior and unaffected requirements |
| Evidence | Small reused development set | A new split/exposure protocol, pinned standards sources and declared coverage |

There are at least two distinct meanings of success. A model might explain a
standard correctly, or produce an artifact that behaves according to it. A factual
answer test does not verify a generated implementation; syntactic validity does
not establish semantic conformance. A narrow passing test does not establish
compliance with an entire standard.

For example, an HTML-generation task could require a form control with the
specified programmatic label relationship. A text check for an attribute is weaker
than checking the resulting DOM and accessible behavior. Even that task would cover
only its declared requirement, not complete accessibility conformance. If the task
instead generates a small Python transformation that can be fully tested in the
existing sandbox, a content-defined functional pack may suffice. The required
runtime is determined by the task, not by the standards organization's name.

For applicable browser APIs, web-platform-tests provides cross-browser tests of
the web platform. It is not an off-the-shelf benchmark for LLM standards knowledge,
and it does not cover every W3C specification. A chosen subset would need a pinned
revision, declared mapping from generated output to tests, an isolated runtime,
and results integrated into the ledger. That browser runtime/evaluator is not
implemented in this workbench. [WPT documentation](https://web-platform-tests.org/)

## Why model-family support is a separate problem

A shared LoRA matrix formula does not guarantee interchangeable execution. Model
families differ in module paths, projection layout, tensor dimensions, tokenizer
and chat-template conventions, and runtime/quantization behavior. Fused attention
projections cannot automatically use selectors intended for separate `q_proj`,
`k_proj` and `v_proj` modules. Adapter variants also need explicit compatibility
checks before the exporter can promise that an edit has the intended effect.

Intake recognizes selected Qwen, Llama and Mistral metadata. Recognition is not
runtime certification. Each supported profile needs tested tensor mappings,
selector coverage, unchanged-source checks, matched-input controls, save/reload
verification and behavioral evaluation. The Qwen 18–23 result cannot pick the
layers for a different behavior or architecture. Activation differences can guide
an intervention but do not themselves identify what should be edited.

## What a new experiment still has to supply

1. **A precise target.** Pin the source specification and requirement coverage,
   model/adapter identities, prompt template and decoding profile.
2. **An adequate scorer.** Validate reference and known-bad fixtures. Report format,
   functionality and requirement satisfaction separately. Add an isolated evaluator
   integration if the task exceeds the two existing scorer kinds or Python runtime.
3. **A preservation contract.** Declare the selection metric, constraints and split
   exposure before selecting candidates. Use untouched evaluation only under its
   separately authorized access policy; repeated check feedback is development evidence.
4. **A verified edit backend.** Establish architecture/adapter compatibility and
   compare interventions against the starting artifact and simpler baselines.
5. **Evidence from complete outputs.** Save every candidate, score actual responses,
   record rejection reasons and verify the saved artifact in a fresh process.
   A favorable first-token margin is not a full-answer repair.

The reusable contribution is the experiment and evidence workflow. Extending it
requires making domain evaluation and model execution explicit contracts. A new
TOML file can select already supported behavior; it cannot supply a missing
browser runner, prove an oracle correct or certify a new architecture.
