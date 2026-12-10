# Repairing a Regressed Qwen LoRA Adapter: A Reproducible Case Study in Weight-Space Editing

**Working draft — December 10, 2026. Author names and affiliations to be confirmed.**

**Status:** this is a beginner-friendly case-study draft, not a submitted paper or a claim of complete repair. The recorded experiments demonstrate partial recovery of coding functionality. Full strict-format repair remains unconfirmed in the evidence used for this version. Planned work is explicitly labelled below.

## Abstract

A fine-tuned language model can become worse at tasks its original base model could perform. We investigated an inherited Qwen3-8B LoRA adapter that sometimes repeated a coding request instead of implementing it, and often omitted an explicitly requested Python code fence. On twelve fixed development tasks, the base model passed all twelve functional and strict-format evaluations; the inherited adapter passed three functional evaluations and no strict evaluations. We built a local workbench to preserve model identities, compare outputs, execute functional tests in isolation, run controlled adapter interventions, and record persistent weight edits. Reducing adapter contributions in layers 18–23 to half strength improved functional results to eleven of twelve without retraining. An Astra-written numerical edit improved the inherited adapter to nine functional passes, but did not outperform that simpler control. Later geometric edits also failed to restore strict formatting. A separate teacher-forced screen identified a broader intervention with promising opening-token behavior and 83.9% retained prediction-loss advantage on preservation development data. That measurement does not establish full-answer correctness or preserved privacy capability. The contribution is an auditable account of partial recovery, unsuccessful edits, and the engineering needed to distinguish a useful weight change from an unsupported repair claim.

## 1. The problem, without assuming ML experience

Imagine asking a coding assistant to implement a factorial function. A useful answer contains the function. In one saved failure, the inherited model instead returned the request itself:

> Implementation task:
> Implement factorial(n) for nonnegative integers, including zero. Use only the Python standard library. Return exactly one Python fenced code block containing your implementation and any imports; no prose or example calls.
>
> Constraints:

This is an actual saved response for `coding-02`, not a reconstructed example. It contains no implementation to test. Other responses contained working Python but ignored the requested packaging. These are different failures and need different measurements.

For example, the base model's saved `coding-01` answer was:

````text
```python
def add(a, b):
    return a + b
```
````

The inherited adapter's answer to the same task was:

```text
def add(a, b):
    return a + b
```

The second answer can be correct Python while failing an instruction that explicitly requests one fenced Python block. We therefore avoided treating a single aggregate score as an explanation of what broke.

Here, “broken” means a measured regression on these particular development tasks. It does not mean every capability disappeared or the transformer layers became physically disconnected.

## 2. What is being edited?

A model's **weights** are numerical arrays used during computation. An **activation** is a temporary value produced while processing a particular input. Weights persist between requests; activations depend on the request.

LoRA keeps the pretrained base weights frozen and represents adaptation through smaller matrix factors, conventionally called A and B. For an adapted linear projection:

\[
W_{\mathrm{effective}} = W_{\mathrm{base}} + \frac{\alpha}{r}BA.
\]

Here r is the adapter rank and alpha sets its scale. The original LoRA work describes this factorized adaptation approach. [Hu et al., LoRA](https://arxiv.org/abs/2106.09685)

The model in our investigation was Qwen3-8B with 36 transformer blocks, indexed 0–35. The saved adapter audits covered 252 adapted projections, or seven projections per block. Attention uses `q_proj`, `k_proj`, `v_proj` and `o_proj`; the MLP uses `gate_proj`, `up_proj` and `down_proj`.

In beginner terms, attention combines information across token positions, the MLP transforms each position's representation, and residual connections carry a running representation through the network. These descriptions are not a rule assigning formatting to one fixed region of depth.

Turning off an adapter contribution leaves the base computation active. At a selected projection, our intervention changes:

\[
y = W_{\mathrm{base}}x + s\frac{\alpha}{r}BAx.
\]

A multiplier s of 1 retains the adapter update, 0 disables it, and 0.5 halves it. We do not bypass a transformer block. A persistent half-strength edit can multiply B by 0.5 while leaving A unchanged. Multiplying both factors by 0.5 would instead quarter their product.

## 3. Make the failure reproducible before interpreting it

We preserved the inherited adapter and identified the base as `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`. We recorded source hashes and compared models with controlled prompt rendering and decoding. The measured coding experiments used local NF4 loading, BF16 computation, greedy decoding and non-thinking chat-template settings.

One harness issue mattered: the inference library could use a model's saved sampling defaults instead of the intended greedy profile. We made the generation configuration explicit and disabled that fallback. Fixing evaluation plumbing is not a weight-edit result; it is necessary to make model comparisons interpretable.

The baseline controls included the base model and a loaded adapter with all its contributions disabled. Separate questions about merging, quantization and runtime equivalence remained. We did not establish that merging was innocent, or that a result in one precision automatically transfers to another.

## 4. What counts as success?

We used twelve fixed Python development tasks. The first six were tuning tasks; the other six were check tasks. Check outcomes were reused during the investigation and contributed to acceptance decisions. They are therefore exposed development evidence, not an untouched estimate of generalization.

Each task had concrete executable cases, a reference solution, and known-bad solutions. We checked the tests themselves: the reference had to pass and each bad solution had to fail at least one case.

We reported three concepts separately:

- **Functional pass:** the code obtained through lenient extraction passes the task's cases.
- **Format pass:** the response obeys the declared one-Python-block extraction contract.
- **Strict pass:** the response satisfies that packaging contract and passes the functional tests.

An explanatory sentence outside an otherwise valid code block can cause a strict failure. Missing fences do not make Python intrinsically unusable: they violate this experiment's explicit response contract. Other consumers may intentionally accept raw Python.

Model-generated code ran in a Bubblewrap/seccomp subprocess, with no network or credentials, restricted host mounts, and bounded time, memory, file and output use. The harness refused a missing isolation backend rather than executing on the unrestricted host. Isolation helps protect the machine; good task tests are still needed to measure the intended behavior.

## 5. Locate useful intervention targets through tasks

We first demonstrated failures and compared inherited and base behavior. We then varied the adapter's contribution while keeping the task and inference settings controlled. The initial grouped screen covered nine intervention cases on one development prompt. That was a local clue, not twelve-task evidence of a repaired model.

Subsequent experiments compared checkpoints 21, 42 and 63/final, scalar strengths, attention versus MLP contributions, and individual layer interventions. The recorded persistent-edit loop contains eighteen candidate rows. We saved outputs and functional scores rather than selecting a target solely because its weight norm looked large.

Layers 18–23 became useful candidates because changing their adapter contributions improved observed behavior. This is an intervention-sensitive region, not proof that every weight there is defective or that earlier layers are healthy. A change can compensate for damage introduced elsewhere.

A separate response-format investigation screened 72 block interventions and 27 projection/scope interventions on tuning prompts. It identified intervention-sensitive projections including layer 35 `down_proj` and layer 17 `up_proj`/`down_proj`. Generated-answer follow-ups and persistent edits were evaluated separately from the screening metric.

We did not derive targets from a universal theory that early layers handle syntax and late layers handle formatting. Our targets came from measured changes on specified tasks.

## 6. The first useful persistent edit was simple

The strongest observed coding candidate reduced adapter contributions in layers 18–23 to half strength. It improved the functional total from 3/12 to 11/12. Strict success remained 0/12.

A checkpoint rollback to step 21 reached 10/12 functional passes. This was an important baseline: an editing method should be compared with a simpler rollback or scalar change, not only the most regressed checkpoint.

The half-strength candidate was a real saved adapter with a content hash and edit manifest. Fresh-process token-reproduction receipts are explicit for the checkpoint-21 rollback, combined candidate and later Astra candidate. The first loop's reproduction receipt names checkpoint 21; it should not be cited as a half-strength reproduction receipt. Reproduction establishes saved-artifact behavior, not broad correctness.

## 7. What Astra actually did

Our inspiration was the authors' report *Sparks of Weight-Space Programming* and its Experiment 8 logs. We adapted the idea of using a frontier model to propose numerical programs over another model's weights. We did not reproduce the authors' target model, task, inference settings, feedback budget or write scope. [Original report](https://rikiyat.github.io/blog/weight-space-programming/), [Experiment 8 protocol](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)

In our recorded trials, the programmer was `gpt-6-astra` with maximum reasoning effort. It received tuning evidence and wrote Python. The API model did not receive the complete 8B checkpoint as a text upload. Its returned code inspected selected tensors through a local CPU interface and proposed edits. A trusted exporter validated and saved the proposed tensors; a separate GPU worker generated answers for scoring.

The recorded Astra path was restricted to LoRA factors, with frozen base weights. Our original recorded code interface did not give Astra the same persistent kernel and forward-pass interface as the source experiment. Historical API attempts, code, receipts and evaluation outcomes were retained. Later workbench enhancements are not retroactive evidence about those trials.

The first Astra edit removed selected singular modes. It improved functional results to 9/12, a recovery relative to the inherited 3/12, but it did not beat the existing 11/12 scalar control. The frozen acceptance rule rejected it. Combining this edit with the half-strength candidate reached 10/12, also below the scalar control.

A later Astra edit reflected selected update directions in three B tensors: layer 35 `down_proj`, and layer 17 `up_proj`/`down_proj`. It changed 327,680 elements and reached 10/12 functional passes, with no strict passes. Its energy was almost unchanged relative to its half-strength parent. This was a substantial directional change, not a tiny adjustment.

No optimizer-based retraining of the base or adapter matrices was performed in these repair trials. One earlier scripted diagnostic used a gradient-derived logit-gap direction; that is distinct from gradient fitting of weights and from Astra's numerical edit programs.

## 8. Recorded results

| Variant | Functional / 12 | Strict / 12 | Interpretation |
|---|---:|---:|---|
| Base anchor | 12 | 12 | Reference behavior on this suite |
| Inherited final adapter | 3 | 0 | Observed regression |
| Checkpoint 21 rollback | 10 | 0 | Rollback baseline |
| Half-strength updates in layers 18–23 | 11 | 0 | Best observed functional candidate |
| First Astra directional edit | 9 | 0 | Improved inherited model; rejected versus incumbent |
| First Astra edit plus half-strength | 10 | 0 | Rejected versus incumbent |
| Later Astra reflection from half-strength | 10 | 0 | Rejected; functionality regressed versus parent |

These are deterministic outcomes on a small, repeatedly inspected development suite. They are not independent population estimates. We have not claimed that Astra found the original cause of the regression, outperformed the best scripted control, or completed strict-format repair.

## 9. What activation inspection added

We integrated saved NNsight captures into the workbench to compare a candidate with its parent on matched token inputs. NNsight supplies facilities for observing and intervening on model internals. [NNsight documentation](https://nnsight.net/)

The saved candidate comparisons covered selected layers and final input positions on `coding-01`. They reported differences in attention, MLP and block outputs, using quantities such as vector norms and cosine similarity. A brighter heatmap cell means a larger value of the displayed statistic; it is not a probability that a layer is faulty.

Observational activation differences and causal interventions served different roles. Seeing a difference suggests where computation diverges. Replacing an activation or changing an adapter contribution tests a particular intervention. Neither automatically identifies an original defective weight. A restoring patch may compensate for an upstream change.

## 10. The unfinished strict-format investigation

A later teacher-forced screen tested six tuning tasks in three contexts: explicit Python-fence requests, explicit raw-code requests, and training-style excerpt requests. Teacher forcing supplies a chosen prefix and measures the model's token preferences along that prefix; it does not ask the model to complete the whole answer freely.

One of 82 screened interventions, `bottom-24-all`, met every frozen screening criterion. It disabled adapter contributions in layers 0–23 while retaining the base blocks and the adapter contributions in layers 24–35. All six fence-request cases favored the canonical fenced opening; the raw-code and training-style contexts did not favor fence starts. All 119 recorded controls passed.

This is a broader intervention than the earlier half-strength change to layers 18–23. The two results address different objectives and do not imply the same localization conclusion.

The broader intervention retained 83.90% of a measured **target-token prediction-loss advantage**, using thirty preservation development rows. The recorded losses were:

| Variant | Target-token loss, nats/token |
|---|---:|
| Base / adapter off | 0.219281 |
| Inherited final adapter | 0.062689 |
| Bottom 24 adapter layers off | 0.087894 |

The ratio is approximately:

\[
\frac{L_{\mathrm{base}}-L_{\mathrm{candidate}}}{L_{\mathrm{base}}-L_{\mathrm{inherited}}}
= \frac{0.219281-0.087894}{0.219281-0.062689}
\approx 0.839.
\]

It is not an “84% privacy capability” score. Those thirty rows were used as preservation development data, not clean holdout. The candidate retained about 35.21% of update energy, another distinct statistic.

Update energy is the sum of squared effective LoRA-update Frobenius norms relative to the stated reference. It describes magnitude. The reflection result above shows why preserving magnitude need not preserve behavior.

**Still required:** freely generate complete answers, check closing fences and functional cases, confirm raw-code instruction following, save a verified candidate artifact, and reproduce it in a fresh process. The source evidence used here does not contain that confirmation. Its result must be inserted in this draft only after it is actually measured.

## 11. Why we built a workbench rather than keeping loose scripts

The workbench connected artifacts that are easy to confuse when stored separately: a model file, its immediate parent, the numerical edit, the prompt/settings used to test it, and the per-task result.

```mermaid
flowchart LR
    A[Saved baseline and failing tasks] --> B[Controlled adapter interventions]
    B --> C[Declared candidate and edit specification]
    C --> D[Separate saved adapter with hashes]
    D --> E[Matched model generation]
    E --> F[Isolated functional and format scoring]
    F --> G[Ledger: accept or reject with reasons]
    G --> B
```

The tool grew iteratively. Its roles include preserving immutable source artifacts, recording exact numerical changes, sharing a browser/CLI job runner and GPU lock, and showing candidate lineage, raw responses, activation comparisons and per-task flips. A failure of infrastructure is reported separately from a failing model answer.

Later extensions added content-defined packs and named splits, optional read-only task context, explicit acceptance rules and selector schedules, cumulative API budgets, generic-parent adapter export and candidate-only evaluation. These improve future experiments; their existence is not evidence of additional Qwen repair success. In particular, a `context.py` support file for another task pack did not participate in the original twelve-task results.

## 12. Limits and what would make a stronger paper

This is a single inherited adapter case study with adaptive inspection of a small task suite. It does not show generalization to unseen code tasks, other model families or a clean test set. Check reuse and human guidance constrain claims about autonomous discovery. The scalar baseline outperformed the Astra candidates.

Merged/unmerged equivalence remains unresolved. No root cause of training regression was established. No privacy-behavior preservation score was measured, and neither prediction loss nor update energy substitutes for one. New diagnostic vectors fitted on tuning prompts also need independent validation.

A stronger submission would add completed strict confirmation, independently defined evaluation with appropriately controlled exposure, broader coding-retention tasks, explicit compute/API accounting and a reproducible released artifact. Any genuinely sealed evaluation requires separate authorization; preparing this draft opens none.

## 13. Releasing an honest research artifact

We plan to share the inherited regression baseline, the partial functional-recovery adapter, and selected Astra candidates with their actual labels. A strict-repair release must wait for full-answer evidence. Each release should identify the base revision, source and parent hashes, edit script/specification, evaluation protocol, environment and limitations.

PEFT adapters are distributed with adapter weights and configuration, with a model card documenting their use; the base model remains a separate dependency. [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)

The workbench source and accompanying documentation are published under the MIT License. Hugging Face adapter URLs, adapter release-license choices and independent download/reproduction results are pending. Publishing the workbench and this draft does not constitute a release or independent validation of the model artifacts.

## 14. Conclusion

The inherited adapter's coding regression was partly reversible through direct adapter changes. Simple evidence-guided scaling improved functional performance more than the recorded Astra edits. Strict formatting remained a distinct, unresolved target despite promising prefix probes. The case illustrates a practical way to study weight editing: preserve controls, locate useful interventions through behavior, save every edit, test the actual outputs, and retain unsuccessful results alongside improvements.

## Appendix A. Evidence map

The companion [evidence file](qwen-repair-evidence.json) records source hashes and the seven-row coding table. Paths below are relative to the workbench repository; local source records are not automatically public-release files.

| Claim | Authoritative local record |
|---|---|
| Inherited `coding-02` request echo | `runs/8d712003a3824995a6320f3107eabf31/adapter.json` |
| Fenced versus bare `coding-01` example | `runs/4d91baa34acf41199b1edd9a40ea489e/base.json`, `runs/b30108a9f7b04fdb8a99fabbb6dc1585/adapter.json` |
| Initial one-prompt grouped interventions | `measurements/grouped-interventions-summary.json` |
| Checkpoint/scalar/projection experiment | `measurements/first-edit-loop-ledger.json` |
| First Astra program and results | `examples/edits/astra-singular-mode-removal/edit.py`, `measurements/first-api-programmer-trial.json` |
| Composition | `measurements/combined-edit-trial.json` |
| Format localization | `measurements/format-localization-summary.json` |
| Later reflection and full comparison | `examples/edits/astra-format-reflection/edit.py`, `measurements/astra-format-edit-trial.json` |
| Saved activation comparison | `measurements/astra-candidate-activation-comparison.json` |
| Later strict probes | `workspaces/strict-repair/4833b726e7684aada90056000962c638/checkpoint.md`, `strict-repair-probes.json` in the same directory |

## Appendix B. Terms in plain language

| Term | Meaning in this case study |
|---|---|
| Base model | Original pretrained Qwen before applying this adapter |
| Inherited adapter | The fine-tuned LoRA artifact we received and investigated |
| Ablation | A controlled reduction or removal of a selected contribution |
| Persistent edit | A changed adapter saved to a separate file, rather than a temporary switch |
| Teacher forcing | Measuring chosen answer tokens while supplying the preceding tokens |
| Logit / margin | A token score / a difference between declared token scores |
| Argmax | The token with the largest score at that position |
| Fresh-process reproduction | Reloading the saved artifact in another process and checking its outputs |
| Check-set contamination | Using or inspecting check evidence in ways that can influence later choices |
| Weight-space programming | Programs that inspect and directly change numerical weights; this does not by itself prove mechanistic understanding |
