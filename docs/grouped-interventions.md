# Grouped adapter interventions

The tool presents investigations as a question, an experiment, observations,
what those observations support, and what remains unknown. The earlier merge
comparison is one investigation, not a claim that a faulty layer has been found.

## Question

Does removing the adapter contribution from a contiguous group of decoder
layers change the observed echoing behavior, while keeping all base layers?

## Protocol

Start from a completed, verified unmerged-adapter investigation. Preserve its
task, prompt tokens, model and adapter identities, runtime, and greedy decoding.
Validate the sources again. Load the base plus adapter once for all cases.

For this 36-layer model, the default groups are 0–5, 6–11, 12–17, 18–23, 24–29,
and 30–35. These are zero-based layer indices. Each group covers all active
ordinary LoRA projections in its layers (seven per layer for this adapter).
The preview reports the exact number of cases before execution.

Cases, in order:

1. Full-adapter replay, required to match the saved full-adapter token IDs.
2. All adapter contributions off, required to match the saved base token IDs.
3. One case per group, with only that group's adapter scales set to zero.
4. Full adapter restored, required to match the initial full-adapter replay.

Reset the seed and generation cache for each independent generation. Every case
starts from the same input. LoRA scales are restored in a `finally` block after
each intervention, including failures. A failed control stops the experiment
and marks it uninterpretable, preserving partial cases.

The implementation changes in-memory contribution scales only. It does not
zero a base layer, skip a transformer block, modify parameter tensors, merge
weights, or write updated model files. The case records contain exact affected
module names and disabled layers; the report contains the original scales.
Additional trained biases/modules and DoRA are currently rejected rather than
being treated as ordinary additive LoRA.

## Interface

Open a completed unmerged-adapter investigation under Saved comparisons. Click
**Test groups of adapter updates**, review the plan, then **Run grouped
interventions**. The default is six groups and nine generations, not nine model
loads. A custom group size may produce at most 12 groups in this version.

Partial results appear in a case table. Select a row to view raw output and the
layer strip: filled cells mean that the adapter contribution was disabled at
that layer; the base layer stayed active. Reference outputs remain available
under an expandable section. Controls show exact token-sequence comparisons.

Reports distinguish echoing, a Python code block, other responses, token limits,
and infrastructure failures. A Python block is not a functional correctness
result. Generated code is never executed in the GPU worker or HTTP server.

## Interpretation

A changed response identifies sensitivity to that intervention on this prompt.
It does not identify a uniquely faulty group: groups can compensate for or
interact with one another. No change under coarse groups does not rule out
smaller or cross-group effects. Returning Python is a candidate observation to
validate on more tasks, not proof of a repaired model. Repeat on additional
development prompts before selecting a permanent edit; keep holdout untouched.

NNsight is still optional future work. Group interventions use the existing
PEFT modules directly. Their affected module paths and fixed token prefixes can
anchor later activation traces without changing this protocol.

## First measured result

Run `2e350151f3a347158e39e093bcbba28d` tested the saved duplicate-removal task.
All three exact-token controls passed. Disabling all 252 adapter contributions
reproduced the base response. Five six-layer interventions still echoed the
task. Disabling contributions in layers 18–23 (42 modules) produced a bare
`unique_in_order` function, without the required Python fence. This is a response
change and a formatting failure under the frozen extraction rule, not a verified
functional repair. No group returned a fenced Python block.

The next evidence should test that candidate on additional development tasks
and distinguish coding behavior from formatting compliance. Do not narrow or
export a permanent edit from this single prompt. The compact measured record is
in `measurements/grouped-interventions-summary.json`; full local reports remain
under `runs/`. Original weights were unchanged and contribution scales restored.

## Configurable experiments

The UI now accepts explicit layer selections, module scope (all, attention,
MLP), operation (disable or scale), relative multipliers in [0, 1], and grouping
(individual, contiguous groups, or all selected together). Contiguous grouping
never bridges gaps in selected layers. Configurations can be saved/loaded as
JSON and are normalized into every request snapshot. Up to 48 configured cases
plus three controls are allowed. The original group-size API remains supported
for older clients. Exact affected modules and multipliers are recorded; the
layer strip shows targeted adapter contributions, including partial scaling.
