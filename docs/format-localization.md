# Response-format localization

This experiment starts from the saved half-strength adapter (11/12 functional,
0/12 strict). It seeks candidates for a subsequent Astra-written persistent edit.
This stage writes no model weights and makes no external model requests.

The UI places this investigation under **Response format** within **Model repair**.
The shared repair-progress table retains the actual functional results from its
recorded parent experiment. **Functional repair** remains the default view;
earlier complete ledgers remain accessible through the saved-run selector.
Selecting an edit in the shared summary opens that exact candidate and artifact.

Prepare with `python -m tool.format_localization --source runs/SOURCE_ID`.
Start its saved run through the browser or `python -m tool.runner start runs/ID`.
The existing runner provides GPU locking, cancellation, persisted state and
headless replay. After generated evidence exists, partial reruns fail closed;
account for existing outputs and prepare a new experiment rather than silently
regenerating them. Source/runtime changes invalidate resume.

The frozen configuration permits six tuning prompts for selection and the other
six reused development prompts only for conditional confirmation. Holdout stays
closed. It verifies base content, adapter hashes, tokenizer/template files,
special-token encodings, all twelve saved prompt token sequences, package/GPU
identity and greedy generation configuration. Adapter tensors must be A/B only.

On each tuning prompt, capture all base block outputs without the adapter, then
replay the half-strength adapter. Require both first-token argmaxes to match saved
outputs. Independently screen every block with (a) its adapter contribution off
and (b) its entire prompt activation replaced by the base block output. Base
layers remain active. Final-block base replacement is a positive control:
it supplies the base final hidden state by construction, not a localization
discovery. Base patching can compensate for upstream changes and does not by
itself establish a defective block. Patches use local PyTorch forward hooks;
the existing observational NNsight comparison remains a separate capability.

Rank by mean gain in log odds of direct opening-fence token IDs versus saved
bare-code first-token IDs. This is a full-vocabulary first-token diagnostic, not
the probability of an entire valid fenced response. Record actual multi-token
opening sequences and whitespace alternatives. Newline alone is not counted as
a fence. Full generated-answer extraction determines opening/closing compliance.

Refine the two strongest adapter-off blocks plus the strongest non-final patch
block (at most three distinct layers). At each, independently disable attention,
MLP and each of q/k/v/o/gate/up/down adapter contributions. Restore scales after
each probe. Require base capture/no-op, base self-patch, final-block patch and
restored-adapter controls. A/B and base matrices remain unchanged.

Generate complete answers for the three highest-ranked actual adapter-switch
interventions on the six tuning tasks (18 answers maximum). Activation patches
never supply answer tokens or participate in generated-answer confirmation.
Use the existing isolated scorer: functional, format and strict are separate.
Only if a candidate preserves 6/6 tuning functional passes and gains strict
passes, confirm the strongest on six check tasks (24 new answers maximum).
The check set is reused development evidence, not untouched validation.

Every new response records its exact temporary intervention and unchanged adapter
SHA. No response is mislabeled as the unmodified adapter. The browser displays
block and projection screens, generated-answer confirmation, source identities
and controls. A signal is a hypothesis for editing; a successful temporary switch
is not yet a persistent repair or privacy-retention result.

After completion, create an Astra handoff containing tuning-only evidence,
candidate targets and actual scores. Exclude check prompts/outcomes and holdout.
Hard activation-preservation constraints are not assumed feasible for B-only
rank-16 edits; rank and repair/preservation conflict need measurement first.

## Measured first run

Run `d24b747f2c4d4863b884edf5417a3080` completed 72 block interventions and 27
projection/scope interventions, with all 32 controls passing. Refined layers are
35 and 17 (strongest adapter switches), plus 34 (non-final base-patch compensation).
Top individual projections include 35 down_proj and 17 up_proj/down_proj. None
made the opening fence the greedy first token on any of the six tuning tasks.

Complete generation under block-35 off, block-17 off and layer-17 MLP off each
retained 6/6 tuning functional passes and 0/6 format/strict. Only eighteen answers
were generated; the conditional check stage did not run. Base final-state patches
restored the base first-token predictions as expected, but no single measured
adapter switch repaired format. This supports further targeted editing hypotheses,
not a claim that a faulty formatting layer has been found.

The browser on 8765 started the shared runner and displays measured tables and
the subsequent tuning-only Astra handoff. Source artifact hashes, the tokenizer,
chat template and saved prompt tokens remained unchanged. Offline accounting
covers all eighteen new outputs. See measurements/format-localization-summary.json.

Rebuild a compact tuning-only packet with
`python -m scripts.build_format_handoff --experiment runs/ID --destination runs/programmer-sessions/NEW_SESSION`.
The destination is immutable. The packet omits local paths, check tasks/outcomes
and holdout, and ties its rounded screening numbers to the original measurement
hash. The generated prompt requests read-only inspection, not weight writes.
