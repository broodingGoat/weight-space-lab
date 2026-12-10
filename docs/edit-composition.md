# Half-strength plus Astra composition

The user requested combining the existing half-strength control with Astra's
saved directional edit. This is a local, deterministic composition; no new
OpenAI request or gradient fitting is involved.

Start with Astra candidate 001, which removes a leading effective-update singular
mode from down_proj layers 6, 18, 20 and up_proj layer 1. Then multiply its B
tensors in layers 18–23, all seven adapted projections, by 0.5. The two overlapping
down projections retain their directional removal and their remainder is halved.
Astra's changes outside that group remain at their previous strength. All A
tensors and base matrices remain unchanged. This composes operations rather than
adding complete adapters or averaging the two checkpoints.

For a selected module, the effective update is
`delta_W_combined = (alpha/r) * (0.5 * B_astra) @ A_original`.
Elsewhere, it is Astra's saved effective update. Scaling and a fixed directional
projection commute mathematically; the artifact's exact recorded order is
Astra first, then scaling its stored float32 B values.

The original and both component artifacts remain unchanged. The new adapter is
`weights/compositions/half-plus-astra-001/`; its weights SHA is
`8acc2341887157d4a063c163c99ddec16ba3b6ee78a9683778fece24da08fa2d`.
It changes 44 B tensors (3,997,696 elements) relative to the inherited adapter and
retains 85.3624% of original effective-update energy. This metric describes weight
magnitude, not retained coding or privacy capabilities.

Experiment `044f7a25244144cead947c329e0b598e` reuses the saved base, original,
checkpoint-21, half-strength, and Astra references. It generates only the new
combined candidate's twelve development answers plus twelve fresh-process
reproduction answers. The existing browser/CLI runner, scorer, prompt tokens,
decoding and split remain frozen. Selection still requires a strict tuning-tuple
improvement over half-strength and no check regression; a check-only gain is not
enough. Holdout stays closed.

The completed run scored 6/6 tuning and 4/6 check functional passes: 10/12 total,
with 0/12 strict passes. Half-strength alone remains better at 11/12; Astra alone
scored 9/12. The combined candidate was rejected because tuning tied the incumbent
and check regressed. All twelve fresh-process output-token sequences matched
the saved combined candidate. Source and component hashes remained unchanged.
The two remaining functional failures are whitespace-only integer parsing
(coding-09) and integer rather than string grouping keys (coding-12). All twelve
combined responses are bare Python and omit the requested code fences.
See `measurements/combined-edit-trial.json` for the portable ledger and identities.

Astra was explicitly given the earlier 18–23 behavioral finding. Its inspection
scanned all 252 adapted modules, then compared two prominent modules inside that
group and two outside. Its actual edits target down_proj at 18, 20 and 6, plus
up_proj at 1. This is evidence-guided editing, not an independent rediscovery of
the group; layer 24 was outside the original tested group. Group-level improvement
does not establish that every layer in the group is individually faulty.

## Strict failure interpretation

Strict uses the same executable cases as functional scoring, plus exact response
format and function/declaration requirements. Every development prompt explicitly
asks for one Python fenced code block with no surrounding prose or example calls.
Functional scoring permits one unambiguous bare Python module.

The saved half-strength responses all omit fences: 11 pass functional cases, and
all 12 fail strict. Its grouping task also returns integer dictionary keys where
decimal string keys were requested. Astra's nine functional passes also omit
fences; it additionally echoes the prompt on coding-04 and coding-12 and raises
an exception instead of returning an empty list for whitespace-only coding-09.
No claim is made that the remaining formatting regression has been mechanistically
localized. The frozen tests are finite examples, not universal correctness checks.

The evaluator, task prompts, raw responses and extraction rules are unchanged.
Wrapping displayed output would not be evidence that the model followed the
instruction; scoring continues to use the original generated text.

## Reproduction

Use `python -m tool.compose_edit --help` to compose saved artifacts into a fresh
directory. It checks component identity, common ancestry, configs, exact scalar
specification, tensors, source immutability and reload. It reuses the existing
norm audit and derives new norms only for changed modules.

Use `python -m tool.programmed_trial` with `--candidate-id half-plus-astra` and
`--extra-reference programmer-001` to prepare a follow-up using Astra's experiment
as the source. Then use the browser **Start prepared experiment** action or
`python -m tool.runner start runs/NEW_ID`. Replay preserves all five references
and uses the saved adapter without regenerating either component or calling an API.
Partial evaluations fail closed rather than silently duplicating outputs.
