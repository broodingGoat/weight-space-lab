# Target → preview → separate draft

In Probes, **Draft from target** opens a plan seeded from the saved row's scope.
Choose a parent adapter explicitly, layer indices, projections, B multiplier,
hypothesis and tuning objective. Recorded attention/MLP scopes expand into named
projections; changed or expanded scopes receive a preview warning. A probe on
one parent does not establish the same effect on another.

The supported operator is the existing `scale_lora_B`, with multiplier in [0, 1).
Zero disables the selected adapter contribution. One is refused as a no-op.
No SVD, arbitrary-code editor or new weight operator is added. A/base matrices
are intended to stay unchanged; planning opens no model files to verify this.

**Preview intervention** resolves the evidence row server-side and binds the
request to the recorded parent hash, source hash/pointer, project file hashes
and context bundle. It displays the exact edit specification and proposed
evaluation plan. Module count is the selector cross product, not a verified
tensor inventory. Model compatibility, energy retention and behavior remain
unmeasured.

The proposed rule requires one more tuning pass on the selected functional or
strict metric. Functional and strict counts may not regress against the parent
on tuning or reused check tasks. The pinned scalar baseline remains an anchor.
Holdout is excluded; reused tasks retain their contamination labels. This is
a proposed rule, not an executed acceptance decision.
An improvement objective already at its tuning-set ceiling is refused, so a
fully passing parent cannot create an impossible “one more functional pass” plan.

**Save separate draft** requires an HMAC token covering the exact preview.
Editing a field invalidates it in the UI; the server also revalidates the request
and source identities. Server restart invalidates old session tokens. Saving is
atomic, immutable and idempotent under
`workspaces/intervention-drafts/draft-SHA256.json`. Source imports and model
artifacts stay unchanged. A draft is not a candidate attempt, result or job.

Reopen drafts under **Interventions → Separate intervention drafts**. Download
the full JSON or the edit specification in the existing scalar-edit vocabulary.
The specification is not a runnable job: adapter paths, byte/shape verification,
execution workflow and evaluation gates remain work for the generic runtime.
There is no Start button for an unexecuted draft.

Headless review shares the validator:

```bash
lab draft preview PROJECT_ID --request request.json --workspace workspaces
lab draft show DRAFT_ID --workspace workspaces
```

A request contains exactly `target` (investigation_id, table_index, row_index),
`parent_id`, `title`, `rationale`, `layers`, `projections`, `multiplier` and
`selection_metric` (functional_pass or strict_pass). Saved plans include their
request. Preview does not write anything or read weights.

# Actionable saved comparisons

Use **Candidates → Compare with parent and scalar baseline**, or **Compare
outcomes** on a task response. Each reference shows per-split functional, format
and strict counts/deltas, paired coverage, gains/regressions and artifact
identities. Identical parent/baseline references share one table labelled with
both roles. Historical acceptance is unchanged.

Filter changed/unmeasured tasks, regressions, gains or all tasks. Click a task
to read saved before/after responses side by side, recorded failing cases and
score hashes. Open full task evidence or return to Probes to choose the next
target. Missing measurements display as unmeasured, not zeros or improvements.
A task can gain on one metric and regress on another; it counts once in each
applicable category. Update energy remains an update-norm metric.

Authenticated GET comparisons/draft reads and POST preview/save share the same
dispatcher and bounded JSON reader in both server mounts. Token, host, origin,
and CSP protections remain. Other write routes, execution and resume are denied.
Tests cover service and legacy-handler behavior without listeners, plus DOM
navigation with mocked transport. No inference, GPU, downloads or external API
calls are involved; real-browser layout and model compatibility are unverified.
