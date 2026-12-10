# Saved candidate traceability

`lab attach-evidence DESCRIPTOR.json --workspace workspaces` adds context to an
existing frozen import. It writes only `workspaces/project-context/PROJECT.json`
and its publication lock. It never rewrites `projects/`, original measurements,
responses, model weights or local configuration. Repeating the same attachment
is idempotent; a different attachment for that project is refused.

The generic descriptor declares schema version 1, project ID, exact measurement
hash, `source_root`, pinned sources (`path`, `sha256`, `kind`: json or text),
candidate notes, and investigations. All example-specific text lives in examples/.
Each candidate note binds its weight hash, names its motivating investigation IDs
and source IDs, and provides authored operator, summary, magnitude and outcome.
An optional `program_source_id` must match the edit program hash already present
in the frozen candidate specification. Programs are displayed as text and never
executed. Anchors and checkpoint rollbacks explicitly have no tensor-edit spec.

An investigation has a title, purpose, scope, conclusion, caveats, source IDs and
tables. A table references a JSON source array with a JSON pointer; each column
references a field within each saved row. Missing fields fail attachment rather
than becoming zeros. An optional target maps scope fields to pointers in that
same row. `Inspect target` displays those fields and their source identity. It
does not propose an operator, generate an adapter, select an incumbent or run a
test. The original records remain available with their source hashes. Sources
are copied into the sidecar, so viewing needs no access to their original paths.

The API enriches a project response with optional context after verifying it;
the frozen project object and measurement on disk are unchanged. The later
[draft increment](target-drafts-and-comparisons.md) adds narrowly scoped preview
and save routes for separate documents. Existing token, origin, host, CSP and
static asset rules still apply.
Context hashes detect accidental changes; they are not signatures or evidence
that an authored interpretation is correct.

The UI connects task → intervention → investigation, retaining a return link to
the selected task. The Candidates tab also opens candidate finding directly.
Saved probe effects, generated-answer confirmation and subsequent edit outcomes
appear together, while distinct investigation goals remain separate. Historical
acceptance and reused split labels are retained. No live search, activation
capture, model execution, API programmer call or clean holdout claim is added.

Validation covers stale source hashes, adapter/project/program identity binding,
dangling references, immutable publication, source and destination path escapes,
source-independent reading, original-import preservation, DOM target inspection
and the actual app module's navigation using a mocked transport. These checks
do not establish real-browser layout or model behavior.
