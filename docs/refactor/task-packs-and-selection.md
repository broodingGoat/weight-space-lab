# Second increment: task packs, scorer contracts and selection provenance

Implements migration step 2 of [the architecture plan](../architecture.md). Experiment 1 remains a frozen
import; none of its measurements, weights, runs, local configuration or scores
are rewritten. The new services operate under `workspaces/experiments/`, separate
from imported `workspaces/projects/` evidence.

## Content and scoring

`tasks.py` loads TOML packs with separately stored, pinned split manifests and
task files. Each task ID belongs to exactly one opened split. Roles are selection,
check, guard and holdout. The holdout role is **unopened**: even its manifest is
not read, and its task content cannot enter the scoring snapshot. Source traversal
and stale hashes fail before an experiment is created. Definitions and task-pack
snapshots are published separately from their source files and bound by a receipt.

`scoring/` provides `score(task, response, ctx)` and fixture-validation receipts
for exactly two scorers. The adapters call existing code rather than rewriting
its extraction/rubric:

- `diagnostic`: the original format, AST syntax and repetition measurements.
  Known-good and known-bad response fixtures must match declared metric outcomes.
  The original diagnostic's fence semantics are preserved; its format metric is
  not the stricter functional extraction contract. Functionality and combined
  strict success remain unmeasured, even for syntactically valid code.
- `functional`: the existing sandbox-only Python test runner, with reference and
  known-bad oracle validation. Strict and lenient remain outputs of this one scorer.
  The original typed results, mutation/exception checks, extraction and scorer
  hashes are preserved inside each saved result.

Receipts bind the exact task, current wrapper/legacy scorer sources and sandbox
identity. Missing/stale fixtures block scoring. New experiment definitions pin
their scorer identities, and functional comparisons refuse runtime drift against
the incumbent. Scoring infrastructure failure is not a wrong answer or zero pass.
The default functional backend remains Bubblewrap/seccomp; no uncontained fallback
was introduced. Test protocol fakes identify themselves and are not containment
evidence. No privacy scorer, judge, new extractor or new runtime-test framework.

## Attempts and exposure

Every `lab score` submission gets an append-only attempt event before validation,
including malformed inputs, failed fixtures and repeat candidates. Candidate IDs
cannot be rebound to different artifact hashes or scored response inputs. Every
successful completion binds an immutable result file, explicit decision and any
incumbent change in one hash-chained event. No winner is inferred from row order.

Task use is recorded before fixture validation/scoring. Selection, constraints
and proposer-feedback purposes remove clean status. Reused checks also lose it.
Returning a report records an evidence-inspection event before exposing saved
outcomes: a user seeing check results can use them in their next proposal.
Original split membership is never relabeled to hide this exposure. Holdout
content is never loaded and has no override in these new commands. Initial clean
status is a declaration, not proof of absence of exposure outside the workbench.

Event hashes detect content changes, truncation and broken chains; they are not
digital signatures and cannot protect against an owner rewriting all files and
hashes. Interrupted attempts remain visible rather than being silently erased.

## Selection and reporting

TOML declares a selection metric, split, aggregation, direction and minimum
improvement. Independent constraints can compare metrics to the incumbent or an
absolute bound; an optional task-ID subset is explicit and stays inside its split.
Ties do not advance an incumbent. The first fully scored candidate must be the
declared scalar baseline; its initialization is not called a repair improvement.
An unmeasured selection or guard metric blocks acceptance, including initialization.

The policy supports boolean pass counts and finite continuous means. Continuous
probe-margin decisions are tested at the metric/policy boundary; this increment
does not capture new probes or accept invented probe measurements through the
saved-response CLI. Actual probe execution belongs to the later workflow/probe
increment. No gradient fitting or adapter editing occurs here.

`lab report` and the browser use the same report service. They show the pinned
baseline, every candidate attempt, distinct declared artifact count, incumbent
changes/reasons, per-task functional/format/strict flips, original split labels,
effective exposure status, inspection counts and warnings for reused check,
selection on check and all-zero measured columns. Missing metrics remain
unmeasured. Caller-supplied artifact hashes are declared identities, not proof
that a weight file was inspected. Recorded attempts are not model generations.

## Demonstration and boundaries

[The teaching pack](../../examples/toy-task-pack/README.md) creates a new experiment
from content and scores synthetic saved responses. The actual CLI demonstration
recorded four attempts and three fixture artifact hashes: scalar baseline,
guard-regressing tradeoff, accepted improvement, and rejected repeat. It saved two
incumbent changes. All four tasks use diagnostic scoring; the report correctly
does not claim functional correctness. No model or weights were constructed.

Functional compatibility is separately tested both against the original scorer
protocol and with a real Bubblewrap run on synthetic addition functions, including
correct fenced, correct bare and incorrect answers. The restricted agent namespace
could not start Bubblewrap; the real containment check passed outside that
namespace, without model/API calls. That result is separate from the fake-backend
unit tests.

This is not the full refactor: the common edits module, generic job/stage registry,
model execution, workflows/doctor/demo, and browser experiment creation/scoring
remain later increments. Existing GPU experiments are not silently redirected to
this new bookkeeping path. Frozen Experiment 1 import still opens without any
mutation or re-scoring. The next core increment is the common edit/operator writer.

Verification: **87 constrained unit/import tests plus one real-sandbox scorer
integration test passed**, zero failures/skips in those runs; the 23 older
model-forward/job/HTTP/containment tests remain deferred. Legacy and new DOM suites
passed with an in-memory browser transport. An offline wheel was built, extracted
outside the checkout, and used to create, score and report a diagnostic experiment
under `python -S` with site packages disabled. No model dependencies or downloads
were required. Real browser layout and HTTP requests were not exercised. The
original pinned measurement SHA and imported project equality were rechecked.
