# First implementation increment: frozen evidence import

Implements migration step 1 of [the architecture plan](../architecture.md). The original
snapshot remains in the private research archive; its Git history is not part of this export.
This describes the first increment; the subsequent
[task-pack/scorer/selection increment](task-packs-and-selection.md) is additive.

## Available now

- Standard-library identity and project storage code under `src/weight_space_lab/`.
- `lab import DESCRIPTOR.toml --workspace DIRECTORY`, `lab projects`, `lab show`
  and `lab serve`. The legacy `weight-space-lab` command remains available.
- An example-owned descriptor for Experiment 1, with its source measurement hash,
  goal, starting candidate, scalar baseline, display labels and caveats.
- An import reader for legacy adapter trials: validates source identities,
  candidate order, parents, split membership, per-task response/test identities,
  saved score totals and fresh-process controls; copies the measurement byte for
  byte and creates a separate normalized view. No live scoring is performed.
- An immutable, idempotent publication into a new workspace, with source-file
  hashes and a receipt binding each imported file. Protected evidence directories
  and symlink aliases cannot be import destinations. No model files are read.
- A read-only CPU browser with project list and evidence tabs. An additive
  `/workbench/` mount in the existing app uses the same project service. A
  standalone `lab serve` needs no legacy configuration and binds the same
  canonical port 8765, with no fallback port.
- A pinned scalar-baseline card, original selection flags/rule, reused-check
  caveats, all-zero strict warning, and per-task functional/strict flips against
  that baseline. Unknown values are not reported as measured failures.
- Service and HTTP write rejection, Host/session-token/Origin checks, allowlisted
  static module resources and the existing local-only CSP policy. No execution
  route exists in the read-only app. Browser text is rendered as text, not HTML.

Each project contains `project.json`, `observations.json`, the byte-identical
`measurement.json` and `import-receipt.json`. It is self-contained for this reader;
the original source folder and model artifacts are not needed after import.
The original engine/scorer/test identities remain historical values, and the
reader does not make old jobs resumable under changed code. Receipt hashes detect
content changes, not malicious rewriting of both a snapshot and its receipt.

## Scope limits

This is the importer/evidence-reader increment, not all of Phase 2. Generic
operator/scorer registries, task packs, prospective contamination events,
configurable acceptance, workflows/doctor/demo and new-experiment creation remain
subsequent work. The old experiment implementation is still present for compatibility.
No new privacy scorer, model calls, downloads or holdout access is introduced.

Probes and Runs describe exactly what the imported package contains; they do not
pretend to import every earlier activation capture or every raw run. The saved
candidate/task evidence and original measurement are included. A complete legacy
workspace importer is a later extension of the read adapter, not a claim of this
increment. Earlier files stay in place and the original app remains accessible.

Tests cover exact Experiment 1 equality, floating-point preservation, source
immutability, source-independent reading with Python site packages disabled,
tampered-source rejection, idempotency, path guards, HTTP policy without requests,
and DOM presentation. Existing model-forward, shared-runner, real HTTP and
containment integration checks remain deferred under the user's constraints.
No inference, GPU run, real API request, download or actual holdout task is needed
for these tests. Source and evidence checks are separate from a fresh model rerun.

Recorded verification for this increment: **71 Python tests passed** (67 permitted
general tests plus four frozen-example import tests), zero failures/errors/skips;
23 existing integration/model-forward tests were deliberately deferred. Both
legacy and new DOM tests passed, including navigation and stale-response rejection
with an in-memory transport. An offline wheel build passed; its packaged browser
resources and model-free reader worked from the wheel in a `python -S` process
outside the checkout. No real HTTP request or real-browser layout test was run.
