# Offline functional evaluator — M1

This milestone scores saved responses without Qwen loading, new generation,
training, provider calls or weight edits. The browser still shows its historical
format/syntax diagnostics; it does not yet display this new offline report.
Suite generation/shared-job work is M2, not part of this implementation.

## Use

From experiments/qwen-weight-space-lab, in a terminal permitting user/network
namespaces:

```bash
../../.venv/bin/python -m tool.evaluation_cli \
  --runs runs \
  --manifest evaluation/development-oracles.json \
  --output runs/offline-evaluation.json
```

A restrictive agent sandbox can block Bubblewrap even when the backend works in
the user's Linux/WSL environment. The evaluator writes infrastructure-blocked
results and exits nonzero; it never falls back to ordinary host execution.
Bubblewrap 0.9.0 and the system Python/libseccomp runtime were already installed
on this machine. No image download or dependency installation was necessary.
This backend currently targets the tested Linux/WSL x86_64 system layout.

To run the tests, including actual namespace/resource acceptance checks:

```bash
LAB_SANDBOX_INTEGRATION=1 ../../.venv/bin/python -m unittest discover -s tests -v
node tests/test_trace_view.cjs
node --check tool/web/app.js
```

Without the integration opt-in, six real sandbox tests skip. Mocked/skipped tests
do not establish execution isolation. The existing tiny random Qwen tests check
tracing compatibility; they do not generate new pretrained-model answers.

## Scoring protocol

- Strict: exactly one Python/py fence, whitespace only outside; named synchronous
  function present once; implementation declarations/imports only at top level.
- Lenient: one unambiguous Python fence with optional prose, or the whole response
  as bare Python; same named-function/declaration check. Multiple fences,
  arbitrary substring recovery, top-level example calls and invalid syntax fail.
- This version permits imports, functions, docstrings and literal global
  assignments. Other top-level constructs are not extracted. This is a declared
  extraction restriction, not a containment mechanism or a universal Python parser.
- The exact same extracted implementation is functionally tested once; strict
  and lenient pass flags separately combine extraction and functional outcomes.
- A task passes only if all its cases pass. Requested exceptions and input
  mutation checks are explicit. Typed JSON encoding preserves list/tuple,
  boolean/integer and integer/string dictionary-key distinctions; dictionary
  order does not affect equality. Numeric type equality is exact in v1.
- Runtime failure, CPU/wall/output limit and wrong return are distinct outcomes.
  Backend startup/isolation failure is infrastructure, never a wrong answer.
- Expected answers remain in the host supervisor. Each fresh guest receives
  only code, function name and one case's arguments, not the expected output,
  complete suite or reference implementation.
- No finite test set proves asymptotic O(n). That constraint remains explicitly
  unmeasured for the saved task. Tests cover examples, not universal correctness.

Legacy tool.core.response_metrics stays unchanged. Old observations remain old
observations; the functional report is new evidence under a new versioned scorer.

## Oracle validation and binding

The original 24-task suite is unchanged. A separate development-only oracle
manifest copies its 12 development cases and adds reference and known-bad
implementations. References must pass every case; every known-bad implementation
must fail at least one without an infrastructure error. Validation precedes scoring.

The saved ad-hoc unique_in_order prompt has an explicit canonical task-object
hash binding to saved-unique-in-order-v1. It is not silently aliased to coding-04:
the saved prompt additionally requires negative values, no mutation and O(n).
Six cases cover ordering, negatives, empty input, all duplicates, distinct values
and a singleton. Four bad implementations cover sorted output, mutation,
retaining duplicates and constant empty output. These oracles follow the saved
contract; they are not inferred from candidate responses. Validation of the other
12 development references does not constitute model performance on those tasks.

Results contain task/test hash, extraction implementation hash, scorer hash,
reference-validation hash, raw-response/extracted-code hash and sandbox identity.
Every physical input artifact and request is hashed. Deduplication reuses execution
only for identical response/test/extraction/validation/runtime identity and retains
every provenance alias, controlled-profile flag and termination status.

Holdout is refused before extraction or execution. An intentional override needs
all three CLI options: --allow-holdout, --access-log PATH, and --reason TEXT.
A lock-protected fsync'd access record is written before authorized holdout work.
Selection/unknown splits remain refused. No actual holdout was evaluated here;
only a synthetic holdout fixture tests the authorization path.

## Sandbox boundary and limits

Bubblewrap unshares user, PID, network, IPC, UTS and supported cgroup namespaces,
drops capabilities, disables nested user namespaces and clears environment.
Only public system runtime trees, the trusted harness/codec, and an optional
explicit per-task `context.py` snapshot are mounted read-only.
No /home, /mnt, model paths, credentials or Docker socket is mounted. Root, proc
and device filesystems are read-only; /tmp is a fresh bounded 16 MiB tmpfs.
The network namespace has no external connectivity and seccomp denies sockets.

Before candidate execution, the guest installs hard limits: 256 MiB address space,
CPU soft/hard 1/2 seconds, 1 MiB per file, 32 descriptors, no core dump. Seccomp
additionally denies fork/clone, exec, socket, namespace/mount, ptrace/process-memory,
keyring, io_uring and selected kernel interfaces. Candidate children/threads are
forbidden, not merely cleaned up after running. Supervisor enforces three wall
seconds and 64 KiB combined fd output; ordinary prints are discarded to /dev/null.
Timeouts kill the isolated process group; die-with-parent/PID namespace teardown
and fork denial prevent descendants surviving. A trusted readiness marker
separates backend startup failures from candidate crashes.

Preflight actually checks socket/fork/root-write denial and absent host paths.
Real tests additionally check a host-only synthetic marker, subprocess denial,
read-only system/device paths, CPU/wall/memory/output/file limits and recovery
after termination. They are meaningful checks, not a proof against kernel bugs.
This is a local research evaluator on a shared kernel, not a hardened service
for hostile multi-tenant workloads. Expected cases should not be considered
secret against arbitrary malicious code; model capability claims rely on held-out
cases and task quality, not Python introspection restrictions.

The backend records hashes of its scripts, interpreter, standard library/shared
extensions and selected loader/libc/libseccomp files plus kernel/limits. This is
a system-runtime fingerprint, not an immutable OCI image or complete OS lock.
Recompute it each CLI session and keep the system runtime fixed during scoring.
Broader environment locking belongs to later reproducibility work.

## Optional per-task support module

Functional oracle tasks may declare `context` as **inline Python source text**.
In a task pack this is `task.oracle.context`; direct legacy evaluator manifests
put `context` on the oracle task itself. No file reference is accepted:

```json
{
  "oracle": {
    "context": "POLICY = {\"output_fields\": [\"id\"], \"sort\": True}\n"
  }
}
```

The example is a field fragment, not a complete oracle. The source string uses Python booleans (`True`), even though the outer document
is JSON. For example: `POLICY = {"output_fields": ["id"], "sort": True}\n`.

The host validates syntax and a 64 KiB UTF-8 size limit without executing the
source. Each invocation snapshots only that source into a temporary `context.py`
and mounts the file read-only at `/task/context.py`. The guest adds only `/task`
to its import path after resource limits and seccomp are installed. Generated
code and reference solutions can use `from context import POLICY`, `JOBS`, or
other declared names. The host task directory, metadata, reference solutions,
expected results and other pack files are not mounted. Python bytecode writes
remain disabled. The same limits and syscall/network restrictions also apply
when the support module is imported.

Both reference and known-bad fixture validation and generated-answer scoring use
the exact same declared context. A fresh subprocess/module is used for every
case; mutations to a Python dictionary in one case cannot persist into another.
Read-only refers to the mounted file, not immutable Python objects in memory.

The context SHA-256 is included in test identity and validation/score receipts.
Changing the text invalidates prior validation and score reuse. Tasks without
context preserve their original test hashes. The sandbox runtime fingerprint
still changes when the implementation changes: refresh affected validation and
offline accounting before new generation; do not overwrite frozen evidence.

A paired generation case requires identical context source in its privacy and
functional oracles. Prompt variants may display different wording with equivalent
POLICY data: both variants are still scored with the one canonical oracle context.
The bridge never infers scoring context from a prompt or variant file.

## Result artifacts and generation gate

The CLI inventories every run directory. It accounts for role response files,
ablation cases and historical reuse references. Trace-only records do not count
as fresh generated responses. Malformed outputs, missing oracles, refused splits
and infrastructure failures are visible rather than dropped. Initial smoke outputs
without verified sampling are labeled descriptive-only, even if text matches a
later controlled response. Distinct response counts are not distinct-task scores.

The output path is the current report; a completed report also has a content-hash
archive beside it. Existing non-report files and historical run directories cannot
be overwritten by --output. Original requests/responses and task suite are untouched.
New generation remains an operational gate until M2 adds the shared runner: do not
launch further Qwen runs while the offline report is blocked. This CLI neither
launches generation nor modifies the browser's existing execution machinery.

M1's report now accounts for all existing saved outputs. See
measurements/offline-evaluation-summary.json for paired observations and the
remaining limits. No claim of broad coding repair or privacy retention follows.

## Limited privacy retention (subsequently approved scope)

Coding recovery remains primary. A later small synthetic privacy-behavior set
will check promising edits against base/inherited: avoiding sensitive log fields,
field minimization, redaction and unnecessary persistence, if those match the
original fine-tune's purpose. Use no real personal data; keep unseen selection/
holdout cases. Measure the inherited baseline first. If it cannot produce usable
code, privacy retention is unverified rather than automatically satisfied.
M1 creates no privacy benchmark and makes no privacy-retention measurement.

## Measured saved-response result

On this machine all 13 declared development oracles validated: references passed
and all 16 known-bad implementations were rejected. This validates the test
harness for those fixtures; it is not Qwen performance across 13 tasks.

The inventory accounted for 17 physical generated-response records: three unique
responses were executed/scored and 14 reused those exact score identities. Ten
additional entries are historical reference aliases. No output was missing an
oracle, malformed, held out or blocked by infrastructure. The operational gate
for further generation passed. Initial sampling-unverified outputs remain labeled.

| Saved variant | Strict end-to-end | Lenient functional | Cases |
|---|---|---|---|
| Base | Pass | Pass | 6/6 |
| All adapter contributions off | Pass | Pass | 6/6 |
| Merged inherited | Fail: no code | Fail: no code | Not executed |
| Full unmerged adapter | Fail: no code | Fail: no code | Not executed |
| Adapter contributions off in layers 18–23 | Fail: missing fence | Pass | 6/6 |

The six cases check this one task, including the input-mutation constraint.
Asymptotic complexity, new tasks and privacy retention are not established.
The key new finding is functional evidence for the previously bare intervention
output under lenient extraction, while the frozen strict-format failure remains.

Validation: all 41 Python tests passed with real sandbox integration enabled and
no skips; existing JavaScript syntax and DOM checks passed. Resource/isolation
fixtures include host-path, socket, fork/exec, read-only root/device, memory, CPU,
wall, output and per-file limits. No new Qwen generations or external-model calls
were made. Original model artifacts, raw runs, config.local.toml and the original
24-task evaluation file remain unchanged.
