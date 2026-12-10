# Durable runner and evidence validation (M2a)

This increment implements the execution and validation foundation of M2. The
12-task matrix, checkpoint onset measurements, checkpoint interpolation, and
matched merged/unmerged logit comparison remain subsequent work. It does not
implement an edit or claim that the model is repaired.

## What runs now

Browser buttons and `python -m tool.compare` both submit frozen requests to
`tool.runner`. A detached supervisor runs GPU workers sequentially. Closing the
browser or stopping the web server leaves the job running. Linux/WSL is required:
this implementation uses `/proc`, process groups, and `flock`.

A shared per-user lock at `/tmp/weight-space-lab-gpu-UID.lock` prevents cooperating
browser and CLI processes, including different checkouts, from running workers
simultaneously. The lock is inherited by the GPU worker. Killing its supervisor
therefore cannot silently free the GPU for a second worker. This coordinates
this tool; unrelated training processes do not participate in the lock. It
conservatively serializes every GPU on this machine rather than scheduling them.

Each run now has `job.json` (frozen request hash, Python/package/tool-source
identity, GPU UUID/driver identity when available, and evaluation report hash),
`run.json` (status, owner PID plus process-start identity, worker identity,
attempt history), a supervisor log, and per-role completion receipts. Receipts
bind output file hashes to the exact request. Raw outputs remain unchanged.

Cancellation terminates the worker process group, escalating to SIGKILL after
five seconds under a live supervisor. If the supervisor dies, cancellation can
terminate the recorded surviving worker, after checking its PID/start identity.
An orphan still holding the lock prevents resume or another job from starting.

Resume is deliberately coarse: a completed base/inherited/adapter role can be
reused after checking its receipt, model source hashes, frozen request, tool
sources, package versions, and hardware/runtime identity. An unfinished role is
rerun from the beginning. Ablation cases do not resume individually. Traces rerun
all five forwards because their old summary has no complete role source manifest.
Old historical runs without `job.json` remain readable and can replay into a new
job, but cannot resume. Replay uses the saved request without reading live editors;
it does not promise identical outputs if the referenced model files have changed. Changing
tool Python files invalidates resume: create a new job after a code change.

```bash
# Wait and print progress, or use --detach to return immediately.
python -m tool.compare --config config.local.toml --detach
python -m tool.runner replay runs/RUN_ID  # new run from saved task/config
python -m tool.runner status runs/RUN_ID
python -m tool.runner cancel runs/RUN_ID
python -m tool.compare --config config.local.toml --resume RUN_ID
# Direct resume needs only the saved request; no live config/task is read.
python -m tool.runner resume runs/RUN_ID
```

The browser has a **Resume saved run** button for eligible saved runs. The local
HTTP API adds POST `/api/resume`, GET `/api/validation`, and POST
`/api/validation/recheck`, with the same session token/host/origin checks as other
mutations. Running jobs are rediscovered by a newly started server.

## Offline scoring is now a generation gate

Before submitting any new job, the runner checks `runs/offline-evaluation.json`:
its content hash, completed status, current development manifest and extraction
hashes, validated development oracles, current scorer hash, and exact inventory
of saved outputs and request/artifact hashes must match. New or modified responses
block the next job until offline evaluation accounts for them. Missing reports
fail closed. A generation gate is an accounting prerequisite, not a capability
threshold: a model may fail every coding test and still be validly scored.

```bash
python -m tool.evaluation_cli
python -m tool.validation
```

Run the evaluator in an environment that permits Bubblewrap namespaces. It never
falls back to executing generated code on the host. The current job's own outputs
are excluded when checking whether it may start/resume; other jobs' outputs must
all be accounted for. This permits an interrupted job to finish its existing
frozen request. The gate is checked again at resume; its current hash is recorded.
The browser shows when new outputs have made the report stale. Offline evaluation
remains an explicit CLI step rather than executing generated code in the server.

## Strategy for validating the investigation

`examples/validation/current-evidence.json` selects the saved example evidence.
`python -m tool.validation` rechecks it without generation and writes
`runs/evidence-validation.json`. This example strategy refers to the original run
IDs, which are available on this machine but excluded from source distribution.
Another user supplies their own strategy/run IDs. The report records its strategy
hash, evidence hashes, checks, strict/lenient results, and unresolved questions.
The browser displays these results under **Evidence validation**.

1. **Saved evidence integrity.** Require a current scoring report. Check that base,
   merged, and unmerged responses share exact input IDs, rendered prompt hash,
   tokenizer, generation configuration, package versions, Python and GPU identity.
   Recompute full replay/all-off/restoration equality from saved token IDs rather
   than trusting control labels alone. Require completed trace compatibility and
   restoration checks before interpreting their summaries. These are checks of
   saved evidence, not new forwards or a new weight-file audit.
2. **Fresh replication.** Generate the unchanged original task with the same
   frozen greedy profile. Compare inputs, source hashes, runtime and generated
   IDs against the historical pair. Score the new outputs with the sandboxed
   evaluator. Exact token equality is a replication target for this fixed runtime;
   disagreement must be investigated and recorded rather than suppressed. One
   task still cannot establish general coding recovery.
3. **Development generalization.** Freeze a suite using the existing 12 development
   tasks, with stable prompt/template and decoding hashes. Score unchanged base,
   all-off anchor, full adapter, merged inherited and the predefined 18–23-off
   candidate. Keep strict format, lenient functional success, truncation, and
   echo observations separate. Compare paired task outcomes and retain failures.
   Neither holdout nor selection examples may guide search. Reuse a saved cell
   only when task, source, runtime and intervention identities match.
4. **Checkpoint onset and rollback.** Run the same suite at steps 21, 42, 63 and
   final. Verify adapter tensors and behaviorally relevant configuration before
   treating 63/final as aliases. Report earliest observed echo/failure per task;
   failure at step 21 only bounds onset at or before 21. Compare consecutive
   checkpoint deltas with the 18–23 observation using the existing norm audit,
   and use checkpoint rollback as a baseline. Interpolation is a later experiment.
5. **Merge equivalence.** Compare matched token IDs/masks and forced short prefixes,
   recording precision, quantization and attention implementation. Include
   same-variant repeat/reload controls; report absolute/relative logit errors,
   top-1 agreement, token gaps and distribution divergence. Quantizing merged
   weights differs from applying an adapter to a quantized base. A discrepancy
   is not automatically a merge defect. Higher-precision verification, or its
   explicit resource limitation, must precede exclusion of merging as a cause.
6. **Preservation before choosing a repair.** Use a small synthetic privacy
   retention guardrail plus a non-privacy retention proxy on disjoint splits,
   with base/full-adapter anchors. Do not use real personal data. Record adapter
   update/edit-size metrics so a proposed repair can be distinguished from
   rollback. Until those measurements exist, report retention as unverified.

Steps 3–6 describe pending measurements and acceptance gates, not completed
features in this increment. Programmed edits and gradient-fitted scalar baselines
remain separate categories; no base or LoRA A/B matrices are trained here.

## Verification and practical limits

The full Python suite exercises real sandbox containment when
`LAB_SANDBOX_INTEGRATION=1`, and actual loopback HTTP authorization and routing.
Runner tests use a tiny fixture worker in real subprocesses to exercise failures,
locking, cancellation, supervisor death and receipt reuse without loading Qwen.
DOM checks cover rendering; they are not a real-browser layout test. The actual
Qwen replay is recorded separately in `measurements/runner-validation-summary.json`.

The runner is a local process supervisor, not systemd or a queue service. It does
not survive reboot as a running job; after reboot it reports interruption and may
resume from verified completed roles. It does not schedule unrelated GPU users.
A browser server launched before this update must be restarted to load these
features; its old workers do not know about the shared lock.

Measured acceptance for this increment: 57/57 Python tests, zero skips with real
containment/loopback opt-in; JS syntax and DOM checks passed. Fresh base and
inherited outputs exactly reproduced the saved pair in 122.557 seconds. The live
port-8766 validation endpoint returned 200 with ten passed checks and five outcomes.
