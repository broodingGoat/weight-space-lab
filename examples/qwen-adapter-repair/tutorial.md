# Experiment 1: read the evidence before editing

This project records an inherited Qwen3-8B adapter that failed basic coding tasks,
the scalar repair baseline, and subsequent edits. Importing and reading it requires
no GPU, model download, inference or OpenAI request. It does not reproduce the
training or run the model again.

From the repository, import the project with the locally installed CLI:

```bash
../../.venv/bin/lab import examples/qwen-adapter-repair/project.toml --workspace workspaces
../../.venv/bin/lab attach-evidence examples/qwen-adapter-repair/investigations.json --workspace workspaces
```

The descriptor pins the original measurement hash and identifies the development
evidence to copy. Import validates each saved response/test identity and score
aggregate, then publishes a separate read-only project. Repeating the same import
is safe and idempotent; changed evidence cannot replace an existing project.

Use **Projects · saved evidence** in the existing application at
**http://127.0.0.1:8765/workbench/** after restarting it with the updated source.
If you only need the CPU evidence reader, stop that listener and use:

```bash
../../.venv/bin/lab serve --workspace workspaces
```

This uses **8765**, and refuses to choose another port if it is occupied. Open
http://127.0.0.1:8765/ in that mode. The CLI can also read the exact measurement:

```bash
../../.venv/bin/lab show qwen-adapter-repair --workspace workspaces --measurement
```

1. **Overview:** begin with the half-strength scalar baseline: 11/12 functional,
   0/12 strict. The inherited original has 3/12 functional; the base has 12/12
   functional and strict. The latest Astra edit has 10/12 functional, 0/12 strict
   and was rejected. The historical choice is not recomputed by opening the page.
2. **Candidates:** inspect parent identities and the pinned scalar baseline.
   The latest candidate changes layer 35 down_proj and layer 17 up_proj/down_proj
   B tensors. Its 88.18% update energy does not imply preserved functionality.
3. **Tasks:** open coding-09. The latest edit regresses on whitespace-only input.
   Read the raw response and failing case. Functional success, requested format
   and combined strict success are separate recorded outcomes.
4. **Tasks → View exact intervention:** each response shows its parent, operation,
   scope, magnitude and recorded outcome. Follow the intervention to its exact
   saved specification and, for the programmed edits, the hash-matched original
   Python program. Follow **Motivating evidence** and use **Back to task** to return.
5. **Candidates → Find edit targets in saved investigations**, or **Probes**:
   read the initial grouped screen, all 18 loop candidates, earlier geometric
   inspection, and the format screens (72 block and 27 projection/scope cases).
   Functional recovery remains separate from format targeting. **Inspect target**
   shows the actual recorded selector and source row, not a new executable edit.
   For format, compare log-odds gains with the three generated-answer confirmations
   and the rejected persistent reflection. No format repair was demonstrated.
   Patches and adapter switches are separate operations; patch gains can identify
   compensation points. The attachment includes saved summaries, not activation
   tensors or a new activation comparison.
   Choose **Draft from target** to configure an unexecuted scalar edit in a
   separate draft. Choose the parent explicitly, preview and save. Reopen under
   **Interventions → Separate intervention drafts**; no weights are edited here.
   Use **Candidates → Compare with parent and scalar baseline** to filter
   regressions and read saved responses side by side. For the latest reflection,
   parent and scalar baseline are the same artifact: the check functional delta
   is −1, from the coding-09 regression.
6. **Evidence:** inspect the source measurement hash and historical controls.
   All twelve fresh-process outputs matched. This proves reproduction of that
   saved candidate, not that it repaired the model.

The check tasks were reused and participated in acceptance. They must not be
described as clean independent evaluation. Holdout was not used, privacy retention
is unmeasured, and the small coding suite is not a general capability assessment.

Once imported, the four project files contain everything this reader needs,
including raw responses and recorded failing cases. Copy the complete project
directory to another workspace's `projects/` directory to read it without the
original model files or source run paths. Hash verification detects accidental
changes; these hashes are content identities, not digital signatures.
To carry the added investigations too, copy
`workspaces/project-context/qwen-adapter-repair.json` into the destination workspace's
`project-context/` directory. It contains pinned copies of its sources, so source
paths are provenance labels and are not opened when viewing. Both imports are
idempotent; changed content cannot overwrite an existing attachment. The display
summaries are authored interpretations, with original records available separately.

New saved-response experiments can already be created from content; see the toy
task-pack example. Model editing and execution in the generic workbench remain
later increments. This frozen project will remain read-only.
