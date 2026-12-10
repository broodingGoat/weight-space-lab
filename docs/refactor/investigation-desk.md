# Investigation desk

Open **http://127.0.0.1:8765/workbench/desk** or choose **Open investigation
desk** in the original workbench header. This is a parallel saved-evidence view
on the canonical application, not a replacement or another server.

The desk uses the imported project goal, candidate ledger, task splits and
sidecar investigation context. Candidate, reference, task, split and evidence-tab
selection stay in the URL so a reload or shared local link restores the comparison.
Candidates appear in numbered recorded ledger order, first to last. Creation
timestamps are not present in the import; this sequence describes the experiment,
not when training produced each checkpoint. The scalar baseline retains its badge
in chronological position rather than moving ahead of earlier entries.

## First walkthrough

1. In **Candidates**, select an adapter and reference. Read the functional and
   strict columns separately. Update energy is magnitude, not preserved capability.
2. Select a task and inspect **Responses** for paired raw outputs, separate format
   and functional outcomes, failing cases, and scoring identities.
3. Open **Edit** for the parent, exact specification, authored change summary and
   motivating investigations. These changes belong to the adapter, not one task.
4. Use **Find targets** for the existing candidate-finding results. **Draft from
   target** opens that exact source row in the original preview/save editor. Saving
   a separate draft still does not execute it.
5. Open **Activations**. If that precise task/reference/candidate pair has no
   attached capture, select one of the explicitly listed available pairs.
6. Switch attention, MLP and residual capture points or measurement. Click a cell
   to inspect all its recorded measurements and exact token position. Only recorded
   layers and tokens are drawn. The color scale is shared across capture points in
   the selected trace, not across independent traces.
7. Open **Traces** for overall capture duration, run identity, adapter lineage and
   compatibility controls. Per-forward-pass timings were not recorded; no synthetic
   waterfall is displayed.

## Attaching saved captures

```bash
.venv-lab/bin/lab attach-traces examples/qwen-adapter-repair/saved-traces.toml --workspace workspaces
```

The descriptor pins request/state/capture file hashes. The importer validates:

- The frozen project measurement, candidate/parent weight hashes and relationship.
- Exact development prompt tokens, response run IDs and saved first tokens.
- Completion, ordinary/traced agreement, restoration, and no weight writes or
  activation patching.
- Captured token identities and finite measurement arrays for every declared
  layer and attention/MLP/residual capture point.

Copies live in `workspaces/saved-traces/PROJECT/`, outside the immutable import and
original evidence. The HTTP API reads only these verified attachments. It cannot
scan arbitrary run paths, start a capture, edit an adapter or access holdout tasks.
This increment supports completed prompt-only `candidate-trace` evidence. Legacy
scale-only traces and new capture execution remain outside this view.

Experiment 1 attaches two existing local NNsight captures, both on `coding-01`:
half-strength versus inherited (layers 18, 23), and earlier Astra versus inherited
(layers 1, 6, 18, 20). Both display prompt positions 52 and 53 out of 54 input
tokens. These observations are not proof of faulty modules or a new repair.

## Validation

`tests/test_inspection.py` checks attachment identity, fail-closed validation,
source independence, route policy and original-import preservation.
`tests/test_desk_view.mjs` checks GET-only navigation, exact-pair capture matching,
missing evidence, literal response text, score/input comparability, URL state,
heatmap selection and linked edit specifications. Live browser checks cover the
same journey, draft deep links, reload restoration and narrow-screen layout.
