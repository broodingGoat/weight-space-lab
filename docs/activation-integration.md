# Local NNsight integration

Implemented capture engine: NNsight 0.8.4, optional `trace` package extra.
It wraps the already loaded local PEFT model through `NNsight(model)`. It does
not load a second model, invoke hosted NDIF, or require an API key. Model loading
remains offline Transformers/PEFT with the existing NF4/BF16 profile. The browser
visualization is our own; NNsight supplies the capture mechanism.

## Run from the browser

1. Open a completed unmerged-adapter investigation or completed adapter sweep.
2. In Activation comparison, choose one intervention: target layers, module scope,
   and relative contribution multiplier. Initial selection is all contributions
   in layers 18–23 at multiplier zero.
3. Choose capture layers (default 16–25 and 35), final input positions (default
   eight, maximum 32), and prompt-only or a saved base/adapter continuation.
4. Preview the exact input IDs, positions, module/layer selection, controls and
   workload. Run the probe/comparison. One model loads; five forwards execute.
5. Inspect controls first. Results appear only when the comparison and all
   controls complete. Select heatmap cells for exact measurements.

Runs use `/api/trace/preview` and `/api/trace/start`, the same single-active-job
queue and cancel action as generation runs. Every run stores request.json,
run.json, progress.json, adapter.log, and trace.json. Failed captures preserve
partial controls with failed status. Existing base/inherited/adapter generations
are shown as historical references; trace jobs do not generate new responses.

## Matched tokens and teacher forcing

The saved rendered prompt token IDs are reused exactly. Prompt-only forward
predicts the first response token. Continuation mode appends a prefix (1–32
saved generated IDs) from the selected base or adapter output. Every variant
receives the same complete tensor and attention mask, with cache disabled.
This is teacher forcing by direct input construction, not constrained decoding
or training. The final distribution predicts the token after the full supplied
prefix. It is not a probability display for arbitrary selected earlier cells.
Forced continuations do not demonstrate spontaneous generation or correctness.

## Capture and controls

The worker verifies source hashes, adapter compatibility, PEFT version, original
inference package versions, Python version, GPU identity, prompt tokenization,
and generation profile against the saved controls before loading the model.

For both full and intervention variants, collect selected positions from:
attention module output, MLP module output, and decoder block output (the residual
stream after that block). Tuple-returning modules use their first tensor. Resolve
module paths from the actual wrapped model, and read attention -> MLP -> decoder
output in forward order. Keep only selected float32 CPU slices, then write small
JSON summaries; no complete activation tensors or graph dumps are persisted.
The model forwards use `logits_to_keep=1`, `use_cache=False`, inference mode.

Five forwards, in order:
1. Ordinary full adapter.
2. NNsight full adapter, capturing activations and final logits.
3. Ordinary candidate under temporary LoRA scales.
4. NNsight candidate under exactly those scales and identical input IDs.
5. Ordinary full adapter after restoring all contribution scales.

Require full trace versus ordinary full, candidate trace versus ordinary
candidate, and restored versus original logits to pass torch.allclose with
atol=0.001, rtol=0.001; record maximum absolute differences and finite checks.
Prompt-only additionally requires full-adapter argmax to match the saved greedy
first token. Tolerance does not imply bitwise equality; observed differences
are reported. Original LoRA scales are recorded and restored in finally blocks.
No base layer is bypassed; no parameter tensor or model file is written.

## Measurements

For full activation a and candidate activation b, separately per module/token:
- full and candidate L2 norms;
- absolute difference norm ||b-a||2;
- relative difference ||b-a||2 / max(||a||2, 1e-12);
- cosine similarity.

The heatmap uses a shared linear color scale from zero to the observed maximum
relative difference for that run. Scales differ across runs: compare numbers,
not colors alone. A larger difference is not a causal importance or defect score.
Attention rows are attention output vectors, not attention probability matrices.

For final-next-token logits, softmax over the full vocabulary in float32.
Display the union of each variant's top 10 tokens, probabilities and probability
point differences. Compute entropy and Jensen–Shannon divergence over the full
vocabulary using natural logarithms. Rows do not sum to one unless the union
happens to contain all probability mass. This compares two vocabulary-aligned
variants sharing the canonical tokenizer, not unrelated external models.

## Scope and follow-on work

Compatibility is tested on the installed local runtime and recorded checkpoint;
other model families/wrappers may need different module path resolution. This
integration is observational capture during a contribution intervention. It does
not implement activation patching, trained probes, arbitrary tensor editing,
external-model proposals, a multi-task suite, or isolated functional evaluation.
See next-investigation.md for those steps. Original weights remain unchanged.

Primary references checked during implementation:
- https://nnsight.net/documentation/modeling/base/
- https://github.com/ndif-team/nnsight/blob/main/docs/usage/trace.md
- https://nnsight.net/getting-started/installation/

Current upstream docs describe Transformers 5.x; this project uses its generic
already-loaded-module wrapper with the established Transformers 4.57.6 baseline.
The local compatibility checks determine support, rather than assuming the
upstream loading examples apply unchanged.
