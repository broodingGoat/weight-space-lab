# Strict-format repair: teacher-forced phase

The frozen configuration is [strict-probe.json](strict-probe.json). Active evidence:
`workspaces/strict-repair/4833b726e7684aada90056000962c638/`.
The earlier `e575190c9fdf4edf9099536ed95fbdad` directory was preparation only;
its separate supersession record documents the gate-path correction. No model
was run for that preparation.

The current phase measures six tuning prompts in three frozen contexts: original
fence request, explicit raw-code request, and the training-style excerpt request.
C3 is an implicit learned-format check, not an explicit no-fences instruction.
Its excerpt contains a function signature with `pass`, not the solved function.
Opening-prefix likelihoods are teacher forced; no complete answer is generated.

The plan compares base, final and physical half-strength anchors, ten global
strengths, then cumulative top/bottom switches if the global screen finds no
candidate meeting every criterion. All layers stay active. LoRA contribution
scales are restored after each intervention. Existing checkpoint-63 norm audits
are reused only after verifying that its weight hash equals final's.

Preservation uses all 30 available repository-separated evaluation rows as
**preservation development data**, not untouched holdout. Row IDs, source hashes,
split disjointness and exact training-style tokenization are recorded. Loss is
micro-averaged over target tokens, with per-example losses retained. Global
variants are all measured; cumulative variants receive preservation evaluation
only after passing the frozen instruction criteria. Missing retention is not zero.
The training script and all input artifacts are pinned and rechecked.

The retained-loss-advantage ratio is undefined unless base minus final loss is
at least 0.01 nats/token. Eligibility requires the frozen margins and argmax
checks, plus retained advantage at least 0.8. Ratios measure this dataset's loss
advantage, not a fraction of privacy capability. No full functional result is
claimed from likelihood or KL.

A2 fits unit C1–C2 residual mean directions on the same six base prompt pairs,
then measures base/final/half projections. Direct attention/MLP readout
contributions use each forward's actual final RMS normalization factor, with
explicit residual and readout rounding corrections and reconstruction checks.
These observations do not establish defective layers or formatting-specific
causal directions. No check forwards, gradients or provider calls occur.

New artifacts include the immutable plan/request, gate report and archive,
tokenization identities, per-variant cases/losses, screen rows, A2 vectors and
mechanisms, final `strict-repair-probes.json`, and runner receipts. Mutable
progress/state belong only to this new job. Historical runs, weights,
measurements and local configuration are protected against modifications.

The CLI/browser share the existing GPU runner lock. The workbench home shows
**Teacher-forced probe jobs**; its read-only view has a refresh button, frozen
thresholds, progress and measured tables. It cannot launch generation or edits.
The job stops after A/A2. Phase B needs explicit approval and a frozen candidate
list; actual answers must pass the existing isolated functional/format scorer.

Preparation and offline accounting can be reproduced without changing old data:

```bash
../../.venv/bin/python -m tool.strict_probe \
  --source runs/d24b747f2c4d4863b884edf5417a3080 \
  --configuration examples/qwen-adapter-repair/strict-probe.json \
  --workspace workspaces/strict-repair \
  --data-root ../../data/processed \
  --training-script ../../scripts/train_qlora.py
```

Use the newly printed directory as `JOB_DIRECTORY`. Run
`python -m tool.evaluation_cli --runs runs --manifest evaluation/development-oracles.json --output JOB_DIRECTORY/evaluation/offline-evaluation.json`
before `python -m tool.runner start JOB_DIRECTORY`. Use the same environment,
GPU, source identities and configuration. Do not overwrite an existing plan or
silently change thresholds after inspecting the results.
