# GitHub source snapshot

Prepared December 10, 2026 and made public at the owner's explicit request under
`broodingGoat/weight-space-lab`. The owner authorized upload, public visibility and the MIT License for the tool
and accompanying documentation. See [LICENSE](../../LICENSE); external model,
adapter, dataset and third-party rights remain separate.

## Boundary

This is a fresh Git history containing the current tool implementation, tests,
portable example content, edit programs and curated documentation. It includes a
working case-study draft, explicitly describing partial functional recovery and
unfinished strict-format repair.

Excluded: original Git history; raw run/weight/measurement/evaluation directories;
local experiment workspaces and inventories; provider transcripts; conversations;
credentials and actual provider configuration; unrelated training/Project 2 files.
The original research checkout and all its artifacts are preserved locally.

Saved-project descriptors reference historical artifacts that are deliberately
absent. A new user should start with the synthetic task-pack example. Original
case-study import and GPU execution require their separately supplied inputs.

## Secret review

Gitleaks 8.30.1 was downloaded from its official GitHub release and checked against
its published SHA-256 checksum. Default rules found no secrets in the exported
working tree. The original history scan flagged five measurement entries; inspection
identified a run/session identifier and hashes, rather than credential values.
Those measurement files and all original history are excluded regardless.
Machine-specific documentation paths were replaced by placeholders in the export.
Scans reduce risk; they do not prove the absence of every possible secret or private datum.
The `.gitignore` excludes provider settings, credentials, model files and research outputs.

## Validation

- Portable subset: 115 Python tests, 106 passed and 9 skipped for unavailable optional integrations.
- Six additional tiny synthetic tensor/export tests passed with existing torch/safetensors dependencies, CUDA disabled.
- Six browser DOM/model scripts passed with mocked transport.
- Built source/wheel packages are checked separately from the Git export.
- Fresh-wheel installation and the saved-response synthetic workflow are smoke-tested.
- No subject-model inference, cloud GPU run, external model API call or holdout access is part of this export.

## Ongoing release work

Review changes to the case-study draft and separately governed model/data licenses;
configure project contacts and CI; and repeat secret/content checks on
any additional material. No Hugging Face weights or full research archive are
implicitly included in this repository.
