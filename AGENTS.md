# Weight Space Lab

This is a standalone workbench repository. Read `README.md`, `docs/user-guide.md`
and `docs/architecture.md` before changing workflow behavior. Current capabilities
and planned work must remain clearly distinguished.

## Code and experiments

- `src/weight_space_lab/` is the reusable CLI/evidence/scoring/intake stack.
  `tool/` is the existing execution stack. Keep torch, PEFT and NNsight imports lazy.
- Architecture-specific assumptions belong in explicit profiles/mappings, not
  generic experiment logic. Metadata recognition is not runtime certification.
- Prefer synthetic task packs and temporary workspaces. Do not start inference,
  external provider calls, downloads or GPU jobs merely to inspect or reorganize
  the repository. Provider actions require explicit invocation/authorization.
- Generated code runs only in the verified Bubblewrap/seccomp sandbox. No host
  execution fallback; no credentials or model mounts in generated-code guests.

## Evidence and execution boundaries

- Preserve original `runs/`, `weights/`, `measurements/`, `review-bundles/` and
  `config.local.toml`. Never read real holdout content as part of development.
  Frozen imports, hashes, parent relationships and historical decisions are facts.
- New edits require separate artifacts and manifests. Do not mutate source/base
  weights. Use matched inputs/runtime and verify compatibility and restoration.
- Keep the generation-accounting gate, shared runner, one GPU lock and canonical
  port 8765. Preserve preview/token/start, cancellation/resume and loopback/token/
  Host/Origin/CSP boundaries. Runtime source changes can invalidate resume.
- Update energy measures magnitude, not preserved capabilities. Reused check data
  is not clean confirmation. Unmeasured evidence must not become a zero or a pass.

## Checks and release

Use the offline subset and DOM checks in `CONTRIBUTING.md`; real sandbox/model
tests need their explicit environment/authorization. Report skips and limits.
No model download is required for default development fixtures.

Local artifacts and publishing drafts are not public-release inputs. Read
`docs/maintainers/releasing.md`; ignore rules do not remove committed history.
Do not stage, commit, push or publish without the user's instruction. Preserve
existing uncommitted work. Machine-specific runtime configuration is deliberately excluded from this source snapshot.
