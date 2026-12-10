# Preparing releases

The public source snapshot is MIT-licensed. Preserve [LICENSE](../../LICENSE) and
its package metadata. Model, adapter, dataset and third-party licenses remain
separate. A GitHub source publication does not certify every model/runtime or
constitute a PyPI or model-weight release.

## Source boundary

Reviewed runtime source, portable examples, tests and documentation belong in
this repository. The initial export uses a fresh Git history; the original
research history remains local. See [the export record](github-export.md).

Keep model weights, raw runs, private configuration, credentials, provider
transcripts, conversation exports, restricted evaluation data and local research
workspaces outside the source release. Curated case-study evidence needs its own
content/provenance review. An ignored filename can still exist in Git history.

## Release checks

1. Verify the MIT license file and metadata, and preserve third-party notices.
2. Review the exact staged files and history; never bulk-import the research checkout.
3. Check documentation against current capabilities, separately reviewed evidence,
   and actual test results. Remove private paths and stale machine instructions.
4. Scan source and history for credentials without logging credential values.
5. Build and inspect source/wheel packages, including their license files. Install
   into a clean environment and run the synthetic create/score/report workflow.
6. Run the documented offline and DOM checks. Report optional skips. Model, sandbox
   and GPU integrations require their own explicit execution and evidence.
7. Configure release hosting, contacts and CI deliberately. Do not invent a successful
   workflow, runtime certification or independently validated research result.

## Read-only audit

```bash
python scripts/check_release.py
python scripts/check_release.py --json
```

This conservative audit checks filenames and metadata rather than credential or
private task contents. It does not publish, rewrite history or certify release
safety. Its nonzero exit means review is still required, even for an already public
repository. Private review-bundle builders are not public release exporters.
