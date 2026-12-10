# Preparing a public release

The repository is organized for eventual public release, but no license has been
selected and no public release is claimed. Do not push the current history or
publish a package merely because local runtime paths are ignored.

## Public-source boundary

Public candidates include reviewed runtime source, portable synthetic examples,
tests, current user/developer documentation and explicit dependency metadata.

Local-only material includes model weights, raw runs, workspace state, private
configuration, model inventories, provider transcripts, conversation exports,
restricted evaluation data, review bundles and unapproved publication drafts.
Curated case-study evidence requires a separate content/provenance review; it is
not automatically approved because it is called a measurement.

`MANIFEST.in` excludes these areas from source distributions. Wheels use the
explicit package discovery and asset rules in `pyproject.toml`. Build outputs go
to ignored `dist/` or a temporary directory. Neither mechanism removes previously
committed files from Git history.

## Required decisions before publication

1. Select a code license and record it consistently in a real LICENSE file and
   package metadata. Model/data licenses are separate. No license was chosen on
   the owner's behalf during organization.
2. Review the existing Git history. It already tracks local evidence and restricted
   evaluation paths. Choose an explicitly reviewed history migration or a fresh
   public-source repository. Preserve the complete local research repository.
3. Review and explicitly stage/commit the intended source tree. Significant new
   work is currently untracked; HEAD alone is incomplete. Never bulk-add this
   development directory or assume an ignored file was never committed.
4. Review exported documentation and optional case-study content. The comprehensive
   local guide links historical context that is intentionally absent from a
   default public source distribution. Finish the public-documentation pass before
   publishing, including removal/replacement of local-only links and machine paths.
5. Verify built source/wheel contents and install from those artifacts in a clean
   environment. Run the synthetic create/score/report flow and relevant unit/DOM
   checks. Document separately authorized sandbox/model integration checks.
6. Configure project hosting, issue/reporting contacts and CI deliberately. No
   hosting URL, public security contact or CI success is invented here.

## Read-only audit

```bash
python scripts/check_release.py
python scripts/check_release.py --json
```

The audit checks filenames and metadata, not secret values or task content. It
does not rewrite history, untrack files, stage changes, build a package, upload
anything or grant a license. A nonzero result currently means release decisions
remain pending; it is not a failure of the research workbench.

`review-bundles/` are private review artifacts. Their older builder is not a
public-release exporter and must not be used as one.
