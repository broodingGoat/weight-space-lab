"""Read-only release-readiness audit; filenames only, no task/credential reads."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

LOCAL_PREFIXES = (
    "runs/", "weights/", "measurements/", "evaluation/", "workspaces/",
    "review-bundles/", "local/", "publishing/", "docs/checkpoints/", "docs/history/",
)
LOCAL_FILES = {"config.local.toml", "model-inventory.json", ".env"}


def audit(root: Path) -> dict:
    """Keep evidence content unopened and distinguish package exclusions from Git."""
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    tracked = [name for name in tracked if name]
    findings = []
    license_present = any((root / name).is_file() for name in ("LICENSE", "LICENSE.md", "LICENSE.txt"))
    findings.append({"check": "license", "status": "review_required" if license_present else "pending",
                     "detail": "Review the selected license and metadata" if license_present else "The owner has not selected a code license"})
    local = [name for name in tracked if name in LOCAL_FILES or name.startswith(LOCAL_PREFIXES)]
    findings.append({"check": "tracked_local_material", "status": "pending" if local else "review_required",
                     "file_count": len(local), "detail": "Review history before publication; ignore rules do not remove committed material"})
    source = set(name for directory in ("src", "tool", "tests") for path in (root / directory).rglob("*")
                 if path.is_file() and path.suffix in {".py", ".mjs", ".cjs", ".html", ".css", ".js"}
                 for name in [path.relative_to(root).as_posix()])
    missing = source - set(tracked)
    findings.append({"check": "source_tracking", "status": "pending" if missing else "pass",
                     "untracked_source_count": len(missing), "detail": "Stage and commit reviewed source only when explicitly authorized"})
    findings.append({"check": "packaging_rules", "status": "pass" if (root / "MANIFEST.in").is_file() else "pending",
                     "detail": "Build and inspect both distribution formats before release"})
    findings.append({"check": "public_docs_and_history", "status": "review_required",
                     "detail": "Finish local-link, case-study, contact and history review; this audit cannot certify publication safety"})
    return {"ready_to_publish": False, "read_only": True, "contents_scanned": False, "findings": findings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit(Path(__file__).resolve().parents[1])
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for finding in result["findings"]:
            counts = ", ".join(f"{key}={value}" for key, value in finding.items() if key.endswith("count"))
            print(f"{finding['check']}: {finding['status']} {counts}\n  {finding['detail']}")
        print("No files changed. Publication requires the pending owner/review decisions.")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
