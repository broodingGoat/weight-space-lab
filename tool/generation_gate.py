"""Verify that the offline report still accounts for all saved outputs."""
import json
from pathlib import Path

from .core import digest
from .evaluate import canonical, VERSION
from .extraction import extraction_identity
from .evaluation_cli import inventory


def verify(runs, manifest=None, *, pending_run=None, report_path=None):
    runs = Path(runs)
    manifest = manifest or Path(__file__).resolve().parents[1] / "evaluation/development-oracles.json"
    report = json.loads((Path(report_path) if report_path else runs / "offline-evaluation.json").read_text())
    content = dict(report)
    claimed = content.pop("report_sha256", None)
    if (claimed != digest(canonical(content)) or report.get("protocol") != VERSION
            or report.get("status") != "complete" or not report.get("new_generation_gate_passed")
            or report.get("generation_performed") is not False):
        raise ValueError("Offline evaluation report is incomplete or its hash is invalid")
    if report["manifest_sha256"] != digest(Path(manifest).read_bytes()) or report["extraction"] != extraction_identity():
        raise ValueError("Evaluation tests or extraction changed; rerun offline evaluation")
    tasks = json.loads(Path(manifest).read_text())["tasks"]
    from .evaluate import test_identity
    for task in tasks:
        if task["split"] != "development": continue
        validation = report.get("validations", {}).get(task["id"], {})
        if not validation.get("valid") or validation.get("test_sha256") != test_identity(task):
            raise ValueError("Development oracle validation is missing or stale")
    from . import evaluate
    scorer_hash = digest(Path(evaluate.__file__).read_bytes())
    if any(s.get("scorer_sha256") != scorer_hash for s in report["scores"].values()):
        raise ValueError("Scorer changed; rerun offline evaluation")
    keys = ("run_id", "artifact", "case_id", "source_run_id", "request_sha256", "artifact_sha256")
    current = [r for r in inventory(runs) if r["run_id"] != pending_run]
    for row in current:
        directory = runs / row["run_id"]
        if (directory / "request.json").is_file():
            row["request_sha256"] = digest((directory / "request.json").read_bytes())
        if row.get("artifact"):
            row["artifact_sha256"] = digest((directory / row["artifact"]).read_bytes())
    def identities(rows):
        return sorted(canonical({k: r.get(k) for k in keys}).decode() for r in rows)
    if identities(current) != identities([r for r in report["entries"] if r["run_id"] != pending_run]):
        raise ValueError("Saved responses changed or were added; rerun python -m tool.evaluation_cli before generation")
    return {"report_sha256": claimed, "accounted_entries": len(current), "verified": True}


def verify_paired(directory):
    """Preserve the legacy accounting anchor and require both scores per new answer.

    A new output root never exempts previously saved evidence from accounting.
    The paired inventory counts physical responses, not their two scoring uses.
    """
    from weight_space_lab.execution import read_request, verify_accounting
    directory = Path(directory).resolve()
    request = read_request(directory)
    source = verify(Path(request["evaluation_gate_runs"]),
                    manifest=Path(request["evaluation_gate_manifest"]) if request.get("evaluation_gate_manifest") else None,
                    report_path=Path(request["evaluation_gate_report"]))
    paired = verify_accounting(directory)
    return {"verified": True, "source": source, "paired": paired}
