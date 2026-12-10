"""Reports distinguish recorded selection, exposure, missing scores and task flips."""
from __future__ import annotations

from typing import Any

from .events import exposure
from .experiments import TrialStore, completed_results


def report(store: TrialStore, experiment_id: str) -> dict[str, Any]:
    definition, pack, log = store.read(experiment_id)
    with log.transaction():
        records = log.read()
        rows = completed_results(store.directory(experiment_id), records)
        inspected = sorted({observation["task_id"] for row in rows for observation in row["observations"]})
        if inspected:
            # Showing check outcomes to a human can guide their next proposal.
            # Record exposure before returning it; never claim those tasks clean.
            log.append("evidence_inspected", {"task_ids": inspected, "purpose": "report_display"})
            records = log.read()
    uses = exposure(pack.snapshot, records)
    changes = [record["payload"]["incumbent_change"] for record in records
               if record["kind"] == "candidate_completed" and record["payload"]["incumbent_change"]]
    baseline = next((row for row in rows if row.get("candidate_id") == definition["scalar_baseline_id"] and row["status"] == "scored"), None)
    warnings = []
    check = [value for value in uses.values() if value["role"] == "check"]
    if any(len(set(value["attempts"])) > 1 for value in check):
        warnings.append("Check reused across candidate attempts; not independent evaluation")
    if any(value["selection_use"] for value in check):
        warnings.append("Selected on check: check outcomes participated in acceptance")
    if any(value["initial_status"] != "clean" for value in check):
        warnings.append("Check exposure was not declared clean at creation")
    if any(value["inspection_count"] for value in check):
        warnings.append("Check evidence was displayed; it is no longer clean for future selection")
    scored = [row for row in rows if row["status"] == "scored"]
    metric_names = {key for row in scored for metrics in row["metrics"].values() for key in metrics}
    for metric in sorted(metric_names):
        values = [metrics.get(metric) for row in scored for metrics in row["metrics"].values()]
        measured = [value for value in values if value is not None]
        if measured and all(type(value) in (bool, int, float) and value == 0 for value in measured):
            warnings.append(f"All-zero measured column: {metric}")
    flips = []
    if baseline:
        for row in scored:
            for task_id, metrics in row["metrics"].items():
                for metric in ("functional_pass", "format_pass", "strict_pass"):
                    before = baseline["metrics"][task_id].get(metric)
                    after = metrics.get(metric)
                    label = f"{'PASS' if before else 'FAIL'} → {'PASS' if after else 'FAIL'}" if type(before) is bool and type(after) is bool else "Unmeasured"
                    flips.append({"candidate_id": row["candidate_id"], "attempt_id": row["attempt_id"],
                                  "task_id": task_id, "metric": metric, "before": before, "after": after, "label": label})
    attempted = sum(record["kind"] == "candidate_attempted" for record in records)
    if attempted != len(rows):
        warnings.append("An attempted candidate has no committed completion; inspect interrupted evidence")
    return {"schema_version": 1, "definition": definition, "candidates": rows, "scalar_baseline": baseline,
            "incumbent_id": changes[-1]["to"] if changes else None, "incumbent_changes": changes,
            "candidate_attempt_count": attempted, "distinct_artifact_count": len({row["weight_sha256"] for row in rows if row.get("weight_sha256")}),
            "task_exposure": uses, "splits": pack.snapshot["splits"], "task_flips": flips, "warnings": warnings,
            "generation_performed": False, "artifact_identity_scope": definition["artifact_identity_scope"],
            "event_head_sha256": records[-1]["sha256"] if records else None}
