"""Compare saved outcomes without confusing missing measurements with failures."""
from __future__ import annotations

from typing import Any

from .projects import ProjectSnapshot

METRICS = {"functional": "functional_pass", "format": "format_pass", "strict": "strict_pass"}


def compare_candidate(snapshot: ProjectSnapshot, candidate_id: str) -> dict[str, Any]:
    project = snapshot.project
    candidates = {item["id"]: item for item in project["candidates"]}
    candidate = candidates[candidate_id]
    references: dict[str, list[str]] = {}
    for role, candidate_key in (("Parent", candidate.get("parent_id")), ("Pinned scalar baseline", project["scalar_baseline_id"])):
        if candidate_key and candidate_key != candidate_id:
            references.setdefault(candidate_key, []).append(role)
    if not references:
        reference = project.get("reference_candidate_id")
        if reference and reference != candidate_id:
            references[reference] = ["Reference anchor"]
    observations = {(item["candidate_id"], item["task_id"]): item for item in snapshot.observations}
    comparisons = []
    for baseline_id, roles in references.items():
        role = " · ".join(roles)
        baseline = candidates[baseline_id]
        rows = []
        for task in project["tasks"]:
            before = observations.get((baseline["id"], task["id"]), {})
            after = observations.get((candidate_id, task["id"]), {})
            metrics = {}
            for name, key in METRICS.items():
                a, b = before.get(key), after.get(key)
                known = type(a) is bool and type(b) is bool
                metrics[name] = {"before": a, "after": b, "change":
                                 "unmeasured" if not known else "gain" if b and not a else "regression" if a and not b else "unchanged"}
            rows.append({"task_id": task["id"], "title": task["prompt"]["title"],
                         "declared_split": task["declared_split"], "evidence_status": task["evidence_status"], "metrics": metrics,
                         "before_response": before.get("raw_response"), "after_response": after.get("raw_response"),
                         "before_cases": before.get("cases", []), "after_cases": after.get("cases", []),
                         "before_score_sha256": before.get("score_file_sha256"), "after_score_sha256": after.get("score_file_sha256")})
        splits = {}
        for split, metadata in project["splits"].items():
            selected = [row for row in rows if row["task_id"] in metadata["task_ids"]]
            splits[split] = {}
            for metric in METRICS:
                values = [row["metrics"][metric] for row in selected]
                complete = bool(selected) and len(selected) == len(metadata["task_ids"]) and all(row["change"] != "unmeasured" for row in values)
                before = sum(row["before"] is True for row in values)
                after = sum(row["after"] is True for row in values)
                size_matches = bool(selected) and len(selected) == len(metadata["task_ids"])
                splits[split][metric] = {"before": before if size_matches and all(type(row["before"]) is bool for row in values) else None,
                    "after": after if size_matches and all(type(row["after"]) is bool for row in values) else None,
                    "measured_pairs": sum(row["change"] != "unmeasured" for row in values), "total": len(metadata["task_ids"]),
                    "delta": after - before if complete else None}
        comparisons.append({"role": role, "baseline": baseline, "splits": splits, "tasks": rows,
                            "gains": sum(any(metric["change"] == "gain" for metric in row["metrics"].values()) for row in rows),
                            "regressions": sum(any(metric["change"] == "regression" for metric in row["metrics"].values()) for row in rows)})
    return {"candidate": candidate, "scalar_baseline_id": project["scalar_baseline_id"], "comparisons": comparisons,
            "source_measurement_sha256": project["source"]["measurement_sha256"],
            "source_snapshot_files": snapshot.receipt["files"], "generation_performed": False,
            "warnings": project.get("caveats", []) + ["Saved development comparisons do not change historical acceptance or establish general capability."]}
