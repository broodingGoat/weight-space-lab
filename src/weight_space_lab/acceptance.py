"""Explicit metric selection and independent constraints, with durable reasons."""
from __future__ import annotations

import math
from typing import Any

from .tasks import TaskPack


def validate_rule(rule: dict[str, Any], pack: TaskPack) -> None:
    selection = rule["selection"]
    for spec in [selection, *rule.get("constraints", [])]:
        split = pack.snapshot["splits"].get(spec["split"])
        if split is None or split["role"] == "holdout":
            raise ValueError("Acceptance may reference only opened development splits")
        if spec.get("kind") not in ("pass_count", "mean") or not isinstance(spec.get("metric"), str):
            raise ValueError("Declare a metric and pass_count or mean aggregation")
        ids = spec.get("task_ids", split["task_ids"])
        if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(split["task_ids"]):
            raise ValueError("Metric task selection must be a nonempty subset of its frozen split")
    if pack.snapshot["splits"][selection["split"]]["role"] != "selection":
        raise ValueError("Selection metric must use the declared selection split")
    minimum = selection.get("minimum_improvement", 0)
    if selection.get("direction") not in ("maximize", "minimize") or type(minimum) not in (int, float) or not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Selection needs a finite nonnegative improvement and direction")
    for constraint in rule.get("constraints", []):
        if constraint.get("operator") not in ("gte_incumbent", "lte_incumbent", "gte", "lte"):
            raise ValueError("Unknown acceptance constraint")
        if constraint["operator"] in ("gte", "lte"):
            value = constraint.get("value")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Absolute constraint needs a finite value")


def aggregate(spec: dict[str, Any], metrics: dict[str, dict[str, Any]], pack: TaskPack) -> float | int:
    ids = spec.get("task_ids", pack.snapshot["splits"][spec["split"]]["task_ids"])
    values = [metrics.get(task_id, {}).get(spec["metric"]) for task_id in ids]
    if spec["kind"] == "pass_count":
        if any(type(value) is not bool for value in values):
            raise ValueError("Selection/constraint metric is unmeasured or not boolean")
        return sum(values)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("Continuous metric is unmeasured or nonfinite")
    return sum(values) / len(values)


def decide(rule: dict[str, Any], candidate: dict[str, Any], incumbent: dict[str, Any], pack: TaskPack) -> dict[str, Any]:
    selection = rule["selection"]
    reasons = []
    try:
        current = aggregate(selection, candidate, pack)
        previous = aggregate(selection, incumbent, pack)
        improvement = (current - previous) * (1 if selection["direction"] == "maximize" else -1)
        if improvement <= 0 or improvement < selection.get("minimum_improvement", 0):
            reasons.append("Selection metric did not improve by the declared minimum; ties are rejected")
        constraints = []
        for spec in rule.get("constraints", []):
            actual = aggregate(spec, candidate, pack)
            operator = spec["operator"]
            target = aggregate(spec, incumbent, pack) if operator.endswith("incumbent") else spec["value"]
            passed = actual >= target if operator.startswith("gte") else actual <= target
            constraints.append({"metric": spec["metric"], "split": spec["split"], "actual": actual,
                                "target": target, "operator": operator, "passed": passed})
            if not passed:
                reasons.append(f"Constraint failed: {spec['metric']} on {spec['split']}")
        return {"accepted": not reasons, "measured": True, "selection_value": current, "incumbent_value": previous,
                "constraints": constraints, "reason": "; ".join(reasons) or "Selection improved and every declared constraint passed"}
    except ValueError as exc:
        return {"accepted": False, "measured": False, "reason": str(exc), "constraints": []}
