"""Recheck saved evidence without generating answers or accessing holdout tasks."""
import argparse
import json
import re
from pathlib import Path

from .core import atomic_json, digest
from .evaluate import canonical
from .generation_gate import verify


def validate(runs, specification):
    runs = Path(runs).resolve()
    spec = json.loads(Path(specification).read_text())
    artifacts, checks = {}, {}
    def read(run_id, name):
        if not re.fullmatch(r"[0-9a-f]{32}", run_id): raise ValueError("Invalid run ID")
        path = runs / run_id / name
        artifacts[f"{run_id}/{name}"] = digest(path.read_bytes())
        return json.loads(path.read_text())
    gate = verify(runs)
    paired = spec["paired_run"]
    base, merged = (read(paired, role + ".json") for role in ("base", "inherited"))
    adapter = read(spec["adapter_run"], "adapter.json")
    for role, result in (("merged", merged), ("adapter", adapter)):
        fields = ("input_token_ids", "rendered_prompt_sha256", "generation_config", "versions", "python", "gpu", "tokenizer_sha256")
        checks[role + "_matched_input_runtime"] = (base.get("generation_profile_verified") is True
            and result.get("generation_profile_verified") is True
            and all(k in base and k in result and base[k] == result[k] for k in fields))
    sweep_id = spec["ablation_run"]
    request, sweep = read(sweep_id, "request.json"), read(sweep_id, "ablation.json")
    cases = {case["id"]: case for case in sweep["cases"]}
    checks["full_replay"] = cases["full"]["generated_token_ids"] == adapter["generated_token_ids"] == request["expected_full_adapter_token_ids"]
    checks["all_off_anchor"] = cases["all_off"]["generated_token_ids"] == base["generated_token_ids"] == request["expected_base_token_ids"]
    checks["restoration"] = cases["restored"]["generated_token_ids"] == cases["full"]["generated_token_ids"]
    checks["sweep_complete_controls"] = (sweep.get("status") == "complete" and sweep.get("scales_restored") is True
        and sweep.get("base_layers_bypassed") is False and sweep.get("weight_files_modified") is False
        and len(sweep.get("controls", {})) == 3 and all(sweep["controls"].values()))
    for run_id in spec["trace_runs"]:
        trace = read(run_id, "trace.json")
        required = {"unchanged_trace_matches_plain", "candidate_trace_matches_plain", "restored_matches_original"}
        controls = trace.get("controls", {})
        checks["trace_" + run_id] = (trace.get("status") == "complete" and trace.get("scales_restored") is True
            and required.issubset(controls) and all(c.get("passed") is True for c in controls.values())
            and trace.get("activation_patching") is False and trace.get("weight_files_modified") is False)
    report = json.loads((runs / "offline-evaluation.json").read_text())
    outcomes = []
    selected = {(paired, "base"), (paired, "inherited"), (spec["adapter_run"], "adapter"),
                (sweep_id, "all_off"), (sweep_id, "without_18_23")}
    for entry in report["entries"]:
        if (entry["run_id"], entry.get("case_id")) not in selected: continue
        score = report["scores"][entry["score_id"]]
        outcomes.append({"run_id": entry["run_id"], "case_id": entry["case_id"], "task_id": score["task_id"],
                         "strict_pass": score["strict_pass"], "lenient_pass": score["lenient_pass"],
                         "passed_cases": sum(c["verdict"] == "passed" for c in score["cases"]),
                         "executed_cases": len(score["cases"]), "test_sha256": score["test_sha256"]})
    checks["all_selected_outputs_scored"] = len(outcomes) == len(selected)
    checks["controlled_selected_outputs"] = all(e.get("generation_profile_verified") is True for e in report["entries"]
        if (e["run_id"], e.get("case_id")) in selected)
    result = {"schema_version": 1, "status": "passed" if all(checks.values()) else "failed",
              "generation_performed": False, "strategy_sha256": digest(Path(specification).read_bytes()),
              "evaluation_gate": gate, "checks": checks, "artifacts": artifacts, "outcomes": outcomes,
              "scope": "Revalidation of existing evidence on one coding task; not an independent replication.",
              "unresolved": ["Development-task generalization", "Checkpoint failure onset", "Matched merged/unmerged logit equivalence",
                             "Synthetic privacy retention", "Fresh GPU replication"]}
    result["report_sha256"] = digest(canonical(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--strategy", type=Path, default=Path("examples/validation/current-evidence.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence-validation.json"))
    args = parser.parse_args()
    if args.output.resolve().parent != args.runs.resolve():
        parser.error("Write validation reports directly into the runs directory")
    result = validate(args.runs, args.strategy)
    if args.output.exists() and "strategy_sha256" not in json.loads(args.output.read_text()):
        parser.error("Refusing to overwrite a non-validation file")
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__": main()
