"""A deterministic evidence representation: measured facts before optional AI prose."""
from __future__ import annotations

from .identity import canonical, digest

GLOSSARY = {
    "mean_margin": {"label": "Mean margin", "definition": "Average target-token minus reference-token log probability across the prompts in this context. Positive favors the target over this reference; negative favors the reference. This is not a probability.", "reading": "An average can hide a weak prompt. For example, margins +9 and −1 have mean +4 but minimum −1."},
    "min_margin": {"label": "Minimum margin", "definition": "Smallest margin across the prompts: the least favorable case for the target token.", "reading": "Use this for an all-prompts lower-bound rule. A high mean does not rescue a minimum below the frozen threshold."},
    "max_margin": {"label": "Maximum margin", "definition": "Largest margin across the prompts: the most favorable case for the target token.", "reading": "When the target should be suppressed, this is the hardest prompt to keep below the upper-bound threshold."},
    "fence_argmaxes": {"label": "Target first-token wins (argmax)", "definition": "Number of prompts where the target token has the highest logit across the entire vocabulary. Argmax means the index of the maximum; it is not an optimization being performed on weights.", "reading": "A positive target-versus-reference margin can still lose to a third token. A first-token win does not prove a complete response is correct or closes its fence."},
    "instruction_criteria": {"label": "Instruction criteria", "definition": "Whether every required prompt-context margin and first-token condition meets the frozen screening rules.", "reading": "This is a proxy screen, not an executable coding test or full-format pass."},
    "retained_loss_advantage": {"label": "Retained loss advantage", "definition": "(base loss − candidate loss) / (base loss − original adapter loss), using target-token losses on preservation development data. Undefined when the denominator is too small or nonpositive.", "reading": "0 means base-like loss; 1 means the original loss advantage is retained. This is dataset-specific prediction loss, not a percentage of privacy capability. Values outside [0, 1] are possible."},
    "update_energy": {"label": "Update energy retained", "definition": "Sum of squared effective LoRA update norms, ||(alpha/r)BA||², relative to the original adapter.", "reading": "A magnitude measure. It is not the fraction of model layers, neurons, intelligence or capabilities retained."},
    "eligible": {"label": "Eligible for confirmation", "definition": "Whether instruction and preservation criteria both pass. Eligibility proposes a later confirmation candidate; it does not authorize generation or revise a historical acceptance decision.", "reading": "Read eligible as worth testing next, not repaired."},
    "base_separation": {"label": "Base instruction separation", "definition": "Mean paired difference of residual projections between the two instruction contexts along a unit direction fitted on the base model's tuning prompts.", "reading": "This is an in-sample activation statistic. Prompt wording and length can contribute; the direction is not a proven instruction-following mechanism."},
    "separation_ratio": {"label": "Separation relative to base", "definition": "Adapted model's mean paired separation divided by the base model's separation along the same fitted direction.", "reading": "0.25 means one quarter of that measured separation, not one quarter of model capability. Reduced projection can reflect a weakened or rotated representation."},
    "contribution": {"label": "Direct readout contribution", "definition": "A component output projected through the measured final RMS normalization factor and the target-minus-reference unembedding direction.", "reading": "Positive supports the target relative to the reference in this readout. This is observational: upstream states and downstream normalization affect the number."},
    "difference": {"label": "Contribution difference", "definition": "Adapted component's mean direct readout contribution minus its base counterpart.", "reading": "A negative difference is less target support in this decomposition. It does not by itself identify faulty local weights."},
    "loss": {"label": "Target-token loss", "definition": "Mean negative log probability of supplied correct continuation tokens, weighted by their token counts.", "reading": "Lower means better prediction of these supplied targets. Teacher forcing supplies the continuation; it is not a spontaneous model answer or a functional test."},
}


def explain_probe(job: dict) -> dict:
    description = job.get("description")
    definition = description["definition"] if description else {}
    references = description.get("references", {}) if description else {}
    contexts = definition.get("contexts", {})
    result = job.get("result")
    facts = {}
    facts["design"] = {"goal": job["configuration"].get("goal", job["title"]), "thresholds": job["configuration"].get("thresholds", {}),
                       "contexts": contexts, "task_count": job["task_count"], "stage": (result or {}).get("phase", "probe"),
                       "preservation_status": job["preservation_split"].get("status"), "preservation_rows": job["preservation_split"].get("rows")}
    cards = []
    if result:
        controls = result.get("controls", {})
        failed = [name for name, value in controls.items() if value.get("passed") is not True]
        facts["controls"] = {"total": len(controls), "failed": failed,
                             "protected_inventory_unchanged": result.get("protected_inventory_unchanged"),
                             "source_hashes_reverified": result.get("source_hashes_reverified")}
        facts["preservation"] = {"losses": result.get("preservation_anchors"), "denominator": result.get("preservation_denominator"),
                                 "ratio_valid": result.get("preservation_ratio_valid"), "development_rows": job["preservation_split"].get("rows"),
                                 "clean_holdout": False}
        for anchor, values in result.get("anchors", {}).items():
            for context, values_ in values.items():
                facts[f"anchor:{anchor}:{context}"] = values_
    for row in job.get("screen", []):
        facts["screen:" + row["id"]] = {key: row.get(key) for key in ("id", "intervention", "summary", "instruction_eligible",
            "retained_loss_advantage", "fraction_of_adapter_retained", "eligible", "retention_measured")}
    eligible = [row for row in job.get("screen", []) if row.get("eligible") is True]
    if not result:
        takeaway = "This probe job has not published a final result. Completed rows are provisional evidence."
    elif facts["controls"]["failed"] or result.get("status") != "complete":
        takeaway = "The run is not validated. Resolve failed controls or incomplete execution before interpreting candidate eligibility."
    elif eligible:
        takeaway = f"{len(eligible)} candidate{'s meet' if len(eligible) != 1 else ' meets'} the frozen screening criteria. Complete-answer coding and format confirmation remain unverified."
    else:
        takeaway = "No candidate meets every frozen screening criterion. Near-misses may motivate a new, explicitly declared experiment."
    for row in eligible:
        spec = row.get("intervention", {})
        layers = spec.get("layers", [])
        layers_text = (f"{layers[0]}–{layers[-1]}" if layers and layers == list(range(layers[0], layers[-1] + 1)) else ", ".join(map(str, layers)))
        action = "Disable" if spec.get("multiplier") == 0 else f"Scale by {spec.get('multiplier')}"
        requested = row["summary"]["C1"]
        retention = row.get("retained_loss_advantage")
        explanation = (f"{action} the {spec.get('scope', 'selected')} adapter contributions in layers {layers_text}. Base transformer layers remain active. "
                       f"The target first token wins on {requested['fence_argmaxes']}/{job['task_count']} requested-format prompts, with weakest margin {requested['min_margin']:.3f}. "
                       f"In the other contexts, target first-token wins are {row['summary']['C2']['fence_argmaxes']}/{job['task_count']} and {row['summary']['C3']['fence_argmaxes']}/{job['task_count']}. "
                       f"Retained prediction-loss advantage is {retention:.1%}; update energy is {row['fraction_of_adapter_retained']:.1%}. These are separate measures.")
        cards.append({"title": row["id"], "text": explanation,
                      "evidence_ids": ["screen:" + row["id"]], "scope": "screening_only"})
    if result:
        cards.append({"title": "What the controls establish", "text": f"{len(result.get('controls', {})) - len(facts['controls']['failed'])}/{len(result.get('controls', {}))} controls passed. Controls check measurement/replay/restoration; they are not coding-task passes.", "evidence_ids": ["controls"], "scope": "measurement"})
    mechanisms = job.get("mechanisms")
    if mechanisms:
        valid = {key: row for key, row in mechanisms["instruction_separation"].items() if row.get("valid_direction")}
        for layer, row in valid.items():
            facts["separation:" + layer] = {name: {key: value for key, value in variant.items() if key != "rows"} for name, variant in row["variants"].items()}
        for index, row in enumerate(mechanisms.get("component_changes", [])):
            facts[f"component:{index}"] = row
        cards.append({"title": "What A2 can establish", "text": "The direction and readout measurements describe representation changes. They do not distinguish defective local weights from changed upstream states or prove a causal repair mechanism.",
                      "evidence_ids": ["separation:" + layer for layer in list(valid)[-1:]], "scope": "observational"})
        if valid:
            layer = max(valid, key=int)
            ratios = []
            for name, variant in valid[layer]["variants"].items():
                if name != "base" and variant.get("ratio_to_base") is not None:
                    ratios.append(f"{references.get(name, {}).get('label', name)}: {variant['ratio_to_base']:.2f}× base separation")
            cards.append({"title": "How the final-layer separation relates to the hypothesis",
                          "text": f"At layer {layer}, " + "; ".join(ratios) + ". Values below 1 mean less separation along this particular base-fitted direction. This is consistent with a changed instruction representation; rotation into another direction remains possible. It is not a percentage of capability.",
                          "evidence_ids": ["separation:" + layer], "scope": "observational"})
        components = mechanisms.get("component_changes", [])
        if components:
            index, changed = min(enumerate(components), key=lambda item: item[1]["difference"])
            cards.append({"title": "A readout observation to investigate",
                          "text": f"Layer {changed['layer']} {changed['kind']} in {references.get(changed['variant'], {}).get('label', changed['variant'])} changes from {changed['base_mean_contribution']:+.2f} to {changed['adapted_mean_contribution']:+.2f} in direct target-versus-reference support. The value depends on upstream states and final normalization, so it does not establish a local weight defect.",
                          "evidence_ids": [f"component:{index}"], "scope": "observational"})
    packet = {"schema_version": 1, "job_id": job["id"], "plan_sha256": job["plan_sha256"],
              "description_sha256": description.get("bundle_sha256") if description else None,
              "facts": facts, "bounds": {"new_answer_generation": False, "functional_confirmation": "unverified",
              "full_format_confirmation": "unverified", "privacy_capability_retention": "unverified", "causal_localization": "unverified"}}
    return {"schema_version": 1, "takeaway": takeaway, "cards": cards, "contexts": contexts, "references": references,
            "hypothesis": definition.get("experiment", {}).get("hypothesis"), "glossary": GLOSSARY,
            "next_step": "Review the eligible candidate and approve a separate complete-answer confirmation stage. This page does not start it.",
            "evidence": packet, "evidence_sha256": digest(canonical(packet)),
            "method": "Deterministic reading of measured fields and declared criteria; no LLM was called to build these facts."}
