// Presentation calculations use recorded booleans; missing evidence is not FAIL.
export const pages = ["Overview", "Candidates", "Tasks", "Traces", "Activations", "Interventions", "Find targets", "Evidence"];
export const signals = {attention: "Attention module output", mlp: "MLP module output", residual: "Residual stream · block output"};
export const measures = {
  relative_l2: {label: "Relative activation difference", definition: "L2(candidate − reference) / max(L2(reference), 1e−12). Dimensionless; not a probability or a fault score."},
  delta_l2: {label: "Absolute activation difference", definition: "L2(candidate − reference) across hidden dimensions at this captured token position."},
  full_l2: {label: "Reference activation magnitude", definition: "L2 norm of the reference activation across hidden dimensions."},
  candidate_l2: {label: "Candidate activation magnitude", definition: "L2 norm of the candidate activation across hidden dimensions."},
  cosine_similarity: {label: "Cosine similarity", definition: "Directional similarity of the two activation vectors. Values near 1 mean similar direction, not identical magnitude."},
};

export function selectedTasks(project, split) {
  return project.tasks.filter(task => split === "all" || task.declared_split === split);
}

export function count(candidate, project, split, metric) {
  const splits = split === "all" ? Object.keys(project.splits) : [split];
  const values = splits.map(key => candidate.metrics?.[key]?.[metric]);
  return values.every(Number.isFinite) ? values.reduce((sum, value) => sum + value, 0) : null;
}

export function matchingTraces(inspection, state) {
  return inspection.traces.filter(trace => trace.task_id === state.task &&
    trace.identities.candidate.candidate_id === state.candidate && trace.identities.parent.candidate_id === state.reference);
}

export function verdict(value) {
  return value === true ? "PASS" : value === false ? "FAIL" : "UNMEASURED";
}

export function pairedOutcome(evidence, referenceId, candidateId, key) {
  const reference = evidence?.observations.find(row => row.candidate_id === referenceId);
  const candidate = evidence?.observations.find(row => row.candidate_id === candidateId);
  const before = reference?.[key], after = candidate?.[key];
  const comparable = reference && candidate && JSON.stringify(reference.input_token_ids) === JSON.stringify(candidate.input_token_ids) &&
    ["test_sha256", "scorer_sha256", "extraction"].every(field =>
    reference.saved_score?.[field] != null && JSON.stringify(reference.saved_score[field]) === JSON.stringify(candidate.saved_score?.[field]));
  const change = !comparable ? "Not comparable" : typeof before !== "boolean" || typeof after !== "boolean" ? "Unmeasured"
    : before === after ? "Unchanged" : after ? "Improved" : "Regressed";
  return {before, after, change};
}

export function captureCells(trace, kind, measure) {
  return trace.rows.filter(row => row.kind === kind).sort((a, b) => a.layer - b.layer).map(row => ({
    layer: row.layer, module: row.module_path, values: row[measure], row,
  }));
}

export function takeaway(project, state) {
  const candidate = project.candidates.find(item => item.id === state.candidate);
  const reference = project.candidates.find(item => item.id === state.reference);
  const size = selectedTasks(project, state.split).length;
  const functional = count(candidate, project, state.split, "functional");
  const referenceFunctional = count(reference, project, state.split, "functional");
  const strict = count(candidate, project, state.split, "strict");
  const referenceStrict = count(reference, project, state.split, "strict");
  const functionalComparison = functional === null || referenceFunctional === null ? "Functional comparison is unmeasured. "
    : `Functional change versus reference: ${functional - referenceFunctional > 0 ? "+" : ""}${functional - referenceFunctional} passes. `;
  return `${candidate.label}: ${functional ?? "unmeasured"}/${size} functional; ${strict ?? "unmeasured"}/${size} strict. ` + functionalComparison +
    (strict === null || referenceStrict === null ? "Strict comparison is unmeasured."
      : strict > referenceStrict ? "More strict passes than the selected reference on this saved split."
      : strict < referenceStrict ? "Fewer strict passes than the selected reference on this saved split."
      : "No strict-pass improvement over the selected reference on this saved split.");
}
