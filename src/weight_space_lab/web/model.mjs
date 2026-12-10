export const tabs = ["Overview", "Candidates", "Tasks", "Interventions", "Probes", "Evidence", "Runs"];

export function total(candidate, metric) {
  return Object.values(candidate.metrics).reduce((value, split) => value + split[metric], 0);
}

export function warnings(project) {
  const result = [...project.caveats];
  if (project.splits.check.evidence_status.includes("reused")) {
    result.push("Check reused: these tasks are not clean independent evaluation.");
  }
  if (project.splits.check.evidence_status.includes("acceptance")) {
    result.push("Selected on check: check outcomes participated in the historical acceptance rule.");
  }
  const edited = project.candidates.filter(candidate => candidate.category === "programmed_edit");
  if (edited.length && edited.every(candidate => total(candidate, "strict") === 0)) {
    result.push("All-zero strict column among the imported programmed edits. Functional success does not imply strict success.");
  }
  return result;
}

export function taskFlips(observations, baselineId, candidateId, metric = "functional_pass") {
  const baseline = new Map(observations.filter(row => row.candidate_id === baselineId).map(row => [row.task_id, row]));
  return observations.filter(row => row.candidate_id === candidateId).map(row => {
    const before = baseline.get(row.task_id)?.[metric];
    const after = row[metric];
    return {task_id: row.task_id, before, after,
      label: typeof before !== "boolean" || typeof after !== "boolean" ? "Unmeasured" : `${before ? "PASS" : "FAIL"} → ${after ? "PASS" : "FAIL"}`};
  });
}
