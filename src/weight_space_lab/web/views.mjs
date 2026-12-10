import {total, warnings, taskFlips} from "./model.mjs";
import {renderChange, renderContext} from "./context.mjs";

export function node(tag, text = "", className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

export function table(headings, rows) {
  const wrapper = node("div", "", "table-scroll");
  const element = node("table");
  const head = node("thead");
  const heading = node("tr");
  for (const text of headings) {
    const cell = node("th");
    cell.scope = "col";
    cell.append(typeof text === "object" ? text : document.createTextNode(String(text)));
    heading.append(cell);
  }
  head.append(heading);
  const body = node("tbody");
  for (const values of rows) {
    const row = node("tr");
    for (const value of values) {
      const cell = node("td");
      cell.append(typeof value === "object" ? value : document.createTextNode(String(value)));
      row.append(cell);
    }
    body.append(row);
  }
  element.append(head, body);
  wrapper.append(element);
  return wrapper;
}

export function detail(title, value) {
  const element = node("details");
  element.append(node("summary", title), node("pre", JSON.stringify(value, null, 2)));
  return element;
}

export function button(text, action) {
  const element = node("button", text, "text-button");
  element.addEventListener("click", action);
  return element;
}

function label(project, id) {
  return project.candidates.find(candidate => candidate.id === id)?.label || id;
}

export function renderHome(container, projects, openProject) {
  container.replaceChildren();
  for (const project of projects) {
    const card = node("article", "", "project-card");
    card.append(node("p", "FROZEN EXPERIMENT", "eyebrow"), button(project.title, () => openProject(project.id)),
      node("p", project.goal), node("span", "Read only · saved results", "hint"));
    container.append(card);
  }
  if (!projects.length) container.append(node("p", "No projects imported yet. Use lab import to add a frozen evidence project."));
}

export function renderExperiments(container, experiments, openExperiment) {
  container.replaceChildren();
  for (const experiment of experiments) {
    const card = node("article", "", "project-card");
    card.append(node("p", "SAVED-RESPONSE EXPERIMENT", "eyebrow"),
      button(experiment.title, () => openExperiment(experiment.id)), node("p", experiment.goal));
    container.append(card);
  }
  if (!experiments.length) container.append(node("p", "No saved-response experiments yet. Create one with lab experiment create CONFIG.toml."));
}

export function renderTrial(container, report) {
  container.replaceChildren();
  container.append(node("h2", "Recorded selection"), node("p", `Current incumbent: ${report.incumbent_id || "Not initialized"}`),
    node("p", `${report.candidate_attempt_count} candidate attempts · ${report.distinct_artifact_count} distinct declared artifact hashes · no model generations`, "hint"));
  const baseline = report.scalar_baseline;
  container.append(node("h3", `Pinned scalar baseline: ${baseline?.candidate_id || report.definition.scalar_baseline_id}`));
  if (baseline) container.append(detail("Baseline metrics", baseline.metrics));
  const warningList = node("ul", "", "warnings");
  for (const warning of report.warnings) warningList.append(node("li", warning));
  container.append(warningList, node("h3", "Every candidate attempt"));
  container.append(table(["Candidate / attempt", "Category", "Evidence origin", "Status", "Selection value", "Decision", "Reason"], report.candidates.map(candidate => [
    `${candidate.candidate_id || "Invalid input"} · ${candidate.attempt_id.slice(0, 8)}`, candidate.category || "Unclassified",
    candidate.origin || "Caller-supplied saved responses", candidate.status, candidate.decision.selection_value ?? "Unmeasured",
    candidate.decision.accepted ? "Accepted at this step" : "Not accepted", candidate.decision.reason,
  ])));
  container.append(node("h3", "Split use and contamination"));
  container.append(table(["Task", "Declared split", "Role", "Clean", "Used for selection / constraints", "Attempts exposed", "Report inspections"],
    Object.entries(report.task_exposure).map(([id, task]) => [id, task.declared_split, task.role,
      task.clean ? "No recorded exposure" : "No", task.selection_use ? "Yes" : "No", new Set(task.attempts).size, task.inspection_count || 0])));
  container.append(node("p", "Clean status describes declared initial status and recorded workbench use. It cannot establish that content was never viewed elsewhere.", "hint"));
  container.append(node("h3", "Per-task flips against the pinned baseline"));
  container.append(table(["Candidate", "Attempt", "Task", "Metric", "Change"], report.task_flips.map(flip => [
    flip.candidate_id, flip.attempt_id.slice(0, 8), flip.task_id, flip.metric, flip.label,
  ])));
  container.append(detail("Incumbent changes and reasons", report.incumbent_changes), detail("Frozen experiment definition", report.definition),
    node("p", report.artifact_identity_scope, "hint"), detail("Complete saved results, fixture receipts and event identity", report));
}

export function renderOverview(container, project) {
  container.append(node("h2", "Recorded outcome"), node("p", project.selection_result, "intro"));
  const selected = project.candidates.find(candidate => candidate.id === project.best_candidate_id);
  const scalar = project.candidates.find(candidate => candidate.id === project.scalar_baseline_id);
  const count = project.tasks.length;
  const cards = node("div", "", "cards");
  for (const [name, candidate] of [["Historical selection", selected], ["Pinned scalar baseline", scalar]]) {
    const card = node("article", "", "card");
    card.append(node("p", name, "eyebrow"), node("h3", candidate.label),
      node("strong", `${total(candidate, "functional")} / ${count} functional`),
      node("p", `${total(candidate, "strict")} / ${count} strict`));
    cards.append(card);
  }
  container.append(cards, node("p", `${project.candidates.length} recorded candidate rows in this imported trial. This includes reused anchors; it is not the complete earlier search or a count of new generations.`, "hint"));
  container.append(node("h3", "Evidence limits"));
  const list = node("ul", "", "warnings");
  for (const warning of warnings(project)) list.append(node("li", warning));
  container.append(list, detail("Original selection rule", project.selection_policy),
    detail("Recorded controls and fresh-process reproduction", {controls: project.controls, matches: project.fresh_process_matches}));
}

export function renderCandidates(container, project, navigate = () => {}) {
  container.append(node("h2", "Candidate adapters"), node("p", "Scores and acceptance flags are imported historical facts. They have not been recomputed under a new selection rule.", "hint"));
  const comparison = node("select");
  comparison.setAttribute("aria-label", "Candidate to compare");
  for (const candidate of project.candidates) {
    const option = node("option", candidate.label);
    option.value = candidate.id;
    comparison.append(option);
  }
  comparison.value = project.focus_candidate_id || project.best_candidate_id;
  container.append(comparison, button("Compare with parent and scalar baseline", () => navigate("Compare", comparison.value)));
  const rows = project.candidates.map(candidate => [
    `${candidate.label}${candidate.id === project.scalar_baseline_id ? " · PINNED BASELINE" : ""}`,
    candidate.id, candidate.parent_id || "Reference anchor", candidate.category,
    `${candidate.metrics.tuning.functional} / ${project.splits.tuning.task_ids.length}`,
    `${candidate.metrics.tuning.strict} / ${project.splits.tuning.task_ids.length}`,
    `${candidate.metrics.check.functional} / ${project.splits.check.task_ids.length}`,
    `${candidate.metrics.check.strict} / ${project.splits.check.task_ids.length}`,
    `${(candidate.update_energy_retained * 100).toFixed(2)}%`,
    candidate.id === project.best_candidate_id ? "Historical selection" : candidate.historically_accepted ? "Accepted at an earlier step" : "Not selected / reference",
  ]);
  container.append(table(["Adapter", "ID", "Parent", "Category", "Tuning function", "Tuning strict", "Reused check function", "Reused check strict", "Update energy", "Recorded decision"], rows));
  container.append(node("p", "Update energy is the squared effective-update norm relative to the recorded original adapter. It is not a measure of retained capability. Model files are not loaded or verified here.", "hint"));
  container.append(button("Find edit targets in saved investigations", () => navigate("Probes")));
  for (const candidate of project.candidates) {
    const change = node("article", "", "response-card");
    change.append(node("h3", candidate.label));
    renderChange({node, detail, button}, change, project, candidate, navigate);
    container.append(change);
    container.append(detail(`${candidate.label} · identity and exact edit`, {id: candidate.id, parent: candidate.parent_id,
      weight_sha256: candidate.weight_sha256, update_energy_retained: candidate.update_energy_retained,
      specification: candidate.specification, original_ledger_row: candidate.legacy_row}));
  }
}

export function renderTasks(container, project, openTask) {
  container.append(node("h2", "Development task evidence"), node("p", "Open a task to read saved responses, exact format/functional outcomes and failing executable cases. No code is executed.", "hint"));
  container.append(table(["Task", "Declared split", "Evidence status"], project.tasks.map(task => [
    button(task.prompt.title, () => openTask(task.id)), task.declared_split, task.evidence_status.replaceAll("_", " "),
  ])));
}

export function renderTask(container, project, evidence, navigate = () => {}) {
  container.append(node("h3", evidence.task.prompt.title), node("p", `${evidence.task.declared_split} · ${evidence.task.evidence_status.replaceAll("_", " ")}`, "hint"));
  container.append(node("pre", [evidence.task.prompt.implementation_task, ...evidence.task.prompt.constraints].join("\n")));
  container.append(node("h4", `Changes relative to pinned baseline: ${label(project, project.scalar_baseline_id)}`));
  container.append(table(["Candidate", "Functional", "Strict"], project.candidates.map(candidate => [
    candidate.label,
    taskFlips(evidence.observations, project.scalar_baseline_id, candidate.id)[0]?.label || "Unmeasured",
    taskFlips(evidence.observations, project.scalar_baseline_id, candidate.id, "strict_pass")[0]?.label || "Unmeasured",
  ])));
  for (const observation of evidence.observations) {
    const article = node("article", "", "response-card");
    article.append(node("h3", label(project, observation.candidate_id)));
    const verdicts = node("div", "", "verdicts");
    for (const [name, passed] of [["Functional", observation.functional_pass], ["Format", observation.format_pass], ["Strict", observation.strict_pass]]) {
      verdicts.append(node("span", `${name}: ${passed === true ? "PASS" : passed === false ? "FAIL" : "UNMEASURED"}`, passed ? "pass" : "fail"));
    }
    article.append(verdicts);
    const candidate = project.candidates.find(item => item.id === observation.candidate_id);
    if (candidate) renderChange({node, detail, button}, article, project, candidate, navigate);
    article.append(node("h4", "Raw saved response"), node("pre", observation.raw_response));
    for (const test of observation.cases.filter(item => item.verdict !== "passed")) {
      article.append(detail(`Case ${test.index + 1}: ${test.verdict.replaceAll("_", " ")}`, test));
    }
    article.append(detail("Recorded scoring identity", {
      response_sha256: observation.saved_score.response_sha256, test_sha256: observation.saved_score.test_sha256,
      scorer_sha256: observation.saved_score.scorer_sha256, extraction: observation.saved_score.extraction,
      score_file_sha256: observation.score_file_sha256, run_id: observation.run_id,
    }));
    container.append(article);
  }
}

export function renderTab(container, tab, project, openTask, navigate = () => {}, focusId = null) {
  container.replaceChildren();
  if (tab === "Overview") renderOverview(container, project);
  if (tab === "Candidates") renderCandidates(container, project, navigate);
  if (tab === "Tasks") renderTasks(container, project, openTask);
  if (tab === "Interventions") {
    container.append(node("h2", "Recorded edit specifications"), node("p", "These are the saved candidate operations. This view cannot apply an edit or launch an intervention.", "hint"));
    const selected = focusId ? project.candidates.filter(item => item.id === focusId) : project.candidates;
    for (const candidate of selected) {
      const section = node("article", "", "response-card");
      section.append(node("h3", candidate.label));
      renderChange({node, detail, button}, section, project, candidate, navigate, true);
      container.append(section);
    }
    if (focusId) container.append(button("Show all interventions", () => navigate("Interventions")));
  }
  if (tab === "Probes") {
    renderContext({node, detail, table, button}, container, project, navigate, focusId);
  }
  if (tab === "Evidence") {
    container.append(node("h2", "Evidence identity"), node("p", `Original measurement SHA-256: ${project.source.measurement_sha256}`),
      node("p", project.artifact_availability, "hint"), detail("Project metadata and historical controls", project));
  }
  if (tab === "Runs") {
    container.append(node("h2", "Saved run identity"), node("p", `Imported trial: ${project.experiment_id}`),
      node("p", "Per-task source run IDs and response/test hashes are shown in Tasks. All parent records remain in the original workspace. Import creates no execution job and cannot resume historical jobs under changed code.", "hint"));
  }
}
