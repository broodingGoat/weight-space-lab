import {renderExecutions, renderExecution} from "./execution.mjs";
import {tabs} from "./model.mjs";
import {node, renderHome, renderTab, renderTask, renderExperiments, renderTrial} from "./views.mjs";
import {renderDraft, renderComparison, renderSavedDraft} from "./actions.mjs";
import {renderProbeJobs, renderProbeJob} from "./probe-jobs.mjs";

const getNode = id => document.getElementById(id);
const token = document.querySelector('meta[name="lab-token"]').content;
const base = document.querySelector('meta[name="lab-base"]').content;
let project = null;
let revision = 0;
let taskEvidence = null;

function navigate(tab, focusId = null) {
  return guarded(() => selectTab(tab, focusId, true));
}

async function read(path) {
  const response = await fetch(base + path, {headers: {"X-Lab-Token": token}});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `HTTP ${response.status}`);
  return value;
}

async function write(path, body) {
  const response = await fetch(base + path, {method: "POST", headers: {
    "X-Lab-Token": token, "Content-Type": "application/json",
  }, body: JSON.stringify(body)});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `HTTP ${response.status}`);
  return value;
}

async function guarded(action) {
  try {
    getNode("notice").hidden = true;
    await action();
  } catch (error) {
    getNode("notice").textContent = error.message;
    getNode("notice").hidden = false;
  }
}

async function openTask(taskId) {
  const ticket = ++revision;
  const projectId = project.id;
  const evidence = await read(`/api/projects/${encodeURIComponent(projectId)}/tasks/${encodeURIComponent(taskId)}`);
  if (ticket !== revision || project.id !== projectId) return;
  taskEvidence = evidence;
  await selectTab("Tasks", null, true);
}

async function selectTab(tab, focusId = null, linked = false) {
  const ticket = ++revision;
  const projectId = project.id;
  const active = () => ticket === revision && project.id === projectId;
  if (!linked) taskEvidence = null;
  const activeTab = tab === "Draft" || tab === "SavedDraft" ? "Interventions" : tab === "Compare" ? "Candidates" : tab;
  for (const button of getNode("tabs").children) {
    button.setAttribute("aria-current", button.textContent === activeTab ? "page" : "false");
  }
  const container = getNode("tab-content");
  renderTab(container, tab, project, id => guarded(() => openTask(id)), navigate, focusId);
  if (tab === "Draft") renderDraft(container, project, focusId,
    (operation, payload) => write(`/api/projects/${encodeURIComponent(projectId)}/drafts/${operation}`, payload), active);
  if (tab === "Compare" || tab === "SavedDraft") {
    container.append(node("p", "Loading saved records…", "hint"));
    const path = tab === "Compare" ? `/api/projects/${encodeURIComponent(projectId)}/comparisons/${encodeURIComponent(focusId)}`
      : `/api/drafts/${encodeURIComponent(focusId)}`;
    const value = await read(path);
    if (!active()) return;
    if (tab === "Compare") renderComparison(container, value, id => guarded(() => openTask(id)), navigate);
    else {
      container.replaceChildren();
      renderSavedDraft(container, value);
    }
  }
  if (tab === "Tasks" && taskEvidence) renderTask(container, project, taskEvidence, navigate);
  if (tab !== "Tasks" && taskEvidence) {
    const back = node("button", `Back to task: ${taskEvidence.task.prompt.title}`, "text-button");
    back.addEventListener("click", () => navigate("Tasks"));
    container.append(back);
  }
  if (tab === "Interventions") {
    const drafts = node("section");
    drafts.append(node("h2", "Separate intervention drafts"), node("p", "Loading saved drafts…", "hint"));
    container.append(drafts);
    const result = await read(`/api/projects/${encodeURIComponent(projectId)}/drafts`);
    if (!active()) return;
    drafts.replaceChildren(node("h2", "Separate intervention drafts"));
    for (const draft of result.drafts) {
      const button = node("button", `${draft.title} · unexecuted`, "text-button");
      button.addEventListener("click", () => navigate("SavedDraft", draft.id));
      drafts.append(button);
    }
    if (!result.drafts.length) drafts.append(node("p", "No saved drafts. Open Probes, choose a recorded target and select Draft from target.", "hint"));
  }
}

async function openProject(projectId) {
  const ticket = ++revision;
  const selected = await read(`/api/projects/${encodeURIComponent(projectId)}`);
  if (ticket !== revision) return;
  project = selected;
  taskEvidence = null;
  getNode("project-home").hidden = true;
  getNode("project-view").hidden = false;
  getNode("view-kind").textContent = "IMPORTED PROJECT · READ ONLY";
  getNode("project-title").textContent = project.title;
  getNode("project-goal").textContent = project.goal;
  getNode("read-only-note").textContent = "Frozen evidence stays read-only. Intervention drafts are saved separately. Execution and resume are disabled here; reviewing or drafting does not load a model or rerun tests.";
  getNode("tabs").hidden = false;
  getNode("tabs").replaceChildren();
  for (const tab of tabs) {
    const button = node("button", tab);
    button.addEventListener("click", () => guarded(() => selectTab(tab)));
    getNode("tabs").append(button);
  }
  await selectTab("Overview");
}

async function openExperiment(experimentId) {
  const ticket = ++revision;
  const report = await read(`/api/experiments/${encodeURIComponent(experimentId)}`);
  if (ticket !== revision) return;
  getNode("project-home").hidden = true;
  getNode("project-view").hidden = false;
  getNode("view-kind").textContent = "SAVED-RESPONSE EXPERIMENT";
  getNode("project-title").textContent = report.definition.title;
  getNode("project-goal").textContent = report.definition.goal;
  getNode("read-only-note").textContent = "Saved-response report. Viewing outcomes logs evidence exposure; it starts no model or scoring job. Scoring is explicitly invoked through the CLI.";
  getNode("tabs").hidden = true;
  renderTrial(getNode("tab-content"), report);
}

async function openExecution(jobId) {
  const ticket = ++revision;
  const value = await read(`/api/execution/${encodeURIComponent(jobId)}`);
  if (ticket !== revision) return;
  getNode("project-home").hidden = true;
  getNode("project-view").hidden = false;
  getNode("view-kind").textContent = "PAIRED-CONTEXT EXECUTION";
  getNode("project-title").textContent = value.title;
  getNode("project-goal").textContent = "Compare model and reminder conditions on the same tasks.";
  getNode("read-only-note").textContent = "Reading results starts no inference. Preview and an explicit Start or Resume use the shared GPU runner.";
  getNode("tabs").hidden = true;
  renderExecution(getNode("tab-content"), value,
    (operation, payload) => write(`/api/execution/${encodeURIComponent(jobId)}/${operation}`, payload),
    () => guarded(() => openExecution(jobId)), () => ticket === revision);
}

async function openProbeJob(jobId) {
  const ticket = ++revision;
  const job = await read(`/api/probe-jobs/${encodeURIComponent(jobId)}`);
  if (ticket !== revision) return;
  getNode("project-home").hidden = true;
  getNode("project-view").hidden = false;
  getNode("view-kind").textContent = "TEACHER-FORCED PROBE";
  getNode("project-title").textContent = job.description?.definition.experiment.title || job.title;
  getNode("project-goal").textContent = job.description?.definition.experiment.goal || job.configuration.goal || job.title;
  getNode("read-only-note").textContent = "Read-only job evidence. Refreshing never restarts a job. The source experiment remains frozen.";
  getNode("tabs").hidden = true;
  renderProbeJob(getNode("tab-content"), job, () => guarded(() => openProbeJob(jobId)),
    (operation, payload) => write(`/api/probe-jobs/${encodeURIComponent(jobId)}/interpretation/${operation}`, payload),
    () => ticket === revision);
}

getNode("home").addEventListener("click", () => {
  revision++;
  getNode("project-home").hidden = false;
  getNode("project-view").hidden = true;
});

guarded(async () => {
  const result = await read("/api/projects");
  renderHome(getNode("project-list"), result.projects, id => guarded(() => openProject(id)));
  const saved = await read("/api/experiments");
  renderExperiments(getNode("experiment-list"), saved.experiments, id => guarded(() => openExperiment(id)));
  const executions = await read("/api/execution");
  renderExecutions(getNode("execution-list"), executions.jobs, id => guarded(() => openExecution(id)));
  const probes = await read("/api/probe-jobs");
  renderProbeJobs(getNode("probe-job-list"), probes.jobs, id => guarded(() => openProbeJob(id)));
  const params = new URLSearchParams(globalThis.location?.search || "");
  if (params.get("execution")) await openExecution(params.get("execution"));
  const requested = result.projects.find(item => item.id === params.get("project"));
  if (requested) {
    await openProject(requested.id);
    if (globalThis.location?.hash === "#draft") {
      const investigation = project.context?.investigations.find(item => item.id === params.get("investigation"));
      const tableIndex = Number(params.get("table"));
      const rowIndex = Number(params.get("row"));
      const table = investigation?.tables[tableIndex];
      if (Number.isInteger(tableIndex) && Number.isInteger(rowIndex) && rowIndex >= 0 && table?.target && rowIndex < table.rows.length) {
        await selectTab("Draft", {investigation_id: investigation.id, table_index: tableIndex, row_index: rowIndex}, true);
      }
    }
  }
});
