import {pages, selectedTasks} from "./desk-model.mjs";
import {renderDesk, renderContextControls} from "./desk-views.mjs";

const element = id => document.getElementById(id);
const base = document.querySelector('meta[name="lab-base"]').content;
const token = document.querySelector('meta[name="lab-token"]').content;
let project, inspection;
let revision = 0;
const cache = new Map();
let state = {page: "Candidates", tab: "Responses", split: "all", signal: "residual", measure: "relative_l2"};
const validTab = ["Responses", "Activations", "Execution", "Edit"];

async function read(path) {
  const response = await fetch(base + path, {headers: {"X-Lab-Token": token}});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `HTTP ${response.status}`);
  return value;
}

async function guard(action) {
  try {
    element("notice").hidden = true;
    await action();
  } catch (error) {
    element("notice").textContent = error.message;
    element("notice").hidden = false;
  }
}

function remember() {
  const query = new URLSearchParams();
  for (const key of ["page", "candidate", "reference", "task", "split", "tab", "signal", "measure"]) query.set(key, state[key]);
  query.set("project", project.id);
  history.replaceState(null, "", location.pathname + "?" + query);
}

async function update(patch = {}) {
  Object.assign(state, patch);
  const tasks = selectedTasks(project, state.split);
  if (!tasks.some(task => task.id === state.task)) state.task = tasks[0]?.id;
  const ticket = ++revision;
  const projectId = project.id;
  remember();
  for (const button of element("navigation").children) button.setAttribute("aria-current", button.textContent === state.page ? "page" : "false");
  renderContextControls(element("comparison-context"), project, state, patch => guard(() => update(patch)));
  renderDesk(element("content"), project, inspection, state, cache, patch => guard(() => update(patch)), base);
  const needed = state.page === "Tasks" ? tasks : tasks.filter(task => task.id === state.task);
  await Promise.all(needed.map(async task => {
    if (cache.has(task.id)) return;
    const value = await read(`/api/projects/${encodeURIComponent(projectId)}/tasks/${encodeURIComponent(task.id)}`);
    if (ticket === revision && project.id === projectId) cache.set(task.id, value);
  }));
  if (ticket !== revision || project.id !== projectId) return;
  renderDesk(element("content"), project, inspection, state, cache, patch => guard(() => update(patch)), base);
}

async function openProject(id) {
  const ticket = ++revision;
  const path = `/api/projects/${encodeURIComponent(id)}`;
  const result = await Promise.all([read(path), read(path + "/inspection")]);
  if (ticket !== revision) return;
  [project, inspection] = result;
  cache.clear();
  const params = new URLSearchParams(location.search);
  const candidateIds = project.candidates.map(item => item.id);
  const same = params.get("project") === id;
  state = {page: "Candidates", tab: "Responses", split: "all", signal: "residual", measure: "relative_l2",
    candidate: project.focus_candidate_id || project.candidates[0].id, reference: project.scalar_baseline_id, task: project.tasks[0]?.id};
  if (same) {
    const values = Object.fromEntries(params);
    for (const key of ["candidate", "reference"]) if (candidateIds.includes(values[key])) state[key] = values[key];
    if (pages.includes(values.page)) state.page = values.page;
    if (validTab.includes(values.tab)) state.tab = values.tab;
    if (["all", ...Object.keys(project.splits)].includes(values.split)) state.split = values.split;
    if (project.tasks.some(task => task.id === values.task)) state.task = values.task;
    if (["attention", "mlp", "residual"].includes(values.signal)) state.signal = values.signal;
    if (["relative_l2", "delta_l2", "full_l2", "candidate_l2", "cosine_similarity"].includes(values.measure)) state.measure = values.measure;
  }
  element("project-picker").value = id;
  element("project-title").textContent = project.title;
  element("project-goal").textContent = project.goal;
  element("navigation").replaceChildren();
  for (const page of pages) {
    const button = document.createElement("button");
    button.textContent = page;
    button.type = "button";
    button.addEventListener("click", () => guard(() => update({page})));
    element("navigation").append(button);
  }
  await update();
}

element("project-picker").addEventListener("change", event => guard(() => openProject(event.target.value)));
guard(async () => {
  const result = await read("/api/projects");
  for (const project of result.projects) {
    const option = document.createElement("option");
    option.value = project.id;
    option.textContent = project.title;
    element("project-picker").append(option);
  }
  if (!result.projects.length) {
    element("project-title").textContent = "No frozen projects imported";
    element("content").textContent = "Import a project through lab import before opening its investigation desk.";
    return;
  }
  const requested = new URLSearchParams(location.search).get("project");
  await openProject(result.projects.find(project => project.id === requested)?.id || result.projects[0].id);
});
