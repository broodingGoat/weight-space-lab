import assert from "node:assert/strict";
import {total, warnings, taskFlips} from "../src/weight_space_lab/web/model.mjs";
import {renderHome, renderTab, renderTask, renderTrial} from "../src/weight_space_lab/web/views.mjs";

class Element {
  constructor(tag = "div") {
    this.tagName = tag;
    this.textContent = "";
    this.children = [];
    this.events = {};
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, action) { this.events[name] = action; }
  setAttribute(name, value) { this[name] = value; }
}
globalThis.document = {createElement: tag => new Element(tag), createTextNode: text => ({textContent: text})};
const text = element => element.textContent + (element.children || []).map(text).join(" ");
const find = (element, predicate) => predicate(element) ? element : element.children?.map(child => find(child, predicate)).find(Boolean);
const candidate = (id, functional, strict) => ({id, label: id, category: "programmed_edit",
  metrics: {tuning: {functional, strict}, check: {functional: 0, strict: 0}}, update_energy_retained: 0.8});
const project = {id: "fixture", title: "A project", goal: "A goal", candidates: [candidate("scalar", 1, 0), candidate("directional", 0, 0)],
  best_candidate_id: "scalar", scalar_baseline_id: "scalar", tasks: [{id: "task-a", prompt: {title: "A task", implementation_task: "Do a thing", constraints: []}, declared_split: "check", evidence_status: "reused"}],
  splits: {tuning: {task_ids: ["task-a"]}, check: {task_ids: ["task-b"], evidence_status: "reused_and_used_in_acceptance"}},
  caveats: [], source: {measurement_sha256: "saved-hash"}, controls: {}, fresh_process_matches: {}, selection_result: "Rejected", selection_policy: "Original rule"};
const observations = [{candidate_id: "scalar", task_id: "task-a", functional_pass: true, strict_pass: false},
  {candidate_id: "directional", task_id: "task-a", functional_pass: false, strict_pass: false}];
project.candidates[1].parent_id = "scalar";
project.candidates[1].specification = {operator: "reflect", layers: [4], projections: ["down_proj"]};
project.context = {sources: {screen: {path: "saved-screen.json", kind: "json", sha256: "screen-hash",
  content: JSON.stringify({rows: [{layer: 4, projection: "down_proj", gain: 0.125}]})}},
  candidates: {directional: {operator: "Reflect", summary: "A measured directional edit.", magnitude: "B tensors only.",
    outcome: "Rejected: functional regression.", motivation_ids: ["screen"], source_ids: ["screen"]}},
  investigations: [{id: "screen", title: "First-token candidate screen", purpose: "Find a target", scope: "Tuning only",
    conclusion: "Gain did not restore formatting.", caveats: ["A target is not a proven faulty module."], source_ids: ["screen"],
    tables: [{title: "Projection ranking", source_id: "screen", pointer: "/rows", columns: [{label: "Gain", pointer: "/gain"}],
      rows: [[0.125]], target: {layers: "/layer", projections: "/projection"}}]}]};
assert.equal(total(project.candidates[0], "functional"), 1);
assert.equal(taskFlips(observations, "scalar", "directional")[0].label, "PASS → FAIL");
assert.equal(taskFlips(observations.slice(1), "scalar", "directional")[0].label, "Unmeasured");
assert(warnings(project).some(value => value.startsWith("Check reused")));
assert(warnings(project).some(value => value.startsWith("Selected on check")));
assert(warnings(project).some(value => value.startsWith("All-zero")));
const container = new Element();
let selected;
renderHome(container, [project], id => { selected = id; });
container.children[0].children[1].events.click();
assert.equal(selected, "fixture");
renderTab(container, "Overview", project, () => {});
assert(text(container).includes("Pinned scalar baseline"));
assert(text(container).includes("not the complete earlier search"));
renderTab(container, "Candidates", project, () => {});
assert(text(container).includes("PINNED BASELINE"));
assert(text(container).includes("Historical selection"));
const evidence = {task: project.tasks[0], observations: observations.map(row => ({...row,
  raw_response: "<script>remains text</script>", format_pass: false, cases: [], saved_score: {extraction: {}}}))};
renderTask(container, project, evidence);
assert(text(container).includes("PASS → FAIL"));
assert(text(container).includes("<script>remains text</script>"));
assert(!container.children.some(child => child.tagName === "script"));
let destination;
const navigate = (...args) => { destination = args; };
container.replaceChildren();
renderTask(container, project, evidence, navigate);
assert(text(container).includes("What changed in this candidate"));
assert(text(container).includes("Parent: scalar"));
find(container, item => item.textContent === "View exact intervention: directional").events.click();
assert.deepEqual(destination, ["Interventions", "directional"]);
renderTab(container, "Interventions", project, () => {}, navigate, "directional");
assert(text(container).includes('"operator": "reflect"'));
assert(text(container).includes("Rejected: functional regression"));
find(container, item => item.textContent === "Motivating evidence: First-token candidate screen").events.click();
assert.deepEqual(destination, ["Probes", "screen"]);
renderTab(container, "Probes", project, () => {}, navigate);
find(container, item => item.textContent === "Inspect target").events.click();
assert(text(container).includes("Recorded target scope"));
assert(text(container).includes('"layers": [\n      4'));
assert(text(container).includes("not a proven faulty module"));
find(container, item => item.textContent === "View intervention: directional").events.click();
assert.deepEqual(destination, ["Interventions", "directional"]);
for (const tab of ["Tasks", "Interventions", "Probes", "Evidence", "Runs"]) {
  renderTab(container, tab, project, () => {});
  assert(container.children.length > 0);
}
console.log("Workbench DOM/model checks passed: pinned baseline, split warnings, task flips, read-only views and untrusted text.");

// Exercise the actual module entry point with an in-memory transport. No HTTP
// request is made; this checks routing and stale-response protection, not layout.
const ids = ["home", "notice", "project-home", "project-list", "experiment-list", "probe-job-list", "execution-list", "view-kind", "project-view", "project-title", "project-goal", "read-only-note", "tabs", "tab-content"];
const nodes = new Map(ids.map(id => [id, new Element()]));
nodes.get("project-view").hidden = true;
document.getElementById = id => nodes.get(id);
document.querySelector = selector => ({content: selector.includes("lab-token") ? "fixture-token" : "/workbench"});
let delayed;
let savedDraft = null;
const comparisonResult = {candidate: project.candidates[1], warnings: ["Check reused"], comparisons: [{
  role: "Parent", baseline: project.candidates[0], gains: 0, regressions: 1,
  splits: {check: {functional: {before: 1, after: 0, total: 1, measured_pairs: 1, delta: -1}}},
  tasks: [{task_id: "task-a", title: "A task", declared_split: "check", evidence_status: "reused",
    metrics: {functional: {before: true, after: false, change: "regression"},
      format: {before: false, after: false, change: "unchanged"}, strict: {before: false, after: false, change: "unchanged"}},
    before_response: "before code", after_response: "after code", before_cases: [], after_cases: []}],
}]};
globalThis.fetch = async (url, options) => {
  assert.equal(options.headers["X-Lab-Token"], "fixture-token");
  if (options.method === "POST") {
    assert.equal(options.headers["Content-Type"], "application/json");
    const body = JSON.parse(options.body);
    if (url.endsWith("/preview")) return {ok: true, json: async () => ({plan_token: "preview-token", plan: {
      title: body.title, parent: {label: "scalar"}, planned_module_count: 1, write_scope: "B only", warnings: [],
      edit_specification: {id: "candidate", layers: body.layers}, evaluation_plan: {holdout_access: false},
    }})};
    assert(url.endsWith("/save"));
    assert.equal(body.plan_token, "preview-token");
    savedDraft = {id: "draft-example", plan: {title: body.request.title, edit_specification: {id: "candidate"}}};
    return {ok: true, json: async () => savedDraft};
  }
  assert.equal(options.body, undefined);
  assert.equal(options.method, undefined);
  if (url.endsWith("/api/projects")) return {ok: true, json: async () => ({projects: [project]})};
  if (url.endsWith("/api/experiments")) return {ok: true, json: async () => ({experiments: []})};
  if (url.endsWith("/api/execution")) return {ok: true, json: async () => ({jobs: []})};
  if (url.endsWith("/api/probe-jobs")) return {ok: true, json: async () => ({jobs: []})};
  if (url.endsWith("/comparisons/directional")) return {ok: true, json: async () => comparisonResult};
  if (url.endsWith("/api/drafts/draft-example")) return {ok: true, json: async () => savedDraft};
  if (url.endsWith("/drafts")) return {ok: true, json: async () => ({drafts: savedDraft ? [{id: savedDraft.id, title: savedDraft.plan.title}] : []})};
  if (url.endsWith("/tasks/task-a")) return {ok: true, json: async () => evidence};
  if (delayed) return new Promise(resolve => { delayed.resolve = () => resolve({ok: true, json: async () => project}); });
  return {ok: true, json: async () => project};
};
await import("../src/weight_space_lab/web/app.mjs");
await new Promise(resolve => setImmediate(resolve));
const open = nodes.get("project-list").children[0].children[1];
await open.events.click();
assert.equal(nodes.get("project-title").textContent, project.title);
assert.equal(nodes.get("tabs").children.length, 7);
nodes.get("tabs").children.find(item => item.textContent === "Tasks").events.click();
await find(nodes.get("tab-content"), item => item.tagName === "button" && item.textContent === "A task").events.click();
assert(text(nodes.get("tab-content")).includes("<script>remains text</script>"));
find(nodes.get("tab-content"), item => item.textContent === "View exact intervention: directional").events.click();
assert(text(nodes.get("tab-content")).includes('"operator": "reflect"'));
find(nodes.get("tab-content"), item => item.textContent === "Motivating evidence: First-token candidate screen").events.click();
assert(text(nodes.get("tab-content")).includes("Candidate finding"));
find(nodes.get("tab-content"), item => item.textContent === "Back to task: A task").events.click();
assert(text(nodes.get("tab-content")).includes("<script>remains text</script>"));
await find(nodes.get("tab-content"), item => item.textContent === "Compare outcomes: directional").events.click();
assert(text(nodes.get("tab-content")).includes("Compare: directional"));
assert(text(nodes.get("tab-content")).includes("PASS → FAIL · regression"));
find(nodes.get("tab-content"), item => item.textContent === "A task").events.click();
assert(text(nodes.get("tab-content")).includes("before code"));
await nodes.get("tabs").children.find(item => item.textContent === "Probes").events.click();
await find(nodes.get("tab-content"), item => item.textContent === "Draft from target").events.click();
assert(text(nodes.get("tab-content")).includes("Draft a separate intervention"));
const draftForm = find(nodes.get("tab-content"), item => item.tagName === "form");
find(draftForm, item => item.name === "parent").value = "scalar";
find(draftForm, item => item.name === "rationale").value = "Try a smaller update.";
await draftForm.events.submit({preventDefault() {}});
await find(draftForm, item => item.textContent === "Save separate draft").events.click();
assert(text(nodes.get("tab-content")).includes("Separate draft saved"));
await nodes.get("tabs").children.find(item => item.textContent === "Interventions").events.click();
await find(nodes.get("tab-content"), item => item.textContent.endsWith("· unexecuted")).events.click();
assert(text(nodes.get("tab-content")).includes("Saved separate draft: draft-example"));
nodes.get("home").events.click();
delayed = {};
const pending = open.events.click();
await new Promise(resolve => setImmediate(resolve));
nodes.get("home").events.click();
delayed.resolve();
await pending;
assert.equal(nodes.get("project-view").hidden, true);
console.log("Workbench entry-point checks passed: project/task navigation and stale async response rejection; transport was mocked.");
renderTrial(container, {definition: {scalar_baseline_id: "baseline"}, incumbent_id: "better", candidate_attempt_count: 2,
  distinct_artifact_count: 2, scalar_baseline: null, warnings: ["Selected on check"],
  candidates: [{candidate_id: "better", attempt_id: "12345678", category: "programmed_edit", status: "scored",
    decision: {selection_value: 2, accepted: true, reason: "Selection improved"}}],
  task_exposure: {"task-a": {declared_split: "check", role: "check", clean: false, selection_use: true, attempts: ["one", "two"]}},
  task_flips: [{candidate_id: "better", attempt_id: "12345678", task_id: "task-a", metric: "functional_pass", label: "Unmeasured"}], incumbent_changes: []});
assert(text(container).includes("Pinned scalar baseline"));
assert(text(container).includes("Selected on check"));
assert(text(container).includes("Unmeasured"));
console.log("Saved-response report DOM checks passed: attempt counts, explicit decisions, split contamination and unmeasured metrics.");
