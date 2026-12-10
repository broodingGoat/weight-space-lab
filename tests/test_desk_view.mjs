import assert from "node:assert/strict";
import {pairedOutcome, matchingTraces, takeaway, count} from "../src/weight_space_lab/web/desk-model.mjs";
import {renderDesk, renderContextControls} from "../src/weight_space_lab/web/desk-views.mjs";

class Element {
  constructor(tag = "div") {
    this.tagName = tag;
    this.textContent = "";
    this.children = [];
    this.events = {};
    this.style = {setProperty() {}};
  }
  append(...children) {this.children.push(...children);}
  prepend(...children) {this.children.unshift(...children);}
  replaceChildren(...children) {this.children = children;}
  setAttribute(key, value) {this[key] = value;}
  addEventListener(name, action) {this.events[name] = action;}
}
const text = element => (element.textContent || "") + (element.children || []).map(text).join(" ");
const find = (element, predicate) => predicate(element) ? element : element.children?.map(child => find(child, predicate)).find(Boolean);
globalThis.document = {createElement: tag => new Element(tag), createTextNode: text => ({textContent: text})};
const candidates = ["parent", "scalar", "edit"].map((id, index) => ({id, label: id, category: "programmed_edit",
  parent_id: index ? "parent" : null, specification: {operator: "scale", layers: [4]}, update_energy_retained: .8,
  metrics: {tuning: {functional: 1, strict: 0}, check: {functional: 0, strict: 0}}}));
const project = {id: "fixture", title: "A project", goal: "Repair", candidates, scalar_baseline_id: "scalar", focus_candidate_id: "edit",
  best_candidate_id: "scalar", tasks: [{id: "task-a", declared_split: "tuning", evidence_status: "used_for_selection",
    prompt: {title: "A task", implementation_task: "Write code", constraints: []}}],
  splits: {tuning: {task_ids: ["task-a"]}, check: {task_ids: [], evidence_status: "reused_and_used_in_acceptance"}},
  source: {measurement_sha256: "hash"}, caveats: []};
const evidence = {task: project.tasks[0], observations: candidates.map(item => ({candidate_id: item.id, task_id: "task-a",
  raw_response: "<script>literal response</script>", functional_pass: true, strict_pass: false, format_pass: false,
  input_token_ids: [1, 2], saved_score: {test_sha256: "same-test", scorer_sha256: "same-scorer", extraction: "same-extractor"}, cases: []}))};
let patch;
const update = value => {patch = value;};
const state = {page: "Candidates", tab: "Responses", candidate: "edit", reference: "scalar", task: "task-a", split: "all",
  signal: "residual", measure: "relative_l2"};
const trace = {id: "capture", title: "A trace", task_id: "task-a", engine_version: "test", identities: {parent: {candidate_id: "parent"}, candidate: {candidate_id: "edit"}},
  capture_layers: [4], tokens: [{position: 1, token_id: 2, text: "\\n"}], input_token_count: 2, elapsed_seconds: 1.2, controls: {}, source_hashes: {},
  rows: ["attention", "mlp", "residual"].map(kind => ({kind, layer: 4, module_path: "model.layers.4." + kind,
    full_l2: [2], candidate_l2: [3], relative_l2: [.5], delta_l2: [1], cosine_similarity: [.9]}))};
const inspection = {traces: [trace], coverage_note: "Saved coverage only"};
const cache = new Map([["task-a", evidence]]);
const container = new Element();
assert.equal(count(candidates[0], project, "all", "strict"), 0);
assert.match(takeaway(project, state), /No strict-pass improvement/);
assert.equal(pairedOutcome(evidence, "scalar", "edit", "strict_pass").change, "Unchanged");
const different = structuredClone(evidence);
different.observations[2].saved_score.test_sha256 = "other";
assert.equal(pairedOutcome(different, "scalar", "edit", "strict_pass").change, "Not comparable");
different.observations[2].saved_score.test_sha256 = "same-test";
different.observations[2].input_token_ids = [3];
assert.equal(pairedOutcome(different, "scalar", "edit", "strict_pass").change, "Not comparable");
assert.equal(matchingTraces(inspection, state).length, 0);
renderDesk(container, project, inspection, state, cache, update, "/workbench");
assert.match(text(container), /PINNED SCALAR BASELINE/);
assert.match(text(container), /<script>literal response<\/script>/);
assert(!find(container, element => element.tagName === "script"));
renderDesk(container, project, inspection, {...state, page: "Activations"}, cache, update, "/workbench");
assert.match(text(container), /No saved activation capture for this exact candidate/);
find(container, item => item.textContent === "Inspect edit vs parent · task-a").events.click();
assert.deepEqual(patch, {candidate: "edit", reference: "parent", task: "task-a", split: "all", trace: "capture"});
const traced = {...state, reference: "parent", page: "Activations"};
renderDesk(container, project, inspection, traced, cache, update, "/workbench");
assert.match(text(container), /1 displayed positions out of 2 input tokens/);
assert.match(text(container), /not token probabilities/);
find(container, item => item.className === "activation-cell").events.click();
assert.deepEqual(patch, {layer: 4, position: 1});
renderDesk(container, project, inspection, {...traced, page: "Traces"}, cache, update, "/workbench");
assert.match(text(container), /Overall capture: 1.2 seconds/);
assert.match(text(container), /Compatibility checks/);
renderDesk(container, project, inspection, {...state, page: "Interventions"}, cache, update, "/workbench");
assert.match(text(container), /"operator": "scale"/);
assert.match(text(container), /same|applies across its task responses/);
renderContextControls(container, project, state, update);
assert.match(text(container), /Holdout is excluded/);

// Run the real entry module with a GET-only in-memory transport.
const ids = ["notice", "project-picker", "navigation", "project-title", "project-goal", "comparison-context", "content"];
const nodes = new Map(ids.map(id => [id, new Element()]));
document.getElementById = id => nodes.get(id);
document.querySelector = selector => ({content: selector.includes("lab-token") ? "test-token" : "/workbench"});
globalThis.location = {pathname: "/workbench/desk", search: ""};
globalThis.history = {replaceState(_a, _b, url) {this.url = url;}};
globalThis.fetch = async (url, options) => {
  assert.equal(options.headers["X-Lab-Token"], "test-token");
  assert.equal(options.method, undefined);
  const value = url.endsWith("/api/projects") ? {projects: [project]} : url.endsWith("/inspection") ? inspection
    : url.endsWith("/tasks/task-a") ? evidence : project;
  return {ok: true, json: async () => value};
};
await import("../src/weight_space_lab/web/desk.mjs");
await new Promise(resolve => setImmediate(resolve));
assert.match(text(nodes.get("content")), /literal response/);
assert.match(history.url, /candidate=edit/);
await nodes.get("navigation").children.find(item => item.textContent === "Activations").events.click();
await find(nodes.get("content"), item => item.textContent === "Inspect edit vs parent · task-a").events.click();
assert.match(text(nodes.get("content")), /1 displayed positions out of 2 input tokens/);
assert.match(history.url, /reference=parent/);
await nodes.get("navigation").children.find(item => item.textContent === "Tasks").events.click();
assert.match(text(nodes.get("content")), /PASS → PASS · Unchanged/);
console.log("Investigation desk checks passed: GET-only navigation, pair-specific captures, literal response text, metric identity checks, split labels, linked edits and URL state.");

// Reference rows with no affected layers must not produce empty edit drafts.
const {renderContext} = await import("../src/weight_space_lab/web/context.mjs");
const {node, detail, table, button} = await import("../src/weight_space_lab/web/views.mjs");
const controlProject = {...project, context: {sources: {control: {content: '{"rows":[{"layers":[]}]}', path: "control.json", kind: "json", sha256: "hash"}},
  candidates: {}, investigations: [{id: "control", title: "Reference replay", purpose: "Anchor", scope: "Tuning", conclusion: "No edit",
    caveats: [], source_ids: ["control"], tables: [{source_id: "control", pointer: "/rows", columns: [{label: "Layers", pointer: "/layers"}], rows: [[[]]], target: {layers: "/layers"}}]}]}};
container.replaceChildren();
renderContext({node, detail, table, button}, container, controlProject, () => {});
assert.match(text(container), /No edited layers · reference control/);
assert(!find(container, item => item.textContent === "Draft from target"));
