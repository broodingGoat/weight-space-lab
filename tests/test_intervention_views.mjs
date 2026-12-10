import assert from "node:assert/strict";
import {renderDraft, renderComparison} from "../src/weight_space_lab/web/actions.mjs";

class Element {
  constructor(tag = "div") { this.tagName = tag; this.textContent = ""; this.children = []; this.events = {}; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, action) { this.events[name] = action; }
  setAttribute(name, value) { this[name] = value; }
}
globalThis.document = {createElement: tag => new Element(tag), createTextNode: text => ({textContent: text})};
const text = element => element.textContent + (element.children || []).map(text).join(" ");
const find = (element, predicate) => predicate(element) ? element : element.children?.map(child => find(child, predicate)).find(Boolean);
const project = {candidates: [{id: "parent", label: "Starting adapter", weight_sha256: "recorded"}], context: {
  sources: {screen: {path: "saved.json", sha256: "saved-hash", content: JSON.stringify({rows: [{layer: 4, scope: "mlp", projections: null}]})}},
  investigations: [{id: "screen", title: "Saved screen", tables: [{source_id: "screen", pointer: "/rows",
    target: {layers: "/layer", scope: "/scope", projections: "/projections"}}]}],
}};
const reference = {investigation_id: "screen", table_index: 0, row_index: 0};
const container = new Element();
const calls = [];
let pending;
const api = async (operation, value) => {
  calls.push({operation, value});
  if (operation === "preview") {
    if (pending) return new Promise(resolve => { pending.resolve = resolve; });
    return {plan_token: "token", plan: {title: value.title, parent: {label: "Starting adapter"}, planned_module_count: 3,
      write_scope: "B only", warnings: ["No tensors loaded"], evaluation_plan: {holdout_access: false},
      edit_specification: {id: "candidate-example", layers: value.layers, projections: value.projections, multiplier: value.multiplier}}};
  }
  return {id: "draft-saved", plan: {title: value.request.title, edit_specification: {id: "candidate-example"}}};
};
renderDraft(container, project, reference, api);
const form = find(container, item => item.tagName === "form");
const input = name => find(form, item => item.name === name);
const save = find(form, item => item.textContent === "Save separate draft");
assert.equal(input("layers").value, "4");
assert.equal(input("projections").value, "gate_proj, up_proj, down_proj");
assert.equal(input("parent").value, "");
assert.equal(save.disabled, true);
input("parent").value = "parent";
input("rationale").value = "Try attenuation after the saved probe.";
await form.events.submit({preventDefault() {}});
assert.equal(save.disabled, false);
assert(text(container).includes("tensor availability unverified"));
assert.deepEqual(calls[0].value.target, reference);
input("multiplier").value = "0.25";
form.events.input();
assert.equal(save.disabled, true);
await save.events.click();
assert(!calls.some(call => call.operation === "save"));

// An older preview arriving after a configuration change cannot re-enable save.
pending = {};
const delayed = form.events.submit({preventDefault() {}});
await new Promise(resolve => setImmediate(resolve));
input("layers").value = "5";
form.events.input();
pending.resolve({plan_token: "stale", plan: {}});
await delayed;
assert.equal(save.disabled, true);
pending = null;
await form.events.submit({preventDefault() {}});
await save.events.click();
assert.equal(calls.at(-1).operation, "save");
assert.equal(calls.at(-1).value.plan_token, "token");
assert.deepEqual(calls.at(-1).value.request.layers, [5]);
assert(text(container).includes("Separate draft saved"));
assert(text(container).includes("Download edit specification"));

// A programmatic field change without an input event still invalidates save.
await form.events.submit({preventDefault() {}});
const before = calls.filter(call => call.operation === "save").length;
input("multiplier").value = "0.1";
await save.events.click();
assert.equal(calls.filter(call => call.operation === "save").length, before);
assert.equal(save.disabled, true);

const metric = (before, after, change) => ({before, after, change});
const regression = {task_id: "task-a", title: "Whitespace task", declared_split: "check", evidence_status: "reused",
  metrics: {functional: metric(true, false, "regression"), format: metric(false, false, "unchanged"), strict: metric(false, false, "unchanged")},
  before_response: "<script>before remains text</script>", after_response: "<script>after remains text</script>",
  before_cases: [], after_cases: [{index: 0, verdict: "wrong_result", expected: [], actual: null}]};
const unchanged = {...regression, task_id: "task-b", title: "Stable task", metrics: {
  functional: metric(true, true, "unchanged"), format: metric(false, false, "unchanged"), strict: metric(false, false, "unchanged")}};
const counts = {before: 1, after: 0, total: 1, measured_pairs: 1, delta: -1};
let task;
renderComparison(container, {candidate: {id: "edit", label: "Edited adapter"}, warnings: ["Check reused"], comparisons: [{
  role: "Parent", baseline: {id: "parent", label: "Starting adapter"}, gains: 0, regressions: 1,
  splits: {check: {functional: counts, strict: {...counts, before: null, delta: null, measured_pairs: 0}}}, tasks: [regression, unchanged],
}]}, id => { task = id; }, () => {});
assert(text(container).includes("1 tasks with regressions"));
assert(text(container).includes("PASS → FAIL · regression"));
assert(text(container).includes("Unmeasured"));
assert(!text(container).includes("Stable task"));
find(container, item => item.textContent === "Whitespace task").events.click();
assert(text(container).includes("<script>after remains text</script>"));
assert(text(container).includes("Failing case 1"));
assert(!find(container, item => item.tagName === "script"));
find(container, item => item.textContent === "Open full task evidence").events.click();
assert.equal(task, "task-a");
const filter = find(container, item => item.tagName === "select");
filter.value = "all";
filter.events.change();
assert(text(container).includes("Stable task"));
filter.value = "gain";
filter.events.change();
assert(text(container).includes("No tasks match this filter"));
console.log("Draft/comparison DOM checks passed: explicit parent, target scope, stale preview rejection, save invalidation, exported plan, regression filtering and literal response text. Transport was mocked.");
