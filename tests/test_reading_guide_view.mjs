import assert from "node:assert/strict";
import {renderProbeJob} from "../src/weight_space_lab/web/probe-jobs.mjs";

class Element {
  constructor(tag) { this.tagName = tag; this.textContent = ""; this.children = []; this.events = {}; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, action) { this.events[name] = action; }
  setAttribute(name, value) { this[name] = value; }
}
globalThis.document = {createElement: tag => new Element(tag), createTextNode: text => ({textContent: text})};
const text = element => element.textContent + (element.children || []).map(text).join(" ");
const find = (element, predicate) => predicate(element) ? element : element.children?.map(child => find(child, predicate)).find(Boolean);
const contexts = Object.fromEntries(["C1", "C2", "C3"].map(id => [id, {label: `Custom ${id} label`, description: `Description for ${id}`,
  expected: `Expectation for ${id}`, threshold_note: `Threshold for ${id}`} ]));
const claim = {text: "<script>Commentary stays literal</script>", evidence_ids: ["screen:edit"]};
const definitions = Object.fromEntries(["mean_margin", "min_margin", "fence_argmaxes", "retained_loss_advantage"].map(id => [id,
  {label: id === "mean_margin" ? "Mean margin" : id, definition: `Definition for ${id}`, reading: `How to read ${id}`}]));
const job = {title: "Job", status: "complete", task_count: 2, plan_sha256: "plan", state_scope: "Read only", configuration: {goal: "Goal from TOML", target_token: "```", reference_token: "def"},
  preservation_split: {}, screen: [{id: "edit", summary: {C1: {mean_margin: 9, min_margin: 8, max_margin: 10, fence_argmaxes: 2},
    C2: {max_margin: -4}, C3: {max_margin: -5}}, retained_loss_advantage: .839, fraction_of_adapter_retained: .352,
    instruction_eligible: true, eligible: true}],
  description: {project: {title: "Parent project", goal: "Parent goal"}, descriptor_name: "experiment.toml", project_descriptor_name: "project.toml",
    descriptor_toml: "TOML text", descriptor_sha256: "toml-hash", project_descriptor_sha256: "parent-hash", definition: {experiment: {
      goal: "Goal from TOML", question: "Question from TOML", hypothesis: "Hypothesis from TOML"}}},
  explanation: {takeaway: "A candidate qualifies; full answers remain unverified.", next_step: "Confirmation needs approval", glossary: definitions,
    references: {base: {label: "Reference from project TOML", description: "Original reference description"}}, contexts,
    cards: [{title: "Measured finding", text: "Finding grounded in the measurements", evidence_ids: ["screen:edit"]}]},
  result: {anchors: {base: {C1: {mean_margin: 9, min_margin: 8, fence_argmaxes: 2}}}, preservation_anchors: {},
    preservation_denominator: .1, preservation_ratio_valid: true, declared_phase_B_candidates: ["edit"]},
  interpretation: {available: true, model: "local-model", attempts_used: 1, max_calls_per_job: 3, reason: "Ready", latest: {
    model: "local-model", stale: false, review_warnings: ["A proxy overclaim requires review"],
    commentary: {takeaway: claim, findings: [claim], limitations: ["Unverified"], next_step: claim}}}, mechanisms: null};
const container = new Element("div");
const calls = [];
const api = async (operation, value) => {
  calls.push({operation, value});
  if (operation === "preview") return {model: "local-model", endpoint: "http://localhost", input_bytes: 200,
    isolation: "Only two fresh messages", limitations: "Not bias-free", plan_token: "reviewed-token"};
  return {model: "local-model", stale: false, commentary: {takeaway: claim, findings: [claim], limitations: ["Unverified"], next_step: claim}};
};
renderProbeJob(container, job, () => {}, api);
const content = text(container);
assert(content.indexOf("A candidate qualifies") < content.indexOf("Anchor margins"));
assert(content.indexOf("Goal from TOML") < content.indexOf("Anchor margins"));
assert(content.indexOf("Custom C1 label") < content.indexOf("Anchor margins"));
assert(content.includes("Reference from project TOML"));
assert(content.includes("Hypothesis from TOML"));
assert(content.includes("mean margin") || content.includes("Mean margin"));
assert(content.includes("83.90%"));
assert(content.includes("35.20%"));
assert(content.includes("AI wording flagged for review"));
assert(!find(container, element => element.tagName === "script"));
const tip = find(container, element => element.tagName === "button" && element.textContent === "Mean margin ⓘ");
assert(tip.title.includes("Definition for mean_margin"));
assert.equal(tip["aria-expanded"], "false");
tip.events.click();
assert.equal(tip["aria-expanded"], "true");
const run = find(container, element => element.textContent === "Generate independent commentary");
assert.equal(run.disabled, true);
await find(container, element => element.textContent === "Preview independent interpretation request").events.click();
assert.equal(run.disabled, false);
assert.deepEqual(calls[0], {operation: "preview", value: {}});
await run.events.click();
assert.deepEqual(calls[1], {operation: "run", value: {plan_token: "reviewed-token"}});
assert(text(container).includes("Commentary saved separately"));
assert(!find(container, element => element.tagName === "script"));
console.log("Reading-guide DOM checks passed: takeaway-first order, TOML metadata, context/ref explanations, percentages, accessible definitions, flagged prose and explicit preview/run isolation.");
