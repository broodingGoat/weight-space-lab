import assert from "node:assert/strict";
import {renderProbeJob, renderProbeJobs} from "../src/weight_space_lab/web/probe-jobs.mjs";
class Element {
  constructor(tag) { this.tagName = tag; this.textContent = ""; this.children = []; this.events = {}; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, action) { this.events[name] = action; }
}
globalThis.document = {createElement: tag => new Element(tag), createTextNode: text => ({textContent: text})};
const text = element => element.textContent + (element.children || []).map(text).join(" ");
const find = (element, value) => element.textContent === value ? element : element.children?.map(child => find(child, value)).find(Boolean);
const container = new Element("div");
let selected;
renderProbeJobs(container, [{id: "fixture", title: "New probe", status: "running"}], id => { selected = id; });
find(container, "New probe").events.click();
assert.equal(selected, "fixture");
let refreshed = false;
renderProbeJob(container, {status: "running", task_count: 2, progress: {stage: "Loss evaluation"}, state_scope: "Saved runner state",
  configuration: {}, preservation_split: {clean_holdout: false}, plan_sha256: "pinned", result: null, mechanisms: null,
  screen: [{id: "global-zero", summary: {C1: {mean_margin: 4, min_margin: 3, fence_argmaxes: 2}, C2: {max_margin: -4}, C3: {max_margin: 0}},
    instruction_eligible: false, retained_loss_advantage: null, fraction_of_adapter_retained: 0, eligible: false}],
}, () => { refreshed = true; });
assert(text(container).includes("2 / 2"));
assert(text(container).includes("Unmeasured / undefined"));
assert(text(container).includes("not strict or functional test passes"));
find(container, "Refresh probe results").events.click();
assert(refreshed);
renderProbeJob(container, {status: "running", task_count: 2, state_scope: "Saved state", configuration: {}, preservation_split: {},
  plan_sha256: "pinned", screen: [], result: null, mechanisms: {
    instruction_separation: {"0": {valid_direction: true, variants: {base: {mean_separation: 2}, final: {ratio_to_base: .5}, incumbent: {ratio_to_base: -.25}}}},
    component_changes: [{variant: "final", layer: 0, kind: "mlp", base_mean_contribution: 2,
      adapted_mean_contribution: -3, difference: -5, description: "added suppression"}],
  }}, () => {});
assert(text(container).includes("0.500"));
assert(text(container).includes("-0.250"));
assert(text(container).includes("added suppression"));
assert(text(container).includes("not probabilities or causal fault scores"));
console.log("Probe job DOM checks passed: current progress, configurable task counts, undefined retention, explicit proxy labels and refresh without execution.");
