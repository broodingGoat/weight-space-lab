import assert from "node:assert/strict";
import {renderExecution, renderExecutions} from "../src/weight_space_lab/web/execution.mjs";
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
const container = new Element();
const calls = [];
const value = {run: {status: "prepared"}, counts: {logical_cases: 24, planned_answers: 96, oracle_applications: 192},
  warnings: ["A measured requirement is not broad compliance."], rows: [{case_id: "fixture", split: "selection_named",
    conditions: {"base-without_reminder": {privacy_pass: false, functional_pass: true, privacy_strict_pass: false,
      functional_strict_pass: false, status: "scored", raw_response: "<script>text only</script>"},
      "v1-without_reminder": {privacy_pass: null, functional_pass: null, status: "not_generated", raw_response: null}}}]};
let refreshed = 0;
renderExecution(container, value, async (operation, payload) => {
  calls.push([operation, payload]);
  return {counts: value.counts, budget: {max_generation_attempts: 100, max_gpu_minutes: 30}, plan_token: "frozen"};
}, async () => { refreshed++; });
assert.equal(calls.length, 0);
assert(text(container).includes("96 planned answers"));
assert(text(container).includes("192 oracle applications"));
assert(text(container).includes("Privacy FAIL · Function PASS"));
assert(text(container).includes("Unmeasured"));
assert(text(container).includes("<script>text only</script>"));
assert(!find(container, el => el.tagName === "script"));
await find(container, el => el.textContent === "Preview execution").events.click();
assert.deepEqual(calls, [["preview", {}]]);
assert(text(container).includes("100 attempts"));
await find(container, el => el.textContent === "Start prepared execution").events.click();
assert.deepEqual(calls[1], ["start", {plan_token: "frozen"}]);
assert.equal(refreshed, 1);
const candidateOnly = {...value, counts: {logical_cases:24, planned_answers:48, oracle_applications:96},
  rows: [{case_id:"fixture", split:"selection_named", conditions:{
    "v1-without_reminder": value.rows[0].conditions["v1-without_reminder"],
    "v1-with_reminder": value.rows[0].conditions["v1-without_reminder"],
  }}]};
renderExecution(container, candidateOnly, async () => {}, async () => {});
assert(text(container).includes("48 planned answers"));
assert(!text(container).includes("Base ·"));
let selected;
renderExecutions(container, [{id: "fixture", title: "An execution"}], id => { selected = id; });
container.children[0].events.click();
assert.equal(selected, "fixture");
renderExecutions(container, [
  {id: "stale", title: "stale-job", status: "stale", reason: "Scorer changed <script>literal text</script>"},
  {id: "healthy", title: "Healthy execution"},
], id => { selected = id; });
assert(text(container).includes("stale-job · stale"));
assert(text(container).includes("Scorer changed <script>literal text</script>"));
assert(!find(container, el => el.tagName === "script"));
assert(!find(container.children[0], el => el.tagName === "button"));
container.children[1].events.click();
assert.equal(selected, "healthy");
console.log("Paired execution view: controls, counts, independent scores and safe text passed");
