// All comparisons use saved outcomes. Draft preview and save never run a model.
import {node, table, detail, button} from "./views.mjs";

const projections = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

function at(value, pointer) {
  return pointer ? pointer.slice(1).split("/").reduce((item, key) => item[key.replaceAll("~1", "/").replaceAll("~0", "~")], value) : value;
}

function field(form, name, label, input) {
  input.id = `draft-${name}`;
  input.name = name;
  const wrapper = node("label", label, "draft-field");
  wrapper.htmlFor = input.id;
  wrapper.append(input);
  form.append(wrapper);
  return input;
}

function select(values) {
  const input = node("select");
  for (const [value, label] of values) {
    const option = node("option", label);
    option.value = value;
    input.append(option);
  }
  input.value = values[0][0];
  return input;
}

function download(value, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2) + "\n"], {type: "application/json"}));
  const link = node("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function renderSavedDraft(container, saved) {
  container.append(node("h2", saved.plan.title), node("p", `Saved separate draft: ${saved.id}`, "hint"),
    node("p", "Unexecuted. Saving this plan did not create an adapter, change weights or measure a result."),
    button("Download draft JSON", () => download(saved, `${saved.id}.json`)),
    button("Download edit specification", () => download(saved.plan.edit_specification, `${saved.plan.edit_specification.id}.json`)),
    detail("Saved plan, source identities and proposed evaluation", saved));
}

export function renderDraft(container, project, reference, api, active = () => true) {
  container.replaceChildren();
  const investigation = project.context.investigations.find(item => item.id === reference.investigation_id);
  const savedTable = investigation.tables[reference.table_index];
  const source = project.context.sources[savedTable.source_id];
  const record = at(JSON.parse(source.content), savedTable.pointer)[reference.row_index];
  const original = Object.fromEntries(Object.entries(savedTable.target).map(([key, path]) => [key, at(record, path)]));
  const layers = Array.isArray(original.layers) ? original.layers : original.layers === undefined ? [] : [original.layers];
  let selectedProjections = original.projections;
  if (typeof selectedProjections === "string") selectedProjections = [selectedProjections];
  if (!selectedProjections?.length) selectedProjections = original.scope === "mlp" ? projections.slice(4)
    : original.scope === "attention" ? projections.slice(0, 4) : projections;
  container.append(node("h2", "Draft a separate intervention"), node("p", "Choose a parent adapter and an explicit B-scaling edit. Zero disables the selected adapter contribution; 0.5 halves it. The target supplies scope, not an estimate of the right multiplier. Preview and save create a plan only.", "hint"),
    detail("Motivating evidence and original target", {investigation: investigation.title, source: source.path,
      sha256: source.sha256, pointer: `${savedTable.pointer}/${reference.row_index}`, selector: original, record}));
  const form = node("form", "", "draft-form");
  const title = field(form, "title", "Draft title", node("input"));
  title.value = `Scale updates in layers ${layers.join(", ")}`;
  title.required = true;
  title.maxLength = 2000;
  const parent = field(form, "parent", "Starting adapter (choose explicitly)", select([["", "Choose starting adapter"],
    ...project.candidates.filter(item => item.weight_sha256).map(item => [item.id, item.label])]));
  parent.required = true;
  const layerInput = field(form, "layers", "Layer indices, separated by commas", node("input"));
  layerInput.value = layers.join(", ");
  layerInput.required = true;
  const projectionInput = field(form, "projections", "Projection names, separated by commas", node("input"));
  projectionInput.value = selectedProjections.join(", ");
  projectionInput.required = true;
  const multiplier = field(form, "multiplier", "B multiplier (0 ≤ value < 1)", node("input"));
  multiplier.type = "number";
  multiplier.min = "0";
  multiplier.max = "1";
  multiplier.step = "any";
  multiplier.value = "0.5";
  multiplier.required = true;
  const metric = field(form, "metric", "Selection objective on tuning tasks", select([
    ["functional_pass", "Improve functional passes"], ["strict_pass", "Improve strict passes"],
  ]));
  const rationale = field(form, "rationale", "Hypothesis: why try this edit?", node("textarea"));
  rationale.required = true;
  rationale.maxLength = 2000;
  form.append(node("p", "Proposed guard: do not regress functional or strict pass counts against the chosen parent on tuning and reused check tasks. The pinned scalar baseline remains a comparison anchor. Holdout stays excluded.", "hint"));
  const previewButton = button("Preview intervention", () => {});
  previewButton.type = "submit";
  const saveButton = button("Save separate draft", () => {});
  saveButton.type = "button";
  saveButton.disabled = true;
  const feedback = node("div");
  feedback.setAttribute("role", "status");
  const previewArea = node("div");
  const savedArea = node("div");
  form.append(previewButton, saveButton);
  container.append(form, feedback, previewArea, savedArea);
  let version = 0;
  let preview = null;
  let previewRequest = null;
  function invalidate() {
    version++;
    preview = null;
    saveButton.disabled = true;
    previewArea.replaceChildren();
    savedArea.replaceChildren();
    feedback.replaceChildren(node("p", "Configuration changed. Preview again before saving.", "hint"));
  }
  form.addEventListener("input", invalidate);
  form.addEventListener("change", invalidate);
  function request() {
    const parts = layerInput.value.trim().split(/[,\s]+/);
    if (!parts.length || parts.some(value => !/^\d+$/.test(value))) throw new Error("Layer indices must be nonnegative integers.");
    if (!multiplier.value.trim()) throw new Error("Provide a multiplier.");
    return {target: reference, parent_id: parent.value, title: title.value, rationale: rationale.value,
      layers: parts.map(Number), projections: projectionInput.value.trim().split(/[,\s]+/),
      multiplier: Number(multiplier.value), selection_metric: metric.value};
  }
  form.addEventListener("submit", async event => {
    event.preventDefault();
    invalidate();
    const ticket = version;
    previewButton.disabled = true;
    feedback.replaceChildren(node("p", "Validating plan and saved evidence…"));
    try {
      const requested = request();
      const result = await api("preview", requested);
      if (!active() || ticket !== version) return;
      preview = result;
      previewRequest = requested;
      const plan = result.plan;
      previewArea.replaceChildren(node("h3", "Intervention preview"),
        node("p", `Parent: ${plan.parent.label} · ${plan.planned_module_count} planned modules (tensor availability unverified)`),
        node("p", plan.write_scope), detail("Exact proposed edit specification", plan.edit_specification),
        detail("Development selection and guard plan", plan.evaluation_plan));
      const warnings = node("ul", "", "warnings");
      for (const warning of plan.warnings) warnings.append(node("li", warning));
      previewArea.append(warnings);
      feedback.replaceChildren(node("p", "Preview ready. Review the scope and warnings, then save a separate draft."));
      saveButton.disabled = false;
    } catch (error) {
      if (active() && ticket === version) feedback.replaceChildren(node("p", error.message, "fail"));
    } finally {
      previewButton.disabled = false;
    }
  });
  saveButton.addEventListener("click", async () => {
    if (!preview) return;
    const ticket = version;
    saveButton.disabled = true;
    try {
      if (JSON.stringify(request()) !== JSON.stringify(previewRequest)) {
        invalidate();
        return;
      }
      const saved = await api("save", {request: previewRequest, plan_token: preview.plan_token});
      if (!active() || ticket !== version) return;
      savedArea.replaceChildren();
      renderSavedDraft(savedArea, saved);
      feedback.replaceChildren(node("p", "Separate draft saved. No model or evaluation was run."));
    } catch (error) {
      if (active() && ticket === version) {
        feedback.replaceChildren(node("p", error.message, "fail"));
        saveButton.disabled = false;
      }
    }
  });
}

const verdict = value => value === true ? "PASS" : value === false ? "FAIL" : "UNMEASURED";

export function renderComparison(container, result, openTask, navigate) {
  container.replaceChildren(node("h2", `Compare: ${result.candidate.label}`),
    node("p", "Review saved changes against the parent and pinned scalar baseline. These comparisons do not run tests or revise historical acceptance.", "hint"),
    button("View this candidate’s exact intervention", () => navigate("Interventions", result.candidate.id)),
    button("Choose the next edit target", () => navigate("Probes")));
  if (result.candidate.id === result.scalar_baseline_id) container.append(node("p", "This candidate is the pinned scalar baseline."));
  for (const comparison of result.comparisons) {
    const section = node("article", "", "response-card");
    section.append(node("h3", `${comparison.role}: ${comparison.baseline.label}`),
      node("p", `${comparison.gains} tasks with gains · ${comparison.regressions} tasks with regressions`),
      detail("Adapter identities and operations", {before: comparison.baseline, after: result.candidate}));
    const summary = [];
    for (const [split, metrics] of Object.entries(comparison.splits)) {
      for (const [metric, counts] of Object.entries(metrics)) {
        summary.push([split, metric, counts.before === null ? "Unmeasured" : `${counts.before} / ${counts.total}`,
          counts.after === null ? "Unmeasured" : `${counts.after} / ${counts.total}`,
          counts.delta === null ? "Unmeasured" : `${counts.delta > 0 ? "+" : ""}${counts.delta}`,
          `${counts.measured_pairs} / ${counts.total}`]);
      }
    }
    section.append(table(["Declared split", "Metric", "Before", "After", "Delta", "Measured pairs"], summary));
    const filter = select([["changed", "Changed or unmeasured tasks"], ["regression", "Regressions"], ["gain", "Gains"], ["all", "All tasks"]]);
    const label = node("label", "Task filter ");
    label.append(filter);
    const taskTable = node("div");
    const responses = node("div");
    function showResponses(row) {
      responses.replaceChildren(node("h4", `${row.title} · ${row.declared_split}`));
      const columns = node("div", "", "response-comparison");
      for (const [title, response, cases] of [[comparison.baseline.label, row.before_response, row.before_cases], [result.candidate.label, row.after_response, row.after_cases]]) {
        const card = node("article", "", "card");
        card.append(node("h4", title), node("pre", response ?? "No saved response"));
        for (const test of cases.filter(item => item.verdict !== "passed")) card.append(detail(`Failing case ${test.index + 1}`, test));
        columns.append(card);
      }
      responses.append(columns, button("Open full task evidence", () => openTask(row.task_id)),
        detail("Saved score identities", {before: row.before_score_sha256, after: row.after_score_sha256}));
    }
    function refresh() {
      const rows = comparison.tasks.filter(row => {
        const changes = Object.values(row.metrics).map(value => value.change);
        return filter.value === "all" || (filter.value === "changed" ? changes.some(value => value !== "unchanged") : changes.includes(filter.value));
      });
      taskTable.replaceChildren(table(["Task / responses", "Split / evidence status", "Functional", "Format", "Strict"], rows.map(row => [
        button(row.title, () => showResponses(row)), `${row.declared_split} · ${row.evidence_status}`,
        ...["functional", "format", "strict"].map(metric => {
          const value = row.metrics[metric];
          return node("span", `${verdict(value.before)} → ${verdict(value.after)} · ${value.change}`,
            value.change === "regression" ? "fail" : value.change === "gain" ? "pass" : "hint");
        }),
      ])));
      if (!rows.length) taskTable.append(node("p", "No tasks match this filter."));
    }
    filter.addEventListener("change", refresh);
    refresh();
    section.append(label, taskTable, responses);
    container.append(section);
  }
  if (!result.comparisons.length) container.append(node("p", "No distinct parent or reference comparison is available."));
  const warnings = node("ul", "", "warnings");
  for (const warning of result.warnings) warnings.append(node("li", warning));
  container.append(warnings, node("p", "Update energy is an update-norm metric, not a capability score. Missing measurements are never counted as demonstrated gains.", "hint"));
}
