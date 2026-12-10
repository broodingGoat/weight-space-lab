import {node, table, detail, button} from "./views.mjs";
import {renderChange, renderContext} from "./context.mjs";
import {selectedTasks, count, matchingTraces, pairedOutcome, verdict, captureCells, signals, measures, takeaway} from "./desk-model.mjs";

const label = (project, id) => project.candidates.find(item => item.id === id)?.label || id;
const hint = text => node("p", text, "hint");
const heading = text => node("h2", text);
const number = value => Number.isFinite(value) ? Number(value.toPrecision(5)).toString() : "Unavailable";

function selectField(name, values, selected, action) {
  const wrapper = node("label", name, "control-field");
  const input = node("select");
  input.setAttribute("aria-label", name);
  for (const [value, text] of values) {
    const option = node("option", text);
    option.value = value;
    input.append(option);
  }
  input.value = selected;
  input.addEventListener("change", () => action(input.value));
  wrapper.append(input);
  return wrapper;
}

function help(label, text) {
  const wrapper = node("details", "", "metric-help");
  wrapper.append(node("summary", label + " ⓘ"), node("p", text));
  return wrapper;
}

export function renderContextControls(container, project, state, update) {
  const candidates = project.candidates.map(item => [item.id, item.label]);
  const controls = node("div", "", "comparison-controls");
  controls.append(selectField("Reference", candidates, state.reference, reference => update({reference})),
    selectField("Candidate", candidates, state.candidate, candidate => update({candidate})),
    selectField("Split", [["all", "All development · tuning + reused check"], ["tuning", "Tuning · used for selection"],
      ["check", "Check · reused in acceptance"]], state.split, split => update({split})));
  container.replaceChildren(controls, hint("Check tasks were reused and participated in acceptance. Holdout is excluded. Changing the comparison does not change the historical winner."));
}

function candidateTable(container, project, state, update) {
  const size = selectedTasks(project, state.split).length;
  // The import preserves ledger sequence, not adapter-creation timestamps.
  const rows = project.candidates.map((candidate, index) => {
    const name = node("div");
    const pick = button(candidate.label, () => update({candidate: candidate.id}));
    pick.setAttribute("aria-pressed", String(candidate.id === state.candidate));
    name.append(pick);
    if (candidate.id === project.scalar_baseline_id) name.append(node("span", "PINNED SCALAR BASELINE", "tag"));
    if (candidate.id === state.candidate) name.append(node("span", "SELECTED", "tag"));
    const note = project.context?.candidates[candidate.id];
    name.append(hint(note?.operator || candidate.category.replaceAll("_", " ")));
    return [String(index + 1), name, `${count(candidate, project, state.split, "functional") ?? "Unmeasured"}/${size}`,
      `${count(candidate, project, state.split, "strict") ?? "Unmeasured"}/${size}`,
      Number.isFinite(candidate.update_energy_retained) ? `${(candidate.update_energy_retained * 100).toFixed(2)}%` : "Unavailable",
      candidate.historically_accepted ? "Accepted historically" : "Not accepted historically"];
  });
  container.append(hint("Recorded experiment order · first to last. Candidate creation timestamps are unavailable in this import; this is ledger order, not checkpoint training order."),
    table(["Order", "Candidate / intervention",
    help("Functional", "Saved functional-test passes using lenient code extraction. A response can contain correct code while violating the requested response format."),
    help("Strict", "Saved functional tests and the strict response-format requirement both passed. This is separate from syntax or a first-token probe."),
    help("Update energy retained", "Squared Frobenius norm of the effective adapter update, relative to the inherited adapter. This is update magnitude, not retained coding or privacy capability. Base anchors may be unavailable."), "Recorded decision"], rows));
}

function taskTable(container, project, state, cache, update) {
  const rows = selectedTasks(project, state.split).map(task => {
    const identity = node("div");
    identity.append(button(task.prompt.title, () => update({task: task.id, tab: "Responses"})), hint(`${task.id} · ${task.declared_split} · ${task.evidence_status.replaceAll("_", " ")}`));
    const cells = [identity];
    for (const metric of ["functional_pass", "strict_pass"]) {
      if (!cache.has(task.id)) { cells.push("Loading saved outcomes…"); continue; }
      const value = pairedOutcome(cache.get(task.id), state.reference, state.candidate, metric);
      cells.push(`${verdict(value.before)} → ${verdict(value.after)} · ${value.change}`);
    }
    return cells;
  });
  container.append(table(["Task and split", "Functional comparison", "Strict comparison"], rows));
}

function availableTraces(container, project, inspection, update) {
  container.append(heading("Available saved captures"), hint(inspection.coverage_note));
  if (!inspection.traces.length) container.append(hint("No saved captures are attached to this project. Attach explicitly pinned evidence with lab attach-traces."));
  for (const trace of inspection.traces) {
    const parent = trace.identities.parent.candidate_id, candidate = trace.identities.candidate.candidate_id;
    container.append(button(`Inspect ${label(project, candidate)} vs ${label(project, parent)} · ${trace.task_id}`, () => update({
      candidate, reference: parent, task: trace.task_id, split: "all", trace: trace.id,
    })), hint(`${trace.capture_layers.length} captured layers · ${trace.tokens.length}/${trace.input_token_count} displayed prompt positions · NNsight ${trace.engine_version}`));
  }
}

function selectedTrace(container, project, inspection, state, update) {
  const matches = matchingTraces(inspection, state);
  if (!matches.length) {
    container.append(node("p", "No saved activation capture for this exact candidate, reference and task.", "empty-state"),
      hint("Response scores can still be inspected. A capture from another pair is not substituted."));
    availableTraces(container, project, inspection, update);
    return null;
  }
  const trace = matches.find(item => item.id === state.trace) || matches[0];
  if (matches.length > 1) container.append(selectField("Saved capture", matches.map(item => [item.id, item.title]), trace.id, id => update({trace: id})));
  container.append(hint(`Saved NNsight capture ${trace.id} · ${trace.capture_layers.length} layers · ${trace.tokens.length} displayed positions out of ${trace.input_token_count} input tokens. Other positions and layers were not captured.`));
  return trace;
}

export function renderActivations(container, project, inspection, state, update) {
  const trace = selectedTrace(container, project, inspection, state, update);
  if (!trace) return;
  const controls = node("div", "", "comparison-controls");
  controls.append(selectField("Capture point", Object.entries(signals), state.signal, signal => update({signal})),
    selectField("Measurement", Object.entries(measures).map(([key, value]) => [key, value.label]), state.measure, measure => update({measure})));
  container.append(controls, hint(measures[state.measure].definition),
    hint("Attention and MLP are whole-module outputs; residual is the decoder block output. These captures are observational, not individual head/neuron attribution or causal diagnosis."));
  const cells = captureCells(trace, state.signal, state.measure);
  const values = trace.rows.flatMap(row => row[state.measure]);
  const minimum = state.measure === "cosine_similarity" ? Math.min(...values) : 0;
  const maximum = Math.max(...values);
  const heat = node("div", "", "activation-grid");
  heat.style.setProperty("--positions", String(trace.tokens.length));
  heat.setAttribute("role", "group");
  heat.setAttribute("aria-label", "Captured layers by exact token position");
  heat.append(node("span", "Layer", "axis"));
  for (const token of trace.tokens) heat.append(node("span", `${token.position}: ${JSON.stringify(token.text)}\nID ${token.token_id}`, "axis"));
  let selected = null;
  const selectedLayer = cells.some(cell => cell.layer === state.layer) ? state.layer : cells[0]?.layer;
  const selectedPosition = trace.tokens.some(token => token.position === state.position) ? state.position : trace.tokens.at(-1)?.position;
  for (const cell of cells) {
    heat.append(node("span", String(cell.layer), "axis"));
    cell.values.forEach((value, index) => {
      const token = trace.tokens[index];
      const mark = button(number(value), () => update({layer: cell.layer, position: token.position}));
      mark.className = "activation-cell";
      mark.style.setProperty("--heat", `${maximum === minimum ? 0 : Math.round((value - minimum) / (maximum - minimum) * 75)}%`);
      const active = cell.layer === selectedLayer && token.position === selectedPosition;
      mark.setAttribute("aria-pressed", String(active));
      mark.setAttribute("aria-label", `Layer ${cell.layer}, position ${token.position}, token ${JSON.stringify(token.text)}, ${measures[state.measure].label}: ${number(value)}`);
      if (active) selected = {cell, token, index};
      heat.append(mark);
    });
  }
  const scroll = node("div", "", "heat-scroll");
  scroll.append(heat);
  container.append(scroll, hint(`Color range ${number(minimum)}–${number(maximum)} · same scale across all three capture points in this trace. Numbers are activation measurements, not token probabilities.`));
  if (selected) {
    const {cell, token, index} = selected;
    const description = node("section", "", "capture-detail");
    description.setAttribute("aria-live", "polite");
    description.append(node("h3", `Layer ${cell.layer} · position ${token.position} · ${JSON.stringify(token.text)}`),
      hint(cell.module), table(["Measurement", "Recorded value"], Object.entries(measures).map(([key, value]) => [value.label, number(cell.row[key][index])])));
    container.append(description);
  }
  const probabilities = detail("Next-token distribution after the complete shared input", {
    explanation: "This predicts one following token after all input tokens, not a probability at each heatmap cell. Token IDs distinguish capitalization, leading whitespace and other tokenization differences.",
    reference_candidate: trace.identities.parent.candidate_id, candidate: trace.identities.candidate.candidate_id,
    saved_next_token: trace.next_token,
  });
  container.append(probabilities, detail("Capture controls and source hashes", {controls: trace.controls, source_hashes: trace.source_hashes}));
}

function execution(container, project, inspection, state, update) {
  const trace = selectedTrace(container, project, inspection, state, update);
  if (!trace) return;
  container.append(heading("Recorded execution evidence"), hint(`Overall capture: ${number(trace.elapsed_seconds)} seconds. ${trace.timing_scope}.`),
    table(["Record", "Saved identity / outcome"], [["Run", `${trace.id} · ${trace.status}`],
      ["Source experiment", trace.source_experiment_id], ["Parent adapter", label(project, trace.identities.parent.candidate_id)],
      ["Candidate adapter", label(project, trace.identities.candidate.candidate_id)],
      ["Created", trace.created_at == null ? "Unavailable" : new Date(trace.created_at * 1000).toISOString()],
      ["Finished", trace.finished_at == null ? "Unavailable" : new Date(trace.finished_at * 1000).toISOString()]]));
  container.append(heading("Compatibility checks"), table(["Recorded check", "Outcome", "Maximum absolute logit difference"],
    Object.entries(trace.controls).map(([name, value]) => [name.replaceAll("_", " "), verdict(value.passed), number(value.max_absolute_logit_difference)])),
    hint("These checks establish capture compatibility and restoration. They do not establish code correctness or localize a causal defect."),
    button("Open the linked neural activation capture", () => update({page: "Activations"})),
    detail("Recorded artifact lineage and capture identities", {identities: trace.identities, source_hashes: trace.source_hashes}));
}

function responses(container, project, state, evidence) {
  if (!evidence) {container.append(hint("Loading saved response evidence…")); return;}
  const pair = node("div", "", "response-comparison");
  for (const [role, candidateId] of [["Reference", state.reference], ["Candidate", state.candidate]]) {
    const observation = evidence.observations.find(row => row.candidate_id === candidateId);
    const panel = node("article", "", "response-panel");
    panel.append(node("h3", `${role} · ${label(project, candidateId)}`));
    if (!observation) panel.append(hint("No saved response for this task and artifact."));
    else {
      const verdicts = node("div", "", "verdicts");
      for (const [title, key] of [["Functional", "functional_pass"], ["Format", "format_pass"], ["Strict", "strict_pass"]]) {
        verdicts.append(node("span", `${title}: ${verdict(observation[key])}`, observation[key] === true ? "pass" : observation[key] === false ? "fail" : "unmeasured"));
      }
      panel.append(verdicts, node("pre", observation.raw_response));
      const failed = (observation.cases || []).filter(item => item.verdict !== "passed");
      if (failed.length) panel.append(detail("Saved failing test cases", failed));
      panel.append(detail("Scoring and response provenance", {run_id: observation.run_id, response_sha256: observation.saved_score.response_sha256,
        test_sha256: observation.saved_score.test_sha256, scorer_sha256: observation.saved_score.scorer_sha256,
        extraction: observation.saved_score.extraction, score_file_sha256: observation.score_file_sha256}));
    }
    pair.append(panel);
  }
  container.append(pair);
}

function inspector(container, project, inspection, state, cache, update, base) {
  const task = project.tasks.find(item => item.id === state.task);
  if (!task) return;
  const section = node("section", "", "task-inspector");
  section.append(node("h2", task.prompt.title.startsWith(task.id) ? task.prompt.title : `${task.id} · ${task.prompt.title}`),
    hint(`${task.declared_split} · ${task.evidence_status.replaceAll("_", " ")}`),
    selectField("Inspect task", selectedTasks(project, state.split).map(task => [task.id, task.prompt.title]), state.task, id => update({task: id})),
    detail("Exact saved implementation request and constraints", task.prompt));
  const tabs = node("div", "", "evidence-tabs");
  const tab = state.page === "Activations" ? "Activations" : state.page === "Traces" ? "Execution" : state.page === "Interventions" ? "Edit" : state.tab;
  for (const name of ["Responses", "Activations", "Execution", "Edit"]) {
    const select = button(name, () => update({page: "Candidates", tab: name}));
    select.setAttribute("aria-pressed", String(tab === name));
    tabs.append(select);
  }
  section.append(tabs);
  if (tab === "Responses") responses(section, project, state, cache.get(task.id));
  if (tab === "Activations") renderActivations(section, project, inspection, state, update);
  if (tab === "Execution") execution(section, project, inspection, state, update);
  if (tab === "Edit") {
    const candidate = project.candidates.find(item => item.id === state.candidate);
    renderChange({node, detail, button}, section, project, candidate, (page, id) => {
      if (page === "Probes") update({page: "Find targets", investigation: id});
      else update({page: "Candidates", candidate: id, tab: "Responses"});
    }, true);
    const link = node("a", "Create a separate intervention draft from a saved target", "evidence-link");
    link.href = `${base}/?project=${encodeURIComponent(project.id)}`;
    // The original view owns draft preview/save; this desk only links evidence.
    section.append(button("Find the saved evidence behind this edit", () => update({page: "Find targets"})), hint("Use a target's Draft from target action in the original workbench to preview and save a separate unexecuted plan."), link);
  }
  container.append(section);
}

export function renderDesk(container, project, inspection, state, cache, update, base) {
  container.replaceChildren();
  container.append(node("p", takeaway(project, state), "takeaway"));
  if (state.page === "Overview") {
    container.append(heading("Read the experiment"), node("p", project.goal),
      node("p", "Start with Candidates to compare saved adapters, then inspect a task's responses, intervention and available capture. Find targets preserves the earlier candidate-finding evidence."),
      hint(`Recorded search winner: ${label(project, project.best_candidate_id)}. Selected for inspection: ${label(project, state.candidate)}.`));
    const caveats = node("ul", "", "warnings");
    for (const caveat of project.caveats) caveats.append(node("li", caveat));
    container.append(caveats, button("Inspect candidate comparisons", () => update({page: "Candidates"})));
    availableTraces(container, project, inspection, update);
  }
  if (state.page === "Candidates") candidateTable(container, project, state, update);
  if (state.page === "Tasks") taskTable(container, project, state, cache, update);
  if (["Candidates", "Tasks", "Traces", "Activations", "Interventions"].includes(state.page)) inspector(container, project, inspection, state, cache, update, base);
  if (state.page === "Find targets") {
    renderContext({node, detail, table, button}, container, project, (page, id) => {
      if (page === "Interventions") update({page, candidate: id});
      else if (page === "Probes") update({investigation: id});
      else {
        const params = new URLSearchParams({project: project.id, investigation: id.investigation_id, table: id.table_index, row: id.row_index});
        location.assign(`${base}/?${params}#draft`);
      }
    }, state.investigation);
  }
  if (state.page === "Evidence") {
    container.append(heading("Frozen evidence and provenance"), hint("Model artifacts were not reopened or verified for this view. Recorded weight identities come from the imported evidence."),
      detail("Project measurement and selection policy", {measurement_sha256: project.source.measurement_sha256,
        selection_policy: project.selection_policy, selection_result: project.selection_result, best_candidate_id: project.best_candidate_id}),
      detail("Attached capture coverage and identities", {coverage: inspection.coverage_note, traces: inspection.traces.map(trace => ({id: trace.id, task_id: trace.task_id, identities: trace.identities, source_hashes: trace.source_hashes}))}));
  }
}
