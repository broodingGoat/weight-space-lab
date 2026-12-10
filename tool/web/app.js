"use strict";
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="lab-token"]').content;
let version = null, dirty = false, currentRun = null, currentData = null, busy = false, polling = false;
let locatePlan = null;
let ablationPlan = null, selectedCase = null;
let referenceRun = null;
let tracePlan = null;
let inspectedEditCandidate = null;
let inspectedEditTask = null, candidateTracePlan = null, savedRuns = [], taskRequest = 0;
let loadRequest = 0, candidateTraceRevision = 0;
const experimentSelections = new Map();

async function api(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: {"X-Lab-Token": token, "Content-Type": "application/json"},
    ...(body === undefined ? {} : {body: JSON.stringify(body)})
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}
function notice(message) { $("notice").textContent = message; $("notice").hidden = !message; }
function draft() {
  return {title: $("task-title").value, implementation_task: $("implementation").value,
          constraints: $("constraints").value.split("\n").map(v => v.trim()).filter(Boolean)};
}
function applyTask(data) {
  version = data.version;
  $("task-title").value = data.task.title;
  $("implementation").value = data.task.implementation_task;
  $("constraints").value = data.task.constraints.join("\n");
  dirty = false;
  $("save-state").textContent = "Saved on disk";
  $("conflict").hidden = true;
}
async function loadTask(confirmDiscard = false) {
  if (confirmDiscard && dirty && !window.confirm("Reload the file and discard your unsaved browser edits?")) return;
  applyTask(await api("/api/task"));
}
async function save() {
  const data = await api("/api/task", {task: draft(), version});
  applyTask(data);
  return data;
}
async function loadConfig() {
  const data = await api("/api/config");
  for (const role of ["base", "inherited"]) {
    $(`${role}-name`).textContent = data.config.models[role].name;
    $(`${role}-path`).textContent = data.config.models[role].path;
  }
  $("config-path").textContent = data.config_path;
  $("task-path").textContent = data.task_path;
  $("config-summary").textContent = JSON.stringify({execution: data.config.execution, generation: data.config.generation}, null, 2);
  $("profile").textContent = `CUDA · ${data.config.execution.quantization.toUpperCase()} · sequential · ${data.config.generation.max_new_tokens} output tokens`;
}
function setBusy(value) {
  busy = value;
  $("run").disabled = value;
  $("check").disabled = value;
  $("cancel").disabled = !value;
  $("run").textContent = value ? "Comparison running…" : "Save & compare";
  $("run-spinner").hidden = !value;
  $("run-status").classList.toggle("running", value);
  $("locate-start").disabled = value;
  $("locate-preview").disabled = value || !currentData || ![undefined, "demonstrate"].includes(currentData.kind) || currentData.status !== "complete";
  $("ablation-preview").disabled = value || currentData?.kind !== "locate" || currentData?.status !== "complete";
  $("ablation-start").disabled = value;
  $("trace-preview").disabled = value || !["locate", "ablation", "trace"].includes(currentData?.kind) || currentData?.status !== "complete";
  $("trace-start").disabled = value;
  $("candidate-trace-start").disabled = value;
  $("candidate-trace-preview").disabled = value || !selectedEdit()?.spec?.parent || currentData?.status !== "complete";
}
function renderStages(data) {
  if (["trace", "candidate-trace"].includes(data.kind)) {
    const labels = ["Verify sources & load", "Check unchanged trace", "Capture intervention", "Verify restoration"];
    const message = data.progress?.message || "";
    const stage = /restored|saved/i.test(message) ? 3 : /^Tracing configured/.test(message) ? 2 : /^Trace probe/.test(message) ? 1 : 0;
    const list = $("run-stages"); list.hidden = false; list.replaceChildren(); list.dataset.roles = "trace";
    labels.forEach((label, i) => {
      const item = document.createElement("li"); const marker = document.createElement("span"); marker.className = "step-indicator"; marker.setAttribute("aria-hidden", "true");
      const text = document.createElement("span"); text.textContent = label; const detail = document.createElement("small");
      const done = data.status === "complete" || i < stage;
      item.className = done ? "done" : i === stage && data.status === "running" ? "active" : data.status !== "running" ? "stopped" : "";
      detail.textContent = done ? "Complete" : i === stage && data.status === "running" ? "In progress" : data.status === "running" ? "Waiting" : "Not completed";
      text.append(detail); item.append(marker,text); list.append(item);
    });
    const elapsed = Math.max(0, Math.floor((data.finished_at || Date.now()/1000)-data.created_at));
    $("run-elapsed").textContent = `${Math.floor(elapsed/60)}m ${String(elapsed%60).padStart(2,"0")}s elapsed`;
    return;
  }
  $("run-stages").hidden = false;
  const roles = data.execution_roles || ["base", "inherited"];
  const stageList = $("run-stages");
  if (stageList.dataset.roles !== roles.join(",")) {
    stageList.replaceChildren();
    roles.forEach(role => {
      for (const label of [`Prepare & load ${role}`, `Generate ${role}`]) {
        const item = document.createElement("li");
        const indicator = document.createElement("span"); indicator.className = "step-indicator"; indicator.setAttribute("aria-hidden", "true");
        const text = document.createElement("span"); text.append(document.createTextNode(label));
        text.append(document.createElement("small")); item.append(indicator, text); stageList.append(item);
      }
    });
    stageList.dataset.roles = roles.join(",");
  }
  const generating = /Generating|Response saved/.test(data.progress?.message || "");
  const stage = Math.max(0, roles.indexOf(data.progress?.role)) * 2 + (generating ? 1 : 0);
  [...$("run-stages").children].forEach((node, index) => {
    const role = roles[Math.floor(index / 2)];
    const done = Boolean(data.results[role]) || data.status === "complete";
    const active = data.status === "running" && !done && index === stage;
    const previous = index < stage;
    node.className = done || previous ? "done" : active ? "active" : data.status === "failed" || data.status === "cancelled" ? "stopped" : "";
    node.querySelector("small").textContent = done || previous ? "Complete" : active ? "In progress" : data.status === "running" ? "Waiting" : "Not completed";
  });
  const elapsed = Math.max(0, Math.floor((data.finished_at || Date.now() / 1000) - data.created_at));
  $("run-elapsed").textContent = `${Math.floor(elapsed / 60)}m ${String(elapsed % 60).padStart(2, "0")}s elapsed`;
}
function renderRun(data) {
  $("resume").disabled = !data.resumable || Boolean(data.active_run_id);
  const changedRun = currentData?.id !== data.id;
  if (changedRun) {
    invalidateIntervention(); invalidateTrace(); invalidateCandidateTrace();
    const selection = experimentSelections.get(data.id);
    inspectedEditCandidate = selection?.candidate || null; inspectedEditTask = selection?.task || null; taskRequest++;
    $("edit-response-panel").hidden = true;
    $("configuration").open = data.kind !== "persistent-edit-experiment";
  }
  currentData = data;
  const locate = ["locate", "ablation", "trace"].includes(data.kind);
  const experiment = data.kind === "persistent-edit-experiment", candidateTrace = data.kind === "candidate-trace";
  $("single-task-editor").hidden = experiment || candidateTrace;
  $("locate").hidden = experiment || candidateTrace;
  $("activation-section").hidden = experiment;
  $("trace-editor").hidden = candidateTrace;
  $("trace-introduction").hidden = candidateTrace;
  $("trace-candidate-source").hidden = !candidateTrace;
  $("trace-back").hidden = !candidateTrace;
  $("trace-prompt-context").hidden = !candidateTrace;
  $("comparison-measurement-note").hidden = experiment || candidateTrace;
  if (referenceRun !== data.id) { $("reference-outputs").open = !locate; referenceRun = data.id; }
  $("adapter-result").hidden = !locate;
  $("locate-caveat").hidden = !locate;
  $("results-grid").classList.toggle("three-variants", locate);
  $("comparison-title").textContent = experiment || candidateTrace ? "Job status and controls" : locate ? "Reference outputs" : "Demonstration comparison";
  setBusy(Boolean(data.active_run_id) || data.status === "running");
  $("cancel").disabled = data.status !== "running";
  if (data.kind === "persistent-edit-experiment") $("run-stages").hidden = true; else renderStages(data);
  renderExperiment(data);
  $("run-state").textContent = `${data.title} · ${data.status}`;
  $("run-progress").textContent = data.kind === "trace" && data.status === "complete" ? "Activation comparison saved. Inspect compatibility controls and matched-input measurements." : data.progress ? `${data.progress.role}: ${data.progress.message}` : (data.status === "complete" ? (locate ? "Adapter response saved; source and runtime checks passed. Compare all three outputs." : "Both responses saved. Inspect the outputs before drawing a conclusion.") : "");
  $("export").disabled = false;
  $("snapshot").hidden = false;
  $("snapshot-content").textContent = JSON.stringify(data.task, null, 2);
  if (data.error) notice(data.error);
  $("evidence").hidden = !data.investigation;
  if (data.investigation) for (const key of ["question", "experiment", "observation", "conclusion", "limits"]) $(`evidence-${key}`).textContent = data.investigation[key];
  renderAblation(data);
  renderTrace(data);
  $("reference-outputs").hidden = experiment || candidateTrace;
  if (experiment) $("run-progress").textContent = data.progress?.message || (data.status === "complete" ? "Experiment complete. Inspect candidates and saved task outcomes above." : "Prepared persistent edit; review the plan before starting.");
  if (candidateTrace) {
    $("workspace-title").textContent = "Candidate activation comparison";
    $("workspace-subtitle").textContent = "Saved edit versus its recorded parent · identical prompt tokens.";
    $("trace-candidate-source").textContent = `${data.title} · source experiment ${data.parent_run_id}. ${data.trace?.labels ? `${data.trace.labels.parent} → ${data.trace.labels.candidate}` : ""}`;
    $("trace-shared-prompt").textContent = [data.task.implementation_task, ...data.task.constraints].join("\n");
    $("run-progress").textContent = data.progress?.message || (data.status === "complete" ? "Activation comparison saved; compatibility controls are required before interpreting differences." : data.status);
  }
  $("run-picker").value = data.id;
  for (const role of ["base", "inherited", ...(locate ? ["adapter"] : [])]) {
    const result = data.results[role];
    const metrics = $(`${role}-metrics`);
    metrics.replaceChildren();
    $(`${role}-details`).hidden = !result;
    if (!result) {
      $(`${role}-state`).textContent = data.status === "running" ? (data.progress?.role === role ? "Running" : "Waiting") : "No response";
      $(`${role}-response`).textContent = "No response recorded yet.";
      continue;
    }
    $(`${role}-state`).textContent = result.termination === "eos" ? "Finished · EOS" : "Output limit reached";
    if (data.kind === "trace") {
      $(`${role}-state`).textContent = "Historical generation reference · not regenerated";
    } else if (data.reuse_from?.[role]) {
      $(`${role}-state`).textContent = data.results.adapter?.reuse_verified ? "Reused · verified" : "Saved reference · checks pending";
      if (data.status === "failed" || data.status === "cancelled") $(`${role}-state`).textContent = "Reference · comparison incomplete";
    }
    const values = [
      `${result.output_tokens} tokens`, `${result.generation_seconds.toFixed(1)}s generation`,
      `${(result.peak_allocated_vram_bytes / 2**30).toFixed(1)} GiB peak`,
      `${(result.metrics.repeated_token_4gram_fraction * 100).toFixed(1)}% repeated 4-grams`
    ];
    values.forEach(text => { const badge = document.createElement("span"); badge.className = "metric"; badge.textContent = text; metrics.append(badge); });
    $(`${role}-response`).textContent = result.metrics.code ?? result.raw_response;
    $(`${role}-raw`).textContent = result.raw_response;
    $(`${role}-diagnostics`).textContent = JSON.stringify({
      format: result.metrics.format, syntax: result.metrics.syntax, functions: result.metrics.functions,
      functional_tests: result.metrics.functional_tests, tokenizer_source: result.tokenizer_source,
      own_tokenizer_matches_base: result.own_tokenizer_matches_base, load_seconds: result.load_seconds,
      gpu: result.gpu, versions: result.versions, source_sha256: result.source.content_sha256,
      generation_profile_verified: result.generation_profile_verified === true,
      reused_from: data.reuse_from?.[role] || null, adapter_source: result.adapter_source || null
    }, null, 2);
    if (result.generation_profile_verified !== true) {
      const badge = document.createElement("span"); badge.className = "metric";
      badge.textContent = "Initial smoke run · generation profile not verified";
      metrics.append(badge);
    }
  }
  renderFormatLocalization(data);
}

function renderFormatLocalization(data) {
  const selected = data.kind === "format-localization";
  $("format-localization").hidden = !selected;
  if (!selected) return;
  for (const id of ["single-task-editor", "locate", "activation-section", "reference-outputs", "comparison-measurement-note", "run-stages"]) $(id).hidden = true;
  $("workspace-title").textContent = "Model repair";
  $("workspace-subtitle").textContent = "Functional correctness and instruction following · response-format investigation.";
  $("edit-nav").classList.toggle("selected", false); $("demo-nav").classList.toggle("selected", false);
  $("format-nav").classList.toggle("selected", true);
  document.title = "Weight Space Lab · Model repair";
  const report = data.localization, plan = data.format_plan;
  $("format-status").textContent = `${data.status} · ${report?.layer_screen?.length || 0} block interventions · ${report?.projection_screen?.length || 0} projection/scope interventions`;
  $("format-start").disabled = busy || data.status !== "prepared";
  $("format-identity").textContent = `${plan.candidate_id} · weights SHA256 ${plan.weight_sha256}. Six tuning tasks select; six reused check tasks confirm only a qualifying candidate. Holdout closed.`;
  const controls = Object.values(report?.controls || {});
  $("format-controls").textContent = `${report?.identity_audit?.all_12_prompts_match_saved ? "All 12 prompt identities verified. " : "Identity audit pending. "}${controls.filter(c => c.passed).length}/${controls.length} recorded controls passed. Localization edits no weight files and makes no external model calls; a subsequent Astra handoff is recorded separately below.`;
  const table = (id, rows) => {
    const body = $(id); body.replaceChildren();
    for (const values of rows) {
      const row = document.createElement("tr");
      for (const value of values) { const cell = document.createElement("td"); cell.textContent = String(value); row.append(cell); }
      body.append(row);
    }
  };
  table("format-layers", (report?.layer_screen || []).map(r => [r.layer, r.operation === "base_activation_patch" ? "Base activation replacement" : "Adapter updates off", r.mean_log_odds_gain.toFixed(3), `${r.fence_first_argmax_count} / ${r.tasks}`]));
  table("format-projections", [...(report?.projection_screen || [])].sort((a,b) => b.mean_log_odds_gain-a.mean_log_odds_gain).map(r => [r.layer, r.projections?.join(", ") || r.scope, r.mean_log_odds_gain.toFixed(3), `${r.fence_first_argmax_count} / ${r.tasks}`]));
  table("format-generations", (report?.generation_results || []).map(r => [r.id, r.partition, `${r.counts.functional} / ${r.counts.tasks}`, `${r.counts.format} / ${r.counts.tasks}`, `${r.counts.strict} / ${r.counts.tasks}`]));
  $("format-conclusion").textContent = report?.interpretation || plan.selection;
  $("format-evidence").textContent = JSON.stringify(report || plan, null, 2);
  const handoff = data.format_handoff;
  $("format-handoff").hidden = !handoff;
  $("format-open-edit").hidden = !handoff?.edit_experiment_id;
  if (handoff) {
    $("format-handoff-status").textContent = (handoff.turns || []).map(t => `${t.turn}: ${t.model} · ${t.status}${t.execution ? " · CPU execution saved" : ""}`).join("; ") || "Prepared; no provider response recorded yet.";
    $("format-handoff-scope").textContent = handoff.scope;
    $("format-handoff-evidence").textContent = JSON.stringify(handoff, null, 2);
  }
  $("run-progress").textContent = data.progress?.message || (data.status === "complete" ? "Localization complete. Full generated-answer scores determine whether a screened intervention helped." : plan.selection);
}
async function loadRun(id) {
  const ticket = ++loadRequest;
  currentRun = id;
  const data = await api(`/api/runs/${id}`);
  let repair = data.kind === "persistent-edit-experiment" ? data : null;
  let ancestor = data, repairError = null;
  const visited = new Set([id]);
  if (["format-localization", "candidate-trace"].includes(data.kind)) {
    try {
      for (let depth = 0; !repair && ancestor.parent_run_id && depth < 4; depth++) {
        if (visited.has(ancestor.parent_run_id)) break;
        visited.add(ancestor.parent_run_id);
        ancestor = await api(`/api/runs/${ancestor.parent_run_id}`);
        if (ancestor.kind === "persistent-edit-experiment") repair = ancestor;
      }
    } catch (error) { repairError = `Saved functional-repair context could not be loaded: ${error.message}`; }
  }
  if (ticket !== loadRequest) return;
  renderRun(data);
  renderRepairContext(data, repair, repairError);
  if (currentData.kind === "persistent-edit-experiment" && inspectedEditTask) await inspectTask(inspectedEditTask);
}

function repairCandidateLabel(id) {
  return ({base: "Base anchor", final: "Original inherited adapter", "checkpoint-21": "Checkpoint 21 rollback", "scale-0p5": "Previous half-strength edit", "programmer-001": "Astra’s edit", "half-plus-astra": "Combined edit", "astra-format-001": "Astra’s projection-guided edit"})[id] || id;
}
function renderRepairContext(data, context, error = null) {
  const projectView = ["persistent-edit-experiment", "format-localization", "candidate-trace"].includes(data.kind);
  $("repair-context").hidden = !projectView;
  $("repair-ledger").replaceChildren();
  if (!projectView) return;
  $("workspace-title").textContent = "Model repair";
  document.title = "Weight Space Lab · Model repair";
  const ledger = context?.experiment?.ledger || [];
  const denominator = context?.experiment_plan?.tasks?.length;
  const edits = ledger.filter(c => c.category === "programmed_edit" && Array.isArray(c.tuning) && Array.isArray(c.check));
  const best = [...edits].sort((a,b) => total(b,0)-total(a,0))[0];
  $("repair-summary").textContent = error || (best && denominator ? `Best measured edited adapter in this history: ${repairCandidateLabel(best.candidate_id)} · ${total(best,0)} / ${denominator} functional. These are saved development results; the historical search decision remains in the detailed ledger.` : "Open a completed functional-repair experiment to inspect its saved results.");
  for (const candidate of ledger) {
    if (!Array.isArray(candidate.tuning) || !Array.isArray(candidate.check)) continue;
    const row = document.createElement("tr"), name = document.createElement("td"), button = document.createElement("button");
    button.className = "quiet"; button.textContent = repairCandidateLabel(candidate.candidate_id);
    button.addEventListener("click", () => guarded(async () => {
      inspectedEditCandidate = candidate.candidate_id; inspectedEditTask = null;
      experimentSelections.set(context.id, {candidate: candidate.candidate_id, task: null});
      await loadRun(context.id); window.scrollTo({top: 0});
    }));
    name.append(button); row.append(name);
    for (const index of [0,1]) { const cell = document.createElement("td"); cell.textContent = `${total(candidate,index)} / ${denominator || "?"}`; row.append(cell); }
    $("repair-ledger").append(row);
  }
  $("repair-phase").textContent = data.kind === "format-localization" ? `Viewing response-format investigation ${data.id}, extending saved functional experiment ${context?.id || data.parent_run_id || "unlinked"}. Starting adapter: ${repairCandidateLabel(data.format_plan.candidate_id)}. These probes export no new weights.` : data.kind === "candidate-trace" ? "Viewing a saved activation comparison within the functional-repair history." : `Viewing functional-repair experiment ${data.id}. Response-format investigations are available separately in the navigation.`;
}
function initialRun(runs, active) {
  return active || runs.find(r => r.kind === "persistent-edit-experiment" && r.status !== "superseded")?.id || runs[0]?.id;
}
async function history() {
  const data = await api("/api/runs");
  savedRuns = data.runs;
  const picker = $("run-picker"); picker.replaceChildren();
  const list = $("history-list");
  list.replaceChildren();
  if (!data.runs.length) { list.textContent = "No comparisons yet."; return; }
  for (const run of data.runs) {
    const button = document.createElement("button"); button.className = "history-row";
    const title = document.createElement("strong"); title.textContent = run.title;
    const kind = run.kind === "format-localization" ? "Response format" : run.kind === "persistent-edit-experiment" ? "Functional repair" : run.kind === "candidate-trace" ? "Candidate activation comparison" : run.kind === "trace" ? "Activation comparison" : run.kind === "ablation" ? "Adapter interventions" : run.kind === "locate" ? "Merge investigation" : "Single-task comparison";
    const detail = document.createElement("span"); detail.textContent = `${kind} · ${run.status} · ${new Date(run.created_at * 1000).toLocaleString()}`;
    const option = document.createElement("option"); option.value = run.id; option.textContent = `${kind} · ${run.title} · ${run.status}`; picker.append(option);
    button.append(title, detail); button.addEventListener("click", () => guarded(() => loadRun(run.id)));
    list.append(button);
  }
  if (!currentRun) await loadRun(initialRun(data.runs, data.active));
  picker.value = currentRun;
  // A saved comparison can be viewed while another is running; block duplicate jobs.
  if (data.active) setBusy(true);
}
$("run-picker").addEventListener("change", () => guarded(() => loadRun($("run-picker").value)));
for (const [id, kind] of [["edit-nav", "persistent-edit-experiment"], ["format-nav", "format-localization"], ["demo-nav", "demonstrate"]]) {
  $(id).addEventListener("click", event => { event.preventDefault(); guarded(async () => {
    const run = savedRuns.find(r => r.kind === kind && r.status !== "superseded");
    if (run) { await loadRun(run.id); window.scrollTo({top: 0}); }
    else notice(kind === "format-localization" ? "No saved response-format investigation yet." : kind === "persistent-edit-experiment" ? "No saved edit experiment yet. Prepare one with python -m tool.edit_experiment." : "No saved single-task comparison yet. Configure a task and use Save & compare.");
  }); });
}
$("config-nav").addEventListener("click", () => { $("configuration").open = true; });
$("trace-back").addEventListener("click", () => guarded(() => loadRun(currentData.parent_run_id)));
async function guarded(fn) { try { await fn(); } catch (error) { notice(error.message); } }
for (const id of ["task-title", "implementation", "constraints"]) {
  $(id).addEventListener("input", () => { dirty = true; $("save-state").textContent = "Unsaved browser changes"; });
}
$("save").addEventListener("click", () => guarded(async () => { await save(); notice(""); }));
$("reload").addEventListener("click", () => guarded(() => loadTask(true)));
$("run").addEventListener("click", () => guarded(async () => {
  setBusy(true); notice("");
  $("run-state").textContent = "Starting comparison…";
  $("run-progress").textContent = "Saving the task and preparing a reproducible run.";
  try {
    await save(); await loadConfig();
    const run = await api("/api/run", {version});
    await loadRun(run.id); await history();
  } catch (error) { setBusy(false); throw error; }
}));
$("check").addEventListener("click", () => guarded(async () => {
  $("check").disabled = true; $("setup-result").textContent = "Checking files and CUDA…";
  try {
    await loadConfig(); const data = await api("/api/check", {});
    $("setup-result").textContent = `${data.gpu} · ${(data.free_vram_bytes / 2**30).toFixed(1)} GiB free · both models found`;
    notice("");
  } catch (error) { $("setup-result").textContent = "Setup needs attention"; throw error; }
  finally { $("check").disabled = busy; }
}));
$("cancel").addEventListener("click", () => guarded(async () => { await api("/api/cancel", {id: currentRun}); $("run-progress").textContent = "Cancelling worker…"; }));
$("refresh-history").addEventListener("click", () => guarded(history));
$("locate-preview").addEventListener("click", () => guarded(async () => {
  $("locate-preview").disabled = true;
  try {
    locatePlan = await api("/api/locate/preview", {parent_run_id: currentRun});
    $("locate-plan").hidden = false;
    $("locate-source").textContent = `Source: ${locatePlan.parent_run_id} · ${locatePlan.task.title}. ${locatePlan.adapter_inspection.modules} adapter modules match the pinned base shapes.`;
    $("adapter-path").textContent = locatePlan.adapter_path;
    $("locate-task").textContent = JSON.stringify(locatePlan.task, null, 2);
    $("locate").scrollIntoView({behavior: "smooth", block: "start"}); notice("");
  } finally { $("locate-preview").disabled = busy; }
}));
$("locate-start").addEventListener("click", () => guarded(async () => {
  if (!locatePlan) return;
  setBusy(true); notice("");
  try {
    const run = await api("/api/locate/start", {parent_run_id: locatePlan.parent_run_id, plan_token: locatePlan.plan_token});
    await loadRun(run.id); await history();
  } catch (error) { setBusy(false); throw error; }
}));
function interventionConfig() {
  const text = $("target-layers").value.trim();
  const spec = {modules: $("target-modules").value, operation: $("operation").value,
    values: $("strengths").value.split(",").map(s => { if (!s.trim()) throw new Error("Enter contribution multipliers"); return Number(s); }),
    grouping: $("grouping").value, group_size: Number($("group-size").value)};
  if (text !== "all") {
    const layers = [];
    for (const part of text.split(",")) {
      const match = part.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/);
      if (!match) throw new Error("Use layer numbers or ranges such as 18-23");
      const start = Number(match[1]), end = Number(match[2] ?? match[1]);
      if (end < start || end - start > 1024) throw new Error("Invalid layer range");
      for (let n = start; n <= end; n++) layers.push(n);
    }
    spec.layers = layers;
  }
  const projections = $("target-projections").value.trim();
  if (projections) spec.projections = projections.split(",").map(v => v.trim());
  if (spec.operation === "disable") spec.values = [0];
  return spec;
}
function invalidateIntervention() { ablationPlan = null; $("ablation-plan").hidden = true; }
$("intervention-editor").addEventListener("input", invalidateIntervention);
$("config-export").addEventListener("click", () => guarded(async () => {
  const blob = new Blob([JSON.stringify(interventionConfig(), null, 2) + "\n"], {type: "application/json"});
  const url = URL.createObjectURL(blob); const a = document.createElement("a");
  a.href = url; a.download = "intervention.json"; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}));
$("config-import").addEventListener("change", () => guarded(async () => {
  const file = $("config-import").files[0]; if (!file) return;
  const spec = JSON.parse(await file.text());
  $("target-layers").value = spec.layers ? spec.layers.join(",") : "all";
  $("target-projections").value = (spec.projections || []).join(", ");
  $("target-modules").value = spec.modules ?? "all"; $("operation").value = spec.operation ?? "scale";
  $("strengths").value = (spec.values ?? [0]).join(", ");
  $("grouping").value = spec.grouping ?? "grouped"; $("group-size").value = spec.group_size ?? 6;
  interventionConfig(); invalidateIntervention();
}));
$("ablation-preview").addEventListener("click", () => guarded(async () => {
  ablationPlan = await api("/api/ablation/preview", {parent_run_id: currentRun, intervention: interventionConfig()});
  $("ablation-plan").hidden = false;
  $("intervention-json").textContent = JSON.stringify(ablationPlan.plan.specification, null, 2);
  $("ablation-plan-text").textContent = `${ablationPlan.plan.groups.length} intervention cases. ${ablationPlan.new_generations} generations with one model load. ${ablationPlan.plan.groups.map(g => g.label).join("; ")}.`;
}));
$("ablation-start").addEventListener("click", () => guarded(async () => {
  if (!ablationPlan) return;
  setBusy(true); notice(""); selectedCase = null;
  try {
    const run = await api("/api/ablation/start", {parent_run_id: ablationPlan.parent_run_id, intervention: ablationPlan.plan.specification, plan_token: ablationPlan.plan_token});
    invalidateIntervention(); await loadRun(run.id); await history();
  } catch (error) { setBusy(false); throw error; }
}));
function renderAblation(data) {
  $("ablation-results").hidden = data.kind !== "ablation";
  if (data.kind !== "ablation") return;
  const sweep = data.ablation;
  $("ablation-controls").textContent = sweep ? Object.entries(sweep.controls).map(([name, ok]) => `${name.replaceAll("_", " ")}: ${ok ? "matched" : "MISMATCH"}`).join(" · ") : "Preparing controls…";
  const body = $("ablation-cases"); body.replaceChildren();
  const cases = sweep?.cases || [];
  for (const test of cases) {
    const row = document.createElement("tr");
    const cell = document.createElement("td"); const button = document.createElement("button");
    button.className = "quiet"; button.textContent = test.label;
    button.addEventListener("click", () => { selectedCase = test.id; renderAblation(data); }); cell.append(button); row.append(cell);
    const same = JSON.stringify(test.generated_token_ids) === JSON.stringify(cases[0].generated_token_ids);
    const description = test.echoes_prompt ? "Echoed task" : test.metrics.format === "one_python_block" ? "Python returned · untested" : "Other response · inspect";
    for (const text of [(test.affected_modules || test.disabled_modules).length, description, same ? "Yes" : "No", `${test.generation_seconds.toFixed(1)}s`]) {
      const td = document.createElement("td"); td.textContent = text; row.append(td);
    }
    if (selectedCase === test.id) row.classList.add("selected-case"); body.append(row);
  }
  const chosen = cases.find(test => test.id === selectedCase) || cases.at(-1);
  if (!chosen) {
    $("ablation-selected-title").textContent = "Waiting for the first recorded case";
    $("ablation-output").textContent = "No intervention response recorded yet.";
    $("layer-strip").replaceChildren(); return;
  }
  $("ablation-selected-title").textContent = chosen.label;
  $("ablation-output").textContent = chosen.raw_response;
  const strip = $("layer-strip"); strip.replaceChildren();
  for (let layer = 0; layer < sweep.plan.layer_count; layer++) {
    const cell = document.createElement("span"); const off = (chosen.target_layers || chosen.disabled_layers).includes(layer);
    cell.textContent = layer; cell.className = off ? "layer-off" : "layer-on";
    cell.setAttribute("aria-label", `Layer ${layer}: adapter ${off ? "selected for this intervention" : "unchanged"}; base active`); strip.append(cell);
  }
}
function parseLayers(text) {
  if (text.trim() === "all") return undefined;
  const layers = [];
  for (const part of text.split(",")) {
    const match = part.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/);
    if (!match) throw new Error("Use layer numbers or ranges such as 18-23");
    const start = Number(match[1]), end = Number(match[2] ?? match[1]);
    if (end < start || end - start > 1024) throw new Error("Invalid layer range");
    for (let n = start; n <= end; n++) layers.push(n);
  }
  return layers;
}
function traceSpec() {
  const mode = $("trace-continuation").value;
  const intervention = {modules: $("trace-modules").value, operation: "scale", values: [Number($("trace-multiplier").value)], grouping: "together"};
  const layers = parseLayers($("trace-layers").value); if (layers) intervention.layers = layers;
  const spec = {intervention, last_tokens: Number($("trace-last-tokens").value), continuation: mode,
    continuation_tokens: mode === "prompt" ? 0 : Number($("trace-continuation-count").value)};
  const capture = parseLayers($("capture-layers").value); if (capture) spec.capture_layers = capture;
  return spec;
}
function invalidateTrace() { tracePlan = null; $("trace-plan").hidden = true; }
$("trace-editor").addEventListener("input", invalidateTrace);
$("trace-preview").addEventListener("click", () => guarded(async () => {
  const spec = traceSpec();
  tracePlan = await api("/api/trace/preview", {parent_run_id: currentRun, specification: spec});
  tracePlan.specification = spec;
  $("trace-plan-json").textContent = JSON.stringify(tracePlan.plan, null, 2);
  $("trace-plan-note").textContent = `${tracePlan.plan.capture_layers.length} layers × attention, MLP, residual × ${tracePlan.plan.positions.length} positions. ${tracePlan.note}`;
  $("trace-plan").hidden = false;
}));
$("trace-start").addEventListener("click", () => guarded(async () => {
  if (!tracePlan) return;
  setBusy(true); notice("");
  try {
    const run = await api("/api/trace/start", {parent_run_id: tracePlan.parent_run_id, specification: tracePlan.specification, plan_token: tracePlan.plan_token});
    invalidateTrace(); await loadRun(run.id); await history();
  } catch (error) { setBusy(false); throw error; }
}));
function renderTrace(data) {
  $("trace-results").hidden = !["trace", "candidate-trace"].includes(data.kind);
  if (!["trace", "candidate-trace"].includes(data.kind)) return;
  const trace = data.trace;
  $("trace-parent-column").textContent = trace?.labels?.parent || "Full adapter";
  $("trace-candidate-column").textContent = trace?.labels?.candidate || "Intervention";
  $("trace-state").textContent = trace ? `NNsight ${trace.engine_version} · ${trace.status}${trace.error ? ": " + trace.error : ""}` : "Preparing model and compatibility probe…";
  $("trace-controls").textContent = trace ? Object.entries(trace.controls).map(([name,c]) => `${name.replaceAll("_", " ")}: ${c.passed ? "passed" : "FAILED"}${c.max_absolute_logit_difference !== undefined ? ` (max logit Δ ${c.max_absolute_logit_difference.toExponential(2)})` : ""}`).join(" · ") : "Controls not recorded yet.";
  for (const id of ["trace-tokens", "trace-heat-head", "trace-heat-body", "trace-probabilities"]) $(id).replaceChildren();
  $("trace-detail").textContent = "Select a heatmap cell for exact measurements.";
  $("trace-input-note").textContent = trace ? `${trace.plan.continuation} prefix · ${trace.plan.input_token_ids.length} exact input tokens · ${trace.plan.continuation_tokens} supplied continuation tokens. Next-token predictions below are after this entire prefix.` : "";
  $("trace-legend").textContent = ""; $("trace-distribution").textContent = "";
  if (!trace?.rows || trace.status !== "complete" || (data.status && data.status !== "complete") || !Object.values(trace.controls).every(c => c.passed)) return;
  for (const token of trace.tokens) {
    const span = document.createElement("span"); span.className = "trace-token";
    span.textContent = `${token.position}: ${JSON.stringify(token.text)}`; span.title = `Token ID ${token.token_id}; ${token.region}`; $("trace-tokens").append(span);
  }
  const max = Math.max(0, ...trace.rows.flatMap(row => row.relative_l2));
  $("trace-legend").textContent = `Color scale: white = 0; blue = ${max.toPrecision(3)} (observed maximum). Metric: ||candidate − reference||₂ / max(||reference||₂, 10⁻¹²), separately at each token. These are activation differences, not probabilities or importance scores. Attention combines information across tokens; MLP transforms each token; residual is the block output carried forward.`;
  const head = document.createElement("tr"); const corner = document.createElement("th"); corner.textContent = "Layer / module"; head.append(corner);
  for (const token of trace.tokens) { const th = document.createElement("th"); th.textContent = token.position; th.title = token.text; head.append(th); }
  $("trace-heat-head").append(head);
  for (const row of trace.rows) {
    const tr = document.createElement("tr"); const th = document.createElement("th"); th.textContent = `${row.layer} / ${row.kind}`; tr.append(th);
    row.relative_l2.forEach((value, i) => {
      const td = document.createElement("td"); const button = document.createElement("button"); button.className = "heat-cell";
      button.style.backgroundColor = `rgba(32, 118, 213, ${max ? .8*value/max : 0})`;
      button.textContent = value.toFixed(3); button.setAttribute("aria-label", `Layer ${row.layer}, ${row.kind}, token ${trace.tokens[i].position}: relative L2 difference ${value}`);
      button.addEventListener("click", () => { $("trace-detail").textContent = `${row.module_path} · token ${trace.tokens[i].position} ${JSON.stringify(trace.tokens[i].text)} · full L2 ${row.full_l2[i].toPrecision(6)} · candidate L2 ${row.candidate_l2[i].toPrecision(6)} · delta L2 ${row.delta_l2[i].toPrecision(6)} · relative L2 ${value.toPrecision(6)} · cosine ${row.cosine_similarity[i].toPrecision(6)}`; });
      td.append(button); tr.append(td);
    }); $("trace-heat-body").append(tr);
  }
  const next = trace.next_token;
  $("trace-distribution").textContent = `Union of each variant's top 10 tokens; rows do not cover the whole vocabulary. Full argmax ID ${next.full_argmax_id}; candidate ${next.candidate_argmax_id}. Jensen–Shannon divergence ${next.jensen_shannon_nats.toPrecision(4)} nats.`;
  for (const row of next.rows) {
    const tr = document.createElement("tr");
    for (const value of [`${JSON.stringify(row.token)} (${row.token_id})`, `${(100*row.full_probability).toFixed(3)}%`, `${(100*row.candidate_probability).toFixed(3)}%`, `${(100*row.probability_delta).toFixed(3)} percentage points`]) { const td = document.createElement("td"); td.textContent = value; tr.append(td); }
    $("trace-probabilities").append(tr);
  }
}
function selectedEdit(data = currentData) {
  return data?.experiment?.ledger?.find(c => c.candidate_id === inspectedEditCandidate) || data?.experiment?.ledger?.find(c => c.candidate_id === (data.experiment.focus_candidate_id || data.experiment.best_candidate_id));
}
function categoryLabel(c) {
  return ({programmed_edit: "Programmed weight edit", checkpoint_rollback: "Checkpoint rollback / reference", base_anchor: "Base anchor"})[c?.category] || c?.category || "Pending";
}
function candidateParent(c) {
  return c?.spec?.parent || (c?.category === "base_anchor" ? "No adapter" : "Pinned base + saved checkpoint (baseline)");
}
function total(c, index) { return c ? c.tuning[index] + c.check[index] : 0; }
function decisionReason(c, report) {
  if (c.candidate_id === report.best_candidate_id) return "Selected by the frozen search rule";
  if (c.category === "base_anchor") return "Base control; excluded from edit selection";
  if (c.reused_from) return `Identical artifact; reused ${c.reused_from}`;
  if (c.accepted) return "Accepted at this step; later superseded";
  let incumbent = null;
  for (const entry of report.ledger) { if (entry.candidate_id === c.candidate_id) break; if (entry.accepted) incumbent = entry; }
  if (!incumbent) return "Reference baseline";
  if (c.tuning[0] === incumbent.tuning[0] && c.tuning[1] === incumbent.tuning[1]) {
    if (c.check[0] < incumbent.check[0] || (c.check[0] === incumbent.check[0] && c.check[1] < incumbent.check[1])) return `Tuning tied ${incumbent.candidate_id}; check confirmation regressed`;
    return `Tuning tied ${incumbent.candidate_id}; check-only gains cannot trigger acceptance`;
  }
  if (c.tuning[0] < incumbent.tuning[0] || (c.tuning[0] === incumbent.tuning[0] && c.tuning[1] < incumbent.tuning[1])) return `Tuning did not improve on ${incumbent.candidate_id}`;
  return `Check confirmation regressed relative to ${incumbent.candidate_id}`;
}
function invalidateCandidateTrace() { candidateTraceRevision++; candidateTracePlan = null; $("candidate-trace-plan").hidden = true; }
function renderExperiment(data) {
  const selected = data.kind === "persistent-edit-experiment";
  $("weight-edit").hidden = !selected;
  $("workspace-title").textContent = selected ? "Model repair" : "Demonstrate";
  $("workspace-subtitle").textContent = selected ? "Functional correctness and instruction following · saved weight edits." : "One task. Two models. Inspect the difference.";
  $("edit-nav").classList.toggle("selected", selected || data.kind === "candidate-trace"); $("demo-nav").classList.toggle("selected", !selected && data.kind !== "candidate-trace");
  $("format-nav").classList.toggle("selected", false);
  document.title = selected ? "Weight Space Lab · Model repair" : "Weight Space Lab · Demonstrate";
  if (!selected) return;
  const plan = data.experiment_plan, edit = data.edit_manifest, report = data.experiment;
  $("edit-start").disabled = data.status !== "prepared" || Boolean(data.active_run_id);
  $("edit-start").hidden = data.status !== "prepared";
  $("edit-status").textContent = `${data.status} · ${report?.ledger?.length || 0} candidates scored · experiment ${data.id}`;
  $("edit-trial-candidate").hidden = !plan.trial;
  if (plan.trial) $("edit-trial-candidate").textContent = `Candidate being evaluated: ${plan.trial.candidate_id} · weights SHA-256 ${plan.trial.weight_sha256} · ${report?.ledger?.some(c => c.candidate_id === plan.trial.candidate_id) ? "scores saved" : "awaiting scores"}.`;
  const selectedCandidate = selectedEdit(data), ledger = report?.ledger || [];
  $("candidate-heading").textContent = selectedCandidate ? `Inspect candidate: ${selectedCandidate.candidate_id}` : "Prepared seed edit";
  const spec = selectedCandidate?.spec;
  $("edit-change").textContent = spec ? `${spec.provenance?.method === "composition" ? `Compose ${spec.parent} with LoRA B scaling ×${spec.multiplier}` : spec.operator === "external_python" ? "Model-generated Python transformation of adapter tensors" : spec.operator === "scale_lora_B" ? `Scale LoRA B updates ×${spec.multiplier}` : `Project out the ${spec.direction} direction from LoRA B updates`} · layers ${spec.layers.join(", ")} · ${spec.projections.join(", ")}.` : selectedCandidate?.category === "base_anchor" ? "Pinned base with all adapter contributions disabled." : selectedCandidate ? "Saved checkpoint baseline. This is a rollback/reference artifact, not a programmed weight edit." : `Prepared seed: ${edit.selected_tensor_count} LoRA B tensors zeroed.`;
  $("edit-category").textContent = categoryLabel(selectedCandidate);
  $("edit-parent").textContent = selectedCandidate ? candidateParent(selectedCandidate) : "Original adapter";
  $("edit-decision").textContent = selectedCandidate ? decisionReason(selectedCandidate, report) : "Awaiting experiment";
  $("edit-artifact").textContent = selectedCandidate ? selectedCandidate.adapter_path || "Base model (no adapter file)" : plan.edited_adapter_path;
  $("edit-identity").textContent = `Selected weights SHA-256: ${selectedCandidate?.weight_sha256 || "base / pending"} · edit source adapter SHA-256: ${edit.source_weight_sha256}`;
  $("edit-spec").textContent = JSON.stringify(spec || {category: selectedCandidate?.category || "prepared_seed", artifact: selectedCandidate?.adapter_path || plan.edited_adapter_path}, null, 2);
  $("edit-overview").replaceChildren();
  const denominator = plan.tasks.length;
  const programmed = ledger.filter(c => c.category === "programmed_edit");
  const highest = programmed.length ? Math.max(...programmed.map(c => total(c, 0))) : null;
  for (const [label, c] of [["Base anchor", ledger.find(c => c.candidate_id === "base")], ["Original final adapter", ledger.find(c => c.candidate_id === "final")], ["Selected by search rule", ledger.find(c => c.candidate_id === report?.best_candidate_id)]]) {
    const card = document.createElement("div"); card.className = "overview-card";
    const title = document.createElement("span"); title.textContent = label;
    const value = document.createElement("strong"); value.textContent = c ? `${total(c, 0)} / ${denominator} functional` : "Pending";
    const detail = document.createElement("span"); detail.textContent = c ? `${c.candidate_id} · ${total(c, 1)} / ${denominator} strict` : "Awaiting scored responses";
    card.append(title, value, detail); $("edit-overview").append(card);
  }
  $("edit-selection").textContent = highest === null ? "No programmed edits scored yet." : `Highest observed functional score among programmed edits: ${highest}/${denominator}, tied by ${programmed.filter(c => total(c, 0) === highest).map(c => c.candidate_id).join(", ")}. This descriptive ranking does not change the frozen selection decision. Export selected by search rule: ${report.best_adapter_path || "pending"}.`;
  $("edit-rule").textContent = report?.selection_policy || plan.acceptance || "Selection rule not recorded in this older prepared experiment.";
  $("edit-candidate-column").textContent = selectedCandidate ? `Inspect: ${selectedCandidate.candidate_id}` : "Selected candidate";
  $("edit-controls").textContent = report && Object.keys(report.controls).length ? `Experiment controls (fresh-process reproduction applies only to ${report.verification_candidate_id || report.best_candidate_id}): ` + Object.entries(report.controls).map(([name, passed]) => `${name.replaceAll("_", " ")}: ${passed ? "passed" : "FAILED"}`).join(" · ") : "Controls pending: fresh-process selected-artifact reproduction; unchanged original weights.";
  $("edit-summary").textContent = report?.interpretation || "Ordered loop: checkpoints → strengths → scope/single layers → two direction projections → fresh-process winner verification. First six development tasks tune; other six confirm. No holdout.";
  const programmer = report?.programmer;
  $("programmer-evidence").hidden = !programmer;
  $("programmer-programs").replaceChildren();
  if (programmer) {
    $("programmer-status").textContent = `${programmer.model} · reasoning ${programmer.reasoning_effort} · session ${programmer.session_id} · ${programmer.api_turns.filter(t => t.status === "completed").length} completed responses / ${programmer.api_turns.length} attempts.`;
    $("programmer-attempts").textContent = JSON.stringify(programmer.api_turns, null, 2);
    $("programmer-scope").textContent = `${programmer.evidence_note || ""} Write scope: ${programmer.write_scope}. Six tuning examples shared; check and holdout prompts excluded from the programmer. No gradient fitting. Historical anchor outputs are reused. This adapts the paper to LoRA editing.`;
    for (const item of programmer.programs) {
      const details = document.createElement("details"), summary = document.createElement("summary"), code = document.createElement("pre"), result = document.createElement("pre");
      summary.textContent = `${item.turn} · Python ${item.program_sha256} · execution ${item.execution?.status || "not run"}`;
      code.textContent = item.code;
      result.textContent = item.execution ? `${item.execution.stdout}\n${item.execution.stderr || ""}` : "No saved execution result.";
      details.append(summary, code, result); $("programmer-programs").append(details);
    }
  }
  $("edit-plan").textContent = JSON.stringify({selected_candidate: selectedCandidate, ledger: report?.ledger, edit_manifest: edit, experiment_plan: plan}, null, 2);
  $("edit-ledger").replaceChildren();
  for (const candidate of report?.ledger || []) {
    const row = document.createElement("tr");
    row.className = candidate.candidate_id === selectedCandidate?.candidate_id ? "selected-case" : "";
    const values = [`${candidate.candidate_id} · ${categoryLabel(candidate)}`, candidateParent(candidate), `${candidate.tuning[0]} / ${report.tuning_ids?.length || 6}`, `${candidate.tuning[1]} / ${report.tuning_ids?.length || 6}`, `${candidate.check[0]} / ${report.check_ids?.length || 6}`, `${candidate.check[1]} / ${report.check_ids?.length || 6}`, `${(100*candidate.fraction_of_adapter_retained).toFixed(2)}%`, decisionReason(candidate, report)];
    values.forEach((value, index) => {
      const td = document.createElement("td");
      if (index === 0) {
        const button = document.createElement("button"); button.className = "quiet"; button.textContent = value;
        button.setAttribute("aria-pressed", String(candidate.candidate_id === selectedCandidate?.candidate_id));
        button.addEventListener("click", () => {
          inspectedEditCandidate = candidate.candidate_id; invalidateCandidateTrace(); taskRequest++;
          experimentSelections.set(data.id, {candidate: inspectedEditCandidate, task: inspectedEditTask});
          $("edit-response-panel").hidden = true; renderExperiment(data);
          $("candidate-heading").scrollIntoView?.({block: "start"});
          if (inspectedEditTask) guarded(() => inspectTask(inspectedEditTask));
        }); td.append(button);
      } else td.textContent = value;
      row.append(td);
    });
    row.title = JSON.stringify({artifact: candidate.adapter_path, sha256: candidate.weight_sha256, category: candidate.category, spec: candidate.spec});
    $("edit-ledger").append(row);
  }
  $("edit-matrix").replaceChildren();
  for (const task of plan.tasks) {
    const row = document.createElement("tr"), label = document.createElement("th");
    label.textContent = `${task.task.title} · ${report?.tuning_ids?.includes(task.id) ? "tuning" : "check"}`; row.append(label);
    for (const variant of ["base", "original", "edited"]) {
      const sourceVariant = variant === "original" ? "final" : variant === "edited" ? selectedCandidate?.candidate_id : "base";
      const cell = report?.cells.find(c => c.task_id === task.id && c.variant === sourceVariant);
      const td = document.createElement("td"), button = document.createElement("button"); button.className = "quiet";
      button.disabled = !cell;
      button.textContent = !cell ? "Pending" : !cell.score ? "Saved · awaiting score" : `Function: ${cell.score.lenient_pass ? "PASS" : "FAIL"} · Strict: ${cell.score.strict_pass ? "PASS" : "FAIL"}`;
      button.addEventListener("click", () => guarded(() => inspectTask(task.id)));
      td.append(button); row.append(td);
    }
    $("edit-matrix").append(row);
  }
  const taskPicker = $("candidate-trace-task");
  const captureInput = $("candidate-capture-layers");
  if (spec?.operator === "external_python" && captureInput.dataset.candidate !== selectedCandidate.candidate_id && !captureInput.dataset.custom) {
    captureInput.value = spec.layers.join(","); captureInput.dataset.candidate = selectedCandidate.candidate_id;
  }
  if (taskPicker.dataset.experiment !== data.id) {
    taskPicker.replaceChildren();
    for (const task of plan.tasks) { const option = document.createElement("option"); option.value = task.id; option.textContent = task.task.title; taskPicker.append(option); }
    taskPicker.dataset.experiment = data.id; taskPicker.value = plan.tasks[0]?.id || "";
  }
  $("candidate-trace-preview").disabled = busy || !spec?.parent || data.status !== "complete";
  $("candidate-trace-hint").textContent = spec?.parent ? `${spec.parent} → ${selectedCandidate.candidate_id}. Preview reads saved identities; Run uses the GPU. No new answers are generated.` : "Choose a programmed edit in the ledger to compare it with its recorded parent. Checkpoints and base are reference baselines.";
}
function typedValue(v) {
  if (!Array.isArray(v)) return JSON.stringify(v);
  const [type, value] = v;
  if (type === "dict") return `{${value.map(([k, x]) => `${typedValue(k)}: ${typedValue(x)}`).join(", ")}}`;
  if (type === "list" || type === "tuple") return `${type === "tuple" ? "(" : "["}${value.map(typedValue).join(", ")}${type === "tuple" ? ")" : "]"}`;
  if (type === "none") return "None";
  return JSON.stringify(value);
}
function textElement(tag, text, className) {
  const node = document.createElement(tag); node.textContent = text; if (className) node.className = className; return node;
}
function renderTaskComparison(result) {
  $("edit-response-title").textContent = result.task.title;
  $("edit-task-partition").textContent = `${result.partition} development task · ${result.evaluation}`;
  $("edit-task-prompt").textContent = [result.task.implementation_task, ...result.task.constraints.map(c => `• ${c}`)].join("\n");
  $("edit-response").replaceChildren();
  for (const variant of result.variants) {
    const article = document.createElement("article"); article.className = "response-inspector";
    article.append(textElement("h4", variant.candidate_id));
    const metrics = document.createElement("div"); metrics.className = "verdicts";
    for (const [name, passed] of [["Functional", variant.functional_pass], ["Format", variant.format_pass], ["Strict combined", variant.strict_pass]]) metrics.append(textElement("span", `${name}: ${passed ? "PASS" : "FAIL"}`, passed ? "verdict pass" : "verdict fail"));
    article.append(metrics, textElement("p", variant.format_reason, "measurement-note"));
    const failed = variant.cases.filter(c => c.verdict !== "passed");
    article.append(textElement("p", variant.cases.length ? `${variant.cases.length - failed.length}/${variant.cases.length} executable cases passed.` : "No executable cases ran: code extraction failed.", "measurement-note"));
    article.append(textElement("h4", "Raw model response"), textElement("pre", variant.raw_response, "response"));
    const extracted = document.createElement("details"); extracted.append(textElement("summary", "Extracted Python"), textElement("pre", variant.code || "No unambiguous function extracted.")); article.append(extracted);
    for (const c of failed) {
      const detail = document.createElement("details"); detail.open = true;
      detail.append(textElement("summary", `Case ${c.index + 1}: ${c.verdict.replaceAll("_", " ")}`),
        textElement("pre", `Input: ${JSON.stringify(c.input)}\n\nExpected: ${JSON.stringify(c.expected)}\n\nActual: ${c.actual.status === "returned" ? typedValue(c.actual.value) : JSON.stringify(c.actual)}`));
      article.append(detail);
    }
    if (variant.unmeasured_constraints.length) article.append(textElement("p", `Unmeasured constraints: ${variant.unmeasured_constraints.join(", ")}`, "hint"));
    const provenance = document.createElement("details"); provenance.append(textElement("summary", "Saved response and evaluation identity"), textElement("pre", JSON.stringify({run_id: variant.run_id, role: variant.role, ...variant.provenance, score_file_sha256: variant.score_file_sha256}, null, 2))); article.append(provenance);
    $("edit-response").append(article);
  }
  $("edit-response-provenance").textContent = "Saved scoring only. A pass means these recorded cases passed; it is not a general correctness guarantee.";
}
async function inspectTask(taskId) {
  const experimentId = currentData.id, candidateId = selectedEdit()?.candidate_id;
  if (!candidateId) return;
  const ticket = ++taskRequest; inspectedEditTask = taskId;
  experimentSelections.set(experimentId, {candidate: candidateId, task: taskId});
  $("candidate-trace-task").value = taskId; invalidateCandidateTrace();
  $("edit-response-panel").hidden = false;
  $("edit-response-title").textContent = `Loading saved evidence for ${taskId}…`;
  $("edit-response").replaceChildren(); $("edit-task-prompt").textContent = "";
  const result = await api("/api/experiment/task", {experiment_id: experimentId, candidate_id: candidateId, task_id: taskId});
  if (ticket !== taskRequest || currentData.id !== experimentId || selectedEdit()?.candidate_id !== candidateId) return;
  renderTaskComparison(result);
  $("edit-response-panel").scrollIntoView?.({block: "start"});
}
for (const id of ["candidate-trace-task", "candidate-capture-layers", "candidate-last-tokens"]) $(id).addEventListener("input", invalidateCandidateTrace);
$("candidate-capture-layers").addEventListener("input", () => { $("candidate-capture-layers").dataset.custom = "true"; });
$("candidate-trace-preview").addEventListener("click", () => guarded(async () => {
  const experimentId = currentData.id, candidateId = selectedEdit()?.candidate_id, taskId = $("candidate-trace-task").value;
  const specification = {capture_layers: parseLayers($("candidate-capture-layers").value) || "all", last_tokens: Number($("candidate-last-tokens").value)};
  invalidateCandidateTrace(); const revision = candidateTraceRevision;
  $("candidate-trace-preview").disabled = true;
  try {
    const plan = await api("/api/candidate-trace/preview", {experiment_id: experimentId, candidate_id: candidateId, task_id: taskId, specification});
    if (revision !== candidateTraceRevision || currentData.id !== experimentId || selectedEdit()?.candidate_id !== candidateId || $("candidate-trace-task").value !== taskId) return;
    candidateTracePlan = plan;
    $("candidate-trace-plan").hidden = false; $("candidate-trace-json").textContent = JSON.stringify(plan, null, 2);
    $("candidate-trace-note").textContent = `${plan.plan.sources.parent.candidate_id} → ${plan.plan.sources.candidate.candidate_id} · ${plan.plan.input_token_ids.length} identical prompt tokens · ${plan.note}`;
  } finally { $("candidate-trace-preview").disabled = busy || !selectedEdit()?.spec?.parent; }
}));
$("candidate-trace-start").addEventListener("click", () => guarded(async () => {
  if (!candidateTracePlan) return;
  const plan = candidateTracePlan; setBusy(true); notice("");
  try {
    const run = await api("/api/candidate-trace/start", {experiment_id: plan.experiment_id, candidate_id: plan.candidate_id, task_id: plan.task_id, specification: plan.specification, plan_token: plan.plan_token});
    invalidateCandidateTrace(); await loadRun(run.id); await history();
  } catch (error) { setBusy(false); throw error; }
}));
$("edit-start").addEventListener("click", () => guarded(async () => {
  const run = await api("/api/experiment/start", {id: currentRun});
  await loadRun(run.id); await history();
}));
$("format-start").addEventListener("click", () => guarded(async () => {
  const run = await api("/api/experiment/start", {id: currentRun});
  await loadRun(run.id); await history();
}));
$("format-open-edit").addEventListener("click", () => guarded(async () => {
  const id = currentData?.format_handoff?.edit_experiment_id;
  if (!/^[0-9a-f]{32}$/.test(id || "")) throw new Error("No valid saved weight-edit experiment is linked.");
  await loadRun(id); window.scrollTo({top: 0});
}));
function renderValidation(data) {
  const gate = data.generation_gate;
  $("validation-gate").textContent = gate.verified ? `Generation gate passed: ${gate.accounted_entries} saved entries accounted for.` : `Generation blocked: ${gate.error}`;
  const report = data.saved_evidence;
  $("validation-checks").textContent = report ? Object.entries(report.checks).map(([name, passed]) => `${name.replaceAll("_", " ")}: ${passed ? "passed" : "FAILED"}`).join(" · ") : "No saved-evidence validation report yet.";
  if (report) $("validation-scope").textContent = `${report.status}: ${report.scope} Recheck after changes to refresh this saved report.`;
  $("validation-outcomes").replaceChildren();
  for (const outcome of report?.outcomes || []) {
    const row = document.createElement("tr");
    for (const value of [outcome.case_id, String(outcome.strict_pass), String(outcome.lenient_pass), `${outcome.passed_cases} / ${outcome.executed_cases}`]) {
      const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
    }
    $("validation-outcomes").append(row);
  }
}
$("validation-recheck").addEventListener("click", () => guarded(async () => {
  renderValidation(await api("/api/validation/recheck", {}));
}));
$("resume").addEventListener("click", () => guarded(async () => {
  const result = await api("/api/resume", {id: currentRun});
  await loadRun(result.id); await history();
}));
$("export").addEventListener("click", () => {
  if (!currentData) return;
  const copy = structuredClone(currentData);
  for (const model of Object.values(copy.config.models)) delete model.path;
  for (const model of Object.values(copy.config.models)) delete model.adapter_path;
  if (copy.config.locate) delete copy.config.locate.adapter_path;
  if (copy.experiment_plan) for (const key of ["original_adapter_path", "edited_adapter_path", "artifacts_dir", "manifest_path"]) delete copy.experiment_plan[key];
  if (copy.experiment) {
    delete copy.experiment.best_adapter_path;
    if (copy.experiment.direction_provenance) delete copy.experiment.direction_provenance.path;
    for (const candidate of copy.experiment.ledger || []) {
      delete candidate.adapter_path;
      for (const cell of candidate.cells || []) delete cell.response_path;
    }
    for (const cell of copy.experiment.cells || []) delete cell.response_path;
    for (const cell of copy.experiment.fresh_verification?.cells || []) delete cell.response_path;
  }
  for (const source of Object.values(copy.trace?.plan?.sources || {})) delete source.path;
  const url = URL.createObjectURL(new Blob([JSON.stringify(copy, null, 2)], {type: "application/json"}));
  const a = document.createElement("a"); a.href = url; a.download = `comparison-${copy.id}.json`; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "s") { event.preventDefault(); guarded(save); }
});
window.addEventListener("beforeunload", event => { if (dirty) { event.preventDefault(); event.returnValue = ""; } });
async function tick() {
  if (polling) return;
  polling = true;
  try {
    const data = await api("/api/task");
    if (data.version !== version) {
      if (!dirty) applyTask(data); else $("conflict").hidden = false;
    }
    if (currentRun) {
      const run = await api(`/api/runs/${currentRun}`);
      if (run.id !== currentRun) return;
      const wasBusy = busy;
      if (JSON.stringify(run) !== JSON.stringify(currentData)) renderRun(run);
      if (wasBusy && run.status !== "running") { await history(); renderValidation(await api("/api/validation")); }
    }
  } catch (error) { notice(error.message); }
  finally { polling = false; }
}
guarded(async () => { await loadConfig(); await loadTask(); await history(); renderValidation(await api("/api/validation")); setInterval(tick, 2500); });
