import {node, button, detail} from "./views.mjs";

export const factId = id => `fact-${id}`;
let helpSequence = 0;

export function evidenceLink(id) {
  const link = node("a", `Evidence: ${id}`, "evidence-link");
  link.href = "#" + encodeURIComponent(factId(id));
  return link;
}

export function metricHeader(job, key, label) {
  const metric = job.explanation?.glossary[key];
  if (!metric) return label || key;
  const wrapper = node("div");
  const help = node("div", `${metric.definition} ${metric.reading}`, "metric-inline-help");
  help.id = `metric-inline-${++helpSequence}`;
  help.hidden = true;
  const term = button((label || metric.label) + " ⓘ", () => {
    help.hidden = !help.hidden;
    term.setAttribute("aria-expanded", String(!help.hidden));
  });
  term.title = `${metric.definition} ${metric.reading}`;
  term.setAttribute("aria-label", `${label || metric.label}: ${metric.definition} Click for how to read it.`);
  term.setAttribute("aria-expanded", "false");
  term.setAttribute("aria-controls", help.id);
  wrapper.append(term, help);
  return wrapper;
}

export function renderReadingGuide(container, job) {
  const explanation = job.explanation;
  if (!explanation) return;
  const lead = node("article", "", "takeaway-card");
  lead.append(node("p", "WHAT THE EVIDENCE SAYS", "eyebrow"), node("h2", explanation.takeaway),
    node("p", "These are screening measurements. Complete-answer coding, closing fences and privacy capability retention have not been established by this probe run.", "hint"));
  for (const card of explanation.cards) {
    const article = node("div", "", "finding");
    article.append(node("h3", card.title), node("p", card.text));
    for (const id of card.evidence_ids) article.append(evidenceLink(id));
    lead.append(article);
  }
  lead.append(node("p", `Next decision: ${explanation.next_step}`));
  container.append(lead);
  const source = job.description;
  const purpose = node("section", "", "reading-guide");
  purpose.id = factId("design");
  purpose.append(node("h3", "Experiment purpose and hypothesis"));
  if (source) {
    const metadata = source.definition.experiment;
    purpose.append(node("p", `Project: ${source.project.title}`), node("p", `Project goal: ${source.project.goal}`),
      node("p", `Experiment purpose: ${metadata.goal}`), node("p", `Question: ${metadata.question}`),
      node("p", `Explanatory hypothesis: ${metadata.hypothesis}`),
      node("p", `Source: ${source.descriptor_name}, linked to ${source.project_descriptor_name}. This TOML describes the experiment and reading guide; the exact tested model prompts and thresholds are in the frozen JSON execution plan. The guide was attached after the run.`, "hint"),
      detail("TOML reading guide and source identities", {experiment_toml: source.descriptor_toml,
        experiment_sha256: source.descriptor_sha256, project_sha256: source.project_descriptor_sha256, executed_plan_sha256: job.plan_sha256}));
  } else purpose.append(node("p", job.configuration.goal || job.title), node("p", "No TOML reading guide is attached. The frozen execution plan is the source for this page.", "hint"));
  purpose.append(node("h3", "What the prompt contexts mean"));
  const list = node("ul", "", "context-guide");
  for (const [id, context] of Object.entries(explanation.contexts)) {
    const item = node("li");
    item.append(node("strong", `${id} — ${context.label}. `), node("span", context.description),
      node("p", `Expected behavior: ${context.expected}`), node("p", context.threshold_note, "hint"));
    list.append(item);
  }
  purpose.append(list, node("h3", "How to read the margins and first-token winner"),
    node("p", `Here the margin compares ${JSON.stringify(job.configuration.target_token || "the target token")} with ${JSON.stringify(job.configuration.reference_token || "the reference token")}. Positive favors the target over that reference; negative favors the reference. It is a log-probability difference, not a percentage.`),
    node("p", "Mean margin averages the prompts. Minimum margin is the weakest prompt. Illustrative example: +9 and −1 average to +4, but the minimum is −1; that fails a rule requiring every prompt to reach +3."),
    node("p", "Argmax means the token with the largest score across the whole vocabulary—the greedy first-token winner. Beating def alone does not guarantee a fence wins: another token, such as from, could beat both. A first-token win still does not establish a correct complete answer."));
  container.append(purpose);
}

export function renderReferenceGuide(container, job) {
  const list = node("ul", "", "context-guide");
  for (const [id, reference] of Object.entries(job.explanation?.references || {})) {
    const item = node("li");
    item.append(node("strong", `${reference.label} (${id}): `), node("span", reference.description));
    list.append(item);
  }
  container.append(node("p", "These rows compare different reference model/adapter configurations on the same prompt contexts. They are anchors for interpreting interventions, not different task sets.", "hint"), list);
}

export function renderGlossary(container, job) {
  if (!job.explanation) return;
  const glossary = node("details");
  glossary.id = "metric-definitions";
  glossary.append(node("summary", "Metric definitions and how to read them"));
  for (const [key, metric] of Object.entries(job.explanation.glossary)) {
    const definition = node("section");
    definition.id = `metric-${key}`;
    definition.append(node("h4", metric.label), node("p", metric.definition), node("p", metric.reading, "hint"));
    glossary.append(definition);
  }
  container.append(glossary);
}

function commentary(container, saved) {
  container.append(node("h3", "Independent AI commentary"),
    node("p", `${saved.model} · ${saved.stale ? "STALE: evidence has changed" : "Matches this evidence snapshot"}`, "hint"),
    node("p", "Fresh context avoids prior-chat carry-over; it does not guarantee unbiased or correct conclusions. Citations identify supplied facts, not a proof of the interpretation.", "hint"));
  const warnings = saved.review_warnings || [];
  if (warnings.length) {
    const list = node("ul", "", "warnings");
    for (const warning of warnings) list.append(node("li", warning));
    container.append(node("strong", "AI wording flagged for review. Use the measured takeaway above for the experiment's status."), list);
  }
  const prose = warnings.length ? node("details") : node("div");
  if (warnings.length) prose.append(node("summary", "Inspect the unverified AI commentary"));
  for (const claim of [saved.commentary.takeaway, ...saved.commentary.findings, saved.commentary.next_step]) {
    const card = node("article", "", "finding");
    card.append(node("p", claim.text));
    for (const id of claim.evidence_ids) card.append(evidenceLink(id));
    prose.append(card);
  }
  const limitations = node("ul");
  for (const text of saved.commentary.limitations) limitations.append(node("li", text));
  prose.append(limitations);
  container.append(prose, detail("Interpretation identity, usage and citation checks", saved));
}

export function renderInterpreter(container, job, api, active = () => true) {
  const section = node("section", "", "interpretation-panel");
  section.append(node("h3", "Optional independent result interpretation"),
    node("p", "This is separate from experiment execution. Only the structured evidence packet goes to a fresh local request; previous chats, programmer answers, model code and raw preservation examples are excluded.", "hint"));
  const state = job.interpretation;
  if (!state) return;
  section.append(node("p", `${state.reason}. Model: ${state.model || "not configured"}. Attempts: ${state.attempts_used}/${state.max_calls_per_job ?? "unconfigured"}.`, "hint"));
  const output = node("div");
  if (state.latest) commentary(output, state.latest);
  const previewArea = node("div");
  const status = node("p", "", "hint");
  status.setAttribute("role", "status");
  let prepared = null;
  const prepare = button("Preview independent interpretation request", async () => {
    prepare.disabled = true;
    run.disabled = true;
    status.textContent = "Preparing a fresh evidence-only request…";
    try {
      const value = await api("preview", {});
      if (!active()) return;
      prepared = value;
      previewArea.replaceChildren(node("p", `${value.model} · ${value.endpoint} · ${value.input_bytes} request bytes`),
        node("p", value.isolation), node("p", value.limitations, "hint"), detail("Exact request and evidence snapshot", value));
      status.textContent = "Review the request. Generating commentary does not start the experiment or change eligibility.";
      run.disabled = false;
    } catch (error) {
      if (active()) status.textContent = error.message;
    } finally { prepare.disabled = false; }
  });
  const run = button("Generate independent commentary", async () => {
    if (!prepared) return;
    run.disabled = true;
    prepare.disabled = true;
    status.textContent = "Interpreting the evidence in a fresh local context…";
    try {
      const value = await api("run", {plan_token: prepared.plan_token});
      if (!active()) return;
      output.replaceChildren();
      commentary(output, value);
      prepared = null;
      status.textContent = "Commentary saved separately. No candidate selection, weights or experiment results were changed.";
    } catch (error) {
      if (active()) status.textContent = error.message + " No automatic retry.";
    } finally { prepare.disabled = false; }
  });
  prepare.disabled = !state.available || !api;
  run.disabled = true;
  section.append(prepare, run, status, previewArea, output);
  container.append(section);
}
