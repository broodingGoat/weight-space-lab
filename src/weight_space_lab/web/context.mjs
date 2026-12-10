// Saved evidence only: selectors shown here never execute an intervention.
export function renderContext({node, detail, table, button}, container, project, navigate, focusId) {
  container.append(node("h2", "Candidate finding"), node("p", "Follow the saved evidence from a measured intervention to a target, then to the edit that tested it. Selecting a target below only inspects its recorded scope; it does not edit weights or start a run.", "hint"));
  const context = project.context;
  if (!context) {
    container.append(node("p", "No earlier investigations attached. Use lab attach-evidence with a pinned evidence descriptor to add saved candidate-finding results."));
    return;
  }
  container.append(node("p", "Summaries are authored interpretations. Tables and source records are copied from hash-checked saved evidence. Functional recovery and other objectives remain separate investigations.", "hint"));
  const contents = node("nav");
  contents.setAttribute("aria-label", "Saved investigations");
  for (const investigation of context.investigations) {
    contents.append(button(investigation.title, () => navigate("Probes", investigation.id)));
  }
  container.append(contents);
  for (const investigation of context.investigations) {
    const section = node("article", "", "investigation-card");
    section.id = `investigation-${investigation.id}`;
    section.append(node("h3", investigation.title), node("p", investigation.purpose), node("p", investigation.scope, "hint"), node("p", investigation.conclusion));
    const caveats = node("ul", "", "warnings");
    for (const caveat of investigation.caveats) caveats.append(node("li", caveat));
    section.append(caveats);
    const inspected = node("div");
    for (const [tableIndex, savedTable] of investigation.tables.entries()) {
      section.append(node("h4", savedTable.title));
      const headings = savedTable.columns.map(column => column.label);
      const rows = savedTable.rows.map((row, index) => {
        const cells = row.map(display);
        const sourceRecord = savedTable.target ? at(JSON.parse(context.sources[savedTable.source_id].content), savedTable.pointer)[index] : null;
        const targetLayers = savedTable.target?.layers ? at(sourceRecord, savedTable.target.layers) : null;
        const hasTarget = Number.isInteger(targetLayers) && targetLayers >= 0 || Array.isArray(targetLayers) && targetLayers.length > 0 && targetLayers.every(layer => Number.isInteger(layer) && layer >= 0);
        if (savedTable.target && !hasTarget) cells.push("No edited layers · reference control", "No intervention target");
        if (hasTarget) cells.push(button("Inspect target", () => {
          const source = context.sources[savedTable.source_id];
          const raw = at(JSON.parse(source.content), savedTable.pointer)[index];
          const selector = {};
          for (const [name, pointer] of Object.entries(savedTable.target)) {
            const value = at(raw, pointer);
            selector[name] = name === "layers" && !Array.isArray(value) ? [value]
              : name === "projections" && typeof value === "string" ? [value] : value;
          }
          const selected = detail("Selector and source record", {selector, source: source.path, source_sha256: source.sha256, pointer: `${savedTable.pointer}/${index}`, record: raw});
          selected.open = true;
          inspected.replaceChildren(node("h4", "Recorded target scope"),
            node("p", "This is an inspection target, not a proven faulty module or an executable edit specification. A null projection list means the recorded broader scope. Choose an edit operator and validate behavior in a separate experiment.", "hint"),
            selected, button("Draft an intervention from this target", () => navigate("Draft", {
              investigation_id: investigation.id, table_index: tableIndex, row_index: index,
            })));
          inspected.scrollIntoView?.({block: "nearest"});
        }));
        if (hasTarget) cells.push(button("Draft from target", () => navigate("Draft", {
          investigation_id: investigation.id, table_index: tableIndex, row_index: index,
        })));
        return cells;
      });
      if (savedTable.target) headings.push("Target", "Next intervention");
      section.append(table(headings, rows));
      section.append(node("p", `Source: ${context.sources[savedTable.source_id].path} #${savedTable.pointer}`, "hint"));
    }
    section.append(inspected, node("h4", "Edits connected to this investigation"));
    for (const candidate of project.candidates) {
      const note = context.candidates[candidate.id];
      if (!note?.motivation_ids.includes(investigation.id)) continue;
      section.append(button(`View intervention: ${candidate.label}`, () => navigate("Interventions", candidate.id)), node("p", note.outcome));
    }
    for (const sourceId of investigation.source_ids) section.append(sourceDetail(detail, context.sources[sourceId]));
    container.append(section);
  }
  if (focusId) document.getElementById(`investigation-${focusId}`)?.scrollIntoView?.({block: "start"});
}

function display(value) {
  if (value === null) return "Not specified";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function at(value, pointer) {
  return pointer ? pointer.slice(1).split("/").reduce((item, key) => item[key.replaceAll("~1", "/").replaceAll("~0", "~")], value) : value;
}

export function sourceDetail(detail, source) {
  if (source.kind === "text") {
    const element = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = `Exact saved program: ${source.path}`;
    const identity = document.createElement("p");
    identity.textContent = `SHA-256: ${source.sha256} · Displayed as text; never executed here.`;
    const program = document.createElement("pre");
    program.textContent = source.content;
    element.append(summary, identity, program);
    return element;
  }
  return detail(`Original source: ${source.path}`, {sha256: source.sha256,
    content: JSON.parse(source.content)});
}

export function renderChange({node, detail, button}, container, project, candidate, navigate, includeSpecification = false) {
  const note = project.context?.candidates[candidate.id];
  const parent = project.candidates.find(item => item.id === candidate.parent_id);
  container.append(node("h4", "What changed in this candidate"), node("p", `Parent: ${parent?.label || candidate.parent_id || "Reference / starting artifact"}`));
  if (note) container.append(node("p", `${note.operator}: ${note.summary}`), node("p", note.magnitude), node("p", `Recorded outcome: ${note.outcome}`, "hint"));
  else container.append(node("p", "No authored change summary attached. Inspect the exact recorded specification and parent identity below.", "hint"));
  container.append(node("p", "This adapter change applies across its task responses; it was not a separate edit for this task.", "hint"));
  container.append(button(`Compare outcomes: ${candidate.label}`, () => navigate("Compare", candidate.id)));
  if (includeSpecification) {
    const spec = detail("Exact recorded edit specification and artifact identity", {candidate_id: candidate.id, parent_id: candidate.parent_id,
      weight_sha256: candidate.weight_sha256, specification: candidate.specification});
    spec.open = true;
    container.append(spec);
    if (!candidate.specification) container.append(node("p", "No tensor-edit specification was recorded for this anchor or checkpoint rollback."));
    for (const sourceId of note?.source_ids || []) container.append(sourceDetail(detail, project.context.sources[sourceId]));
  } else container.append(button(`View exact intervention: ${candidate.label}`, () => navigate("Interventions", candidate.id)));
  for (const id of note?.motivation_ids || []) {
    const investigation = project.context.investigations.find(item => item.id === id);
    container.append(button(`Motivating evidence: ${investigation.title}`, () => navigate("Probes", id)));
  }
}
