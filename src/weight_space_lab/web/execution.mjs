import {node, table} from "./views.mjs";

const verdict = value => value === true ? "PASS" : value === false ? "FAIL" : "Unmeasured";
const label = condition => condition.replace("base-", "Base · ").replace("v1-", "V1 · ").replaceAll("_", " ");

export function renderExecutions(container, jobs, open) {
  container.replaceChildren();
  for (const job of jobs) {
    if (job.status === "stale") {
      const item = node("section", "", "read-only");
      item.append(node("strong", `${job.title} · stale`), node("p", job.reason, "hint"));
      container.append(item);
      continue;
    }
    const button = node("button", job.title, "text-button");
    button.addEventListener("click", () => open(job.id));
    container.append(button);
  }
  if (!jobs.length) container.append(node("p", "No paired executions prepared. Use lab execution prepare EXECUTION.toml.", "hint"));
}

export function renderExecution(container, value, write, refresh, active = () => true) {
  container.replaceChildren(node("h2", "Paired results"),
    node("p", `${value.run.status} · ${value.counts.logical_cases} tasks · ${value.counts.planned_answers} planned answers · ${value.counts.oracle_applications} oracle applications`));
  for (const warning of value.warnings) container.append(node("p", warning, "hint"));
  const controls = node("section");
  const feedback = node("p", "Preview freezes the start request; viewing this page does not execute it.", "hint");
  const preview = node("button", "Preview execution");
  const reload = node("button", "Refresh results");
  reload.addEventListener("click", refresh);
  preview.addEventListener("click", async () => {
    preview.disabled = true;
    try {
      const plan = await write("preview", {});
      if (!active()) return;
      feedback.textContent = `${plan.counts.planned_answers} answers; at most ${plan.budget.max_generation_attempts} attempts, ${plan.budget.max_gpu_minutes} cumulative GPU-job minutes.`;
      const operation = value.run.status === "running" ? "cancel" : ["failed", "cancelled", "interrupted"].includes(value.run.status) ? "resume" : "start";
      const start = node("button", `${operation[0].toUpperCase() + operation.slice(1)} prepared execution`);
      start.disabled = value.run.status === "complete";
      start.addEventListener("click", async () => {
        start.disabled = true;
        try {
          await write(operation, {plan_token: plan.plan_token});
          if (active()) await refresh();
        } catch (error) {
          if (active()) feedback.textContent = error.message;
          start.disabled = false;
        }
      });
      controls.replaceChildren(preview, reload, feedback, start);
    } catch (error) {
      if (active()) feedback.textContent = error.message;
    } finally { preview.disabled = false; }
  });
  controls.append(preview, reload, feedback);
  container.append(controls);
  if (value.summary?.length) container.append(table(["Split", "Condition", "Privacy passes", "Functional passes"],
    value.summary.map(row => [row.split, label(row.condition),
      `${row.privacy.passed}/${row.privacy.measured} measured (${row.tasks} planned)`,
      `${row.functional.passed}/${row.functional.measured} measured (${row.tasks} planned)`])));
  const conditions = Object.keys(value.rows[0]?.conditions || {});
  const rows = value.rows.map(row => [row.case_id, row.split, ...conditions.map(condition => {
    const cell = row.conditions[condition];
    const details = node("details");
    details.append(node("summary", `Privacy ${verdict(cell.privacy_pass)} · Function ${verdict(cell.functional_pass)}`),
      node("p", `Strict: privacy ${verdict(cell.privacy_strict_pass)} · function ${verdict(cell.functional_strict_pass)} · ${cell.status}`),
      node("pre", cell.raw_response ?? "No saved answer"));
    return details;
  })]);
  container.append(table(["Task", "Named split", ...conditions.map(label)], rows));
}
