import {node, button, table, detail} from "./views.mjs";
import {factId, metricHeader, renderReadingGuide, renderReferenceGuide, renderGlossary, renderInterpreter} from "./reading-guide.mjs";

export function renderProbeJobs(container, jobs, openJob) {
  container.replaceChildren();
  for (const job of jobs) {
    const card = node("article", "", "project-card");
    card.append(node("p", `TEACHER-FORCED PROBE · ${job.status}`, "eyebrow"),
      button(job.title, () => openJob(job.id)), node("p", "No generated answers or persistent weight edits.", "hint"));
    container.append(card);
  }
  if (!jobs.length) container.append(node("p", "No probe jobs indexed in this workspace.", "hint"));
}

export function renderProbeJob(container, job, refresh, interpret = null, active = () => true) {
  container.replaceChildren();
  renderReadingGuide(container, job);
  renderInterpreter(container, job, interpret, active);
  container.append(node("h2", `Probe status: ${job.status}`),
    node("p", job.progress?.stage || "Prepared; no progress recorded."), button("Refresh probe results", refresh),
    node("p", job.state_scope, "hint"));
  if (job.error) container.append(node("pre", job.error, "fail"));
  container.append(node("p", "Margins and teacher-forced losses are proxies, not strict or functional test passes.", "hint"));
  if (job.result) {
    container.append(node("h3", "Anchor margins"), table(["Reference model / adapter", "Prompt context",
      metricHeader(job, "mean_margin"), metricHeader(job, "min_margin"), metricHeader(job, "fence_argmaxes")],
      Object.entries(job.result.anchors).flatMap(([anchor, contexts]) => Object.entries(contexts).map(([context, score]) => {
        const reference = node("span", job.explanation?.references[anchor]?.label || anchor);
        reference.id = factId(`anchor:${anchor}:${context}`);
        return [reference, `${context}: ${job.explanation?.contexts[context]?.label || context}`, score.mean_margin.toFixed(3), score.min_margin.toFixed(3), `${score.fence_argmaxes} / ${job.task_count}`];
      }))));
    renderReferenceGuide(container, job);
    const preservation = detail("Preservation anchor losses and ratio validity", {losses: job.result.preservation_anchors,
      denominator: job.result.preservation_denominator, ratio_valid: job.result.preservation_ratio_valid});
    preservation.id = factId("preservation");
    container.append(preservation, node("h3", "Ready for next-stage review"),
      node("p", job.result.declared_phase_B_candidates.length
        ? `${job.result.declared_phase_B_candidates.join(", ")} met the screening criteria. Review this candidate before approving a separate complete-answer confirmation run.`
        : "No candidate met every frozen screening criterion. There is no automatically approved next run."),
      node("p", "Eligibility is a proposed next test, not a confirmed coding repair. This page does not start Phase B.", "hint"));
  }
  container.append(node("h3", `${job.screen.length} completed intervention screens`));
  container.append(table(["Intervention", metricHeader(job, "mean_margin", "C1 mean / minimum"), metricHeader(job, "fence_argmaxes", "C1 fence first-token wins"),
    metricHeader(job, "max_margin", "C2 maximum"), metricHeader(job, "max_margin", "C3 maximum"), metricHeader(job, "instruction_criteria"),
    metricHeader(job, "retained_loss_advantage"), metricHeader(job, "update_energy"), metricHeader(job, "eligible")],
    job.screen.map(row => {
      const candidate = node("span", row.id);
      candidate.id = factId("screen:" + row.id);
      return [candidate, `${row.summary.C1.mean_margin.toFixed(3)} / ${row.summary.C1.min_margin.toFixed(3)}`,
      `${row.summary.C1.fence_argmaxes} / ${job.task_count}`, row.summary.C2.max_margin.toFixed(3), row.summary.C3.max_margin.toFixed(3),
      row.instruction_eligible ? "Pass" : "Fail", row.retained_loss_advantage === null ? "Unmeasured / undefined" : `${(100 * row.retained_loss_advantage).toFixed(2)}%`,
      `${(100 * row.fraction_of_adapter_retained).toFixed(2)}%`, row.eligible ? "Meets screen; confirmation pending" : "Does not meet every criterion"];
    })));
  container.append(node("p", "Update energy measures magnitude. Retained loss advantage measures the preserved reduction in target-token loss on the designated preservation development rows. Neither is a capability or privacy guarantee.", "hint"),
    detail("Frozen thresholds and schedule", job.configuration), detail("Preservation development split provenance", job.preservation_split),
    node("p", `Frozen plan SHA-256: ${job.plan_sha256}`, "hint"));
  if (job.mechanisms) {
    container.append(node("h3", "A2: instruction separation across layers"),
      node("p", "A unit direction was fitted from the base model’s six C1–C2 prompt pairs, then reused on the adapted variants. Ratios show paired separation relative to base; these are in-sample activation measurements, not probabilities or causal fault scores.", "hint"),
      table(["Layer", metricHeader(job, "base_separation"), metricHeader(job, "separation_ratio", "Final / base"), metricHeader(job, "separation_ratio", "Incumbent / base")],
        Object.entries(job.mechanisms.instruction_separation).map(([layer, row]) => {
          const label = node("span", layer);
          label.id = factId("separation:" + layer);
          return row.valid_direction
            ? [label, row.variants.base.mean_separation.toFixed(3), row.variants.final.ratio_to_base.toFixed(3), row.variants.incumbent.ratio_to_base.toFixed(3)]
            : [label, "Degenerate direction", "Unmeasured", "Unmeasured"];
        })));
    const changes = [...job.mechanisms.component_changes].sort((a, b) => Math.abs(b.difference) - Math.abs(a.difference));
    container.append(node("h3", "Largest changes in direct fence-versus-def readout contributions"),
      node("p", "Observational contributions use each forward’s final RMS factor. A contribution change can reflect downstream normalization as well as the component itself. Base patches and these readouts do not prove defective local weights.", "hint"),
      table(["Variant", "Layer", "Component", metricHeader(job, "contribution", "Base mean"), metricHeader(job, "contribution", "Adapted mean"),
        metricHeader(job, "difference"), "Descriptive category"], changes.slice(0, 12).map(row => {
        const reference = node("span", job.explanation?.references[row.variant]?.label || row.variant);
        reference.id = factId("component:" + job.mechanisms.component_changes.indexOf(row));
        return [reference, row.layer, row.kind, row.base_mean_contribution.toFixed(3), row.adapted_mean_contribution.toFixed(3), row.difference.toFixed(3), row.description];
      })), detail("All A2 directions, component contributions and reconstruction checks", job.mechanisms));
  }
  if (job.result) {
    const controls = detail("Controls, declared candidates and unverified claims", job.result);
    controls.id = factId("controls");
    container.append(controls);
  }
  renderGlossary(container, job);
}
