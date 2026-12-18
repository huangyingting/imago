import { useState } from "react";

import type { GenerationPlanPreview } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { PipelineGraph, portLabel, stageLabel } from "./PipelineGraph";

export function ProgramPanel({ plan, busy, error, onSelect, text: c }: {
  plan: GenerationPlanPreview | null;
  busy: boolean;
  error?: string | null;
  onSelect: (stage: string) => void;
  text: ComposerTranslate;
}) {
  const [selected, setSelected] = useState<string>();
  const graph = plan?.program_graph ?? plan?.finish_graph;
  const node = graph?.nodes.find((item) => item.stage === selected);
  const outputs = graph?.nodes.filter((item) => Object.values(item.inputs).some((ref) => ref.node === node?.id)) ?? [];
  return <section className="program-panel" aria-label={c("Processing flow")}>
    <header className="program-panel__header"><h2>{c("Processing flow")}</h2><small>{busy ? c("Updating plan…") : plan ? c("Live plan") : c("Not previewed")}</small></header>
    {error && <p className="program-panel__error" role="alert">{error}</p>}
    {plan ? <PipelineGraph program={plan.program_graph} render={plan.render_graph} finish={plan.finish_graph} stages={plan.finish} selected={selected} onSelect={(stage) => { setSelected(stage); onSelect(stage); }} text={c} /> : <p className="program-panel__empty">{c("Change a setting to preview the flow.")}</p>}
    {node && <div className="program-panel__selection"><strong>{c(stageLabel(node.stage))}</strong><dl><div><dt>{c("Inputs")}</dt><dd>{Object.entries(node.inputs).map(([name, ref]) => `${c(portLabel(name))}: ${ref.node === "input" ? c(portLabel(ref.port)) : c(stageLabel(graph?.nodes.find((item) => item.id === ref.node)?.stage ?? ref.node))}`).join(", ") || c("None")}</dd></div><div><dt>{c("Outputs")}</dt><dd>{outputs.map((item) => c(stageLabel(item.stage))).join(", ") || c("Final image")}</dd></div></dl></div>}
  </section>;
}
