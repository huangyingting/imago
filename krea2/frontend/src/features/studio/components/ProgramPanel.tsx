import { useState } from "react";

import type { GenerationPlanPreview, ModelCatalogEntry } from "../../../types/api";
import { api, errorMessage } from "../../../lib/api";
import type { ComposerTranslate } from "../text";
import { PipelineGraph } from "./PipelineGraph";

export function ProgramPanel({ plan, busy, error, model, onSelect, text: c }: {
  plan: GenerationPlanPreview | null;
  busy: boolean;
  error?: string | null;
  model?: string;
  onSelect: (stage: string) => void;
  text: ComposerTranslate;
}) {
  const [selected, setSelected] = useState<string>();
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [catalog, setCatalog] = useState<{ root: string; models: ModelCatalogEntry[] }>();
  const [catalogError, setCatalogError] = useState<string>();
  const openCatalog = async () => {
    setCatalogOpen(!catalogOpen);
    if (catalog || catalogOpen) return;
    try { setCatalog(await api.models()); } catch (error) { setCatalogError(errorMessage(error)); }
  };
  const graph = plan?.program_graph ?? plan?.finish_graph;
  const node = graph?.nodes.find((item) => item.stage === selected);
  const outputs = graph?.nodes.filter((item) => Object.values(item.inputs).some((ref) => ref.node === node?.id)) ?? [];
  return <section className="program-panel" aria-label={c("Program")}>
    <header className="program-panel__header"><div><span>{c("Studio")}</span><h2>{c("Program")}</h2></div><div className="program-panel__actions"><small>{busy ? c("Updating plan…") : plan ? c("Live plan") : c("Not previewed")}</small><button type="button" className="button button--secondary" aria-expanded={catalogOpen} aria-controls="program-model-catalog" onClick={() => void openCatalog()}>{c("Model library")}</button></div></header>
    {error && <p className="program-panel__error" role="alert">{error}</p>}
    {catalogOpen && <div id="program-model-catalog" className="program-panel__catalog">
      {catalogError && <p className="program-panel__error" role="alert">{catalogError}</p>}
      {catalog && <><p>{catalog.root}</p><ul>{catalog.models.map((entry) => <li key={entry.id} data-selected={entry.model === model}><strong>{entry.name}</strong><span>{entry.selectable ? c("Available") : entry.installed ? c("Installed") : c("Missing assets")}</span>{entry.missing.length > 0 && <small>{entry.missing.join(", ")}</small>}{entry.license.id && <small>{entry.license.id}</small>}</li>)}</ul></>}
    </div>}
    {plan ? <PipelineGraph program={plan.program_graph} render={plan.render_graph} finish={plan.finish_graph} stages={plan.finish} selected={selected} onSelect={(stage) => { setSelected(stage); onSelect(stage); }} text={c} /> : <p className="program-panel__empty">{c("Change a setting or select Plan details to preview the program.")}</p>}
    {node && <div className="program-panel__selection"><strong>{selected}</strong><dl><div><dt>{c("Inputs")}</dt><dd>{Object.entries(node.inputs).map(([name, ref]) => `${name}: ${ref.node === "input" ? ref.port : ref.node}`).join(", ") || c("None")}</dd></div><div><dt>{c("Outputs")}</dt><dd>{outputs.map((item) => item.stage).join(", ") || c("Final image")}</dd></div></dl></div>}
  </section>;
}
