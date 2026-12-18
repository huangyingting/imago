import { ArrowRight } from "lucide-react";

import type { ComposerTranslate } from "../text";

export interface PipelineFlowStep {
  id: string;
  label: string;
  active: boolean;
  detail?: string;
}

export function PipelineFlow({ steps, onSelect, text }: {
  steps: PipelineFlowStep[];
  onSelect: (id: string) => void;
  text: ComposerTranslate;
}) {
  return (
    <nav className="pipeline-flow" aria-label={text("Processing flow")}>
      {steps.map((step, index) => (
        <div className="pipeline-flow__step" key={step.id}>
          <button type="button" data-active={step.active} onClick={() => onSelect(step.id)} title={step.detail} aria-label={step.detail ? `${text(step.label)}: ${step.detail}` : text(step.label)}>
            <span>{index + 1}</span><strong>{text(step.label)}</strong>
          </button>
          {index < steps.length - 1 && <ArrowRight size={12} aria-hidden="true" />}
        </div>
      ))}
    </nav>
  );
}
