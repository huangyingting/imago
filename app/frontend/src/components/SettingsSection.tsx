import { ChevronDown } from "lucide-react";
import type { ReactNode } from "react";

import { STUDIO_SECTION_ORDER } from "../features/studio/domain/sections";
import { Tooltip } from "./Tooltip";

interface SettingsSectionProps {
  id: string;
  title: string;
  summary: string;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}

export function SettingsSection({
  id,
  title,
  summary,
  open,
  onToggle,
  children,
}: SettingsSectionProps) {
  return (
    <section
      id={id}
      className="settings-section"
      aria-labelledby={`${id}-heading`}
      style={{ order: STUDIO_SECTION_ORDER[id] }}
    >
      <h3 id={`${id}-heading`}>
        <Tooltip label={summary} placement="left">
          <button
            type="button"
            className="settings-section__toggle"
            aria-expanded={open}
            aria-controls={`${id}-content`}
            onClick={onToggle}
          >
            <span className="settings-section__title">
              <span>{title}</span>
              <small className="u-truncate">{summary}</small>
            </span>
            <ChevronDown size={15} className="surface-disclosure__chevron" aria-hidden="true" />
          </button>
        </Tooltip>
      </h3>
      <div id={`${id}-content`} hidden={!open} className="settings-section__body">
        {open && children}
      </div>
    </section>
  );
}
