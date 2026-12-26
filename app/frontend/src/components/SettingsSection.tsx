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
      className="settings-section border-0 overflow-hidden bg-transparent rounded-none"
      aria-labelledby={`${id}-heading`}
      style={{ order: STUDIO_SECTION_ORDER[id] }}
    >
      <h3 id={`${id}-heading`}>
        <Tooltip label={summary} placement="left">
          <button
            type="button"
            className="settings-section__toggle flex items-center gap-2.5 w-full py-[7px] px-2 bg-transparent border-0 text-ink text-left cursor-pointer hover:text-accent"
            aria-expanded={open}
            aria-controls={`${id}-content`}
            onClick={onToggle}
          >
            <span className="settings-section__title">
              <span>{title}</span>
              <small className="u-truncate text-muted text-2xs font-normal">{summary}</small>
            </span>
            <ChevronDown size={15} className="surface-disclosure__chevron" aria-hidden="true" />
          </button>
        </Tooltip>
      </h3>
      <div id={`${id}-content`} hidden={!open} className="pt-1 px-2 pb-2">
        {open && children}
      </div>
    </section>
  );
}
