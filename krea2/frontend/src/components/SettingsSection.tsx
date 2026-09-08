import { ChevronDown } from "lucide-react";
import type { ReactNode } from "react";

import { Tooltip } from "./Tooltip";

const SECTION_ORDER: Record<string, number> = {
  "settings-upscale": 0,
  "settings-model": 1,
  "settings-sampling": 2,
  "settings-style": 3,
  "settings-image": 4,
  "settings-character": 5,
  "settings-human": 6,
  "settings-identity": 7,
  "settings-negative": 8,
  "settings-delivery": 9,
  "settings-blend": 10,
};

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
      style={{ order: SECTION_ORDER[id] }}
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
              <small>{summary}</small>
            </span>
            <ChevronDown size={15} aria-hidden="true" />
          </button>
        </Tooltip>
      </h3>
      <div id={`${id}-content`} hidden={!open} className="settings-section__body">
        {open && children}
      </div>
    </section>
  );
}
