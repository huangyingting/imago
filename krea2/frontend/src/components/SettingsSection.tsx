import { ChevronDown } from "lucide-react";
import type { ReactNode } from "react";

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
    <section className="settings-section" aria-labelledby={`${id}-heading`}>
      <h3 id={`${id}-heading`}>
        <button
          type="button"
          className="settings-section__toggle"
          aria-expanded={open}
          aria-controls={`${id}-content`}
          onClick={onToggle}
        >
          <span className="settings-section__title">
            <span>{title}</span>
            <small title={summary}>{summary}</small>
          </span>
          <ChevronDown size={15} aria-hidden="true" />
        </button>
      </h3>
      <div id={`${id}-content`} hidden={!open} className="settings-section__body">
        {open && children}
      </div>
    </section>
  );
}
