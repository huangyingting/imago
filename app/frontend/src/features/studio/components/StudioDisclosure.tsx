import { ChevronDown } from "lucide-react";
import { useEffect, type ReactNode } from "react";

import { useStudioDisclosure } from "../state/useStudioPreferences";

interface Props {
  id: string;
  title: string;
  forceOpen?: boolean;
  children: ReactNode;
}

export function StudioDisclosure({ id, title, forceOpen = false, children }: Props) {
  const [expanded, setExpanded] = useStudioDisclosure(id);
  const open = expanded || forceOpen;

  useEffect(() => {
    if (forceOpen) setExpanded(true);
  }, [forceOpen]);

  return (
    <div className="studio-disclosure">
      <button
        id={`${id}-toggle`}
        type="button"
        className="studio-disclosure__toggle inline-flex items-center gap-1.5 py-[5px] px-0 border-0 bg-transparent text-2xs font-medium cursor-pointer justify-between w-full min-h-[var(--compact-control-height,_28px)]"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setExpanded(!open)}
      >
        {title}
        <span className="surface-disclosure__chevron" aria-hidden="true">
          <ChevronDown size={14} aria-hidden="true" />
        </span>
      </button>
      <div id={id} className="studio-disclosure__content" hidden={!open}>
        {children}
      </div>
    </div>
  );
}
