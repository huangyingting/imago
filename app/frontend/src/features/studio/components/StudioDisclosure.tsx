import { ChevronDown } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

interface Props {
  id: string;
  title: string;
  forceOpen?: boolean;
  children: ReactNode;
}

export function StudioDisclosure({ id, title, forceOpen = false, children }: Props) {
  const [expanded, setExpanded] = useState(false);
  const open = expanded || forceOpen;

  useEffect(() => {
    if (forceOpen) setExpanded(true);
  }, [forceOpen]);

  return (
    <div className="studio-disclosure">
      <button
        id={`${id}-toggle`}
        type="button"
        className="studio-disclosure__toggle"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setExpanded(!open)}
      >
        {title}
        <ChevronDown size={14} aria-hidden="true" />
      </button>
      <div id={id} className="studio-disclosure__content" hidden={!open}>
        {children}
      </div>
    </div>
  );
}
