import { useEffect, type ReactNode } from "react";

import { Disclosure } from "../../../components/ui";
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
    <Disclosure
      id={id}
      title={title}
      open={open}
      onToggle={setExpanded}
      className="studio-disclosure col-span-full"
      toggleClassName="studio-disclosure__toggle text-muted py-[5px] px-0 text-2xs font-medium min-h-[var(--compact-control-height,_28px)]"
      contentClassName="studio-disclosure__content"
    >
      {children}
    </Disclosure>
  );
}
