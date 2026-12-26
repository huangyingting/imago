import type { ReactNode } from "react";

export interface DrawerProps {
  open: boolean;
  onClose: () => void;
  ariaLabel: string;
  className?: string;
  backdropClassName?: string;
  children: ReactNode;
}

export function Drawer({
  open,
  onClose,
  ariaLabel,
  className = "",
  backdropClassName = "",
  children,
}: DrawerProps) {
  return (
    <>
      {open && (
        <div
          className={`drawer-backdrop ${backdropClassName}`.trim()}
          aria-hidden="true"
          onClick={onClose}
        />
      )}
      <aside
        className={`surface-panel drawer-panel ${className}`.trim()}
        aria-label={ariaLabel}
        hidden={!open}
      >
        {children}
      </aside>
    </>
  );
}
