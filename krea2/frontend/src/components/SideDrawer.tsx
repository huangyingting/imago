import { X } from "lucide-react";
import { type ReactNode, useRef } from "react";

import { useDialogFocus, useScrollLock } from "../hooks/useOverlay";
import { useI18n } from "../i18n";
import { Tooltip } from "./Tooltip";

interface SideDrawerProps {
  open: boolean;
  title: string;
  eyebrow?: string;
  onClose: () => void;
  children: ReactNode;
}

/**
 * Right-hand sheet for work that should stay one gesture away without
 * occupying the page: it slides over the studio instead of replacing it.
 */
export function SideDrawer({
  open,
  title,
  eyebrow,
  onClose,
  children,
}: SideDrawerProps) {
  const { t } = useI18n();
  const dialogRef = useRef<HTMLDivElement>(null);
  useScrollLock(open);
  useDialogFocus(open, onClose, dialogRef);

  if (!open) {
    return null;
  }

  return (
    <div className="drawer-layer">
      <button
        type="button"
        className="drawer__scrim"
        onClick={onClose}
        aria-label={t("Close panel")}
        tabIndex={-1}
      />
      <div
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        ref={dialogRef}
      >
        <header className="drawer__head">
          <div>
            {eyebrow && <p className="eyebrow">{eyebrow}</p>}
            <h2>{title}</h2>
          </div>
          <Tooltip label={t("Close panel")} placement="left">
            <button
              type="button"
              className="icon-button"
              onClick={onClose}
              aria-label={t("Close panel")}
            >
              <X size={17} aria-hidden="true" />
            </button>
          </Tooltip>
        </header>
        <div className="drawer__body">{children}</div>
      </div>
    </div>
  );
}
