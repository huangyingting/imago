import { X } from "lucide-react";
import {
  type ReactNode,
  type RefObject,
  useId,
  useRef,
} from "react";
import { createPortal } from "react-dom";

import { useDialogFocus, useScrollLock } from "../hooks/useOverlay";
import { Tooltip } from "./Tooltip";

interface ModalProps {
  title: string;
  eyebrow?: string;
  children: ReactNode;
  onClose: () => void;
  closeLabel: string;
  closeDisabled?: boolean;
  className?: string;
  initialFocusRef?: RefObject<HTMLElement | null>;
}

export function Modal({
  title,
  eyebrow,
  children,
  onClose,
  closeLabel,
  closeDisabled = false,
  className = "",
  initialFocusRef,
}: ModalProps) {
  const dialogRef = useRef<HTMLElement>(null);
  const titleId = useId();
  const close = closeDisabled ? () => {} : onClose;
  useScrollLock(true);
  useDialogFocus(true, close, dialogRef, initialFocusRef);

  return createPortal(
    <div
      className="modal-layer"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !closeDisabled) {
          onClose();
        }
      }}
    >
      <section
        className={`modal ${className}`.trim()}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={dialogRef}
      >
        <header className="modal__header">
          <div>
            {eyebrow && <p className="eyebrow">{eyebrow}</p>}
            <h2 id={titleId}>{title}</h2>
          </div>
          <Tooltip label={closeLabel} placement="left">
            <button
              type="button"
              className="icon-button"
              onClick={onClose}
              disabled={closeDisabled}
              aria-label={closeLabel}
            >
              <X size={18} aria-hidden="true" />
            </button>
          </Tooltip>
        </header>
        <div className="modal__content">{children}</div>
      </section>
    </div>,
    document.body,
  );
}