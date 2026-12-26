import { X } from "lucide-react";
import {
  type ReactNode,
  type RefObject,
  useId,
  useRef,
} from "react";
import { createPortal } from "react-dom";
import { useDialogFocus, useScrollLock } from "../hooks/useOverlay";

interface ModalProps {
  title: string;
  eyebrow?: string;
  /** A line under the title saying what the dialog is for. */
  description?: ReactNode;
  children: ReactNode;
  onClose: () => void;
  closeLabel: string;
  closeDisabled?: boolean;
  size?: "sm" | "md" | "lg" | "xl";
  className?: string;
  initialFocusRef?: RefObject<HTMLElement | null>;
}

export function Modal({
  title,
  eyebrow,
  description,
  children,
  onClose,
  closeLabel,
  closeDisabled = false,
  size,
  className = "",
  initialFocusRef,
}: ModalProps) {
  const dialogRef = useRef<HTMLElement>(null);
  const titleId = useId();
  const close = closeDisabled ? () => {} : onClose;
  useScrollLock(true);
  useDialogFocus(true, close, dialogRef, initialFocusRef);
  const sizeClass = size ? `modal--${size}` : "";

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
        className={`modal ${sizeClass} ${className}`.trim()}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={dialogRef}
      >
        <header className="modal__header">
          <div>
            {eyebrow && <p className="eyebrow">{eyebrow}</p>}
            <h2 id={titleId}>{title}</h2>
            {description && <p className="modal__description">{description}</p>}
          </div>
          <button
            type="button"
            className="icon-button"
            onClick={onClose}
            disabled={closeDisabled}
            aria-label={closeLabel}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </header>
        <div className="modal__content">{children}</div>
      </section>
    </div>,
    document.body,
  );
}