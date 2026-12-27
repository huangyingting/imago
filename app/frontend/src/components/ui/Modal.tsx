import { X } from "lucide-react";
import {
  type ReactNode,
  type RefObject,
  useId,
  useRef,
} from "react";
import { createPortal } from "react-dom";
import { useDialogFocus, useScrollLock } from "../../hooks/useOverlay";
import { IconButton } from "./IconButton";

interface ModalProps {
  title?: string;
  ariaLabel?: string;
  eyebrow?: string;
  /** A line under the title saying what the dialog is for. */
  description?: ReactNode;
  /** Custom header node for full-bleed workbench dialogs (replaces standard `.modal__header`). */
  header?: ReactNode;
  children: ReactNode;
  onClose: () => void;
  closeLabel?: string;
  closeDisabled?: boolean;
  size?: "sm" | "md" | "lg" | "xl" | "workbench";
  /** Render above other overlays (uses `--z-modal-top`). */
  elevated?: boolean;
  className?: string;
  layerClassName?: string;
  headerClassName?: string;
  contentClassName?: string;
  initialFocusRef?: RefObject<HTMLElement | null>;
}

export function Modal({
  title,
  ariaLabel,
  eyebrow,
  description,
  header,
  children,
  onClose,
  closeLabel = "Close",
  closeDisabled = false,
  size,
  elevated = false,
  className = "",
  layerClassName = "",
  headerClassName = "",
  contentClassName = "",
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
      className={`modal-layer ${elevated ? "modal-layer--top" : ""} ${layerClassName}`.trim()}
      role="presentation"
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
        aria-labelledby={!header && title ? titleId : undefined}
        aria-label={header ? ariaLabel ?? title : ariaLabel}
        ref={dialogRef}
      >
        {header ?? (
          <header className={`modal__header ${headerClassName}`.trim()}>
            <div>
              {eyebrow && <p className="eyebrow">{eyebrow}</p>}
              {title && <h2 id={titleId}>{title}</h2>}
              {description && <p className="modal__description">{description}</p>}
            </div>
            <IconButton
              label={closeLabel}
              tooltip={false}
              onClick={onClose}
              disabled={closeDisabled}
            >
              <X size={18} aria-hidden="true" />
            </IconButton>
          </header>
        )}
        {header ? (
          children
        ) : (
          <div className={`modal__content ${contentClassName}`.trim()}>
            {children}
          </div>
        )}
      </section>
    </div>,
    document.body,
  );
}