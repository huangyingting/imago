import type { ReactNode, RefObject } from "react";

import { Modal } from "../Modal";
import { Button, type ButtonVariant } from "./Button";

export interface ConfirmDialogProps {
  title: string;
  onClose: () => void;
  onConfirm: () => void;
  cancelLabel: string;
  confirmLabel: string;
  closeLabel?: string;
  confirmVariant?: ButtonVariant;
  confirmIcon?: ReactNode;
  busy?: boolean;
  confirmDisabled?: boolean;
  error?: string | null;
  className?: string;
  bodyClassName?: string;
  actionsClassName?: string;
  cancelButtonRef?: RefObject<HTMLButtonElement | null>;
  children: ReactNode;
}

export function ConfirmDialog({
  title,
  onClose,
  onConfirm,
  cancelLabel,
  confirmLabel,
  closeLabel,
  confirmVariant = "danger",
  confirmIcon,
  busy = false,
  confirmDisabled = false,
  error,
  className = "",
  bodyClassName = "",
  actionsClassName = "modal__footer mt-2",
  cancelButtonRef,
  children,
}: ConfirmDialogProps) {
  return (
    <Modal
      title={title}
      onClose={onClose}
      closeLabel={closeLabel ?? cancelLabel}
      closeDisabled={busy}
      size="sm"
      className={className}
      initialFocusRef={cancelButtonRef}
    >
      <div className={`modal__body ${bodyClassName}`.trim()}>
        {children}
        {error && <p className="field__error m-0">{error}</p>}
        <footer className={actionsClassName}>
          <Button
            variant="secondary"
            disabled={busy}
            onClick={onClose}
            ref={cancelButtonRef}
          >
            {cancelLabel}
          </Button>
          <Button
            variant={confirmVariant}
            busy={busy}
            disabled={confirmDisabled}
            icon={confirmIcon}
            onClick={onConfirm}
          >
            {confirmLabel}
          </Button>
        </footer>
      </div>
    </Modal>
  );
}
