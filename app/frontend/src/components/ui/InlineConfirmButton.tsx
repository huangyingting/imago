import { Trash2 } from "lucide-react";
import { useState, type ReactNode } from "react";

import { Button } from "./Button";
import {
  IconButton,
  type IconButtonSize,
  type IconButtonVariant,
  type TooltipPlacement,
} from "./IconButton";

export interface InlineConfirmButtonProps {
  /** Controlled confirmation state. Omit to manage confirmation internally. */
  confirming?: boolean;
  onConfirmingChange?: (confirming: boolean) => void;
  onConfirm: () => void;
  label: string;
  confirmLabel: string;
  variant?: IconButtonVariant;
  size?: IconButtonSize;
  danger?: boolean;
  tooltipPlacement?: TooltipPlacement;
  disabled?: boolean;
  busy?: boolean;
  icon?: ReactNode;
  className?: string;
  confirmClassName?: string;
  cancelOnBlur?: boolean;
}

export function InlineConfirmButton({
  confirming,
  onConfirmingChange,
  onConfirm,
  label,
  confirmLabel,
  variant = "default",
  size = "default",
  danger = false,
  tooltipPlacement = "bottom",
  disabled = false,
  busy = false,
  icon,
  className = "",
  confirmClassName = "",
  cancelOnBlur = false,
}: InlineConfirmButtonProps) {
  const [internalConfirming, setInternalConfirming] = useState(false);
  const isControlled = confirming !== undefined;
  const isConfirming = isControlled ? confirming : internalConfirming;

  const setConfirmingState = (next: boolean) => {
    if (!isControlled) setInternalConfirming(next);
    onConfirmingChange?.(next);
  };

  const handleConfirm = () => {
    setConfirmingState(false);
    onConfirm();
  };

  if (isConfirming) {
    return (
      <Button
        variant="danger"
        size="small"
        className={confirmClassName}
        disabled={disabled}
        busy={busy}
        onBlur={cancelOnBlur ? () => setConfirmingState(false) : undefined}
        onClick={handleConfirm}
      >
        {confirmLabel}
      </Button>
    );
  }

  return (
    <IconButton
      variant={variant}
      size={size}
      danger={danger}
      className={className}
      label={label}
      tooltipPlacement={tooltipPlacement}
      disabled={disabled || busy}
      onClick={() => setConfirmingState(true)}
    >
      {icon ?? <Trash2 size={14} aria-hidden="true" />}
    </IconButton>
  );
}
