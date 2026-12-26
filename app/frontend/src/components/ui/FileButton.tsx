import type { InputHTMLAttributes, ReactNode, Ref } from "react";
import { LoaderCircle } from "lucide-react";

import { IMAGE_UPLOAD_TYPES } from "../ImageFileInput";
import { Tooltip } from "../Tooltip";
import type { ButtonSize, ButtonVariant } from "./Button";
import type { TooltipPlacement } from "./IconButton";

export interface FileButtonProps {
  /** Visual chrome matching Button or IconButton, or a plain inline trigger. */
  variant?: Exclude<ButtonVariant, "text"> | "icon" | "inline";
  size?: ButtonSize;
  accept?: string;
  multiple?: boolean;
  disabled?: boolean;
  busy?: boolean;
  icon?: ReactNode;
  /** Accessible label for `variant="icon"` and optional tooltip text. */
  label?: string;
  tooltip?: ReactNode | false;
  tooltipPlacement?: TooltipPlacement;
  className?: string;
  inputId?: string;
  inputRef?: Ref<HTMLInputElement>;
  inputAriaInvalid?: boolean;
  inputProps?: Omit<
    InputHTMLAttributes<HTMLInputElement>,
    "type" | "accept" | "multiple" | "disabled" | "onChange" | "id" | "className"
  >;
  /** Called when one or more files are chosen; the input clears afterwards. */
  onFiles: (files: FileList) => void;
  children?: ReactNode;
}

/** Unified file-picker button / icon-button / inline trigger. */
export function FileButton({
  variant = "secondary",
  size = "default",
  accept = IMAGE_UPLOAD_TYPES,
  multiple,
  disabled = false,
  busy = false,
  icon,
  label,
  tooltip,
  tooltipPlacement = "top",
  className = "",
  inputId,
  inputRef,
  inputAriaInvalid,
  inputProps,
  onFiles,
  children,
}: FileButtonProps) {
  const isDisabled = disabled || busy;
  const classes =
    variant === "icon"
      ? [
          "icon-button",
          "relative",
          "overflow-hidden",
          "focus-within:outline-2 focus-within:outline-accent focus-within:-outline-offset-2",
          isDisabled ? "opacity-45 pointer-events-none" : "cursor-pointer",
          className,
        ]
          .filter(Boolean)
          .join(" ")
      : variant === "inline"
        ? [
            "inline-flex items-center gap-2 text-sm text-ink",
            isDisabled ? "opacity-55 pointer-events-none" : "cursor-pointer",
            className,
          ]
            .filter(Boolean)
            .join(" ")
        : [
            "button",
            `button--${variant}`,
            size !== "default" ? `button--${size}` : "",
            "relative",
            "focus-within:outline-2 focus-within:outline-accent focus-within:-outline-offset-2",
            isDisabled ? "opacity-55 pointer-events-none" : "cursor-pointer",
            className,
          ]
            .filter(Boolean)
            .join(" ");

  const trigger = (
    <label
      className={classes}
      aria-label={variant === "icon" ? label : undefined}
      aria-disabled={isDisabled || undefined}
      aria-busy={busy || undefined}
    >
      {busy ? <LoaderCircle className="spin" size={15} aria-hidden="true" /> : icon}
      {children}
      <input
        {...inputProps}
        ref={inputRef}
        id={inputId}
        type="file"
        className="sr-only"
        accept={accept}
        multiple={multiple}
        disabled={isDisabled}
        aria-invalid={inputAriaInvalid || undefined}
        onChange={(event) => {
          const files = event.currentTarget.files;
          if (files && files.length > 0) {
            onFiles(files);
          }
          event.currentTarget.value = "";
        }}
      />
    </label>
  );

  if (variant === "icon" && tooltip !== false && (tooltip || label)) {
    return (
      <Tooltip label={tooltip ?? label} placement={tooltipPlacement}>
        {trigger}
      </Tooltip>
    );
  }

  return trigger;
}
