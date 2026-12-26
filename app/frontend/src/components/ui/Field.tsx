import { CircleAlert } from "lucide-react";
import type { ReactNode } from "react";

import { HelpTip } from "./HelpTip";

export interface FieldProps {
  id: string;
  label: string;
  error?: string;
  hint?: string;
  /** Accessible label for the info icon button; defaults to `hint`. */
  hintAriaLabel?: string;
  optional?: boolean;
  optionalLabel?: string;
  /** Use an ID-based label for a composite control instead of htmlFor. */
  groupLabel?: boolean;
  /** Put the label beside the control instead of above it. */
  inline?: boolean;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function Field({
  id,
  label,
  error,
  hint,
  hintAriaLabel,
  optional = false,
  optionalLabel = "Optional",
  groupLabel = false,
  inline = false,
  action,
  children,
  className = "",
}: FieldProps) {
  return (
    <div
      className={`field ${inline ? "field--inline" : ""} ${
        error ? "field--error" : ""
      } ${className}`.trim()}
    >
      <div className="field__label-row">
        <span className="field__label">
          {groupLabel ? (
            <span className="field__group-label" id={`${id}-label`}>
              {label}
            </span>
          ) : (
            <label htmlFor={id}>{label}</label>
          )}
          {hint && (
            <HelpTip
              label={hint}
              ariaLabel={hintAriaLabel ?? hint}
              placement="top"
            />
          )}
        </span>
        {action ?? (optional && !inline && <span>{optionalLabel}</span>)}
      </div>
      {children}
      {error ? (
        <p className="field__error" id={`${id}-error`}>
          <CircleAlert size={14} aria-hidden="true" />
          {error}
        </p>
      ) : hint ? (
        <p className="sr-only" id={`${id}-hint`}>
          {hint}
        </p>
      ) : null}
    </div>
  );
}

export function fieldControlDescription(
  id: string,
  error?: string,
  hint?: string,
): string | undefined {
  if (error) {
    return `${id}-error`;
  }
  return hint ? `${id}-hint` : undefined;
}
