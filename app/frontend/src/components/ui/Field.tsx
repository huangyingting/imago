import { CircleAlert } from "lucide-react";
import { useId, type ReactNode } from "react";

import { HelpTip } from "./HelpTip";

export interface FieldProps {
  id?: string;
  label?: string;
  error?: string;
  hint?: string;
  /** Visible secondary helper copy rendered beneath the control. */
  description?: ReactNode;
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
  description,
  hintAriaLabel,
  optional = false,
  optionalLabel = "Optional",
  groupLabel = false,
  inline = false,
  action,
  children,
  className = "",
}: FieldProps) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;

  return (
    <div
      className={`field ${inline ? "field--inline" : ""} ${
        error ? "field--error" : ""
      } ${className}`.trim()}
    >
      {(label || action) && (
        <div className="field__label-row">
          <span className="field__label">
            {label &&
              (groupLabel ? (
                <span className="field__group-label" id={`${fieldId}-label`}>
                  {label}
                </span>
              ) : (
                <label htmlFor={fieldId}>{label}</label>
              ))}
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
      )}
      {children}
      {description && <small className="field__hint">{description}</small>}
      {error ? (
        <p className="field__error" id={`${fieldId}-error`}>
          <CircleAlert size={14} aria-hidden="true" />
          {error}
        </p>
      ) : hint ? (
        <p className="sr-only" id={`${fieldId}-hint`}>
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
