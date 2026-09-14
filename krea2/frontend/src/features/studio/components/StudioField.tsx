import { CircleAlert, Info } from "lucide-react";
import type { ReactNode } from "react";

import { Tooltip } from "../../../components/Tooltip";
import { useI18n } from "../../../i18n";
import { composerText } from "../text";

export interface StudioFieldProps {
  id: string;
  label: string;
  error?: string;
  hint?: string;
  optional?: boolean;
  /** Use an ID-based label for a composite control instead of htmlFor. */
  groupLabel?: boolean;
  /** Put the label beside the control instead of above it. */
  inline?: boolean;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function StudioField({
  id,
  label,
  error,
  hint,
  optional = false,
  groupLabel = false,
  inline = false,
  action,
  children,
  className = "",
}: StudioFieldProps) {
  const { locale } = useI18n();

  return (
    <div
      className={`field ${inline ? "field--inline" : ""} ${
        error ? "field--error" : ""
      } ${className}`}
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
            <Tooltip label={hint} placement="top">
              <button
                type="button"
                className="field__info"
                aria-label={composerText(locale, "About {label}", { label })}
              >
                <Info size={13} aria-hidden="true" />
              </button>
            </Tooltip>
          )}
        </span>
        {action ??
          (optional && !inline && (
            <span>{composerText(locale, "Optional")}</span>
          ))}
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

export function studioControlDescription(
  id: string,
  error?: string,
  hint?: string,
): string | undefined {
  if (error) {
    return `${id}-error`;
  }
  return hint ? `${id}-hint` : undefined;
}
