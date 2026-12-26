import type { MouseEventHandler, ReactNode } from "react";

export type CheckboxVariant = "default" | "compact" | "pill" | "defect" | "overlay";

export interface CheckboxProps {
  id?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  variant?: CheckboxVariant;
  ariaLabel?: string;
  ariaDescribedBy?: string;
  /** Marks a hard-failure defect checkbox for semantic danger highlight. */
  hardFailure?: boolean;
  className?: string;
  inputClassName?: string;
  onClick?: MouseEventHandler<HTMLLabelElement>;
  children?: ReactNode;
}

export function Checkbox({
  id,
  checked,
  onChange,
  disabled = false,
  variant = "default",
  ariaLabel,
  ariaDescribedBy,
  hardFailure = false,
  className = "",
  inputClassName = "",
  onClick,
  children,
}: CheckboxProps) {
  const labelClasses =
    variant === "pill"
      ? [
          "chip",
          "chip--surface",
          "chip--sm",
          checked ? "is-checked" : "",
          className,
        ]
          .filter(Boolean)
          .join(" ")
      : variant === "overlay"
        ? ["media-select-check", className].filter(Boolean).join(" ")
        : variant === "defect"
          ? className
          : [
              "field-checkbox",
              variant === "compact" ? "field-checkbox--compact" : "",
              className,
            ]
              .filter(Boolean)
              .join(" ");

  return (
    <label
      htmlFor={id}
      className={labelClasses || undefined}
      data-hard-failure={hardFailure || undefined}
      onClick={onClick}
    >
      <input
        id={id}
        type="checkbox"
        className={inputClassName || undefined}
        checked={checked}
        disabled={disabled}
        aria-label={ariaLabel}
        aria-describedby={ariaDescribedBy}
        onChange={(event) => onChange(event.target.checked)}
      />
      {children}
    </label>
  );
}

export interface CheckboxCardProps {
  id?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  tone?: "neutral" | "danger";
  title: ReactNode;
  description?: ReactNode;
  className?: string;
}

export function CheckboxCard({
  id,
  checked,
  onChange,
  disabled = false,
  tone = "neutral",
  title,
  description,
  className = "",
}: CheckboxCardProps) {
  const classes = [
    "field-checkbox-card",
    tone === "danger" ? "field-checkbox-card--danger" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <label htmlFor={id} className={classes}>
      <input
        id={id}
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span className="grid gap-0.5 min-w-0">
        <strong className="text-2xs">{title}</strong>
        {description && (
          <small className="text-muted text-2xs leading-[1.35]">
            {description}
          </small>
        )}
      </span>
    </label>
  );
}
