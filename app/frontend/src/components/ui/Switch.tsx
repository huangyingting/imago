import type { ReactNode } from "react";

export interface SwitchProps {
  id?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: ReactNode;
  compact?: boolean;
  disabled?: boolean;
  invalid?: boolean;
  describedBy?: string;
  className?: string;
}

export function Switch({
  id,
  checked,
  onChange,
  label,
  compact = false,
  disabled = false,
  invalid,
  describedBy,
  className = "",
}: SwitchProps) {
  return (
    <label
      className={`field__switch ${compact ? "field__switch--compact" : ""} ${className}`.trim()}
      htmlFor={id}
    >
      <input
        id={id}
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
        aria-invalid={invalid || undefined}
        aria-describedby={describedBy}
      />
      <span>{label}</span>
    </label>
  );
}
