import { useId, type ReactNode } from "react";

import { HelpTip } from "./HelpTip";

export interface RangeFieldProps {
  id?: string;
  label?: string;
  value: number | string;
  min?: number;
  max?: number;
  step?: number | string;
  onChange: (value: number) => void;
  /** Optional raw-string change callback for form fields that keep string state. */
  onChangeRaw?: (value: string) => void;
  onBlur?: () => void;
  /** Formatted value shown in the monospace readout (e.g. "75%" or "32px"). */
  displayValue?: ReactNode;
  ariaLabel?: string;
  help?: string;
  disabled?: boolean;
  invalid?: boolean;
  describedBy?: string;
  /** Compact inline toolbar layout (label + slider + readout on one row). */
  inline?: boolean;
  /** Slider + `<output>` only (for embedding inside an existing `<Field>`). */
  bare?: boolean;
  sliderClassName?: string;
  outputClassName?: string;
  className?: string;
}

export function RangeField({
  id,
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  onChangeRaw,
  onBlur,
  displayValue,
  ariaLabel,
  help,
  disabled = false,
  invalid = false,
  describedBy,
  inline = false,
  bare = false,
  sliderClassName = "",
  outputClassName = "",
  className = "",
}: RangeFieldProps) {
  const generatedId = useId();
  const inputId = id ?? generatedId;

  const handleChange = (raw: string) => {
    onChangeRaw?.(raw);
    onChange(Number(raw));
  };

  if (bare) {
    const slider = (
      <input
        id={inputId}
        type="range"
        className={`slider ${sliderClassName}`.trim()}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-label={ariaLabel}
        aria-invalid={invalid || undefined}
        aria-describedby={describedBy}
        onChange={(event) => handleChange(event.target.value)}
        onBlur={onBlur}
      />
    );
    if (displayValue === undefined || displayValue === null) {
      return slider;
    }
    return (
      <div
        className={`grid grid-cols-[minmax(0,1fr)_minmax(24px,max-content)] items-center gap-2 ${className}`.trim()}
      >
        {slider}
        <output
          className={`text-accent font-mono text-2xs font-semibold tabular-nums text-right ${outputClassName}`.trim()}
          htmlFor={inputId}
        >
          {displayValue}
        </output>
      </div>
    );
  }

  if (inline) {
    return (
      <label
        htmlFor={inputId}
        className={`inline-flex items-center gap-2 ${className}`.trim()}
      >
        {label && <span className="u-eyebrow whitespace-nowrap">{label}</span>}
        {help && <HelpTip label={help} placement="top" />}
        <input
          id={inputId}
          type="range"
          className={`slider ${sliderClassName}`.trim()}
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          aria-label={ariaLabel ?? label}
          aria-invalid={invalid || undefined}
          aria-describedby={describedBy}
          onChange={(event) => handleChange(event.target.value)}
          onBlur={onBlur}
        />
        {displayValue !== undefined && (
          <span className="min-w-[34px] text-right font-mono text-2xs tabular-nums text-ink-soft">
            {displayValue}
          </span>
        )}
      </label>
    );
  }

  return (
    <div className={`field ${className}`.trim()}>
      <div className="field__label-row">
        <span className="field__label">
          {label && <label htmlFor={inputId}>{label}</label>}
          {help && <HelpTip label={help} placement="top" />}
        </span>
        {displayValue !== undefined && (
          <span className="font-mono text-2xs tabular-nums text-ink-soft">
            {displayValue}
          </span>
        )}
      </div>
      <input
        id={inputId}
        type="range"
        className={`slider w-full ${sliderClassName}`.trim()}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-label={ariaLabel}
        aria-invalid={invalid || undefined}
        aria-describedby={describedBy}
        onChange={(event) => handleChange(event.target.value)}
        onBlur={onBlur}
      />
    </div>
  );
}
