import { Info } from "lucide-react";
import type { ReactNode } from "react";

import { Tooltip } from "../Tooltip";
import { EmptyState } from "./EmptyState";
import { RangeField } from "./RangeField";

export interface LoraStackMember {
  id: string;
  label: string;
  subtitle?: string;
  tooltip?: string;
  tooltipAriaLabel?: string;
  showInfoIcon?: boolean;
  strength: number;
  min?: number;
  max?: number;
  step?: number;
  strengthAriaLabel: string;
  lowLabel?: string;
  highLabel?: string;
  actions: ReactNode;
  onStrengthChange: (strength: number) => void;
}

export interface LoraStackProps {
  /** Slider mode matches Studio's Style stack; number mode matches Compare's ordered fixed-strength stack. */
  variant: "slider" | "number";
  id?: string;
  ariaLabel?: string;
  ariaLabelledBy?: string;
  ariaDescribedBy?: string;
  ariaInvalid?: boolean;
  items: LoraStackMember[];
  emptyText?: string;
  addControl?: ReactNode;
  className?: string;
}

/** Shared LoRA stack list supporting slider rows (Studio) and numbered exact-strength rows (Compare). */
export function LoraStack({
  variant,
  id,
  ariaLabel,
  ariaLabelledBy,
  ariaDescribedBy,
  ariaInvalid,
  items,
  emptyText,
  addControl,
  className = "",
}: LoraStackProps) {
  if (variant === "slider") {
    return (
      <div
        className={`lora-stack grid gap-1.5 ${className}`.trim()}
        id={id}
        role="group"
        aria-label={ariaLabel}
        aria-labelledby={ariaLabelledBy}
        tabIndex={-1}
        aria-invalid={ariaInvalid || undefined}
        aria-describedby={ariaDescribedBy}
      >
        {items.length === 0 && emptyText && (
          <EmptyState as="div" inline description={emptyText} />
        )}
        {items.map((item) => (
          <div
            className="lora-row grid grid-cols-[minmax(0,1fr)_80px_auto_auto] items-center gap-2 pt-1.5 px-0 pb-0.5 border-t border-t-line"
            key={item.id}
          >
            <div className="contents">
              <Tooltip label={item.tooltip ?? item.label} placement="top">
                <span
                  className={`u-truncate lora-row__name text-2xs font-medium flex-1 ${item.showInfoIcon ? "cursor-help inline-flex items-center gap-1.5" : ""}`.trim()}
                  tabIndex={0}
                  aria-label={item.tooltipAriaLabel}
                >
                  {item.label}
                  {item.showInfoIcon && <Info size={13} aria-hidden="true" />}
                </span>
              </Tooltip>
              <span className="lora-row__strength flex-none [grid-column:3] text-accent font-mono text-2xs font-semibold tabular-nums">
                {item.strength.toFixed(2)}
              </span>
              {item.actions}
            </div>
            <RangeField
              bare
              min={item.min}
              max={item.max}
              step={item.step ?? 0.05}
              value={item.strength}
              ariaLabel={item.strengthAriaLabel}
              onChange={item.onStrengthChange}
            />
            {item.lowLabel && item.highLabel && (
              <div className="col-span-full flex justify-between gap-2 text-muted text-2xs font-normal leading-[1.2]">
                <span>{item.lowLabel}</span>
                <span>{item.highLabel}</span>
              </div>
            )}
          </div>
        ))}
        {addControl}
      </div>
    );
  }

  return (
    <div className={`min-w-0 ${className}`.trim()}>
      {items.length > 0 && (
        <div
          className="surface-card surface-card--compact surface-card--flat grid gap-[5px] w-full min-w-0 mt-[5px] p-1.5"
          aria-label={ariaLabel}
        >
          {items.map((item, index) => (
            <div
              className="comparison-stack__member grid grid-cols-[minmax(0,1fr)_64px_78px] items-center gap-[5px] min-w-0"
              data-fixed-strength
              key={item.id}
            >
              <span className="flex items-center min-w-0 gap-[7px]">
                <b className="grid flex-[0_0_22px] size-[22px] place-items-center text-muted bg-surface border border-line rounded-full font-mono text-2xs">
                  {index + 1}
                </b>
                <span className="grid min-w-0">
                  <Tooltip label={item.tooltip ?? item.label} placement="top">
                    <strong className="u-truncate">{item.label}</strong>
                  </Tooltip>
                  {item.subtitle && (
                    <small className="u-truncate text-muted text-2xs">{item.subtitle}</small>
                  )}
                </span>
              </span>
              <input
                className="w-full min-w-0 text-center"
                type="number"
                min={item.min}
                max={item.max}
                step={item.step}
                value={item.strength}
                aria-label={item.strengthAriaLabel}
                onChange={(event) => item.onStrengthChange(Number(event.target.value))}
              />
              <span className="flex justify-end gap-px">{item.actions}</span>
            </div>
          ))}
        </div>
      )}
      {addControl}
      {items.length === 0 && emptyText && (
        <small className="field__hint">{emptyText}</small>
      )}
    </div>
  );
}
