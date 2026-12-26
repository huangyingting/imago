import type { ReactNode } from "react";

export interface KeyValueItem {
  key?: string;
  label: ReactNode;
  value: ReactNode;
  /** Span all columns in a multi-column grid. */
  wide?: boolean;
  mono?: boolean;
  itemClassName?: string;
  valueClassName?: string;
}

export interface KeyValueGridProps {
  items: ReadonlyArray<KeyValueItem | false | null | undefined>;
  /** `auto` fits cells at >=88px (job specs); `two` enforces 2 equal columns (image metadata). */
  columns?: "auto" | "two";
  ariaLabel?: string;
  itemClassName?: string;
  valueClassName?: string;
  className?: string;
}

export function KeyValueGrid({
  items,
  columns = "auto",
  ariaLabel,
  itemClassName = "",
  valueClassName = "",
  className = "",
}: KeyValueGridProps) {
  const visible = items.filter((item): item is KeyValueItem => Boolean(item));
  if (visible.length === 0) {
    return null;
  }

  const gridClass =
    columns === "two"
      ? "grid-cols-[repeat(2,minmax(0,1fr))]"
      : "grid-cols-[repeat(auto-fit,minmax(88px,1fr))]";

  return (
    <dl
      aria-label={ariaLabel}
      className={`grid ${gridClass} gap-px m-0 bg-line border border-line rounded-sm overflow-hidden ${className}`.trim()}
    >
      {visible.map((item, index) => (
        <div
          key={item.key ?? (typeof item.label === "string" ? item.label : index)}
          className={`grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0 ${
            item.wide ? "col-span-full" : ""
          } ${itemClassName} ${item.itemClassName ?? ""}`.trim()}
        >
          <dt className="u-eyebrow tracking-[0.14em]">{item.label}</dt>
          <dd
            className={`u-truncate m-0 text-sm font-medium tabular-nums ${
              item.mono ? "font-mono text-2xs" : ""
            } ${valueClassName} ${item.valueClassName ?? ""}`.trim()}
          >
            {item.value}
          </dd>
        </div>
      ))}
    </dl>
  );
}
