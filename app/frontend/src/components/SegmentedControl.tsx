import {
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type Ref,
  useRef,
} from "react";

export interface SegmentedOption<T extends string | number> {
  id: T;
  label: ReactNode;
  disabled?: boolean;
}

interface SegmentedControlProps<T extends string | number> {
  options: readonly SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  ariaLabel: string;
  /** Classes added to ``segmented``. */
  className?: string;
  id?: string;
  disabled?: boolean;
  groupRef?: Ref<HTMLDivElement>;
}

const NEXT_KEYS = new Set(["ArrowRight", "ArrowDown"]);
const PREVIOUS_KEYS = new Set(["ArrowLeft", "ArrowUp"]);

/**
 * One required choice among a few options, as a radio group: the arrow keys,
 * Home and End choose an option and move focus to it, and only the chosen
 * option is a tab stop. A choice that can be cleared again is a group of
 * toggle buttons instead.
 */
export function SegmentedControl<T extends string | number>({
  options,
  value,
  onChange,
  ariaLabel,
  className,
  id,
  disabled = false,
  groupRef,
}: SegmentedControlProps<T>) {
  const buttons = useRef(new Map<T, HTMLButtonElement>());
  const enabled = options.filter((option) => !disabled && !option.disabled);
  const tabStop = enabled.some((option) => option.id === value)
    ? value
    : enabled[0]?.id;

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>, current: T) => {
    const index = enabled.findIndex((option) => option.id === current);
    let next: number | null = null;
    if (event.key === "Home") next = 0;
    else if (event.key === "End") next = enabled.length - 1;
    else if (NEXT_KEYS.has(event.key)) next = (index + 1) % enabled.length;
    else if (PREVIOUS_KEYS.has(event.key)) next = (index - 1 + enabled.length) % enabled.length;
    const target = next === null ? undefined : enabled[next]?.id;
    if (target === undefined) return;
    event.preventDefault();
    onChange(target);
    buttons.current.get(target)?.focus({ preventScroll: true });
  };

  return (
    <div
      id={id}
      className={className ? `segmented ${className}` : "segmented"}
      role="radiogroup"
      aria-label={ariaLabel}
      ref={groupRef}
    >
      {options.map((option) => {
        const checked = option.id === value;
        return (
          <button
            type="button"
            key={String(option.id)}
            className={`segmented__option ${checked ? "is-active" : ""}`}
            role="radio"
            aria-checked={checked}
            tabIndex={option.id === tabStop ? 0 : -1}
            disabled={disabled || option.disabled}
            onClick={() => onChange(option.id)}
            onKeyDown={(event) => handleKeyDown(event, option.id)}
            ref={(node) => {
              if (node) buttons.current.set(option.id, node);
              else buttons.current.delete(option.id);
            }}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}
