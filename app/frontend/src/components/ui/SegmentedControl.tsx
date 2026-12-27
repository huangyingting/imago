import {
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactElement,
  type ReactNode,
  type Ref,
  useRef,
} from "react";

export interface SegmentedOption<T extends string | number> {
  id: T;
  label: ReactNode;
  disabled?: boolean;
  /** Optional DOM id on the option button (useful with `mode="tabs"`). */
  elementId?: string;
  /** Optional `aria-controls` target id (useful with `mode="tabs"`). */
  controls?: string;
  /** Optional extra classes on the option button. */
  className?: string;
}

interface SegmentedControlBaseProps<T extends string | number> {
  options: readonly SegmentedOption<T>[];
  ariaLabel?: string;
  ariaLabelledBy?: string;
  ariaDescribedBy?: string;
  /**
   * Interaction pattern:
   * - `"radiogroup"` (default): single required choice (`role="radiogroup"` / `role="radio"` / `aria-checked`)
   * - `"toggle"`: group of toggle buttons (`role="group"` / `aria-pressed`)
   * - `"tabs"`: tablist (`role="tablist"` / `role="tab"` / `aria-selected`) with roving arrow keys
   */
  mode?: "radiogroup" | "toggle" | "tabs";
  /**
   * Visual presentation:
   * - `"default"` (default): recessed segmented pill strip (`.segmented` / `.segmented__option`)
   * - `"tabs"`: flat panel tab strip (`.segmented--tabs` / `.segmented__tab`)
   */
  variant?: "default" | "tabs";
  /** Classes added to `segmented` (or replaces `segmented` when `bare` is true). */
  className?: string;
  /** When true, omit the default `segmented` wrapper class (e.g. tab strips with custom shell classes). */
  bare?: boolean;
  /** Extra class applied to every option button (replaces `segmented__option` when `bare` is true). */
  optionClassName?: string;
  id?: string;
  disabled?: boolean;
  groupRef?: Ref<HTMLDivElement>;
}

type SegmentedControlProps<T extends string | number> =
  | (SegmentedControlBaseProps<T> & {
      allowDeselect?: false;
      value: T;
      onChange: (value: T) => void;
    })
  | (SegmentedControlBaseProps<T> & {
      allowDeselect: true;
      value: T | null;
      onChange: (value: T | null) => void;
    });

const NEXT_KEYS = new Set(["ArrowRight", "ArrowDown"]);
const PREVIOUS_KEYS = new Set(["ArrowLeft", "ArrowUp"]);

/**
 * Shared segmented choice / toggle / tab control:
 * - `"radiogroup"` / `"tabs"` provide roving focus and Arrow/Home/End keyboard navigation.
 * - `"toggle"` renders a `role="group"` of `aria-pressed` buttons, optionally deselectable.
 */
export function SegmentedControl<T extends string | number>(
  props: SegmentedControlBaseProps<T> & {
    allowDeselect?: false;
    value: T;
    onChange: (value: T) => void;
  },
): ReactElement;
export function SegmentedControl<T extends string | number>(
  props: SegmentedControlBaseProps<T> & {
    allowDeselect: true;
    value: T | null;
    onChange: (value: T | null) => void;
  },
): ReactElement;
export function SegmentedControl<T extends string | number>({
  options,
  value,
  onChange,
  ariaLabel,
  ariaLabelledBy,
  ariaDescribedBy,
  mode = "radiogroup",
  variant = "default",
  allowDeselect = false,
  className,
  bare = false,
  optionClassName,
  id,
  disabled = false,
  groupRef,
}: SegmentedControlProps<T>): ReactElement {
  const buttons = useRef(new Map<T, HTMLButtonElement>());
  const enabled = options.filter((option) => !disabled && !option.disabled);
  const usesRovingFocus = mode === "radiogroup" || mode === "tabs";
  const tabStop = enabled.some((option) => option.id === value)
    ? value
    : enabled[0]?.id;

  const selectOption = (nextValue: T) => {
    if (allowDeselect) {
      (onChange as (v: T | null) => void)(nextValue === value ? null : nextValue);
    } else {
      (onChange as (v: T) => void)(nextValue);
    }
  };

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>, current: T) => {
    if (!usesRovingFocus) return;
    const index = enabled.findIndex((option) => option.id === current);
    let next: number | null = null;
    if (event.key === "Home") next = 0;
    else if (event.key === "End") next = enabled.length - 1;
    else if (NEXT_KEYS.has(event.key)) next = (index + 1) % enabled.length;
    else if (PREVIOUS_KEYS.has(event.key)) next = (index - 1 + enabled.length) % enabled.length;
    const target = next === null ? undefined : enabled[next]?.id;
    if (target === undefined) return;
    event.preventDefault();
    (onChange as (v: T) => void)(target);
    buttons.current.get(target)?.focus({ preventScroll: true });
  };

  const containerRole =
    mode === "tabs" ? "tablist" : mode === "toggle" ? "group" : "radiogroup";
  const defaultContainer =
    variant === "tabs" ? "segmented--tabs" : "segmented";
  const defaultOption =
    variant === "tabs" ? "segmented__tab" : "segmented__option";
  const containerClass = bare
    ? className ?? ""
    : className
      ? `${defaultContainer} ${className}`
      : defaultContainer;

  return (
    <div
      id={id}
      className={containerClass}
      role={containerRole}
      aria-label={ariaLabel}
      aria-labelledby={ariaLabelledBy}
      aria-describedby={ariaDescribedBy}
      ref={groupRef}
    >
      {options.map((option) => {
        const active = option.id === value;
        const btnClass = [
          bare ? "" : defaultOption,
          optionClassName ?? "",
          option.className ?? "",
          active ? "is-active" : "",
        ]
          .filter(Boolean)
          .join(" ");
        return (
          <button
            type="button"
            id={option.elementId}
            key={String(option.id)}
            className={btnClass}
            role={mode === "tabs" ? "tab" : mode === "radiogroup" ? "radio" : undefined}
            aria-checked={mode === "radiogroup" ? active : undefined}
            aria-selected={mode === "tabs" ? active : undefined}
            aria-pressed={mode === "toggle" ? active : undefined}
            aria-controls={option.controls}
            tabIndex={usesRovingFocus ? (option.id === tabStop ? 0 : -1) : undefined}
            disabled={disabled || option.disabled}
            onClick={() => selectOption(option.id)}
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
