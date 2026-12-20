import { Check, ChevronDown } from "lucide-react";
import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import type { ReactNode } from "react";
import { createPortal } from "react-dom";
import { useI18n } from "../i18n";

/** Keep in sync with the `.select__menu` max-height in the stylesheet. */
const MENU_MAX_HEIGHT = 250;

/** Breathing room kept between the menu and the viewport edge. */
const EDGE = 8;
const TYPEAHEAD_RESET_MS = 700;

export interface SelectOption {
  value: string;
  label: string;
  hint?: string;
  /** Optional section header rendered when the group changes between adjacent options. */
  group?: string;
  /** Shown before the label in both the trigger and the menu. */
  icon?: ReactNode;
}

interface SelectProps {
  id: string;
  value: string;
  options: readonly SelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  describedBy?: string;
  invalid?: boolean;
  compact?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  showHintInTrigger?: boolean;
}

/**
 * Listbox-backed replacement for the native select, so the closed control and
 * its menu share the interface typography instead of the platform widget.
 */
export function Select({
  id,
  value,
  options,
  onChange,
  placeholder,
  describedBy,
  invalid = false,
  compact = false,
  disabled = false,
  ariaLabel,
  showHintInTrigger = false,
}: SelectProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const typeaheadRef = useRef({ value: "", at: 0 });
  const listId = `${useId()}-listbox`;

  useEffect(() => {
    if (disabled) setOpen(false);
  }, [disabled]);

  const selectedIndex = options.findIndex((option) => option.value === value);
  const selected = selectedIndex >= 0 ? options[selectedIndex] : null;

  const close = useCallback((focusTrigger: boolean) => {
    setOpen(false);
    if (focusTrigger) {
      triggerRef.current?.focus({ preventScroll: true });
    }
  }, []);

  const commit = useCallback(
    (index: number) => {
      const option = options[index];
      if (option) {
        onChange(option.value);
      }
      close(true);
    },
    [close, onChange, options],
  );

  /**
   * The menu is portalled to the body so no scroll container can clip it, which
   * means its position has to be written by hand. Values go through the CSSOM
   * rather than a `style` attribute to stay inside the `style-src 'self'` CSP.
   */
  const place = useCallback(() => {
    const trigger = triggerRef.current;
    const menu = listRef.current;
    if (!trigger || !menu) {
      return;
    }
    // The portal sits outside the composer's inherited control density.
    const style = getComputedStyle(trigger);
    menu.style.setProperty("--menu-control-height", style.minHeight);
    menu.style.setProperty("--menu-control-font-size", style.fontSize);
    menu.style.setProperty("--menu-control-padding-block", style.paddingBlock);
    const rect = trigger.getBoundingClientRect();
    const hasGroups = options.some((option) => Boolean(option.group));
    const hasLongHints = options.some((option) => (option.hint?.length ?? 0) > 14);
    const maxHeight = hasGroups || hasLongHints ? 340 : MENU_MAX_HEIGHT;
    const below = window.innerHeight - rect.bottom - 12;
    const above = rect.top - 12;
    const content =
      menu.scrollHeight > 0 ? menu.scrollHeight + 12 : maxHeight;
    const wanted = Math.min(maxHeight, content);
    const up = below < wanted && above > below;
    const room = window.innerWidth - EDGE * 2;
    const minMenuWidth = hasGroups ? 288 : 0;
    const width = Math.min(room, Math.max(Math.round(rect.width), minMenuWidth));
    let x = rect.left;
    if (x + width > window.innerWidth - EDGE) {
      x = rect.right - width;
    }
    x = Math.max(EDGE, Math.min(x, window.innerWidth - width - EDGE));
    menu.style.setProperty("--menu-x", `${Math.round(x)}px`);
    menu.style.setProperty("--menu-w", `${width}px`);
    menu.style.setProperty(
      "--menu-y",
      `${Math.round(up ? rect.top - 6 : rect.bottom + 6)}px`,
    );
    menu.style.setProperty(
      "--menu-max",
      `${Math.round(Math.max(132, Math.min(maxHeight, up ? above : below)))}px`,
    );
    menu.dataset.placement = up ? "up" : "down";
    if (hasLongHints) {
      menu.dataset.multilineHints = "true";
    } else {
      delete menu.dataset.multilineHints;
    }
  }, [options]);

  useEffect(() => {
    if (!open) {
      return;
    }
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node;
      if (
        !rootRef.current?.contains(target) &&
        !listRef.current?.contains(target)
      ) {
        setOpen(false);
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
    };
  }, [open]);

  useEffect(() => {
    if (!open) {
      return;
    }
    // Reposition rather than close: closing here would fight the open-time
    // `scrollIntoView` below, which itself emits a scroll event.
    const onScroll = (event: Event) => {
      if (listRef.current?.contains(event.target as Node)) {
        return;
      }
      place();
    };
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("resize", place);
    };
  }, [open, place]);

  useLayoutEffect(() => {
    if (!open) {
      return;
    }
    place();
  }, [open, place]);

  useLayoutEffect(() => {
    const menu = listRef.current;
    const option = menu?.querySelector(`[id="${CSS.escape(`${listId}-${active}`)}"]`);
    if (!open || !menu || !(option instanceof HTMLElement)) return;
    // Scroll only the list, never the page or the inspector behind it.
    const top = option.offsetTop;
    const bottom = top + option.offsetHeight;
    if (top < menu.scrollTop) menu.scrollTop = top;
    else if (bottom > menu.scrollTop + menu.clientHeight) {
      menu.scrollTop = bottom - menu.clientHeight;
    }
  }, [active, listId, open]);

  const openAt = (index: number) => {
    setActive(Math.max(0, Math.min(options.length - 1, index)));
    setOpen(true);
  };

  const handleKeyDown = (event: React.KeyboardEvent) => {
    const start = selectedIndex >= 0 ? selectedIndex : 0;
    if (
      event.key.length === 1
      && event.key !== " "
      && !event.altKey
      && !event.ctrlKey
      && !event.metaKey
      && !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      const now = Date.now();
      const typed = event.key.toLocaleLowerCase();
      const previous =
        now - typeaheadRef.current.at <= TYPEAHEAD_RESET_MS
          ? typeaheadRef.current.value
          : "";
      let query = `${previous}${typed}`;
      const findMatch = (candidate: string) => {
        for (let offset = 1; offset <= options.length; offset += 1) {
          const index = (active + offset) % options.length;
          if (
            options[index]?.label.toLocaleLowerCase().startsWith(candidate)
          ) {
            return index;
          }
        }
        return -1;
      };
      let match = findMatch(query);
      if (match < 0 && previous) {
        query = typed;
        match = findMatch(query);
      }
      typeaheadRef.current = { value: query, at: now };
      if (match >= 0) {
        setActive(match);
        if (!open) setOpen(true);
      }
      return;
    }
    if (!open) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        openAt(start);
      } else if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openAt(start);
      }
      return;
    }

    switch (event.key) {
      case "Escape":
        event.preventDefault();
        event.stopPropagation();
        close(true);
        break;
      case "Tab":
        setOpen(false);
        break;
      case "ArrowDown":
        event.preventDefault();
        setActive((index) => Math.min(options.length - 1, index + 1));
        break;
      case "ArrowUp":
        event.preventDefault();
        setActive((index) => Math.max(0, index - 1));
        break;
      case "Home":
        event.preventDefault();
        setActive(0);
        break;
      case "End":
        event.preventDefault();
        setActive(options.length - 1);
        break;
      case "Enter":
      case " ":
        event.preventDefault();
        commit(active);
        break;
      default:
        break;
    }
  };

  return (
    <div
      className={`select ${open ? "is-open" : ""}`}
      data-compact={compact || undefined}
      ref={rootRef}
    >
      <button
        type="button"
        disabled={disabled}
        id={id}
        ref={triggerRef}
        className={`select__trigger ${invalid ? "is-invalid" : ""}`}
        title={
          selected
            ? selected.hint
              ? `${selected.label} (${selected.hint})`
              : selected.label
            : undefined
        }
        role="combobox"
        aria-label={ariaLabel}
        aria-controls={listId}
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-describedby={describedBy}
        aria-invalid={invalid || undefined}
        aria-activedescendant={open ? `${listId}-${active}` : undefined}
        onClick={() => (open ? close(false) : openAt(selectedIndex))}
        onKeyDown={handleKeyDown}
      >
        {selected?.icon}
        <span
          className={`select__current ${selected ? "" : "select__placeholder"}`.trim()}
        >
          {selected ? selected.label : (placeholder ?? t("Select"))}
        </span>
        {showHintInTrigger && selected?.hint && (
          <small className="select__trigger-hint">{selected.hint}</small>
        )}
        <ChevronDown size={16} aria-hidden="true" />
      </button>

      {open &&
        createPortal(
          <ul
            className="select__menu"
            data-compact={compact || undefined}
            id={listId}
            role="listbox"
            aria-labelledby={id}
            ref={listRef}
            onKeyDown={handleKeyDown}
          >
            {options.map((option, index) => {
              const prevGroup = index > 0 ? options[index - 1]?.group : undefined;
              const showGroup = Boolean(option.group && option.group !== prevGroup);
              return (
                <li key={option.value} className="select__entry" role="presentation">
                  {showGroup && (
                    <div className="select__group" aria-hidden="true">
                      {option.group}
                    </div>
                  )}
                  <div
                    id={`${listId}-${index}`}
                    role="option"
                    aria-selected={option.value === value}
                    className={`select__option ${
                      index === active ? "is-active" : ""
                    }`}
                    onMouseEnter={() => setActive(index)}
                    onClick={() => commit(index)}
                  >
                    {option.icon}
                    <span>
                      <span className="select__label">{option.label}</span>
                      {option.hint && <small>{option.hint}</small>}
                    </span>
                    {option.value === value && (
                      <Check size={14} aria-hidden="true" />
                    )}
                  </div>
                </li>
              );
            })}
          </ul>,
          document.body,
        )}
    </div>
  );
}
