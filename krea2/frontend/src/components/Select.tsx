import { Check, ChevronDown } from "lucide-react";
import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";

/** Keep in sync with the `.select__menu` max-height in the stylesheet. */
const MENU_MAX_HEIGHT = 250;

export interface SelectOption {
  value: string;
  label: string;
  hint?: string;
}

interface SelectProps {
  id: string;
  value: string;
  options: readonly SelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  describedBy?: string;
  invalid?: boolean;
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
  placeholder = "Select",
  describedBy,
  invalid = false,
}: SelectProps) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const listId = `${useId()}-listbox`;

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
    const rect = trigger.getBoundingClientRect();
    const below = window.innerHeight - rect.bottom - 12;
    const above = rect.top - 12;
    const content =
      menu.scrollHeight > 0 ? menu.scrollHeight + 12 : MENU_MAX_HEIGHT;
    const wanted = Math.min(MENU_MAX_HEIGHT, content);
    const up = below < wanted && above > below;
    menu.style.setProperty("--menu-x", `${Math.round(rect.left)}px`);
    menu.style.setProperty("--menu-w", `${Math.round(rect.width)}px`);
    menu.style.setProperty(
      "--menu-y",
      `${Math.round(up ? rect.top - 6 : rect.bottom + 6)}px`,
    );
    menu.style.setProperty(
      "--menu-max",
      `${Math.round(Math.max(132, Math.min(MENU_MAX_HEIGHT, up ? above : below)))}px`,
    );
    menu.dataset.placement = up ? "up" : "down";
  }, []);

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
    const selectedOption = listRef.current?.querySelector<HTMLElement>(
      '[aria-selected="true"]',
    );
    selectedOption?.scrollIntoView?.({ block: "nearest" });
  }, [open, place]);

  const openAt = (index: number) => {
    setActive(Math.max(0, Math.min(options.length - 1, index)));
    setOpen(true);
  };

  const handleKeyDown = (event: React.KeyboardEvent) => {
    const start = selectedIndex >= 0 ? selectedIndex : 0;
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
    <div className={`select ${open ? "is-open" : ""}`} ref={rootRef}>
      <button
        type="button"
        id={id}
        ref={triggerRef}
        className={`select__trigger ${invalid ? "is-invalid" : ""}`}
        role="combobox"
        aria-controls={listId}
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-describedby={describedBy}
        aria-invalid={invalid || undefined}
        aria-activedescendant={open ? `${listId}-${active}` : undefined}
        onClick={() => (open ? close(false) : openAt(selectedIndex))}
        onKeyDown={handleKeyDown}
      >
        <span className={selected ? "" : "select__placeholder"}>
          {selected ? selected.label : placeholder}
        </span>
        <ChevronDown size={16} aria-hidden="true" />
      </button>

      {open &&
        createPortal(
          <ul
            className="select__menu"
            id={listId}
            role="listbox"
            ref={listRef}
            onKeyDown={handleKeyDown}
          >
            {options.map((option, index) => (
              <li
                key={option.value}
                id={`${listId}-${index}`}
                role="option"
                aria-selected={option.value === value}
                className={`select__option ${
                  index === active ? "is-active" : ""
                }`}
                onMouseEnter={() => setActive(index)}
                onClick={() => commit(index)}
              >
                <span>
                  {option.label}
                  {option.hint && <small>{option.hint}</small>}
                </span>
                {option.value === value && (
                  <Check size={14} aria-hidden="true" />
                )}
              </li>
            ))}
          </ul>,
          document.body,
        )}
    </div>
  );
}
