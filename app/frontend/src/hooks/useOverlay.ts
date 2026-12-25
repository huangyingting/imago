import { useEffect, useRef } from "react";

/** Nested overlays share one lock, so the last one out restores scrolling. */
let locks = 0;
const dialogStack: symbol[] = [];

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function isElementFocusable(element: HTMLElement): boolean {
  if (element.hasAttribute("disabled") || element.hasAttribute("hidden")) {
    return false;
  }
  if (element.closest("[inert], [aria-hidden='true'], [hidden]")) {
    return false;
  }
  return true;
}

export function getFocusableElements(
  root: HTMLElement | null | undefined,
): HTMLElement[] {
  if (!root) return [];
  return [...root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)].filter(
    isElementFocusable,
  );
}

/**
 * Registers a non-standard dialog (e.g. Lightbox) in the shared overlay stack
 * so nested modals opened above it take exclusive Escape/keyboard precedence.
 */
export function useDialogLayer(active: boolean) {
  const tokenRef = useRef(Symbol("dialog-layer"));
  const isTop = () => dialogStack[dialogStack.length - 1] === tokenRef.current;

  useEffect(() => {
    if (!active) return;
    const token = tokenRef.current;
    dialogStack.push(token);
    return () => {
      const index = dialogStack.lastIndexOf(token);
      if (index >= 0) dialogStack.splice(index, 1);
    };
  }, [active]);

  return { isTop };
}

export function lockScroll() {
  locks += 1;
  document.documentElement.classList.add("modal-open");
  document.body.classList.add("modal-open");
}

export function unlockScroll() {
  locks = Math.max(0, locks - 1);
  if (locks === 0) {
    document.documentElement.classList.remove("modal-open");
    document.body.classList.remove("modal-open");
  }
}

export function useScrollLock(active: boolean) {
  useEffect(() => {
    if (!active) {
      return;
    }
    lockScroll();
    return unlockScroll;
  }, [active]);
}

/**
 * Traps Tab inside the dialog, closes it on Escape, and hands focus back to
 * whatever opened it.
 */
export function useDialogFocus(
  active: boolean,
  onClose: () => void,
  dialogRef: React.RefObject<HTMLElement | null>,
  initialFocusRef?: React.RefObject<HTMLElement | null>,
) {
  const closeRef = useRef(onClose);
  const dialogTokenRef = useRef(Symbol("dialog"));
  closeRef.current = onClose;

  useEffect(() => {
    if (!active) {
      return;
    }
    const previousFocus =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    const token = dialogTokenRef.current;
    dialogStack.push(token);

    const focusables = () => getFocusableElements(dialogRef.current);

    const initialFocus = initialFocusRef?.current;
    if (
      initialFocus &&
      !(
        "disabled" in initialFocus &&
        (initialFocus as HTMLButtonElement | HTMLInputElement).disabled
      )
    ) {
      initialFocus.focus({ preventScroll: true });
    } else {
      focusables()[0]?.focus({ preventScroll: true });
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented
        || dialogStack[dialogStack.length - 1] !== token
      ) {
        return;
      }
      if (event.key === "Escape" && !event.isComposing) {
        const target = event.target instanceof Element ? event.target : null;
        const childPopupOpen =
          target?.closest('[role="menu"], [role="listbox"]')
          || dialogRef.current?.querySelector(
            '[aria-haspopup][aria-expanded="true"]',
          );
        if (childPopupOpen) return;
        event.preventDefault();
        event.stopPropagation();
        closeRef.current();
        return;
      }
      if (event.key !== "Tab") {
        return;
      }
      const items = focusables();
      if (items.length === 0) {
        event.preventDefault();
        return;
      }
      const first = items[0];
      const last = items.at(-1);
      const inside = dialogRef.current?.contains(document.activeElement);
      if (event.shiftKey && (document.activeElement === first || !inside)) {
        event.preventDefault();
        last?.focus({ preventScroll: true });
      } else if (
        !event.shiftKey &&
        (document.activeElement === last || !inside)
      ) {
        event.preventDefault();
        first?.focus({ preventScroll: true });
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      const index = dialogStack.lastIndexOf(token);
      if (index >= 0) dialogStack.splice(index, 1);
      previousFocus?.focus({ preventScroll: true });
    };
  }, [active, dialogRef, initialFocusRef]);
}
