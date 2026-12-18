import { useEffect, useRef } from "react";

/** Nested overlays share one lock, so the last one out restores scrolling. */
let locks = 0;
const dialogStack: symbol[] = [];

export function lockScroll() {
  locks += 1;
  document.body.classList.add("modal-open");
}

export function unlockScroll() {
  locks = Math.max(0, locks - 1);
  if (locks === 0) {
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

    const focusables = () => [
      ...(dialogRef.current?.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      ) ?? []),
    ];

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
