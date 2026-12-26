import { useEffect, useRef, useSyncExternalStore } from "react";

/** Nested overlays share one lock, so the last one out restores scrolling. */
let locks = 0;
const dialogStack: symbol[] = [];
const dialogListeners = new Set<() => void>();

function notifyDialogListeners() {
  dialogListeners.forEach((listener) => listener());
}

function subscribeDialogOpen(listener: () => void) {
  dialogListeners.add(listener);
  return () => {
    dialogListeners.delete(listener);
  };
}

/** True while any dialog (modal, drawer, image viewer) is open. */
export function dialogOpen(): boolean {
  return dialogStack.length > 0;
}

/** Reactive mirror of `dialogOpen()` for chrome elements such as notifications. */
export function useDialogOpen(): boolean {
  return useSyncExternalStore(subscribeDialogOpen, dialogOpen, () => false);
}

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function isElementFocusable(element: HTMLElement): boolean {
  if (element.hasAttribute("disabled") || element.hasAttribute("hidden")) {
    return false;
  }
  if (element.closest("[inert], [aria-hidden='true'], [hidden]")) {
    return false;
  }
  return true;
}

function getFocusableElements(
  root: HTMLElement | null | undefined,
): HTMLElement[] {
  if (!root) return [];
  return [...root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)].filter(
    isElementFocusable,
  );
}

function lockScroll() {
  locks += 1;
  document.documentElement.classList.add("modal-open");
  document.body.classList.add("modal-open");
}

function unlockScroll() {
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

export interface DialogFocusOptions {
  /**
   * Keys the dialog handles itself, called first while it is the top layer.
   * Return true when the key was handled (or must be ignored), which skips
   * the default Escape-to-close and the Tab trap.
   */
  onKeyDown?: (event: KeyboardEvent) => boolean;
  /** Called instead of focusing the opener when it has left the document. */
  onRestoreFocus?: () => void;
}

/**
 * Traps Tab inside the dialog, closes it on Escape, and hands focus back to
 * whatever opened it. Dialogs stack: only the top one reacts to keys.
 */
export function useDialogFocus(
  active: boolean,
  onClose: () => void,
  dialogRef: React.RefObject<HTMLElement | null>,
  initialFocusRef?: React.RefObject<HTMLElement | null>,
  options: DialogFocusOptions = {},
) {
  const closeRef = useRef(onClose);
  const optionsRef = useRef(options);
  const dialogTokenRef = useRef(Symbol("dialog"));
  closeRef.current = onClose;
  optionsRef.current = options;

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
    notifyDialogListeners();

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
      if (optionsRef.current.onKeyDown?.(event)) {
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
      if (index >= 0) {
        dialogStack.splice(index, 1);
        notifyDialogListeners();
      }
      if (previousFocus?.isConnected) {
        previousFocus.focus({ preventScroll: true });
      } else {
        optionsRef.current.onRestoreFocus?.();
      }
    };
  }, [active, dialogRef, initialFocusRef]);
}
