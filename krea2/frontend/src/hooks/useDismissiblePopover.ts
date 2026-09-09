import {
  useCallback,
  useEffect,
  useRef,
  type FocusEvent,
  type RefObject,
} from "react";

interface DismissiblePopoverOptions {
  open: boolean;
  containerRef: RefObject<HTMLElement | null>;
  triggerRef: RefObject<HTMLElement | null>;
  onClose: () => void;
  initialFocusSelector?: string;
  keyboardNavigation?: boolean;
}

export function useDismissiblePopover({
  open,
  containerRef,
  triggerRef,
  onClose,
  initialFocusSelector = "button:not(:disabled)",
  keyboardNavigation = false,
}: DismissiblePopoverOptions) {
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const frame = window.requestAnimationFrame(() => {
      containerRef.current
        ?.querySelector<HTMLElement>(initialFocusSelector)
        ?.focus({ preventScroll: true });
    });
    const closeOutside = (event: PointerEvent) => {
      if (
        event.target instanceof Node
        && !containerRef.current?.contains(event.target)
      ) {
        closeRef.current();
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeRef.current();
        triggerRef.current?.focus({ preventScroll: true });
        return;
      }
      if (
        !keyboardNavigation
        || !["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)
      ) {
        return;
      }
      const items = [
        ...(containerRef.current?.querySelectorAll<HTMLElement>(
          '[role="menuitem"]:not(:disabled)',
        ) ?? []),
      ];
      if (!items.length || !items.includes(document.activeElement as HTMLElement)) {
        return;
      }
      event.preventDefault();
      const current = items.indexOf(document.activeElement as HTMLElement);
      const next =
        event.key === "Home"
          ? 0
          : event.key === "End"
            ? items.length - 1
            : event.key === "ArrowDown"
              ? (current + 1) % items.length
              : (current - 1 + items.length) % items.length;
      items[next]?.focus({ preventScroll: true });
    };
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [
    containerRef,
    initialFocusSelector,
    keyboardNavigation,
    open,
    triggerRef,
  ]);

  const onBlur = useCallback(
    (event: FocusEvent<HTMLElement>) => {
      if (!event.currentTarget.contains(event.relatedTarget)) {
        closeRef.current();
      }
    },
    [],
  );

  return { onBlur };
}
