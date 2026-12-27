import { X } from "lucide-react";
import {
  type ReactNode,
  type RefObject,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import { dialogOpen, useScrollLock } from "../../hooks/useOverlay";
import { useI18n } from "../../i18n";
import { IconButton } from "./";

const MOBILE_SHEET_QUERY = "(max-width: 640px)";
const POPOVER_GAP = 8;
const VIEWPORT_EDGE = 12;
const MAX_POPOVER_HEIGHT = 640;
const MIN_POPOVER_HEIGHT = 260;

function isMobileSheet(): boolean {
  if (typeof window === "undefined") return false;
  return typeof window.matchMedia === "function"
    ? window.matchMedia(MOBILE_SHEET_QUERY).matches
    : window.innerWidth <= 640;
}

interface HeaderPopoverProps {
  open: boolean;
  id?: string;
  title: string;
  anchorRef?: RefObject<HTMLElement | null>;
  onClose: () => void;
  children: ReactNode;
}

/**
 * Top-right anchored non-modal popover for utility panels like the job queue.
 * On desktop it drops directly beneath its trigger button without dimming or
 * blocking the workspace; on small viewports it adapts into a bordered sheet.
 */
export function HeaderPopover({
  open,
  id,
  title,
  anchorRef,
  onClose,
  children,
}: HeaderPopoverProps) {
  const { t } = useI18n();
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const [mobile, setMobile] = useState(isMobileSheet);

  useEffect(() => {
    if (typeof window.matchMedia !== "function") return undefined;
    const media = window.matchMedia(MOBILE_SHEET_QUERY);
    const update = () => setMobile(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useScrollLock(open && mobile);

  const place = useCallback(() => {
    const panel = panelRef.current;
    if (!panel) return;
    if (isMobileSheet()) {
      panel.style.removeProperty("--popover-top");
      panel.style.removeProperty("--popover-right");
      panel.style.removeProperty("--popover-max-height");
      return;
    }
    const anchor = anchorRef?.current;
    if (!anchor) return;
    const rect = anchor.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) return;

    const top = Math.max(VIEWPORT_EDGE, Math.round(rect.bottom + POPOVER_GAP));
    const right = Math.max(
      VIEWPORT_EDGE,
      Math.round(window.innerWidth - rect.right),
    );
    const available = Math.round(window.innerHeight - top - VIEWPORT_EDGE);
    const maxHeight = Math.max(
      MIN_POPOVER_HEIGHT,
      Math.min(MAX_POPOVER_HEIGHT, available),
    );
    panel.style.setProperty("--popover-top", `${top}px`);
    panel.style.setProperty("--popover-right", `${right}px`);
    panel.style.setProperty("--popover-max-height", `${maxHeight}px`);
  }, [anchorRef]);

  useLayoutEffect(() => {
    if (!open) return undefined;
    place();
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, { passive: true });
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place);
    };
  }, [open, mobile, place]);

  useEffect(() => {
    if (!open) return undefined;
    panelRef.current?.focus({ preventScroll: true });

    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (!(target instanceof Node)) return;
      if (panelRef.current?.contains(target)) return;
      if (anchorRef?.current?.contains(target)) return;
      if (
        target instanceof Element &&
        target.closest('.notification-stack, [role="dialog"][aria-modal="true"]')
      ) {
        return;
      }
      closeRef.current();
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== "Escape" ||
        event.defaultPrevented ||
        event.isComposing ||
        dialogOpen()
      ) {
        return;
      }
      const target = event.target instanceof Element ? event.target : null;
      const childPopupOpen =
        target?.closest('[role="menu"], [role="listbox"]') ||
        panelRef.current?.querySelector('[aria-haspopup][aria-expanded="true"]');
      if (childPopupOpen) return;
      event.preventDefault();
      event.stopPropagation();
      closeRef.current();
      anchorRef?.current?.focus({ preventScroll: true });
    };

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [anchorRef, open]);

  if (!open) {
    return null;
  }

  const handleCloseClick = () => {
    onClose();
    anchorRef?.current?.focus({ preventScroll: true });
  };

  return (
    <div className="header-popover-layer">
      <button
        type="button"
        className="header-popover__scrim"
        onClick={handleCloseClick}
        aria-label={t("Close panel")}
        tabIndex={-1}
      />
      <div
        id={id}
        className="header-popover"
        role="dialog"
        aria-modal={mobile ? "true" : "false"}
        aria-label={title}
        tabIndex={-1}
        ref={panelRef}
      >
        <header className="header-popover__head">
          <h2>{title}</h2>
          <IconButton
            variant="quiet"
            size="sm"
            className="header-popover__close"
            onClick={handleCloseClick}
            label={t("Close panel")}
            tooltip={false}
          >
            <X size={15} aria-hidden="true" />
          </IconButton>
        </header>
        <div className="header-popover__body">{children}</div>
      </div>
    </div>
  );
}
