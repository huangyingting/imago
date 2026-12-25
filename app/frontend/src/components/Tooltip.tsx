import {
  Children,
  cloneElement,
  isValidElement,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
  type Ref,
} from "react";
import { createPortal } from "react-dom";

type Placement = "top" | "bottom" | "left" | "right";

interface TooltipProps {
  label: ReactNode;
  placement?: Placement;
  /** Milliseconds of hover before the bubble appears. */
  delay?: number;
  /** Let informational anchors reveal the hint when tapped or clicked. */
  openOnClick?: boolean;
  children: ReactElement;
}

const GAP = 9;
const EDGE = 8;

let dismissActiveTooltip: (() => void) | null = null;

interface Position {
  x: number;
  y: number;
  placement: Placement;
}

function place(
  anchor: DOMRect,
  bubble: DOMRect,
  preferred: Placement,
): Position {
  const fits = {
    top: anchor.top - bubble.height - GAP >= EDGE,
    bottom: anchor.bottom + bubble.height + GAP <= window.innerHeight - EDGE,
    left: anchor.left - bubble.width - GAP >= EDGE,
    right: anchor.right + bubble.width + GAP <= window.innerWidth - EDGE,
  };
  const opposite: Record<Placement, Placement> = {
    top: "bottom",
    bottom: "top",
    left: "right",
    right: "left",
  };
  const perpendicular: Record<Placement, Placement[]> = {
    top: ["left", "right"],
    bottom: ["left", "right"],
    left: ["top", "bottom"],
    right: ["top", "bottom"],
  };
  const candidates = [
    preferred,
    opposite[preferred],
    ...perpendicular[preferred],
  ];
  const placement = candidates.find((candidate) => fits[candidate]) ?? preferred;
  const clamp = (value: number, size: number, limit: number) =>
    Math.max(EDGE, Math.min(value, limit - size - EDGE));

  if (placement === "top" || placement === "bottom") {
    return {
      placement,
      x: clamp(
        anchor.left + anchor.width / 2 - bubble.width / 2,
        bubble.width,
        window.innerWidth,
      ),
      y: clamp(
        placement === "top"
          ? anchor.top - bubble.height - GAP
          : anchor.bottom + GAP,
        bubble.height,
        window.innerHeight,
      ),
    };
  }
  return {
    placement,
    x: clamp(
      placement === "left"
        ? anchor.left - bubble.width - GAP
        : anchor.right + GAP,
      bubble.width,
      window.innerWidth,
    ),
    y: clamp(
      anchor.top + anchor.height / 2 - bubble.height / 2,
      bubble.height,
      window.innerHeight,
    ),
  };
}

/**
 * Hover and focus tooltip that replaces the platform `title` bubble, so hints
 * appear instantly and share the interface typography.
 *
 * The bubble is decorative: interactive anchors carry their own accessible
 * name, so it is hidden from assistive technology rather than duplicated.
 * Coordinates are written through the CSSOM instead of a `style` attribute,
 * which keeps the strict `style-src 'self'` policy intact.
 */
export function Tooltip({
  label,
  placement = "top",
  delay = 140,
  openOnClick = false,
  children,
}: TooltipProps) {
  const [open, setOpen] = useState(false);
  const anchorRef = useRef<HTMLElement | null>(null);
  const bubbleRef = useRef<HTMLDivElement | null>(null);
  const timerRef = useRef<number | null>(null);
  const pointerDownRef = useRef(false);
  const id = `${useId()}-tip`;

  const cancel = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const hide = useCallback(() => {
    cancel();
    if (dismissActiveTooltip === hide) {
      dismissActiveTooltip = null;
    }
    setOpen(false);
  }, [cancel]);

  const openNow = useCallback(() => {
    if (dismissActiveTooltip && dismissActiveTooltip !== hide) {
      dismissActiveTooltip();
    }
    dismissActiveTooltip = hide;
    setOpen(true);
  }, [hide]);

  const show = useCallback(
    (immediate: boolean) => {
      cancel();
      if (immediate || delay <= 0) {
        openNow();
        return;
      }
      timerRef.current = window.setTimeout(openNow, delay);
    },
    [cancel, delay, openNow],
  );

  useEffect(
    () => () => {
      cancel();
      if (dismissActiveTooltip === hide) {
        dismissActiveTooltip = null;
      }
    },
    [cancel, hide],
  );

  useEffect(() => {
    if (!open) {
      return;
    }
    const reposition = () => {
      const anchor = anchorRef.current?.getBoundingClientRect();
      const bubble = bubbleRef.current;
      if (!anchor || !bubble) {
        return;
      }
      const next = place(anchor, bubble.getBoundingClientRect(), placement);
      bubble.style.setProperty("--tip-x", `${Math.round(next.x)}px`);
      bubble.style.setProperty("--tip-y", `${Math.round(next.y)}px`);
      bubble.dataset.placement = next.placement;
      bubble.dataset.ready = "true";
    };
    reposition();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        hide();
      }
    };
    const onPointerMove = (event: PointerEvent) => {
      const anchor = anchorRef.current;
      if (
        !anchor ||
        !(event.target instanceof Node) ||
        !anchor.contains(event.target)
      ) {
        hide();
      }
    };
    const onVisibilityChange = () => {
      if (document.hidden) {
        hide();
      }
    };
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    window.addEventListener("blur", hide);
    window.addEventListener("keydown", onKeyDown);
    document.addEventListener("pointermove", onPointerMove, true);
    document.addEventListener("pointerdown", hide, true);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
      window.removeEventListener("blur", hide);
      window.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("pointermove", onPointerMove, true);
      document.removeEventListener("pointerdown", hide, true);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [hide, open, placement]);

  const emptyLabel =
    label === null ||
    label === undefined ||
    label === false ||
    (typeof label === "string" && label.trim() === "");

  if (!isValidElement(children) || emptyLabel) {
    return children;
  }

  const child = Children.only(children) as ReactElement<
    Record<string, unknown> & { ref?: Ref<HTMLElement> }
  >;
  const childProps = child.props;

  const wrap =
    (name: string, handler: (event: never) => void) =>
    (event: never) => {
      (childProps[name] as ((event: never) => void) | undefined)?.(event);
      handler(event);
    };

  const anchor = cloneElement(child, {
    ref: (node: HTMLElement | null) => {
      anchorRef.current = node;
      const ref = childProps.ref;
      if (typeof ref === "function") {
        ref(node);
      } else if (ref && typeof ref === "object") {
        (ref as { current: HTMLElement | null }).current = node;
      }
    },
    onPointerEnter: wrap("onPointerEnter", (event: PointerEvent) => {
      if (event.pointerType !== "touch") {
        show(false);
      }
    }),
    onPointerLeave: wrap("onPointerLeave", () => {
      pointerDownRef.current = false;
      hide();
    }),
    onMouseLeave: wrap("onMouseLeave", hide),
    onPointerDown: wrap("onPointerDown", () => {
      pointerDownRef.current = true;
      hide();
    }),
    onPointerUp: wrap("onPointerUp", () => {
      pointerDownRef.current = false;
    }),
    onPointerCancel: wrap("onPointerCancel", () => {
      pointerDownRef.current = false;
      hide();
    }),
    onClick: wrap("onClick", () => {
      if (openOnClick && !open) {
        show(true);
      } else {
        hide();
      }
    }),
    onFocus: wrap("onFocus", () => {
      if (!pointerDownRef.current) {
        show(true);
      }
    }),
    onBlur: wrap("onBlur", hide),
  });

  return (
    <>
      {anchor}
      {open &&
        createPortal(
          <div
            className="tooltip"
            id={id}
            role="tooltip"
            aria-hidden="true"
            ref={bubbleRef}
          >
            {label}
          </div>,
          document.body,
        )}
    </>
  );
}
