import { Minus, Plus, RotateCcw } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";

import { Tooltip } from "../Tooltip";
import type { TooltipPlacement } from "./IconButton";

export interface HudButtonProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label"> {
  label: string;
  tooltip?: ReactNode | false;
  tooltipPlacement?: TooltipPlacement;
  active?: boolean;
  ref?: Ref<HTMLButtonElement>;
  children: ReactNode;
}

export function HudButton({
  label,
  tooltip,
  tooltipPlacement = "top",
  active = false,
  type = "button",
  className = "",
  children,
  ref,
  ...rest
}: HudButtonProps) {
  const button = (
    <button
      ref={ref}
      type={type}
      className={`media-hud__btn ${active ? "is-active" : ""} ${className}`.trim()}
      aria-label={label}
      {...rest}
    >
      {children}
    </button>
  );

  if (tooltip === false) return button;
  return (
    <Tooltip label={tooltip ?? label} placement={tooltipPlacement}>
      {button}
    </Tooltip>
  );
}

export interface HudChipProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label"> {
  label: string;
  tooltip?: ReactNode | false;
  tooltipPlacement?: TooltipPlacement;
  active?: boolean;
  hinted?: boolean;
  ref?: Ref<HTMLButtonElement>;
  children: ReactNode;
}

export function HudChip({
  label,
  tooltip,
  tooltipPlacement = "top",
  active = false,
  hinted = false,
  type = "button",
  className = "",
  children,
  ref,
  ...rest
}: HudChipProps) {
  const button = (
    <button
      ref={ref}
      type={type}
      className={[
        "media-hud__chip",
        active ? "is-active" : "",
        hinted ? "is-hinted media-hud__chip--hinted" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      aria-label={label}
      {...rest}
    >
      {children}
    </button>
  );

  if (tooltip === false) return button;
  return (
    <Tooltip label={tooltip ?? label} placement={tooltipPlacement}>
      {button}
    </Tooltip>
  );
}

export interface MediaPillButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement> {
  tone?: "default" | "accent";
  ref?: Ref<HTMLButtonElement>;
  children: ReactNode;
}

export function MediaPillButton({
  tone = "default",
  type = "button",
  className = "",
  children,
  ref,
  ...rest
}: MediaPillButtonProps) {
  const classes = [
    "media-btn",
    "media-btn--pill",
    tone === "accent" ? "media-btn--accent" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <button ref={ref} type={type} className={classes} {...rest}>
      {children}
    </button>
  );
}

export interface ZoomHudProps {
  /** Formatted zoom level, e.g. `"150%"`. */
  zoomPercent: string;
  isZoomed: boolean;
  canZoomOut?: boolean;
  onZoomOut: () => void;
  onZoomIn: () => void;
  onActualSize: () => void;
  onResetZoom?: () => void;
  actualSizeActive?: boolean;
  actualSizeClassName?: string;
  /**
   * `"live"` shows a live-region percentage plus a separate reset button when zoomed.
   * `"toggle"` makes the readout itself toggle between Fit and 1:1.
   */
  readoutMode?: "live" | "toggle";
  readoutClassName?: string;
  ariaLabel: string;
  zoomOutLabel: string;
  zoomInLabel: string;
  actualSizeLabel: string;
  resetLabel?: string;
  fitLabel?: string;
  /** Include standard `-`, `0`, `+`, `1` aria-keyshortcuts hints. */
  shortcuts?: boolean;
  role?: "group" | "toolbar";
  leading?: ReactNode;
  trailing?: ReactNode;
  dataZoomHud?: boolean;
  className?: string;
  onPointerEnter?: () => void;
  onPointerLeave?: () => void;
}

export function ZoomHud({
  zoomPercent,
  isZoomed,
  canZoomOut,
  onZoomOut,
  onZoomIn,
  onActualSize,
  onResetZoom,
  actualSizeActive = false,
  actualSizeClassName = "",
  readoutMode = "live",
  readoutClassName = "",
  ariaLabel,
  zoomOutLabel,
  zoomInLabel,
  actualSizeLabel,
  resetLabel = "Reset zoom",
  fitLabel = "Fit",
  shortcuts = false,
  role = "group",
  leading,
  trailing,
  dataZoomHud = true,
  className = "",
  onPointerEnter,
  onPointerLeave,
}: ZoomHudProps) {
  const allowZoomOut = canZoomOut ?? isZoomed;

  return (
    <div
      className={`media-hud ${className}`.trim()}
      data-zoom-hud={dataZoomHud ? "true" : undefined}
      role={role}
      aria-label={ariaLabel}
      onPointerEnter={onPointerEnter}
      onPointerLeave={onPointerLeave}
    >
      {leading}

      <Tooltip label={zoomOutLabel} placement="top">
        <button
          type="button"
          className="media-hud__btn"
          onClick={onZoomOut}
          disabled={!allowZoomOut}
          aria-label={zoomOutLabel}
          aria-keyshortcuts={shortcuts ? "-" : undefined}
        >
          <Minus size={14} aria-hidden="true" />
        </button>
      </Tooltip>

      {readoutMode === "toggle" ? (
        <Tooltip
          label={isZoomed ? resetLabel : actualSizeLabel}
          placement="top"
        >
          <button
            type="button"
            className={`media-hud__readout ${readoutClassName} ${
              isZoomed ? "is-active" : ""
            }`.trim()}
            onClick={() => (isZoomed ? onResetZoom?.() : onActualSize())}
            aria-label={isZoomed ? resetLabel : actualSizeLabel}
            aria-keyshortcuts={shortcuts ? "0" : undefined}
          >
            {isZoomed ? zoomPercent : fitLabel}
          </button>
        </Tooltip>
      ) : (
        <span
          className={`media-hud__readout ${readoutClassName}`.trim()}
          aria-live="polite"
        >
          {zoomPercent}
        </span>
      )}

      <Tooltip label={zoomInLabel} placement="top">
        <button
          type="button"
          className="media-hud__btn"
          onClick={onZoomIn}
          aria-label={zoomInLabel}
          aria-keyshortcuts={shortcuts ? "+" : undefined}
        >
          <Plus size={14} aria-hidden="true" />
        </button>
      </Tooltip>

      <Tooltip label={actualSizeLabel} placement="top">
        <button
          type="button"
          className={`media-hud__chip ${actualSizeClassName} ${
            actualSizeActive ? "is-active" : ""
          }`.trim()}
          onClick={onActualSize}
          aria-pressed={actualSizeActive || undefined}
          aria-label={actualSizeLabel}
          aria-keyshortcuts={shortcuts ? "1" : undefined}
        >
          1:1
        </button>
      </Tooltip>

      {readoutMode === "live" && isZoomed && onResetZoom && (
        <Tooltip label={resetLabel} placement="top">
          <button
            type="button"
            className="media-hud__btn"
            aria-label={resetLabel}
            onClick={onResetZoom}
          >
            <RotateCcw size={13} aria-hidden="true" />
          </button>
        </Tooltip>
      )}

      {trailing}
    </div>
  );
}
