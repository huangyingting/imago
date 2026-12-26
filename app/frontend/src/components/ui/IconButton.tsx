import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";

import { Tooltip } from "../Tooltip";

export type IconButtonVariant =
  | "default"
  | "quiet"
  | "soft"
  | "danger"
  | "media"
  | "rail";
export type IconButtonSize = "default" | "sm" | "xs";
export type TooltipPlacement = "top" | "bottom" | "left" | "right";

export type IconButtonTone = "accent" | "teal" | "error";
export type IconButtonBadgeTone = "accent" | "teal" | "danger";

export interface IconButtonProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label"> {
  /** Accessible label for the button and default tooltip text. */
  label: string;
  /** Override tooltip content, or pass `false` to render without a tooltip. */
  tooltip?: ReactNode | false;
  tooltipPlacement?: TooltipPlacement;
  tooltipOpenOnClick?: boolean;
  variant?: IconButtonVariant;
  tone?: IconButtonTone;
  danger?: boolean;
  size?: IconButtonSize;
  round?: boolean;
  active?: boolean;
  /** Optional compact corner counter/status badge (e.g. session count or "4K"). */
  badge?: ReactNode;
  badgeTone?: IconButtonBadgeTone;
  ref?: Ref<HTMLButtonElement>;
  children: ReactNode;
}

export function IconButton({
  label,
  tooltip,
  tooltipPlacement = "bottom",
  tooltipOpenOnClick = false,
  variant = "default",
  tone,
  danger = false,
  size = "default",
  round = false,
  active = false,
  badge,
  badgeTone = "accent",
  type = "button",
  className = "",
  children,
  ref,
  ...rest
}: IconButtonProps) {
  const toneClass =
    tone === "accent"
      ? "icon-button--accent-tint"
      : tone === "teal"
        ? "icon-button--teal"
        : tone === "error"
          ? "icon-button--error"
          : "";
  const classes = (
    variant === "media"
      ? [
          "media-btn",
          size === "sm" || size === "xs" ? "media-btn--sm" : "media-btn--md",
          active ? "is-active" : "",
          className,
        ]
      : variant === "rail"
        ? [
            "image-detail__rail-btn",
            danger ? "image-detail__rail-btn--danger" : "",
            active ? "is-active" : "",
            className,
          ]
        : [
            "icon-button",
            variant !== "default" ? `icon-button--${variant}` : "",
            toneClass,
            danger && variant !== "danger" ? "icon-button--danger" : "",
            size !== "default" ? `icon-button--${size}` : "",
            round ? "icon-button--round" : "",
            badge !== undefined && badge !== null && badge !== false
              ? "icon-button--badge-host"
              : "",
            active ? "is-active" : "",
            className,
          ]
  )
    .filter(Boolean)
    .join(" ");

  const badgeClass =
    badgeTone === "teal"
      ? "icon-button__badge icon-button__badge--teal"
      : badgeTone === "danger"
        ? "icon-button__badge icon-button__badge--danger"
        : "icon-button__badge";

  const button = (
    <button
      ref={ref}
      type={type}
      className={classes}
      aria-label={label}
      {...rest}
    >
      {children}
      {badge !== undefined && badge !== null && badge !== false && (
        <span className={badgeClass}>{badge}</span>
      )}
    </button>
  );

  if (tooltip === false) {
    return button;
  }

  return (
    <Tooltip
      label={tooltip ?? label}
      placement={tooltipPlacement}
      openOnClick={tooltipOpenOnClick}
    >
      {button}
    </Tooltip>
  );
}
