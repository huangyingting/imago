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

export interface IconButtonProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label"> {
  /** Accessible label for the button and default tooltip text. */
  label: string;
  /** Override tooltip content, or pass `false` to render without a tooltip. */
  tooltip?: ReactNode | false;
  tooltipPlacement?: TooltipPlacement;
  tooltipOpenOnClick?: boolean;
  variant?: IconButtonVariant;
  danger?: boolean;
  size?: IconButtonSize;
  round?: boolean;
  active?: boolean;
  ref?: Ref<HTMLButtonElement>;
  children: ReactNode;
}

export function IconButton({
  label,
  tooltip,
  tooltipPlacement = "bottom",
  tooltipOpenOnClick = false,
  variant = "default",
  danger = false,
  size = "default",
  round = false,
  active = false,
  type = "button",
  className = "",
  children,
  ref,
  ...rest
}: IconButtonProps) {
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
            danger && variant !== "danger" ? "icon-button--danger" : "",
            size !== "default" ? `icon-button--${size}` : "",
            round ? "icon-button--round" : "",
            active ? "is-active" : "",
            className,
          ]
  )
    .filter(Boolean)
    .join(" ");

  const button = (
    <button
      ref={ref}
      type={type}
      className={classes}
      aria-label={label}
      {...rest}
    >
      {children}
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
