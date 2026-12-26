import type { ReactNode } from "react";

export type BadgeTone = "neutral" | "accent" | "teal" | "amber" | "danger" | "overlay";

interface BadgeProps {
  tone?: BadgeTone;
  mono?: boolean;
  live?: boolean;
  title?: string;
  ariaLabel?: string;
  tabIndex?: number;
  className?: string;
  children: ReactNode;
}

export function Badge({
  tone = "neutral",
  mono = false,
  live = false,
  title,
  ariaLabel,
  tabIndex,
  className = "",
  children,
}: BadgeProps) {
  const classes = [
    "badge",
    `badge--${tone}`,
    mono ? "badge--mono" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <span className={classes} title={title} aria-label={ariaLabel} tabIndex={tabIndex}>
      {live && <span className="badge__dot" aria-hidden="true" />}
      {children}
    </span>
  );
}
