import type { ReactNode } from "react";

export type BadgeTone = "neutral" | "accent" | "teal" | "amber" | "danger";

interface BadgeProps {
  tone?: BadgeTone;
  mono?: boolean;
  live?: boolean;
  className?: string;
  children: ReactNode;
}

export function Badge({
  tone = "neutral",
  mono = false,
  live = false,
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
    <span className={classes}>
      {live && <span className="badge__dot" aria-hidden="true" />}
      {children}
    </span>
  );
}
