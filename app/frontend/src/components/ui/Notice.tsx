import type { ReactNode } from "react";

export type NoticeTone = "neutral" | "info" | "warning" | "danger";

interface NoticeProps {
  id?: string;
  tone?: NoticeTone;
  compact?: boolean;
  icon?: ReactNode;
  action?: ReactNode;
  role?: "alert" | "status";
  ariaLive?: "polite" | "assertive";
  className?: string;
  bodyClassName?: string;
  children: ReactNode;
}

export function Notice({
  id,
  tone = "neutral",
  compact = false,
  icon,
  action,
  role,
  ariaLive,
  className = "",
  bodyClassName = "",
  children,
}: NoticeProps) {
  const classes = [
    "notice",
    `notice--${tone}`,
    compact ? "notice--compact" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div id={id} className={classes} role={role} aria-live={ariaLive}>
      {icon}
      <div className={`notice__body ${bodyClassName}`.trim()}>{children}</div>
      {action}
    </div>
  );
}
