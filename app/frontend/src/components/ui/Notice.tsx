import type { ReactNode } from "react";

export type NoticeTone = "neutral" | "info" | "warning" | "danger";

interface NoticeProps {
  tone?: NoticeTone;
  compact?: boolean;
  icon?: ReactNode;
  action?: ReactNode;
  role?: "alert" | "status";
  className?: string;
  children: ReactNode;
}

export function Notice({
  tone = "neutral",
  compact = false,
  icon,
  action,
  role,
  className = "",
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
    <div className={classes} role={role}>
      {icon}
      <div className="notice__body">{children}</div>
      {action}
    </div>
  );
}
