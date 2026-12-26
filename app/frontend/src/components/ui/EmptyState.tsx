import type { ReactNode } from "react";

interface EmptyStateProps {
  as?: "section" | "div";
  icon?: ReactNode;
  title?: ReactNode;
  description?: ReactNode;
  action?: ReactNode;
  compact?: boolean;
  inline?: boolean;
  panel?: boolean;
  className?: string;
  children?: ReactNode;
}

export function EmptyState({
  as = "section",
  icon,
  title,
  description,
  action,
  compact = false,
  inline = false,
  panel = false,
  className = "",
  children,
}: EmptyStateProps) {
  const classes = [
    "empty-state",
    compact ? "empty-state--compact" : "",
    inline ? "empty-state--inline" : "",
    panel ? "panel" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  const content = (
    <>
      {icon && (
        <span className="empty-state__icon" aria-hidden="true">
          {icon}
        </span>
      )}
      {title && <h2>{title}</h2>}
      {description && <p>{description}</p>}
      {children}
      {action}
    </>
  );

  if (as === "div") {
    return <div className={classes}>{content}</div>;
  }

  return <section className={classes}>{content}</section>;
}
