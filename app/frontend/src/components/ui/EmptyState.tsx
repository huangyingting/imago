import type { ReactNode } from "react";

interface EmptyStateProps {
  icon?: ReactNode;
  title?: ReactNode;
  description?: ReactNode;
  action?: ReactNode;
  compact?: boolean;
  panel?: boolean;
  className?: string;
  children?: ReactNode;
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  compact = false,
  panel = false,
  className = "",
  children,
}: EmptyStateProps) {
  const classes = [
    "empty-state",
    compact ? "empty-state--compact" : "",
    panel ? "panel" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <section className={classes}>
      {icon && (
        <span className="empty-state__icon" aria-hidden="true">
          {icon}
        </span>
      )}
      {title && <h2>{title}</h2>}
      {description && <p>{description}</p>}
      {children}
      {action}
    </section>
  );
}
