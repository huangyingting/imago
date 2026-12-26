import type { DragEventHandler, MouseEventHandler, ReactNode } from "react";

interface DropzoneProps {
  as?: "label" | "div" | "button";
  htmlFor?: string;
  compact?: boolean;
  dragging?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  className?: string;
  onClick?: MouseEventHandler<HTMLElement>;
  onDragOver?: DragEventHandler<HTMLElement>;
  onDragLeave?: DragEventHandler<HTMLElement>;
  onDrop?: DragEventHandler<HTMLElement>;
  children: ReactNode;
}

export function Dropzone({
  as = "div",
  htmlFor,
  compact = false,
  dragging = false,
  disabled = false,
  ariaLabel,
  className = "",
  onClick,
  onDragOver,
  onDragLeave,
  onDrop,
  children,
}: DropzoneProps) {
  const classes = [
    "dropzone",
    compact ? "dropzone--compact" : "",
    dragging ? "is-dragging" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  if (as === "label") {
    return (
      <label
        htmlFor={htmlFor}
        className={classes}
        aria-label={ariaLabel}
        onClick={onClick}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        {children}
      </label>
    );
  }

  if (as === "button") {
    return (
      <button
        type="button"
        className={classes}
        disabled={disabled}
        aria-label={ariaLabel}
        onClick={onClick}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        {children}
      </button>
    );
  }

  return (
    <div
      className={classes}
      aria-label={ariaLabel}
      onClick={onClick}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      {children}
    </div>
  );
}
