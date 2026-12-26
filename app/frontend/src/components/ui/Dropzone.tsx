import type { DragEventHandler, ReactNode } from "react";

interface DropzoneProps {
  as?: "label" | "div";
  htmlFor?: string;
  compact?: boolean;
  dragging?: boolean;
  className?: string;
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
  className = "",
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
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        {children}
      </label>
    );
  }

  return (
    <div
      className={classes}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      {children}
    </div>
  );
}
