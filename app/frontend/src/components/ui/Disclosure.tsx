import { ChevronDown } from "lucide-react";
import { useId, useState, type ReactNode } from "react";

export interface DisclosureProps {
  as?: "div" | "section" | "details";
  ariaLabel?: string;
  id?: string;
  toggleId?: string;
  title: ReactNode;
  icon?: ReactNode;
  meta?: ReactNode;
  /** Controlled open state. Omit to manage state internally via `defaultOpen`. */
  open?: boolean;
  defaultOpen?: boolean;
  onToggle?: (open: boolean) => void;
  /** Optional trailing action rendered beside the toggle button (e.g. Copy). */
  action?: ReactNode;
  className?: string;
  headerClassName?: string;
  toggleClassName?: string;
  contentClassName?: string;
  children: ReactNode;
}

export function Disclosure({
  as = "div",
  ariaLabel,
  id,
  toggleId,
  title,
  icon,
  meta,
  open,
  defaultOpen = false,
  onToggle,
  action,
  className = "",
  headerClassName = "",
  toggleClassName = "",
  contentClassName = "",
  children,
}: DisclosureProps) {
  const generatedId = useId();
  const contentId = id ?? generatedId;
  const [internalOpen, setInternalOpen] = useState(defaultOpen);
  const isOpen = open ?? internalOpen;

  if (as === "details") {
    return (
      <details
        className={`surface-disclosure ${className}`.trim()}
        open={open ?? (defaultOpen || undefined)}
        aria-label={ariaLabel}
        onToggle={
          onToggle
            ? (event) => onToggle((event.currentTarget as HTMLDetailsElement).open)
            : undefined
        }
      >
        <summary
          id={toggleId}
          className={`flex items-center justify-between gap-2 min-w-0 cursor-pointer list-none select-none ${toggleClassName}`.trim()}
        >
          <span className="inline-flex items-center gap-1.5 min-w-0">
            {icon}
            {typeof title === "string" ? (
              <span className="truncate">{title}</span>
            ) : (
              title
            )}
          </span>
          <span className="inline-flex items-center gap-1.5 shrink-0">
            {meta}
            <span className="surface-disclosure__chevron" aria-hidden="true">
              <ChevronDown size={14} aria-hidden="true" />
            </span>
          </span>
        </summary>
        {contentClassName ? (
          <div id={contentId} className={contentClassName}>
            {children}
          </div>
        ) : (
          children
        )}
      </details>
    );
  }

  const handleToggle = () => {
    const next = !isOpen;
    if (open === undefined) {
      setInternalOpen(next);
    }
    onToggle?.(next);
  };

  const toggleButton = (
    <button
      id={toggleId ?? `${contentId}-toggle`}
      type="button"
      className={`inline-flex items-center justify-between gap-2 w-full min-w-0 border-0 bg-transparent text-left cursor-pointer ${toggleClassName}`.trim()}
      aria-expanded={isOpen}
      aria-controls={contentId}
      onClick={handleToggle}
    >
      <span className="inline-flex items-center gap-1.5 min-w-0">
        {icon}
        {typeof title === "string" ? (
          <span className="truncate">{title}</span>
        ) : (
          title
        )}
      </span>
      <span className="inline-flex items-center gap-1.5 shrink-0">
        {meta}
        <span className="surface-disclosure__chevron" aria-hidden="true">
          <ChevronDown size={14} aria-hidden="true" />
        </span>
      </span>
    </button>
  );

  const Container = as;

  return (
    <Container
      className={`${isOpen ? "is-open" : ""} ${className}`.trim()}
      aria-label={ariaLabel}
    >
      {action || headerClassName ? (
        <div
          className={
            headerClassName ||
            "flex items-center justify-between gap-1.5 min-w-0"
          }
        >
          {toggleButton}
          {action}
        </div>
      ) : (
        toggleButton
      )}
      <div id={contentId} className={contentClassName || undefined} hidden={!isOpen}>
        {children}
      </div>
    </Container>
  );
}
