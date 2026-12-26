import type { ReactEventHandler, ReactNode } from "react";

interface CanvasReferenceCardProps {
  src: string;
  alt: string;
  caption: ReactNode;
  actions: ReactNode;
  onLoad?: ReactEventHandler<HTMLImageElement>;
  onError?: ReactEventHandler<HTMLImageElement>;
}

/** Thumbnail reference card shared by Studio's WorkflowCanvas and GuidanceCanvas. */
export function CanvasReferenceCard({
  src,
  alt,
  caption,
  actions,
  onLoad,
  onError,
}: CanvasReferenceCardProps) {
  return (
    <div className="surface-card workflow-canvas__card grid gap-1.5 flex-[0_0_132px] p-1.5 rounded-xs">
      <img
        className="media-cover h-[84px] rounded-xs"
        src={src}
        alt={alt}
        onLoad={onLoad}
        onError={onError}
      />
      <div className="flex items-center justify-between gap-1 text-2xs">
        <strong>{caption}</strong>
        <div className="inline-flex items-center gap-1">{actions}</div>
      </div>
    </div>
  );
}

interface CanvasControlProps {
  htmlFor: string;
  label: ReactNode;
  children: ReactNode;
}

/** Inline labeled control inside Studio's visual workflow / guidance toolbar. */
export function CanvasControl({ htmlFor, label, children }: CanvasControlProps) {
  return (
    <div className="workflow-canvas__control inline-flex items-center gap-2 [&_.select]:min-w-[104px]">
      <label
        className="text-ink-soft font-medium whitespace-nowrap text-[length:var(--compact-control-font-size,var(--step-1))]"
        htmlFor={htmlFor}
      >
        {label}
      </label>
      {children}
    </div>
  );
}
