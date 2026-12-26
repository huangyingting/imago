export interface ProgressBarProps {
  value: number;
  max?: number;
  ariaLabel?: string;
  className?: string;
}

export function ProgressBar({
  value,
  max = 100,
  ariaLabel,
  className = "",
}: ProgressBarProps) {
  const safeMax = max > 0 ? max : 100;
  const clamped = Math.max(0, Math.min(safeMax, value));
  const percent = (clamped / safeMax) * 100;

  return (
    <div
      className={`progress-bar ${className}`.trim()}
      role="progressbar"
      aria-label={ariaLabel}
      aria-valuenow={Math.round(clamped)}
      aria-valuemin={0}
      aria-valuemax={safeMax}
    >
      <div className="progress-bar__fill" style={{ width: `${percent}%` }} />
    </div>
  );
}
