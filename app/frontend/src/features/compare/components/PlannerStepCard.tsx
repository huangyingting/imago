import type { ReactNode } from "react";

interface PlannerStepCardProps {
  step: number;
  title: ReactNode;
  aside?: ReactNode;
  children: ReactNode;
}

/** Numbered step card shared by Compare's SuitePlanner and SweepPlanner. */
export function PlannerStepCard({
  step,
  title,
  aside,
  children,
}: PlannerStepCardProps) {
  return (
    <section className="surface-card surface-card--compact grid gap-2 min-w-0 p-2 bg-surface-2 rounded-sm">
      <header className="flex items-center justify-between gap-[7px] min-w-0 text-muted text-2xs">
        <span className="flex items-center gap-1.5 min-w-0">
          <b className="grid flex-[0_0_20px] size-5 place-items-center text-accent bg-accent-soft border border-accent-line rounded-full font-mono text-2xs">
            {step}
          </b>
          <strong className="text-ink text-xs">{title}</strong>
        </span>
        {aside}
      </header>
      {children}
    </section>
  );
}
