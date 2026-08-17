import type { ServiceStatus } from "../types/api";

export type ServiceTone = "ready" | "busy" | "degraded" | "unknown";

const STATE_LABELS: Record<string, string> = {
  starting: "Warming up",
  idle: "Ready",
  running: "Generating",
  degraded: "Degraded",
  stopping: "Shutting down",
};

/** Collapses the worker state into a tone plus a human label. */
export function describeService(status: ServiceStatus | null): {
  tone: ServiceTone;
  label: string;
} {
  if (!status) {
    return { tone: "unknown", label: "Connecting" };
  }
  if (status.state === "running") {
    return { tone: "busy", label: STATE_LABELS.running };
  }
  if (status.state === "degraded" || !status.ready) {
    return {
      tone: status.state === "degraded" ? "degraded" : "unknown",
      label: STATE_LABELS[status.state] ?? "Connecting",
    };
  }
  return { tone: "ready", label: STATE_LABELS[status.state] ?? "Ready" };
}

export interface LaneProgress {
  completed: number;
  pending: number | null;
  total: number | null;
  percent: number | null;
}

function numeric(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** Progress of the background source or theme lane, when one is configured. */
export function laneProgress(status: ServiceStatus | null): LaneProgress | null {
  const queue = status?.queue;
  if (!queue) {
    return null;
  }
  const completed = numeric(queue.completed) ?? 0;
  const total = numeric(queue.total) ?? numeric(queue.target);
  const pending =
    numeric(queue.pending) ??
    (total === null ? null : Math.max(0, total - completed));
  const percent =
    total !== null && total > 0
      ? Math.min(100, Math.round((completed / total) * 100))
      : null;
  return { completed, pending, total, percent };
}
