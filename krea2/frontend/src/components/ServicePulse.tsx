import { Activity, CircleAlert, Radio, RefreshCw } from "lucide-react";

import { formatDuration } from "../lib/format";
import type { JobCounts, ServiceStatus, StreamState } from "../types/api";

interface ServicePulseProps {
  status: ServiceStatus | null;
  streamState: StreamState;
  counts: JobCounts | null;
}

const STATE_LABELS: Record<string, string> = {
  starting: "Warming up",
  idle: "Ready",
  running: "Generating",
  degraded: "Degraded",
  stopping: "Shutting down",
};

export function describeService(status: ServiceStatus | null): {
  tone: "ready" | "busy" | "degraded" | "unknown";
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

/** Compact always-on health readout for the shell. */
export function ServicePulse({
  status,
  streamState,
  counts,
}: ServicePulseProps) {
  const service = describeService(status);
  const live = streamState === "live";
  const queued = counts?.queued ?? 0;
  const running = counts?.running ?? 0;
  const stage = status?.state === "running" ? status.stage : null;
  const uptime = status ? formatDuration(status.uptime_seconds) : null;

  return (
    <section
      className={`pulse pulse--${service.tone}`}
      aria-label="Service status"
    >
      <div className="pulse__row">
        <span className="pulse__dot" aria-hidden="true" />
        <span className="pulse__state">{service.label}</span>
        <span
          className={`pulse__link ${live ? "is-live" : ""}`}
          title={
            live
              ? "Streaming live updates"
              : "Live stream unavailable — polling instead"
          }
        >
          {live ? (
            <Radio size={12} aria-hidden="true" />
          ) : (
            <RefreshCw size={12} aria-hidden="true" />
          )}
          {live ? "Live" : "Polling"}
        </span>
      </div>

      {stage && (
        <p className="pulse__stage" title={stage}>
          <Activity size={12} aria-hidden="true" />
          {stage}
        </p>
      )}

      {status?.state === "running" && (
        <span className="pulse__bar" aria-hidden="true" />
      )}

      {status?.last_error && service.tone === "degraded" && (
        <p className="pulse__error" title={status.last_error}>
          <CircleAlert size={12} aria-hidden="true" />
          {status.last_error}
        </p>
      )}

      {(queued > 0 || running > 0) && (
        <p className="pulse__queue">
          {running > 0 && <span>{running} running</span>}
          {queued > 0 && <span>{queued} queued</span>}
        </p>
      )}

      {uptime && !stage && (
        <p className="pulse__uptime">Up {uptime}</p>
      )}
    </section>
  );
}
