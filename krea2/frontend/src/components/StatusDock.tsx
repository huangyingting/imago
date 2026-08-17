import { Activity, CircleAlert, ListTodo, Radio, RefreshCw } from "lucide-react";

import { formatDuration } from "../lib/format";
import { describeService, laneProgress } from "../lib/service";
import type { JobCounts, ServiceStatus, StreamState } from "../types/api";

interface StatusDockProps {
  status: ServiceStatus | null;
  streamState: StreamState;
  counts: JobCounts | null;
  queueOpen: boolean;
  onToggleQueue: () => void;
}

/**
 * Always-on console at the foot of the workspace: service health on the left,
 * what the worker is doing in the middle, and the queue handle on the right.
 * It replaces the old status page so the studio stays a single surface.
 */
export function StatusDock({
  status,
  streamState,
  counts,
  queueOpen,
  onToggleQueue,
}: StatusDockProps) {
  const service = describeService(status);
  const live = streamState === "live";
  const lane = laneProgress(status);
  const running = counts?.running ?? 0;
  const queued = counts?.queued ?? 0;
  const active = running + queued;
  const degraded = service.tone === "degraded" && status?.last_error;
  const stage = status?.state === "running" ? status.stage : null;
  const uptime = status ? formatDuration(status.uptime_seconds) : null;

  return (
    <div className={`dock dock--${service.tone}`} aria-label="Service status">
      {lane?.percent !== null && lane !== null && (
        <progress
          className="dock__thread"
          value={lane.completed}
          max={lane.total ?? undefined}
          aria-hidden="true"
        />
      )}

      <span className="dock__pulse">
        <span className="dock__dot" aria-hidden="true" />
        <span className="dock__state">{service.label}</span>
        <span
          className={`dock__link ${live ? "is-live" : ""}`}
          title={
            live
              ? "Streaming live updates"
              : "Live stream unavailable — polling instead"
          }
        >
          {live ? (
            <Radio size={11} aria-hidden="true" />
          ) : (
            <RefreshCw size={11} aria-hidden="true" />
          )}
          {live ? "Live" : "Polling"}
        </span>
      </span>

      <span className="dock__feed" aria-live="polite">
        {degraded ? (
          <span
            className="dock__stage dock__stage--error"
            title={status?.last_error ?? undefined}
          >
            <CircleAlert size={12} aria-hidden="true" />
            <span>{status?.last_error}</span>
          </span>
        ) : stage ? (
          <span className="dock__stage" title={stage}>
            <Activity size={12} aria-hidden="true" />
            <span>{stage}</span>
          </span>
        ) : uptime ? (
          <span className="dock__stage dock__stage--quiet">
            <span>Up {uptime}</span>
          </span>
        ) : null}
      </span>

      {lane && (
        <span className="dock__lane">
          <strong>{lane.completed.toLocaleString()}</strong> done
          {lane.pending !== null && (
            <>
              <i aria-hidden="true" />
              <strong>{lane.pending.toLocaleString()}</strong> pending
            </>
          )}
          <em>{lane.percent === null ? "∞" : `${lane.percent}%`}</em>
        </span>
      )}

      <button
        type="button"
        className={`dock__queue ${queueOpen ? "is-open" : ""}`}
        onClick={onToggleQueue}
        aria-expanded={queueOpen}
        aria-label={`${queueOpen ? "Hide" : "Show"} the job queue`}
      >
        <ListTodo size={15} aria-hidden="true" />
        <span>Queue</span>
        {active > 0 && (
          <span className="dock__badge">
            {active}
            <span className="sr-only"> active jobs</span>
          </span>
        )}
      </button>
    </div>
  );
}
