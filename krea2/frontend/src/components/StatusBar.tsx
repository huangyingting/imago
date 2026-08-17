import { Activity, CircleAlert, ListTodo, Radio, RefreshCw } from "lucide-react";

import { formatDuration } from "../lib/format";
import { describeService, laneProgress } from "../lib/service";
import type { JobCounts, ServiceStatus, StreamState } from "../types/api";
import { Tooltip } from "./Tooltip";

interface StatusBarProps {
  status: ServiceStatus | null;
  streamState: StreamState;
  counts: JobCounts | null;
  queueOpen: boolean;
  onToggleQueue: () => void;
}

/**
 * Service readout that rides in the top bar: health, what the worker is doing,
 * background lane progress, and the handle that opens the queue drawer.
 */
export function StatusBar({
  status,
  streamState,
  counts,
  queueOpen,
  onToggleQueue,
}: StatusBarProps) {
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
    <div className={`status status--${service.tone}`} aria-label="Service status">
      {lane?.percent !== null && lane !== null && (
        <progress
          className="status__thread"
          value={lane.completed}
          max={lane.total ?? undefined}
          aria-hidden="true"
        />
      )}

      <span className="status__pulse">
        <span className="status__dot" aria-hidden="true" />
        <span className="status__state">{service.label}</span>
        <Tooltip
          label={
            live
              ? "Streaming live updates"
              : "Live stream unavailable — polling instead"
          }
          placement="bottom"
        >
          <span className={`status__link ${live ? "is-live" : ""}`}>
            {live ? (
              <Radio size={11} aria-hidden="true" />
            ) : (
              <RefreshCw size={11} aria-hidden="true" />
            )}
            {live ? "Live" : "Polling"}
          </span>
        </Tooltip>
      </span>

      <span className="status__feed" aria-live="polite">
        {degraded ? (
          <Tooltip label={status?.last_error ?? ""} placement="bottom">
            <span className="status__stage status__stage--error">
              <CircleAlert size={12} aria-hidden="true" />
              <span>{status?.last_error}</span>
            </span>
          </Tooltip>
        ) : stage ? (
          <Tooltip label={stage} placement="bottom">
            <span className="status__stage">
              <Activity size={12} aria-hidden="true" />
              <span>{stage}</span>
            </span>
          </Tooltip>
        ) : uptime ? (
          <span className="status__stage status__stage--quiet">
            <span>Up {uptime}</span>
          </span>
        ) : null}
      </span>

      {lane && (
        <span className="status__lane">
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

      <Tooltip
        label={queueOpen ? "Hide the job queue" : "Show the job queue"}
        placement="bottom"
      >
        <button
          type="button"
          className={`status__queue ${queueOpen ? "is-open" : ""}`}
          onClick={onToggleQueue}
          aria-expanded={queueOpen}
          aria-label={`${queueOpen ? "Hide" : "Show"} the job queue`}
        >
          <ListTodo size={15} aria-hidden="true" />
          <span>Queue</span>
          {active > 0 && (
            <span className="status__badge">
              {active}
              <span className="sr-only"> active jobs</span>
            </span>
          )}
        </button>
      </Tooltip>
    </div>
  );
}
