import {
  Activity,
  CircleAlert,
  Clock3,
  Cpu,
  RefreshCw,
} from "lucide-react";

import { errorMessage } from "../lib/api";
import { formatDuration, sentenceCase } from "../lib/format";
import type { ServiceStatus } from "../types/api";
import { StateBadge } from "./StateBadge";

interface ServiceStatusCardProps {
  status: ServiceStatus | null;
  error: unknown;
  loading: boolean;
  refreshing: boolean;
  onRefresh: () => void;
}

export function ServiceStatusCard({
  status,
  error,
  loading,
  refreshing,
  onRefresh,
}: ServiceStatusCardProps) {
  if (loading && !status) {
    return (
      <section className="status-card panel" aria-label="Service status">
        <div className="skeleton skeleton--line skeleton--short" />
        <div className="skeleton skeleton--line" />
        <div className="status-card__metrics">
          <div className="skeleton skeleton--block" />
          <div className="skeleton skeleton--block" />
        </div>
      </section>
    );
  }

  if (!status) {
    return (
      <section
        className="status-card panel status-card--error"
        aria-label="Service status"
      >
        <div className="status-card__heading">
          <span className="status-card__icon">
            <CircleAlert size={19} aria-hidden="true" />
          </span>
          <div>
            <p className="eyebrow">Local service</p>
            <h2>Connection unavailable</h2>
          </div>
        </div>
        <p className="muted">{errorMessage(error)}</p>
        <button type="button" className="button button--secondary" onClick={onRefresh}>
          <RefreshCw size={16} aria-hidden="true" />
          Try again
        </button>
      </section>
    );
  }

  const queuePending =
    typeof status.queue?.pending === "number"
      ? status.queue.pending
      : typeof status.queue?.queued === "number"
        ? status.queue.queued
        : null;

  return (
    <section
      className={`status-card panel ${
        status.ready ? "" : "status-card--error"
      }`}
      aria-label="Service status"
      aria-live="polite"
    >
      <div className="status-card__topline">
        <div className="status-card__heading">
          <span className="status-card__icon">
            <Activity size={19} aria-hidden="true" />
          </span>
          <div>
            <p className="eyebrow">Live service</p>
            <h2>{status.ready ? "Ready to create" : "Service degraded"}</h2>
          </div>
        </div>
        <div className="status-card__actions">
          <StateBadge state={status.state} compact />
          <button
            type="button"
            className="icon-button"
            onClick={onRefresh}
            aria-label="Refresh service status"
          >
            <RefreshCw
              size={16}
              className={refreshing ? "spin" : undefined}
              aria-hidden="true"
            />
          </button>
        </div>
      </div>

      <div className="status-card__metrics">
        <div className="status-metric">
          <Cpu size={16} aria-hidden="true" />
          <span>
            <small>Mode</small>
            <strong>{sentenceCase(status.mode)}</strong>
          </span>
        </div>
        <div className="status-metric">
          <Clock3 size={16} aria-hidden="true" />
          <span>
            <small>Uptime</small>
            <strong>{formatDuration(status.uptime_seconds)}</strong>
          </span>
        </div>
      </div>

      {(status.stage || queuePending !== null) && (
        <div className="status-card__progress">
          <span>
            {status.stage
              ? `Stage: ${sentenceCase(status.stage)}`
              : "Worker standing by"}
          </span>
          {queuePending !== null && (
            <span>
              {queuePending.toLocaleString()}{" "}
              {status.mode === "source"
                ? queuePending === 1
                  ? "source prompt"
                  : "source prompts"
                : queuePending === 1
                  ? "item"
                  : "items"}{" "}
              pending
            </span>
          )}
        </div>
      )}

      {status.last_error && (
        <p className="inline-error">
          <CircleAlert size={15} aria-hidden="true" />
          {status.last_error}
        </p>
      )}
      {Boolean(error) && (
        <p className="polling-warning">
          Status may be stale: {errorMessage(error)}
        </p>
      )}
    </section>
  );
}
