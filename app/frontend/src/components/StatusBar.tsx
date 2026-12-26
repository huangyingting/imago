import { Activity, CircleAlert, ListTodo, Radio, RefreshCw } from "lucide-react";
import type { RefObject } from "react";

import { formatDuration } from "../lib/format";
import { describeService, laneProgress } from "../lib/service";
import { useI18n } from "../i18n";
import type { JobCounts, ServiceStatus, StreamState } from "../types/api";
import { Tooltip } from "./Tooltip";

interface StatusBarProps {
  status: ServiceStatus | null;
  /** A storage volume the service writes to is running low. */
  diskWarning: boolean;
  streamState: StreamState;
  counts: JobCounts | null;
  queueOpen: boolean;
  queueButtonRef?: RefObject<HTMLButtonElement | null>;
  queuePopoverId?: string;
  onToggleQueue: () => void;
}

/**
 * Service readout that rides in the top bar: health, what the worker is doing,
 * background lane progress, and the trigger that opens the queue popover.
 */
export function StatusBar({
  status,
  diskWarning,
  streamState,
  counts,
  queueOpen,
  queueButtonRef,
  queuePopoverId,
  onToggleQueue,
}: StatusBarProps) {
  const { locale, t } = useI18n();
  const service = describeService(status, locale);
  const live = streamState === "live";
  const lane = laneProgress(status);
  const running = counts?.running ?? 0;
  const queued = counts?.queued ?? 0;
  const active = running + queued;
  const degraded = service.tone === "degraded" && status?.last_error;
  const stage = status?.state === "running" ? status.stage : null;
  const uptime = status ? formatDuration(status.uptime_seconds, locale) : null;

  return (
    <div
      className={`status status--${service.tone}`}
      aria-label={t("Service status")}
    >
      <span className="status__pulse">
        <span className="status__dot" aria-hidden="true" />
        <span className="status__state">{service.label}</span>
        <Tooltip
          label={
            live
              ? t("Streaming live updates")
              : t("Live stream unavailable — polling instead")
          }
          placement="bottom"
        >
          <span className={`badge badge--mono status__link ${live ? "badge--teal is-live" : "badge--neutral"}`}>
            {live ? (
              <Radio size={11} aria-hidden="true" />
            ) : (
              <RefreshCw size={11} aria-hidden="true" />
            )}
            {live ? t("Live") : t("Polling")}
          </span>
        </Tooltip>
      </span>

      <span className="status__feed" aria-live="polite">
        {degraded ? (
          <Tooltip label={status?.last_error ?? ""} placement="bottom">
            <span className="status__stage status__stage--error">
              <CircleAlert size={12} aria-hidden="true" />
              <span className="u-truncate">{status?.last_error}</span>
            </span>
          </Tooltip>
        ) : stage ? (
          <Tooltip label={stage} placement="bottom">
            <span className="status__stage">
              <Activity size={12} aria-hidden="true" />
              <span className="u-truncate">{stage}{status?.current?.source === "submitted" && status.eta_seconds != null ? ` · ${t("Estimated remaining")} ${formatDuration(status.eta_seconds, locale)}` : ""}</span>
            </span>
          </Tooltip>
        ) : uptime ? (
          <span className="status__stage status__stage--quiet">
            <span className="u-truncate">{t("Up {duration}", { duration: uptime })}</span>
          </span>
        ) : null}
      </span>

      {diskWarning && <span className="status__stage status__stage--error"><CircleAlert size={12} aria-hidden="true" />{t("Disk space warning")}</span>}
      {lane && (
        <span className="status__lane">
          <span>
            {locale === "zh-CN" && <>{t("done")} </>}
            <strong>{lane.completed.toLocaleString(locale)}</strong>
            {locale === "en-US" && <> {t("done")}</>}
          </span>
          {lane.pending !== null && (
            <>
              <i aria-hidden="true" />
              <span>
                {locale === "zh-CN" && <>{t("pending")} </>}
                <strong>{lane.pending.toLocaleString(locale)}</strong>
                {locale === "en-US" && <> {t("pending")}</>}
              </span>
            </>
          )}
          <em>{lane.percent === null ? "∞" : `${lane.percent}%`}</em>
        </span>
      )}

      <Tooltip
        label={
          queueOpen ? t("Hide the job queue") : t("Show the job queue")
        }
        placement="bottom"
      >
        <button
          ref={queueButtonRef}
          type="button"
          className={`status__queue ${queueOpen ? "is-open" : ""}`}
          onClick={onToggleQueue}
          aria-expanded={queueOpen}
          aria-haspopup="dialog"
          aria-controls={queueOpen ? queuePopoverId : undefined}
          aria-label={
            queueOpen ? t("Hide the job queue") : t("Show the job queue")
          }
        >
          <ListTodo size={15} aria-hidden="true" />
          <span>{t("Queue")}</span>
          {active > 0 && (
            <span className="status__badge">
              <span aria-hidden="true">{active}</span>
              <span className="sr-only">
                {t("{count} active jobs", { count: active })}
              </span>
            </span>
          )}
        </button>
      </Tooltip>
    </div>
  );
}
