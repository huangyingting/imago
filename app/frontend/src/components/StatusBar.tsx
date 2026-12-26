import { Activity, CircleAlert, ListTodo, Radio, RefreshCw } from "lucide-react";
import type { RefObject } from "react";

import { formatDuration } from "../lib/format";
import { describeService, laneProgress } from "../lib/service";
import { useI18n } from "../i18n";
import type { JobCounts, ServiceStatus, StreamState } from "../types/api";
import { Tooltip } from "./Tooltip";
import { Badge } from "./ui";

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
      <span className="status__pulse items-center gap-[7px] ml-auto py-1 px-[7px] flex-none max-tablet:pt-[5px] max-tablet:pr-[11px] max-tablet:pb-[5px] max-tablet:pl-2.5 max-mobile:p-0 max-mobile:bg-transparent max-mobile:border-transparent">
        <span
          className={`status__dot size-[9px] relative rounded-full flex-none ${
            service.tone === "ready"
              ? "bg-teal"
              : service.tone === "busy"
                ? "bg-accent"
                : service.tone === "degraded"
                  ? "bg-hot"
                  : "bg-muted"
          }`}
          aria-hidden="true"
        />
        <span className="text-sm font-semibold whitespace-nowrap max-tablet:text-xs max-mobile:hidden">{service.label}</span>
        <Tooltip
          label={
            live
              ? t("Streaming live updates")
              : t("Live stream unavailable — polling instead")
          }
          placement="bottom"
        >
          <Badge
            tone={live ? "teal" : "neutral"}
            mono
            className={`gap-1 min-h-0 py-0.5 px-[7px] border-transparent tracking-[0.1em] uppercase flex-none max-tablet:hidden ${live ? "is-live" : ""}`.trim()}
          >
            {live ? (
              <Radio size={11} aria-hidden="true" />
            ) : (
              <RefreshCw size={11} aria-hidden="true" />
            )}
            {live ? t("Live") : t("Polling")}
          </Badge>
        </Tooltip>
      </span>

      <span className="flex items-center justify-end min-w-0 overflow-hidden flex-auto -order-1 max-tablet:hidden" aria-live="polite">
        {degraded ? (
          <Tooltip label={status?.last_error ?? ""} placement="bottom">
            <span className="status__stage inline-flex items-center gap-1.5 min-w-0 font-mono text-2xs text-hot">
              <CircleAlert className="flex-none" size={12} aria-hidden="true" />
              <span className="u-truncate">{status?.last_error}</span>
            </span>
          </Tooltip>
        ) : stage ? (
          <Tooltip label={stage} placement="bottom">
            <span className="status__stage inline-flex items-center gap-1.5 min-w-0 font-mono text-2xs text-ink-soft">
              <Activity className="flex-none" size={12} aria-hidden="true" />
              <span className="u-truncate">{stage}{status?.current?.source === "submitted" && status.eta_seconds != null ? ` · ${t("Estimated remaining")} ${formatDuration(status.eta_seconds, locale)}` : ""}</span>
            </span>
          </Tooltip>
        ) : uptime ? (
          <span className="status__stage inline-flex items-center gap-1.5 min-w-0 font-mono text-2xs text-muted">
            <span className="u-truncate">{t("Up {duration}", { duration: uptime })}</span>
          </span>
        ) : null}
      </span>

      {diskWarning && <span className="status__stage inline-flex items-center gap-1.5 min-w-0 font-mono text-2xs text-hot"><CircleAlert className="flex-none" size={12} aria-hidden="true" />{t("Disk space warning")}</span>}
      {lane && (
        <span className="status__lane inline-flex items-center gap-1.5 text-muted font-mono text-2xs tracking-[0.04em] whitespace-nowrap flex-none max-desktop:hidden">
          <span>
            {locale === "zh-CN" && <>{t("done")} </>}
            <strong className="text-ink font-semibold">{lane.completed.toLocaleString(locale)}</strong>
            {locale === "en-US" && <> {t("done")}</>}
          </span>
          {lane.pending !== null && (
            <>
              <i className="size-[3px] rounded-full bg-line-strong" aria-hidden="true" />
              <span>
                {locale === "zh-CN" && <>{t("pending")} </>}
                <strong className="text-ink font-semibold">{lane.pending.toLocaleString(locale)}</strong>
                {locale === "en-US" && <> {t("pending")}</>}
              </span>
            </>
          )}
          <em className="not-italic py-0.5 px-[7px] bg-accent-soft rounded-full text-accent font-semibold">{lane.percent === null ? "∞" : `${lane.percent}%`}</em>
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
            <span
              className={`status__badge grid place-items-center min-w-[19px] h-[19px] py-0 px-1.5 rounded-full text-accent-contrast font-mono text-2xs font-semibold ${
                queueOpen
                  ? "bg-[color-mix(in_srgb,var(--accent-contrast)_22%,transparent)]"
                  : "bg-[var(--accent-grad)]"
              }`}
            >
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
