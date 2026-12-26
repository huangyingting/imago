import { ListTodo } from "lucide-react";
import type { RefObject } from "react";

import { formatDuration } from "../lib/format";
import { describeService, laneProgress } from "../lib/service";
import { useI18n } from "../i18n";
import type { JobCounts, ServiceStatus, StreamState } from "../types/api";
import { Tooltip } from "./Tooltip";

interface StatusBarProps {
  status: ServiceStatus | null;
  streamState: StreamState;
  counts: JobCounts | null;
  queueOpen: boolean;
  queueButtonRef?: RefObject<HTMLButtonElement | null>;
  queuePopoverId?: string;
  onToggleQueue: () => void;
}

function parseStage(stage: string): {
  step: string | null;
  ratio: number | null;
  label: string;
} {
  const match = stage.match(/^\[(\d+)\/(\d+)\]\s*(.*)$/);
  if (!match) {
    return { step: null, ratio: null, label: stage };
  }
  const current = Number(match[1]);
  const total = Number(match[2]);
  const ratio =
    Number.isFinite(current) && Number.isFinite(total) && total > 0
      ? Math.min(1, Math.max(0, current / total))
      : null;
  return {
    step: `${match[1]}/${match[2]}`,
    ratio,
    label: match[3].trim() || stage,
  };
}

/**
 * Compact right-side service readout: one runtime capsule (state, active stage
 * + progress hairline, ETA; full diagnostics in tooltip) plus one segmented
 * queue button carrying the background lane meter and active job count.
 */
export function StatusBar({
  status,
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
  const stage = status?.state === "running" ? status.stage : null;
  const parsedStage = stage ? parseStage(stage) : null;
  const eta =
    status?.current?.source === "submitted" && status.eta_seconds != null
      ? formatDuration(status.eta_seconds, locale)
      : null;
  const uptime = status ? formatDuration(status.uptime_seconds, locale) : null;

  const runtimeTooltipParts = [service.label];
  if (stage) {
    runtimeTooltipParts.push(
      eta ? `${stage} · ${t("Estimated remaining")} ${eta}` : stage,
    );
  }
  runtimeTooltipParts.push(
    live
      ? t("Streaming live updates")
      : t("Live stream unavailable — polling instead"),
  );
  if (uptime) {
    runtimeTooltipParts.push(t("Up {duration}", { duration: uptime }));
  }

  const laneSummary = lane
    ? [
        locale === "zh-CN"
          ? `${t("done")} ${lane.completed.toLocaleString(locale)}`
          : `${lane.completed.toLocaleString(locale)} ${t("done")}`,
        lane.pending !== null
          ? locale === "zh-CN"
            ? `${t("pending")} ${lane.pending.toLocaleString(locale)}`
            : `${lane.pending.toLocaleString(locale)} ${t("pending")}`
          : null,
        lane.percent === null ? "∞" : `${lane.percent}%`,
      ]
        .filter(Boolean)
        .join(" · ")
    : null;

  const queueTooltip = [
    queueOpen ? t("Hide the job queue") : t("Show the job queue"),
    laneSummary,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <div
      className={`status status--${service.tone}`}
      aria-label={t("Service status")}
    >
      <Tooltip label={runtimeTooltipParts.join(" · ")} placement="bottom">
        <span
          className="status__pulse status__runtime"
          aria-live="polite"
        >
          <span
            className={`status__dot size-[8px] relative rounded-full flex-none ${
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
          {parsedStage ? (
            <span className="status__runtime-stage inline-flex items-center gap-1.5 min-w-0 font-mono text-2xs text-ink-soft max-mobile:hidden">
              {parsedStage.step && (
                <span className="text-accent font-semibold flex-none">
                  {parsedStage.step}
                </span>
              )}
              <span className="u-truncate">{parsedStage.label}</span>
              {eta && (
                <span className="text-muted flex-none">· {eta}</span>
              )}
            </span>
          ) : (
            <span className="text-xs font-semibold text-ink whitespace-nowrap max-mobile:hidden">
              {service.label}
            </span>
          )}
          {parsedStage?.ratio !== null && parsedStage?.ratio !== undefined && (
            <span className="status__runtime-progress" aria-hidden="true">
              <span style={{ width: `${Math.round(parsedStage.ratio * 100)}%` }} />
            </span>
          )}
        </span>
      </Tooltip>

      <Tooltip label={queueTooltip} placement="bottom">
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
          {lane && (
            <span className="status__lane-chip inline-flex items-center gap-1.5 pr-2 mr-0.5 border-r border-r-line font-mono text-2xs tracking-[0.02em] max-tablet:hidden">
              <span className="status__lane-meter" aria-hidden="true">
                <span
                  className="status__lane-fill"
                  style={{
                    width:
                      lane.percent === null ? "100%" : `${lane.percent}%`,
                  }}
                />
              </span>
              <strong className="font-semibold">
                {lane.percent === null ? "∞" : `${lane.percent}%`}
              </strong>
            </span>
          )}
          <ListTodo size={15} aria-hidden="true" />
          <span className="status__queue-label">{t("Queue")}</span>
          {active > 0 && (
            <span
              className={`status__badge grid place-items-center min-w-[19px] h-[19px] py-0 px-1.5 rounded-full text-accent-contrast font-mono text-2xs font-semibold ${
                queueOpen
                  ? "bg-[color-mix(in_srgb,var(--accent-contrast)_22%,transparent)]"
                  : "bg-[image:var(--accent-grad)]"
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
