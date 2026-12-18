import { Activity, FileText, Palette, Pause, Sparkles } from "lucide-react";

import { fileName } from "../lib/format";
import { useI18n } from "../i18n";
import type { ServiceStatus } from "../types/api";
import { Tooltip } from "./Tooltip";

interface SourceLaneProps {
  status: ServiceStatus | null;
  onPause?: (paused: boolean) => void;
}

interface CurrentItem {
  source?: string;
  file?: string;
  line?: number;
  theme?: string;
  index?: number;
  prompt?: string;
  job_id?: string;
}

function numeric(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function describeItem(
  current: CurrentItem | null,
): { label: string; title: string } | null {
  if (!current) {
    return null;
  }
  if (current.source === "file" && current.file) {
    const line = current.line === undefined ? "" : `:${current.line}`;
    return {
      label: `${fileName(current.file)}${line}`,
      title: `${current.file}${line}`,
    };
  }
  if (current.source === "theme" && current.theme) {
    const index = current.index === undefined ? "" : ` #${current.index}`;
    return { label: `${current.theme}${index}`, title: current.theme };
  }
  return null;
}

/**
 * Progress of the background source or theme lane, which submitted jobs
 * temporarily pre-empt.
 */
export function SourceLane({ status, onPause }: SourceLaneProps) {
  const { locale, t } = useI18n();
  const queue = status?.queue ?? null;
  if (!status || !queue) {
    return null;
  }

  const theme = status.mode === "theme";
  const completed = numeric(queue.completed) ?? 0;
  const total = numeric(queue.total) ?? numeric(queue.target);
  const pending =
    numeric(queue.pending) ??
    (total === null ? null : Math.max(0, total - completed));
  const percent =
    total !== null && total > 0
      ? Math.min(100, Math.round((completed / total) * 100))
      : null;

  const current = (status.current as CurrentItem | null) ?? null;
  const preempted = current?.source === "submitted";
  const waitingForIdle =
    current?.source === "idle" && pending !== null && pending > 0;
  const running =
    status.state === "running" &&
    (current?.source === "file" || current?.source === "theme");
  const item = describeItem(current);
  const prompt = running ? current?.prompt : null;

  return (
    <section
      className={`lane ${running ? "is-live" : ""}`}
      aria-label={theme ? t("Theme queue") : t("Source queue")}
    >
      <div className="lane__head">
        <span className="lane__title">
          {theme ? (
            <Palette size={13} aria-hidden="true" />
          ) : (
            <FileText size={13} aria-hidden="true" />
          )}
          {theme ? t("Theme queue") : t("Source queue")}
        </span>

        {onPause && status.mode === "source" && <button type="button" className="text-button" onClick={() => onPause(!status.source_paused)}>{status.source_paused ? t("Resume source") : t("Pause source")}</button>}
        {preempted || waitingForIdle ? (
          <span className="lane__item lane__item--paused">
            <Pause size={12} aria-hidden="true" />
            {preempted
              ? t("Paused for a submitted job")
              : t("Waiting for the current idle image")}
          </span>
        ) : item ? (
          <Tooltip label={item.title}>
            <span className="lane__item">{item.label}</span>
          </Tooltip>
        ) : null}

        <span className="lane__stats">
          <span>
            {locale === "zh-CN" && <>{t("done")} </>}
            <strong>{completed.toLocaleString(locale)}</strong>
            {locale === "en-US" && <> {t("done")}</>}
          </span>
          {pending !== null && (
            <span>
              {locale === "zh-CN" && <>{t("pending")} </>}
              <strong>{pending.toLocaleString(locale)}</strong>
              {locale === "en-US" && <> {t("pending")}</>}
            </span>
          )}
          <span className="lane__percent">
            {percent === null ? t("Unbounded") : `${percent}%`}
          </span>
        </span>
      </div>

      {total === null ? (
        <span className="lane__meter lane__meter--open" aria-hidden="true" />
      ) : (
        <progress
          className="lane__meter"
          value={completed}
          max={total}
          aria-label={t("{completed} of {total} prompts rendered", {
            completed: completed.toLocaleString(locale),
            total: total.toLocaleString(locale),
          })}
        />
      )}

      {running && status.stage && (
        <Tooltip label={status.stage}>
          <p className="lane__stage">
            <Activity size={12} aria-hidden="true" />
            {status.stage}
          </p>
        </Tooltip>
      )}

      {prompt && (
        <Tooltip label={prompt}>
          <p className="lane__prompt">{prompt}</p>
        </Tooltip>
      )}
    </section>
  );
}

export function IdleLane({ status }: SourceLaneProps) {
  const { locale, t } = useI18n();
  const queue = status?.idle_queue ?? null;
  if (!status || !queue) {
    return null;
  }

  const queued = numeric(queue.queued) ?? 0;
  const runningCount = numeric(queue.running) ?? 0;
  const generated = numeric(queue.succeeded) ?? 0;
  const failed = numeric(queue.failed) ?? 0;
  const current = (status.current as CurrentItem | null) ?? null;
  const running = status.state === "running" && current?.source === "idle";
  const waiting = queued > 0 && !running;
  const prompt = running ? current.prompt : null;

  return (
    <section
      className={`lane ${running ? "is-live" : ""}`}
      aria-label={t("Idle queue")}
    >
      <div className="lane__head">
        <span className="lane__title">
          <Sparkles size={13} aria-hidden="true" />
          {t("Idle queue")}
        </span>

        <span className={`lane__item ${waiting ? "lane__item--paused" : ""}`}>
          {waiting && <Pause size={12} aria-hidden="true" />}
          {running
            ? t("Generating idle image")
            : waiting
              ? t("Waiting for foreground work")
              : t("Ready when other queues are empty")}
        </span>

        <span className="lane__stats">
          <span>
            <strong>{generated.toLocaleString(locale)}</strong>{" "}
            {t("generated")}
          </span>
          {failed > 0 && (
            <span>
              <strong>{failed.toLocaleString(locale)}</strong> {t("failed")}
            </span>
          )}
          {(queued > 0 || runningCount > 0) && (
            <span className="lane__percent">
              {runningCount > 0 ? t("running") : t("queued")}
            </span>
          )}
        </span>
      </div>

      <span className="lane__meter lane__meter--open" aria-hidden="true" />

      {running && status.stage && (
        <Tooltip label={status.stage}>
          <p className="lane__stage">
            <Activity size={12} aria-hidden="true" />
            {status.stage}
          </p>
        </Tooltip>
      )}

      {prompt && (
        <Tooltip label={prompt}>
          <p className="lane__prompt">{prompt}</p>
        </Tooltip>
      )}
    </section>
  );
}
