import { Activity, FileText, Palette, Pause } from "lucide-react";

import { fileName } from "../lib/format";
import type { ServiceStatus } from "../types/api";
import { Tooltip } from "./Tooltip";

interface SourceLaneProps {
  status: ServiceStatus | null;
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
export function SourceLane({ status }: SourceLaneProps) {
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
  const running = status.state === "running" && !preempted;
  const item = describeItem(current);
  const prompt = preempted ? null : current?.prompt;

  return (
    <section
      className={`lane ${running ? "is-live" : ""}`}
      aria-label={theme ? "Theme queue" : "Source queue"}
    >
      <div className="lane__head">
        <span className="lane__title">
          {theme ? (
            <Palette size={13} aria-hidden="true" />
          ) : (
            <FileText size={13} aria-hidden="true" />
          )}
          {theme ? "Theme queue" : "Source queue"}
        </span>

        {preempted ? (
          <span className="lane__item lane__item--paused">
            <Pause size={12} aria-hidden="true" />
            Paused for a submitted job
          </span>
        ) : item ? (
          <Tooltip label={item.title}>
            <span className="lane__item">{item.label}</span>
          </Tooltip>
        ) : null}

        <span className="lane__stats">
          <span>
            <strong>{completed.toLocaleString()}</strong> done
          </span>
          {pending !== null && (
            <span>
              <strong>{pending.toLocaleString()}</strong> pending
            </span>
          )}
          <span className="lane__percent">
            {percent === null ? "Unbounded" : `${percent}%`}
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
          aria-label={`${completed.toLocaleString()} of ${total.toLocaleString()} prompts rendered`}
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
