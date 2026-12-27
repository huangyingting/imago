import { Activity, FileText, Palette, Pause, Sparkles } from "lucide-react";

import { fileName } from "../../lib/format";
import { laneProgress, numeric } from "../../lib/service";
import { useI18n } from "../../i18n";
import type { ServiceStatus } from "../../types/api";
import { Tooltip } from "../../components/ui/Tooltip";
import { Badge, Button } from "../../components/ui";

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
  const progress = laneProgress(status);
  if (!status || !progress) {
    return null;
  }

  const theme = status.mode === "theme";
  const { completed, total, pending, percent } = progress;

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
      <div className="flex items-center gap-y-2 gap-x-3.5 flex-wrap min-w-0">
        <span className="u-eyebrow inline-flex items-center gap-[7px] text-ink tracking-[0.14em] whitespace-nowrap">
          {theme ? (
            <Palette size={13} aria-hidden="true" />
          ) : (
            <FileText size={13} aria-hidden="true" />
          )}
          {theme ? t("Theme queue") : t("Source queue")}
        </span>

        {onPause && status.mode === "source" && (
          <Button variant="text" onClick={() => onPause(!status.source_paused)}>
            {status.source_paused ? t("Resume source") : t("Pause source")}
          </Button>
        )}
        {preempted || waitingForIdle ? (
          <Badge
            tone="neutral"
            mono
            className="flex-[1_1_120px] text-muted text-ellipsis gap-1.5 min-w-0 max-w-full min-h-0 py-[3px] px-[9px] overflow-hidden"
          >
            <Pause size={12} aria-hidden="true" />
            <span className="u-truncate">
              {preempted
                ? t("Paused for a submitted job")
                : t("Waiting for the current idle image")}
            </span>
          </Badge>
        ) : item ? (
          <Tooltip label={item.title}>
            <Badge
              tone="neutral"
              mono
              className="flex-[1_1_120px] text-muted text-ellipsis gap-1.5 min-w-0 max-w-full min-h-0 py-[3px] px-[9px] overflow-hidden"
            >
              <span className="u-truncate">{item.label}</span>
            </Badge>
          </Tooltip>
        ) : null}

        <span className="flex-[1_1_100%] inline-flex items-center flex-wrap gap-y-1 gap-x-3 min-w-0 text-muted text-xs">
          <LaneCount value={completed} label={t("done")} />
          {pending !== null && <LaneCount value={pending} label={t("pending")} />}
          <span className="whitespace-nowrap font-mono text-2xs tabular-nums tracking-[0.08em] text-ink">
            {percent === null ? t("Unbounded") : `${percent}%`}
          </span>
        </span>
      </div>

      {total === null ? (
        <span className="lane__meter block w-full h-[5px] appearance-none border-0 overflow-hidden lane__meter--open" aria-hidden="true" />
      ) : (
        <progress
          className="lane__meter block w-full h-[5px] appearance-none border-0 overflow-hidden"
          value={completed}
          max={total}
          aria-label={t("{completed} of {total} prompts rendered", {
            completed: completed.toLocaleString(locale),
            total: total.toLocaleString(locale),
          })}
        />
      )}

      <LaneActivity stage={running ? status.stage : null} prompt={prompt} />
    </section>
  );
}

export function IdleLane({ status }: SourceLaneProps) {
  const { t } = useI18n();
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
      <div className="flex items-center gap-y-2 gap-x-3.5 flex-wrap min-w-0">
        <span className="u-eyebrow inline-flex items-center gap-[7px] text-ink tracking-[0.14em] whitespace-nowrap">
          <Sparkles size={13} aria-hidden="true" />
          {t("Idle queue")}
        </span>

        <Badge
          tone="neutral"
          mono
          className="flex-[1_1_120px] text-muted text-ellipsis gap-1.5 min-w-0 max-w-full min-h-0 py-[3px] px-[9px] overflow-hidden"
        >
          {waiting && <Pause size={12} aria-hidden="true" />}
          {running
            ? t("Generating idle image")
            : waiting
              ? t("Waiting for foreground work")
              : t("Ready when other queues are empty")}
        </Badge>

        <span className="flex-[1_1_100%] inline-flex items-center flex-wrap gap-y-1 gap-x-3 min-w-0 text-muted text-xs">
          <LaneCount value={generated} label={t("generated")} />
          {failed > 0 && <LaneCount value={failed} label={t("failed")} />}
          {(queued > 0 || runningCount > 0) && (
            <span className="whitespace-nowrap font-mono text-2xs tabular-nums tracking-[0.08em] text-ink">
              {runningCount > 0 ? t("running") : t("queued")}
            </span>
          )}
        </span>
      </div>

      <span className="lane__meter block w-full h-[5px] appearance-none border-0 overflow-hidden lane__meter--open" aria-hidden="true" />

      <LaneActivity stage={running ? status.stage : null} prompt={prompt} />
    </section>
  );
}

/** A lane count, its label before the number in Chinese and after it in English. */
function LaneCount({ value, label }: { value: number; label: string }) {
  const { locale } = useI18n();
  const number = (
    <strong className="text-ink font-semibold tabular-nums">
      {value.toLocaleString(locale)}
    </strong>
  );
  return locale === "zh-CN" ? (
    <span className="whitespace-nowrap">{label} {number}</span>
  ) : (
    <span className="whitespace-nowrap">{number} {label}</span>
  );
}

/** The running stage and the prompt a lane is rendering, when it is. */
function LaneActivity({ stage, prompt }: { stage: string | null | undefined; prompt: string | null | undefined }) {
  return (
    <>
      {stage && (
        <Tooltip label={stage}>
          <p className="flex items-center gap-[7px] min-w-0 text-accent font-mono text-2xs tracking-[0.02em] whitespace-nowrap overflow-hidden">
            <Activity size={12} aria-hidden="true" />
            <span className="u-truncate">{stage}</span>
          </p>
        </Tooltip>
      )}
      {prompt && (
        <Tooltip label={prompt}>
          <p className="u-truncate block text-muted text-sm">{prompt}</p>
        </Tooltip>
      )}
    </>
  );
}
