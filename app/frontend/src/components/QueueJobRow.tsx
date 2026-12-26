import {
  ArrowRight,
  Check,
  ChevronDown,
  CircleAlert,
  Clock3,
  FolderOutput,
  ImageIcon,
  LoaderCircle,
  RotateCcw,
  Wand2,
  X,
} from "lucide-react";
import { memo } from "react";

import { Tooltip } from "./Tooltip";
import { IconButton, Notice } from "./ui";
import { type MessageKey, serviceLabel, useI18n, workflowLabel } from "../i18n";
import { api } from "../lib/api";
import {
  fileName,
  formatDate,
  formatDuration,
  formatRelativeTime,
  formatSeed,
} from "../lib/format";
import type { Job } from "../types/api";

const STATE_LABELS: Record<Job["state"], MessageKey> = {
  queued: "queued",
  running: "Generating",
  succeeded: "Succeeded",
  failed: "Failed",
  cancelled: "Job cancelled",
};

const STATE_ICONS = {
  queued: Clock3,
  running: LoaderCircle,
  succeeded: Check,
  failed: CircleAlert,
  cancelled: X,
} as const;

function runtime(job: Job, locale: string): string | null {
  if (!job.started_at || !job.finished_at) {
    return null;
  }
  const seconds =
    (new Date(job.finished_at).getTime() -
      new Date(job.started_at).getTime()) /
    1_000;
  return seconds >= 0 ? formatDuration(seconds, locale) : null;
}

export const JobRow = memo(function JobRow({
  job,
  expanded,
  onToggle,
  onOpenGallery,
  onCancel,
  onRetry,
  onReuse,
  onPromote,
  busy,
}: {
  job: Job;
  expanded: boolean;
  onToggle: (id: string) => void;
  onOpenGallery: (outputPath: string) => void;
  onCancel: ((job: Job) => void) | null;
  onRetry: ((job: Job) => void) | null;
  onReuse: ((job: Job) => void) | null;
  onPromote: ((job: Job) => void) | null;
  busy: boolean;
}) {
  const { locale, t } = useI18n();
  const effective = job.effective?.params;
  const baseWidth = effective?.width;
  const baseHeight = effective?.height;
  // The service computes the output size of every job it describes.
  const outputWidth = job.effective?.output.width;
  const outputHeight = job.effective?.output.height;
  const outputDiffersFromBase =
    outputWidth !== undefined &&
    outputHeight !== undefined &&
    baseWidth !== undefined &&
    baseHeight !== undefined &&
    (outputWidth !== baseWidth || outputHeight !== baseHeight);
  const steps = effective?.steps;
  const workflow =
    effective?.workflow ??
    job.request.params?.workflow ??
    "standard";
  const acceleration =
    effective?.acceleration_mode ??
    job.request.params?.acceleration_mode ??
    "standard";
  const behavior = `${workflowLabel(workflow, locale, t)}${
    acceleration === "turbo" ? ` · ${t("INT8 Turbo")}` : ""
  }`;
  // The reference mode as the job's model declared it, and its images.
  const referenceMode = job.effective?.references;
  const referenceCount = Object.values(job.request.references?.images ?? {})
    .reduce((count, ids) => count + ids.length, 0);
  const referenceLabel = referenceMode && referenceCount
    ? t(
        referenceCount === 1 ? "{mode} · {count} reference" : "{mode} · {count} references",
        {
          mode: serviceLabel(referenceMode.label, locale, t),
          count: referenceCount,
        },
      )
    : null;
  const seed = effective?.seed;
  const model = effective?.model;
  // The finishing stages the job's program runs, in the service's order,
  // named as the service publishes them.
  const finishStages = api.cachedDefaults()?.options.limits.finish_stages;
  const pipeline = job.program && finishStages
    ? job.program.stages
      .filter((stage) => stage in finishStages)
      .map((stage) => serviceLabel(finishStages[stage], locale, t))
      .join(" → ") || t("Base only")
    : null;
  const subdir = job.effective?.output.subdir ?? "";
  const outputs = job.result?.paths ?? [];
  const duration = runtime(job, locale);
  const StateIcon = STATE_ICONS[job.state] ?? Clock3;
  const stateLabel = t(STATE_LABELS[job.state] ?? "queued");

  const detailFacts = [
    behavior,
    referenceLabel,
    outputWidth && outputHeight ? `${outputWidth}×${outputHeight}` : null,
    pipeline,
    steps ? t("{count} steps", { count: steps }) : null,
    seed === undefined
      ? null
      : t("seed {seed}", { seed: formatSeed(seed) }),
    duration,
  ].filter(Boolean) as string[];
  const compactFacts = [
    outputWidth && outputHeight ? `${outputWidth}×${outputHeight}` : null,
    duration ?? (steps ? t("{count} steps", { count: steps }) : null),
    formatRelativeTime(job.created_at, locale),
  ].filter(Boolean) as string[];

  const outputLabel = outputs.length
    ? outputs.length === 1
      ? fileName(outputs[0])
      : `${t("{count} images", { count: outputs.length })} · ${outputs.map(fileName).join(", ")}`
    : null;
  const outputSummary = outputs.length
    ? outputs.length === 1
      ? fileName(outputs[0])
      : t("{count} images", { count: outputs.length })
    : null;

  const sub =
    job.state === "failed" && job.error
      ? job.error
      : outputSummary ??
        (job.state === "running"
          ? t("Rendering…")
          : job.state === "queued"
            ? t("Waiting for a slot")
            : t("No output recorded"));
  const timeline = [
    t("Queued {date}", {
      date: formatDate(job.created_at, {}, locale),
    }),
    job.started_at
      ? t("Started {date}", {
          date: formatDate(job.started_at, {}, locale),
        })
      : null,
    job.finished_at
      ? t("Finished {date}", {
          date: formatDate(job.finished_at, {}, locale),
        })
      : null,
  ].filter(Boolean) as string[];
  const promptPreview =
    job.request.prompt.length > 320
      ? `${job.request.prompt.slice(0, 319).trimEnd()}…`
      : job.request.prompt;
  const hoverDetails = (
    <span className="job-row__tooltip grid gap-[5px] max-w-[min(42ch,_70vw)] text-left whitespace-normal">
      <strong>{stateLabel}</strong>
      <span className="block wrap-anywhere">{promptPreview}</span>
      <span className="block wrap-anywhere">
        {[model ? fileName(model) : null, ...detailFacts]
          .filter(Boolean)
          .join(" · ")}
      </span>
      {outputLabel && <span className="block wrap-anywhere">{outputLabel}</span>}
      <span className="block wrap-anywhere">{timeline.join(" · ")}</span>
    </span>
  );
  const summaryLabel = [
    stateLabel,
    sub,
    promptPreview,
    model ? fileName(model) : null,
    ...detailFacts,
    outputLabel === sub ? null : outputLabel,
    ...timeline,
  ]
    .filter(Boolean)
    .join(". ");

  return (
    <li className={`job-row job-row--${job.state}`}>
      <Tooltip label={hoverDetails} placement="left" delay={260}>
        <button
          type="button"
          className="job-row__summary"
          onClick={() => onToggle(job.id)}
          aria-expanded={expanded}
          aria-label={summaryLabel}
        >
          <span className="inline-flex text-[var(--row)]">
            <StateIcon
              size={14}
              className={job.state === "running" ? "spin" : undefined}
              aria-hidden="true"
            />
            <span className="sr-only">{stateLabel}</span>
          </span>
          <span className="grid gap-0.5 min-w-0">
            <span
              className={`flex items-center gap-[5px] min-w-0 text-sm font-medium ${
                job.state === "failed" ? "text-hot" : "text-ink"
              }`}
            >
              {outputSummary && job.state !== "failed" && (
                <ImageIcon className="flex-none" size={12} aria-hidden="true" />
              )}
              <span className="truncate min-w-0">{sub}</span>
            </span>
            <span className="job-row__facts-line">
              {compactFacts.length
                ? compactFacts.join(" · ")
                : t("Details unavailable")}
            </span>
          </span>
          <ChevronDown
            size={15}
            className="surface-disclosure__chevron"
            aria-hidden="true"
          />
        </button>
      </Tooltip>

      {expanded && (
        <div className="grid gap-[9px] min-w-0 mt-0 mr-2.5 mb-0 ml-3.5 pt-0.5 px-0 pb-2.5 border-t border-t-line animate-[surface-in_0.2s_var(--ease)_backwards]">
          <p className="u-eyebrow pt-[9px] tracking-[0.12em]">{t("Prompt")}</p>
          <p className="text-sm leading-[1.6] wrap-anywhere">{job.request.prompt}</p>

          <dl className="job-specs grid grid-cols-[repeat(auto-fit,minmax(88px,1fr))] gap-px m-0 bg-line border border-line rounded-sm overflow-hidden">
            <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
              <dt className="u-eyebrow tracking-[0.14em]">{t("Render behavior")}</dt>
              <dd className="u-truncate m-0 text-sm font-medium tabular-nums">{behavior}</dd>
            </div>
            <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
              <dt className="u-eyebrow tracking-[0.14em]">{t("Output size")}</dt>
              <dd className="u-truncate m-0 text-sm font-medium tabular-nums">
                {outputWidth && outputHeight
                  ? `${outputWidth} × ${outputHeight}`
                  : t("Unavailable")}
              </dd>
            </div>
            {outputDiffersFromBase && (
              <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
                <dt className="u-eyebrow tracking-[0.14em]">{t("Base render")}</dt>
                <dd className="u-truncate m-0 text-sm font-medium tabular-nums">{`${baseWidth} × ${baseHeight}`}</dd>
              </div>
            )}
            <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
              <dt className="u-eyebrow tracking-[0.14em]">{t("Steps")}</dt>
              <dd className="u-truncate m-0 text-sm font-medium tabular-nums">{steps ?? t("Unavailable")}</dd>
            </div>
            <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
              <dt className="u-eyebrow tracking-[0.14em]">{t("Seed")}</dt>
              <dd className="u-truncate m-0 text-sm font-medium tabular-nums">{seed === undefined ? t("Unavailable") : formatSeed(seed)}</dd>
            </div>
            <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
              <dt className="u-eyebrow tracking-[0.14em]">{t("Model")}</dt>
              <dd className="u-truncate m-0 text-sm font-medium tabular-nums">
                {model ? (
                  <Tooltip label={model}>
                    <span>{fileName(model)}</span>
                  </Tooltip>
                ) : (
                  t("Unavailable")
                )}
              </dd>
            </div>
            <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
              <dt className="u-eyebrow tracking-[0.14em]">{t("Pipeline")}</dt>
              <dd className="u-truncate m-0 text-sm font-medium tabular-nums">{pipeline ?? t("Unavailable")}</dd>
            </div>
            {job.program && <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0"><dt className="u-eyebrow tracking-[0.14em]">{t("Plan details")}</dt><dd className="u-truncate m-0 text-sm font-medium tabular-nums"><code>{job.program.fingerprint.slice(0, 12)}</code> · {job.program.backend} · v{job.program.version}</dd></div>}
            {job.result?.timings && Object.keys(job.result.timings).length > 0 && (() => {
              const stageLabels = api.cachedDefaults()?.options.limits.timing_stages ?? {};
              const entries = Object.entries(job.result.timings).filter(([stage]) => stage in stageLabels);
              if (entries.length === 0) return null;
              return (
                <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
                  <dt className="u-eyebrow tracking-[0.14em]">{t("Stage timings")}</dt>
                  <dd className="u-truncate job-row__timings font-mono text-2xs m-0 text-sm font-medium tabular-nums">
                    {entries.map(([stage, seconds]) => `${serviceLabel(stageLabels[stage], locale, t)} ${formatDuration(seconds, locale)}`).join(" · ")}
                  </dd>
                </div>
              );
            })()}
            {referenceLabel && (
              <div className="grid gap-0.5 py-1.5 px-2 bg-surface-2 min-w-0">
                <dt className="u-eyebrow tracking-[0.14em]">{t("Conditioning")}</dt>
                <dd className="u-truncate m-0 text-sm font-medium tabular-nums">{referenceLabel}</dd>
              </div>
            )}
          </dl>

          <div className="job-row__facts flex items-center gap-y-1.5 gap-x-2.5 flex-wrap min-w-0 text-muted text-xs">
            <Tooltip label={job.id}>
              <span className="truncate inline-flex items-center gap-1.5 min-w-0 max-w-full">
                <code className="py-0.5 px-[7px] bg-surface-2 border border-line rounded-xs font-mono text-2xs">{job.id.slice(0, 8)}</code>
              </span>
            </Tooltip>
            <IconButton
              variant="quiet"
              size="xs"
              className="cursor-help"
              label={timeline.join(". ")}
              tooltipOpenOnClick
              tooltip={
                <span className="job-row__tooltip grid gap-[5px] max-w-[min(42ch,_70vw)] text-left whitespace-normal">
                  {timeline.map((item) => (
                    <span key={item}>{item}</span>
                  ))}
                </span>
              }
            >
              <Clock3 size={13} aria-hidden="true" />
            </IconButton>
            {subdir && (
              <Tooltip label={subdir}>
                <span className="truncate inline-flex items-center gap-1.5 min-w-0 max-w-full">
                  <FolderOutput size={12} aria-hidden="true" />
                  {subdir}
                </span>
              </Tooltip>
            )}
            {job.attempts > 1 && (
              <span className="truncate inline-flex items-center gap-1.5 min-w-0 max-w-full">
                <RotateCcw size={12} aria-hidden="true" />
                {t("{count} attempts", { count: job.attempts })}
              </span>
            )}
          </div>

          {job.error && (
            <Notice
              tone="danger"
              compact
              role="alert"
              icon={<CircleAlert size={14} aria-hidden="true" />}
              className="wrap-anywhere"
            >
              {job.error}
            </Notice>
          )}
          {outputs.length > 0 && (
            <div className="flex items-center justify-between gap-2 min-w-0 py-1.5 px-2 bg-accent-soft rounded-sm text-sm [&>span]:inline-flex [&>span]:items-center [&>span]:gap-2 [&>span]:min-w-0 [&>span]:text-accent [&>span]:font-mono [&>span]:text-2xs [&>span]:truncate [&>span>span]:min-w-0 [&>span>span]:truncate">
              <Tooltip label={outputs.join("\n")}>
                <span>
                  <ImageIcon size={14} aria-hidden="true" />
                  <span>{outputs.map(fileName).join(", ")}</span>
                </span>
              </Tooltip>
              <IconButton
                variant="quiet"
                size="sm"
                className="job-row__action"
                label={t("Open image")}
                tooltipPlacement="left"
                onClick={() => onOpenGallery(outputs[0])}
              >
                <ArrowRight size={15} aria-hidden="true" />
              </IconButton>
            </div>
          )}

          {(onReuse || onRetry || onCancel || onPromote) && (
            <div className="flex items-center justify-end gap-1 flex-wrap min-w-0 pt-px">
              {onPromote && <button type="button" className="button button--secondary button--small" onClick={() => onPromote(job)} disabled={busy}>{t("Make final")}</button>}
              {onReuse && (
                <IconButton
                  variant="quiet"
                  size="sm"
                  className="job-row__action"
                  label={t("Reuse prompt")}
                  tooltipPlacement="top"
                  onClick={() => onReuse(job)}
                >
                  <Wand2 size={15} aria-hidden="true" />
                </IconButton>
              )}
              {onRetry && (
                <IconButton
                  variant="quiet"
                  size="sm"
                  className="job-row__action"
                  label={t("Retry")}
                  tooltipPlacement="top"
                  onClick={() => onRetry(job)}
                  disabled={busy}
                  aria-busy={busy}
                >
                  <RotateCcw
                    size={15}
                    className={busy ? "spin" : undefined}
                    aria-hidden="true"
                  />
                </IconButton>
              )}
              {onCancel && (
                <IconButton
                  variant="quiet"
                  danger
                  size="sm"
                  className="job-row__action"
                  label={t("Cancel")}
                  tooltipPlacement="top"
                  onClick={() => onCancel(job)}
                  disabled={busy}
                  aria-busy={busy}
                >
                  {busy ? (
                    <LoaderCircle
                      size={15}
                      className="spin"
                      aria-hidden="true"
                    />
                  ) : (
                    <X size={15} aria-hidden="true" />
                  )}
                </IconButton>
              )}
            </div>
          )}
        </div>
      )}
    </li>
  );
});
