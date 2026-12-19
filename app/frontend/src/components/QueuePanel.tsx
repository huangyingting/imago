import {
  ArrowRight,
  Check,
  ChevronDown,
  CircleAlert,
  Clock3,
  FolderOutput,
  ImageIcon,
  ListTodo,
  LoaderCircle,
  RefreshCw,
  RotateCcw,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import {
  memo,
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";

import { IdleLane, SourceLane } from "./SourceLane";
import { Tooltip } from "./Tooltip";
import { usePolling } from "../hooks/usePolling";
import type { NotificationInput } from "../hooks/useNotifications";
import { type MessageKey, useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { mergeRecentJobs } from "../lib/jobs";
import {
  expectedOutputSize,
  generationRemixFromJob,
  jobResubmission,
  type GenerationRemix,
} from "../lib/generation";
import {
  fileName,
  formatDate,
  formatDuration,
  formatRelativeTime,
  formatSeed,
} from "../lib/format";
import type {
  Job,
  JobCounts,
  ServiceStatus,
} from "../types/api";

interface QueuePanelProps {
  acceptedJobs: Job[];
  /** Bumped by the live event stream whenever a job changes state. */
  revision: number;
  live: boolean;
  status: ServiceStatus | null;
  liveCounts?: JobCounts | null;
  onJobsLoaded?: (jobs: Job[]) => void;
  onOpenGallery: (outputPath: string) => void;
  onRemix?: (remix: GenerationRemix) => void;
  onNotify?: (input: NotificationInput) => void;
  onAccepted?: (job: Job) => void;
}

type Filter = "all" | "active" | "succeeded" | "failed";

const LIVE_SAFETY_POLL_MS = 30_000;
const FALLBACK_POLL_MS = 4_000;

const EMPTY_COUNTS: JobCounts = {
  queued: 0,
  running: 0,
  succeeded: 0,
  failed: 0,
};

const FILTERS: Array<{ id: Filter; label: MessageKey }> = [
  { id: "all", label: "All" },
  { id: "active", label: "Active" },
  { id: "succeeded", label: "Done" },
  { id: "failed", label: "Failed" },
];

function countsFor(jobs: Job[]): JobCounts {
  return jobs.reduce<JobCounts>(
    (counts, job) => job.state === "cancelled" ? counts : ({
      ...counts,
      [job.state]: counts[job.state] + 1,
    }),
    { ...EMPTY_COUNTS },
  );
}

function filterTotal(counts: JobCounts, filter: Filter): number {
  if (filter === "all") {
    return counts.queued + counts.running + counts.succeeded + counts.failed;
  }
  if (filter === "active") {
    return counts.queued + counts.running;
  }
  return counts[filter];
}

function matches(job: Job, filter: Filter): boolean {
  if (filter === "all") {
    return true;
  }
  if (filter === "active") {
    return job.state === "queued" || job.state === "running";
  }
  return job.state === filter;
}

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

const JobRow = memo(function JobRow({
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
  const enhancement =
    job.effective?.enhancement ?? job.request.enhancement;
  const calculatedOutput =
    baseWidth !== undefined && baseHeight !== undefined
      ? expectedOutputSize({
          width: baseWidth,
          height: baseHeight,
          tiledRedrawEnabled: enhancement?.tiled_redraw.enabled ?? false,
          tiledRedrawUpscaleBy: enhancement?.tiled_redraw.upscale_by ?? 1,
          seedvr2Enabled: enhancement?.seedvr2.enabled ?? false,
          seedvr2Resolution: enhancement?.seedvr2.resolution ?? 1,
          seedvr2MaxResolution: enhancement?.seedvr2.max_resolution ?? 1,
          modelUpscaleEnabled: enhancement?.model_upscale?.enabled ?? false,
          modelUpscaleResolution: enhancement?.model_upscale?.resolution ?? 4096,
        })
      : null;
  const outputWidth =
    job.effective?.output.width ?? calculatedOutput?.width ?? baseWidth;
  const outputHeight =
    job.effective?.output.height ?? calculatedOutput?.height ?? baseHeight;
  const outputDiffersFromBase =
    outputWidth !== undefined &&
    outputHeight !== undefined &&
    baseWidth !== undefined &&
    baseHeight !== undefined &&
    (outputWidth !== baseWidth || outputHeight !== baseHeight);
  const steps = effective?.steps;
  const performance =
    effective?.performance_mode ??
    job.request.params?.performance_mode ??
    "standard";
  const variation =
    effective?.variation_mode ??
    job.request.params?.variation_mode ??
    "stable";
  const acceleration =
    effective?.acceleration_mode ??
    job.request.params?.acceleration_mode ??
    "standard";
  const behavior = `${t(performance === "fast" ? "Fast" : "Standard")} · ${t(
    variation === "explore" ? "Explore" : "Stable",
  )}${acceleration === "turbo" ? ` · ${t("INT8 Turbo")}` : ""}`;
  const styleReferenceCount =
    job.request.style_reference?.images.length ?? 0;
  const styleReferenceLabel = styleReferenceCount
    ? t(
        styleReferenceCount === 1
          ? "Style Reference · {count} reference"
          : "Style Reference · {count} references",
        { count: styleReferenceCount },
      )
    : null;
  const seed = effective?.seed;
  const model = effective?.model;
  const pipeline = enhancement
    ? [
        enhancement.dlss5?.enabled && enhancement.dlss5.position === "before-upscale"
          ? "DLSS 5" : null,
        enhancement.tiled_redraw.enabled ? t("Tiled redraw") : null,
        enhancement.model_upscale?.enabled ? t("Model upscale") : null,
        enhancement.seedvr2.enabled ? "SeedVR2" : null,
        enhancement.blend.enabled ? t("Blend") : null,
        enhancement.dlss5?.enabled && enhancement.dlss5.position !== "before-upscale"
          ? "DLSS 5" : null,
      ].filter(Boolean).join(" → ") || t("Base only")
    : null;
  const subdir = job.effective?.output.subdir ?? "";
  const outputs = job.result?.paths ?? [];
  const duration = runtime(job, locale);
  const StateIcon = STATE_ICONS[job.state] ?? Clock3;
  const stateLabel =
    job.state === "succeeded"
      ? t("Succeeded")
      : job.state === "failed"
        ? t("Failed")
        : job.state === "running"
          ? t("Generating")
          : job.state === "cancelled" ? t("Job cancelled") : t("queued");

  const detailFacts = [
    behavior,
    job.request.identity ? t("Identity Edit") : null,
    job.request.control
      ? t("Depth reference {strength}", {
          strength: job.request.control.strength,
        })
      : null,
    styleReferenceLabel,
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
    <span className="job-row__tooltip">
      <strong>{stateLabel}</strong>
      <span>{promptPreview}</span>
      <span>
        {[model ? fileName(model) : null, ...detailFacts]
          .filter(Boolean)
          .join(" · ")}
      </span>
      {outputLabel && <span>{outputLabel}</span>}
      <span>{timeline.join(" · ")}</span>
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
          <span className="job-row__state">
            <StateIcon
              size={14}
              className={job.state === "running" ? "spin" : undefined}
              aria-hidden="true"
            />
            <span className="sr-only">{stateLabel}</span>
          </span>
          <span className="job-row__lead">
            <span
              className={`job-row__primary ${
                job.state === "failed" ? "job-row__primary--error" : ""
              }`}
            >
              {outputSummary && job.state !== "failed" && (
                <ImageIcon size={12} aria-hidden="true" />
              )}
              <span>{sub}</span>
            </span>
            <span className="job-row__facts-line">
              {compactFacts.length
                ? compactFacts.join(" · ")
                : t("Details unavailable")}
            </span>
          </span>
          <ChevronDown
            size={15}
            className="job-row__chevron"
            aria-hidden="true"
          />
        </button>
      </Tooltip>

      {expanded && (
        <div className="job-row__detail">
          <p className="job-row__label">{t("Prompt")}</p>
          <p className="job-row__full">{job.request.prompt}</p>

          <dl className="job-specs">
            <div>
              <dt>{t("Render behavior")}</dt>
              <dd>{behavior}</dd>
            </div>
            <div>
              <dt>{t("Output size")}</dt>
              <dd>
                {outputWidth && outputHeight
                  ? `${outputWidth} × ${outputHeight}`
                  : t("Unavailable")}
              </dd>
            </div>
            {outputDiffersFromBase && (
              <div>
                <dt>{t("Base render")}</dt>
                <dd>{`${baseWidth} × ${baseHeight}`}</dd>
              </div>
            )}
            <div>
              <dt>{t("Steps")}</dt>
              <dd>{steps ?? t("Unavailable")}</dd>
            </div>
            <div>
              <dt>{t("Seed")}</dt>
              <dd>{seed === undefined ? t("Unavailable") : formatSeed(seed)}</dd>
            </div>
            <div>
              <dt>{t("Model")}</dt>
              <dd>
                {model ? (
                  <Tooltip label={model}>
                    <span>{fileName(model)}</span>
                  </Tooltip>
                ) : (
                  t("Unavailable")
                )}
              </dd>
            </div>
            <div>
              <dt>{t("Pipeline")}</dt>
              <dd>{pipeline ?? t("Unavailable")}</dd>
            </div>
            {job.program && <div><dt>{t("Plan details")}</dt><dd><code>{job.program.fingerprint.slice(0, 12)}</code> · {job.program.backend} · v{job.program.version}</dd></div>}
            {job.result?.timings && Object.keys(job.result.timings).length > 0 && (() => {
              const stageLabels: Record<string, string> = {
                text_encode: t("Prompt"),
                base_sample: t("Base"),
                tiled_redraw: t("Refine"),
                color_match: t("ColorMatch"),
                seedvr2: "SeedVR2",
                blend: t("Blend"),
                dlss5: "DLSS 5",
                save: t("Save"),
              };
              const raw = job.result.timings;
              const filtered = Object.entries(raw).filter(
                ([stage]) => !stage.endsWith("_cuda") && !stage.endsWith("_exclusive") && stage !== "sampling" && stage !== "decode",
              );
              const entries = filtered.length > 0 ? filtered : Object.entries(raw);
              return (
                <div>
                  <dt>{t("Stage timings")}</dt>
                  <dd className="job-row__timings">
                    {entries.map(([stage, seconds]) => `${stageLabels[stage] ?? stage} ${formatDuration(seconds, locale)}`).join(" · ")}
                  </dd>
                </div>
              );
            })()}
            {styleReferenceCount > 0 && (
              <div>
                <dt>{t("Conditioning")}</dt>
                <dd>{styleReferenceLabel}</dd>
              </div>
            )}
          </dl>

          <div className="job-row__facts">
            <Tooltip label={job.id}>
              <span>
                <code>{job.id.slice(0, 8)}</code>
              </span>
            </Tooltip>
            <Tooltip
              openOnClick
              label={
                <span className="job-row__tooltip">
                  {timeline.map((item) => (
                    <span key={item}>{item}</span>
                  ))}
                </span>
              }
            >
              <button
                type="button"
                className="job-row__meta-icon"
                aria-label={timeline.join(". ")}
              >
                <Clock3 size={13} aria-hidden="true" />
              </button>
            </Tooltip>
            {subdir && (
              <Tooltip label={subdir}>
                <span>
                  <FolderOutput size={12} aria-hidden="true" />
                  {subdir}
                </span>
              </Tooltip>
            )}
            {job.attempts > 1 && (
              <span>
                <RotateCcw size={12} aria-hidden="true" />
                {t("{count} attempts", { count: job.attempts })}
              </span>
            )}
          </div>

          {job.error && (
            <p className="job-row__error" role="alert">
              <CircleAlert size={14} aria-hidden="true" />
              {job.error}
            </p>
          )}
          {outputs.length > 0 && (
            <div className="job-row__outputs">
              <Tooltip label={outputs.join("\n")}>
                <span>
                  <ImageIcon size={14} aria-hidden="true" />
                  <span>{outputs.map(fileName).join(", ")}</span>
                </span>
              </Tooltip>
              <Tooltip label={t("Open image")} placement="left">
                <button
                  type="button"
                  className="icon-button icon-button--quiet job-row__action"
                  onClick={() => onOpenGallery(outputs[0])}
                  aria-label={t("Open image")}
                >
                  <ArrowRight size={15} aria-hidden="true" />
                </button>
              </Tooltip>
            </div>
          )}

          {(onReuse || onRetry || onCancel || onPromote) && (
            <div className="job-row__actions">
              {onPromote && <button type="button" className="button button--secondary button--small" onClick={() => onPromote(job)} disabled={busy}>{t("Make final")}</button>}
              {onReuse && (
                <Tooltip label={t("Reuse prompt")}>
                  <button
                    type="button"
                    className="icon-button icon-button--quiet job-row__action"
                    onClick={() => onReuse(job)}
                    aria-label={t("Reuse prompt")}
                  >
                    <Wand2 size={15} aria-hidden="true" />
                  </button>
                </Tooltip>
              )}
              {onRetry && (
                <Tooltip label={t("Retry")}>
                  <button
                    type="button"
                    className="icon-button icon-button--quiet job-row__action"
                    onClick={() => onRetry(job)}
                    disabled={busy}
                    aria-busy={busy}
                    aria-label={t("Retry")}
                  >
                    <RotateCcw
                      size={15}
                      className={busy ? "spin" : undefined}
                      aria-hidden="true"
                    />
                  </button>
                </Tooltip>
              )}
              {onCancel && (
                <Tooltip label={t("Cancel")}>
                  <button
                    type="button"
                    className="icon-button icon-button--quiet icon-button--danger job-row__action"
                    onClick={() => onCancel(job)}
                    disabled={busy}
                    aria-busy={busy}
                    aria-label={t("Cancel")}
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
                  </button>
                </Tooltip>
              )}
            </div>
          )}
        </div>
      )}
    </li>
  );
});

/**
 * Job history for the studio drawer: filters, the background lane, and the
 * expandable rows. The drawer owns the heading and the close affordance.
 */
export function QueuePanel({
  acceptedJobs,
  revision,
  live,
  status,
  liveCounts,
  onJobsLoaded,
  onOpenGallery,
  onRemix,
  onNotify,
  onAccepted,
}: QueuePanelProps) {
  const { locale, t } = useI18n();
  const [filter, setFilter] = useState<Filter>("all");
  const [expanded, setExpanded] = useState<string | null>(null);
  const [busyJobs, setBusyJobs] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [clearing, setClearing] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [cancelled, setCancelled] = useState<string[]>([]);
  const clearQuestionId = useId();
  const clearTriggerRef = useRef<HTMLButtonElement>(null);
  const clearKeepRef = useRef<HTMLButtonElement>(null);
  const queueFallbackFocusRef = useRef<HTMLButtonElement>(null);
  const filterButtonRefs = useRef(new Map<Filter, HTMLButtonElement>());
  const restoreClearFocusRef = useRef(false);
  const focusQueueAfterClearRef = useRef(false);
  const lastRevision = useRef(revision);
  const liveCountsRef = useRef(liveCounts);
  liveCountsRef.current = liveCounts;

  const load = useCallback(
    async (signal: AbortSignal) => {
      const observedCounts = liveCountsRef.current;
      return { ...await api.jobs(50, null, signal), observedCounts };
    },
    [],
  );
  const polling = usePolling({
    load,
    intervalMs: live ? LIVE_SAFETY_POLL_MS : FALLBACK_POLL_MS,
  });
  const { refresh } = polling;

  useEffect(() => {
    if (revision !== lastRevision.current) {
      lastRevision.current = revision;
      refresh();
    }
  }, [refresh, revision]);

  const jobs = useMemo(() => {
    const dropped = new Set(cancelled);
    return mergeRecentJobs(polling.data?.jobs ?? [], acceptedJobs).filter(
      (job) => !dropped.has(job.id),
    );
  }, [acceptedJobs, cancelled, polling.data]);
  const counts = useMemo(
    () => (live && liveCounts !== polling.data?.observedCounts ? liveCounts : null) ??
      polling.data?.counts ?? countsFor(jobs),
    [jobs, live, liveCounts, polling.data],
  );
  const visible = useMemo(
    () => jobs.filter((job) => matches(job, filter)),
    [filter, jobs],
  );

  useEffect(() => {
    if (counts.queued === 0) {
      if (confirmClear) {
        focusQueueAfterClearRef.current = true;
      }
      setConfirmClear(false);
    }
  }, [confirmClear, counts.queued]);

  useEffect(() => {
    if (confirmClear) {
      clearKeepRef.current?.focus({ preventScroll: true });
    } else if (restoreClearFocusRef.current) {
      restoreClearFocusRef.current = false;
      clearTriggerRef.current?.focus({ preventScroll: true });
    } else if (focusQueueAfterClearRef.current) {
      focusQueueAfterClearRef.current = false;
      queueFallbackFocusRef.current?.focus({ preventScroll: true });
    }
  }, [confirmClear]);

  const cancelClear = useCallback(() => {
    restoreClearFocusRef.current = true;
    setConfirmClear(false);
  }, []);

  const handlePanelKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (
        event.key !== "Escape"
        || event.defaultPrevented
        || !confirmClear
        || clearing
      ) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      cancelClear();
    },
    [cancelClear, clearing, confirmClear],
  );

  const handleFilterKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLButtonElement>, current: Filter) => {
      const currentIndex = FILTERS.findIndex((option) => option.id === current);
      let nextIndex: number | null = null;
      if (event.key === "Home") nextIndex = 0;
      else if (event.key === "End") nextIndex = FILTERS.length - 1;
      else if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        nextIndex = (currentIndex + 1) % FILTERS.length;
      } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        nextIndex = (currentIndex - 1 + FILTERS.length) % FILTERS.length;
      }
      if (nextIndex === null) return;
      event.preventDefault();
      const next = FILTERS[nextIndex]?.id;
      if (!next) return;
      setFilter(next);
      filterButtonRefs.current.get(next)?.focus({ preventScroll: true });
    },
    [],
  );

  useEffect(() => {
    if (!polling.data) return;
    onJobsLoaded?.(polling.data.jobs);
    const listed = new Set([...polling.data.jobs, ...acceptedJobs].map((job) => job.id));
    setCancelled((current) => current.some((id) => !listed.has(id))
      ? current.filter((id) => listed.has(id)) : current);
  }, [acceptedJobs, onJobsLoaded, polling.data]);

  const toggleExpanded = useCallback((id: string) => {
    setExpanded((current) => current === id ? null : id);
  }, []);

  const setJobBusy = useCallback((id: string, busy: boolean) => {
    setBusyJobs((current) => {
      if (current.has(id) === busy) return current;
      const next = new Set(current);
      if (busy) next.add(id);
      else next.delete(id);
      return next;
    });
  }, []);

  const handleCancel = useCallback(
    async (job: Job) => {
      setJobBusy(job.id, true);
      try {
        await api.cancelJob(job.id);
        if (job.state === "queued") setCancelled((current) =>
          current.includes(job.id) ? current : [...current, job.id],
        );
        onNotify?.({
          key: `job:${job.id}`,
          tone: "info",
          priority: job.state === "running" ? 1 : 2,
          title: t(job.state === "running" ? "Cancellation requested" : "Job cancelled"),
        });
      } catch (error) {
        onNotify?.({
          tone: "error",
          title: t("Could not cancel the job"),
          description: errorMessage(error, locale),
        });
      } finally {
        setJobBusy(job.id, false);
        refresh();
      }
    },
    [locale, onNotify, refresh, setJobBusy, t],
  );

  const handleRetry = useCallback(
    async (job: Job) => {
      const submission = jobResubmission(job);
      if (!submission) {
        onNotify?.({
          tone: "error",
          title: t("Job can no longer be retried"),
        });
        return;
      }
      setJobBusy(job.id, true);
      try {
        const response = await api.submitJob(submission);
        onAccepted?.(response.job);
        onNotify?.({
          tone: "success",
          title: t("Job resubmitted"),
        });
      } catch (error) {
        onNotify?.({
          tone: "error",
          title: t("Could not retry the job"),
          description: errorMessage(error, locale),
        });
      } finally {
        setJobBusy(job.id, false);
        refresh();
      }
    },
    [locale, onAccepted, onNotify, refresh, setJobBusy, t],
  );

  const handlePromote = useCallback(async (job: Job) => {
    setJobBusy(job.id, true);
    try {
      const response = await api.promoteJob(job.id);
      onAccepted?.(response.job);
      onNotify?.({tone:"success", title:t("Final queued")});
    } catch (error) {
      onNotify?.({tone:"error", title:t("Could not promote draft"), description:errorMessage(error, locale)});
    } finally { setJobBusy(job.id, false); refresh(); }
  }, [locale, onAccepted, onNotify, refresh, setJobBusy, t]);

  const handleSourcePause = useCallback(async (paused: boolean) => {
    try { await api.pauseSource(paused); refresh(); }
    catch (error) { onNotify?.({tone:"error", title:t("Could not change source queue"), description:errorMessage(error, locale)}); }
  }, [locale, onNotify, refresh, t]);

  const handleReuse = useCallback(
    (job: Job) => {
      const remix = generationRemixFromJob(job);
      if (!remix) {
        onNotify?.({
          tone: "error",
          title: t("No reusable prompt"),
        });
        return;
      }
      onRemix?.(remix);
    },
    [onNotify, onRemix, t],
  );

  const handleClearQueued = useCallback(async () => {
    setClearing(true);
    try {
      const response = await api.clearQueuedJobs();
      focusQueueAfterClearRef.current = true;
      setConfirmClear(false);
      onNotify?.({
        tone: response.cleared > 0 ? "success" : "info",
        title:
          response.cleared > 0
            ? t(
                response.cleared === 1
                  ? "Cleared {count} queued job"
                  : "Cleared {count} queued jobs",
                { count: response.cleared.toLocaleString(locale) },
              )
            : t("The queue was already empty"),
      });
    } catch (error) {
      onNotify?.({
        tone: "error",
        title: t("Could not clear the queue"),
        description: errorMessage(error, locale),
      });
    } finally {
      setClearing(false);
      refresh();
    }
  }, [locale, onNotify, refresh, t]);

  return (
    <div className="queue-panel" onKeyDown={handlePanelKeyDown}>
      <div className="queue-panel__toolbar">
        <div
          className="segmented"
          role="radiogroup"
          aria-label={t("Filter jobs")}
        >
          {FILTERS.map((option) => (
            <button
              type="button"
              key={option.id}
              className={`segmented__option ${
                filter === option.id ? "is-active" : ""
              }`}
              onClick={() => setFilter(option.id)}
              onKeyDown={(event) => handleFilterKeyDown(event, option.id)}
              role="radio"
              aria-checked={filter === option.id}
              tabIndex={filter === option.id ? 0 : -1}
              ref={(node) => {
                if (node) filterButtonRefs.current.set(option.id, node);
                else filterButtonRefs.current.delete(option.id);
                if (option.id === "all") queueFallbackFocusRef.current = node;
              }}
            >
              {t(option.label)}
              <small>
                {filterTotal(counts, option.id).toLocaleString(locale)}
              </small>
            </button>
          ))}
        </div>
        <Tooltip label={t("Refresh queue")} placement="left">
          <button
            type="button"
            className="icon-button icon-button--quiet"
            onClick={polling.refresh}
            disabled={polling.refreshing}
            aria-busy={polling.refreshing}
            aria-label={t("Refresh queue")}
          >
            <RefreshCw
              size={16}
              className={polling.refreshing ? "spin" : undefined}
              aria-hidden="true"
            />
          </button>
        </Tooltip>
      </div>

      {counts.queued > 0 && (
        <div className="queue-panel__backlog">
          {confirmClear ? (
            <>
              <span
                className="queue-panel__backlog-text"
                id={clearQuestionId}
              >
                {t(
                  counts.queued === 1
                    ? "Drop {count} queued job? Running work finishes."
                    : "Drop {count} queued jobs? Running work finishes.",
                  { count: counts.queued.toLocaleString(locale) },
                )}
              </span>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={cancelClear}
                disabled={clearing}
                aria-describedby={clearQuestionId}
                ref={clearKeepRef}
              >
                {t("Keep")}
              </button>
              <button
                type="button"
                className="button button--danger button--small"
                onClick={handleClearQueued}
                disabled={clearing}
                aria-busy={clearing}
                aria-describedby={clearQuestionId}
              >
                {clearing ? (
                  <LoaderCircle size={14} className="spin" aria-hidden="true" />
                ) : (
                  <Trash2 size={14} aria-hidden="true" />
                )}
                {t("Clear queue")}
              </button>
            </>
          ) : (
            <>
              <span className="queue-panel__backlog-text">
                {t(
                  counts.queued === 1
                    ? "{count} job is waiting to render."
                    : "{count} jobs are waiting to render.",
                  { count: counts.queued.toLocaleString(locale) },
                )}
              </span>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() => setConfirmClear(true)}
                ref={clearTriggerRef}
              >
                <Trash2 size={14} aria-hidden="true" />
                {t("Clear queue")}
              </button>
            </>
          )}
        </div>
      )}

      <SourceLane status={status} onPause={handleSourcePause} />
      <IdleLane status={status} />

      {Boolean(polling.error) && jobs.length > 0 && (
        <div className="notice notice--warning">
          <CircleAlert size={17} aria-hidden="true" />
          <span>
            {t("Showing the latest available job data. {error}", {
              error: errorMessage(polling.error, locale),
            })}
          </span>
          <button type="button" className="text-button" onClick={polling.refresh}>
            {t("Retry")}
          </button>
        </div>
      )}

      {polling.loading && jobs.length === 0 ? (
        <ul className="job-rows" aria-label={t("Loading jobs")}>
          {Array.from({ length: 4 }, (_, index) => (
            <li className="job-row job-row--skeleton" key={index}>
              <div className="skeleton skeleton--line" />
            </li>
          ))}
        </ul>
      ) : visible.length > 0 ? (
        <ul className="job-rows" aria-label={t("Submitted jobs")}>
          {visible.map((job) => (
            <JobRow
              job={job}
              key={job.id}
              expanded={expanded === job.id}
              onToggle={toggleExpanded}
              onOpenGallery={onOpenGallery}
              onCancel={job.state === "queued" || (job.state === "running" && status?.current?.job_id === job.id && status.cancel_job_id !== job.id) ? handleCancel : null}
              onPromote={job.draft && job.state === "succeeded" ? handlePromote : null}
              onRetry={job.state === "failed" ? handleRetry : null}
              onReuse={onRemix ? handleReuse : null}
              busy={busyJobs.has(job.id)}
            />
          ))}
        </ul>
      ) : polling.error ? (
        <section className="empty-state">
          <span className="empty-state__icon">
            <CircleAlert size={24} aria-hidden="true" />
          </span>
          <h2>{t("Job history is unavailable")}</h2>
          <p>{errorMessage(polling.error, locale)}</p>
          <button
            type="button"
            className="button button--secondary"
            onClick={polling.refresh}
          >
            <RefreshCw size={16} aria-hidden="true" />
            {t("Try again")}
          </button>
        </section>
      ) : jobs.length > 0 ? (
        <p className="job-rows__empty">
          {t("No {filter} jobs among the latest {count}.", {
            filter: t(
              filter === "active"
                ? "active"
                : filter === "succeeded"
                  ? "succeeded"
                  : filter === "failed"
                    ? "failed"
                    : "All",
            ),
            count: jobs.length.toLocaleString(locale),
          })}
        </p>
      ) : (
        <section className="empty-state">
          <span className="empty-state__icon">
            <ListTodo size={24} aria-hidden="true" />
          </span>
          <h2>{t("No submitted jobs yet")}</h2>
          <p>{t("Generate a prompt and its progress lands here.")}</p>
        </section>
      )}
    </div>
  );
}
