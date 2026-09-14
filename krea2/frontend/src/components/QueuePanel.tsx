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
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";

import { IdleLane, SourceLane } from "./SourceLane";
import { StateBadge } from "./StateBadge";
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
    (counts, job) => ({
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
  busy,
}: {
  job: Job;
  expanded: boolean;
  onToggle: (id: string) => void;
  onOpenGallery: (outputPath: string) => void;
  onCancel: ((job: Job) => void) | null;
  onRetry: ((job: Job) => void) | null;
  onReuse: ((job: Job) => void) | null;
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
  const seed = effective?.seed;
  const model = effective?.model;
  const pipeline = enhancement
    ? [
        enhancement.tiled_redraw.enabled ? t("Tiled redraw") : null,
        enhancement.seedvr2.enabled ? "SeedVR2" : null,
        enhancement.blend.enabled ? t("Blend") : null,
      ].filter(Boolean).join(" → ") || t("Base only")
    : null;
  const subdir = job.effective?.output.subdir ?? "";
  const outputs = job.result?.paths ?? [];
  const duration = runtime(job, locale);
  const StateIcon = STATE_ICONS[job.state] ?? Clock3;

  // The row leads with what came out of the job; the prompt is detail, so it
  // only appears once the row is expanded.
  const facts = [
    job.request.identity ? t("Identity Edit") : null,
    outputWidth && outputHeight ? `${outputWidth}×${outputHeight}` : null,
    pipeline,
    steps ? t("{count} steps", { count: steps }) : null,
    seed === undefined
      ? null
      : t("seed {seed}", { seed: formatSeed(seed) }),
    duration,
  ].filter(Boolean) as string[];

  const outputLabel = outputs.length
    ? outputs.length === 1
      ? fileName(outputs[0])
      : `${t("{count} images", { count: outputs.length })} · ${outputs.map(fileName).join(", ")}`
    : null;

  const sub =
    job.state === "failed" && job.error
      ? job.error
      : outputLabel ??
        (job.state === "running"
          ? t("Rendering…")
          : job.state === "queued"
            ? t("Waiting for a slot")
            : t("No output recorded"));

  return (
    <li className={`job-row job-row--${job.state}`}>
      <button
        type="button"
        className="job-row__summary"
        onClick={() => onToggle(job.id)}
        aria-expanded={expanded}
      >
        <span className="job-row__state">
          <StateIcon
            size={14}
            className={job.state === "running" ? "spin" : undefined}
            aria-hidden="true"
          />
          <span className="sr-only">
            {job.state === "succeeded"
              ? t("Succeeded")
              : job.state === "failed"
                ? t("Failed")
                : job.state === "running"
                  ? t("Generating")
                  : t("queued")}
          </span>
        </span>
        <span className="job-row__lead">
          <span className="job-row__facts-line">
            {facts.length > 0 ? (
              facts.map((fact, index) => (
                <span key={fact} className="job-row__fact">
                  {index > 0 && (
                    <i className="job-row__dot" aria-hidden="true" />
                  )}
                  {fact}
                </span>
              ))
            ) : (
              <span className="job-row__fact">{t("Details unavailable")}</span>
            )}
          </span>
          <span
            className={`job-row__sub ${
              job.state === "failed" ? "job-row__sub--error" : ""
            }`}
          >
            {outputLabel && job.state !== "failed" && (
              <ImageIcon size={12} aria-hidden="true" />
            )}
            {sub}
          </span>
        </span>
        <Tooltip label={formatDate(job.created_at, {}, locale)} placement="left">
          <time dateTime={job.created_at}>
            {formatRelativeTime(job.created_at, locale)}
          </time>
        </Tooltip>
        <ChevronDown size={15} className="job-row__chevron" aria-hidden="true" />
      </button>

      {expanded && (
        <div className="job-row__detail">
          <p className="job-row__label">{t("Prompt")}</p>
          <p className="job-row__full">{job.request.prompt}</p>

          <dl className="job-specs">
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
          </dl>

          <div className="job-row__facts">
            <StateBadge state={job.state} compact />
            <Tooltip label={job.id}>
              <span>
                <code>{job.id.slice(0, 8)}</code>
              </span>
            </Tooltip>
            <span>
              {t("Queued {date}", {
                date: formatDate(job.created_at, {}, locale),
              })}
            </span>
            {job.started_at && (
              <span>
                {t("Started {date}", {
                  date: formatDate(job.started_at, {}, locale),
                })}
              </span>
            )}
            {job.finished_at && (
              <span>
                {t("Finished {date}", {
                  date: formatDate(job.finished_at, {}, locale),
                })}
              </span>
            )}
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
                  {outputs.map(fileName).join(", ")}
                </span>
              </Tooltip>
              <button
                type="button"
                className="text-button"
                onClick={() => onOpenGallery(outputs[0])}
              >
                {t("Open image")}
                <ArrowRight size={14} aria-hidden="true" />
              </button>
            </div>
          )}

          {(onReuse || onRetry || onCancel) && (
            <div className="job-row__actions">
              {onReuse && (
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() => onReuse(job)}
                >
                  <Wand2 size={14} aria-hidden="true" />
                  {t("Reuse prompt")}
                </button>
              )}
              {onRetry && (
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() => onRetry(job)}
                  disabled={busy}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                  {t("Retry")}
                </button>
              )}
              {onCancel && (
                <button
                  type="button"
                  className="button button--danger-quiet button--small"
                  onClick={() => onCancel(job)}
                  disabled={busy}
                >
                  <X size={14} aria-hidden="true" />
                  {t("Cancel")}
                </button>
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
        setCancelled((current) =>
          current.includes(job.id) ? current : [...current, job.id],
        );
        onNotify?.({
          key: `job:${job.id}`,
          tone: "info",
          title: t("Job cancelled"),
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
    <div className="queue-panel">
      <div className="queue-panel__toolbar">
        <div className="segmented" role="group" aria-label={t("Filter jobs")}>
          {FILTERS.map((option) => (
            <button
              type="button"
              key={option.id}
              className={`segmented__option ${
                filter === option.id ? "is-active" : ""
              }`}
              onClick={() => setFilter(option.id)}
              aria-pressed={filter === option.id}
              ref={option.id === "all" ? queueFallbackFocusRef : undefined}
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
                onClick={() => {
                  restoreClearFocusRef.current = true;
                  setConfirmClear(false);
                }}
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

      <SourceLane status={status} />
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
              onCancel={job.state === "queued" ? handleCancel : null}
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
