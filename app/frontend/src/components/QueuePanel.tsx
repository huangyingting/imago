import {
  CircleAlert,
  ListTodo,
  LoaderCircle,
  RefreshCw,
  Trash2,
} from "lucide-react";
import {
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";

import { JobRow } from "./QueueJobRow";
import { SegmentedControl } from "./SegmentedControl";
import { IdleLane, SourceLane } from "./SourceLane";
import { Tooltip } from "./Tooltip";
import { EmptyState, Notice } from "./ui";
import { usePolling } from "../hooks/usePolling";
import type { NotificationInput } from "../hooks/useNotifications";
import { type MessageKey, useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import { isActiveState, mergeRecentJobs } from "../lib/jobs";
import {
  generationRemixFromJob,
  jobResubmission,
  type GenerationRemix,
} from "../lib/generation";
import { getActiveQueryClient } from "../lib/queryClient";
import { queryKeys } from "../lib/queryKeys";
import type {
  Job,
  JobCounts,
  JobsResponse,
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

/** Each filter's tab label, and how an empty result names it. */
const FILTERS: Array<{ id: Filter; label: MessageKey; noun: MessageKey }> = [
  { id: "all", label: "All", noun: "All" },
  { id: "active", label: "Active", noun: "active" },
  { id: "succeeded", label: "Done", noun: "succeeded" },
  { id: "failed", label: "Failed", noun: "failed" },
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
    return isActiveState(job.state);
  }
  return job.state === filter;
}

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
  const filterGroupRef = useRef<HTMLDivElement>(null);
  const restoreClearFocusRef = useRef(false);
  const focusQueueAfterClearRef = useRef(false);
  const lastRevision = useRef(revision);
  const liveCountsRef = useRef(liveCounts);
  liveCountsRef.current = liveCounts;

  const initialJobs = useMemo(() => {
    const cached = getActiveQueryClient().getQueryData<JobsResponse>(
      queryKeys.jobs.list(50, null),
    );
    return cached ? { ...cached, observedCounts: liveCountsRef.current } : undefined;
  }, []);

  const load = useCallback(
    async (signal: AbortSignal) => {
      const observedCounts = liveCountsRef.current;
      const response = await api.jobs(50, null, signal);
      getActiveQueryClient().setQueryData(queryKeys.jobs.list(50, null), response);
      return { ...response, observedCounts };
    },
    [],
  );
  const polling = usePolling({
    load,
    intervalMs: live ? LIVE_SAFETY_POLL_MS : FALLBACK_POLL_MS,
    initialData: initialJobs,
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
      filterGroupRef.current
        ?.querySelector<HTMLButtonElement>('[tabindex="0"]')
        ?.focus({ preventScroll: true });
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

  /** Run ``action`` for ``job`` with the row busy, reporting a failure as
   * ``failureTitle``, then refresh the list. */
  const runJobAction = useCallback(
    async (job: Job, action: () => Promise<void>, failureTitle: MessageKey) => {
      setJobBusy(job.id, true);
      try {
        await action();
      } catch (error) {
        onNotify?.({
          tone: "error",
          title: t(failureTitle),
          description: errorMessage(error, locale),
        });
      } finally {
        setJobBusy(job.id, false);
        refresh();
      }
    },
    [locale, onNotify, refresh, setJobBusy, t],
  );

  const handleCancel = useCallback(
    (job: Job) => runJobAction(job, async () => {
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
    }, "Could not cancel the job"),
    [onNotify, runJobAction, t],
  );

  const handleRetry = useCallback(
    (job: Job) => {
      const submission = jobResubmission(job);
      if (!submission) {
        onNotify?.({
          tone: "error",
          title: t("Job can no longer be retried"),
        });
        return;
      }
      return runJobAction(job, async () => {
        const response = await api.submitJob(submission);
        onAccepted?.(response.job);
        onNotify?.({ tone: "success", title: t("Job resubmitted") });
      }, "Could not retry the job");
    },
    [onAccepted, onNotify, runJobAction, t],
  );

  const handlePromote = useCallback(
    (job: Job) => runJobAction(job, async () => {
      const response = await api.promoteJob(job.id);
      onAccepted?.(response.job);
      onNotify?.({ tone: "success", title: t("Final queued") });
    }, "Could not promote draft"),
    [onAccepted, onNotify, runJobAction, t],
  );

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
      <div className="queue-panel__controls flex items-center gap-2 min-w-0 sticky -top-2.5 z-2 pt-1 px-0 pb-2 -mt-1 bg-[linear-gradient(180deg,var(--panel-surface)_78%,transparent)]">
        <SegmentedControl
          options={FILTERS.map((option) => ({
            id: option.id,
            label: (
              <>
                {t(option.label)}
                <small>
                  {filterTotal(counts, option.id).toLocaleString(locale)}
                </small>
              </>
            ),
          }))}
          value={filter}
          onChange={setFilter}
          ariaLabel={t("Filter jobs")}
          groupRef={filterGroupRef}
        />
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
        <div className="queue-panel__backlog flex items-center gap-2 flex-wrap min-w-0 py-2 px-2.5 bg-[color-mix(in_srgb,var(--surface-2)_70%,transparent)] border border-line rounded-sm">
          {confirmClear ? (
            <>
              <span
                className="queue-panel__backlog-text flex-1 min-w-0 text-sm text-ink-soft"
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
              <span className="queue-panel__backlog-text flex-1 min-w-0 text-sm text-ink-soft">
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
        <Notice
          tone="warning"
          icon={<CircleAlert size={17} aria-hidden="true" />}
          action={
            <button type="button" className="text-button" onClick={polling.refresh}>
              {t("Retry")}
            </button>
          }
        >
          <span>
            {t("Showing the latest available job data. {error}", {
              error: errorMessage(polling.error, locale),
            })}
          </span>
        </Notice>
      )}

      {polling.loading && jobs.length === 0 ? (
        <ul className="job-rows" aria-label={t("Loading jobs")}>
          {Array.from({ length: 4 }, (_, index) => (
            <li className="job-row py-[13px] px-3 before:hidden" key={index}>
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
        <EmptyState
          icon={<CircleAlert size={24} />}
          title={t("Job history is unavailable")}
          description={errorMessage(polling.error, locale)}
          action={
            <button
              type="button"
              className="button button--secondary"
              onClick={polling.refresh}
            >
              <RefreshCw size={16} aria-hidden="true" />
              {t("Try again")}
            </button>
          }
        />
      ) : jobs.length > 0 ? (
        <EmptyState
          as="div"
          inline
          description={t("No {filter} jobs among the latest {count}.", {
            filter: t(FILTERS.find((option) => option.id === filter)?.noun ?? "All"),
            count: jobs.length.toLocaleString(locale),
          })}
        />
      ) : (
        <EmptyState
          icon={<ListTodo size={24} />}
          title={t("No submitted jobs yet")}
          description={t("Generate a prompt and its progress lands here.")}
        />
      )}
    </div>
  );
}
