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
import { useCallback, useEffect, useMemo, useState } from "react";

import { SourceLane } from "./SourceLane";
import { StateBadge } from "./StateBadge";
import { Tooltip } from "./Tooltip";
import { usePolling } from "../hooks/usePolling";
import type { NotificationInput } from "../hooks/useNotifications";
import { ApiError, api, errorMessage } from "../lib/api";
import {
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
  sentenceCase,
} from "../lib/format";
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

const FILTERS: Array<{ id: Filter; label: string }> = [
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

function mergeJobs(remote: Job[], accepted: Job[]): Job[] {
  const jobs = new Map<string, Job>();
  accepted.forEach((job) => jobs.set(job.id, job));
  remote.forEach((job) => jobs.set(job.id, job));
  return [...jobs.values()].sort(
    (left, right) =>
      new Date(right.created_at).getTime() -
      new Date(left.created_at).getTime(),
  );
}

async function recentAcceptedFallback(
  acceptedJobs: Job[],
  signal: AbortSignal,
): Promise<JobsResponse> {
  const results = await Promise.allSettled(
    acceptedJobs.map((job) => api.job(job.id, signal)),
  );
  const jobs = results.map((result, index) =>
    result.status === "fulfilled"
      ? result.value.job
      : acceptedJobs[index],
  ).filter((job): job is Job => Boolean(job));
  return {
    jobs,
    counts: countsFor(jobs),
    next_cursor: null,
  };
}

const STATE_ICONS = {
  queued: Clock3,
  running: LoaderCircle,
  succeeded: Check,
  failed: CircleAlert,
} as const;

function jobSummary(job: Job): string {
  const prompt = job.request.prompt.trim();
  if (!prompt) {
    return job.id.slice(0, 8);
  }
  return prompt.length > 72 ? `${prompt.slice(0, 71)}…` : prompt;
}

function runtime(job: Job): string | null {
  if (!job.started_at || !job.finished_at) {
    return null;
  }
  const seconds =
    (new Date(job.finished_at).getTime() -
      new Date(job.started_at).getTime()) /
    1_000;
  return seconds >= 0 ? formatDuration(seconds) : null;
}

function JobRow({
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
  onToggle: () => void;
  onOpenGallery: (outputPath: string) => void;
  onCancel: ((job: Job) => void) | null;
  onRetry: ((job: Job) => void) | null;
  onReuse: ((job: Job) => void) | null;
  busy: boolean;
}) {
  const effective = job.effective?.params;
  const requested = job.request.params;
  const width = effective?.width ?? requested?.width;
  const height = effective?.height ?? requested?.height;
  const steps = effective?.steps ?? requested?.steps;
  const seed = effective?.seed ?? requested?.seed;
  const model = effective?.model ?? requested?.model;
  const subdir =
    job.effective?.output.subdir ?? job.request.output?.subdir ?? "";
  const outputs = job.result?.paths ?? [];
  const duration = runtime(job);
  const StateIcon = STATE_ICONS[job.state] ?? Clock3;

  // The row leads with what came out of the job; the prompt is detail, so it
  // only appears once the row is expanded.
  const facts = [
    width && height ? `${width}×${height}` : null,
    steps ? `${steps} steps` : null,
    seed === undefined ? null : `seed ${formatSeed(seed)}`,
    duration,
  ].filter(Boolean) as string[];

  const outputLabel = outputs.length
    ? outputs.length === 1
      ? fileName(outputs[0])
      : `${outputs.length} images · ${outputs.map(fileName).join(", ")}`
    : null;

  const sub =
    job.state === "failed" && job.error
      ? job.error
      : outputLabel ??
        (job.state === "running"
          ? "Rendering…"
          : job.state === "queued"
            ? "Waiting for a slot"
            : "No output recorded");

  return (
    <li className={`job-row job-row--${job.state}`}>
      <button
        type="button"
        className="job-row__summary"
        onClick={onToggle}
        aria-expanded={expanded}
      >
        <span className="job-row__state">
          <StateIcon
            size={14}
            className={job.state === "running" ? "spin" : undefined}
            aria-hidden="true"
          />
          <span className="sr-only">{sentenceCase(job.state)}</span>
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
              <span className="job-row__fact">Inherited settings</span>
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
        <Tooltip label={formatDate(job.created_at)} placement="left">
          <time dateTime={job.created_at}>
            {formatRelativeTime(job.created_at)}
          </time>
        </Tooltip>
        <ChevronDown size={15} className="job-row__chevron" aria-hidden="true" />
      </button>

      {expanded && (
        <div className="job-row__detail">
          <p className="job-row__label">Prompt</p>
          <p className="job-row__full">{job.request.prompt}</p>

          <dl className="job-specs">
            <div>
              <dt>Size</dt>
              <dd>{width && height ? `${width} × ${height}` : "Inherited"}</dd>
            </div>
            <div>
              <dt>Steps</dt>
              <dd>{steps ?? "Inherited"}</dd>
            </div>
            <div>
              <dt>Seed</dt>
              <dd>{seed === undefined ? "Inherited" : formatSeed(seed)}</dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd>
                {model ? (
                  <Tooltip label={model}>
                    <span>{fileName(model)}</span>
                  </Tooltip>
                ) : (
                  "Inherited"
                )}
              </dd>
            </div>
          </dl>

          <div className="job-row__facts">
            <StateBadge state={job.state} compact />
            <Tooltip label={job.id}>
              <span>
                <code>{job.id.slice(0, 8)}</code>
              </span>
            </Tooltip>
            <span>Queued {formatDate(job.created_at)}</span>
            {job.started_at && <span>Started {formatDate(job.started_at)}</span>}
            {job.finished_at && (
              <span>Finished {formatDate(job.finished_at)}</span>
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
                {job.attempts} attempts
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
                Open image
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
                  Reuse prompt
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
                  Retry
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
                  Cancel
                </button>
              )}
            </div>
          )}
        </div>
      )}
    </li>
  );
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
  onOpenGallery,
  onRemix,
  onNotify,
  onAccepted,
}: QueuePanelProps) {
  const [filter, setFilter] = useState<Filter>("all");
  const [expanded, setExpanded] = useState<string | null>(null);
  const [busyJob, setBusyJob] = useState<string | null>(null);
  const [clearing, setClearing] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [cancelled, setCancelled] = useState<string[]>([]);

  const load = useCallback(
    async (signal: AbortSignal) => {
      try {
        return await api.jobs(50, null, signal);
      } catch (error) {
        if (
          error instanceof ApiError &&
          error.status === 404 &&
          acceptedJobs.length > 0
        ) {
          return recentAcceptedFallback(acceptedJobs, signal);
        }
        throw error;
      }
    },
    [acceptedJobs],
  );
  const polling = usePolling({
    load,
    intervalMs: live ? LIVE_SAFETY_POLL_MS : FALLBACK_POLL_MS,
  });
  const { refresh } = polling;

  useEffect(() => {
    if (revision > 0) {
      refresh();
    }
  }, [refresh, revision]);

  const jobs = useMemo(() => {
    const dropped = new Set(cancelled);
    return mergeJobs(polling.data?.jobs ?? [], acceptedJobs).filter(
      (job) => !dropped.has(job.id),
    );
  }, [acceptedJobs, cancelled, polling.data]);
  const counts = useMemo(
    () => polling.data?.counts ?? countsFor(jobs),
    [jobs, polling.data],
  );
  const visible = useMemo(
    () => jobs.filter((job) => matches(job, filter)),
    [filter, jobs],
  );

  useEffect(() => {
    if (counts.queued === 0) {
      setConfirmClear(false);
    }
  }, [counts.queued]);

  const handleCancel = useCallback(
    async (job: Job) => {
      setBusyJob(job.id);
      try {
        await api.cancelJob(job.id);
        setCancelled((current) =>
          current.includes(job.id) ? current : [...current, job.id],
        );
        onNotify?.({
          key: `job:${job.id}`,
          tone: "info",
          title: "Job cancelled",
          description: jobSummary(job),
        });
      } catch (error) {
        onNotify?.({
          tone: "error",
          title: "Could not cancel the job",
          description: errorMessage(error),
        });
      } finally {
        setBusyJob(null);
        refresh();
      }
    },
    [onNotify, refresh],
  );

  const handleRetry = useCallback(
    async (job: Job) => {
      const submission = jobResubmission(job);
      if (!submission) {
        onNotify?.({
          tone: "error",
          title: "Could not retry the job",
          description: "This job's request can no longer be resubmitted.",
        });
        return;
      }
      setBusyJob(job.id);
      try {
        const response = await api.submitJob(submission);
        onAccepted?.(response.job);
        onNotify?.({
          tone: "success",
          title: "Job resubmitted",
          description: jobSummary(job),
        });
      } catch (error) {
        onNotify?.({
          tone: "error",
          title: "Could not retry the job",
          description: errorMessage(error),
        });
      } finally {
        setBusyJob(null);
        refresh();
      }
    },
    [onAccepted, onNotify, refresh],
  );

  const handleReuse = useCallback(
    (job: Job) => {
      const remix = generationRemixFromJob(job);
      if (!remix) {
        onNotify?.({
          tone: "error",
          title: "Could not reuse the prompt",
          description: "This job has no prompt the composer can load.",
        });
        return;
      }
      onRemix?.(remix);
    },
    [onNotify, onRemix],
  );

  const handleClearQueued = useCallback(async () => {
    setClearing(true);
    try {
      const response = await api.clearQueuedJobs();
      setConfirmClear(false);
      onNotify?.({
        tone: response.cleared > 0 ? "success" : "info",
        title:
          response.cleared > 0
            ? `Cleared ${response.cleared.toLocaleString()} queued ${
                response.cleared === 1 ? "job" : "jobs"
              }`
            : "The queue was already empty",
        description: "Work already running was left to finish.",
      });
    } catch (error) {
      onNotify?.({
        tone: "error",
        title: "Could not clear the queue",
        description: errorMessage(error),
      });
    } finally {
      setClearing(false);
      refresh();
    }
  }, [onNotify, refresh]);

  return (
    <div className="queue-panel">
      <div className="queue-panel__toolbar">
        <div className="segmented" role="group" aria-label="Filter jobs">
          {FILTERS.map((option) => (
            <button
              type="button"
              key={option.id}
              className={`segmented__option ${
                filter === option.id ? "is-active" : ""
              }`}
              onClick={() => setFilter(option.id)}
              aria-pressed={filter === option.id}
            >
              {option.label}
              <small>{filterTotal(counts, option.id).toLocaleString()}</small>
            </button>
          ))}
        </div>
        <Tooltip label="Refresh queue" placement="left">
          <button
            type="button"
            className="icon-button icon-button--quiet"
            onClick={polling.refresh}
            disabled={polling.refreshing}
            aria-label="Refresh queue"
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
              <span className="queue-panel__backlog-text">
                Drop {counts.queued.toLocaleString()} queued{" "}
                {counts.queued === 1 ? "job" : "jobs"}? Running work finishes.
              </span>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() => setConfirmClear(false)}
                disabled={clearing}
              >
                Keep
              </button>
              <button
                type="button"
                className="button button--danger button--small"
                onClick={handleClearQueued}
                disabled={clearing}
              >
                {clearing ? (
                  <LoaderCircle size={14} className="spin" aria-hidden="true" />
                ) : (
                  <Trash2 size={14} aria-hidden="true" />
                )}
                Clear queue
              </button>
            </>
          ) : (
            <>
              <span className="queue-panel__backlog-text">
                {counts.queued.toLocaleString()}{" "}
                {counts.queued === 1 ? "job is" : "jobs are"} waiting to render.
              </span>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() => setConfirmClear(true)}
              >
                <Trash2 size={14} aria-hidden="true" />
                Clear queue
              </button>
            </>
          )}
        </div>
      )}

      <SourceLane status={status} />

      {Boolean(polling.error) && jobs.length > 0 && (
        <div className="notice notice--warning">
          <CircleAlert size={17} aria-hidden="true" />
          <span>
            Showing the latest available job data. {errorMessage(polling.error)}
          </span>
          <button type="button" className="text-button" onClick={polling.refresh}>
            Retry
          </button>
        </div>
      )}

      {polling.loading && jobs.length === 0 ? (
        <ul className="job-rows" aria-label="Loading jobs">
          {Array.from({ length: 4 }, (_, index) => (
            <li className="job-row job-row--skeleton" key={index}>
              <div className="skeleton skeleton--line" />
            </li>
          ))}
        </ul>
      ) : visible.length > 0 ? (
        <ul className="job-rows" aria-label="Submitted jobs">
          {visible.map((job) => (
            <JobRow
              job={job}
              key={job.id}
              expanded={expanded === job.id}
              onToggle={() =>
                setExpanded((current) => (current === job.id ? null : job.id))
              }
              onOpenGallery={onOpenGallery}
              onCancel={job.state === "queued" ? handleCancel : null}
              onRetry={job.state === "failed" ? handleRetry : null}
              onReuse={onRemix ? handleReuse : null}
              busy={busyJob === job.id}
            />
          ))}
        </ul>
      ) : polling.error ? (
        <section className="empty-state">
          <span className="empty-state__icon">
            <CircleAlert size={24} aria-hidden="true" />
          </span>
          <h2>Job history is unavailable</h2>
          <p>{errorMessage(polling.error)}</p>
          <button
            type="button"
            className="button button--secondary"
            onClick={polling.refresh}
          >
            <RefreshCw size={16} aria-hidden="true" />
            Try again
          </button>
        </section>
      ) : jobs.length > 0 ? (
        <p className="job-rows__empty">
          No {filter === "active" ? "active" : filter} jobs among the latest{" "}
          {jobs.length}.
        </p>
      ) : (
        <section className="empty-state">
          <span className="empty-state__icon">
            <ListTodo size={24} aria-hidden="true" />
          </span>
          <h2>No submitted jobs yet</h2>
          <p>Generate a prompt and its progress lands here.</p>
        </section>
      )}
    </div>
  );
}
