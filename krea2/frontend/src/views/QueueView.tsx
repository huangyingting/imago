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
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { SourceLane } from "../components/SourceLane";
import { StateBadge } from "../components/StateBadge";
import { usePolling } from "../hooks/usePolling";
import { ApiError, api, errorMessage } from "../lib/api";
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

interface QueueViewProps {
  acceptedJobs: Job[];
  /** Bumped by the live event stream whenever a job changes state. */
  revision: number;
  live: boolean;
  status: ServiceStatus | null;
  onOpenGallery: () => void;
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
}: {
  job: Job;
  expanded: boolean;
  onToggle: () => void;
  onOpenGallery: () => void;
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

  const summary =
    job.state === "failed" && job.error
      ? job.error
      : [
          width && height ? `${width}×${height}` : null,
          steps ? `${steps} steps` : null,
          outputs.length
            ? `${outputs.length} ${outputs.length === 1 ? "image" : "images"}`
            : null,
          duration,
        ]
          .filter(Boolean)
          .join(" · ");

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
        <span className="job-row__prompt">{job.request.prompt}</span>
        <span
          className={`job-row__meta ${
            job.state === "failed" ? "job-row__meta--error" : ""
          }`}
        >
          {summary}
        </span>
        <time dateTime={job.created_at} title={formatDate(job.created_at)}>
          {formatRelativeTime(job.created_at)}
        </time>
        <ChevronDown size={15} className="job-row__chevron" aria-hidden="true" />
      </button>

      {expanded && (
        <div className="job-row__detail">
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
              <dd title={seed === undefined ? undefined : formatSeed(seed)}>
                {seed === undefined ? "Inherited" : formatSeed(seed)}
              </dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd title={model}>{model ? fileName(model) : "Inherited"}</dd>
            </div>
          </dl>

          <div className="job-row__facts">
            <StateBadge state={job.state} compact />
            <span title={job.id}>
              <code>{job.id.slice(0, 8)}</code>
            </span>
            <span>Queued {formatDate(job.created_at)}</span>
            {job.started_at && <span>Started {formatDate(job.started_at)}</span>}
            {job.finished_at && (
              <span>Finished {formatDate(job.finished_at)}</span>
            )}
            {subdir && (
              <span title={subdir}>
                <FolderOutput size={12} aria-hidden="true" />
                {subdir}
              </span>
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
              <span title={outputs.join("\n")}>
                <ImageIcon size={14} aria-hidden="true" />
                {outputs.map(fileName).join(", ")}
              </span>
              <button
                type="button"
                className="text-button"
                onClick={onOpenGallery}
              >
                Open gallery
                <ArrowRight size={14} aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      )}
    </li>
  );
}

export function QueueView({
  acceptedJobs,
  revision,
  live,
  status,
  onOpenGallery,
}: QueueViewProps) {
  const [filter, setFilter] = useState<Filter>("all");
  const [expanded, setExpanded] = useState<string | null>(null);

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

  const jobs = useMemo(
    () => mergeJobs(polling.data?.jobs ?? [], acceptedJobs),
    [acceptedJobs, polling.data],
  );
  const counts = useMemo(
    () => polling.data?.counts ?? countsFor(jobs),
    [jobs, polling.data],
  );
  const visible = useMemo(
    () => jobs.filter((job) => matches(job, filter)),
    [filter, jobs],
  );

  return (
    <div className="view queue-view">
      <header className="view-header queue-header">
        <div>
          <p className="eyebrow">Generation activity</p>
          <h1>Queue</h1>
        </div>
        <div className="queue-header__actions">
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
          <button
            type="button"
            className="icon-button"
            onClick={polling.refresh}
            disabled={polling.refreshing}
            aria-label="Refresh queue"
            title="Refresh queue"
          >
            <RefreshCw
              size={17}
              className={polling.refreshing ? "spin" : undefined}
              aria-hidden="true"
            />
          </button>
        </div>
      </header>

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
            />
          ))}
        </ul>
      ) : polling.error ? (
        <section className="empty-state panel">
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
        <section className="empty-state panel">
          <span className="empty-state__icon">
            <ListTodo size={24} aria-hidden="true" />
          </span>
          <h2>No submitted jobs yet</h2>
          <p>Submit a prompt from Create and its progress will appear here.</p>
        </section>
      )}
    </div>
  );
}
