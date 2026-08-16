import {
  ArrowRight,
  CircleAlert,
  Clock3,
  FolderOutput,
  ImageIcon,
  ListTodo,
  RefreshCw,
  RotateCcw,
} from "lucide-react";
import { useCallback, useEffect, useMemo } from "react";

import { StateBadge } from "../components/StateBadge";
import { usePolling } from "../hooks/usePolling";
import { ApiError, api, errorMessage } from "../lib/api";
import {
  fileName,
  formatDate,
  formatSeed,
  sentenceCase,
} from "../lib/format";
import type { Job, JobCounts, JobsResponse } from "../types/api";

interface QueueViewProps {
  acceptedJobs: Job[];
  /** Bumped by the live event stream whenever a job changes state. */
  revision: number;
  live: boolean;
  onOpenGallery: () => void;
}

const LIVE_SAFETY_POLL_MS = 30_000;
const FALLBACK_POLL_MS = 4_000;

const EMPTY_COUNTS: JobCounts = {
  queued: 0,
  running: 0,
  succeeded: 0,
  failed: 0,
};

function countsFor(jobs: Job[]): JobCounts {
  return jobs.reduce<JobCounts>(
    (counts, job) => ({
      ...counts,
      [job.state]: counts[job.state] + 1,
    }),
    { ...EMPTY_COUNTS },
  );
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

function CountPill({
  state,
  count,
}: {
  state: keyof JobCounts;
  count: number;
}) {
  return (
    <div className={`count-pill count-pill--${state}`}>
      <span aria-hidden="true" />
      <strong>{count}</strong>
      <small>{sentenceCase(state)}</small>
    </div>
  );
}

function JobCard({
  job,
  onOpenGallery,
}: {
  job: Job;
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

  return (
    <article className={`job-card job-card--${job.state}`}>
      <div className="job-card__top">
        <div className="job-card__identity">
          <StateBadge state={job.state} />
          <code title={job.id}>{job.id.slice(0, 8)}</code>
          {job.attempts > 1 && (
            <span className="attempts">
              <RotateCcw size={12} aria-hidden="true" />
              {job.attempts} attempts
            </span>
          )}
        </div>
        <time dateTime={job.created_at} title={formatDate(job.created_at)}>
          {formatDate(job.created_at)}
        </time>
      </div>

      <p className="job-card__prompt">{job.request.prompt}</p>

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

      {(job.started_at || job.finished_at || subdir) && (
        <div className="job-card__timeline">
          {job.started_at && (
            <span>
              <Clock3 size={13} aria-hidden="true" />
              Started {formatDate(job.started_at)}
            </span>
          )}
          {job.finished_at && (
            <span>
              Finished {formatDate(job.finished_at)}
            </span>
          )}
          {subdir && (
            <span title={subdir}>
              <FolderOutput size={13} aria-hidden="true" />
              {subdir}
            </span>
          )}
        </div>
      )}

      {(job.state === "queued" || job.state === "running") && (
        <div
          className={`job-progress ${
            job.state === "running" ? "job-progress--running" : ""
          }`}
          role="status"
          aria-label={
            job.state === "running"
              ? "Generation in progress"
              : "Waiting in queue"
          }
        >
          <span />
        </div>
      )}

      {job.error && (
        <div className="job-card__error" role="alert">
          <CircleAlert size={16} aria-hidden="true" />
          <div>
            <strong>Generation failed</strong>
            <p>{job.error}</p>
          </div>
        </div>
      )}

      {job.result?.paths.length ? (
        <div className="job-card__outputs">
          <div>
            <ImageIcon size={16} aria-hidden="true" />
            <span>
              <strong>
                {job.result.paths.length}{" "}
                {job.result.paths.length === 1 ? "output" : "outputs"}
              </strong>
              <small title={job.result.paths.join("\n")}>
                {job.result.paths.map(fileName).join(", ")}
              </small>
            </span>
          </div>
          <button
            type="button"
            className="text-button"
            onClick={onOpenGallery}
          >
            Open gallery
            <ArrowRight size={15} aria-hidden="true" />
          </button>
        </div>
      ) : null}
    </article>
  );
}

export function QueueView({
  acceptedJobs,
  revision,
  live,
  onOpenGallery,
}: QueueViewProps) {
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
  const hasActive = jobs.some(
    (job) => job.state === "queued" || job.state === "running",
  );
  const counts = useMemo(
    () => polling.data?.counts ?? countsFor(jobs),
    [jobs, polling.data],
  );

  return (
    <div className="view queue-view">
      <header className="view-header">
        <div>
          <p className="eyebrow">Generation activity</p>
          <h1>Queue</h1>
        </div>
        <button
          type="button"
          className="button button--secondary"
          onClick={polling.refresh}
          disabled={polling.refreshing}
        >
          <RefreshCw
            size={16}
            className={polling.refreshing ? "spin" : undefined}
            aria-hidden="true"
          />
          Refresh
        </button>
      </header>

      <section className="queue-summary" aria-label="Job counts">
        {(Object.keys(counts) as Array<keyof JobCounts>).map((state) => (
          <CountPill key={state} state={state} count={counts[state]} />
        ))}
        <div className="queue-summary__signal" aria-live="polite">
          <span
            className={`connection-dot ${
              polling.error ? "is-degraded" : hasActive ? "is-ready" : ""
            }`}
            aria-hidden="true"
          />
          {polling.error
            ? "History connection interrupted"
            : hasActive
              ? "Watching active jobs"
              : "Queue is settled"}
        </div>
      </section>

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
        <div className="jobs-list" aria-label="Loading jobs">
          {Array.from({ length: 3 }, (_, index) => (
            <div className="job-card job-card--skeleton" key={index}>
              <div className="skeleton skeleton--line skeleton--short" />
              <div className="skeleton skeleton--line" />
              <div className="skeleton skeleton--block" />
            </div>
          ))}
        </div>
      ) : jobs.length > 0 ? (
        <section className="jobs-list" aria-label="Recent jobs">
          {jobs.map((job) => (
            <JobCard
              job={job}
              key={job.id}
              onOpenGallery={onOpenGallery}
            />
          ))}
        </section>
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
      ) : (
        <section className="empty-state panel">
          <span className="empty-state__icon">
            <ListTodo size={24} aria-hidden="true" />
          </span>
          <h2>The queue is quiet</h2>
          <p>Submit a prompt from Create and its progress will appear here.</p>
        </section>
      )}
    </div>
  );
}
