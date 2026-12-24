import type { Job } from "../types/api";

export const RECENT_JOBS_LIMIT = 100;

/** Whether a job (or a run item or promotion tracking one) is still queued or running. */
export function isActiveState(state: string): boolean {
  return state === "queued" || state === "running";
}

const STATE_ORDER = { queued: 0, running: 1, succeeded: 2, failed: 2, cancelled: 3 };

/** A response started before an SSE event must not roll a job backwards. */
export function latestJob(previous: Job, next: Job): Job {
  if (previous.attempts !== next.attempts) {
    return previous.attempts > next.attempts ? previous : next;
  }
  return STATE_ORDER[previous.state] > STATE_ORDER[next.state] ? previous : next;
}

export function mergeRecentJobs(remote: Job[], recent: Job[]): Job[] {
  const jobs = new Map(remote.map((job) => [job.id, job]));
  for (const job of recent) {
    const previous = jobs.get(job.id);
    jobs.set(job.id, previous ? latestJob(job, previous) : job);
  }
  return [...jobs.values()].sort((left, right) =>
    Date.parse(right.created_at) - Date.parse(left.created_at)).slice(0, RECENT_JOBS_LIMIT);
}

export function rememberJob(current: Job[], job: Job): Job[] {
  return mergeRecentJobs([job], current);
}

export function reconcileRecentJobs(current: Job[], remote: Job[]): Job[] {
  const confirmed = new Map(remote.map((job) => [job.id, job]));
  const next = current.filter((job) => {
    const latest = confirmed.get(job.id);
    return !latest || latestJob(job, latest) !== latest;
  });
  return next.length === current.length ? current : next;
}
