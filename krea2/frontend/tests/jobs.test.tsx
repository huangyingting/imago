import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { QueuePanel } from "../src/components/QueuePanel";
import { ApiError, api } from "../src/lib/api";
import { mergeRecentJobs, RECENT_JOBS_LIMIT, reconcileRecentJobs, rememberJob } from "../src/lib/jobs";
import type { Job, JobCounts, JobsResponse } from "../src/types/api";
import { render } from "./harness";

const counts: JobCounts = { queued: 1, running: 0, succeeded: 0, failed: 0 };
function job(index = 0, state: Job["state"] = "queued"): Job {
  return {
    id: `job-${index}`, state, request: { prompt: `Prompt ${index}` }, attempts: 1,
    created_at: new Date(Date.UTC(2026, 0, 1) + index * 1000).toISOString(),
    started_at: null, finished_at: null, result: null, error: null, url: `/v1/jobs/job-${index}`,
  };
}
afterEach(() => vi.restoreAllMocks());

describe("bounded recent jobs", () => {
  it("caps submitted/SSE history and reconciles only confirmed states", () => {
    let recent: Job[] = [];
    for (let index = 0; index < 300; index++) recent = rememberJob(recent, job(index));
    expect(recent).toHaveLength(RECENT_JOBS_LIMIT);
    expect(recent[0].id).toBe("job-299");
    expect(recent.at(-1)?.id).toBe("job-200");
    recent = rememberJob(recent, job(299, "succeeded"));
    expect(reconcileRecentJobs(recent, [job(299, "queued")])).toBe(recent);
    const confirmed = reconcileRecentJobs(recent, [job(299, "succeeded")]);
    expect(confirmed).toHaveLength(RECENT_JOBS_LIMIT - 1);
    expect(confirmed.some((entry) => entry.id === "job-299")).toBe(false);
  });

  it("does not let stale polling data roll live jobs backwards", () => {
    expect(mergeRecentJobs([job(0)], [job(0, "running")])[0].state).toBe("running");
    expect(mergeRecentJobs([job(0, "succeeded")], [job(0, "running")])[0].state).toBe("succeeded");
    expect(mergeRecentJobs([{ ...job(0), attempts: 2 }], [job(0, "failed")])[0].attempts).toBe(2);
  });
});

describe("queue live updates", () => {
  it("applies current jobs/counts directly without refetching for each transition", async () => {
    const load = vi.spyOn(api, "jobs").mockResolvedValue({ jobs: [job()], counts, next_cursor: null });
    let update!: (jobs: Job[]) => void;
    let recover!: () => void;
    function Probe() {
      const [recent, setRecent] = useState<Job[]>([]);
      const [revision, setRevision] = useState(0);
      update = setRecent;
      recover = () => setRevision((current) => current + 1);
      return <QueuePanel acceptedJobs={recent} revision={revision} live status={null}
        liveCounts={recent.length ? { ...counts, queued: 0, succeeded: 1 } : counts}
        onOpenGallery={() => {}} />;
    }
    const harness = render(<Probe />);
    await harness.act(async () => { await Promise.resolve(); });
    for (let index = 0; index < 20; index++) {
      await harness.act(async () => update([job(0, index === 19 ? "succeeded" : "running")]));
    }
    expect(harness.container.querySelector(".job-row--succeeded")).not.toBeNull();
    expect(load).toHaveBeenCalledTimes(1);
    await harness.act(async () => recover());
    expect(load).toHaveBeenCalledTimes(2);
    harness.unmount();
  });

  it("keeps SSE state/counts that arrived while a snapshot request was pending", async () => {
    let resolve!: (response: JobsResponse) => void;
    const load = vi.spyOn(api, "jobs").mockReturnValue(new Promise((yes) => { resolve = yes; }));
    let update!: (jobs: Job[]) => void;
    const completedCounts = { queued: 0, running: 0, succeeded: 1, failed: 0 };
    function Probe() {
      const [recent, setRecent] = useState<Job[]>([]);
      update = setRecent;
      return <QueuePanel acceptedJobs={recent} revision={0} live status={null}
        liveCounts={recent.length ? completedCounts : counts} onOpenGallery={() => {}} />;
    }
    const harness = render(<Probe />);
    await harness.act(async () => update([job(0, "succeeded")]));
    await harness.act(async () => resolve({ jobs: [job()], counts, next_cursor: null }));
    expect(harness.container.querySelector(".job-row--succeeded")).not.toBeNull();
    expect(harness.container.querySelector(".queue-panel__backlog")).toBeNull();
    expect(load).toHaveBeenCalledTimes(1);
    harness.unmount();
  });

  it("reports a failed current-contract endpoint without legacy per-job fanout", async () => {
    vi.spyOn(api, "jobs").mockRejectedValue(new ApiError("Missing", { status: 404, code: "not_found" }));
    const single = vi.spyOn(api, "job");
    const harness = render(<QueuePanel acceptedJobs={[job()]} revision={0} live status={null}
      onOpenGallery={() => {}} />);
    await harness.act(async () => { await Promise.resolve(); });
    expect(single).not.toHaveBeenCalled();
    expect(harness.container.textContent).toContain("Showing the latest available job data");
    harness.unmount();
  });
});
