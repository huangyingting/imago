import { renderToString } from "react-dom/server";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { IdleLane, SourceLane } from "../../src/features/queue/SourceLane";
import { QueuePanel } from "../../src/features/queue/QueuePanel";
import { api } from "../../src/lib/api";
import type { Job, ServiceStatus } from "../../src/types/api";
import { COMPOSER_LIMITS, KREA2_MODEL, backendFor } from "../backendFixtures";
import { render } from "../harness";

function status(overrides: Partial<ServiceStatus> = {}): ServiceStatus {
  return {
    instance_id: "test",
    mode: "source",
    state: "running",
    ready: true,
    uptime_seconds: 640,
    stage: "[2/6] sampling 8 steps @ 2048x2048",
    current: {
      source: "file",
      file: "/data/imago/prompts/styles/muse/0005.txt",
      line: 549,
      prompt: "a neon kingfisher over a rain-slick street",
    },
    queue: { total: 28_548, completed: 9_548, pending: 19_000 },
    last_error: null,
    last_outputs: [],
    ...overrides,
  };
}

function job(overrides: Partial<Job> = {}): Job {
  return {
    id: "0123456789abcdef",
    state: "succeeded",
    request: { prompt: "a quiet street at dawn", params: { steps: 12 } },
    effective: {
      params: {
        seed: 1,
        width: 2048,
        height: 2048,
        steps: 12,
        model: "base.safetensors",
        negative_prompt: "",
        final_cleanup: false,
        final_cleanup_strength: 0.4,
        restoration_mode: "off",
        restoration_strength: 1,
        negative_guidance_strength: 0,
        negative_guidance_steps: 0,
        cfg: 1,
        sampler: "euler",
        scheduler: "simple",
        tonal_balance: false,
        visual_relay_mode: "off",
        loras: [],
      },
      output: {
        subdir: "api",
        format: "png",
        width: 4096,
        height: 4096,
      },
    },
    program: {
      version: 1,
      fingerprint: "fingerprint",
      backend: "base",
      bundle: "base",
      stages: ["conditioning", "sampling", "decode", "delivery"],
    },
    attempts: 1,
    created_at: "2026-01-01T00:00:00Z",
    started_at: "2026-01-01T00:00:01Z",
    finished_at: "2026-01-01T00:00:31Z",
    result: { paths: ["/data/out/a.png"] },
    error: null,
    url: "/v1/jobs/0123456789abcdef",
    ...overrides,
  };
}

describe("SourceLane", () => {
  it("surfaces source queue progress that the job list cannot show", () => {
    const html = renderToString(<SourceLane status={status()} />);

    expect(html).toContain('aria-label="Source renders"');
    expect(html).toContain("9,548");
    expect(html).toContain("19,000");
    expect(html).toContain("33%");
    expect(html).toContain("0005.txt:549");
    expect(html).toContain('value="9548"');
    expect(html).toContain('max="28548"');
  });

  it("reports an unbounded theme run without a meter", () => {
    const html = renderToString(
      <SourceLane
        status={status({
          mode: "theme",
          queue: { completed: 12, target: null } as ServiceStatus["queue"],
          current: { source: "theme", theme: "night market", index: 12 },
        })}
      />,
    );

    expect(html).toContain('aria-label="Theme renders"');
    expect(html).toContain("Unbounded");
    expect(html).toContain("night market #12");
    expect(html).not.toContain("<progress");
  });

  it("says the lane is pre-empted while a submitted job renders", () => {
    const html = renderToString(
      <SourceLane
        status={status({
          current: { source: "submitted", job_id: "abc", prompt: "hi" },
        })}
      />,
    );

    expect(html).toContain("Paused for a submitted job");
  });

  it("shows that pending source work waits for the active idle render", () => {
    const html = renderToString(
      <SourceLane
        status={status({
          current: { source: "idle", job_id: "abc", prompt: "background" },
        })}
      />,
    );

    expect(html).toContain("Waiting for the current idle image");
    expect(html).not.toContain("background");
  });

  it("renders nothing when the service reports no lane", () => {
    expect(renderToString(<SourceLane status={status({ queue: null })} />)).toBe(
      "",
    );
    expect(renderToString(<SourceLane status={null} />)).toBe("");
  });

  describe("IdleLane", () => {
    it("reports dedicated idle queue activity separately", () => {
      const html = renderToString(
        <IdleLane
          status={status({
            current: { source: "idle", job_id: "abc", prompt: "wild portrait" },
            idle_queue: {
              queued: 0,
              running: 1,
              succeeded: 12,
              failed: 1,
            },
          })}
        />,
      );

      expect(html).toContain('aria-label="Automatic renders"');
      expect(html).toContain("Generating idle image");
      expect(html).toContain("wild portrait");
      expect(html).toContain("12");
    });
  });
});

describe("QueuePanel", () => {
  // The stage names the Studio loaded with the service's defaults.
  beforeEach(() => {
    vi.spyOn(api, "cachedDefaults").mockReturnValue({ options: { limits: COMPOSER_LIMITS } } as never);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("restores toolbar focus when a confirmed queue drains naturally", async () => {
    function DrainingQueue() {
      const [queued, setQueued] = useState(1);
      return (
        <>
          <button type="button" onClick={() => setQueued(0)}>Drain</button>
          <QueuePanel
            acceptedJobs={[]}
            revision={0}
            live
            liveCounts={{ queued, running: 0, succeeded: 0, failed: 0 }}
            status={status()}
            onOpenGallery={() => {}}
          />
        </>
      );
    }
    vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 1, running: 0, succeeded: 0, failed: 0 },
      next_cursor: null,
    });
    const harness = render(<DrainingQueue />);
    await harness.act(async () => {
      await Promise.resolve();
      harness.container.querySelector<HTMLButtonElement>(
        ".queue-panel__backlog .button",
      )?.click();
    });
    expect(document.activeElement?.textContent?.trim()).toBe("Keep");

    await harness.act(async () => {
      [...harness.container.querySelectorAll<HTMLButtonElement>("button")]
        .find((candidate) => candidate.textContent === "Drain")
        ?.click();
    });
    expect(document.activeElement?.textContent).toContain("All");
    harness.unmount();
  });

  it("offers promotion only for a completed draft", async () => {
    const load = vi.spyOn(api, "jobs").mockResolvedValue({jobs:[], counts:{queued:0,running:0,succeeded:1,failed:0}, next_cursor:null});
    const promote = vi.spyOn(api, "promoteJob").mockResolvedValue({job:job({id:"final"})});
    const harness = render(<QueuePanel acceptedJobs={[job({draft:true})]} revision={0} live status={status()} onOpenGallery={() => {}} />);
    await harness.act(async () => { harness.container.querySelector<HTMLButtonElement>(".job-row__summary")?.click(); });
    const button = [...harness.container.querySelectorAll<HTMLButtonElement>("button")].find((item) => item.textContent === "Make final");
    expect(button).toBeDefined();
    await harness.act(async () => { button?.click(); });
    expect(promote).toHaveBeenCalledWith(job().id);
    harness.unmount(); load.mockRestore(); promote.mockRestore();
  });

  it("lists jobs as dense collapsed rows instead of cards", () => {
    const html = renderToString(
      <QueuePanel
        acceptedJobs={[job()]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );

    expect(html).toContain('class="job-rows"');
    expect(html).toContain('class="job-row job-row--succeeded"');
    expect(html).toContain('aria-expanded="false"');
    // Secondary model, pipeline, seed, and prompt data stay behind expansion
    // and the whole-row tooltip.
    expect(html).toContain("30s");
    expect(html).toContain("4096×4096");
    expect(html).not.toContain("2048×2048");
    expect(html).toContain(
      'aria-label="Succeeded. a.png. a quiet street at dawn.',
    );
    expect(html).not.toContain(
      'class="job-row__full">a quiet street at dawn',
    );
    expect(html).not.toMatch(
      /class="job-row__facts-line"[^>]*>[^<]*(?:Base only|seed 1)/,
    );
    expect(html).toContain('class="sr-only">Succeeded');
    expect(html).not.toContain("job-card");
    expect(html).not.toContain("count-pill");
  });

  it("distinguishes the delivered image from its base render size", async () => {
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 1, failed: 0 },
      next_cursor: null,
    });
    const harness = render(
      <QueuePanel
        acceptedJobs={[job()]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".job-row__summary")
        ?.click();
    });

    expect(harness.container.textContent).toContain("Output size4096 × 4096");
    expect(harness.container.textContent).toContain("Base render2048 × 2048");
    harness.unmount();
    load.mockRestore();
  });

  it("summarizes the timed stages the service names", async () => {
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 1, failed: 0 },
      next_cursor: null,
    });
    vi.spyOn(api, "cachedDefaults").mockReturnValue({
      options: { limits: { timing_stages: { text_encode: "Prompt", base_sample: "Base", custom_pass: "Custom pass" } } },
    } as never);
    const item = job();
    item.result = {
      ...item.result!,
      timings: { text_encode: 0.5, base_sample: 3, base_sample_cuda: 2.9, sampling: 2, custom_pass: 1 },
    };
    const harness = render(
      <QueuePanel acceptedJobs={[item]} revision={0} live status={status()} onOpenGallery={() => {}} />,
    );
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    const summary = harness.container.querySelector(".job-row__timings")?.textContent ?? "";
    expect(summary).toMatch(/^Prompt .+ · Base .+ · Custom pass .+$/);
    expect(summary).not.toContain("sampling");
    harness.unmount();
    load.mockRestore();
  });

  it.each(["before-upscale", "final"])("reports DLSS order %s and unchanged output dimensions", async (position) => {
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 1, failed: 0 },
      next_cursor: null,
    });
    const item = job();
    // The service computes the output size: model upscale to 3072, DLSS keeps it.
    item.effective!.output = { subdir: "", format: "jpg", width: 3072, height: 3072 };
    // The service's program lists the finishing stages in the order they run.
    item.program!.stages = [
      "conditioning", "sampling", "decode",
      ...(position === "before-upscale" ? ["dlss5", "model-upscale"] : ["model-upscale", "dlss5"]),
      "delivery",
    ];
    const harness = render(
      <QueuePanel
        acceptedJobs={[item]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    expect(harness.container.textContent).toContain("Output size3072 × 3072");
    expect(harness.container.textContent).toContain(
      position === "before-upscale" ? "DLSS 5 → Model upscale" : "Model upscale → DLSS 5",
    );
    harness.unmount();
    load.mockRestore();
  });

  it("shows Style Reference conditioning and its ordered image count", async () => {
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 1, failed: 0 },
      next_cursor: null,
    });
    const harness = render(
      <QueuePanel
        acceptedJobs={[
          job({
            request: {
              prompt: "Styled editorial portrait",
              references: {
                mode: "style",
                images: { style: ["a".repeat(32), "b".repeat(32)] },
              },
            },
            effective: {
              params: {},
              output: { subdir: "" },
              references: backendFor(KREA2_MODEL).reference_modes!.find((item) => item.id === "style")!,
            } as unknown as Job["effective"],
          }),
        ]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );

    expect(
      harness.container.querySelector(".job-row__summary")
        ?.getAttribute("aria-label"),
    ).toContain("Style Reference · 2 references");
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".job-row__summary")
        ?.click();
    });
    expect(harness.container.textContent).toContain(
      "ConditioningStyle Reference · 2 references",
    );
    harness.unmount();
    load.mockRestore();
  });

  it("keeps the counts inside the filter control", () => {
    const html = renderToString(
      <QueuePanel
        acceptedJobs={[job(), job({ id: "b", state: "failed", error: "boom" })]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );

    expect(html).toContain('aria-label="Filter jobs"');
    expect(html).toContain('class="segmented"');
    expect(html).toContain("Failed");
    expect(html).toContain("boom");
  });

  it("moves and applies the job filter with arrow keys", async () => {
    vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 0, failed: 0 },
      next_cursor: null,
    });
    const harness = render(
      <QueuePanel
        acceptedJobs={[]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );
    const all = harness.container.querySelector<HTMLButtonElement>(
      '[role="radio"][aria-checked="true"]',
    )!;
    await harness.act(() => {
      all.focus();
      all.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
      );
    });

    const active = harness.container.querySelector<HTMLButtonElement>(
      '[role="radio"][aria-checked="true"]',
    );
    expect(active?.textContent).toContain("Active");
    expect(document.activeElement).toBe(active);
    expect(all.tabIndex).toBe(-1);
    harness.unmount();
  });

  it("shows the source lane alongside submitted jobs", () => {
    const html = renderToString(
      <QueuePanel
        acceptedJobs={[]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );

    expect(html).toContain('aria-label="Source renders"');
  });

  it("opens the exact output recorded by a completed job", async () => {
    const output = "/data/imago/job-output/client-a/result.png";
    const open = vi.fn();
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 0, failed: 0 },
      next_cursor: null,
    });
    const harness = render(
      <QueuePanel
        acceptedJobs={[job({ result: { paths: [output] } })]}
        revision={0}
        live
        status={status()}
        onOpenGallery={open}
      />,
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".job-row__summary")
        ?.click();
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>('[aria-label="Open image"]')
        ?.click();
    });

    expect(open).toHaveBeenCalledWith(output);
    harness.unmount();
    load.mockRestore();
  });

  it("cancels a queued job and drops it from the list", async () => {
    const notify = vi.fn();
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 1, running: 0, succeeded: 0, failed: 0 },
      next_cursor: null,
    });
    const cancel = vi.spyOn(api, "cancelJob").mockResolvedValue(undefined);
    const queued = job({ id: "queued-job", state: "queued", result: null });
    const harness = render(
      <QueuePanel
        acceptedJobs={[queued]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
        onNotify={notify}
      />,
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".job-row__summary")
        ?.click();
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>('[aria-label="Cancel"]')
        ?.click();
    });

    expect(cancel).toHaveBeenCalledWith("queued-job");
    expect(harness.container.querySelector(".job-row")).toBeNull();
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Job cancelled" }),
    );
    harness.unmount();
    load.mockRestore();
    cancel.mockRestore();
  });

  it("clears the backlog only after the reader confirms", async () => {
    const notify = vi.fn();
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 9085, running: 1, succeeded: 0, failed: 0 },
      next_cursor: null,
    });
    const clear = vi.spyOn(api, "clearQueuedJobs").mockResolvedValue({
      cleared: 9085,
      counts: { queued: 0, running: 1, succeeded: 0, failed: 0 },
    });
    const harness = render(
      <QueuePanel
        acceptedJobs={[]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
        onNotify={notify}
      />,
    );

    await harness.act(async () => {});
    expect(harness.container.textContent).toContain("9,085 jobs are waiting");

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".queue-panel__backlog .button")
        ?.click();
    });
    expect(clear).not.toHaveBeenCalled();
    expect(harness.container.textContent).toContain(
      "Remove 9,085 waiting jobs?",
    );
    const question = harness.container.querySelector<HTMLElement>(
      ".queue-panel__backlog-text",
    )!;
    const keep = [...harness.container.querySelectorAll<HTMLButtonElement>(
      ".queue-panel__backlog button",
    )].find((candidate) => candidate.textContent?.trim() === "Keep")!;
    expect(document.activeElement).toBe(keep);
    expect(keep.getAttribute("aria-describedby")).toBe(question.id);

    await harness.act(async () => {
      keep.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.activeElement?.textContent?.trim()).toBe(
      "Clear waiting jobs",
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".queue-panel__backlog .button")
        ?.click();
    });

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".queue-panel__backlog .button--danger")
        ?.click();
    });

    expect(clear).toHaveBeenCalled();
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Cleared 9,085 queued jobs" }),
    );
    expect(document.activeElement?.textContent).toContain("All");
    harness.unmount();
    load.mockRestore();
    clear.mockRestore();
  });

  it("retries a failed job with its original request", async () => {
    const accepted = vi.fn();
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 0, failed: 1 },
      next_cursor: null,
    });
    const failed = job({
      id: "failed-job",
      state: "failed",
      error: "boom",
      result: null,
      request: {
        prompt: "a quiet street at dawn",
        params: { steps: 12, seed: "18446744073709551615" },
        output: { subdir: "client-a" },
      },
    });
    const submit = vi
      .spyOn(api, "submitJob")
      .mockResolvedValue({ job: job({ id: "retry-job", state: "queued" }) });
    const harness = render(
      <QueuePanel
        acceptedJobs={[failed]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
        onAccepted={accepted}
      />,
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".job-row__summary")
        ?.click();
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>('[aria-label="Retry"]')
        ?.click();
    });

    expect(submit).toHaveBeenCalledWith({
      prompt: "a quiet street at dawn",
      params: { steps: 12, seed: 18446744073709551615n },
      output: { subdir: "client-a" },
    });
    expect(accepted).toHaveBeenCalled();
    harness.unmount();
    load.mockRestore();
    submit.mockRestore();
  });

  it("keeps each concurrently retried job busy until its own request settles", async () => {
    vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 0, failed: 2 },
      next_cursor: null,
    });
    const first = job({
      id: "failed-first",
      state: "failed",
      error: "first failed",
      result: null,
      created_at: "2026-01-01T00:00:02Z",
      request: { prompt: "first prompt", params: { steps: 12 } },
    });
    const second = job({
      id: "failed-second",
      state: "failed",
      error: "second failed",
      result: null,
      created_at: "2026-01-01T00:00:01Z",
      request: { prompt: "second prompt", params: { steps: 12 } },
    });
    let finishFirst:
      | ((value: Awaited<ReturnType<typeof api.submitJob>>) => void)
      | undefined;
    let finishSecond:
      | ((value: Awaited<ReturnType<typeof api.submitJob>>) => void)
      | undefined;
    const submit = vi.spyOn(api, "submitJob")
      .mockImplementationOnce(
        () => new Promise((resolve) => {
          finishFirst = resolve;
        }),
      )
      .mockImplementationOnce(
        () => new Promise((resolve) => {
          finishSecond = resolve;
        }),
      );
    const harness = render(
      <QueuePanel
        acceptedJobs={[first, second]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
      />,
    );
    const rows = () => [
      ...harness.container.querySelectorAll<HTMLElement>(".job-row"),
    ];
    const retry = (row: HTMLElement) =>
      row.querySelector<HTMLButtonElement>('[aria-label="Retry"]');

    await harness.act(async () => {
      rows()[0]?.querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    await harness.act(async () => {
      retry(rows()[0])?.click();
    });
    await harness.act(async () => {
      rows()[1]?.querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    await harness.act(async () => {
      retry(rows()[1])?.click();
    });
    expect(submit).toHaveBeenCalledTimes(2);

    await harness.act(async () => {
      rows()[0]?.querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    expect(retry(rows()[0])?.disabled).toBe(true);

    await harness.act(async () => {
      finishFirst?.({ job: job({ id: "retry-first", state: "queued" }) });
      await Promise.resolve();
    });
    await harness.act(async () => {
      rows()[1]?.querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    expect(retry(rows()[1])?.disabled).toBe(true);

    await harness.act(async () => {
      finishSecond?.({ job: job({ id: "retry-second", state: "queued" }) });
      await Promise.resolve();
    });
    expect(retry(rows()[1])?.disabled).toBe(false);
    harness.unmount();
  });

  it("loads a job back into the composer", async () => {
    const remix = vi.fn();
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 1, failed: 0 },
      next_cursor: null,
    });
    const harness = render(
      <QueuePanel
        acceptedJobs={[job()]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
        onRemix={remix}
      />,
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".job-row__summary")
        ?.click();
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>('[aria-label="Reuse prompt"]')
        ?.click();
    });

    expect(remix).toHaveBeenCalledWith(expect.objectContaining({
      source: "job 01234567",
      values: expect.objectContaining({
        prompt: "a quiet street at dawn",
        steps: "12",
      }),
    }));
    harness.unmount();
    load.mockRestore();
  });

  it("uses compact accessible icon actions for expanded jobs", async () => {
    const load = vi.spyOn(api, "jobs").mockResolvedValue({
      jobs: [],
      counts: { queued: 0, running: 0, succeeded: 1, failed: 0 },
      next_cursor: null,
    });
    const harness = render(
      <QueuePanel
        acceptedJobs={[job()]}
        revision={0}
        live
        status={status()}
        onOpenGallery={() => {}}
        onRemix={() => {}}
      />,
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".job-row__summary")
        ?.click();
    });

    const actions = [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        ".job-row__action",
      ),
    ];
    expect(actions.map((action) => action.getAttribute("aria-label"))).toEqual([
      "Open image",
      "Reuse prompt",
    ]);
    expect(actions.every((action) => action.textContent?.trim() === "")).toBe(
      true,
    );
    harness.unmount();
    load.mockRestore();
  });
});
