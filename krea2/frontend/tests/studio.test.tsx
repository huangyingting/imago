import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "../src/App";
import { api } from "../src/lib/api";
import type { Job, JobCounts, ServiceStatus } from "../src/types/api";
import { render } from "./harness";

const STATUS: ServiceStatus = {
  mode: "queue",
  state: "running",
  ready: true,
  uptime_seconds: 7_200,
  stage: "sampling 12/28",
  current: null,
  queue: { total: 400, completed: 120, pending: 280 },
  last_error: null,
  last_outputs: [],
};

const COUNTS: JobCounts = {
  queued: 2,
  running: 1,
  succeeded: 9,
  failed: 0,
};

class SilentEventSource {
  static instances: SilentEventSource[] = [];
  onerror: (() => void) | null = null;
  addEventListener() {}
  removeEventListener() {}
  close() {}
  constructor() {
    SilentEventSource.instances.push(this);
  }
}

beforeEach(() => {
  vi.stubGlobal("EventSource", SilentEventSource);
  vi.spyOn(api, "status").mockResolvedValue(STATUS);
  vi.spyOn(api, "defaults").mockRejectedValue(new Error("offline"));
  vi.spyOn(api, "jobs").mockResolvedValue({
    jobs: [],
    counts: COUNTS,
    next_cursor: null,
  });
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "#studio");
});

async function mount() {
  const harness = render(<App />);
  await harness.act(async () => {
    await Promise.resolve();
  });
  return harness;
}

describe("studio shell", () => {
  it("keeps a single workspace with the queue off the primary nav", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    expect(html).toContain(">Studio<");
    expect(html).toContain(">Gallery<");
    expect(html).not.toContain('aria-current="page">Queue');
  });

  it("keeps navigation, health, and the queue handle in one top bar", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    const bar = html.slice(
      html.indexOf('class="topbar"'),
      html.indexOf("</header>"),
    );
    expect(bar).toContain('class="topnav"');
    expect(bar).toContain('aria-label="Service status"');
    expect(bar).toContain("Show the job queue");
  });

  it("redirects the retired queue page onto the studio", () => {
    window.history.replaceState(null, "", "#queue");

    const html = renderToString(<App />);

    expect(html).toContain("Describe your image");
  });
});

describe("queue drawer", () => {
  it("opens from the top bar and closes on Escape", async () => {
    window.history.replaceState(null, "", "#studio");
    const harness = await mount();

    expect(harness.container.querySelector(".drawer")).toBeNull();

    const toggle = harness.container.querySelector<HTMLButtonElement>(
      ".status__queue",
    );
    expect(toggle).not.toBeNull();
    await harness.act(async () => {
      toggle?.click();
    });

    const drawer = document.querySelector('[role="dialog"]');
    expect(drawer).not.toBeNull();
    expect(drawer?.getAttribute("aria-label")).toBe("Queue");
    expect(drawer?.querySelector(".queue-panel")).not.toBeNull();

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });

    expect(document.querySelector('[role="dialog"]')).toBeNull();
    harness.unmount();
  });

  it("opens straight away for #queue deep links", async () => {
    window.history.replaceState(null, "", "#queue");
    const harness = await mount();

    expect(harness.container.querySelector('[role="dialog"]')).not.toBeNull();
    harness.unmount();
  });

  it("stays closed when a prompt is submitted", async () => {
    window.history.replaceState(null, "", "#studio");
    const job: Job = {
      id: "job-1",
      state: "queued",
      request: { prompt: "a quiet harbour at dawn" },
      attempts: 0,
      created_at: "2026-01-01T00:00:00Z",
      started_at: null,
      finished_at: null,
      result: null,
      error: null,
      url: "/v1/jobs/job-1",
    };
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job });
    const harness = await mount();

    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "textarea#prompt",
    );
    expect(prompt).not.toBeNull();
    await harness.act(async () => {
      const setter = Object.getOwnPropertyDescriptor(
        HTMLTextAreaElement.prototype,
        "value",
      )?.set;
      setter?.call(prompt, "a quiet harbour at dawn");
      prompt?.dispatchEvent(new Event("input", { bubbles: true }));
    });

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
    });

    expect(submit).toHaveBeenCalledTimes(1);
    // The submission already raises a notification, so the drawer must not
    // slide over the composer the reader is still using.
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(document.body.classList.contains("modal-open")).toBe(false);
    expect(document.body.textContent).toContain("Queued for generation");
    harness.unmount();
  });

  it("locks page scrolling only while an overlay is open", async () => {
    window.history.replaceState(null, "", "#studio");
    const harness = await mount();

    expect(document.body.classList.contains("modal-open")).toBe(false);

    const toggle = harness.container.querySelector<HTMLButtonElement>(
      ".status__queue",
    );
    await harness.act(async () => {
      toggle?.click();
    });
    expect(document.body.classList.contains("modal-open")).toBe(true);

    await harness.act(async () => {
      toggle?.click();
    });
    expect(document.body.classList.contains("modal-open")).toBe(false);
    harness.unmount();
  });
});
