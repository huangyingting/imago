import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "../src/App";
import { api } from "../src/lib/api";
import type {
  ImageRecord,
  Job,
  JobCounts,
  ServiceStatus,
} from "../src/types/api";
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

function galleryImage(id: string, path: string): ImageRecord {
  return {
    id,
    revision: `rev-${id}`,
    origin: "job",
    path,
    width: 1024,
    height: 1024,
    format: "jpeg",
    size: 1_000,
    modified_at: `2026-01-01T00:00:${id === "new" ? "02" : "01"}Z`,
    urls: {
      image: `/v1/images/${id}?rev=rev-${id}`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
  };
}

class SilentEventSource {
  static instances: SilentEventSource[] = [];
  private listeners = new Map<
    string,
    Array<(event: MessageEvent<string>) => void>
  >();
  onerror: (() => void) | null = null;
  addEventListener(
    type: string,
    listener: (event: MessageEvent<string>) => void,
  ) {
    const listeners = this.listeners.get(type) ?? [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }
  removeEventListener() {}
  close() {}
  constructor() {
    SilentEventSource.instances.push(this);
  }

  emit(type: string, payload: unknown) {
    const event = {
      data: JSON.stringify(payload),
      lastEventId: "1",
    } as MessageEvent<string>;
    this.listeners.get(type)?.forEach((listener) => listener(event));
  }
}

beforeEach(() => {
  SilentEventSource.instances = [];
  Element.prototype.scrollTo ??= () => {};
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

  it("does not reopen a consumed queue image after normal navigation", async () => {
    const output = "/data/krea2/job-output/result.jpg";
    const image = {
      id: "image-1",
      revision: "rev-image-1",
      origin: "job" as const,
      path: "result.jpg",
      width: 1024,
      height: 1024,
      format: "jpeg",
      size: 1_000,
      modified_at: "2026-01-01T00:00:31Z",
      urls: {
        image: "/v1/images/image-1",
        thumbnail: "/v1/images/image-1/thumbnail",
        generation_data: "/v1/images/image-1/generation-data",
      },
    };
    vi.spyOn(api, "images").mockResolvedValue({
      images: [],
      next_cursor: null,
    });
    const resolve = vi.spyOn(api, "resolveImage").mockResolvedValue({ image });
    vi.spyOn(api, "generationData").mockResolvedValue({});
    const harness = await mount();

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("jobs", {
        event: "succeeded",
        job: {
          id: "0123456789abcdef0123456789abcdef",
          state: "succeeded",
          request: { prompt: "a quiet harbour" },
          attempts: 1,
          created_at: "2026-01-01T00:00:00Z",
          started_at: "2026-01-01T00:00:01Z",
          finished_at: "2026-01-01T00:00:31Z",
          result: { paths: [output] },
          error: null,
          url: "/v1/jobs/0123456789abcdef0123456789abcdef",
        },
        counts: COUNTS,
      });
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".notification__action")
        ?.click();
      await Promise.resolve();
    });
    expect(harness.container.querySelector('[role="dialog"]')).not.toBeNull();

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>('[aria-label="Close image detail"]')
        ?.click();
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Studio"))?.click();
    });
    await harness.act(async () => {
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Gallery"))?.click();
      await Promise.resolve();
    });

    expect(harness.container.querySelector('[role="dialog"]')).toBeNull();
    expect(resolve).toHaveBeenCalledTimes(1);
    harness.unmount();
  });

  it("rebuilds the gallery after an incomplete reconnect replay", async () => {
    window.history.replaceState(null, "", "#gallery");
    const stale = galleryImage("stale", "stale.jpg");
    const current = galleryImage("new", "new.jpg");
    const images = vi.spyOn(api, "images")
      .mockResolvedValueOnce({ images: [stale], next_cursor: null })
      .mockResolvedValueOnce({ images: [current], next_cursor: null });
    const harness = await mount();

    expect(harness.container.textContent).toContain("stale.jpg");
    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("hello", {
        status: STATUS,
        resumed: true,
        replay_complete: false,
        last_event_id: 0,
        counts: COUNTS,
      });
      await Promise.resolve();
    });

    expect(images).toHaveBeenCalledTimes(2);
    expect(harness.container.textContent).toContain("new.jpg");
    expect(harness.container.textContent).not.toContain("stale.jpg");
    expect(
      harness.container.querySelector(".status__queue")?.textContent,
    ).toContain("3");
    harness.unmount();
  });

  it("moves an open dialog when another tab deletes its image", async () => {
    window.history.replaceState(null, "", "#gallery");
    const first = galleryImage("first", "first.jpg");
    const second = galleryImage("second", "second.jpg");
    vi.spyOn(api, "images")
      .mockResolvedValueOnce({ images: [first, second], next_cursor: null })
      .mockResolvedValueOnce({ images: [second], next_cursor: null });
    vi.spyOn(api, "generationData").mockResolvedValue({});
    const harness = await mount();
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".gallery-card__button")
        ?.click();
    });

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("images", {
        outputs: [],
        count: 0,
        deleted: ["first"],
      });
      await Promise.resolve();
    });

    const dialog = harness.container.querySelector('[role="dialog"]');
    expect(dialog).not.toBeNull();
    expect(dialog?.textContent).toContain("second.jpg");
    expect(dialog?.textContent).not.toContain("first.jpg");
    harness.unmount();
  });

  it("fetches one page when remounting after a handled image event", async () => {
    window.history.replaceState(null, "", "#gallery");
    const image = galleryImage("stable", "stable.jpg");
    const images = vi.spyOn(api, "images").mockResolvedValue({
      images: [image],
      next_cursor: null,
    });
    const harness = await mount();
    expect(images).toHaveBeenCalledTimes(1);

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("images", {
        outputs: ["/data/krea2/job-output/stable.jpg"],
        count: 1,
      });
      await Promise.resolve();
    });
    expect(images).toHaveBeenCalledTimes(2);

    await harness.act(async () => {
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Studio"))?.click();
    });
    await harness.act(async () => {
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Gallery"))?.click();
      await Promise.resolve();
    });

    expect(images).toHaveBeenCalledTimes(3);
    harness.unmount();
  });

  it("does not revisit gallery cards for unrelated status updates", async () => {
    window.history.replaceState(null, "", "#gallery");
    const image = galleryImage("stable", "stable.jpg");
    let pathReads = 0;
    Object.defineProperty(image, "path", {
      configurable: true,
      get() {
        pathReads += 1;
        return "stable.jpg";
      },
    });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [image],
      next_cursor: null,
    });
    const harness = await mount();
    const initialReads = pathReads;

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("status", {
        ...STATUS,
        stage: "sampling 13/28",
      });
    });

    expect(pathReads).toBe(initialReads);
    harness.unmount();
  });

  it("sends embedded image settings back to Studio for remixing", async () => {
    window.history.replaceState(null, "", "#gallery");
    const image = galleryImage("remix", "editorial/remix-me.jpg");
    vi.spyOn(api, "images").mockResolvedValue({
      images: [image],
      next_cursor: null,
    });
    vi.spyOn(api, "generationData").mockResolvedValue({
      prompt: {
        positive: "cinematic portrait in a quiet library",
        negative: "text, watermark",
      },
      models: { diffusion: "krea2-flux.safetensors" },
      base: {
        width: 1344,
        height: 768,
        steps: 24,
        seed: "18446744073709551615",
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        negative_guidance: { strength: 0.25, steps: 5 },
      },
    });
    const submit = vi.spyOn(api, "submitJob");
    const harness = await mount();

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".gallery-card__button")
        ?.click();
      await Promise.resolve();
    });
    const remix = harness.container.querySelector<HTMLButtonElement>(
      '[aria-label="Remix in Studio"]',
    );
    expect(remix).not.toBeNull();

    await harness.act(async () => {
      remix?.click();
      await Promise.resolve();
    });

    expect(harness.container.querySelector('[role="dialog"]')).toBeNull();
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("cinematic portrait in a quiet library");
    // The composer has no seed input; a remixed seed is reported instead.
    expect(harness.container.textContent).toContain(
      "Seed 18446744073709551615 restored",
    );
    expect(harness.container.textContent).toContain("Remixing remix-me.jpg");
    expect(
      harness.container.querySelector('[aria-current="page"]')?.textContent,
    ).toContain("Studio");
    expect(submit).not.toHaveBeenCalled();
    harness.unmount();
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
