import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useEventStream } from "../../src/hooks/useEventStream";
import { serializeExactJson } from "../../src/lib/api";
import {
  generationRemixFromJob,
  jobResubmission,
} from "../../src/lib/generation";
import type { Job, JobEvent } from "../../src/types/api";
import { renderHook } from "../harness";

type Listener = (event: MessageEvent<string>) => void;

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;

  readonly url: string;
  readyState = FakeEventSource.CONNECTING;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;
  private readonly listeners = new Map<string, Listener[]>();

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: Listener) {
    const existing = this.listeners.get(type) ?? [];
    this.listeners.set(type, [...existing, listener]);
  }

  close() {
    this.closed = true;
    this.readyState = FakeEventSource.CLOSED;
  }

  open() {
    this.readyState = FakeEventSource.OPEN;
    this.onopen?.();
  }

  emit(type: string, data: unknown, lastEventId = "") {
    this.emitRaw(type, JSON.stringify(data), lastEventId);
  }

  emitRaw(type: string, data: string, lastEventId = "") {
    const event = new MessageEvent(type, { data, lastEventId });
    this.listeners.get(type)?.forEach((listener) => listener(event));
  }

  fail(state: number = FakeEventSource.CLOSED) {
    this.readyState = state;
    this.onerror?.();
  }
}

/** Force a fatal drop and return the cursor the reconnect resumes from. */
function resumeCursor(): string | null {
  const source = FakeEventSource.instances.at(-1);
  if (!source) throw new Error("No event source");
  act(() => {
    source.fail();
    vi.advanceTimersByTime(30_000);
  });
  const url = FakeEventSource.instances.at(-1)?.url ?? "";
  return new URL(url, "http://studio").searchParams.get("last_event_id");
}

describe("useEventStream", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("reports a live connection and forwards decoded events", () => {
    const onHello = vi.fn();
    const onStatus = vi.fn();
    const onJob = vi.fn();
    const onImages = vi.fn();
    const harness = renderHook(() =>
      useEventStream({ onHello, onStatus, onJob, onImages }),
    );

    const source = FakeEventSource.instances[0];
    expect(source.url).toBe("/v1/events");
    expect(harness.current.state).toBe("connecting");

    act(() => {
      source.open();
    });
    expect(harness.current.state).toBe("live");

    act(() => {
      source.emit(
        "hello",
        {
          status: { mode: "service", ready: true },
          resumed: false,
          replay_complete: true,
          counts: {
            queued: 1,
            running: 0,
            succeeded: 2,
            failed: 0,
          },
        },
        "4",
      );
      source.emit("status", { state: "running" }, "5");
      source.emit("jobs", { event: "succeeded", job: { id: "a" } }, "6");
      source.emit("images", { outputs: ["/tmp/a.png"], count: 1 }, "7");
    });

    expect(onHello).toHaveBeenCalledWith(
      { mode: "service", ready: true },
      false,
      true,
      {
        queued: 1,
        running: 0,
        succeeded: 2,
        failed: 0,
      },
    );
    expect(onStatus).toHaveBeenCalledWith({ state: "running" });
    expect(onJob).toHaveBeenCalledWith({
      event: "succeeded",
      job: { id: "a" },
    });
    expect(onImages).toHaveBeenCalledWith({
      outputs: ["/tmp/a.png"],
      count: 1,
    });
    expect(resumeCursor()).toBe("7");
    harness.unmount();
  });

  it.each([
    ["9007199254740991", 9007199254740991, 9007199254740991],
    ["9007199254740992", "9007199254740992", 9007199254740992n],
    ["18446744073709551615", "18446744073709551615", 18446744073709551615n],
  ] as const)("preserves seed %s through events, retry, and remix", (
    seed, parsedSeed, retrySeed,
  ) => {
    const onJob = vi.fn<(event: JobEvent) => void>();
    const harness = renderHook(() => useEventStream({ onJob }));
    const job: Job = {
      id: "seeded",
      state: "failed",
      attempts: 1,
      created_at: "",
      started_at: null,
      finished_at: null,
      request: { prompt: "A quiet lake", params: { seed: 0 } },
      result: { paths: [] },
      error: "Render failed",
      url: "/v1/jobs/seeded",
    };
    const raw = JSON.stringify({ event: "failed", job }).replace(
      '"seed":0', `"seed":${seed}`,
    );

    act(() => {
      FakeEventSource.instances[0].emitRaw("jobs", raw, "8");
    });

    const received = onJob.mock.calls[0]?.[0].job;
    expect(received).toBeDefined();
    if (!received) throw new Error("No job event received");
    expect(received.request.params?.seed).toBe(parsedSeed);
    const retry = jobResubmission(received);
    expect(retry?.params?.seed).toBe(retrySeed);
    if (!retry) throw new Error("No retry submission generated");
    expect(serializeExactJson(retry)).toContain(`"seed":${seed}`);
    expect(generationRemixFromJob(received)?.values.seed).toBe(seed);
    expect(resumeCursor()).toBe("8");
    harness.unmount();
  });

  it("ignores malformed events without blocking subsequent events", () => {
    const onJob = vi.fn();
    const harness = renderHook(() => useEventStream({ onJob }));
    act(() => {
      FakeEventSource.instances[0].emitRaw("jobs", "{", "1");
      FakeEventSource.instances[0].emit("jobs", { event: "cleared" }, "2");
    });
    expect(onJob).toHaveBeenCalledExactlyOnceWith({ event: "cleared" });
    expect(resumeCursor()).toBe("2");
    harness.unmount();
  });

  it("tracks the resume cursor without re-rendering on each event", () => {
    let renders = 0;
    const harness = renderHook(() => {
      renders += 1;
      return useEventStream({});
    });
    const source = FakeEventSource.instances[0];
    act(() => {
      source.open();
    });
    const settled = renders;
    act(() => {
      source.emit("status", { state: "idle" }, "30");
      source.emit("jobs", { event: "cleared" }, "31");
      source.emit("images", { outputs: [], count: 0 }, "32");
    });
    expect(renders).toBe(settled);
    expect(resumeCursor()).toBe("32");
    harness.unmount();
  });

  it("stays quiet while the browser retries on its own", () => {
    const harness = renderHook(() => useEventStream({}));
    const source = FakeEventSource.instances[0];

    act(() => {
      source.open();
      source.fail(FakeEventSource.CONNECTING);
    });

    expect(harness.current.state).toBe("reconnecting");
    expect(FakeEventSource.instances).toHaveLength(1);
    expect(source.closed).toBe(false);
    harness.unmount();
  });

  it("resumes from the last event id after a fatal disconnect", () => {
    const harness = renderHook(() => useEventStream({}));
    const source = FakeEventSource.instances[0];

    act(() => {
      source.open();
      source.emit("status", { state: "idle" }, "12");
      source.fail();
    });
    expect(harness.current.state).toBe("reconnecting");
    expect(source.closed).toBe(true);

    act(() => {
      vi.advanceTimersByTime(2_000);
    });

    expect(FakeEventSource.instances).toHaveLength(2);
    expect(FakeEventSource.instances[1].url).toBe(
      "/v1/events?last_event_id=12",
    );
    harness.unmount();
  });

  it("does not skip queued replay events based on the hello snapshot", () => {
    const harness = renderHook(() => useEventStream({}));
    const source = FakeEventSource.instances[0];

    act(() => {
      source.open();
      source.emit("status", { state: "idle" }, "12");
      source.fail();
      vi.advanceTimersByTime(2_000);
    });
    const resumed = FakeEventSource.instances[1];
    act(() => {
      resumed.emit(
        "hello",
        {
          status: { mode: "service", ready: true },
          resumed: true,
          replay_complete: true,
          last_event_id: 99,
        },
        "12",
      );
    });

    expect(resumeCursor()).toBe("12");
    harness.unmount();
  });

  it("drops a foreign cursor and requests an authoritative resync", () => {
    const onHello = vi.fn();
    const harness = renderHook(() => useEventStream({ onHello }));
    const source = FakeEventSource.instances[0];

    act(() => {
      source.open();
      source.emit("status", { state: "idle" }, "12");
      source.fail();
      vi.advanceTimersByTime(2_000);
    });
    act(() => {
      FakeEventSource.instances[1].emit(
        "hello",
        {
          status: { mode: "service", ready: true },
          resumed: true,
          replay_complete: false,
          last_event_id: 0,
        },
        "20",
      );
    });

    expect(resumeCursor()).toBe("20");
    expect(onHello).toHaveBeenCalledWith(
      { mode: "service", ready: true },
      true,
      false,
      undefined,
    );
    harness.unmount();
  });

  it("backs off exponentially while the service stays down", () => {
    const harness = renderHook(() => useEventStream({}));

    act(() => {
      FakeEventSource.instances[0].fail();
    });
    act(() => {
      vi.advanceTimersByTime(2_000);
    });
    act(() => {
      FakeEventSource.instances[1].fail();
    });
    act(() => {
      vi.advanceTimersByTime(3_000);
    });
    expect(FakeEventSource.instances).toHaveLength(2);

    act(() => {
      vi.advanceTimersByTime(1_100);
    });
    expect(FakeEventSource.instances).toHaveLength(3);
    harness.unmount();
  });

  it("closes the stream when the component unmounts", () => {
    const harness = renderHook(() => useEventStream({}));
    const source = FakeEventSource.instances[0];

    harness.unmount();

    expect(source.closed).toBe(true);
  });

  it("stays offline when the browser cannot stream", () => {
    vi.stubGlobal("EventSource", undefined);
    const harness = renderHook(() => useEventStream({}));

    expect(harness.current.state).toBe("offline");
    harness.unmount();
  });
});
