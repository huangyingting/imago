import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useEventStream } from "../src/hooks/useEventStream";
import { renderHook } from "./harness";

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
    const event = { data: JSON.stringify(data), lastEventId } as MessageEvent<
      string
    >;
    this.listeners.get(type)?.forEach((listener) => listener(event));
  }

  fail(state: number = FakeEventSource.CLOSED) {
    this.readyState = state;
    this.onerror?.();
  }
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
    expect(harness.current.lastEventId).toBe(7);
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

    expect(harness.current.lastEventId).toBe(12);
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

    expect(harness.current.lastEventId).toBe(20);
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
    expect(harness.current.attempts).toBe(2);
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
