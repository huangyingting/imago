import { useQueryClient } from "@tanstack/react-query";
import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useEventStreamBridge } from "../../src/hooks/useEventStreamBridge";
import { api } from "../../src/lib/api";
import { queryKeys } from "../../src/lib/queryKeys";
import type { ServiceStatus } from "../../src/types/api";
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
    this.readyState = FakeEventSource.CLOSED;
  }

  open() {
    this.readyState = FakeEventSource.OPEN;
    this.onopen?.();
  }

  emit(type: string, data: unknown, lastEventId = "") {
    const event = new MessageEvent(type, {
      data: JSON.stringify(data),
      lastEventId,
    });
    this.listeners.get(type)?.forEach((listener) => listener(event));
  }
}

const SAMPLE_STATUS: ServiceStatus = {
  instance_id: "inst-1",
  mode: "service",
  state: "idle",
  ready: true,
  uptime_seconds: 10,
  stage: null,
  current: null,
  queue: null,
  last_error: null,
  last_outputs: [],
  storage: [{ path: "/data", total: 100, free: 80, used: 20, level: "ok" }],
};

describe("useEventStreamBridge", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.spyOn(api, "status").mockResolvedValue(SAMPLE_STATUS);
    vi.spyOn(api, "comparison").mockResolvedValue({
      run: {
        id: "cmp-1",
        progress: { state: "running", completed: 1, total: 4 },
      },
    } as never);
    vi.spyOn(api, "workflowRun").mockResolvedValue({
      run: {
        id: "wf-1",
        status: "running",
        counts: { total: 4, succeeded: 1, failed: 0, cancelled: 0, queued: 2, running: 1 },
      },
    } as never);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("writes SSE status updates into TanStack Query cache and preserves storage", () => {
    const harness = renderHook(() => {
      const queryClient = useQueryClient();
      const bridge = useEventStreamBridge({
        notify: vi.fn(),
        onOpenGallery: vi.fn(),
        onOpenChatEdit: vi.fn(),
        onOpenComparison: vi.fn(),
        onOpenWorkflow: vi.fn(),
      });
      return { bridge, queryClient };
    });

    const source = FakeEventSource.instances[0];
    act(() => {
      source.open();
      source.emit(
        "hello",
        {
          status: SAMPLE_STATUS,
          resumed: false,
          replay_complete: true,
          counts: { queued: 2, running: 1, succeeded: 5, failed: 0 },
        },
        "1",
      );
    });

    expect(harness.current.bridge.streamLive).toBe(true);
    expect(harness.current.bridge.counts).toEqual({
      queued: 2,
      running: 1,
      succeeded: 5,
      failed: 0,
    });
    expect(harness.current.queryClient.getQueryData(queryKeys.status())).toEqual(
      SAMPLE_STATUS,
    );

    // Subsequent status frame without `storage` preserves previously cached storage.
    act(() => {
      source.emit(
        "status",
        { ...SAMPLE_STATUS, state: "running", storage: undefined },
        "2",
      );
    });

    const cached = harness.current.queryClient.getQueryData<ServiceStatus>(
      queryKeys.status(),
    );
    expect(cached?.state).toBe("running");
    expect(cached?.storage).toEqual(SAMPLE_STATUS.storage);

    harness.unmount();
  });

  it("invalidates targeted query families on scoped job and image SSE events", () => {
    const notify = vi.fn();
    const harness = renderHook(() => {
      const queryClient = useQueryClient();
      const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");
      const bridge = useEventStreamBridge({
        notify,
        onOpenGallery: vi.fn(),
        onOpenChatEdit: vi.fn(),
        onOpenComparison: vi.fn(),
        onOpenWorkflow: vi.fn(),
      });
      return { bridge, invalidateSpy };
    });

    const source = FakeEventSource.instances[0];
    act(() => {
      source.open();
      source.emit(
        "jobs",
        {
          event: "running",
          job: { id: "job-edit", state: "running", request: { draft: true } },
          scope: { kind: "edit", id: "sess-42" },
        },
        "10",
      );
      source.emit("images", { deleted: ["img-9"] }, "11");
    });

    const invalidatedKeys = harness.current.invalidateSpy.mock.calls.map(
      ([arg]) => arg?.queryKey,
    );
    expect(invalidatedKeys).toContainEqual(queryKeys.jobs.all());
    expect(invalidatedKeys).toContainEqual(queryKeys.editSessions.detail("sess-42"));
    expect(invalidatedKeys).toContainEqual(queryKeys.editSessions.list());
    expect(invalidatedKeys).toContainEqual(queryKeys.images.all());

    expect(harness.current.bridge.editSessionsChange).toEqual({
      version: 1,
      id: "sess-42",
    });
    expect(harness.current.bridge.galleryUpdate.deletedIds).toEqual(["img-9"]);
    expect(harness.current.bridge.galleryUpdate.pending).toBe(true);

    harness.unmount();
  });
});
