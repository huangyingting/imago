import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { usePolling } from "../../src/hooks/usePolling";
import { renderHook } from "../harness";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

let hidden = false;
beforeEach(() => {
  hidden = false;
  vi.useFakeTimers();
  vi.spyOn(document, "hidden", "get").mockImplementation(() => hidden);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("poll ownership", () => {
  it("keeps one pending request and one chain through repeated visibility events", async () => {
    const requests: ReturnType<typeof deferred<number>>[] = [];
    const load = vi.fn((_signal: AbortSignal) => {
      const request = deferred<number>();
      requests.push(request);
      return request.promise;
    });
    const harness = renderHook(() => usePolling({ load, intervalMs: 100 }));
    act(() => {
      for (let i = 0; i < 10; i++) {
        hidden = true;
        document.dispatchEvent(new Event("visibilitychange"));
        hidden = false;
        document.dispatchEvent(new Event("visibilitychange"));
      }
    });
    expect(load).toHaveBeenCalledTimes(1);
    expect(load.mock.calls[0][0].aborted).toBe(false);
    for (let i = 0; i < 4; i++) {
      await act(async () => requests[i].resolve(i));
      expect(vi.getTimerCount()).toBe(1);
      await act(async () => vi.advanceTimersByTime(100));
      expect(load).toHaveBeenCalledTimes(i + 2);
      expect(vi.getTimerCount()).toBe(0);
    }
    harness.unmount();
    expect(load.mock.calls.at(-1)?.[0].aborted).toBe(true);
    await act(async () => requests.at(-1)?.resolve(99));
    expect(vi.getTimerCount()).toBe(0);
  });

  it("ignores an old request settling after manual refresh even if it ignores abort", async () => {
    const old = deferred<number>();
    const fresh = deferred<number>();
    const load = vi.fn((_signal: AbortSignal) => old.promise)
      .mockImplementationOnce(() => old.promise)
      .mockImplementationOnce(() => fresh.promise);
    const harness = renderHook(() => usePolling({ load, intervalMs: 100 }));
    act(() => harness.current.refresh());
    expect(load.mock.calls[0][0].aborted).toBe(true);
    await act(async () => fresh.resolve(2));
    await act(async () => old.resolve(1));
    expect(harness.current.data).toBe(2);
    expect(harness.current.error).toBeNull();
    expect(vi.getTimerCount()).toBe(1);
    harness.unmount();
  });

  it("pauses hidden timers and resumes once, including hidden request completion", async () => {
    const request = deferred<number>();
    const load = vi.fn(() => request.promise);
    const harness = renderHook(() => usePolling({ load, intervalMs: 100 }));
    act(() => {
      hidden = true;
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await act(async () => request.resolve(1));
    expect(vi.getTimerCount()).toBe(0);
    await act(async () => vi.advanceTimersByTime(1000));
    expect(load).toHaveBeenCalledTimes(1);
    await act(async () => {
      hidden = false;
      document.dispatchEvent(new Event("visibilitychange"));
    });
    expect(load).toHaveBeenCalledTimes(2);
    expect(vi.getTimerCount()).toBe(1);
    harness.unmount();
  });

  it("does not publish errors or leave timers after disabling a pending load", async () => {
    const request = deferred<number>();
    const load = vi.fn(() => request.promise);
    let enabled = true;
    const harness = renderHook(() => usePolling({ load, enabled, intervalMs: 100 }));
    enabled = false;
    harness.rerender();
    await act(async () => request.reject(new Error("late failure")));
    expect(harness.current.error).toBeNull();
    expect(harness.current.loading).toBe(false);
    expect(vi.getTimerCount()).toBe(0);
    harness.unmount();
  });
});
