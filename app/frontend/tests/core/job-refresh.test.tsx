import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useJobRefresh } from "../../src/hooks/useJobRefresh";
import { renderHook } from "../harness";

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

describe("job refresh", () => {
  it("reloads on job events, not when the caller's selection changes", () => {
    const calls: string[] = [];
    const state = { version: 0, selected: "a" };
    const harness = renderHook(() =>
      useJobRefresh(() => calls.push(state.selected), { jobsVersion: state.version, active: false, intervalMs: 1_000 }),
    );
    expect(calls).toEqual([]);

    state.selected = "b";
    harness.rerender();
    expect(calls).toEqual([]);

    state.version = 1;
    harness.rerender();
    expect(calls).toEqual(["b"]);
    harness.unmount();
  });

  it("polls only while work is active and the page is visible", () => {
    const refresh = vi.fn();
    const state = { active: true };
    const harness = renderHook(() => useJobRefresh(refresh, { jobsVersion: 0, active: state.active, intervalMs: 1_000 }));

    act(() => vi.advanceTimersByTime(2_000));
    expect(refresh).toHaveBeenCalledTimes(2);

    hidden = true;
    act(() => document.dispatchEvent(new Event("visibilitychange")));
    act(() => vi.advanceTimersByTime(5_000));
    expect(refresh).toHaveBeenCalledTimes(2);

    hidden = false;
    act(() => document.dispatchEvent(new Event("visibilitychange")));
    expect(refresh).toHaveBeenCalledTimes(3);

    state.active = false;
    harness.rerender();
    act(() => vi.advanceTimersByTime(5_000));
    expect(refresh).toHaveBeenCalledTimes(3);
    harness.unmount();
  });

  it("suppresses interval polling while SSE is live and passes refresh source", () => {
    const sources: Array<"event" | "poll"> = [];
    const state = { version: 0, live: true };
    const harness = renderHook(() =>
      useJobRefresh((source) => sources.push(source), {
        jobsVersion: state.version,
        active: true,
        live: state.live,
        intervalMs: 1_000,
      }),
    );

    act(() => vi.advanceTimersByTime(5_000));
    expect(sources).toEqual([]);

    state.version = 1;
    harness.rerender();
    expect(sources).toEqual(["event"]);

    hidden = true;
    act(() => document.dispatchEvent(new Event("visibilitychange")));
    hidden = false;
    act(() => document.dispatchEvent(new Event("visibilitychange")));
    expect(sources).toEqual(["event", "poll"]);

    state.live = false;
    harness.rerender();
    act(() => vi.advanceTimersByTime(2_000));
    expect(sources).toEqual(["event", "poll", "poll", "poll"]);
    harness.unmount();
  });
});
