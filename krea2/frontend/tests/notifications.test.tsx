import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useNotifications } from "../src/hooks/useNotifications";
import { renderHook } from "./harness";

describe("useNotifications", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("updates a keyed notification in place instead of stacking", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({
        key: "job:1",
        tone: "progress",
        title: "Generating",
      });
    });
    act(() => {
      harness.current.notify({
        key: "job:1",
        tone: "success",
        title: "Image ready",
        description: "a quiet street",
      });
    });

    expect(harness.current.notifications).toHaveLength(1);
    expect(harness.current.notifications[0]).toMatchObject({
      tone: "success",
      title: "Image ready",
      description: "a quiet street",
    });
    harness.unmount();
  });

  it("does not let a late lower-priority phase replace a result", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({
        key: "job:fast",
        priority: 2,
        tone: "success",
        title: "Image ready",
      });
    });
    act(() => {
      harness.current.notify({
        key: "job:fast",
        priority: 0,
        tone: "success",
        title: "Queued for generation",
      });
    });

    expect(harness.current.notifications).toHaveLength(1);
    expect(harness.current.notifications[0].title).toBe("Image ready");
    expect(harness.current.notifications[0].priority).toBe(2);
    harness.unmount();
  });

  it("keeps progress notifications until they are replaced", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({ tone: "progress", title: "Generating" });
    });
    act(() => {
      vi.advanceTimersByTime(60_000);
    });

    expect(harness.current.notifications).toHaveLength(1);
    harness.unmount();
  });

  it("re-arms the timer when a sticky message resolves into a result", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({ key: "job:1", tone: "progress", title: "Generating" });
    });
    act(() => {
      vi.advanceTimersByTime(30_000);
    });
    expect(harness.current.notifications).toHaveLength(1);

    act(() => {
      harness.current.notify({ key: "job:1", tone: "success", title: "Image ready" });
    });
    expect(harness.current.notifications[0].title).toBe("Image ready");

    act(() => {
      vi.advanceTimersByTime(5_100);
    });
    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("auto-dismisses transient notifications", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({ tone: "success", title: "Image ready" });
    });
    expect(harness.current.notifications).toHaveLength(1);

    act(() => {
      vi.advanceTimersByTime(5_100);
    });
    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("pauses the dismissal timer while a notification is read", () => {
    const harness = renderHook(() => useNotifications());
    let id = 0;

    act(() => {
      id = harness.current.notify({ tone: "info", title: "Heads up" });
    });
    act(() => {
      vi.advanceTimersByTime(2_000);
      harness.current.pause(id);
    });
    act(() => {
      vi.advanceTimersByTime(30_000);
    });
    expect(harness.current.notifications).toHaveLength(1);

    act(() => {
      harness.current.resume(id);
      vi.advanceTimersByTime(3_100);
    });
    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("caps the visible stack at three messages", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      for (let index = 0; index < 5; index += 1) {
        harness.current.notify({ title: `Message ${index}` });
      }
    });

    expect(harness.current.notifications.map((item) => item.title)).toEqual([
      "Message 2",
      "Message 3",
      "Message 4",
    ]);
    harness.unmount();
  });

  it("dismisses a notification on demand", () => {
    const harness = renderHook(() => useNotifications());
    let id = 0;

    act(() => {
      id = harness.current.notify({ tone: "error", title: "Failed" });
    });
    act(() => {
      harness.current.dismiss(id);
    });

    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });
});
