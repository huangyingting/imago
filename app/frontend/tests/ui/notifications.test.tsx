import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useNotifications } from "../../src/hooks/useNotifications";
import { renderHook } from "../harness";

describe("useNotifications", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("updates a keyed notification in place instead of stacking", () => {
    const harness = renderHook(() => useNotifications());
    let firstId = 0;
    let replacementId = 0;

    act(() => {
      firstId = harness.current.notify({
        key: "job:1",
        tone: "progress",
        title: "Generating",
      });
    });
    act(() => {
      replacementId = harness.current.notify({
        key: "job:1",
        tone: "success",
        title: "Image ready",
        description: "a quiet street",
      });
      // The same id keeps the toast element mounted across phases.
      expect(replacementId).toBe(firstId);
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

  it("retains phase priority while an unrelated notification is visible", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({
        key: "job:first",
        priority: 2,
        tone: "success",
        title: "First image ready",
      });
      harness.current.notify({
        key: "job:second",
        priority: 1,
        tone: "progress",
        title: "Generating second image",
      });
      harness.current.notify({
        key: "job:first",
        priority: 0,
        tone: "info",
        title: "First image queued",
      });
    });

    expect(harness.current.notifications).toHaveLength(2);
    expect(harness.current.notifications.map((item) => item.title)).toEqual([
      "First image ready",
      "Generating second image",
    ]);

    act(() => {
      harness.current.notify({
        key: "job:first",
        priority: 3,
        tone: "success",
        title: "First image saved",
      });
    });
    expect(harness.current.notifications.map((item) => item.title)).toEqual([
      "First image saved",
      "Generating second image",
    ]);
    harness.unmount();
  });

  it("auto-dismisses progress notifications", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({ tone: "progress", title: "Generating" });
    });
    act(() => {
      vi.advanceTimersByTime(8_100);
    });

    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("re-arms the timer when a progress message resolves into a result", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({ key: "job:1", tone: "progress", title: "Generating" });
    });
    act(() => {
      vi.advanceTimersByTime(4_000);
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

  it("collapses into a dot before it disappears", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({
        tone: "success",
        title: "Image ready",
      });
      vi.advanceTimersByTime(4_349);
    });
    expect(harness.current.notifications[0].closing).toBe(false);

    act(() => {
      vi.advanceTimersByTime(1);
    });
    expect(harness.current.notifications[0].closing).toBe(true);

    act(() => {
      vi.advanceTimersByTime(650);
    });
    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("uses a timed default when a non-positive duration is requested", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({
        tone: "info",
        title: "Heads up",
        duration: 0,
      });
    });
    act(() => {
      vi.advanceTimersByTime(5_100);
    });

    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("stacks up to three concurrent notifications and evicts oldest beyond cap", () => {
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

  it("cancels timers when a keyed notification is replaced", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({
        key: "job:replace",
        title: "Short lived",
        duration: 1_000,
      });
      vi.advanceTimersByTime(500);
      harness.current.notify({
        key: "job:replace",
        title: "Replacement",
        duration: 5_000,
      });
      vi.advanceTimersByTime(600);
    });

    expect(harness.current.notifications.map((item) => item.title)).toEqual(
      ["Replacement"],
    );
    harness.unmount();
  });

  it("pauses and resumes auto-dismiss timers on hover or focus", () => {
    const harness = renderHook(() => useNotifications());
    let id = 0;

    act(() => {
      id = harness.current.notify({
        title: "Keep reading",
        duration: 4_000,
      });
      vi.advanceTimersByTime(2_000);
      harness.current.pause(id);
      vi.advanceTimersByTime(10_000);
    });
    expect(harness.current.notifications).toHaveLength(1);

    act(() => {
      harness.current.resume(id);
      vi.advanceTimersByTime(2_100);
    });
    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("keeps a hovered toast paused through keyed updates", () => {
    const harness = renderHook(() => useNotifications());
    let id = 0;

    act(() => {
      id = harness.current.notify({
        key: "comparison:1",
        tone: "progress",
        title: "1 of 4 prompts rendered",
      });
      harness.current.pause(id);
    });
    act(() => {
      harness.current.notify({
        key: "comparison:1",
        priority: 4,
        tone: "progress",
        title: "2 of 4 prompts rendered",
      });
      vi.advanceTimersByTime(30_000);
    });
    expect(harness.current.notifications).toHaveLength(1);
    expect(harness.current.notifications[0]).toMatchObject({
      id,
      title: "2 of 4 prompts rendered",
      revision: 1,
      closing: false,
    });

    act(() => {
      harness.current.resume(id);
      vi.advanceTimersByTime(8_100);
    });
    expect(harness.current.notifications).toHaveLength(0);
    harness.unmount();
  });

  it("starts a new toast for a key whose earlier toast was dismissed", () => {
    const harness = renderHook(() => useNotifications());
    let firstId = 0;
    let secondId = 0;

    act(() => {
      firstId = harness.current.notify({ key: "job:2", title: "Generating" });
    });
    act(() => {
      harness.current.dismiss(firstId);
    });
    act(() => {
      secondId = harness.current.notify({ key: "job:2", title: "Image ready" });
    });
    expect(secondId).not.toBe(firstId);
    expect(harness.current.notifications.map((item) => item.revision)).toEqual([0]);
    harness.unmount();
  });

  it("auto-dismisses warning notifications after 7 seconds", () => {
    const harness = renderHook(() => useNotifications());

    act(() => {
      harness.current.notify({ tone: "warning", title: "Disk nearly full" });
    });
    expect(harness.current.notifications[0].tone).toBe("warning");
    act(() => {
      vi.advanceTimersByTime(6_200);
    });
    expect(harness.current.notifications).toHaveLength(1);
    act(() => {
      vi.advanceTimersByTime(900);
    });
    expect(harness.current.notifications).toHaveLength(0);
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
