import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { STUDIO_DRAFT_DELAY_MS, useStudioDraft } from "../../src/features/studio/hooks/useStudioDraft";
import { STORAGE_KEYS } from "../../src/lib/storageKeys";
import { render, renderHook } from "../harness";
import { act } from "react";

beforeEach(() => {
  window.sessionStorage.clear();
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  window.sessionStorage.clear();
});

describe("Studio draft storage", () => {
  it("restores incomplete edits, explicit empty negatives, and signed adapters", () => {
    const notify = vi.fn();
    const trigger =
      "windowspy, spy shot, a woman undressing, window frame, at night/day";
    const draft = {
      recipeId: "saved-recipe",
      values: {
        prompt: "A quiet street",
        negativePrompt: "",
        cfg: "",
        loras: [{
          name: "styles/krea2-voyespy__v1.0.0.safetensors",
          strength: -0.75,
          triggers: [trigger],
        }],
      },
    };
    const first = renderHook(() => useStudioDraft(notify));
    act(() => first.current.saveDraft(draft));
    first.unmount();
    const restored = renderHook(() => useStudioDraft(notify));
    expect(restored.current.draft).toEqual(draft);
    expect(notify).not.toHaveBeenCalled();
    restored.unmount();
  });

  it("restores an uploaded structure reference", () => {
    const id = "e".repeat(32);
    const draft = {
      recipeId: "default",
      values: {
        structureControlMode: "fidelity",
        structureControlStrength: "0.9",
      },
      structureControl: {
        reference: {
          id,
          url: `/v1/identity-references/${id}`,
          thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
          width: 1200,
          height: 800,
        },
      },
      visualGuidance: {
        source: "off" as const,
        lastSource: "reference" as const,
        lastRelayMode: "fidelity" as const,
      },
    };
    window.sessionStorage.setItem(STORAGE_KEYS.studioDraft, JSON.stringify(draft));

    const harness = renderHook(() => useStudioDraft(vi.fn()));

    expect(harness.current.draft).toEqual(draft);
    harness.unmount();
  });

  it.each([
    "not json",
    JSON.stringify({ recipeId: "", values: { loras: [{ name: "x", strength: "bad" }] } }),
    JSON.stringify({ recipeId: "", values: { negativePrompt: null } }),
    JSON.stringify({
      recipeId: "",
      values: {},
      visualGuidance: {
        source: "hidden",
        lastSource: "reference",
        lastRelayMode: "fast",
      },
    }),
  ])("reports an unreadable saved draft rather than crashing: %s", (stored) => {
    window.sessionStorage.setItem(STORAGE_KEYS.studioDraft, stored);
    const notify = vi.fn();
    const harness = renderHook(() => useStudioDraft(notify));
    expect(harness.current.draft).toBeNull();
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ tone: "error" }));
    harness.unmount();
  });

  it("words the storage warning in the reader's language", () => {
    window.sessionStorage.setItem(STORAGE_KEYS.studioDraft, "{");
    const notify = vi.fn();
    function Probe() {
      useStudioDraft(notify);
      return null;
    }
    const harness = render(<Probe />, { locale: "zh-CN" });
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({
      title: "无法保存草稿",
      description: "浏览器无法恢复创作草稿。",
    }));
    harness.unmount();
  });

  it("keeps edits in memory and reports blocked persistence only once", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Storage blocked", "SecurityError");
    });
    const notify = vi.fn();
    const harness = renderHook(() => useStudioDraft(notify));
    const draft = { recipeId: "", values: { negativePrompt: "blur" } };
    act(() => harness.current.saveDraft(draft));
    act(() => vi.advanceTimersByTime(STUDIO_DRAFT_DELAY_MS));
    act(() => harness.current.saveDraft(draft));
    act(() => harness.current.flushDraft());
    expect(harness.current.draft).toEqual(draft);
    expect(notify).toHaveBeenCalledTimes(1);
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({
      description: expect.stringContaining("cannot survive a reload"),
    }));
    harness.unmount();
  });

  it("keeps 20 immediate edits out of parent renders and coalesces persistence", () => {
    const write = vi.spyOn(Storage.prototype, "setItem");
    const rendered = vi.fn();
    const notify = vi.fn();
    const harness = renderHook(() => {
      rendered();
      return useStudioDraft(notify);
    });
    rendered.mockClear();
    for (let index = 0; index < 20; index++) {
      act(() => harness.current.saveDraft({
        recipeId: "recipe", values: { prompt: `edit ${index}`, cfg: "" },
      }));
      expect(harness.current.draft?.values.prompt).toBe(`edit ${index}`);
      act(() => vi.advanceTimersByTime(10));
    }
    expect(rendered).not.toHaveBeenCalled();
    expect(write).not.toHaveBeenCalled();
    act(() => vi.advanceTimersByTime(STUDIO_DRAFT_DELAY_MS));
    expect(write).toHaveBeenCalledTimes(1);
    expect(JSON.parse(write.mock.calls[0][1])).toEqual({
      recipeId: "recipe", values: { prompt: "edit 19", cfg: "" },
    });
    harness.unmount();
    expect(write).toHaveBeenCalledTimes(1);
  });

  it.each(["pagehide", "navigation", "unmount"])("flushes the latest edit on %s", (event) => {
    const write = vi.spyOn(Storage.prototype, "setItem");
    const harness = renderHook(() => useStudioDraft(vi.fn()));
    const draft = { recipeId: "recipe", values: { prompt: "last edit" } };
    act(() => harness.current.saveDraft(draft));
    expect(write).not.toHaveBeenCalled();
    if (event === "unmount") harness.unmount();
    else act(() => {
      if (event === "pagehide") window.dispatchEvent(new Event("pagehide"));
      else harness.current.flushDraft();
    });
    expect(write).toHaveBeenCalledTimes(1);
    expect(JSON.parse(window.sessionStorage.getItem(STORAGE_KEYS.studioDraft)!)).toEqual(draft);
    act(() => vi.advanceTimersByTime(STUDIO_DRAFT_DELAY_MS * 2));
    expect(vi.getTimerCount()).toBe(0);
    expect(write).toHaveBeenCalledTimes(1);
    if (event !== "unmount") harness.unmount();
  });
});
