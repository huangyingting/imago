import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useViewNavigation } from "../src/hooks/useViewNavigation";
import { renderHook } from "./harness";

afterEach(() => {
  window.history.replaceState(null, "", "#studio");
});

describe("useViewNavigation", () => {
  it("adds workspace changes to history and restores popstate locations", () => {
    window.history.replaceState(null, "", "#studio");
    const push = vi.spyOn(window.history, "pushState");
    const hook = renderHook(useViewNavigation);

    act(() => hook.current.setView("gallery"));
    act(() => hook.current.setView("compare"));
    expect(window.location.hash).toBe("#compare");
    expect(push.mock.calls.map((call) => call[2])).toEqual([
      "#gallery",
      "#compare",
    ]);

    act(() => {
      window.history.replaceState(null, "", "#gallery");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });

    expect(hook.current.view).toBe("gallery");
    hook.unmount();
  });
});
