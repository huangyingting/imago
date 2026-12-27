import { act } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useViewNavigation } from "../../src/hooks/useViewNavigation";
import { renderHook } from "../harness";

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

  it("applies Back once although popstate and hashchange both fire", () => {
    window.history.replaceState(null, "", "#studio");
    let renders = 0;
    const hook = renderHook(() => {
      renders += 1;
      return useViewNavigation();
    });
    act(() => hook.current.setView("gallery", { q: "harbour" }));
    const params = hook.current.params;
    const before = renders;

    act(() => {
      window.history.replaceState(null, "", "#compare?run=abc");
      window.dispatchEvent(new PopStateEvent("popstate"));
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(hook.current.view).toBe("compare");
    expect(hook.current.params).toEqual({ run: "abc" });
    expect(renders).toBe(before + 1);

    act(() => {
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(renders).toBe(before + 1);
    expect(params).toEqual({ q: "harbour" });
    hook.unmount();
  });

  it("parses and updates deep-link query params with pushState and replaceState", () => {
    window.history.replaceState(null, "", "#gallery?q=portrait&img=img-42");
    const push = vi.spyOn(window.history, "pushState");
    const replace = vi.spyOn(window.history, "replaceState");
    const hook = renderHook(useViewNavigation);

    expect(hook.current.view).toBe("gallery");
    expect(hook.current.params).toEqual({ q: "portrait", img: "img-42" });

    // Replacing a filter param updates hash without growing history
    act(() => hook.current.updateParams({ q: "studio" }, { replace: true }));
    expect(window.location.hash).toBe("#gallery?q=studio&img=img-42");
    expect(replace).toHaveBeenCalled();

    // Pushing an image param adds a history entry so Back closes Lightbox
    act(() => hook.current.updateParams({ img: null }, { replace: true }));
    expect(window.location.hash).toBe("#gallery?q=studio");

    act(() => hook.current.updateParams({ img: "img-99" }, { replace: false }));
    expect(window.location.hash).toBe("#gallery?q=studio&img=img-99");
    expect(push.mock.calls.at(-1)?.[2]).toBe("#gallery?q=studio&img=img-99");

    // Simulated browser Back removes ?img=
    act(() => {
      window.history.replaceState(null, "", "#gallery?q=studio");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(hook.current.view).toBe("gallery");
    expect(hook.current.params).toEqual({ q: "studio" });

    hook.unmount();
  });
});
