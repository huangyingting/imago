import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useTheme } from "../../src/hooks/useTheme";
import { STORAGE_KEYS } from "../../src/lib/storageKeys";
import { renderHook } from "../harness";

describe("theme preference", () => {
  let listener: ((event: MediaQueryListEvent) => void) | null;

  beforeEach(() => {
    listener = null;
    window.localStorage.removeItem(STORAGE_KEYS.theme);
    vi.stubGlobal("matchMedia", () => ({
      matches: false,
      media: "(prefers-color-scheme: light)",
      onchange: null,
      addEventListener: (
        type: string,
        callback: (event: MediaQueryListEvent) => void,
      ) => {
        if (type === "change") listener = callback;
      },
      removeEventListener: (
        type: string,
        callback: (event: MediaQueryListEvent) => void,
      ) => {
        if (type === "change" && listener === callback) listener = null;
      },
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
  });

  afterEach(() => {
    window.localStorage.removeItem(STORAGE_KEYS.theme);
    vi.unstubAllGlobals();
  });

  it("stops following the system after an explicit user choice", () => {
    const harness = renderHook(useTheme);
    expect(harness.current.theme).toBe("dark");
    expect(listener).not.toBeNull();

    act(() => harness.current.toggleTheme());
    expect(harness.current.theme).toBe("light");
    expect(window.localStorage.getItem(STORAGE_KEYS.theme)).toBe("light");
    expect(listener).toBeNull();

    act(() => {
      listener?.({ matches: false } as MediaQueryListEvent);
    });
    expect(harness.current.theme).toBe("light");
    harness.unmount();
  });
});
