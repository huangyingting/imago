import { act } from "react";
import { createRoot, type Root } from "react-dom/client";

declare global {
  // eslint-disable-next-line no-var
  var IS_REACT_ACT_ENVIRONMENT: boolean;
}

export interface HookHarness<T> {
  readonly current: T;
  rerender: () => void;
  unmount: () => void;
}

/**
 * Minimal hook harness: renders a probe component and exposes the hook's
 * latest return value without pulling in a testing library.
 */
export function renderHook<T>(hook: () => T): HookHarness<T> {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  const container = document.createElement("div");
  document.body.append(container);
  let root: Root | null = null;
  const box: { current: T } = { current: undefined as T };

  function Probe() {
    box.current = hook();
    return null;
  }

  act(() => {
    root = createRoot(container);
    root.render(<Probe />);
  });

  return {
    get current() {
      return box.current;
    },
    rerender() {
      act(() => {
        root?.render(<Probe />);
      });
    },
    unmount() {
      act(() => {
        root?.unmount();
      });
      container.remove();
    },
  };
}
