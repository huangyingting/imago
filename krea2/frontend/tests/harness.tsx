import { act, type ReactNode } from "react";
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

export interface RenderHarness {
  readonly container: HTMLElement;
  act: (fn: () => void | Promise<void>) => Promise<void>;
  unmount: () => void;
}

/**
 * Renders a real element into the document so pointer and keyboard events can
 * be dispatched against it.
 */
export function render(element: ReactNode): RenderHarness {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  const container = document.createElement("div");
  document.body.append(container);
  let root: Root | null = null;

  act(() => {
    root = createRoot(container);
    root.render(element);
  });

  return {
    container,
    async act(fn) {
      await act(async () => {
        await fn();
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

/**
 * Overlays portal to the body to escape the animated view wrapper, so dialog
 * queries have to run against the document rather than the mount container.
 */
export function overlay(): HTMLElement {
  return document.body;
}
