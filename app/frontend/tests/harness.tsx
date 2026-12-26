import { QueryClientProvider } from "@tanstack/react-query";
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";

import {
  I18nProvider,
  type Locale,
} from "../src/i18n";
import {
  createAppQueryClient,
  setActiveQueryClient,
} from "../src/lib/queryClient";
import { resetWorkspaceStore } from "../src/state/workspaceStore";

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
  const queryClient = createAppQueryClient({ testing: true });
  const restoreQueryClient = setActiveQueryClient(queryClient);
  let root: Root | null = null;
  const box: { current: T } = { current: undefined as T };

  function Probe() {
    box.current = hook();
    return null;
  }

  act(() => {
    root = createRoot(container);
    root.render(
      <QueryClientProvider client={queryClient}>
        <I18nProvider initialLocale="en-US" persist={false}>
          <Probe />
        </I18nProvider>
      </QueryClientProvider>,
    );
  });

  return {
    get current() {
      return box.current;
    },
    rerender() {
      act(() => {
        root?.render(
          <QueryClientProvider client={queryClient}>
            <I18nProvider initialLocale="en-US" persist={false}>
              <Probe />
            </I18nProvider>
          </QueryClientProvider>,
        );
      });
    },
    unmount() {
      act(() => {
        root?.unmount();
      });
      queryClient.clear();
      restoreQueryClient();
      resetWorkspaceStore();
      container.remove();
    },
  };
}

export interface RenderHarness {
  readonly container: HTMLElement;
  act: (fn: () => void | Promise<void>) => Promise<void>;
  unmount: () => void;
}

interface RenderOptions {
  /** Null exercises the production stored/default locale selection. */
  locale?: Locale | null;
  persist?: boolean;
}

/**
 * Renders a real element into the document so pointer and keyboard events can
 * be dispatched against it.
 */
export function render(
  element: ReactNode,
  { locale = "en-US", persist = false }: RenderOptions = {},
): RenderHarness {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  const container = document.createElement("div");
  document.body.append(container);
  const queryClient = createAppQueryClient({ testing: true });
  const restoreQueryClient = setActiveQueryClient(queryClient);
  let root: Root | null = null;

  act(() => {
    root = createRoot(container);
    root.render(
      <QueryClientProvider client={queryClient}>
        <I18nProvider
          initialLocale={locale ?? undefined}
          persist={persist}
        >
          {element}
        </I18nProvider>
      </QueryClientProvider>,
    );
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
      queryClient.clear();
      restoreQueryClient();
      resetWorkspaceStore();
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
