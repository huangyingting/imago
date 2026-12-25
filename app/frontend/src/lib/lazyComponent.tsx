import { useEffect, useState, type ComponentType } from "react";

export interface LazyComponent<P extends object> {
  /** Renders nothing until the module has loaded, then the component. */
  Component: ComponentType<P>;
  /** Start (or join) the load; resolves once the component renders synchronously. */
  preload: () => Promise<ComponentType<P>>;
}

/**
 * Split a rarely opened component into its own chunk.
 *
 * Unlike ``React.lazy`` it needs no Suspense boundary and, once loaded
 * (for instance by an idle-time ``preload``), renders on the first pass, so
 * opening it later never flashes or defers focus handling by a tick.
 */
export function lazyComponent<P extends object>(
  load: () => Promise<ComponentType<P>>,
): LazyComponent<P> {
  let loaded: ComponentType<P> | null = null;
  let pending: Promise<ComponentType<P>> | null = null;

  const preload = () => {
    pending ??= load().then(
      (component) => {
        loaded = component;
        return component;
      },
      (error: unknown) => {
        pending = null;
        throw error;
      },
    );
    return pending;
  };

  function Lazy(props: P) {
    const [Component, setComponent] = useState<ComponentType<P> | null>(
      () => loaded,
    );
    useEffect(() => {
      if (Component) return undefined;
      let live = true;
      preload().then(
        (component) => {
          if (live) setComponent(() => component);
        },
        (error: unknown) => {
          console.error("Could not load a Studio component", error);
        },
      );
      return () => {
        live = false;
      };
    }, [Component]);
    return Component ? <Component {...props} /> : null;
  }

  return { Component: Lazy, preload };
}
