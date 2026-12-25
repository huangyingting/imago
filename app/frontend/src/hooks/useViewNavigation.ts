import { useCallback, useEffect, useRef, useState } from "react";

import type { ViewId } from "../types/api";
import { readStored, writeStored } from "../lib/storage";
import { STORAGE_KEYS } from "../lib/storageKeys";

const STORAGE_KEY = STORAGE_KEYS.view;
const VIEWS = new Set<ViewId>([
  "studio",
  "edit",
  "workflows",
  "gallery",
  "compare",
]);

export type RouteParams = Record<string, string>;
export type RouteParamPatch = Record<string, string | null | undefined>;

export interface RouteLocation {
  view: ViewId;
  params: RouteParams;
}

function parseHash(): { view: ViewId | null; params: RouteParams } {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const queryIndex = raw.indexOf("?");
  const viewPart = queryIndex >= 0 ? raw.slice(0, queryIndex) : raw;
  const queryPart = queryIndex >= 0 ? raw.slice(queryIndex + 1) : "";
  const view = VIEWS.has(viewPart as ViewId) ? (viewPart as ViewId) : null;
  const params: RouteParams = {};
  if (queryPart) {
    const search = new URLSearchParams(queryPart);
    search.forEach((value, key) => {
      const trimmed = value.trim();
      if (key && trimmed) {
        params[key] = trimmed;
      }
    });
  }
  return { view, params };
}

/** The hash for a view and its already-cleaned params. */
function formatRouteHash(view: ViewId, params: RouteParams): string {
  const qs = new URLSearchParams(params).toString();
  return qs ? `#${view}?${qs}` : `#${view}`;
}

function cleanParams(params?: RouteParamPatch | null): RouteParams {
  const out: RouteParams = {};
  if (!params) {
    return out;
  }
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value.trim() !== "") {
      out[key] = value.trim();
    }
  }
  return out;
}

function paramsEqual(a: RouteParams, b: RouteParams): boolean {
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) {
    return false;
  }
  return keysA.every((key) => a[key] === b[key]);
}

function initialLocation(): RouteLocation {
  const parsed = parseHash();
  if (parsed.view) {
    return { view: parsed.view, params: parsed.params };
  }
  const saved = readStored(STORAGE_KEY);
  const view = saved && VIEWS.has(saved as ViewId) ? (saved as ViewId) : "studio";
  return { view, params: {} };
}

export function useViewNavigation() {
  const [location, setLocation] = useState<RouteLocation>(initialLocation);
  const locationRef = useRef(location);
  locationRef.current = location;

  const setView = useCallback((next: ViewId, nextParams?: RouteParamPatch) => {
    const current = locationRef.current;
    const cleaned = cleanParams(nextParams);
    const hash = formatRouteHash(next, cleaned);
    if (next === current.view && paramsEqual(cleaned, current.params)) {
      if (window.location.hash !== hash) {
        window.history.replaceState(null, "", hash);
      }
      return;
    }
    const updated: RouteLocation = { view: next, params: cleaned };
    locationRef.current = updated;
    setLocation(updated);
    window.history.pushState(null, "", hash);
    writeStored(STORAGE_KEY, next);
  }, []);

  const updateParams = useCallback(
    (patch: RouteParamPatch, options?: { replace?: boolean }) => {
      const current = locationRef.current;
      const merged: RouteParams = { ...current.params };
      for (const [key, value] of Object.entries(patch)) {
        if (value === null || value === undefined || value.trim() === "") {
          delete merged[key];
        } else {
          merged[key] = value.trim();
        }
      }
      if (paramsEqual(merged, current.params)) {
        return;
      }
      const updated: RouteLocation = { view: current.view, params: merged };
      const hash = formatRouteHash(current.view, merged);
      locationRef.current = updated;
      setLocation(updated);
      if (options?.replace === false) {
        window.history.pushState(null, "", hash);
      } else {
        window.history.replaceState(null, "", hash);
      }
    },
    [],
  );

  useEffect(() => {
    const handleLocationChange = () => {
      const parsed = parseHash();
      if (parsed.view) {
        const current = locationRef.current;
        // Back/Forward fires both popstate and hashchange; the second one
        // finds the location already applied.
        if (parsed.view === current.view && paramsEqual(parsed.params, current.params)) {
          return;
        }
        const updated: RouteLocation = {
          view: parsed.view,
          params: parsed.params,
        };
        locationRef.current = updated;
        setLocation(updated);
        writeStored(STORAGE_KEY, parsed.view);
      } else {
        const current = locationRef.current;
        window.history.replaceState(
          null,
          "",
          formatRouteHash(current.view, current.params),
        );
      }
    };
    window.addEventListener("hashchange", handleLocationChange);
    window.addEventListener("popstate", handleLocationChange);
    const parsed = parseHash();
    if (!parsed.view) {
      const current = locationRef.current;
      window.history.replaceState(
        null,
        "",
        formatRouteHash(current.view, current.params),
      );
    }
    return () => {
      window.removeEventListener("hashchange", handleLocationChange);
      window.removeEventListener("popstate", handleLocationChange);
    };
  }, []);

  return {
    view: location.view,
    params: location.params,
    setView,
    updateParams,
  };
}
