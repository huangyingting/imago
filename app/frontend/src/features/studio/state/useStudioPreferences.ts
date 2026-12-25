import { useCallback, useRef, useState } from "react";
import { studioPreferenceKey } from "../../../lib/storageKeys";

type Update = (current: Set<string>) => Set<string>;

function read(key: string): Set<string> {
  if (typeof window === "undefined") return new Set();
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === null) return new Set();
    const values: unknown = JSON.parse(raw);
    return new Set(Array.isArray(values) && values.every((value) => typeof value === "string") ? values : []);
  } catch (error) {
    if (!(error instanceof DOMException || error instanceof SyntaxError)) throw error;
    return new Set();
  }
}

function write(key: string, values: Set<string>): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify([...values]));
  } catch (error) {
    if (!(error instanceof DOMException)) throw error;
  }
}

export function useStudioPreferences(id: string): [Set<string>, (update: Update) => void] {
  const key = studioPreferenceKey(id);
  const [state, setState] = useState(() => ({ key, values: read(key) }));
  const ref = useRef(state);
  if (ref.current.key !== key) ref.current = { key, values: read(key) };
  const update = useCallback((change: Update) => {
    const current = ref.current.key === key ? ref.current.values : read(key);
    const values = change(current);
    if (values.size === current.size && [...values].every((value) => current.has(value))) return;
    ref.current = { key, values };
    setState(ref.current);
    write(key, values);
  }, [key]);
  return [ref.current.values, update];
}

export function useStudioDisclosure(id: string): [boolean, (value: boolean) => void] {
  const [values, update] = useStudioPreferences(`disclosure:${id}`);
  const set = useCallback((value: boolean) => {
    update((current) => {
      const next = new Set(current);
      if (value) next.add("open");
      else next.delete("open");
      return next;
    });
  }, [update]);
  return [values.has("open"), set];
}
