import { useCallback, useEffect, useRef, useState } from "react";

import { getActiveQueryClient } from "../lib/queryClient";
import { readStored, writeStored } from "../lib/storage";

interface SelectedRecordsOptions<T extends { id: string }> {
  /** The newest records. */
  list: (signal?: AbortSignal) => Promise<T[]>;
  /** One record in full. */
  detail: (id: string, signal?: AbortSignal) => Promise<T>;
  /** Remembers the selection across visits. */
  storageKey: string;
  /** Select the newest record whenever nothing is selected. */
  autoSelect: boolean;
  /** Optional TanStack Query key for instant list hydration & write-through caching. */
  listKey?: readonly unknown[];
  /** Optional TanStack Query key builder for instant detail hydration & write-through caching. */
  detailKey?: (id: string) => readonly unknown[];
}

export interface SelectedRecords<T extends { id: string }> {
  records: T[];
  loading: boolean;
  selectedId: string | null;
  select: (id: string | null) => void;
  /** The selected record in full, once loaded. */
  active: T | null;
  detailLoading: boolean;
  /** Show ``record`` as the selected one's detail without reloading it. */
  show: (record: T | null) => void;
  /** Reload the list and (when ``targetId`` is absent or matches selection) the selected record. */
  refresh: (targetId?: string | null) => void;
  /** Put a created or changed record in the list (first, when ``first``). */
  upsert: (record: T, options?: { first?: boolean }) => void;
  remove: (id: string) => void;
}

/**
 * A server-side list with one selected record shown in full (Chat Edit
 * sessions, workflow runs). Replies are ordered: a list reply that started
 * before a newer load or a local change is dropped, so it cannot undo a
 * record just created or deleted, and only the latest detail reply shows.
 */
export function useSelectedRecords<T extends { id: string }>({
  list,
  detail,
  storageKey,
  autoSelect,
  listKey,
  detailKey,
}: SelectedRecordsOptions<T>): SelectedRecords<T> {
  const cachedInitialList = listKey
    ? getActiveQueryClient().getQueryData<T[]>(listKey)
    : undefined;
  const [selectedId, setSelectedId] = useState<string | null>(() => readStored(storageKey) || null);
  const [records, setRecords] = useState<T[]>(() => cachedInitialList ?? []);
  const [loading, setLoading] = useState(() => cachedInitialList === undefined);
  const [active, setActive] = useState<T | null>(() =>
    selectedId && detailKey
      ? getActiveQueryClient().getQueryData<T>(detailKey(selectedId)) ?? null
      : null,
  );
  const [detailLoading, setDetailLoading] = useState(false);
  const listVersion = useRef(0);
  // Local changes also bump listVersion; this counts only loads, so the
  // newest load (and only it) clears the loading flag.
  const latestLoad = useRef(0);
  const detailRequest = useRef(0);
  const fetchers = useRef({ list, detail, listKey, detailKey });
  fetchers.current = { list, detail, listKey, detailKey };
  const current = useRef({ records, selectedId });
  current.current = { records, selectedId };

  const writeListCache = useCallback((next: T[]) => {
    const key = fetchers.current.listKey;
    if (key) {
      getActiveQueryClient().setQueryData(key, next);
    }
  }, []);

  const writeDetailCache = useCallback((record: T) => {
    const keyFn = fetchers.current.detailKey;
    if (keyFn) {
      getActiveQueryClient().setQueryData(keyFn(record.id), record);
    }
  }, []);

  const select = useCallback((id: string | null) => {
    current.current.selectedId = id;
    setSelectedId(id);
    writeStored(storageKey, id);
    if (id && fetchers.current.detailKey) {
      const cached = getActiveQueryClient().getQueryData<T>(
        fetchers.current.detailKey(id),
      );
      if (cached) {
        setActive(cached);
      }
    }
  }, [storageKey]);

  const show = useCallback((record: T | null) => {
    detailRequest.current += 1;
    setActive(record);
    if (record) {
      writeDetailCache(record);
    }
  }, [writeDetailCache]);

  const loadList = useCallback(async (signal?: AbortSignal) => {
    const version = ++listVersion.current;
    const load = ++latestLoad.current;
    if (current.current.records.length === 0) {
      setLoading(true);
    }
    try {
      const next = await fetchers.current.list(signal);
      if (signal?.aborted || version !== listVersion.current) return;
      setRecords(next);
      writeListCache(next);
      const selected = current.current.selectedId;
      // A selection deleted elsewhere is cleared.
      if (selected && !next.some((record) => record.id === selected)) select(null);
    } catch {
      // Keep the list on transient errors.
    } finally {
      // A superseded load leaves the flag to the newer one still in flight.
      if (!signal?.aborted && load === latestLoad.current) setLoading(false);
    }
  }, [select, writeListCache]);

  const loadDetail = useCallback(async (id: string, signal?: AbortSignal) => {
    const request = ++detailRequest.current;
    const cached = fetchers.current.detailKey
      ? getActiveQueryClient().getQueryData<T>(fetchers.current.detailKey(id))
      : undefined;
    if (cached) {
      setActive((shown) => (shown?.id === id ? shown : cached));
    } else {
      setDetailLoading(true);
    }
    try {
      const record = await fetchers.current.detail(id, signal);
      if (signal?.aborted || request !== detailRequest.current) return;
      setActive(record);
      writeDetailCache(record);
    } catch {
      // A failed refresh keeps the record on screen; only a failed first load clears it.
      if (!signal?.aborted && request === detailRequest.current) {
        setActive((shown) => (shown?.id === id ? shown : null));
      }
    } finally {
      if (!signal?.aborted && request === detailRequest.current) setDetailLoading(false);
    }
  }, [writeDetailCache]);

  useEffect(() => {
    const controller = new AbortController();
    void loadList(controller.signal);
    return () => controller.abort();
  }, [loadList]);

  useEffect(() => {
    if (autoSelect && !selectedId && records.length > 0) select(records[0].id);
  }, [autoSelect, selectedId, records, select]);

  useEffect(() => {
    if (!selectedId) {
      show(null);
      return;
    }
    const controller = new AbortController();
    void loadDetail(selectedId, controller.signal);
    return () => controller.abort();
  }, [selectedId, loadDetail, show]);

  const refresh = useCallback((targetId?: string | null) => {
    void loadList();
    const selected = current.current.selectedId;
    if (selected && (!targetId || targetId === selected)) {
      void loadDetail(selected);
    }
  }, [loadList, loadDetail]);

  const upsert = useCallback((record: T, options?: { first?: boolean }) => {
    listVersion.current += 1;
    setRecords((previous) => {
      const next = options?.first
        ? [record, ...previous.filter((item) => item.id !== record.id)]
        : previous.map((item) => (item.id === record.id ? record : item));
      writeListCache(next);
      return next;
    });
    writeDetailCache(record);
    if (current.current.selectedId === record.id) show(record);
  }, [show, writeDetailCache, writeListCache]);

  const remove = useCallback((id: string) => {
    listVersion.current += 1;
    const next = current.current.records.filter((record) => record.id !== id);
    current.current.records = next;
    setRecords(next);
    writeListCache(next);
    if (fetchers.current.detailKey) {
      getActiveQueryClient().removeQueries({
        queryKey: fetchers.current.detailKey(id),
        exact: true,
      });
    }
    if (current.current.selectedId === id) select(null);
  }, [select, writeListCache]);

  return { records, loading, selectedId, select, active, detailLoading, show, refresh, upsert, remove };
}
