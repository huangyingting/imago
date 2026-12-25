import { useCallback, useEffect, useRef, useState } from "react";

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
}: SelectedRecordsOptions<T>): SelectedRecords<T> {
  const [records, setRecords] = useState<T[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedId, setSelectedId] = useState<string | null>(() => readStored(storageKey) || null);
  const [active, setActive] = useState<T | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const listVersion = useRef(0);
  // Local changes also bump listVersion; this counts only loads, so the
  // newest load (and only it) clears the loading flag.
  const latestLoad = useRef(0);
  const detailRequest = useRef(0);
  const fetchers = useRef({ list, detail });
  fetchers.current = { list, detail };
  const current = useRef({ records, selectedId });
  current.current = { records, selectedId };

  const select = useCallback((id: string | null) => {
    current.current.selectedId = id;
    setSelectedId(id);
    writeStored(storageKey, id);
  }, [storageKey]);

  const show = useCallback((record: T | null) => {
    detailRequest.current += 1;
    setActive(record);
  }, []);

  const loadList = useCallback(async (signal?: AbortSignal) => {
    const version = ++listVersion.current;
    const load = ++latestLoad.current;
    setLoading(true);
    try {
      const next = await fetchers.current.list(signal);
      if (signal?.aborted || version !== listVersion.current) return;
      setRecords(next);
      const selected = current.current.selectedId;
      // A selection deleted elsewhere is cleared.
      if (selected && !next.some((record) => record.id === selected)) select(null);
    } catch {
      // Keep the list on transient errors.
    } finally {
      // A superseded load leaves the flag to the newer one still in flight.
      if (!signal?.aborted && load === latestLoad.current) setLoading(false);
    }
  }, [select]);

  const loadDetail = useCallback(async (id: string, signal?: AbortSignal) => {
    const request = ++detailRequest.current;
    setDetailLoading(true);
    try {
      const record = await fetchers.current.detail(id, signal);
      if (signal?.aborted || request !== detailRequest.current) return;
      setActive(record);
    } catch {
      // A failed refresh keeps the record on screen; only a failed first load clears it.
      if (!signal?.aborted && request === detailRequest.current) {
        setActive((shown) => (shown?.id === id ? shown : null));
      }
    } finally {
      if (!signal?.aborted && request === detailRequest.current) setDetailLoading(false);
    }
  }, []);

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
    setRecords((previous) =>
      options?.first
        ? [record, ...previous.filter((item) => item.id !== record.id)]
        : previous.map((item) => (item.id === record.id ? record : item)),
    );
    if (current.current.selectedId === record.id) show(record);
  }, [show]);

  const remove = useCallback((id: string) => {
    listVersion.current += 1;
    const next = current.current.records.filter((record) => record.id !== id);
    current.current.records = next;
    setRecords(next);
    if (current.current.selectedId === id) select(null);
  }, [select]);

  return { records, loading, selectedId, select, active, detailLoading, show, refresh, upsert, remove };
}
