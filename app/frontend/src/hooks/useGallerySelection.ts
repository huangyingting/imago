import { useCallback, useEffect, useRef, useState } from "react";

/** The gallery's multi-select: which images are selected (at most
 * ``maxBulkIds``), the range anchor, the bulk-delete confirmation, and the
 * focus each hands back when it closes. */
export function useGallerySelection(maxBulkIds: number) {
  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<ReadonlySet<string>>(() => new Set());
  const [bulkBusy, setBulkBusy] = useState<"delete" | "download" | null>(null);
  const [confirmBulkDelete, setConfirmBulkDelete] = useState(false);
  const bulkDeleteKeepRef = useRef<HTMLButtonElement>(null);
  const bulkDeleteTriggerRef = useRef<HTMLButtonElement>(null);
  const selectionModeButtonRef = useRef<HTMLButtonElement>(null);
  const bulkDeleteOriginRef = useRef<HTMLElement | null>(null);
  const restoreBulkDeleteFocusRef = useRef(false);
  const focusAfterSelectionExitRef = useRef(false);
  const selectionModeRef = useRef(selectionMode);
  selectionModeRef.current = selectionMode;
  const selectedIdsRef = useRef<ReadonlySet<string>>(selectedIds);
  selectedIdsRef.current = selectedIds;
  const anchorRef = useRef<string | null>(null);

  const replaceSelection = useCallback((ids: Iterable<string>) => {
    const next = new Set<string>();
    for (const id of ids) {
      next.add(id);
      if (next.size === maxBulkIds) break;
    }
    selectedIdsRef.current = next;
    setSelectedIds(next);
  }, [maxBulkIds]);

  const exitSelection = useCallback((restoreFocus = false) => {
    if (restoreFocus) focusAfterSelectionExitRef.current = true;
    anchorRef.current = null;
    setConfirmBulkDelete(false);
    setSelectionMode(false);
    replaceSelection([]);
  }, [replaceSelection]);

  const requestBulkDelete = useCallback((origin?: HTMLElement | null) => {
    bulkDeleteOriginRef.current =
      origin
      ?? (document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null);
    setConfirmBulkDelete(true);
  }, []);

  const cancelBulkDelete = useCallback(() => {
    restoreBulkDeleteFocusRef.current = true;
    setConfirmBulkDelete(false);
  }, []);

  useEffect(() => {
    if (confirmBulkDelete) {
      bulkDeleteKeepRef.current?.focus({ preventScroll: true });
    } else if (restoreBulkDeleteFocusRef.current) {
      restoreBulkDeleteFocusRef.current = false;
      const origin = bulkDeleteOriginRef.current;
      if (origin?.isConnected) {
        origin.focus({ preventScroll: true });
      } else {
        bulkDeleteTriggerRef.current?.focus({ preventScroll: true });
      }
    }
  }, [confirmBulkDelete]);

  useEffect(() => {
    if (!selectionMode && focusAfterSelectionExitRef.current) {
      focusAfterSelectionExitRef.current = false;
      selectionModeButtonRef.current?.focus({ preventScroll: true });
    }
  }, [selectionMode]);

  return {
    selectionMode,
    setSelectionMode,
    selectedIds,
    setSelectedIds,
    bulkBusy,
    setBulkBusy,
    confirmBulkDelete,
    setConfirmBulkDelete,
    bulkDeleteKeepRef,
    bulkDeleteTriggerRef,
    selectionModeButtonRef,
    focusAfterSelectionExitRef,
    selectionModeRef,
    selectedIdsRef,
    anchorRef,
    replaceSelection,
    exitSelection,
    requestBulkDelete,
    cancelBulkDelete,
  };
}
