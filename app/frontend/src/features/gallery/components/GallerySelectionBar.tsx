import { Download, LoaderCircle, Trash2, Wand2 } from "lucide-react";
import { Fragment, type RefObject } from "react";

import { useI18n } from "../../../i18n";

export interface GallerySelectionBarProps {
  selectedCount: number;
  loadedCount: number;
  maxBulkIds: number;
  confirmBulkDelete: boolean;
  bulkBusy: "delete" | "download" | null;
  bulkDeleteQuestionId: string;
  bulkDeleteKeepRef: RefObject<HTMLButtonElement | null>;
  bulkDeleteTriggerRef: RefObject<HTMLButtonElement | null>;
  onSelectLoaded: () => void;
  onClearSelection: () => void;
  onCancelBulkDelete: () => void;
  onConfirmBulkDelete: () => void;
  onRequestBulkDelete: (trigger: HTMLElement | null) => void;
  onBulkDownload: () => void;
  onSendToWorkflow?: () => void;
}

export function GallerySelectionBar({
  selectedCount,
  loadedCount,
  maxBulkIds,
  confirmBulkDelete,
  bulkBusy,
  bulkDeleteQuestionId,
  bulkDeleteKeepRef,
  bulkDeleteTriggerRef,
  onSelectLoaded,
  onClearSelection,
  onCancelBulkDelete,
  onConfirmBulkDelete,
  onRequestBulkDelete,
  onBulkDownload,
  onSendToWorkflow,
}: GallerySelectionBarProps) {
  const { locale, t } = useI18n();

  return (
    <div
      className="surface-dock gallery-selection"
      role="group"
      aria-label={t("Selection")}
      aria-keyshortcuts="Escape"
    >
      <span className="gallery-selection__count">
        {t("{count} selected", {
          count: selectedCount.toLocaleString(locale),
        })}
      </span>
      <button
        type="button"
        className="text-button"
        onClick={onSelectLoaded}
        disabled={loadedCount === 0}
      >
        {loadedCount > maxBulkIds
          ? t("Select first {count}", {
              count: maxBulkIds.toLocaleString(locale),
            })
          : t("Select loaded")}
      </button>
      <button
        type="button"
        className="text-button"
        onClick={onClearSelection}
        disabled={selectedCount === 0}
      >
        {t("Clear")}
      </button>
      <span className="gallery-selection__spacer" />
      {confirmBulkDelete ? (
        <Fragment key="bulk-delete-confirm">
          <span
            className="gallery-selection__confirm"
            id={bulkDeleteQuestionId}
          >
            {t("Move {count} to the trash?", {
              count: selectedCount.toLocaleString(locale),
            })}
          </span>
          <button
            type="button"
            className="button button--secondary button--small"
            onClick={onCancelBulkDelete}
            disabled={bulkBusy !== null}
            aria-describedby={bulkDeleteQuestionId}
            ref={bulkDeleteKeepRef}
          >
            {t("Keep")}
          </button>
          <button
            type="button"
            className="button button--danger button--small"
            onClick={onConfirmBulkDelete}
            disabled={bulkBusy !== null}
            aria-busy={bulkBusy === "delete"}
            aria-describedby={bulkDeleteQuestionId}
          >
            {bulkBusy === "delete" ? (
              <LoaderCircle size={14} className="spin" aria-hidden="true" />
            ) : (
              <Trash2 size={14} aria-hidden="true" />
            )}
            {t("Delete")}
          </button>
        </Fragment>
      ) : (
        <Fragment key="bulk-actions">
          {onSendToWorkflow && (
            <button
              type="button"
              className="button button--primary button--small"
              onClick={onSendToWorkflow}
              disabled={selectedCount === 0 || bulkBusy !== null}
            >
              <Wand2 size={14} aria-hidden="true" />
              {t("Run in Workflows")}
            </button>
          )}
          <button
            type="button"
            className="button button--secondary button--small"
            onClick={onBulkDownload}
            disabled={selectedCount === 0 || bulkBusy !== null}
            aria-busy={bulkBusy === "download"}
          >
            {bulkBusy === "download" ? (
              <LoaderCircle size={14} className="spin" aria-hidden="true" />
            ) : (
              <Download size={14} aria-hidden="true" />
            )}
            {t("Download")}
          </button>
          <button
            type="button"
            className="button button--danger-quiet button--small"
            onClick={(event) => onRequestBulkDelete(event.currentTarget)}
            disabled={selectedCount === 0 || bulkBusy !== null}
            ref={bulkDeleteTriggerRef}
          >
            <Trash2 size={14} aria-hidden="true" />
            {t("Delete")}
          </button>
        </Fragment>
      )}
    </div>
  );
}
