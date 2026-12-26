import { Download, Trash2, Wand2 } from "lucide-react";
import { Fragment, type RefObject } from "react";

import { useI18n } from "../../../i18n";
import { Button } from "../../../ui";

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
      className="gallery-selection surface-dock z-[calc(var(--z-chrome)+5)] animate-[browser-panel-up_0.2s_var(--ease-out-expo)] bottom-5 left-[calc(50%_+_var(--rail-w)_/_2)] -translate-x-1/2 max-tablet:left-[50%] max-tablet:bottom-[70px] flex items-center gap-2.5 flex-wrap fixed w-[min(760px,_calc(100vw_-_var(--rail-w)_-_32px))] max-w-[calc(100vw_-_24px)] py-2.5 px-3.5 mb-0 border-accent-line max-tablet:w-[calc(100vw_-_20px)] max-tablet:py-2 max-tablet:px-3"
      role="group"
      aria-label={t("Selection")}
      aria-keyshortcuts="Escape"
    >
      <span className="gallery-selection__count text-sm font-semibold">
        {t("{count} selected", {
          count: selectedCount.toLocaleString(locale),
        })}
      </span>
      <Button
        variant="text"
        onClick={onSelectLoaded}
        disabled={loadedCount === 0}
      >
        {loadedCount > maxBulkIds
          ? t("Select first {count}", {
              count: maxBulkIds.toLocaleString(locale),
            })
          : t("Select loaded")}
      </Button>
      <Button
        variant="text"
        onClick={onClearSelection}
        disabled={selectedCount === 0}
      >
        {t("Clear")}
      </Button>
      <span className="flex-1" />
      {confirmBulkDelete ? (
        <Fragment key="bulk-delete-confirm">
          <span
            className="gallery-selection__confirm text-sm text-ink-soft"
            id={bulkDeleteQuestionId}
          >
            {t("Move {count} to the trash?", {
              count: selectedCount.toLocaleString(locale),
            })}
          </span>
          <Button
            variant="secondary"
            size="small"
            onClick={onCancelBulkDelete}
            disabled={bulkBusy !== null}
            aria-describedby={bulkDeleteQuestionId}
            ref={bulkDeleteKeepRef}
          >
            {t("Keep")}
          </Button>
          <Button
            variant="danger"
            size="small"
            busy={bulkBusy === "delete"}
            disabled={bulkBusy !== null}
            icon={<Trash2 size={14} aria-hidden="true" />}
            onClick={onConfirmBulkDelete}
            aria-describedby={bulkDeleteQuestionId}
          >
            {t("Delete")}
          </Button>
        </Fragment>
      ) : (
        <Fragment key="bulk-actions">
          {onSendToWorkflow && (
            <Button
              variant="primary"
              size="small"
              icon={<Wand2 size={14} aria-hidden="true" />}
              onClick={onSendToWorkflow}
              disabled={selectedCount === 0 || bulkBusy !== null}
            >
              {t("Run in Workflows")}
            </Button>
          )}
          <Button
            variant="secondary"
            size="small"
            busy={bulkBusy === "download"}
            disabled={selectedCount === 0 || bulkBusy !== null}
            icon={<Download size={14} aria-hidden="true" />}
            onClick={onBulkDownload}
          >
            {t("Download")}
          </Button>
          <Button
            variant="danger-quiet"
            size="small"
            icon={<Trash2 size={14} aria-hidden="true" />}
            onClick={(event) => onRequestBulkDelete(event.currentTarget)}
            disabled={selectedCount === 0 || bulkBusy !== null}
            ref={bulkDeleteTriggerRef}
          >
            {t("Delete")}
          </Button>
        </Fragment>
      )}
    </div>
  );
}
