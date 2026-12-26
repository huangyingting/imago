import {
  Download,
  Ellipsis,
  LoaderCircle,
  PanelRightClose,
  PanelRightOpen,
  Pencil,
  RotateCcw,
  Trash2,
} from "lucide-react";
import type { FocusEvent, KeyboardEvent, RefObject } from "react";

import { useI18n } from "../../../i18n";
import type {
  ComparisonExportFormat,
  ComparisonOptions,
  ComparisonRun,
} from "../../../types/api";
import { IconButton } from "../../../ui";
import { protocolLabel, stateLabel } from "../domain";
import { ReviewSummaryLine } from "./ReviewSummaryLine";

export interface ComparisonToolbarProps {
  runLoading: boolean;
  displayedRun: ComparisonRun | null;
  displayedTarget: string | null;
  protocols: ComparisonOptions["protocols"];
  reviewOpen: boolean;
  reviewSaving: boolean;
  onToggleReview: () => void;
  runMenuRef: RefObject<HTMLDivElement | null>;
  runMenuButtonRef: RefObject<HTMLButtonElement | null>;
  runMenuOpen: boolean;
  onToggleRunMenu: () => void;
  onRunMenuBlur: (event: FocusEvent<HTMLElement>) => void;
  onRunMenuTriggerKeyDown: (event: KeyboardEvent<HTMLElement>) => void;
  exporting: ComparisonExportFormat | null;
  onDownloadExport: (format: ComparisonExportFormat) => void;
  onOpenRenameRun: () => void;
  onUseRunSettings: () => void;
  onOpenDeleteRun: () => void;
  sidebarOpen: boolean;
  sidebarToggleRef: RefObject<HTMLButtonElement | null>;
  onToggleSidebar: () => void;
}

export function ComparisonToolbar({
  runLoading,
  displayedRun,
  displayedTarget,
  protocols,
  reviewOpen,
  reviewSaving,
  onToggleReview,
  runMenuRef,
  runMenuButtonRef,
  runMenuOpen,
  onToggleRunMenu,
  onRunMenuBlur,
  onRunMenuTriggerKeyDown,
  exporting,
  onDownloadExport,
  onOpenRenameRun,
  onUseRunSettings,
  onOpenDeleteRun,
  sidebarOpen,
  sidebarToggleRef,
  onToggleSidebar,
}: ComparisonToolbarProps) {
  const { locale, t } = useI18n();

  return (
    <header className="comparison__toolbar">
      <div className="surface-row comparison__toolbar-leading">
        <div className="comparison__current grid gap-0.5 min-w-0 overflow-hidden">
          <strong className="u-truncate text-sm font-semibold">
            {runLoading
              ? t("Loading comparisons…")
              : (displayedRun?.name ?? t("Compare"))}
          </strong>
          {displayedRun && (
            <div
              className="comparison__toolbar-summary flex items-center gap-0 min-w-0 overflow-hidden text-muted font-mono text-2xs whitespace-nowrap"
              aria-label={t("Comparison summary")}
            >
              {displayedTarget && (
                <span className="comparison__toolbar-target flex-none min-w-0 max-w-[min(32vw,_360px)] overflow-hidden text-ellipsis">
                  {displayedTarget}
                </span>
              )}
              <span className="flex-none">
                {protocolLabel(displayedRun.protocol, protocols, locale, t)}
              </span>
              <span className="flex-none">
                {displayedRun.cases.length} {t("scenarios")}
              </span>
              <span className="flex-none">
                {displayedRun.width} × {displayedRun.height}
              </span>
              <span className="flex-none">
                {displayedRun.steps} {t("steps")}
              </span>
              <span
                className="flex-none data-[state=succeeded]:text-teal data-[state=failed]:text-hot data-[state=cancelled]:text-hot"
                data-state={displayedRun.progress.state}
              >
                {displayedRun.progress.completed}/{displayedRun.progress.total}
                {" · "}
                {stateLabel(displayedRun.progress.state, t)}
              </span>
              <ReviewSummaryLine summary={displayedRun.review_summary} compact />
            </div>
          )}
        </div>
      </div>
      <div className="comparison__toolbar-actions flex items-center flex-none gap-[5px]">
        {displayedRun && (
          <IconButton
            role="switch"
            label={t("Review")}
            active={reviewOpen}
            className="comparison-review-switch"
            aria-checked={reviewOpen}
            aria-controls="comparison-review-panel"
            disabled={reviewSaving}
            onClick={onToggleReview}
          >
            <Pencil size={17} aria-hidden="true" />
          </IconButton>
        )}
        {displayedRun && (
          <div
            className="relative"
            ref={runMenuRef}
            onBlur={onRunMenuBlur}
          >
            <IconButton
              ref={runMenuButtonRef}
              label={t("Manage comparison")}
              aria-expanded={runMenuOpen}
              aria-haspopup="menu"
              aria-controls="comparison-run-menu"
              onClick={onToggleRunMenu}
              onKeyDown={onRunMenuTriggerKeyDown}
            >
              <Ellipsis size={17} aria-hidden="true" />
            </IconButton>
            {runMenuOpen && (
              <div
                className="popover-menu top-[calc(100%_+_6px)] right-0 absolute min-w-[190px] max-w-[min(240px,_calc(100vw_-_16px))]"
                id="comparison-run-menu"
                role="menu"
              >
                {(["json", "markdown"] as ComparisonExportFormat[]).map(
                  (format) => (
                    <button
                      type="button"
                      role="menuitem"
                      className="popover-menu__item"
                      disabled={exporting !== null}
                      aria-busy={exporting === format}
                      onClick={() => onDownloadExport(format)}
                      key={format}
                    >
                      {exporting === format ? (
                        <LoaderCircle
                          className="spin"
                          size={15}
                          aria-hidden="true"
                        />
                      ) : (
                        <Download size={15} aria-hidden="true" />
                      )}
                      {format === "json"
                        ? t("Download JSON")
                        : t("Download Markdown")}
                    </button>
                  ),
                )}
                <button
                  type="button"
                  role="menuitem"
                  className="popover-menu__item"
                  onClick={onOpenRenameRun}
                >
                  <Pencil size={15} aria-hidden="true" />
                  {t("Rename comparison")}
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="popover-menu__item"
                  onClick={onUseRunSettings}
                >
                  <RotateCcw size={15} aria-hidden="true" />
                  {t("Use settings for new comparison")}
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="popover-menu__item popover-menu__item--danger"
                  disabled={
                    displayedRun.progress.state === "queued" ||
                    displayedRun.progress.state === "running"
                  }
                  onClick={onOpenDeleteRun}
                >
                  <Trash2 size={15} aria-hidden="true" />
                  {displayedRun.progress.state === "queued" ||
                  displayedRun.progress.state === "running"
                    ? t("Delete after completion")
                    : t("Delete comparison")}
                </button>
              </div>
            )}
          </div>
        )}
        <IconButton
          ref={sidebarToggleRef}
          label={
            sidebarOpen
              ? t("Close comparison sidebar")
              : t("Open comparison sidebar")
          }
          tooltipPlacement="left"
          aria-expanded={sidebarOpen}
          aria-controls="comparison-sidebar"
          onClick={onToggleSidebar}
        >
          {sidebarOpen ? (
            <PanelRightClose size={17} aria-hidden="true" />
          ) : (
            <PanelRightOpen size={17} aria-hidden="true" />
          )}
        </IconButton>
      </div>
    </header>
  );
}
