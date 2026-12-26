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
import { Tooltip } from "../../../ui";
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
        <div className="comparison__current">
          <strong className="u-truncate">
            {runLoading
              ? t("Loading comparisons…")
              : (displayedRun?.name ?? t("Compare"))}
          </strong>
          {displayedRun && (
            <div
              className="comparison__toolbar-summary"
              aria-label={t("Comparison summary")}
            >
              {displayedTarget && (
                <span className="comparison__toolbar-target">
                  {displayedTarget}
                </span>
              )}
              <span>
                {protocolLabel(displayedRun.protocol, protocols, locale, t)}
              </span>
              <span>
                {displayedRun.cases.length} {t("scenarios")}
              </span>
              <span>
                {displayedRun.width} × {displayedRun.height}
              </span>
              <span>
                {displayedRun.steps} {t("steps")}
              </span>
              <span data-state={displayedRun.progress.state}>
                {displayedRun.progress.completed}/{displayedRun.progress.total}
                {" · "}
                {stateLabel(displayedRun.progress.state, t)}
              </span>
              <ReviewSummaryLine summary={displayedRun.review_summary} compact />
            </div>
          )}
        </div>
      </div>
      <div className="comparison__toolbar-actions">
        {displayedRun && (
          <Tooltip label={t("Review")} placement="bottom">
            <button
              type="button"
              role="switch"
              className={`icon-button comparison-review-switch${
                reviewOpen ? " is-active" : ""
              }`}
              aria-label={t("Review")}
              aria-checked={reviewOpen}
              aria-controls="comparison-review-panel"
              disabled={reviewSaving}
              onClick={onToggleReview}
            >
              <Pencil size={17} aria-hidden="true" />
            </button>
          </Tooltip>
        )}
        {displayedRun && (
          <div
            className="comparison-run-menu"
            ref={runMenuRef}
            onBlur={onRunMenuBlur}
          >
            <Tooltip label={t("Manage comparison")} placement="bottom">
              <button
                type="button"
                className="icon-button"
                ref={runMenuButtonRef}
                aria-label={t("Manage comparison")}
                aria-expanded={runMenuOpen}
                aria-haspopup="menu"
                aria-controls="comparison-run-menu"
                onClick={onToggleRunMenu}
                onKeyDown={onRunMenuTriggerKeyDown}
              >
                <Ellipsis size={17} aria-hidden="true" />
              </button>
            </Tooltip>
            {runMenuOpen && (
              <div
                className="popover-menu comparison-run-menu__popover"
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
        <Tooltip
          label={
            sidebarOpen
              ? t("Close comparison sidebar")
              : t("Open comparison sidebar")
          }
          placement="left"
        >
          <button
            type="button"
            className="icon-button"
            ref={sidebarToggleRef}
            aria-label={
              sidebarOpen
                ? t("Close comparison sidebar")
                : t("Open comparison sidebar")
            }
            aria-expanded={sidebarOpen}
            aria-controls="comparison-sidebar"
            onClick={onToggleSidebar}
          >
            {sidebarOpen ? (
              <PanelRightClose size={17} aria-hidden="true" />
            ) : (
              <PanelRightOpen size={17} aria-hidden="true" />
            )}
          </button>
        </Tooltip>
      </div>
    </header>
  );
}
