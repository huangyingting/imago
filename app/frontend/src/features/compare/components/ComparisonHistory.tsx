import type { Locale, Translate } from "../../../i18n";
import type { Dispatch, SetStateAction } from "react";
import { RefreshCw, Search, X } from "lucide-react";
import { Tooltip } from "../../../components/Tooltip";
import { EmptyState } from "../../../components/ui";
import { fileName } from "../../../lib/format";
import type { ComparisonOptions, ComparisonRunSummary } from "../../../types/api";
import { categoryLabel, configurationLabel, formatRunDate, protocolLabel, runConfigurations, stateLabel } from "../domain";
import { ReviewSummaryLine } from "./ReviewSummaryLine";

interface ComparisonHistoryProps {
  closeSidebar: (restoreFocus?: boolean) => void;
  filteredRuns: ComparisonRunSummary[];
  historyQuery: string;
  locale: Locale;
  /** The evaluation protocols the service publishes. */
  protocols: ComparisonOptions["protocols"];
  refreshIndex: () => Promise<void>;
  refreshing: boolean;
  runs: ComparisonRunSummary[];
  selectRun: (id: string | null) => void;
  selectedRunId: string | null;
  setHistoryQuery: Dispatch<SetStateAction<string>>;
  t: Translate;
}

/** Searchable comparison history list. */
export function ComparisonHistory({
  closeSidebar,
  filteredRuns,
  historyQuery,
  locale,
  protocols,
  refreshIndex,
  refreshing,
  runs,
  selectRun,
  selectedRunId,
  setHistoryQuery,
  t,
}: ComparisonHistoryProps) {
  return (
    <section
      id="comparison-panel-recent"
      className="comparison-history"
      role="tabpanel"
      aria-labelledby="comparison-tab-recent"
    >
      <header>
        <h2 id="comparison-history-title">{t("Comparison history")}</h2>
        <Tooltip label={t("Refresh comparisons")} placement="left">
          <button
            type="button"
            className="icon-button"
            aria-label={t("Refresh comparisons")}
            disabled={refreshing}
            aria-busy={refreshing}
            onClick={() => void refreshIndex()}
          >
            <RefreshCw
              className={refreshing ? "spin" : undefined}
              size={15}
              aria-hidden="true"
            />
          </button>
        </Tooltip>
      </header>
      <label className="search-input search-input--compact comparison-history__search">
        <Search size={14} aria-hidden="true" />
        <span className="sr-only">{t("Search comparisons")}</span>
        <input
          type="search"
          value={historyQuery}
          onChange={(event) => setHistoryQuery(event.target.value)}
          placeholder={t("Search comparisons")}
        />
        {historyQuery ? (
          <Tooltip label={t("Clear comparison search")} placement="left">
            <button
              type="button"
              className="search-input__clear"
              aria-label={t("Clear comparison search")}
              onClick={() => setHistoryQuery("")}
            >
              <X size={13} aria-hidden="true" />
            </button>
          </Tooltip>
        ) : null}
      </label>
      <p className="comparison-history__count" aria-live="polite">
        {t("{visible} of {total} comparisons", {
          visible: filteredRuns.length,
          total: runs.length,
        })}
      </p>
      <div
        className="comparison-history__list"
        data-scroll-region="comparison-list"
      >
        {runs.length ? (
          <>
            {filteredRuns.map((item) => (
              <button
                type="button"
                className={`surface-item ${item.id === selectedRunId ? "is-active" : ""}`.trim()}
                aria-current={
                  item.id === selectedRunId ? "true" : undefined
                }
                onClick={() => {
                  selectRun(item.id);
                  closeSidebar(true);
                }}
                key={item.id}
              >
                <span>
                  <strong className="u-truncate">{item.name}</strong>
                  <small className="u-truncate u-mono-meta">
                    {categoryLabel(item.kind, t)} ·{" "}
                    {protocolLabel(item.protocol, protocols, locale, t)} ·{" "}
                    {formatRunDate(item.created_at, locale)}
                  </small>
                  <small>
                    {item.kind === "suite"
                      ? runConfigurations(item).length === 1
                        ? configurationLabel(
                            item.base_model,
                            item.base_loras,
                            locale,
                          )
                        : t("{count} configurations", {
                            count: runConfigurations(item).length,
                          })
                      : fileName(item.sweep?.lora_id ?? "")}{" "}
                    ·{" "}
                    {item.progress.completed}/{item.progress.total}
                  </small>
                  <ReviewSummaryLine
                    summary={item.review_summary}
                    compact
                  />
                </span>
                <i data-state={item.progress.state}>
                  {stateLabel(item.progress.state, t)}
                </i>
              </button>
            ))}
            {!filteredRuns.length ? (
              <EmptyState as="div" inline>
                <Search size={18} aria-hidden="true" />
                <span>{t("No comparisons match your search.")}</span>
              </EmptyState>
            ) : null}
          </>
        ) : (
          <EmptyState as="div" inline description={t("No comparisons yet.")} />
        )}
      </div>
    </section>
  );
}
