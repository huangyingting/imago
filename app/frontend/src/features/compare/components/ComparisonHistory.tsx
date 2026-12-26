import type { Locale, Translate } from "../../../i18n";
import type { Dispatch, SetStateAction } from "react";
import { RefreshCw, Search } from "lucide-react";
import { EmptyState, IconButton, SearchInput } from "../../../components/ui";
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
      className="comparison-history grid grid-rows-[auto_auto_auto_minmax(0,1fr)] h-full min-h-0 p-[11px] overflow-hidden"
      role="tabpanel"
      aria-labelledby="comparison-tab-recent"
    >
      <header className="flex items-center justify-between pt-0 px-[3px] pb-2">
        <h2 id="comparison-history-title" className="m-0 text-sm">{t("Comparison history")}</h2>
        <IconButton
          label={t("Refresh comparisons")}
          tooltipPlacement="left"
          variant="quiet"
          className="size-[30px]"
          disabled={refreshing}
          aria-busy={refreshing}
          onClick={() => void refreshIndex()}
        >
          <RefreshCw
            className={refreshing ? "spin" : undefined}
            size={15}
            aria-hidden="true"
          />
        </IconButton>
      </header>
      <SearchInput
        compact
        className="min-w-0"
        value={historyQuery}
        onChange={setHistoryQuery}
        placeholder={t("Search comparisons")}
        ariaLabel={t("Search comparisons")}
        clearLabel={t("Clear comparison search")}
        clearTooltip
      />
      <p className="mt-1 mx-[3px] mb-1.5 text-muted text-2xs leading-[1.2]" aria-live="polite">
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
                className={[`surface-item ${item.id === selectedRunId ? "is-active" : ""}`.trim(), "items-center justify-between gap-2.5 w-full py-[9px] px-2 bg-transparent border-transparent rounded-sm overflow-hidden hover:bg-surface-2 hover:border-transparent [&.is-active]:shadow-none"].filter(Boolean).join(" ")}
                aria-current={
                  item.id === selectedRunId ? "true" : undefined
                }
                onClick={() => {
                  selectRun(item.id);
                  closeSidebar(true);
                }}
                key={item.id}
              >
                <span className="grid gap-px min-w-0">
                  <strong className="u-truncate text-xs font-semibold">{item.name}</strong>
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
                    className="overflow-hidden text-ellipsis"
                  />
                </span>
                <i className="flex-none text-muted text-2xs font-semibold not-italic data-[state=succeeded]:text-teal data-[state=failed]:text-hot data-[state=missing]:text-hot" data-state={item.progress.state}>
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
