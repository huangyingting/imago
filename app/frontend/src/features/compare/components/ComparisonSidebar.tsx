import {
  CircleAlert,
  LayoutTemplate,
  LoaderCircle,
  PanelRightClose,
  Play,
  SlidersHorizontal,
} from "lucide-react";
import type { Dispatch, KeyboardEvent, SetStateAction } from "react";

import { Notice } from "../../../components/ui";
import { useI18n } from "../../../i18n";
import type {
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonPrompt,
  ComparisonRunSummary,
  ComparisonSuite,
  ComparisonTemplate,
} from "../../../types/api";
import type {
  AdditionalConfigurationDraft,
  ComparisonLoraDraft,
} from "../domain";
import type { ComparisonPlanner } from "../hooks/useComparisonPlanner";
import { ComparisonAdvancedSettings } from "./ComparisonAdvancedSettings";
import { ComparisonHistory } from "./ComparisonHistory";
import { ComparisonPreviewPanel } from "./ComparisonPreviewPanel";
import { SuitePlanner } from "./SuitePlanner";
import { SweepPlanner } from "./SweepPlanner";

export interface ComparisonSidebarProps {
  planner: ComparisonPlanner;
  sidebarTab: "new" | "recent";
  setSidebarTab: (tab: "new" | "recent") => void;
  closeSidebar: (restoreFocus?: boolean) => void;
  handleSidebarKeyDown: (event: KeyboardEvent<HTMLElement>) => void;
  handleSidebarTabKeyDown: (event: KeyboardEvent<HTMLButtonElement>) => void;
  selectKind: (kind: "suite" | "sweep") => void;
  addSuiteConfiguration: () => void;
  configurationsDiffer: boolean;
  copyBaseLoras: () => ComparisonLoraDraft[];
  estimatedRenderCount: number;
  maxConfigurations: number | undefined;
  maxSuiteSeedBatches: number | undefined;
  options: ComparisonOptions | null;
  removeLastSuiteConfiguration: () => void;
  removeTargetConfiguration: () => void;
  selectBaseModel: (model: string) => void;
  selectedTemplate: ComparisonTemplate | null;
  suiteConfigurationCount: number;
  supportedProtocols: ComparisonSuite[];
  updateAdditionalConfiguration: (
    index: number,
    update: (
      configuration: AdditionalConfigurationDraft,
    ) => AdditionalConfigurationDraft,
  ) => void;
  sweepPromptOptions: { scenario: ComparisonPrompt; recommendation: string }[];
  sweepRequiredConcepts: string[];
  sweepScenario: ComparisonPrompt | null;
  sweepStrengths: number[];
  sweepTarget: ComparisonLoraTarget | null;
  withinRenderBudget: boolean;
  sensitiveRequired: boolean;
  additionalConfigurationTargets: ComparisonLoraTarget[][];
  preview: ComparisonPlan | null;
  previewError: string | null;
  previewing: boolean;
  selectedBaseTargets: ComparisonLoraTarget[];
  selectedTargetConfigurationTargets: ComparisonLoraTarget[];
  stackStrengthsValid: (
    selections: ComparisonLoraDraft[],
    targets: ComparisonLoraTarget[],
  ) => boolean;
  canSubmit: boolean;
  submitting: boolean;
  onSubmit: () => void;
  filteredRuns: ComparisonRunSummary[];
  historyQuery: string;
  setHistoryQuery: Dispatch<SetStateAction<string>>;
  refreshIndex: () => Promise<void>;
  refreshing: boolean;
  runs: ComparisonRunSummary[];
  selectRun: (id: string | null) => void;
  selectedRunId: string | null;
}

export function ComparisonSidebar({
  planner,
  sidebarTab,
  setSidebarTab,
  closeSidebar,
  handleSidebarKeyDown,
  handleSidebarTabKeyDown,
  selectKind,
  addSuiteConfiguration,
  configurationsDiffer,
  copyBaseLoras,
  estimatedRenderCount,
  maxConfigurations,
  maxSuiteSeedBatches,
  options,
  removeLastSuiteConfiguration,
  removeTargetConfiguration,
  selectBaseModel,
  selectedTemplate,
  suiteConfigurationCount,
  supportedProtocols,
  updateAdditionalConfiguration,
  sweepPromptOptions,
  sweepRequiredConcepts,
  sweepScenario,
  sweepStrengths,
  sweepTarget,
  withinRenderBudget,
  sensitiveRequired,
  additionalConfigurationTargets,
  preview,
  previewError,
  previewing,
  selectedBaseTargets,
  selectedTargetConfigurationTargets,
  stackStrengthsValid,
  canSubmit,
  submitting,
  onSubmit,
  filteredRuns,
  historyQuery,
  setHistoryQuery,
  refreshIndex,
  refreshing,
  runs,
  selectRun,
  selectedRunId,
}: ComparisonSidebarProps) {
  const { locale, t } = useI18n();
  const { kind, sensitiveOptIn, setSensitiveOptIn } = planner;

  return (
    <aside
      className="comparison-sidebar"
      id="comparison-sidebar"
      data-scroll-region="sidebar"
      aria-label={t("Comparison controls")}
      onKeyDown={handleSidebarKeyDown}
    >
      <header className="comparison-sidebar__head">
        <div
          className="comparison-sidebar__tabs"
          role="tablist"
          aria-label={t("Comparison controls")}
        >
          <button
            type="button"
            id="comparison-tab-new"
            role="tab"
            aria-selected={sidebarTab === "new"}
            aria-controls="comparison-panel-new"
            tabIndex={sidebarTab === "new" ? 0 : -1}
            className={sidebarTab === "new" ? "is-active" : ""}
            onClick={() => setSidebarTab("new")}
            onKeyDown={handleSidebarTabKeyDown}
          >
            {t("New comparison")}
          </button>
          <button
            type="button"
            id="comparison-tab-recent"
            role="tab"
            aria-selected={sidebarTab === "recent"}
            aria-controls="comparison-panel-recent"
            tabIndex={sidebarTab === "recent" ? 0 : -1}
            className={sidebarTab === "recent" ? "is-active" : ""}
            onClick={() => setSidebarTab("recent")}
            onKeyDown={handleSidebarTabKeyDown}
          >
            {t("Comparison history")}
            {runs.length ? <span>{runs.length}</span> : null}
          </button>
        </div>
        <button
          type="button"
          className="icon-button comparison-sidebar__close"
          aria-label={t("Close comparison sidebar")}
          aria-expanded="true"
          aria-controls="comparison-sidebar"
          onClick={() => closeSidebar(true)}
        >
          <PanelRightClose size={17} aria-hidden="true" />
        </button>
      </header>
      {sidebarTab === "new" ? (
        <section
          id="comparison-panel-new"
          className="comparison-planner"
          data-scroll-region="sidebar-panel"
          role="tabpanel"
          aria-labelledby="comparison-tab-new"
        >
          <div className="comparison-planner__body">
            <div
              className="comparison-workflow-picker"
              role="group"
              aria-label={t("Comparison workflow")}
            >
              <button
                type="button"
                className={`surface-item ${kind === "suite" ? "is-active" : ""}`.trim()}
                aria-pressed={kind === "suite"}
                onClick={() => selectKind("suite")}
              >
                <LayoutTemplate size={17} aria-hidden="true" />
                <span>
                  <strong>{t("Template matrix")}</strong>
                  <small>{t("Compare one to N complete configurations")}</small>
                </span>
              </button>
              <button
                type="button"
                className={`surface-item ${kind === "sweep" ? "is-active" : ""}`.trim()}
                aria-pressed={kind === "sweep"}
                onClick={() => selectKind("sweep")}
              >
                <SlidersHorizontal size={17} aria-hidden="true" />
                <span>
                  <strong>{t("Strength sweep")}</strong>
                  <small>{t("Find a LoRA's useful range")}</small>
                </span>
              </button>
            </div>

            {kind === "suite" ? (
              <SuitePlanner
                planner={planner}
                addSuiteConfiguration={addSuiteConfiguration}
                configurationsDiffer={configurationsDiffer}
                copyBaseLoras={copyBaseLoras}
                estimatedRenderCount={estimatedRenderCount}
                locale={locale}
                maxConfigurations={maxConfigurations}
                maxSuiteSeedBatches={maxSuiteSeedBatches}
                options={options}
                removeLastSuiteConfiguration={removeLastSuiteConfiguration}
                removeTargetConfiguration={removeTargetConfiguration}
                selectBaseModel={selectBaseModel}
                selectedTemplate={selectedTemplate}
                suiteConfigurationCount={suiteConfigurationCount}
                supportedProtocols={supportedProtocols}
                t={t}
                updateAdditionalConfiguration={updateAdditionalConfiguration}
              />
            ) : (
              <SweepPlanner
                planner={planner}
                estimatedRenderCount={estimatedRenderCount}
                locale={locale}
                options={options}
                selectBaseModel={selectBaseModel}
                sweepPromptOptions={sweepPromptOptions}
                sweepRequiredConcepts={sweepRequiredConcepts}
                sweepScenario={sweepScenario}
                sweepStrengths={sweepStrengths}
                sweepTarget={sweepTarget}
                t={t}
              />
            )}

            {!withinRenderBudget && (
              <Notice
                tone="danger"
                compact
                role="alert"
                icon={<CircleAlert size={14} aria-hidden="true" />}
              >
                {t("This plan exceeds the {max}-render budget.", {
                  max: options?.limits.max_renders ?? 0,
                })}
              </Notice>
            )}

            {sensitiveRequired && (
              <label className="comparison-consent">
                <input
                  type="checkbox"
                  checked={sensitiveOptIn}
                  onChange={(event) => setSensitiveOptIn(event.target.checked)}
                />
                <span>
                  <strong>{t("Adult-content confirmation required")}</strong>
                  <small>
                    {t(
                      "I confirm that every depicted person is an adult and consent to queue this evaluation.",
                    )}
                  </small>
                </span>
              </label>
            )}

            <ComparisonPreviewPanel
              planner={planner}
              protocols={options?.protocols ?? []}
              additionalConfigurationTargets={additionalConfigurationTargets}
              locale={locale}
              preview={preview}
              previewError={previewError}
              previewing={previewing}
              selectedBaseTargets={selectedBaseTargets}
              selectedTargetConfigurationTargets={
                selectedTargetConfigurationTargets
              }
              stackStrengthsValid={stackStrengthsValid}
              t={t}
            />

            <ComparisonAdvancedSettings
              planner={planner}
              locale={locale}
              options={options}
              t={t}
            />
          </div>

          <footer className="comparison-planner__footer">
            <p>
              {t(
                kind === "sweep"
                  ? "Only swept LoRA strength changes within each matched batch."
                  : "Same effective prompt and settings within every configuration group.",
              )}
            </p>
            <button
              type="button"
              className="button button--primary"
              disabled={!canSubmit || submitting}
              aria-busy={submitting}
              onClick={onSubmit}
            >
              {submitting ? (
                <LoaderCircle className="spin" size={16} aria-hidden="true" />
              ) : (
                <Play size={16} aria-hidden="true" />
              )}
              {t("Queue comparison")}
            </button>
          </footer>
        </section>
      ) : (
        <ComparisonHistory
          closeSidebar={closeSidebar}
          filteredRuns={filteredRuns}
          historyQuery={historyQuery}
          locale={locale}
          protocols={options?.protocols ?? []}
          refreshIndex={refreshIndex}
          refreshing={refreshing}
          runs={runs}
          selectRun={selectRun}
          selectedRunId={selectedRunId}
          setHistoryQuery={setHistoryQuery}
          t={t}
        />
      )}
    </aside>
  );
}
