import { X } from "lucide-react";
import type {
  ActionDispatch,
  ClipboardEvent,
  ComponentType,
  Dispatch,
  ReactNode,
  RefObject,
  SetStateAction,
} from "react";

import { Button, IconButton, Select, SettingsSection, Tooltip } from "../../../ui";
import type { Locale } from "../../../i18n";
import type {
  GenerationField,
  GenerationFormValues,
} from "../../../lib/generation";
import type {
  ComposerOptions,
  IdentityReference,
  LoraSelection,
  ModelBackend,
  ModelPresetOption,
  StudioWorkflowDefinition,
  WorkflowOption,
} from "../../../types/api";
import type { LocalizedLoraItem } from "../conditioning/catalog";

type EnhancementPresetOption = ComposerOptions["enhancement"]["presets"][number];
import {
  finishingSummary,
  generationSummary,
  outputFormatName,
  sizeKey,
} from "../domain/presentation";
import { STUDIO_SECTION_ORDER, type StudioSettingsGroup } from "../domain/sections";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";
import { CharacterSettings } from "./CharacterSettings";
import { FinishingControls } from "./FinishingControls";
import { GenerationControls } from "./GenerationControls";
import { NegativePromptSettings } from "./NegativePromptSettings";
import {
  StudioField as Field,
  studioControlDescription as controlDescription,
} from "./StudioField";
import {
  StudioSettingsOrder,
  type ParameterTabId,
} from "./StudioSettingsOrder";
import { StyleLoraSettings } from "./StyleLoraSettings";
import { UpscaleSettings } from "./UpscaleSettings";

export interface ParamTabDefinition {
  id: ParameterTabId;
  label: string;
  icon: ComponentType<{ size?: number; "aria-hidden"?: boolean }>;
  count: number;
}

export interface SizeChoiceOption {
  value: string;
  label: string;
  icon: ReactNode;
}

export interface DockModelOption {
  value: string;
  label: string;
  hint?: string;
  group?: string;
}

export interface StudioInspectorRailProps {
  c: (key: string, params?: ComposerTextParams) => string;
  locale: Locale;
  inspectorOpen: boolean;
  promptExpanded: boolean;
  onCloseInspector: () => void;
  allParamsExpanded: boolean;
  onToggleExpandAll: () => void;

  // Core selectors
  options: ComposerOptions | null;
  activeWorkflow: StudioWorkflowDefinition | null;
  selectedBackend: ModelBackend | undefined;
  values: GenerationFormValues;
  dockEffectiveModel: string;
  dockModelOptions: DockModelOption[];
  coreModelHint: string;
  coreModelPresets: ModelPresetOption[];
  matchedModelPreset: ModelPresetOption | null;
  coreModelPresetHint: string;
  dockShowFraming: boolean;
  sizeChoices: SizeChoiceOption[];
  dimensionsError: string | undefined;

  // Tabs & accordion sections
  visibleParamTabs: ParamTabDefinition[];
  effectiveParamTab: ParameterTabId;
  showAllParamTabs: boolean;
  onSelectParamTab: (tab: ParameterTabId) => void;
  openSettings: Set<StudioSettingsGroup>;
  settingsVisible: (group: StudioSettingsGroup) => boolean;
  toggleSettings: (group: StudioSettingsGroup) => void;

  // Generation & finishing
  activeWorkflowPreset: WorkflowOption | undefined;
  stepsValue: number;
  styleReferenceEnabled: boolean;
  activeStructureReference: IdentityReference | null;
  restoredSeedRef: RefObject<string | null>;
  setField: <K extends keyof GenerationFormValues>(
    field: K,
    value: GenerationFormValues[K],
  ) => void;
  selectSize: (key: string) => void;
  selectModelPreset: (presetId: string) => void;
  touch: (field: GenerationField) => void;
  displayedError: (field: GenerationField) => string | undefined;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;

  // Upscale & pipeline
  imagePipelineSummary: string;
  latentControlsAvailable: boolean;
  selectedEnhancementPreset: EnhancementPresetOption | undefined;
  selectEnhancementPreset: (presetId: string) => void;
  setEnhancementField: <K extends keyof GenerationFormValues>(
    field: K,
    value: GenerationFormValues[K],
  ) => void;
  setEnhancementFields: (updates: Partial<GenerationFormValues>) => void;
  setPipelineStage: (
    stage:
      | "modelUpscaleEnabled"
      | "tiledRedrawEnabled"
      | "seedvr2Enabled"
      | "blendEnabled"
      | "colorMatchEnabled",
    enabled: boolean,
  ) => void;

  // LoRA styles & character
  stack: LoraSelection[];
  styleStack: LoraSelection[];
  activeStyleItems: LocalizedLoraItem[];
  unusedStyles: LocalizedLoraItem[];
  semanticItemsByPath: Map<string, LocalizedLoraItem>;
  setLoras: (update: (stack: LoraSelection[]) => LoraSelection[]) => void;
  styleHint: string;
  styleSummary: string;
  characterItems: LocalizedLoraItem[];
  selectedCharacter: LoraSelection | null;
  selectedCharacterItem: LocalizedLoraItem | undefined;
  characterHint: string;
  characterSummary: string;
  setCharacter: (path: string) => void;

  // Negative & delivery
  guidanceSummary: string;
  handleNegativePromptPaste: (event: ClipboardEvent<HTMLInputElement>) => void;
  negativeGuidanceAvailable: boolean;
  prefillNegativePrompt: () => void;
  outputFormatLabel: string;
}

export function StudioInspectorRail({
  c,
  locale,
  inspectorOpen,
  promptExpanded,
  onCloseInspector,
  allParamsExpanded,
  onToggleExpandAll,
  options,
  activeWorkflow,
  selectedBackend,
  values,
  dockEffectiveModel,
  dockModelOptions,
  coreModelHint,
  coreModelPresets,
  matchedModelPreset,
  coreModelPresetHint,
  dockShowFraming,
  sizeChoices,
  dimensionsError,
  visibleParamTabs,
  effectiveParamTab,
  showAllParamTabs,
  onSelectParamTab,
  openSettings,
  settingsVisible,
  toggleSettings,
  activeWorkflowPreset,
  stepsValue,
  styleReferenceEnabled,
  activeStructureReference,
  restoredSeedRef,
  setField,
  selectSize,
  selectModelPreset,
  touch,
  displayedError,
  dispatchForm,
  setSubmitError,
  imagePipelineSummary,
  latentControlsAvailable,
  selectedEnhancementPreset,
  selectEnhancementPreset,
  setEnhancementField,
  setEnhancementFields,
  setPipelineStage,
  stack,
  styleStack,
  activeStyleItems,
  unusedStyles,
  semanticItemsByPath,
  setLoras,
  styleHint,
  styleSummary,
  characterItems,
  selectedCharacter,
  selectedCharacterItem,
  characterHint,
  characterSummary,
  setCharacter,
  guidanceSummary,
  handleNegativePromptPaste,
  negativeGuidanceAvailable,
  prefillNegativePrompt,
  outputFormatLabel,
}: StudioInspectorRailProps) {
  const limits = options?.limits;

  return (
    <aside
      id="composer-inspector"
      className="composer__rail"
      aria-label={c("Generation settings")}
      aria-hidden={!inspectorOpen || promptExpanded || undefined}
    >
      <div className="inspector-heading surface-header-subtle flex items-center justify-between gap-y-2 gap-x-2.5 py-2 px-3 flex-none max-desktop:px-3">
        <h2 className="text-sm font-semibold tracking-normal">{c("Parameters")}</h2>
        <div className="inline-flex items-center gap-1.5 ml-auto">
          <Button
            variant="text"
            className="advanced__toggle py-1 text-2xs"
            onClick={onToggleExpandAll}
            aria-expanded={allParamsExpanded}
            aria-controls="advanced-controls"
          >
            {c(allParamsExpanded ? "Collapse all" : "Expand all")}
          </Button>
          <IconButton
            variant="quiet"
            className="inspector-heading__close size-7"
            label={c("Close")}
            tooltip={false}
            onClick={onCloseInspector}
          >
            <X size={16} aria-hidden="true" />
          </IconButton>
        </div>
      </div>

      <div className="composer__core-bar flex-none border-b border-b-line">
        <div className="composer__core-models grid grid-cols-1 items-start max-tablet:grid-cols-1">
          <Field
            id="model"
            label={c("Model")}
            inline
            error={displayedError("model")}
            hint={coreModelHint}
          >
            {options ? (
              <Select
                id="model"
                compact
                showHintInTrigger
                invalid={Boolean(displayedError("model"))}
                describedBy={controlDescription(
                  "model",
                  displayedError("model"),
                  coreModelHint,
                )}
                value={dockEffectiveModel}
                onChange={(value) => setField("model", value)}
                options={dockModelOptions}
              />
            ) : (
              <p className="field__hint">{c("Loading checkpoints…")}</p>
            )}
          </Field>
          {coreModelPresets.length > 0 && !values.editMode && (
            <Field
              id="model-preset"
              label={c("Model preset")}
              inline
              hint={coreModelPresetHint}
            >
              <Select
                id="model-preset"
                compact
                disabled={styleReferenceEnabled}
                describedBy={controlDescription(
                  "model-preset",
                  undefined,
                  coreModelPresetHint,
                )}
                value={matchedModelPreset?.id ?? "__custom__"}
                onChange={(value) => {
                  if (value !== "__custom__") {
                    selectModelPreset(value);
                  }
                }}
                options={[
                  ...coreModelPresets.map((preset) => ({
                    value: preset.id,
                    label: c(preset.label),
                    hint: preset.description
                      ? c(preset.description)
                      : undefined,
                  })),
                  ...(matchedModelPreset
                    ? []
                    : [{ value: "__custom__", label: c("Custom") }]),
                ]}
              />
            </Field>
          )}
          {dockShowFraming && (
            <Field
              id="size-preset"
              label={c("Framing")}
              inline
              className="composer__core-framing"
              error={dimensionsError}
            >
              {sizeChoices.length > 0 ? (
                <Select
                  id="size-preset"
                  compact
                  invalid={Boolean(dimensionsError)}
                  describedBy={controlDescription(
                    "size-preset",
                    dimensionsError,
                  )}
                  value={sizeKey(values.width, values.height)}
                  onChange={selectSize}
                  options={sizeChoices}
                />
              ) : (
                <p className="field__hint">
                  {c(
                    "No framing choices are available. The configured output size will be used.",
                  )}
                </p>
              )}
            </Field>
          )}
        </div>
      </div>

      {visibleParamTabs.length > 1 && (
        <div className="inspector-tabs-bar flex-none py-2 px-2.5 border-b border-b-line bg-panel">
          <div
            className="inspector-tabs grid-flow-col auto-cols-fr grid items-center w-full gap-[3px] p-[3px] bg-surface border border-line rounded-sm"
            role="tablist"
            aria-label={c("Parameter groups")}
          >
            {visibleParamTabs.map((tab) => {
              const Icon = tab.icon;
              const selected = !showAllParamTabs && effectiveParamTab === tab.id;
              const tabLabel = c(tab.label);
              return (
                <Tooltip key={tab.id} label={tabLabel} placement="bottom">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    aria-label={tabLabel}
                    data-param-tab-id={tab.id}
                    className={`inspector-tab ${selected ? "is-active" : ""}`}
                    onClick={() => onSelectParamTab(tab.id)}
                  >
                    <Icon size={18} aria-hidden={true} />
                    {tab.count > 0 && (
                      <span
                        className="inspector-tab__count"
                        aria-hidden="true"
                      >
                        {tab.count}
                      </span>
                    )}
                  </button>
                </Tooltip>
              );
            })}
          </div>
        </div>
      )}

      <div className="composer__rail-scroll">
        <div id="advanced-controls" className="grid gap-2.5">
          <StudioSettingsOrder
            text={c}
            activeTab={effectiveParamTab}
            showAll={showAllParamTabs}
          >
            <SettingsSection
              id="settings-generation"
              order={STUDIO_SECTION_ORDER["settings-generation"]}
              title={c("Base generation")}
              summary={generationSummary(
                values,
                {
                  workflowLabel: activeWorkflowPreset?.label ?? null,
                  quantizedModel: /int8/i.test(
                    selectedBackend?.model_badge ?? values.model,
                  ),
                  steps: stepsValue,
                },
                c,
              )}
              open={openSettings.has("generation")}
              onToggle={() => toggleSettings("generation")}
            >
              <GenerationControls
                values={values}
                options={options}
                allowedModels={activeWorkflow?.models}
                showCoreFields={false}
                styleReferenceEnabled={styleReferenceEnabled}
                structureControlEnabled={Boolean(activeStructureReference)}
                matchedModelPreset={matchedModelPreset}
                onSelectModelPreset={selectModelPreset}
                onFieldChange={setField}
                onRandomizeSeed={() => {
                  restoredSeedRef.current = null;
                  setField("seed", "random");
                }}
                onBlur={touch}
                errorFor={displayedError}
                text={c}
              />
            </SettingsSection>

            {settingsVisible("upscale") && (
              <UpscaleSettings
                id="settings-upscale"
                c={c}
                displayedError={displayedError}
                imagePipelineSummary={imagePipelineSummary}
                latentControlsAvailable={latentControlsAvailable}
                openSettings={openSettings}
                options={options}
                selectEnhancementPreset={selectEnhancementPreset}
                selectedEnhancementPreset={selectedEnhancementPreset}
                setEnhancementField={setEnhancementField}
                setEnhancementFields={setEnhancementFields}
                setPipelineStage={setPipelineStage}
                styleReferenceEnabled={styleReferenceEnabled}
                toggleSettings={toggleSettings}
                touch={touch}
                values={values}
              />
            )}

            {settingsVisible("finishing") && (
              <SettingsSection
                id="settings-finishing"
                order={STUDIO_SECTION_ORDER["settings-finishing"]}
                title={c("Image enhancements")}
                summary={finishingSummary(
                  values,
                  options?.limits.restoration_mode_labels,
                  c,
                )}
                open={openSettings.has("finishing")}
                onToggle={() => toggleSettings("finishing")}
              >
                <FinishingControls
                  values={values}
                  onChange={(updates) => {
                    dispatchForm({ type: "patch-fields", values: updates });
                    setSubmitError(null);
                  }}
                  onBlur={touch}
                  errorFor={displayedError}
                  text={c}
                  limits={limits}
                  brightNatural={options?.enhancement.dlss5_bright_natural}
                />
              </SettingsSection>
            )}

            {settingsVisible("style") && (
              <StyleLoraSettings
                id="settings-style"
                activeStyleItems={activeStyleItems}
                c={c}
                displayedError={displayedError}
                locale={locale}
                openSettings={openSettings}
                options={options}
                semanticItemsByPath={semanticItemsByPath}
                setLoras={setLoras}
                stack={stack}
                styleHint={styleHint}
                styleReferenceEnabled={styleReferenceEnabled}
                styleStack={styleStack}
                styleSummary={styleSummary}
                toggleSettings={toggleSettings}
                unusedStyles={unusedStyles}
              />
            )}

            {settingsVisible("character") && (
              <CharacterSettings
                id="settings-character"
                c={c}
                characterHint={characterHint}
                characterItems={characterItems}
                characterSummary={characterSummary}
                openSettings={openSettings}
                selectedCharacter={selectedCharacter}
                selectedCharacterItem={selectedCharacterItem}
                setCharacter={setCharacter}
                setLoras={setLoras}
                toggleSettings={toggleSettings}
              />
            )}

            {settingsVisible("negative") && (
              <NegativePromptSettings
                id="settings-negative"
                c={c}
                displayedError={displayedError}
                guidanceSummary={guidanceSummary}
                handleNegativePromptPaste={handleNegativePromptPaste}
                limits={limits}
                negativeGuidanceAvailable={negativeGuidanceAvailable}
                openSettings={openSettings}
                prefillNegativePrompt={prefillNegativePrompt}
                selectedBackend={selectedBackend}
                setField={setField}
                toggleSettings={toggleSettings}
                touch={touch}
                values={values}
              />
            )}

            <SettingsSection
              id="settings-delivery"
              order={STUDIO_SECTION_ORDER["settings-delivery"]}
              title={c("Saving")}
              summary={outputFormatLabel}
              open={openSettings.has("delivery")}
              onToggle={() => toggleSettings("delivery")}
            >
              <div className="advanced-grid grid pt-0">
                <Field
                  id="output-format"
                  label={c("Storage format")}
                  inline
                  error={displayedError("outputFormat")}
                >
                  <Select
                    id="output-format"
                    compact
                    value={values.outputFormat}
                    onChange={(value) => setField("outputFormat", value)}
                    options={(limits?.output_formats ?? [values.outputFormat]).map(
                      (format) => ({
                        value: format,
                        label: outputFormatName(format),
                      }),
                    )}
                  />
                </Field>
              </div>
            </SettingsSection>
          </StudioSettingsOrder>
        </div>
      </div>
    </aside>
  );
}
