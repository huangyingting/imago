import { type Dispatch, type RefObject, type SetStateAction, useCallback, useMemo } from "react";
import type {
  ComparisonCase,
  ComparisonRun,
  ComparisonSamplingProfile,
  ComparisonVariant,
} from "../../../types/api";
import type {
  AdditionalConfigurationDraft,
  ComparisonLoraDraft,
  ComparisonPlannerMode,
  SelectedComparisonResult,
} from "../domain";

export interface UseComparisonConfigurationsInputs {
  additionalConfigurations: AdditionalConfigurationDraft[];
  baseLoras: ComparisonLoraDraft[];
  baseModel: string;
  includeTargetConfiguration: boolean;
  kind: ComparisonPlannerMode;
  maxConfigurations: number | undefined;
  nextConfigurationKeyRef: RefObject<number>;
  run: ComparisonRun | null;
  selectedResult: SelectedComparisonResult | null;
  setAdditionalConfigurations: Dispatch<SetStateAction<AdditionalConfigurationDraft[]>>;
  setBaseModel: Dispatch<SetStateAction<string>>;
  setIncludeTargetConfiguration: Dispatch<SetStateAction<boolean>>;
  setKind: Dispatch<SetStateAction<ComparisonPlannerMode>>;
  setSamplingProfile: Dispatch<SetStateAction<ComparisonSamplingProfile>>;
  setSelectedResult: Dispatch<SetStateAction<SelectedComparisonResult | null>>;
  setSensitiveOptIn: Dispatch<SetStateAction<boolean>>;
  setTargetLoras: Dispatch<SetStateAction<ComparisonLoraDraft[]>>;
  setTargetModel: Dispatch<SetStateAction<string>>;
  suiteConfigurationCount: number;
}

/** Configuration editing for the planner and selection of the result shown in the viewer. */
export function useComparisonConfigurations({
  additionalConfigurations,
  baseLoras,
  baseModel,
  includeTargetConfiguration,
  kind,
  maxConfigurations,
  nextConfigurationKeyRef,
  run,
  selectedResult,
  setAdditionalConfigurations,
  setBaseModel,
  setIncludeTargetConfiguration,
  setKind,
  setSamplingProfile,
  setSelectedResult,
  setSensitiveOptIn,
  setTargetLoras,
  setTargetModel,
  suiteConfigurationCount,
}: UseComparisonConfigurationsInputs) {
  const selectBaseModel = (value: string) => {
    setBaseModel(value);
  };

  const copyBaseLoras = () =>
    baseLoras.map((selection) => ({ ...selection }));

  const addSuiteConfiguration = () => {
    if (maxConfigurations === undefined || suiteConfigurationCount >= maxConfigurations) return;
    if (!includeTargetConfiguration) {
      setTargetModel(baseModel);
      setTargetLoras(copyBaseLoras());
      setIncludeTargetConfiguration(true);
      return;
    }
    setAdditionalConfigurations((current) => [
      ...current,
      {
        key: `configuration-${nextConfigurationKeyRef.current++}`,
        model: baseModel,
        loras: copyBaseLoras(),
      },
    ]);
  };

  const removeTargetConfiguration = () => {
    const [next, ...remaining] = additionalConfigurations;
    if (next) {
      setTargetModel(next.model);
      setTargetLoras(next.loras);
      setAdditionalConfigurations(remaining);
      return;
    }
    setIncludeTargetConfiguration(false);
  };

  const removeLastSuiteConfiguration = () => {
    if (additionalConfigurations.length > 0) {
      setAdditionalConfigurations((current) => current.slice(0, -1));
      return;
    }
    if (includeTargetConfiguration) {
      setIncludeTargetConfiguration(false);
    }
  };

  const updateAdditionalConfiguration = (
    index: number,
    update: (
      configuration: AdditionalConfigurationDraft,
    ) => AdditionalConfigurationDraft,
  ) => {
    setAdditionalConfigurations((current) =>
      current.map((configuration, configurationIndex) =>
        configurationIndex === index
          ? update(configuration)
          : configuration
      )
    );
  };

  const selectKind = (value: ComparisonPlannerMode) => {
    if (value === kind) return;
    setKind(value);
    setSensitiveOptIn(false);
    if (value === "sweep") {
      setSamplingProfile("canonical");
    }
  };

  const openResult = useCallback((
    variant: ComparisonVariant,
    item: ComparisonCase,
    caseIndex: number,
    variantIndex: number,
  ) => {
    setSelectedResult({ variant, item, caseIndex, variantIndex });
  }, []);
  const availableResults = useMemo(
    () =>
      run?.cases.flatMap((item, caseIndex) =>
        item.variants.flatMap((variant, variantIndex) =>
          variant.image
            ? [{ variant, item, caseIndex, variantIndex }]
            : [],
        ),
      ) ?? [],
    [run],
  );
  const selectedResultIndex = selectedResult
    ? availableResults.findIndex(
        ({ item, variant }) =>
          item.id === selectedResult.item.id
          && variant.id === selectedResult.variant.id,
      )
    : -1;
  const currentSelectedResult =
    selectedResultIndex >= 0
      ? availableResults[selectedResultIndex]
      : selectedResult;

  return {
    addSuiteConfiguration,
    copyBaseLoras,
    currentSelectedResult,
    openResult,
    removeLastSuiteConfiguration,
    removeTargetConfiguration,
    selectBaseModel,
    selectKind,
    updateAdditionalConfiguration,
  };
}
