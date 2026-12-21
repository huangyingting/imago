import {
  CircleAlert,
  Sparkles,
} from "lucide-react";
import {
  memo,
  type ChangeEvent,
  useCallback,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
} from "react";

import {
  ImageDescriptionPanel,
  type ImageDescriptionSession,
} from "../components/ImageDescriptionPanel";
import { Select } from "../components/Select";
import { SettingsSection } from "../components/SettingsSection";
import { FinishingControls } from "../features/studio/components/FinishingControls";
import { StudioWorkbench } from "../features/studio/components/StudioWorkbench";
import { StudioSettingsOrder } from "../features/studio/components/StudioSettingsOrder";
import { GenerationControls } from "../features/studio/components/GenerationControls";
import { WorkflowCanvas } from "../features/studio/components/WorkflowCanvas";
import {
  GuidanceCanvas,
} from "../features/studio/components/GuidanceCanvas";
import {
  StudioField as Field,
  studioControlDescription as controlDescription,
} from "../features/studio/components/StudioField";
import {
  createLocalizedLoraCatalog,
  loraTriggerBuckets,
} from "../features/studio/conditioning/catalog";
import { selectCharacterInStack } from "../features/studio/conditioning/stack";
import {
  loraMetadataHint,
} from "../features/studio/conditioning/triggers";
import { RecipeBar } from "../features/studio/recipes/RecipeBar";
import {
  RecipeDialogs,
  type RecipeConfirmation,
} from "../features/studio/recipes/RecipeDialogs";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import type { NotificationInput } from "../hooks/useNotifications";
import { useI18n } from "../i18n";
import { composerText, type ComposerTextParams } from "../features/studio/text";
import { canonicalRecipeFingerprint } from "../features/studio/domain/recipeFingerprint";
import { NEGATIVE_PROMPT_SUGGESTION, composeVisualRelayModes, enhancementTypeFields, isActiveVisualRelayMode, matchingEnhancementType, matchingSize, remapFraming, sizeKey } from "../features/studio/domain/presentation";
import {
  MAX_MULTILINE_PROMPT_BYTES,
  planPromptQueue,
} from "../features/studio/domain/promptQueue";
import {
  formFromDefaults,
  formFromRecipe,
} from "../features/studio/domain/hydration";
import {
  type StudioWorkflowId,
  STUDIO_SETTINGS_FIELDS,
  STUDIO_SETTINGS_GROUPS,
  type StudioSettingsGroup,
} from "../features/studio/domain/sections";
import {
  initialStudioFormState,
  studioFormReducer,
} from "../features/studio/state/studioFormReducer";
import { api, errorMessage } from "../lib/api";
import { fileName } from "../lib/format";
import {
  DEFAULT_COMPOSER_STEPS,
  INITIAL_GENERATION_FORM,
  dlss5FormValues,
  MAX_LORAS,
  OUTPUT_FORMATS,
  clampSteps,
  resolveBackendCapabilities,
  composerWorkflow,
  expectedOutputSize,
  type GenerationErrors,
  type GenerationDraft,
  type GenerationField,
  type GenerationFormValues,
  type ActiveVisualGuidanceSource,
  type PendingGenerationRemix,
  type VisualGuidanceSource,
  validateGenerationSettings,
} from "../lib/generation";
import type {
  ComposerChoiceOption,
  ComposerOptions,
  GenerationDefaults,
  IdentityReference,
  Recipe,
  RecipesResponse,
  Job,
  LoraSelection,
  VisualRelayMode,
  ServiceStatus,
} from "../types/api";
import { UpscaleSettings } from "../features/studio/components/UpscaleSettings";
import { StyleLoraSettings } from "../features/studio/components/StyleLoraSettings";
import { PromptField } from "../features/studio/components/PromptField";
import { NegativePromptSettings } from "../features/studio/components/NegativePromptSettings";
import { ComposerFooter } from "../features/studio/components/ComposerFooter";
import { CharacterSettings } from "../features/studio/components/CharacterSettings";
import { useStudioSubmission } from "../features/studio/hooks/useStudioSubmission";
import { useRecipeActions } from "../features/studio/hooks/useRecipeActions";
import { useImageDescriptionActions } from "../features/studio/hooks/useImageDescriptionActions";
import { useEnhancementActions } from "../features/studio/hooks/useEnhancementActions";
import { useVisualRelayActions } from "../features/studio/hooks/useVisualRelayActions";
import { useStructureReference } from "../features/studio/hooks/useStructureReference";
import { useSamplingModes } from "../features/studio/hooks/useSamplingModes";
import { useStyleReferences } from "../features/studio/hooks/useStyleReferences";
import { useGuidanceWorkflows } from "../features/studio/hooks/useGuidanceWorkflows";

interface CreateViewProps {
  status: ServiceStatus | null;
  statusError: unknown;
  draft?: GenerationDraft | null;
  onDraftChange?: (draft: GenerationDraft) => void;
  onDraftFlush?: () => void;
  remix?: PendingGenerationRemix | null;
  onRemixHandled?: (token: number) => void;
  onAccepted: (job: Job) => void;
  onNotify: (input: NotificationInput) => void;
  queueEachLine?: boolean;
  onQueueEachLineChange?: (enabled: boolean) => void;
}

function CreateViewComponent({
  status,
  statusError,
  draft = null,
  onDraftChange,
  onDraftFlush,
  remix = null,
  onRemixHandled,
  onAccepted,
  onNotify,
  queueEachLine: controlledQueueEachLine,
  onQueueEachLineChange,
}: CreateViewProps) {
  const { locale, t } = useI18n();
  const c = useCallback(
    (key: string, params?: ComposerTextParams) =>
      composerText(locale, key, params),
    [locale],
  );
  const initialRemixRef = useRef(remix);
  const initialRemix = initialRemixRef.current;
  const initialDraftRef = useRef(draft);
  const initialDraft = initialDraftRef.current;
  const initialOverrides =
    initialRemix?.values ?? initialDraft?.values ?? {};
  // Set when a visual-guidance recipe is applied; the guidance source is
  // chosen after that recipe's values render (see useGuidanceWorkflows).
  const guidanceAfterRecipeRef = useRef(false);
  const restoredSeedRef = useRef(
    initialOverrides.seed && initialOverrides.seed !== "random"
      ? initialOverrides.seed
      : null,
  );
  const [{ values, overrides }, dispatchForm] = useReducer(
    studioFormReducer,
    initialOverrides,
    initialStudioFormState,
  );
  const latestOverridesRef = useRef(overrides);
  latestOverridesRef.current = overrides;
  const standardSamplingRef = useRef({
    steps: values.steps,
    cfg: values.cfg,
    sampler: values.sampler,
    scheduler: values.scheduler,
  });
  const [defaults, setDefaults] = useState<GenerationDefaults | null>(null);
  const [options, setOptions] = useState<ComposerOptions | null>(null);
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [recipesLoaded, setRecipesLoaded] = useState(false);
  const [defaultRecipeId, setDefaultRecipeId] = useState("");
  const [originalRecipeId, setOriginalRecipeId] = useState("");
  const [selectedRecipeId, setSelectedRecipeId] = useState(
    initialRemix ? "" : (initialDraft?.recipeId ?? ""),
  );
  const recipeSelectionEstablishedRef = useRef(
    Boolean(initialRemix || initialDraft),
  );
  const [recipeEditorOpen, setRecipeEditorOpen] = useState(false);
  const [recipeName, setRecipeName] = useState("");
  const [recipeDescription, setRecipeDescription] = useState("");
  const [recipeBusy, setRecipeBusy] = useState(false);
  const [recipeError, setRecipeError] = useState<string | null>(null);
  const [confirmingRecipeAction, setConfirmingRecipeAction] =
    useState<RecipeConfirmation>(null);
  const [pendingRecipeId, setPendingRecipeId] = useState<string | null>(
    null,
  );
  const [switchCopyEditorOpen, setSwitchCopyEditorOpen] = useState(false);
  const [recipeMenuOpen, setRecipeMenuOpen] = useState(false);
  const [openSettings, setOpenSettings] = useState<Set<StudioSettingsGroup>>(
    () =>
      new Set(
        initialRemix
          ? STUDIO_SETTINGS_GROUPS
          : ["generation", "upscale"],
      ),
  );
  const [attempted, setAttempted] = useState(false);
  const [touched, setTouched] = useState<Set<GenerationField>>(new Set());
  const [submitting, setSubmitting] = useState(false);
  const [localQueueEachLine, setLocalQueueEachLine] = useState(false);
  const queueEachLine = controlledQueueEachLine ?? localQueueEachLine;
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [draftOnly, setDraftOnly] = useState(initialDraft?.draftOnly ?? false);
  const [repeatCount, setRepeatCount] = useState<1 | 2 | 4 | 8>(1);
  const [configurationError, setConfigurationError] = useState<string | null>(
    null,
  );
  const initialStructureReference =
    initialRemix?.structureControl?.reference ??
    initialDraft?.structureControl?.reference ??
    null;
  const initialVisualGuidanceSource: VisualGuidanceSource =
    initialRemix?.structureControl?.reference
      ? "reference"
      : initialDraft?.visualGuidance?.source ??
        (initialStructureReference
          ? "reference"
          : initialOverrides.visualRelayMode &&
              initialOverrides.visualRelayMode !== "off"
            ? "generated"
            : "off");
  const [structureReference, setStructureReference] =
    useState<IdentityReference | null>(initialStructureReference);
  const [visualGuidanceSource, setVisualGuidanceSource] =
    useState<VisualGuidanceSource>(initialVisualGuidanceSource);
  const lastVisualGuidanceSourceRef = useRef<ActiveVisualGuidanceSource>(
    initialDraft?.visualGuidance?.lastSource ??
      (initialStructureReference
        ? "reference"
        : initialVisualGuidanceSource === "reference"
          ? "reference"
          : "generated"),
  );
  const lastVisualRelayModeRef = useRef<Exclude<VisualRelayMode, "off">>(
    initialDraft?.visualGuidance?.lastRelayMode ??
      (initialOverrides.visualRelayMode === "fidelity"
        ? "fidelity"
        : "fast"),
  );
  const [structureUploadBusy, setStructureUploadBusy] = useState(false);
  const [structureUploadError, setStructureUploadError] =
    useState<string | null>(null);
  const initialStyleReference =
    initialRemix?.styleReference ??
    initialDraft?.styleReference ??
    { enabled: false, references: [] };
  const [styleReferenceEnabled, setStyleReferenceEnabled] = useState(
    initialStyleReference.enabled,
  );
  const [styleReferences, setStyleReferences] = useState<IdentityReference[]>(
    initialStyleReference.references,
  );
  const [styleReferenceUploadBusy, setStyleReferenceUploadBusy] =
    useState(false);
  const [styleReferenceUploadError, setStyleReferenceUploadError] =
    useState<string | null>(null);
  const [editUploadBusy, setEditUploadBusy] = useState({
    source: false,
    mask: false,
  });
  const editUploadSeqRef = useRef({ source: 0, mask: 0 });
  const anyEditUploadBusy = editUploadBusy.source || editUploadBusy.mask;
  const [
    unavailableStyleReferenceIds,
    setUnavailableStyleReferenceIds,
  ] = useState<ReadonlySet<string>>(() => new Set());
  const styleReferenceRestoreRef =
    useRef<Partial<GenerationFormValues> | null>(null);
  const styleReferenceGuidanceRestoreRef =
    useRef<VisualGuidanceSource | null>(null);
  const recipeDataReady = defaults !== null && recipesLoaded;
  const [descriptionDialog, setDescriptionDialog] = useState<
    ImageDescriptionSession & { open: boolean }
  >({
    open: false,
    file: null,
    description: "",
    loading: false,
    error: null,
  });
  const descriptionRequestRef = useRef(0);
  const descriptionAbortRef = useRef<AbortController | null>(null);
  useEffect(
    () => () => {
      descriptionAbortRef.current?.abort();
    },
    [],
  );
  const latestValuesRef = useRef(values);
  const selectedBackend = options?.model_backends?.[values.model];
  const backendCaps = resolveBackendCapabilities(selectedBackend);
  // A non-standard workflow is summarized by its published preset label.
  const activeWorkflowPreset = backendCaps.usesMossWorkflow && values.mossWorkflow !== "standard"
    ? composerWorkflow(selectedBackend, values.mossWorkflow)
    : undefined;
  const latentControlsAvailable = backendCaps.supportsRefine;
  const loraControlsAvailable = backendCaps.supportsLoras;
  const cfgAvailable = backendCaps.supportsCfg;
  const negativeGuidanceAvailable = backendCaps.supportsNegativeGuidance;
  const anatomyReviewAvailable = backendCaps.supportsAnatomyReview;
  const genericEditModes = selectedBackend?.edit_modes?.filter((mode) => mode !== "identity") ?? [];
  latestValuesRef.current = values;
  const latestVisualGuidanceSourceRef = useRef(visualGuidanceSource);
  latestVisualGuidanceSourceRef.current = visualGuidanceSource;
  const structureControlCapability = options?.structure_control;
  const styleReferenceCapability = options?.style_reference;
  const styleReferenceAvailable =
    styleReferenceCapability?.available === true;
  const {
    styleReferenceCharacterPaths,
    styleReferenceCompatiblePaths,
  } = useMemo(
    () => {
      const characterPaths = new Set<string>();
      const compatiblePaths = new Set<string>();
      for (const collection of options?.lora_collections ?? []) {
        for (const item of collection.items) {
          if (collection.kind === "character") {
            characterPaths.add(item.path);
            compatiblePaths.add(item.path);
          } else if (item.compatibility.style_reference === true) {
            compatiblePaths.add(item.path);
          }
        }
      }
      return {
        styleReferenceCharacterPaths: characterPaths,
        styleReferenceCompatiblePaths: compatiblePaths,
      };
    },
    [options?.lora_collections],
  );
  const structureControlModes = useMemo(() => {
    if (!structureControlCapability?.available) return [];
    const modes = structureControlCapability.modes ?? [{
      id: "fast" as const,
      label: "Fast",
      description:
        "Preserve composition and pose with visual grounding and Depth.",
      available: true,
      compatible_models: structureControlCapability.compatible_models,
    }];
    return modes
      .filter(
        (mode) =>
          mode.available !== false &&
          mode.compatible_models.includes(values.model),
      )
      .map((mode) => ({
        ...mode,
        label: c(mode.label),
        description: c(mode.description),
      }));
  }, [c, structureControlCapability, values.model]);
  const structureControlAvailable = structureControlModes.some(
    (mode) => mode.id === values.structureControlMode,
  );
  const structureControlSourceAvailable = structureControlModes.length > 0;
  const activeStructureReference =
    visualGuidanceSource === "reference" ? structureReference : null;
  const promptQueue = useMemo(
    () =>
      planPromptQueue(values, queueEachLine, locale, {
        backend: selectedBackend,
        identityEnabled: false,
        structureControlAvailable,
        structureControlReference: activeStructureReference,
        styleReferenceAvailable,
        styleReferenceEnabled,
        styleReferences,
        unavailableStyleReferenceIds,
        characterPaths: styleReferenceCharacterPaths,
        styleReferenceCompatiblePaths,
      }),
    [
      locale,
      structureControlAvailable,
      activeStructureReference,
      styleReferenceAvailable,
      styleReferenceEnabled,
      styleReferenceCharacterPaths,
      styleReferenceCompatiblePaths,
      styleReferences,
      unavailableStyleReferenceIds,
      queueEachLine,
      values,
      selectedBackend,
    ],
  );
  const promptQueueOverLimit =
    queueEachLine &&
    promptQueue.totalBytes > MAX_MULTILINE_PROMPT_BYTES;
  const validation = promptQueue.validation;
  const settingsValidationValuesRef = useRef<GenerationFormValues>(values);
  const settingsOnlyKey = useMemo(() => {
    const { prompt: _prompt, ...rest } = values;
    return JSON.stringify(rest);
  }, [values]);
  settingsValidationValuesRef.current = values;
  const settingsValidation = useMemo(
    () => validateGenerationSettings(settingsValidationValuesRef.current, locale, selectedBackend),
    [settingsOnlyKey, locale, selectedBackend],
  );
  const formRef = useRef<HTMLFormElement>(null);
  const recipeNameRef = useRef<HTMLInputElement>(null);
  const saveRecipeRef = useRef<HTMLButtonElement>(null);
  const recipeMenuRef = useRef<HTMLDivElement>(null);
  const recipeMenuButtonRef = useRef<HTMLButtonElement>(null);
  const recipeMenu = useDismissiblePopover({
    open: recipeMenuOpen,
    containerRef: recipeMenuRef,
    triggerRef: recipeMenuButtonRef,
    onOpen: () => setRecipeMenuOpen(true),
    onClose: () => setRecipeMenuOpen(false),
    initialFocusSelector: '[role="menuitem"]:not(:disabled)',
    keyboardNavigation: true,
  });
  const recipeEditorReturnTargetRef = useRef<"save" | "more">("save");
  const recipeSwitchCancelRef = useRef<HTMLButtonElement>(null);
  const recipeManagementCancelRef = useRef<HTMLButtonElement>(null);
  const restoreRecipeFocusRef = useRef(false);
  const deploymentSizes = options?.sizes ?? [];
  const standardSizes = selectedBackend?.sizes ?? deploymentSizes;
  const visualRelayModes = useMemo(
    () => composeVisualRelayModes(locale, options?.visual_relay_modes),
    [locale, options?.visual_relay_modes],
  );
  const generatedVisualRelayModes = useMemo<
    ComposerChoiceOption<Exclude<VisualRelayMode, "off">>[]
  >(
    () =>
      options
        ? visualRelayModes
            .filter(isActiveVisualRelayMode)
            .filter(
              (mode) =>
                !mode.compatible_models ||
                mode.compatible_models.includes(values.model),
            )
        : [],
    [options, values.model, visualRelayModes],
  );
  const visualRelayPresets = options?.visual_relay_presets;
  const selectedEnhancementPreset = matchingEnhancementType(options?.enhancement?.presets ?? [], values);
  const carriedPresetSizes = options?.enhancement?.presets
    .map((preset) => preset.sizes)
    .find(
      (presetSizes) =>
        presetSizes &&
        matchingSize(presetSizes, values.width, values.height),
    );
  const sizes = selectedBackend?.sizes ??
    selectedEnhancementPreset?.sizes ?? carriedPresetSizes ?? standardSizes;
  const selectedSize = matchingSize(sizes, values.width, values.height);
  const toggleSettings = (group: StudioSettingsGroup) => {
    setOpenSettings((current) => {
      const next = new Set(current);
      if (next.has(group)) next.delete(group);
      else next.add(group);
      return next;
    });
  };

  const revealInvalidSettings = (errors: GenerationErrors) => {
    setOpenSettings((current) => {
      const next = new Set(current);
      for (const group of STUDIO_SETTINGS_GROUPS) {
        if (STUDIO_SETTINGS_FIELDS[group].some((field) => errors[field])) {
          next.add(group);
        }
      }
      return next;
    });
  };

  useEffect(() => {
    onDraftChange?.({
      values: {
        ...overrides,
        ...(Object.keys(overrides).some((field) => field.startsWith("dlss5"))
          ? dlss5FormValues(values) : {}),
      },
      recipeId: selectedRecipeId,
      ...(draftOnly ? {draftOnly: true} : {}),
      identityEnabled: false,
      identity: {
        subject: null,
        scene: null,
      },
      structureControl: {
        reference: structureReference,
      },
      styleReference: {
        enabled: styleReferenceEnabled,
        references: styleReferences,
      },
      visualGuidance: {
        source: visualGuidanceSource,
        lastSource: lastVisualGuidanceSourceRef.current,
        lastRelayMode: lastVisualRelayModeRef.current,
      },
    });
  }, [
    overrides,
    values.dlss5Enabled,
    values.dlss5Position,
    values.dlss5Intensity,
    values.dlss5Style,
    values.dlss5Tone,
    values.dlss5Structure,
    values.dlss5Skin,
    values.dlss5AutoMask,
    values.dlss5Seed,
    selectedRecipeId,
    draftOnly,
    structureReference,
    styleReferenceEnabled,
    styleReferences,
    visualGuidanceSource,
    onDraftChange,
  ]);

  useEffect(() => onDraftFlush, [onDraftFlush]);

  useEffect(() => {
    if (recipeEditorOpen || switchCopyEditorOpen) {
      recipeNameRef.current?.focus();
      recipeNameRef.current?.select();
    } else if (restoreRecipeFocusRef.current) {
      restoreRecipeFocusRef.current = false;
      const target =
        recipeEditorReturnTargetRef.current === "more"
          ? recipeMenuButtonRef.current
          : saveRecipeRef.current;
      target?.focus({ preventScroll: true });
    }
  }, [switchCopyEditorOpen, recipeEditorOpen]);

  const reportConfigurationLoadError = useEffectEvent((error: unknown) => {
    setConfigurationError(
      c("Could not load {surface} configuration: {error}", {
        surface: c("Studio"),
        error: errorMessage(error),
      }),
    );
  });

  const reportRecipeLoadError = useEffectEvent((error: unknown) => {
    onNotify({
      key: "studio:recipes",
      tone: "error",
      title: c("Could not load recipes"),
      description: errorMessage(error),
    });
  });

  const appliedDefaultsRef = useRef<GenerationDefaults | null>(null);
  const applyDefaults = useEffectEvent((response: GenerationDefaults) => {
    if (appliedDefaultsRef.current === response) {
      return;
    }
    appliedDefaultsRef.current = response;
    const hydratedDefaults = formFromDefaults(
      INITIAL_GENERATION_FORM,
      response,
    );
    const hydratedValues = {
      ...hydratedDefaults,
      ...latestOverridesRef.current,
    };
    standardSamplingRef.current = {
      steps:
        hydratedValues.performanceMode === "standard" &&
          hydratedValues.variationMode === "stable"
          ? hydratedValues.steps
          : String(DEFAULT_COMPOSER_STEPS),
      cfg: hydratedValues.cfg,
      sampler: hydratedValues.sampler,
      scheduler: hydratedValues.scheduler,
    };
    setConfigurationError(null);
    setDefaults(response);
    setOptions(response.options);
    setDefaultRecipeId(response.default_recipe_id);
    setOriginalRecipeId(response.original_recipe_id);
    if (!recipeSelectionEstablishedRef.current) {
      recipeSelectionEstablishedRef.current = true;
      setSelectedRecipeId(response.default_recipe_id);
    }
    dispatchForm({
      type: "hydrate-defaults",
      values: hydratedDefaults,
      visualRelayPresets: response.options.visual_relay_presets,
      modelBackends: response.options.model_backends,
    });
  });

  const appliedRecipesRef = useRef<RecipesResponse | null>(null);
  const applyRecipes = useEffectEvent((response: RecipesResponse) => {
    if (appliedRecipesRef.current === response) {
      return;
    }
    appliedRecipesRef.current = response;
    setRecipes(response.recipes);
    setRecipesLoaded(true);
    setDefaultRecipeId(response.default_recipe_id);
    setOriginalRecipeId(response.original_recipe_id);
  });

  // Returning to the Studio paints the last configuration before the
  // revalidating fetches below settle.
  useLayoutEffect(() => {
    const cachedDefaults = api.cachedDefaults();
    if (cachedDefaults) {
      applyDefaults(cachedDefaults);
    }
    const cachedRecipes = api.cachedRecipes();
    if (cachedRecipes) {
      applyRecipes(cachedRecipes);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api
      .defaults(controller.signal)
      .then(applyDefaults)
      .catch((error) => {
        if (!controller.signal.aborted) {
          reportConfigurationLoadError(error);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api
      .recipes(controller.signal)
      .then(applyRecipes)
      .catch((error) => {
        if (!controller.signal.aborted) {
          reportRecipeLoadError(error);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!initialRemix) {
      return;
    }
    onRemixHandled?.(initialRemix.token);
    const frame = window.requestAnimationFrame(() => {
      formRef.current?.querySelector<HTMLTextAreaElement>("#prompt")?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [initialRemix, onRemixHandled]);

  const displayedError = (field: GenerationField): string | undefined => {
    if (!attempted && !touched.has(field)) {
      return undefined;
    }
    return validation.errors[field] ?? settingsValidation.errors[field];
  };

  const setField = useCallback(
    <K extends keyof GenerationFormValues>(
      field: K,
      value: GenerationFormValues[K],
    ) => {
      const nextBackend = typeof value === "string" ? options?.model_backends?.[value] : undefined;
      // Unknown models (list not loaded yet) keep their current settings.
      const backendId = (model: string) => options?.model_backends?.[model]?.id ?? "";
      const samplingProfile = (model: string) =>
        options?.model_backends?.[model]?.sampling_profile ?? "";
      const backendChanged = typeof value === "string"
        && backendId(value) !== backendId(latestValuesRef.current.model);
      const samplingProfileChanged = typeof value === "string"
        && samplingProfile(value) !== samplingProfile(latestValuesRef.current.model);
      if (field === "model" && typeof value === "string" && (backendChanged || samplingProfileChanged)) {
        const prevBackend = options?.model_backends?.[latestValuesRef.current.model];
        const withoutCfg = nextBackend ? !nextBackend.guidance_modes.includes("cfg") : false;
        const nextSizes = nextBackend?.sizes ?? deploymentSizes;
        const remapped = remapFraming(latestValuesRef.current, sizes, nextSizes);
        const multiple = nextBackend?.resolution.multiple ?? 8;
        const snap = (dim: string) => {
          const n = Number(dim);
          if (!Number.isFinite(n) || n <= 0) return dim;
          return String(Math.max(multiple, Math.round(n / multiple) * multiple));
        };
        const sameLoraFamily = Boolean(
          nextBackend &&
          prevBackend &&
          nextBackend.family === prevBackend.family &&
          nextBackend.lora_formats.length > 0,
        );
        const nextDecodeVae = (() => {
          if (nextBackend && !nextBackend.backend_params.includes("decode_vae")) return "";
          const allowed = nextBackend?.decode_vaes ?? [];
          const currentVae = latestValuesRef.current.decodeVae;
          if (allowed.length > 0) {
            if (currentVae && allowed.includes(currentVae)) return currentVae;
            if (defaults?.params.decode_vae && allowed.includes(defaults.params.decode_vae)) {
              return defaults.params.decode_vae;
            }
            return allowed[0];
          }
          return nextBackend ? "" : latestValuesRef.current.decodeVae;
        })();
        dispatchForm({
          type: "patch-fields",
          values: {
            model: value,
            width: snap(remapped.width),
            height: snap(remapped.height),
            // Each model's sampling presets come from the service.
            ...(nextBackend ? {
              steps: String(nextBackend.default_steps),
              cfg: String(nextBackend.default_cfg),
              sampler: nextBackend.default_sampler,
              scheduler: nextBackend.default_scheduler,
            } : {}),
            performanceMode: "standard", variationMode: "stable",
            mossWorkflow: "standard",
            workflow: "standard",
            ...(latestValuesRef.current.editMode && !nextBackend?.edit_modes?.includes(latestValuesRef.current.editMode)
              ? { editMode: "", editSource: "", editReferences: [], editMask: "", editResolution: "", editUseSourceSize: false } : {}),
            ...(sameLoraFamily ? {} : { loras: [] }),
            // Refine LoRAs follow the main model when Refine reuses it.
            ...(sameLoraFamily || latestValuesRef.current.tiledRedrawModel ? {} : { tiledRedrawLoras: [] }),
            decodeVae: nextDecodeVae,
            negativeGuidanceStrength: "0", anatomyReview: false,
            visualRelayMode: "off",
            ...(() => {
              const currentNeg = latestValuesRef.current.negativePrompt.trim();
              const targetDefaultNeg = nextBackend?.default_negative_prompt ?? "";
              if (withoutCfg) return { negativePrompt: "" };
              if (targetDefaultNeg) {
                if (
                  !currentNeg ||
                  currentNeg === NEGATIVE_PROMPT_SUGGESTION ||
                  currentNeg === c(NEGATIVE_PROMPT_SUGGESTION)
                ) {
                  return { negativePrompt: targetDefaultNeg };
                }
                return {};
              }
              if (prevBackend?.default_negative_prompt && currentNeg === prevBackend.default_negative_prompt) {
                return { negativePrompt: "" };
              }
              return {};
            })(),
            ...(latestValuesRef.current.tiledRedrawEnabled && !latestValuesRef.current.tiledRedrawModel
              && !(nextBackend?.capabilities.includes("finish.tiled-redraw"))
              ? {
                  tiledRedrawEnabled: false, colorMatchEnabled: false,
                  ...enhancementTypeFields(options?.enhancement?.presets ?? [], {
                    ...latestValuesRef.current, tiledRedrawEnabled: false, colorMatchEnabled: false,
                  }),
                }
              : latestValuesRef.current.tiledRedrawEnabled && !latestValuesRef.current.tiledRedrawModel
                && nextBackend?.refine_defaults
                ? {
                    tiledRedrawSteps: String(nextBackend.refine_defaults.steps),
                    tiledRedrawDenoise: String(nextBackend.refine_defaults.denoise),
                    tiledRedrawSampler: nextBackend.refine_defaults.sampler,
                    tiledRedrawScheduler: nextBackend.refine_defaults.scheduler,
                    tiledRedrawUpscaleBy: String(nextBackend.refine_defaults.upscale_by),
                    colorMatchEnabled: nextBackend.refine_defaults.color_match,
                  }
                : {}),
          },
        });
        setStyleReferenceEnabled(false);
        setVisualGuidanceSource("off");
        setStructureReference(null);
      } else if ((field === "mossWorkflow" || field === "workflow") && typeof value === "string") {
        const workflow = selectedBackend?.composer?.workflows.find((item) => item.id === value);
        dispatchForm({
          type: "patch-fields",
          values: {
            [field]: value,
            ...(field === "mossWorkflow" ? { workflow: value } : {}),
            // Workflow presets come from the service.
            ...(workflow ? {
              ...(workflow.steps != null ? { steps: String(workflow.steps) } : {}),
              ...(workflow.sampler ? { sampler: workflow.sampler as GenerationFormValues["sampler"] } : {}),
              ...(workflow.scheduler ? { scheduler: workflow.scheduler as GenerationFormValues["scheduler"] } : {}),
            } : {}),
          },
        });
      } else {
        dispatchForm({ type: "patch-fields", values: { [field]: value } });
      }
      if (field === "model" && latestValuesRef.current.editMode && nextBackend && !nextBackend.edit_modes?.includes(latestValuesRef.current.editMode)) {
        setSubmitError(c("The selected model does not support the current edit mode; edit inputs were cleared."));
      } else {
        setSubmitError(null);
      }
    },
    [
      c,
      defaults?.params.decode_vae,
      deploymentSizes,
      options?.enhancement?.presets,
      options?.model_backends,
      selectedBackend,
      sizes,
    ],
  );

  const {
    removeStyleReference,
    setStyleReferenceMode,
    setStyleReferencePreviewAvailable,
    swapStyleReferences,
    uploadStyleReference,
  } = useStyleReferences({
    c,
    dispatchForm,
    options,
    setStyleReferenceEnabled,
    setStyleReferenceUploadBusy,
    setStyleReferenceUploadError,
    setStyleReferences,
    setSubmitError,
    setTouched,
    setUnavailableStyleReferenceIds,
    setVisualGuidanceSource,
    styleReferenceAvailable,
    styleReferenceCapability,
    styleReferenceCompatiblePaths,
    styleReferenceEnabled,
    styleReferenceGuidanceRestoreRef,
    styleReferenceRestoreRef,
    styleReferences,
    values,
    visualGuidanceSource,
  });

  const {
    restoreStandardModes,
    selectPerformanceMode,
    selectVariationMode,
  } = useSamplingModes({
    dispatchForm,
    setSubmitError,
    setVisualGuidanceSource,
    standardSamplingRef,
    values,
  });

  useEffect(() => {
    if (values.visualRelayMode === "off") return;
    lastVisualRelayModeRef.current = values.visualRelayMode;
    lastVisualGuidanceSourceRef.current = "generated";
    if (visualGuidanceSource !== "generated") {
      setVisualGuidanceSource("generated");
    }
  }, [values.visualRelayMode, visualGuidanceSource]);

  useEffect(() => {
    if (
      visualGuidanceSource !== "off" &&
      (values.performanceMode !== "standard" ||
        values.variationMode !== "stable")
    ) {
      restoreStandardModes();
    }
  }, [
    restoreStandardModes,
    values.performanceMode,
    values.variationMode,
    visualGuidanceSource,
  ]);

  useEffect(() => {
    if (!options || visualGuidanceSource === "off") return;
    const generatedAvailable = generatedVisualRelayModes.length > 0;
    const referenceAvailable = structureControlSourceAvailable;
    if (visualGuidanceSource === "generated") {
      if (!generatedAvailable) {
        if (referenceAvailable) {
          lastVisualGuidanceSourceRef.current = "reference";
          setVisualGuidanceSource("reference");
          setField("visualRelayMode", "off");
        } else {
          setVisualGuidanceSource("off");
          setField("visualRelayMode", "off");
        }
      } else if (
        !generatedVisualRelayModes.some(
          (mode) => mode.id === values.visualRelayMode,
        )
      ) {
        const mode = generatedVisualRelayModes[0].id;
        lastVisualRelayModeRef.current = mode;
        setField("visualRelayMode", mode);
      }
    } else if (
      visualGuidanceSource === "reference" &&
      !referenceAvailable
    ) {
      if (generatedAvailable) {
        const mode = generatedVisualRelayModes[0].id;
        lastVisualGuidanceSourceRef.current = "generated";
        lastVisualRelayModeRef.current = mode;
        setVisualGuidanceSource("generated");
        setField("visualRelayMode", mode);
      } else {
        setVisualGuidanceSource("off");
      }
    }
  }, [
    generatedVisualRelayModes,
    options,
    setField,
    structureControlSourceAvailable,
    values.visualRelayMode,
    visualGuidanceSource,
  ]);

  useEffect(() => {
    if (
      !structureReference ||
      structureControlModes.length === 0 ||
      structureControlModes.some(
        (mode) => mode.id === values.structureControlMode,
      )
    ) {
      return;
    }
    setField("structureControlMode", structureControlModes[0].id);
  }, [
    setField,
    structureControlModes,
    structureReference,
    values.structureControlMode,
  ]);

  useEffect(() => {
    if (!values.tiledRedrawEnabled || visualGuidanceSource === "off") {
      return;
    }
    lastVisualGuidanceSourceRef.current = visualGuidanceSource;
    if (values.visualRelayMode !== "off") {
      lastVisualRelayModeRef.current = values.visualRelayMode;
    }
    setVisualGuidanceSource("off");
    setField("visualRelayMode", "off");
    setStructureUploadError(null);
    setSubmitError(null);
  }, [
    setField,
    values.tiledRedrawEnabled,
    values.visualRelayMode,
    visualGuidanceSource,
  ]);

  const {
    removeStructureReference,
    uploadStructureReference,
  } = useStructureReference({
    c,
    lastVisualGuidanceSourceRef,
    latestValuesRef,
    latestVisualGuidanceSourceRef,
    options,
    setField,
    setStructureReference,
    setStructureUploadBusy,
    setStructureUploadError,
    setSubmitError,
    setTouched,
    setVisualGuidanceSource,
  });

  const {
    customizeVisualRelayPrefix,
    preferredVisualRelayMode,
    selectVisualRelayPreset,
  } = useVisualRelayActions({
    dispatchForm,
    generatedVisualRelayModes,
    lastVisualRelayModeRef,
    setSubmitError,
    visualRelayPresets,
  });

  const {
    selectEnhancementPreset,
    setEnhancementField,
    setEnhancementFields,
    setPipelineStage,
  } = useEnhancementActions({
    dispatchForm,
    options,
    selectedBackend,
    setSubmitError,
    sizes,
    standardSizes,
    values,
  });

  const prefillNegativePrompt = useCallback(() => {
    if (
      defaults &&
      !values.negativePrompt &&
      overrides.negativePrompt === undefined &&
      !selectedBackend?.default_negative_prompt
    ) {
      setField("negativePrompt", c(NEGATIVE_PROMPT_SUGGESTION));
    }
  }, [defaults, overrides.negativePrompt, values.negativePrompt, selectedBackend, setField, c]);

  useEffect(() => {
    if (
      formRef.current?.querySelector("#negative-prompt") ===
      document.activeElement
    ) {
      prefillNegativePrompt();
    }
  }, [prefillNegativePrompt]);

  const touch = (field: GenerationField) => {
    setTouched((current) => {
      const next = new Set(current);
      next.add(field);
      return next;
    });
  };

  const {
    describeFile,
    handleNegativePromptPaste,
    handlePromptPaste,
    useImageDescription,
  } = useImageDescriptionActions({
    descriptionAbortRef,
    descriptionDialog,
    descriptionRequestRef,
    formRef,
    setDescriptionDialog,
    setField,
    t,
  });

  const selectSize = (key: string) => {
    const preset = sizes.find(
      (option) => sizeKey(option.width, option.height) === key,
    );
    if (!preset) return;
    dispatchForm({
      type: "patch-fields",
      values: {
        width: String(preset.width),
        height: String(preset.height),
      },
    });
    setSubmitError(null);
  };

  const setLoras = (update: (stack: LoraSelection[]) => LoraSelection[]) => {
    const loras = update(values.loras);
    dispatchForm({
      type: "patch-fields",
      values: {
        loras,
        ...(loras.length > 0 && values.variationMode === "explore"
          ? {
              variationMode: "stable" as const,
              ...standardSamplingRef.current,
            }
          : {}),
      },
    });
    setSubmitError(null);
  };

  const compatibleLoraCollections = useMemo(() => {
    const raw = options?.lora_collections ?? [];
    const families = selectedBackend?.lora_families;
    if (!families || families.length === 0) return raw;
    const allowed = new Set(families);
    return raw
      .map((collection) => ({
        ...collection,
        items: collection.items.filter((item) => {
          const compat = item.compatibility ?? {};
          const declared: string[] = [];
          for (const key of ["families", "base_models", "backends"] as const) {
            const val = compat[key];
            if (Array.isArray(val)) {
              for (const entry of val) {
                if (typeof entry === "string") declared.push(entry);
              }
            }
          }
          const targets = declared.length > 0 ? declared : ["krea2"];
          return targets.some((family) => allowed.has(family));
        }),
      }))
      .filter((collection) => collection.items.length > 0);
  }, [options?.lora_collections, selectedBackend?.lora_families]);

  const stack = values.loras;
  const loraCatalog = useMemo(
    () =>
      createLocalizedLoraCatalog(compatibleLoraCollections, locale),
    [compatibleLoraCollections, locale],
  );
  const {
    itemsByPath: semanticItemsByPath,
    characterItems,
    stackableItems,
    characterPaths,
  } = loraCatalog;
  const selectedCharacter =
    stack.find((entry) => characterPaths.has(entry.name)) ?? null;
  const styleStack = stack.filter(
    (entry) => !characterPaths.has(entry.name),
  );
  const activeStyleItems = styleReferenceEnabled
    ? stackableItems.filter((item) =>
      styleReferenceCompatiblePaths.has(item.path)
    )
    : stackableItems;
  const unusedStyles = activeStyleItems.filter(
    (item) => !stack.some((entry) => entry.name === item.path),
  );
  const triggerBuckets = loraTriggerBuckets(stack, semanticItemsByPath);

  const setLoraTriggers = (
    path: string,
    triggers: string[],
    triggerDisabled = false,
  ) => {
    setLoras((current) =>
      current.map((entry) =>
        entry.name === path
          ? {
              ...entry,
              triggers,
              ...(triggerDisabled
                ? { trigger_disabled: true }
                : { trigger_disabled: undefined }),
            }
          : entry,
      ),
    );
  };

  const setCharacter = (path: string) => {
    const selected = characterItems.find((item) => item.path === path);
    setLoras((current) =>
      selectCharacterInStack(current, selected, characterPaths),
    );
  };

  const selectedRecipe =
    recipes.find((recipe) => recipe.id === selectedRecipeId) ?? null;
  const recipeDisplayName = (recipe: Recipe) =>
    recipe.id === originalRecipeId ? c("Original") : recipe.name;
  const formForRecipe = (
    recipe: Recipe,
    baseDefaults: GenerationDefaults | null = defaults,
  ): GenerationFormValues => ({
    ...formFromRecipe(
      baseDefaults
        ? formFromDefaults(INITIAL_GENERATION_FORM, baseDefaults)
        : INITIAL_GENERATION_FORM,
      recipe,
      visualRelayPresets,
      undefined,
      options?.model_backends?.[recipe.params.model],
    ),
    ...(recipe.id === originalRecipeId && restoredSeedRef.current !== null
      ? { seed: restoredSeedRef.current }
      : {}),
  });
  const selectedRecipeForm = selectedRecipe
    ? formForRecipe(selectedRecipe)
    : null;
  const recipeDirty =
    selectedRecipeForm !== null &&
    canonicalRecipeFingerprint(selectedRecipeForm) !==
      canonicalRecipeFingerprint(values);
  const currentRecipeSnapshot = canonicalRecipeFingerprint(values);
  const matchingSavedRecipe =
    recipes.find(
      (recipe) =>
        recipe.id === defaultRecipeId &&
        canonicalRecipeFingerprint(formForRecipe(recipe)) ===
          currentRecipeSnapshot,
    ) ??
    recipes.find(
      (recipe) =>
        canonicalRecipeFingerprint(formForRecipe(recipe)) ===
          currentRecipeSnapshot,
    ) ??
    null;
  const matchesSavedRecipe = matchingSavedRecipe !== null;
  const hasUnsavedRecipeChanges = selectedRecipe
    ? recipeDirty
    : recipeDataReady && !matchesSavedRecipe;
  const pendingRecipe =
    recipes.find((recipe) => recipe.id === pendingRecipeId) ?? null;

  useEffect(() => {
    if (!recipeDataReady || selectedRecipeId || !matchingSavedRecipe) {
      return;
    }
    recipeSelectionEstablishedRef.current = true;
    setSelectedRecipeId(matchingSavedRecipe.id);
  }, [matchingSavedRecipe?.id, recipeDataReady, selectedRecipeId]);

  const revealSettingsErrors = () => {
    setTouched((current) => {
      const next = new Set(current);
      for (const [field, error] of Object.entries(settingsValidation.errors)) {
        if (error) {
          next.add(field as GenerationField);
        }
      }
      return next;
    });
    revealInvalidSettings(settingsValidation.errors);
    const firstError = Object.values(settingsValidation.errors).find(Boolean);
    if (firstError) {
      setSubmitError(firstError);
    }
    window.requestAnimationFrame(() => {
      const invalid = [...(formRef.current?.querySelectorAll<HTMLElement>(
        '.composer__rail [aria-invalid="true"]',
      ) ?? [])].find((el) => !el.closest("[hidden]"));
      if (invalid) {
        invalid.focus();
      } else if (firstError) {
        onNotify({
          tone: "error",
          title: c("Could not update recipe"),
          description: firstError,
        });
      }
    });
  };

  const leaveRecipeDialogsForInvalidSettings = () => {
    restoreRecipeFocusRef.current = false;
    setRecipeEditorOpen(false);
    setSwitchCopyEditorOpen(false);
    setConfirmingRecipeAction(null);
    setPendingRecipeId(null);
    setRecipeError(null);
    revealSettingsErrors();
  };

  const studioWorkflows = useMemo(() => {
    if (options?.workflows && options.workflows.length > 0) {
      return options.workflows;
    }
    if (!options) return [];
    const list: NonNullable<ComposerOptions["workflows"]> = [
      {
        id: "text-to-image",
        label: "Text to image",
        description: "Generate an image from a prompt.",
        canvas: "prompt",
        allowed_families: ["krea2", "moss_image", "qwen_image", "z_image"],
        models: options.models ?? [],
        sections: ["generation", "style", "character", "negative", "checks", "upscale", "finishing", "delivery"],
        edit_mode: null,
        max_references: 0,
        prompt_optional: false,
        supports_alpha: false,
        forces_png: false,
        supports_refine: true,
        supports_finishing: true,
      },
    ];
    const guidanceModels = Array.from(
      new Set([
        ...(options.structure_control?.compatible_models ?? []),
        ...(options.visual_relay_modes ?? []).flatMap((m) => m.compatible_models ?? []),
      ]),
    );
    if (
      options.style_reference?.available ||
      options.structure_control?.available ||
      (options.visual_relay_modes ?? []).some((m) => m.id !== "off")
    ) {
      list.push({
        id: "visual-guidance",
        label: "Visual guidance",
        description: "Guide composition or style using references or two-stage relay.",
        canvas: "guidance-references",
        allowed_families: ["krea2"],
        models: guidanceModels.length > 0 ? guidanceModels : (options.models ?? []),
        sections: ["generation", "style", "character", "negative", "checks", "upscale", "finishing", "delivery"],
        edit_mode: null,
        max_references: 2,
        prompt_optional: false,
        supports_alpha: false,
        forces_png: false,
        supports_refine: false,
        supports_finishing: true,
      });
    }
    return list;
  }, [options]);
  const activeWorkflowId: StudioWorkflowId =
    values.editMode === "remove_background"
      ? "remove-background"
      : values.editMode
        ? "image-edit"
        : visualGuidanceSource !== "off" || styleReferenceEnabled
          ? "visual-guidance"
          : "text-to-image";
  const activeWorkflow = studioWorkflows.find((wf) => wf.id === activeWorkflowId) ?? null;

  const uploadStyleFile = async (file: File, replaceIndex?: number) => {
    const fakeEvent = {
      currentTarget: { files: [file], value: "" },
    } as unknown as ChangeEvent<HTMLInputElement>;
    await uploadStyleReference(fakeEvent, replaceIndex);
  };

  const uploadDepthFile = async (file: File) => {
    const fakeEvent = {
      currentTarget: { files: [file], value: "" },
    } as unknown as ChangeEvent<HTMLInputElement>;
    await uploadStructureReference(fakeEvent);
  };

  const {
    applyRecipe,
    cancelRecipeSwitch,
    closeRecipeEditor,
    closeRecipeManagementDialog,
    createRecipe,
    deleteRecipe,
    discardAndSwitchRecipe,
    openRecipeEditor,
    requestRecipeSelection,
    returnToRecipeSwitch,
    saveAndSwitchRecipe,
    saveRecipeOnEnter,
    setAsDefault,
    updateRecipe,
  } = useRecipeActions({
    activeWorkflowId,
    c,
    defaultRecipeId,
    guidanceAfterRecipeRef,
    defaults,
    dispatchForm,
    formForRecipe,
    formRef,
    hasUnsavedRecipeChanges,
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    latestValuesRef,
    leaveRecipeDialogsForInvalidSettings,
    onNotify,
    options,
    originalRecipeId,
    pendingRecipeId,
    recipeBusy,
    recipeDataReady,
    recipeDescription,
    recipeDirty,
    recipeDisplayName,
    recipeEditorReturnTargetRef,
    recipeMenuButtonRef,
    recipeName,
    recipeSelectionEstablishedRef,
    recipeSwitchCancelRef,
    recipes,
    restoreRecipeFocusRef,
    restoredSeedRef,
    revealSettingsErrors,
    selectedRecipe,
    selectedRecipeId,
    setAttempted,
    setConfirmingRecipeAction,
    setDefaultRecipeId,
    setDefaults,
    setOptions,
    setOriginalRecipeId,
    setPendingRecipeId,
    setRecipeBusy,
    setRecipeDescription,
    setRecipeEditorOpen,
    setRecipeError,
    setRecipeMenuOpen,
    setRecipeName,
    setRecipes,
    setSelectedRecipeId,
    setStructureReference,
    setStyleReferenceEnabled,
    setSubmitError,
    setSwitchCopyEditorOpen,
    setTouched,
    setVisualGuidanceSource,
    settingsValidation,
    structureReference,
    values,
    visualRelayPresets,
  });

  const {
    applyGuidanceMode,
    guidanceCanvasMode,
    selectStudioWorkflow,
  } = useGuidanceWorkflows({
    activeWorkflowId,
    applyRecipe,
    defaultRecipeId,
    guidanceAfterRecipeRef,
    hasUnsavedRecipeChanges,
    dispatchForm,
    generatedVisualRelayModes,
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    latestValuesRef,
    options,
    preferredVisualRelayMode,
    recipes,
    setConfirmingRecipeAction,
    setField,
    setPendingRecipeId,
    setRecipeMenuOpen,
    setSelectedRecipeId,
    setStructureUploadError,
    setStyleReferenceEnabled,
    setStyleReferenceMode,
    setStyleReferenceUploadError,
    setSubmitError,
    setVisualGuidanceSource,
    structureControlCapability,
    structureControlSourceAvailable,
    structureReference,
    studioWorkflows,
    styleReferenceAvailable,
    styleReferenceEnabled,
    styleReferenceGuidanceRestoreRef,
    styleReferenceRestoreRef,
    values,
    visualGuidanceSource,
    visualRelayModes,
  });

  const maxEditRefs = selectedBackend?.max_references?.edit ?? 1;
  const multiEditRefsEnabled = maxEditRefs > 1 && values.editMode !== "remove_background";
  const allEditRefs = [
    ...(values.editSource ? [values.editSource] : []),
    ...(multiEditRefsEnabled ? (values.editReferences ?? []) : []),
  ];

  const {
    handleEditModeChange,
    handleSubmit,
    insertEditTag,
    removeEditRef,
    uploadEdit,
  } = useStudioSubmission({
    activeStructureReference,
    anyEditUploadBusy,
    c,
    dispatchForm,
    draftOnly,
    editUploadSeqRef,
    formRef,
    latestValuesRef,
    locale,
    maxEditRefs,
    multiEditRefsEnabled,
    onAccepted,
    onNotify,
    queueEachLine,
    repeatCount,
    revealInvalidSettings,
    selectedBackend,
    setAttempted,
    setEditUploadBusy,
    setField,
    setOpenSettings,
    setStructureUploadError,
    setStyleReferenceUploadError,
    setSubmitError,
    setSubmitting,
    structureControlAvailable,
    structureReference,
    structureUploadBusy,
    styleReferenceAvailable,
    styleReferenceCharacterPaths,
    styleReferenceCompatiblePaths,
    styleReferenceEnabled,
    styleReferenceUploadBusy,
    styleReferences,
    unavailableStyleReferenceIds,
    values,
    visualGuidanceSource,
  });

  const dimensionsError =
    displayedError("dimensions") ??
    displayedError("width") ??
    displayedError("height");
  const structureError =
    structureUploadError ?? displayedError("structureControl");
  const styleReferenceError =
    styleReferenceUploadError ??
    displayedError("styleReference") ??
    (styleReferenceEnabled ? displayedError("loras") : undefined);
  const basePromptError = displayedError("prompt");
  const promptError =
    basePromptError && queueEachLine && promptQueue.invalidLine !== null
      ? c("Line {line}: {error}", {
          line: promptQueue.invalidLine,
          error: basePromptError,
        })
      : basePromptError;
  const serviceWarning = statusError
    ? c("The local service is unreachable. Prompts cannot be queued right now.")
    : status && !status.ready && status.state !== "running"
      ? c("The service is not ready yet. Prompts will queue until it recovers.")
      : null;
  const stepsValue =
    values.performanceMode === "fast"
      ? 4
      : values.variationMode === "explore"
      ? 8
      : clampSteps(Number(values.steps) || DEFAULT_COMPOSER_STEPS, selectedBackend, values.mossWorkflow);
  // A remix can carry a size this deployment no longer offers, so it gets an
  // entry of its own rather than leaving the control looking unset.
  const sizeChoices = useMemo(() => {
    // The glyph carries the framing's shape, so the descriptive word it used
    // to spell out ("Widescreen", "Tall Portrait") is redundant.
    const listed = sizes.map((preset) => ({
      value: sizeKey(preset.width, preset.height),
      label: preset.ratio,
      icon: (
        <span
          className="ratio-glyph"
          data-ratio={preset.ratio}
          aria-hidden="true"
        />
      ),
    }));
    if (!selectedSize && values.width && values.height) {
      listed.push({
        value: sizeKey(values.width, values.height),
        label: c("Custom"),
        icon: (
          <span
            className="ratio-glyph"
            data-ratio="custom"
            aria-hidden="true"
          />
        ),
      });
    }
    return listed;
  }, [selectedSize, sizes, values.height, values.width, c]);
  const styleHint =
    stack.length >= MAX_LORAS
      ? c("Adapter stack full at {count}.", { count: MAX_LORAS })
      : c("Selected visual styles are blended after character controls.");
  const characterSummary = selectedCharacter
    ? (semanticItemsByPath.get(selectedCharacter.name)?.label ??
      selectedCharacter.name.replace(/\.[^.]+$/, ""))
    : c("No character");
  const selectedCharacterItem = selectedCharacter
    ? semanticItemsByPath.get(selectedCharacter.name)
    : undefined;
  const characterHint =
    loraMetadataHint(selectedCharacterItem, locale) ??
    c("Select one named character and adjust its weight.");
  const styleSummary =
    styleStack.length === 0
      ? c("Base model")
      : c(styleStack.length === 1 ? "{count} style" : "{count} styles", {
          count: styleStack.length,
        });
  const guidanceSummary =
    values.negativeGuidanceStrength === ""
      ? c("Loading guidance")
      : Number(values.negativeGuidanceStrength) > 0
        ? c("Negative guidance {strength}", {
            strength: values.negativeGuidanceStrength,
          })
        : c("Negative guidance off");
  const outputFormatLabel =
    values.outputFormat === "jpg" ? "JPEG" : values.outputFormat.toUpperCase();
  const visibleSettingsGroups = STUDIO_SETTINGS_GROUPS.filter((group) => {
    if (activeWorkflowId === "remove-background" && ["style", "character", "negative", "checks"].includes(group)) return false;
    if (!cfgAvailable && group === "negative") return false;
    if (group === "negative" && activeWorkflowId === "image-edit" && (Number(values.cfg) || 1) <= 1 && !values.negativePrompt.trim()) return false;
    if (!loraControlsAvailable && ["style", "character"].includes(group)) return false;
    if (!anatomyReviewAvailable && group === "checks") return false;
    if (group === "character") return characterItems.length > 0;
    return true;
  });
  const allVisibleSettingsOpen = visibleSettingsGroups.every((group) =>
    openSettings.has(group),
  );
  const finalSize = expectedOutputSize(values);
  const imagePipelineSummary =
    values.editMode && values.editUseSourceSize
      ? `${c("Match source")} · ${c(selectedEnhancementPreset?.label ?? "Custom")}`
      : `${selectedSize?.ratio ?? c("Custom")} · ${c(
          selectedEnhancementPreset?.label ?? "Custom",
        )}${finalSize ? ` · ${finalSize.width} × ${finalSize.height}` : ""}`;

  return (
    <div className="view create-view">
      <h1 className="sr-only">{c("Studio")}</h1>
      <StudioWorkbench formRef={formRef} onSubmit={handleSubmit}>
        <section className="composer__canvas">
          <RecipeBar
            state={{
              workflows: studioWorkflows,
              activeWorkflowId,
              workflowBusy:
                recipeBusy ||
                structureUploadBusy ||
                styleReferenceUploadBusy,
              recipes,
              selectedRecipe,
              selectedRecipeId,
              originalRecipeId,
              defaultRecipeId,
              recipeDirty,
              hasUnsavedRecipeChanges,
              busy:
                recipeBusy ||
                structureUploadBusy ||
                styleReferenceUploadBusy ||
                styleReferenceEnabled,
              ready: recipeDataReady,
              menuOpen: recipeMenuOpen,
            }}
            actions={{
              selectWorkflow: selectStudioWorkflow,
              selectRecipe: requestRecipeSelection,
              toggleMenu: () =>
                setRecipeMenuOpen((current) => !current),
              openCopyEditor: (returnTarget = "save") =>
                openRecipeEditor(false, returnTarget),
              confirmDefault: () => {
                setRecipeMenuOpen(false);
                setConfirmingRecipeAction("defaults");
              },
              confirmDelete: () => {
                setRecipeMenuOpen(false);
                setConfirmingRecipeAction("delete");
              },
              discardSelectedChanges: () => {
                if (selectedRecipe) {
                  applyRecipe(selectedRecipe.id, true);
                }
              },
              saveSelectedChanges: () => updateRecipe(),
              discardTemporaryChanges: () =>
                applyRecipe(defaultRecipeId, true),
            }}
            focus={{
              menuRef: recipeMenuRef,
              menuButtonRef: recipeMenuButtonRef,
              saveButtonRef: saveRecipeRef,
              onMenuBlur: recipeMenu.onBlur,
              onMenuButtonKeyDown: recipeMenu.onTriggerKeyDown,
            }}
            displayName={recipeDisplayName}
            text={c}
          />

          {initialRemix && (
            <div className="composer__remix" role="status">
              <Sparkles size={17} aria-hidden="true" />
              <div>
                <strong>
                  {c("Remixing {name}", {
                    name: fileName(initialRemix.source),
                  })}
                </strong>
              </div>
            </div>
          )}

          {activeWorkflowId === "visual-guidance" && (
            <GuidanceCanvas
              mode={guidanceCanvasMode}
              styleAvailable={styleReferenceAvailable}
              depthAvailable={structureControlCapability?.available === true}
              relayAvailable={visualRelayModes.some(isActiveVisualRelayMode)}
              onModeChange={applyGuidanceMode}
              styleReferences={styleReferences}
              unavailableStyleReferenceIds={unavailableStyleReferenceIds}
              styleUploadBusy={styleReferenceUploadBusy}
              styleError={styleReferenceError}
              onAddStyleReference={(file, replaceIndex) => void uploadStyleFile(file, replaceIndex)}
              onRemoveStyleReference={removeStyleReference}
              onSwapStyleReferences={swapStyleReferences}
              onStylePreviewAvailability={setStyleReferencePreviewAvailable}
              depthReference={structureReference}
              depthUploadBusy={structureUploadBusy}
              depthError={structureError}
              depthMode={values.structureControlMode}
              depthModes={structureControlModes}
              depthStrength={values.structureControlStrength}
              depthStrengthError={displayedError("structureControlStrength")}
              depthMinStrength={structureControlCapability?.min_strength}
              depthMaxStrength={structureControlCapability?.max_strength}
              onUploadDepthReference={(file) => void uploadDepthFile(file)}
              onRemoveDepthReference={removeStructureReference}
              onDepthModeChange={(mode) => setField("structureControlMode", mode)}
              onDepthStrengthChange={(value) => setField("structureControlStrength", value)}
              relayMode={values.visualRelayMode}
              relayModes={generatedVisualRelayModes}
              sourcePreset={values.visualRelaySourcePreset}
              targetPreset={values.visualRelayTargetPreset}
              sourcePrefix={values.visualRelaySourcePrefix}
              targetPrefix={values.visualRelayTargetPrefix}
              sourcePrefixError={displayedError("visualRelaySourcePrefix")}
              targetPrefixError={displayedError("visualRelayTargetPrefix")}
              sourcePresets={visualRelayPresets?.source ?? []}
              targetPresets={visualRelayPresets?.target ?? []}
              onRelayModeChange={(mode) => {
                lastVisualRelayModeRef.current = mode;
                setField("visualRelayMode", mode);
              }}
              onSourcePresetChange={(presetId) => selectVisualRelayPreset("source", presetId)}
              onTargetPresetChange={(presetId) => selectVisualRelayPreset("target", presetId)}
              onSourcePrefixChange={(val) => customizeVisualRelayPrefix("source", val)}
              onTargetPrefixChange={(val) => customizeVisualRelayPrefix("target", val)}
              onBlurSourcePrefix={() => touch("visualRelaySourcePrefix")}
              onBlurTargetPrefix={() => touch("visualRelayTargetPrefix")}
              text={c}
            />
          )}

          {values.editMode && (
            <WorkflowCanvas
              mode={values.editMode}
              backend={selectedBackend}
              references={allEditRefs}
              maxReferences={maxEditRefs}
              uploadBusy={editUploadBusy.source}
              resolution={values.editResolution ?? "1024"}
              useSourceSize={Boolean(values.editUseSourceSize)}
              sourceError={displayedError("editSource") ?? displayedError("editReferences")}
              resolutionError={displayedError("editResolution")}
              maskError={displayedError("editMask")}
              strengthValue={values.editStrength}
              strengthError={displayedError("editStrength")}
              onUploadSource={(files) => void uploadEdit(files, "source")}
              onUploadMask={(files) => void uploadEdit(files, "mask")}
              onInsertTag={insertEditTag}
              onRemoveReference={removeEditRef}
              onResolutionChange={(value) => setField("editResolution", value)}
              onUseSourceSizeChange={(useSource) => setField("editUseSourceSize", useSource)}
              onStrengthChange={(value) => setField("editStrength", value)}
              onAddTransparentPng={() => {
                const current = latestValuesRef.current.prompt.trim();
                const nextPrompt = /transparent|png|透明/i.test(current)
                  ? current
                  : current
                    ? `${current}, transparent background, output a PNG image`
                    : "transparent background, output a PNG image";
                dispatchForm({
                  type: "patch-fields",
                  values: { prompt: nextPrompt, outputFormat: "png" },
                });
              }}
              text={c}
            />
          )}

          <PromptField
            c={c}
            draft={draft}
            draftOnly={draftOnly}
            handlePromptPaste={handlePromptPaste}
            locale={locale}
            onQueueEachLineChange={onQueueEachLineChange}
            options={options}
            promptError={promptError}
            promptQueue={promptQueue}
            promptQueueOverLimit={promptQueueOverLimit}
            queueEachLine={queueEachLine}
            setAttempted={setAttempted}
            setDraftOnly={setDraftOnly}
            setField={setField}
            setLocalQueueEachLine={setLocalQueueEachLine}
            setLoraTriggers={setLoraTriggers}
            setSubmitError={setSubmitError}
            status={status}
            submitting={submitting}
            touch={touch}
            triggerBuckets={triggerBuckets}
            values={values}
          />

          {descriptionDialog.open && (
            <ImageDescriptionPanel
              session={descriptionDialog}
              hasPrompt={Boolean(values.prompt.trim())}
              onClose={() => {
                setDescriptionDialog((current) => ({
                  ...current,
                  open: false,
                }));
                window.requestAnimationFrame(() => {
                  formRef.current
                    ?.querySelector<HTMLButtonElement>(".button--describe")
                    ?.focus();
                });
              }}
              onFile={(file) => void describeFile(file)}
              onDescriptionChange={(description) =>
                setDescriptionDialog((current) => ({ ...current, description }))
              }
              onRetry={() => {
                if (descriptionDialog.file) {
                  void describeFile(descriptionDialog.file);
                }
              }}
              onUse={useImageDescription}
            />
          )}

          {serviceWarning && (
            <p className="composer__service-note" role="status">
              <CircleAlert size={15} aria-hidden="true" />
              {serviceWarning}
            </p>
          )}

          {configurationError ||
          (attempted && !validation.payload) ||
          submitError ? (
            <div className="composer__error-summary" role="alert">
              <CircleAlert size={17} aria-hidden="true" />
              <span>
                {configurationError ??
                  submitError ??
                  Object.values(validation.errors)[0] ??
                  c("Review the highlighted fields before generating.")}
              </span>
            </div>
          ) : null}

          <ComposerFooter
            activeWorkflowId={activeWorkflowId}
            anyEditUploadBusy={anyEditUploadBusy}
            c={c}
            defaults={defaults}
            descriptionDialog={descriptionDialog}
            draft={draft}
            draftOnly={draftOnly}
            locale={locale}
            promptQueue={promptQueue}
            promptQueueOverLimit={promptQueueOverLimit}
            queueEachLine={queueEachLine}
            repeatCount={repeatCount}
            setDescriptionDialog={setDescriptionDialog}
            setRepeatCount={setRepeatCount}
            structureUploadBusy={structureUploadBusy}
            styleReferenceUploadBusy={styleReferenceUploadBusy}
            submitting={submitting}
          />
        </section>

        <aside
          className="composer__rail"
          aria-label={c("Generation settings")}
        >
          <div className="inspector-heading">
            <div>
              <h2>{c("Parameters")}</h2>
            </div>
            <button
              type="button"
              className="advanced__toggle"
              onClick={() =>
                setOpenSettings(
                  new Set(allVisibleSettingsOpen ? [] : visibleSettingsGroups),
                )
              }
              aria-expanded={allVisibleSettingsOpen}
              aria-controls="advanced-controls"
            >
              {c(allVisibleSettingsOpen ? "Collapse all" : "Expand all")}
            </button>
          </div>
          {genericEditModes.length > 0 && !(options?.workflows && options.workflows.length > 0) && (
            <section className="advanced-grid" aria-label={c("Image editing")}>
              <Field id="edit-mode" label={c("Image editing")} inline error={displayedError("editMode")}>
                <Select
                  id="edit-mode"
                  compact
                  value={values.editMode ?? ""}
                  onChange={handleEditModeChange}
                  options={[
                    { value: "", label: c("Off") },
                    ...genericEditModes.map((mode) => ({
                      value: mode,
                      label:
                        mode === "instruction"
                          ? c("Instruction edit")
                          : mode === "remove_background"
                            ? c("Remove background")
                            : c(mode),
                    })),
                  ]}
                />
              </Field>
            </section>
          )}
          <div className="composer__rail-scroll">
            <div id="advanced-controls">
              <StudioSettingsOrder text={c}>
              <SettingsSection
                id="settings-generation"
                title={c("Base generation")}
                summary={[
                  activeWorkflowPreset
                    ? c(activeWorkflowPreset.label)
                    : selectedBackend?.capabilities.includes("denoise.fast-4")
                      ? c(values.performanceMode === "fast" ? "Fast" : "Standard")
                      : null,
                  selectedBackend?.capabilities.includes("denoise.explore-8")
                    ? c(values.variationMode === "explore" ? "Explore" : "Stable")
                    : null,
                  values.accelerationMode === "turbo" &&
                  !/int8/i.test(selectedBackend?.model_badge ?? values.model)
                    ? c("INT8 Turbo")
                    : null,
                  c("{count} steps", { count: stepsValue }),
                  `${values.sampler || c("loading")} / ${values.scheduler || c("loading")}`,
                  `CFG ${values.cfg || c("loading")}`,
                ]
                  .filter(Boolean)
                  .join(" · ")}
                open={openSettings.has("generation")}
                onToggle={() => toggleSettings("generation")}
              >
                <GenerationControls
                  values={values}
                  options={options}
                  allowedModels={activeWorkflow?.models}
                  styleReferenceEnabled={styleReferenceEnabled}
                  onFieldChange={setField}
                  onPerformanceChange={selectPerformanceMode}
                  onVariationChange={selectVariationMode}
                  onRandomizeSeed={() => {
                    restoredSeedRef.current = null;
                    setField("seed", "random");
                  }}
                  onBlur={touch}
                  errorFor={displayedError}
                  framing={
                    values.editMode && values.editUseSourceSize ? undefined : (
                    <Field
                      id="size-preset"
                      label={c("Framing")}
                      inline
                      error={dimensionsError}
                    >
                      {sizeChoices.length > 0 ? (
                        <Select
                          id="size-preset"
                          compact
                          describedBy={controlDescription(
                            "size-preset",
                            dimensionsError,
                          )}
                          value={sizeKey(values.width, values.height)}
                          onChange={selectSize}
                          options={sizeChoices}
                          placeholder={c("Choose framing")}
                          invalid={Boolean(dimensionsError)}
                        />
                      ) : (
                        <p className="field__hint">
                          {c(
                            "No framing choices are available. The configured output size will be used.",
                          )}
                        </p>
                      )}
                    </Field>
                    )
                  }
                  text={c}
                />
              </SettingsSection>

              {activeWorkflow?.supports_finishing !== false && (
                <UpscaleSettings
                  id="settings-upscale"
                  activeWorkflow={activeWorkflow}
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

              {activeWorkflow?.supports_finishing !== false && (
              <SettingsSection
                id="settings-finishing"
                title={c("Image enhancements")}
                summary={[
                  values.finalCleanup ? c("Artifact cleanup") : "",
                  values.restorationMode !== "off"
                    ? c(values.restorationMode === "smart-sharpen"
                      ? "Smart sharpen"
                      : values.restorationMode === "scunet-real-psnr"
                        ? "SCUNet quality"
                        : values.restorationMode === "scunet-real-gan"
                          ? "SCUNet texture"
                          : "DnCNN fast")
                    : "",
                  values.tonalBalance ? c("Tonal correction") : "",
                  values.dlss5Enabled
                    ? c(values.dlss5Position === "before-upscale" ? "DLSS 5 before upscaling" : "DLSS 5")
                    : "",
                ].filter(Boolean).join(" · ") || c("Optional enhancements")}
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
                />
              </SettingsSection>
              )}

              {loraControlsAvailable && <>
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
              {characterItems.length > 0 && (
                <CharacterSettings
                  id="settings-character"
                  c={c}
                  characterHint={characterHint}
                  characterItems={characterItems}
                  characterSummary={characterSummary}
                  openSettings={openSettings}
                  options={options}
                  selectedCharacter={selectedCharacter}
                  selectedCharacterItem={selectedCharacterItem}
                  setCharacter={setCharacter}
                  setLoras={setLoras}
                  toggleSettings={toggleSettings}
                />
              )}

              </>}
              {cfgAvailable &&
                activeWorkflowId !== "remove-background" &&
                !(
                  activeWorkflowId === "image-edit" &&
                  (Number(values.cfg) || 1) <= 1 &&
                  !values.negativePrompt.trim()
                ) && (
              <NegativePromptSettings
                id="settings-negative"
                c={c}
                displayedError={displayedError}
                guidanceSummary={guidanceSummary}
                handleNegativePromptPaste={handleNegativePromptPaste}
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

              {anatomyReviewAvailable && <SettingsSection
                id="settings-checks"
                title={c("Generation checks")}
                summary={c(values.anatomyReview ? "Anatomy check on" : "Off by default")}
                open={openSettings.has("checks")}
                onToggle={() => toggleSettings("checks")}
              >
                <div className="advanced-grid">
                  <Field
                    id="anatomy-review"
                    label={c("Check anatomy and retry")}
                    inline
                    optional
                    error={displayedError("anatomyReview")}
                    hint={c(
                      "Screens the base render with the vision model and retries with a new seed, or aborts, when anatomy is clearly broken.",
                    )}
                    className="field--wide"
                  >
                    <label className="field__switch" htmlFor="anatomy-review">
                      <input
                        id="anatomy-review"
                        type="checkbox"
                        checked={values.anatomyReview}
                        onChange={(event) =>
                          setField("anatomyReview", event.target.checked)
                        }
                        aria-invalid={Boolean(
                          displayedError("anatomyReview"),
                        )}
                        aria-describedby={controlDescription(
                          "anatomy-review",
                          displayedError("anatomyReview"),
                          c(
                            "Screens the base render with the vision model and retries with a new seed, or aborts, when anatomy is clearly broken.",
                          ),
                        )}
                      />
                      <span>{c(values.anatomyReview ? "On" : "Off")}</span>
                    </label>
                  </Field>
                </div>
              </SettingsSection>}

              <SettingsSection
                id="settings-delivery"
                title={c("Saving")}
                summary={outputFormatLabel}
                open={openSettings.has("delivery")}
                onToggle={() => toggleSettings("delivery")}
              >
                <div className="advanced-grid">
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
                      onChange={(value) =>
                        setField(
                          "outputFormat",
                          value as GenerationFormValues["outputFormat"],
                        )
                      }
                      options={OUTPUT_FORMATS.map((format) => ({
                        value: format,
                        label: format === "jpg" ? "JPEG" : format.toUpperCase(),
                      }))}
                    />
                  </Field>
                </div>
              </SettingsSection>
              </StudioSettingsOrder>
            </div>
          </div>
        </aside>
      </StudioWorkbench>
      <RecipeDialogs
        state={{
          editorOpen: recipeEditorOpen,
          switchCopyEditorOpen,
          confirmingAction: confirmingRecipeAction,
          selectedRecipe,
          pendingRecipe,
          originalRecipeId,
          recipeDirty,
          name: recipeName,
          description: recipeDescription,
          error: recipeError,
          busy: recipeBusy,
          ready: recipeDataReady,
        }}
        actions={{
          closeEditor: closeRecipeEditor,
          changeName: (value) => {
            setRecipeName(value);
            setRecipeError(null);
          },
          changeDescription: setRecipeDescription,
          saveOnEnter: saveRecipeOnEnter,
          saveRecipe: () =>
            void createRecipe(
              recipeName.trim(),
              recipeDescription.trim(),
            ),
          returnToSwitch: returnToRecipeSwitch,
          cancelSwitch: cancelRecipeSwitch,
          closeManagement: closeRecipeManagementDialog,
          setAsDefault: () => void setAsDefault(),
          deleteRecipe: () => void deleteRecipe(),
          discardAndSwitch: discardAndSwitchRecipe,
          saveAndSwitch: () => void saveAndSwitchRecipe(),
          openSwitchCopyEditor: () => openRecipeEditor(true),
        }}
        focus={{
          nameRef: recipeNameRef,
          switchCancelRef: recipeSwitchCancelRef,
          managementCancelRef: recipeManagementCancelRef,
        }}
        displayName={recipeDisplayName}
        text={c}
      />
    </div>
  );
}

function serviceWarningVisible(status: ServiceStatus | null): boolean {
  return Boolean(status && !status.ready && status.state !== "running");
}

export const CreateView = memo(
  CreateViewComponent,
  (previous, next) =>
    serviceWarningVisible(previous.status) ===
      serviceWarningVisible(next.status) &&
    Boolean(previous.statusError) === Boolean(next.statusError) &&
    previous.remix?.token === next.remix?.token &&
    previous.onRemixHandled === next.onRemixHandled &&
    previous.onDraftChange === next.onDraftChange &&
    previous.onDraftFlush === next.onDraftFlush &&
    previous.queueEachLine === next.queueEachLine &&
    previous.onQueueEachLineChange === next.onQueueEachLineChange &&
    previous.onAccepted === next.onAccepted &&
    previous.onNotify === next.onNotify,
);
