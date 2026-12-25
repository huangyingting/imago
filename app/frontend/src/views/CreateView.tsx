import {
  CircleAlert,
  PanelBottomClose,
  PanelBottomOpen,
  SlidersHorizontal,
  Sparkles,
  X,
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
import {
  PARAM_TAB_GROUPS,
  StudioSettingsOrder,
  type ParameterTabId,
} from "../features/studio/components/StudioSettingsOrder";
import { GenerationControls } from "../features/studio/components/GenerationControls";
import { WorkflowCanvas } from "../features/studio/components/WorkflowCanvas";
import {
  GuidanceCanvas,
} from "../features/studio/components/GuidanceCanvas";
import { styleReferenceSettings } from "../lib/generation/references";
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
import { RecipeDialogs } from "../features/studio/recipes/RecipeDialogs";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import type { NotificationInput } from "../hooks/useNotifications";
import { useI18n } from "../i18n";
import { composerText, type ComposerTextParams } from "../features/studio/text";
import { canonicalRecipeFingerprint } from "../features/studio/domain/recipeFingerprint";
import { NEGATIVE_PROMPT_SUGGESTION, composeVisualRelayModes, enhancementTypeFields, finishingSummary, generationSummary, isActiveVisualRelayMode, matchingEnhancementType, matchingSize, outputFormatName, remapFraming, sizeKey } from "../features/studio/domain/presentation";
import { applyModelPreset, carriedModelPresetSizes, matchingModelPreset } from "../features/studio/domain/modelPresets";
import {
  planPromptQueue,
} from "../features/studio/domain/promptQueue";
import {
  formFromDefaults,
  formFromRecipe,
} from "../features/studio/domain/hydration";
import {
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
  INITIAL_GENERATION_FORM,
  dlss5FormValues,
  clampSteps,
  resolveBackendCapabilities,
  composerWorkflow,
  expectedOutputSize,
  outputSizeRules,
  loraCollectionsFor,
  lorasCarryOver,
  compatibleDecodeVae,
  modelPresetFields,
  offersFinishStage,
  type GenerationErrors,
  type GenerationDraft,
  type GenerationField,
  type GenerationFormValues,
  type ActiveVisualGuidanceSource,
  type PendingGenerationRemix,
  type VisualGuidanceSource,
  refinePresetFields,
  validateGenerationSettings,
  panelImageLimit,
  referenceMode,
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
import { CreationFeed } from "../features/studio/components/CreationFeed";
import type { GalleryUpdate } from "./GalleryView";
import type { GenerationRemix } from "../lib/generation";
import { NegativePromptSettings } from "../features/studio/components/NegativePromptSettings";
import { ComposerFooter } from "../features/studio/components/ComposerFooter";
import { CharacterSettings } from "../features/studio/components/CharacterSettings";
import { useStudioSubmission } from "../features/studio/hooks/useStudioSubmission";
import { useRecipeActions } from "../features/studio/hooks/useRecipeActions";
import { useRecipeDialogs } from "../features/studio/hooks/useRecipeDialogs";
import { useImageDescriptionActions } from "../features/studio/hooks/useImageDescriptionActions";
import { useEnhancementActions } from "../features/studio/hooks/useEnhancementActions";
import { useVisualRelayActions } from "../features/studio/hooks/useVisualRelayActions";
import { useStructureReference } from "../features/studio/hooks/useStructureReference";
import { useStyleReferences } from "../features/studio/hooks/useStyleReferences";
import type { StudioForm } from "../features/studio/hooks/studioForm";
import { useGuidanceWorkflows } from "../features/studio/hooks/useGuidanceWorkflows";

interface CreateViewProps {
  status: ServiceStatus | null;
  statusError: unknown;
  acceptedJobs?: Job[];
  galleryUpdate?: GalleryUpdate;
  feedEnabled?: boolean;
  queueOpen?: boolean;
  onOpenQueue?: () => void;
  onCloseQueue?: () => void;
  onOpenGallery?: (outputPath?: string) => void;
  onRemix?: (remix: GenerationRemix) => void;
  onOpenChatEdit?: (imageId: string) => void;
  onSendToWorkflow?: (imageIds: string[]) => void;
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
  acceptedJobs = [],
  galleryUpdate,
  feedEnabled = false,
  queueOpen = false,
  onOpenQueue,
  onCloseQueue,
  onOpenGallery,
  onRemix,
  onOpenChatEdit,
  onSendToWorkflow,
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
  // Set when Visual guidance is entered through a recipe or a model switch;
  // the guidance source is chosen after those values render
  // (see useGuidanceWorkflows).
  const guidanceAfterRenderRef = useRef(false);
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
    promptAdherenceStrength: values.promptAdherenceStrength,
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
  const recipeDialogs = useRecipeDialogs();
  const {
    recipeEditorOpen,
    recipeName,
    setRecipeName,
    recipeDescription,
    setRecipeDescription,
    recipeBusy,
    recipeError,
    setRecipeError,
    confirmingRecipeAction,
    setConfirmingRecipeAction,
    pendingRecipeId,
    switchCopyEditorOpen,
    recipeMenuOpen,
    setRecipeMenuOpen,
    recipeEditorReturnTargetRef,
    recipeSwitchCancelRef,
    recipeManagementCancelRef,
    restoreRecipeFocusRef,
  } = recipeDialogs;
  const [openSettings, setOpenSettings] = useState<Set<StudioSettingsGroup>>(
    () =>
      new Set(
        initialRemix
          ? STUDIO_SETTINGS_GROUPS
          : ["generation", "delivery", "upscale"],
      ),
  );
  const [activeParamTab, setActiveParamTab] = useState<ParameterTabId>("sampling");
  const [showAllParamTabs, setShowAllParamTabs] = useState<boolean>(
    () => Boolean(initialRemix),
  );
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(
    () =>
      Boolean(initialRemix) ||
      (typeof window !== "undefined" && window.innerWidth > 1180),
  );
  const [feedOpen, setFeedOpen] = useState<boolean>(true);
  const [promptExpanded, setPromptExpanded] = useState<boolean>(false);
  const [feedEmpty, setFeedEmpty] = useState<boolean>(true);

  // Rule C: at most one right-side drawer is open at a time.
  useEffect(() => {
    if (queueOpen) {
      setInspectorOpen(false);
    }
  }, [queueOpen]);

  // Close the narrow-viewport overlay inspector on Escape when no higher overlay is open.
  useEffect(() => {
    if (!inspectorOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (window.innerWidth > 1180) return;
      if (
        document.querySelector(
          '.modal-layer, .drawer-layer, .image-detail, [role="listbox"]',
        )
      ) {
        return;
      }
      event.preventDefault();
      setInspectorOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [inspectorOpen]);

  const toggleInspector = useCallback(() => {
    setPromptExpanded(false);
    setInspectorOpen((open) => {
      const next = !open;
      if (next) {
        onCloseQueue?.();
      }
      return next;
    });
  }, [onCloseQueue]);

  const selectParamTab = useCallback((tab: ParameterTabId) => {
    setActiveParamTab(tab);
    setShowAllParamTabs(false);
    setOpenSettings((current) => {
      const next = new Set(current);
      for (const group of PARAM_TAB_GROUPS[tab]) {
        next.add(group);
      }
      return next;
    });
  }, []);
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
  // The relay mode last used, preferred when relay turns back on ("" until one is).
  const lastVisualRelayModeRef = useRef<VisualRelayMode>(
    initialDraft?.visualGuidance?.lastRelayMode ??
      (initialOverrides.visualRelayMode && initialOverrides.visualRelayMode !== "off"
        ? initialOverrides.visualRelayMode
        : ""),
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
  const selectedBackend = options?.model_backends[values.model];
  const redrawBackend = options?.model_backends[values.tiledRedrawModel || values.model];
  const limits = options?.limits;
  const backendCaps = resolveBackendCapabilities(selectedBackend);
  // A non-standard workflow is summarized by its published preset label.
  const activeWorkflowPreset = backendCaps.hasWorkflows && values.workflow !== "standard"
    ? composerWorkflow(selectedBackend, values.workflow)
    : undefined;
  const latentControlsAvailable = backendCaps.supportsRefine;
  const loraControlsAvailable = backendCaps.supportsLoras;
  const cfgAvailable = backendCaps.supportsCfg;
  const negativeGuidanceAvailable = backendCaps.supportsNegativeGuidance;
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
    return structureControlCapability.modes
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
        redrawBackend,
        limits,
        structureControlAvailable,
        structureControlReference: activeStructureReference,
        styleReferenceAvailable,
        styleReferenceMaxImages: styleReferenceCapability?.max_images,
        styleReferenceEnabled,
        styleReferences,
        unavailableStyleReferenceIds,
        characterPaths: styleReferenceCharacterPaths,
        styleReferenceCompatiblePaths,
        // As submission validates: a prompt style can supply the negative prompt.
        promptStyles: options?.prompt_styles,
      }),
    [
      options?.prompt_styles,
      locale,
      structureControlAvailable,
      activeStructureReference,
      styleReferenceAvailable,
      styleReferenceCapability?.max_images,
      styleReferenceEnabled,
      styleReferenceCharacterPaths,
      styleReferenceCompatiblePaths,
      styleReferences,
      unavailableStyleReferenceIds,
      queueEachLine,
      values,
      selectedBackend,
      redrawBackend,
      limits,
    ],
  );
  const promptQueueOverLimit =
    queueEachLine &&
    limits !== undefined &&
    promptQueue.totalBytes > limits.max_multiline_prompt_bytes;
  const validation = promptQueue.validation;
  const settingsValidationValuesRef = useRef<GenerationFormValues>(values);
  const settingsOnlyKey = useMemo(() => {
    const { prompt: _prompt, ...rest } = values;
    return JSON.stringify(rest);
  }, [values]);
  settingsValidationValuesRef.current = values;
  const settingsValidation = useMemo(
    () => validateGenerationSettings(
      settingsValidationValuesRef.current, locale, selectedBackend, limits, redrawBackend, options?.prompt_styles,
    ),
    [settingsOnlyKey, locale, selectedBackend, limits, redrawBackend, options?.prompt_styles],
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
  const selectedEnhancementPreset = matchingEnhancementType(options?.enhancement.presets ?? [], values);
  const matchedModelPreset = matchingModelPreset(selectedBackend, values, options);
  const carriedModelSizes = carriedModelPresetSizes(selectedBackend, values);
  const carriedPresetSizes = options?.enhancement.presets
    .map((preset) => preset.sizes)
    .find(
      (presetSizes) =>
        presetSizes &&
        matchingSize(presetSizes, values.width, values.height),
    );
  const sizes = matchedModelPreset?.sizes ?? carriedModelSizes ?? selectedBackend?.sizes ??
    selectedEnhancementPreset?.sizes ?? carriedPresetSizes ?? standardSizes;
  const selectedSize = matchingSize(sizes, values.width, values.height);
  const toggleSettings = (group: StudioSettingsGroup) => {
    const opening = !openSettings.has(group);
    setOpenSettings((current) => {
      const next = new Set(current);
      if (next.has(group)) next.delete(group);
      else next.add(group);
      return next;
    });
    if (opening && !showAllParamTabs) {
      const ownerTab = (
        Object.entries(PARAM_TAB_GROUPS) as Array<
          [ParameterTabId, readonly StudioSettingsGroup[]]
        >
      ).find(([, groups]) => groups.includes(group))?.[0];
      if (ownerTab && ownerTab !== activeParamTab) {
        setActiveParamTab(ownerTab);
      }
    }
  };

  const revealInvalidSettings = (errors: GenerationErrors) => {
    const invalidGroups = STUDIO_SETTINGS_GROUPS.filter((group) =>
      STUDIO_SETTINGS_FIELDS[group].some((field) => errors[field]),
    );
    if (invalidGroups.length === 0) {
      return;
    }
    const invalidTabs = new Set<ParameterTabId>();
    for (const group of invalidGroups) {
      for (const [tabId, groups] of Object.entries(PARAM_TAB_GROUPS) as Array<
        [ParameterTabId, readonly StudioSettingsGroup[]]
      >) {
        if (groups.includes(group)) {
          invalidTabs.add(tabId);
        }
      }
    }
    setOpenSettings((current) => {
      const next = new Set(current);
      for (const group of invalidGroups) {
        next.add(group);
      }
      return next;
    });
    setPromptExpanded(false);
    setInspectorOpen(true);
    if (invalidTabs.size > 1) {
      setShowAllParamTabs(true);
    } else if (invalidTabs.size === 1) {
      const [firstTab] = invalidTabs;
      setActiveParamTab(firstTab);
    }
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
      steps: hydratedValues.steps,
      cfg: hydratedValues.cfg,
      sampler: hydratedValues.sampler,
      scheduler: hydratedValues.scheduler,
      promptAdherenceStrength: hydratedValues.promptAdherenceStrength,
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
      const nextBackend = typeof value === "string" ? options?.model_backends[value] : undefined;
      // Unknown models (list not loaded yet) keep their current settings.
      const backendId = (model: string) => options?.model_backends[model]?.id ?? "";
      const backendChanged = typeof value === "string"
        && backendId(value) !== backendId(latestValuesRef.current.model);
      if (field === "model" && typeof value === "string" && backendChanged) {
        const prevBackend = options?.model_backends[latestValuesRef.current.model];
        const withoutCfg = nextBackend ? !nextBackend.guidance_modes.includes("cfg") : false;
        const nextSizes = nextBackend?.sizes ?? deploymentSizes;
        const remapped = remapFraming(latestValuesRef.current, sizes, nextSizes);
        const multiple = nextBackend?.resolution.multiple ?? 8;
        const snap = (dim: string) => {
          const n = Number(dim);
          if (!Number.isFinite(n) || n <= 0) return dim;
          return String(Math.max(multiple, Math.round(n / multiple) * multiple));
        };
        const sameLoraFamily = lorasCarryOver(prevBackend, nextBackend);
        // Keep the current or default decode VAE where the new model lists
        // it, else take the model's first.
        const nextDecodeVae = compatibleDecodeVae(
          nextBackend, latestValuesRef.current.decodeVae, defaults?.params.decode_vae,
        ) || (nextBackend?.decode_vaes[0] ?? "");
        dispatchForm({
          type: "patch-fields",
          values: {
            model: value,
            width: snap(remapped.width),
            height: snap(remapped.height),
            // Each model's sampling presets come from the service.
            ...(nextBackend ? modelPresetFields(nextBackend) : {}),
            workflow: "standard",
            ...(latestValuesRef.current.editMode && !referenceMode(nextBackend, latestValuesRef.current.editMode)
              ? { editMode: "", editSource: "", editReferences: [], editMask: "", editResolution: "", editUseSourceSize: false } : {}),
            ...(sameLoraFamily ? {} : { loras: [] }),
            // Refine LoRAs follow the main model when Refine reuses it.
            ...(sameLoraFamily || latestValuesRef.current.tiledRedrawModel ? {} : { tiledRedrawLoras: [] }),
            decodeVae: nextDecodeVae,
            negativeGuidanceStrength: "0",
            visualRelayMode: "off",
            ...(() => {
              const currentNeg = latestValuesRef.current.negativePrompt.trim();
              const targetDefaultNeg = nextBackend?.default_negative_prompt ?? "";
              const isPrevBuiltInNeg = Boolean(
                currentNeg && (
                  currentNeg === prevBackend?.default_negative_prompt?.trim()
                  || prevBackend?.model_presets?.some((preset) => preset.negative_prompt?.trim() === currentNeg)
                ),
              );
              if (withoutCfg) return { negativePrompt: "" };
              if (targetDefaultNeg) {
                if (
                  !currentNeg ||
                  currentNeg === NEGATIVE_PROMPT_SUGGESTION ||
                  currentNeg === c(NEGATIVE_PROMPT_SUGGESTION) ||
                  isPrevBuiltInNeg
                ) {
                  return { negativePrompt: targetDefaultNeg };
                }
                return {};
              }
              if (isPrevBuiltInNeg) {
                return { negativePrompt: "" };
              }
              return {};
            })(),
            ...(latestValuesRef.current.tiledRedrawEnabled && !latestValuesRef.current.tiledRedrawModel
              && !offersFinishStage(nextBackend, "tiled-redraw")
              ? {
                  tiledRedrawEnabled: false, colorMatchEnabled: false,
                  ...enhancementTypeFields(options?.enhancement.presets ?? [], {
                    ...latestValuesRef.current, tiledRedrawEnabled: false, colorMatchEnabled: false,
                  }),
                }
              : latestValuesRef.current.tiledRedrawEnabled && !latestValuesRef.current.tiledRedrawModel
                && nextBackend?.refine_defaults
                ? refinePresetFields(nextBackend, latestValuesRef.current.width, latestValuesRef.current.height)
                : {}),
          },
        });
        setStyleReferenceEnabled(false);
        setVisualGuidanceSource("off");
        setStructureReference(null);
      } else if (field === "workflow" && typeof value === "string") {
        const current = latestValuesRef.current;
        const leaving = composerWorkflow(selectedBackend, current.workflow);
        const workflow = composerWorkflow(selectedBackend, value);
        // A fixed workflow is a complete sampling program: remember the
        // sampling it replaces and restore it when the user leaves.
        if (workflow?.fixed_steps && !leaving?.fixed_steps) {
          standardSamplingRef.current = {
            steps: current.steps,
            cfg: current.cfg,
            sampler: current.sampler,
            scheduler: current.scheduler,
            promptAdherenceStrength: current.promptAdherenceStrength,
          };
        }
        dispatchForm({
          type: "patch-fields",
          values: {
            [field]: value,
            ...(leaving?.fixed_steps && !workflow?.fixed_steps
              ? standardSamplingRef.current
              : workflow ? {
                // Workflow presets come from the service.
                ...(workflow.steps != null ? { steps: String(workflow.steps) } : {}),
                ...(workflow.sampler ? { sampler: workflow.sampler as GenerationFormValues["sampler"] } : {}),
                ...(workflow.scheduler ? { scheduler: workflow.scheduler as GenerationFormValues["scheduler"] } : {}),
                ...(workflow.cfg != null ? { cfg: String(workflow.cfg) } : {}),
              } : {}),
            ...(workflow?.creative_adapters === false ? { loras: [] } : {}),
            ...(workflow?.unsupported?.includes("negative_guidance")
              ? { negativeGuidanceStrength: "0" }
              : {}),
            ...(workflow?.unsupported?.includes("prompt_adherence")
              ? { promptAdherenceStrength: "0" }
              : {}),
          },
        });
      } else {
        dispatchForm({ type: "patch-fields", values: { [field]: value } });
      }
      if (field === "model" && latestValuesRef.current.editMode && nextBackend && !referenceMode(nextBackend, latestValuesRef.current.editMode)) {
        setSubmitError(c("The selected model does not support the current edit mode; edit inputs were cleared."));
      } else {
        setSubmitError(null);
      }
    },
    [
      c,
      defaults?.params.decode_vae,
      deploymentSizes,
      options?.enhancement.presets,
      options?.model_backends,
      selectedBackend,
      sizes,
    ],
  );

  // The form as the action hooks share it.
  const form: StudioForm = {
    c, options, values, latestValuesRef, dispatchForm, setField, formRef, setTouched, setSubmitError,
  };
  const {
    removeStyleReference,
    setStyleReferenceMode,
    setStyleReferencePreviewAvailable,
    swapStyleReferences,
    uploadStyleReference,
  } = useStyleReferences({
    form,
    setStyleReferenceEnabled,
    setStyleReferenceUploadBusy,
    setStyleReferenceUploadError,
    setStyleReferences,
    setUnavailableStyleReferenceIds,
    setVisualGuidanceSource,
    styleReferenceAvailable,
    styleReferenceCapability,
    styleReferenceCompatiblePaths,
    styleReferenceEnabled,
    styleReferenceGuidanceRestoreRef,
    styleReferenceRestoreRef,
    styleReferences,
    styleSettings: styleReferenceSettings(selectedBackend),
    visualGuidanceSource,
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
    form,
    lastVisualGuidanceSourceRef,
    latestVisualGuidanceSourceRef,
    setStructureReference,
    setStructureUploadBusy,
    setStructureUploadError,
    setVisualGuidanceSource,
  });

  const {
    customizeVisualRelayPrefix,
    preferredVisualRelayMode,
    selectVisualRelayPreset,
  } = useVisualRelayActions({
    form,
    generatedVisualRelayModes,
    lastVisualRelayModeRef,
    visualRelayPresets,
  });

  const {
    selectEnhancementPreset,
    setEnhancementField,
    setEnhancementFields,
    setPipelineStage,
  } = useEnhancementActions({
    form,
    selectedBackend,
    sizes,
    standardSizes,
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
    form,
    descriptionAbortRef,
    descriptionDialog,
    descriptionRequestRef,
    limits: options?.limits,
    setDescriptionDialog,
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

  const selectModelPreset = (presetId: string) => {
    if (!selectedBackend) return;
    const preset = selectedBackend.model_presets?.find((entry) => entry.id === presetId);
    if (!preset) return;
    const current = latestValuesRef.current;
    const leaving = composerWorkflow(selectedBackend, current.workflow);
    const targetWorkflow = preset.workflow
      ? composerWorkflow(selectedBackend, preset.workflow)
      : leaving;
    if (targetWorkflow?.fixed_steps && !leaving?.fixed_steps) {
      standardSamplingRef.current = {
        steps: current.steps,
        cfg: current.cfg,
        sampler: current.sampler,
        scheduler: current.scheduler,
        promptAdherenceStrength: current.promptAdherenceStrength,
      };
    }
    const next = applyModelPreset(current, preset, selectedBackend, options, sizes);
    dispatchForm({ type: "replace-values", values: next });
    setSubmitError(null);
  };

  const setLoras = (update: (stack: LoraSelection[]) => LoraSelection[]) => {
    const loras = update(values.loras);
    dispatchForm({
      type: "patch-fields",
      values: {
        loras,
        // Adding LoRAs leaves a workflow that runs without them.
        ...(loras.length > 0 && composerWorkflow(selectedBackend, values.workflow)?.creative_adapters === false
          ? {
              workflow: "standard",
              ...standardSamplingRef.current,
            }
          : {}),
      },
    });
    setSubmitError(null);
  };

  const compatibleLoraCollections = useMemo(
    () => loraCollectionsFor(options?.lora_collections ?? [], selectedBackend),
    [options?.lora_collections, selectedBackend],
  );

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
      options?.model_backends[recipe.params.model],
    ),
    ...(recipe.id === originalRecipeId && restoredSeedRef.current !== null
      ? { seed: restoredSeedRef.current }
      : {}),
  });
  // Each saved recipe's fingerprint, computed when the recipes or what
  // formForRecipe reads change rather than on every keystroke.
  const restoredSeed = restoredSeedRef.current;
  const recipeFingerprints = useMemo(
    () => new Map(recipes.map((recipe) => [recipe.id, canonicalRecipeFingerprint(formForRecipe(recipe))])),
    // What formForRecipe reads.
    [recipes, defaults, visualRelayPresets, options?.model_backends, originalRecipeId, restoredSeed],
  );
  const currentRecipeSnapshot = canonicalRecipeFingerprint(values);
  const recipeDirty =
    selectedRecipe !== null &&
    recipeFingerprints.get(selectedRecipe.id) !== currentRecipeSnapshot;
  const matchingSavedRecipe =
    recipes.find(
      (recipe) =>
        recipe.id === defaultRecipeId &&
        recipeFingerprints.get(recipe.id) === currentRecipeSnapshot,
    ) ??
    recipes.find((recipe) => recipeFingerprints.get(recipe.id) === currentRecipeSnapshot) ??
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
        '.composer__core-bar [aria-invalid="true"], .composer__rail [aria-invalid="true"]',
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
    recipeDialogs.closeRecipeDialogs();
    revealSettingsErrors();
  };

  // The service publishes the workflows its installed models can run.
  const studioWorkflows = useMemo(() => options?.workflows ?? [], [options]);
  // The form selects the workflow that owns its edit mode, else the one whose
  // canvas matches whether visual guidance is on.
  const guidanceCanvas = visualGuidanceSource !== "off" || styleReferenceEnabled;
  const activeWorkflow = studioWorkflows.find((wf) =>
    values.editMode
      ? wf.edit_mode === values.editMode
      : !wf.edit_mode && wf.canvas === (guidanceCanvas ? "guidance-references" : "prompt"),
  ) ?? null;
  const activeWorkflowId = activeWorkflow?.id;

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
    form,
    dialogs: recipeDialogs,
    activeWorkflow,
    defaultRecipeId,
    guidanceAfterRenderRef,
    defaults,
    formForRecipe,
    hasUnsavedRecipeChanges,
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    leaveRecipeDialogsForInvalidSettings,
    onNotify,
    originalRecipeId,
    recipeDataReady,
    recipeDirty,
    recipeDisplayName,
    recipeMenuButtonRef,
    recipeSelectionEstablishedRef,
    recipes,
    restoredSeedRef,
    revealSettingsErrors,
    selectedRecipe,
    selectedRecipeId,
    setAttempted,
    setDefaultRecipeId,
    setDefaults,
    setOptions,
    setOriginalRecipeId,
    setRecipes,
    setSelectedRecipeId,
    setStructureReference,
    setStyleReferenceEnabled,
    setVisualGuidanceSource,
    settingsValidation,
    structureReference,
    visualRelayPresets,
  });

  const {
    applyGuidanceMode,
    guidanceCanvasMode,
    selectStudioWorkflow,
  } = useGuidanceWorkflows({
    form,
    dialogs: recipeDialogs,
    activeWorkflow,
    applyRecipe,
    defaultRecipeId,
    guidanceAfterRenderRef,
    hasUnsavedRecipeChanges,
    generatedVisualRelayModes,
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    preferredVisualRelayMode,
    recipes,
    setSelectedRecipeId,
    setStructureUploadError,
    setStyleReferenceEnabled,
    setStyleReferenceMode,
    setStyleReferenceUploadError,
    setVisualGuidanceSource,
    structureControlCapability,
    structureControlSourceAvailable,
    structureReference,
    studioWorkflows,
    styleReferenceAvailable,
    styleReferenceEnabled,
    styleReferenceGuidanceRestoreRef,
    styleReferenceRestoreRef,
    visualGuidanceSource,
    visualRelayModes,
  });

  const editReferenceMode = referenceMode(selectedBackend, values.editMode);
  const maxEditRefs = panelImageLimit(editReferenceMode);
  const multiEditRefsEnabled = maxEditRefs > 1;
  const allEditRefs = [
    ...(values.editSource ? [values.editSource] : []),
    ...(multiEditRefsEnabled ? (values.editReferences ?? []) : []),
  ];

  const {
    handleSubmit,
    insertEditTag,
    removeEditRef,
    uploadEdit,
  } = useStudioSubmission({
    form,
    activeStructureReference,
    anyEditUploadBusy,
    draftOnly,
    editUploadSeqRef,
    limits,
    locale,
    maxEditRefs,
    multiEditRefsEnabled,
    onAccepted,
    onNotify,
    queueEachLine,
    promptStyles: options?.prompt_styles,
    redrawBackend,
    repeatCount,
    revealInvalidSettings,
    selectedBackend,
    setAttempted,
    setEditUploadBusy,
    setOpenSettings,
    setStructureUploadError,
    setStyleReferenceUploadError,
    setSubmitting,
    structureControlAvailable,
    structureReference,
    structureUploadBusy,
    styleReferenceAvailable,
    styleReferenceMaxImages: styleReferenceCapability?.max_images,
    styleReferenceCharacterPaths,
    styleReferenceCompatiblePaths,
    styleReferenceEnabled,
    styleReferenceUploadBusy,
    styleReferences,
    unavailableStyleReferenceIds,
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
  const stepsValue = clampSteps(
    Number(values.steps || Number.NaN), selectedBackend, values.workflow,
  );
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
    limits && stack.length >= limits.max_loras
      ? c("Adapter stack full at {count}.", { count: limits.max_loras })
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
  const outputFormatLabel = outputFormatName(values.outputFormat);
  // An edit at CFG 1 ignores the negative prompt, so it stays hidden until
  // CFG is raised or a negative prompt is already set.
  const negativePromptInert = Boolean(activeWorkflow?.edit_mode)
    && (Number(values.cfg) || 1) <= 1
    && !values.negativePrompt.trim();
  const visibleSettingsGroups = STUDIO_SETTINGS_GROUPS.filter((group) => {
    // The active workflow publishes the sections it owns.
    if (activeWorkflow && !activeWorkflow.sections.includes(group)) return false;
    if (group === "negative") return cfgAvailable && !negativePromptInert;
    if (!loraControlsAvailable && ["style", "character"].includes(group)) return false;
    if (group === "character") return characterItems.length > 0;
    return true;
  });
  const settingsVisible = (group: StudioSettingsGroup) => visibleSettingsGroups.includes(group);
  const allVisibleSettingsOpen = visibleSettingsGroups.every((group) =>
    openSettings.has(group),
  );
  const finalSize = expectedOutputSize(values, outputSizeRules(limits, redrawBackend));
  const imagePipelineSummary =
    values.editMode && values.editUseSourceSize
      ? `${c("Match source")} · ${c(selectedEnhancementPreset?.label ?? "Custom")}`
      : `${selectedSize?.ratio ?? c("Custom")} · ${c(
          selectedEnhancementPreset?.label ?? "Custom",
        )}${finalSize ? ` · ${finalSize.width} × ${finalSize.height}` : ""}`;

  const dockModelChoices = activeWorkflow?.models && activeWorkflow.models.length > 0
    ? activeWorkflow.models
    : (options?.models ?? []);
  const dockEffectiveModel = dockModelChoices.includes(values.model)
    ? values.model
    : (dockModelChoices[0] ?? values.model);
  const dockModelOptions = useMemo(
    () =>
      options
        ? dockModelChoices.map((name) => {
            const meta = options.model_backends[name];
            return {
              value: name,
              label: meta?.model_label ?? name,
              hint: meta?.model_badge || undefined,
              group: meta?.family_label,
            };
          })
        : [],
    [dockModelChoices, options],
  );
  const dockShowFraming = !(values.editMode && values.editUseSourceSize);
  const coreModelHint = options
    ? c(
        dockModelChoices.length === 1
          ? "{count} base model is available on this machine."
          : "{count} base models are available on this machine.",
        { count: dockModelChoices.length },
      )
    : c("Filename or model ID only; paths are not accepted.");
  const coreModelPresets = selectedBackend?.model_presets ?? [];
  const coreModelPresetHint = matchedModelPreset
    ? matchedModelPreset.missing_loras?.length
      ? c(
          "{description} Optional preset LoRA is not installed on this worker and was skipped.",
          { description: c(matchedModelPreset.description) },
        )
      : c(matchedModelPreset.description)
    : c(
        "Quickly apply a tested resolution, sampling, and finishing preset for the selected model without changing your aspect ratio or style look.",
      );

  const paramTabDefs: ReadonlyArray<{ id: ParameterTabId; label: string; count: number }> = [
    {
      id: "sampling",
      label: "Sampling & output",
      count: activeWorkflowPreset ? 1 : 0,
    },
    {
      id: "style",
      label: "Style & character",
      count: styleStack.length + (selectedCharacter ? 1 : 0),
    },
    {
      id: "enhance",
      label: "Enhance & negative",
      count:
        (values.seedvr2Enabled ? 1 : 0) +
        (values.blendEnabled ? 1 : 0) +
        (values.modelUpscaleEnabled ? 1 : 0) +
        (values.tiledRedrawEnabled ? 1 : 0) +
        (values.dlss5Enabled ? 1 : 0) +
        (values.colorMatchEnabled ? 1 : 0) +
        (settingsVisible("negative") && values.negativePrompt.trim() ? 1 : 0),
    },
  ];
  const visibleParamTabs = paramTabDefs.filter((tab) =>
    PARAM_TAB_GROUPS[tab.id].some((group) => settingsVisible(group)),
  );
  const effectiveParamTab: ParameterTabId = visibleParamTabs.some(
    (tab) => tab.id === activeParamTab,
  )
    ? activeParamTab
    : (visibleParamTabs[0]?.id ?? "sampling");
  const allParamsExpanded = allVisibleSettingsOpen && showAllParamTabs;
  const effectiveFeedOpen = feedEnabled && feedOpen;
  const activeModelLabel =
    dockModelOptions.find((item) => item.value === dockEffectiveModel)?.label ??
    dockEffectiveModel;
  const activeSizeChoice = sizeChoices.find(
    (choice) => choice.value === sizeKey(values.width, values.height),
  );
  const collapsedSummaryText = [
    activeModelLabel,
    matchedModelPreset ? c(matchedModelPreset.label) : null,
    dockShowFraming ? activeSizeChoice?.label : null,
    finalSize ? `${finalSize.width} × ${finalSize.height}` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className="view create-view">
      <h1 className="sr-only">{c("Studio")}</h1>
      <StudioWorkbench
        formRef={formRef}
        onSubmit={handleSubmit}
        inspectorOpen={inspectorOpen}
        feedOpen={effectiveFeedOpen}
        feedEmpty={feedEmpty}
        promptExpanded={promptExpanded}
      >
        <div className="composer__topbar">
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
            trailing={
              feedEnabled && !feedEmpty ? (
                <button
                  type="button"
                  className={`button button--secondary recipe-bar__feed-toggle ${feedOpen ? "is-active" : ""}`}
                  aria-expanded={feedOpen}
                  aria-controls="composer-feed"
                  aria-label={c(
                    feedOpen
                      ? "Hide recent creations"
                      : "Show recent creations",
                  )}
                  title={c(
                    feedOpen
                      ? "Hide recent creations"
                      : "Show recent creations",
                  )}
                  onClick={() => setFeedOpen((open) => !open)}
                >
                  {feedOpen ? (
                    <PanelBottomClose size={15} aria-hidden="true" />
                  ) : (
                    <PanelBottomOpen size={15} aria-hidden="true" />
                  )}
                  <span>{c("Recent creations")}</span>
                </button>
              ) : undefined
            }
            displayName={recipeDisplayName}
            text={c}
          />
        </div>

        <section className="composer__canvas">
          <div className="composer__dock">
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

          {activeWorkflow?.canvas === "guidance-references" && (
            <GuidanceCanvas
              mode={guidanceCanvasMode}
              styleAvailable={styleReferenceAvailable}
              styleSettings={styleReferenceSettings(selectedBackend)}
              depthAvailable={structureControlCapability?.available === true}
              relayAvailable={visualRelayModes.some(isActiveVisualRelayMode)}
              onModeChange={applyGuidanceMode}
              styleReferences={styleReferences}
              maxStyleReferences={styleReferenceCapability?.max_images ?? 0}
              unavailableStyleReferenceIds={unavailableStyleReferenceIds}
              styleUploadBusy={styleReferenceUploadBusy}
              styleError={styleReferenceError}
              onAddStyleReference={uploadStyleFile}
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
              prefixMaxLength={limits?.max_visual_relay_prefix_length}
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
              referenceMode={editReferenceMode}
              backend={selectedBackend}
              references={allEditRefs}
              maxReferences={maxEditRefs}
              uploadBusy={editUploadBusy.source}
              resolution={values.editResolution ?? ""}
              referenceResolution={limits?.reference_resolution}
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
                  values: { prompt: nextPrompt, ...(options && { outputFormat: options.limits.alpha_output_format }) },
                });
              }}
              text={c}
            />
          )}

          <PromptField
            c={c}
            editReferenceMode={editReferenceMode}
            draft={draft}
            draftOnly={draftOnly}
            expanded={promptExpanded}
            handlePromptPaste={handlePromptPaste}
            locale={locale}
            onPickStarter={(starter) => {
              setField("prompt", starter);
              window.requestAnimationFrame(() => {
                formRef.current
                  ?.querySelector<HTMLTextAreaElement>("#prompt")
                  ?.focus();
              });
            }}
            onQueueEachLineChange={onQueueEachLineChange}
            onQuickSubmit={() => formRef.current?.requestSubmit()}
            onToggleExpanded={() => setPromptExpanded((open) => !open)}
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
              maxPromptLength={limits?.max_prompt_length}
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

          {!inspectorOpen && collapsedSummaryText && (
            <button
              type="button"
              className="composer__summary-strip"
              onClick={toggleInspector}
              aria-controls="composer-inspector"
            >
              <SlidersHorizontal size={13} aria-hidden="true" />
              <span className="composer__summary-strip__text">
                {collapsedSummaryText}
              </span>
            </button>
          )}

          <ComposerFooter
            activeWorkflow={activeWorkflow}
            anyEditUploadBusy={anyEditUploadBusy}
            c={c}
            defaults={defaults}
            descriptionDialog={descriptionDialog}
            draft={draft}
            draftOnly={draftOnly}
            inspectorOpen={inspectorOpen}
            locale={locale}
            onToggleInspector={toggleInspector}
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
          </div>
        </section>

        <aside
          id="composer-inspector"
          className="composer__rail"
          aria-label={c("Generation settings")}
          aria-hidden={!inspectorOpen || promptExpanded || undefined}
        >
          <div className="inspector-heading">
            <h2>{c("Parameters")}</h2>
            <div className="inspector-heading__actions">
              <button
                type="button"
                className="advanced__toggle"
                onClick={() => {
                  if (allParamsExpanded) {
                    setShowAllParamTabs(false);
                    setOpenSettings(new Set());
                  } else {
                    setShowAllParamTabs(true);
                    setOpenSettings(new Set(visibleSettingsGroups));
                  }
                }}
                aria-expanded={allParamsExpanded}
                aria-controls="advanced-controls"
              >
                {c(allParamsExpanded ? "Collapse all" : "Expand all")}
              </button>
              <button
                type="button"
                className="icon-button icon-button--quiet inspector-heading__close"
                aria-label={c("Close")}
                onClick={() => setInspectorOpen(false)}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>
          </div>

          <div className="composer__core-bar">
            <div className="composer__core-models">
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
                  groupLabel
                  inline
                  className="composer__core-framing"
                  error={dimensionsError}
                >
                  {sizeChoices.length > 0 ? (
                    <div
                      id="size-preset"
                      className="ratio-pills"
                      role="group"
                      aria-labelledby="size-preset-label"
                      aria-invalid={Boolean(dimensionsError) || undefined}
                      aria-describedby={controlDescription(
                        "size-preset",
                        dimensionsError,
                      )}
                    >
                      {sizeChoices.map((choice) => {
                        const active =
                          choice.value === sizeKey(values.width, values.height);
                        return (
                          <button
                            key={choice.value}
                            type="button"
                            className={`ratio-pill ${active ? "is-active" : ""}`}
                            aria-pressed={active}
                            onClick={() => selectSize(choice.value)}
                          >
                            {choice.icon}
                            <span>{choice.label}</span>
                          </button>
                        );
                      })}
                    </div>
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
            <div className="inspector-tabs-bar">
              <div
                className="inspector-tabs"
                role="tablist"
                aria-label={c("Parameter groups")}
              >
                {visibleParamTabs.map((tab) => {
                  const selected = !showAllParamTabs && effectiveParamTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      role="tab"
                      aria-selected={selected}
                      className={`inspector-tab ${selected ? "is-active" : ""}`}
                      onClick={() => selectParamTab(tab.id)}
                    >
                      <span>{c(tab.label)}</span>
                      {tab.count > 0 && (
                        <span className="inspector-tab__count" aria-hidden="true">
                          {tab.count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="composer__rail-scroll">
            <div id="advanced-controls">
              <StudioSettingsOrder
                text={c}
                activeTab={effectiveParamTab}
                showAll={showAllParamTabs}
              >
              <SettingsSection
                id="settings-generation"
                title={c("Base generation")}
                summary={generationSummary(
                  values,
                  {
                    workflowLabel: activeWorkflowPreset?.label ?? null,
                    quantizedModel: /int8/i.test(selectedBackend?.model_badge ?? values.model),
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

              {settingsVisible("finishing") && (
              <SettingsSection
                id="settings-finishing"
                title={c("Image enhancements")}
                summary={finishingSummary(values, options?.limits.restoration_mode_labels, c)}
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
                  options={options}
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
                      onChange={(value) => setField("outputFormat", value)}
                      options={(limits?.output_formats ?? [values.outputFormat]).map((format) => ({
                        value: format,
                        label: outputFormatName(format),
                      }))}
                    />
                  </Field>
                </div>
              </SettingsSection>
              </StudioSettingsOrder>
            </div>
          </div>
        </aside>

        {feedEnabled && (
          <aside
            id="composer-feed"
            className="composer__feed"
            aria-label={c("Recent creations")}
            aria-hidden={!feedOpen || feedEmpty || promptExpanded || undefined}
          >
            <CreationFeed
              enabled={feedEnabled}
              acceptedJobs={acceptedJobs}
              status={status}
              galleryUpdate={galleryUpdate}
              onOpenQueue={onOpenQueue}
              onOpenGallery={onOpenGallery}
              onRemix={onRemix}
              onOpenChatEdit={onOpenChatEdit}
              onSendToWorkflow={onSendToWorkflow}
              onEmptyChange={setFeedEmpty}
              onNotify={onNotify}
            />
          </aside>
        )}
      </StudioWorkbench>
      {inspectorOpen && (
        <div
          className="composer__rail-backdrop"
          aria-hidden="true"
          onClick={() => setInspectorOpen(false)}
        />
      )}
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
    previous.status?.stage === next.status?.stage &&
    previous.status?.eta_seconds === next.status?.eta_seconds &&
    previous.status?.state === next.status?.state &&
    Boolean(previous.statusError) === Boolean(next.statusError) &&
    previous.acceptedJobs === next.acceptedJobs &&
    previous.galleryUpdate?.token === next.galleryUpdate?.token &&
    previous.feedEnabled === next.feedEnabled &&
    previous.queueOpen === next.queueOpen &&
    previous.onCloseQueue === next.onCloseQueue &&
    previous.remix?.token === next.remix?.token &&
    previous.onRemixHandled === next.onRemixHandled &&
    previous.onDraftChange === next.onDraftChange &&
    previous.onDraftFlush === next.onDraftFlush &&
    previous.queueEachLine === next.queueEachLine &&
    previous.onQueueEachLineChange === next.onQueueEachLineChange &&
    previous.onOpenQueue === next.onOpenQueue &&
    previous.onOpenGallery === next.onOpenGallery &&
    previous.onRemix === next.onRemix &&
    previous.onOpenChatEdit === next.onOpenChatEdit &&
    previous.onSendToWorkflow === next.onSendToWorkflow &&
    previous.onAccepted === next.onAccepted &&
    previous.onNotify === next.onNotify,
);
