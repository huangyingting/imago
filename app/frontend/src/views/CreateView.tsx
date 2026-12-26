import {
  Ban,
  Maximize2,
  Palette,
  PanelBottomClose,
  PanelBottomOpen,
  Save,
  SlidersHorizontal,
  UserRound,
  WandSparkles,
} from "lucide-react";
import {
  memo,
  type ChangeEvent,
  type ComponentType,
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
} from "react";

import type { ImageDescriptionSession } from "../components/ImageDescriptionPanel";
import { Tooltip } from "../ui";
import { CreationFeed } from "../features/studio/components/CreationFeed";
import { StudioCanvasDock } from "../features/studio/components/StudioCanvasDock";
import { StudioInspectorRail } from "../features/studio/components/StudioInspectorRail";
import {
  PARAM_TAB_GROUPS,
  type ParameterTabId,
} from "../features/studio/components/StudioSettingsOrder";
import { StudioWorkbench } from "../features/studio/components/StudioWorkbench";
import {
  createLocalizedLoraCatalog,
  loraTriggerBuckets,
} from "../features/studio/conditioning/catalog";
import { loraMetadataHint } from "../features/studio/conditioning/triggers";
import {
  formFromDefaults,
  formFromRecipe,
} from "../features/studio/domain/hydration";
import {
  carriedModelPresetSizes,
  matchingModelPreset,
} from "../features/studio/domain/modelPresets";
import {
  composeVisualRelayModes,
  isActiveVisualRelayMode,
  matchingEnhancementType,
  matchingSize,
  outputFormatName,
  recipeWorkflowId,
  sizeKey,
} from "../features/studio/domain/presentation";
import { planPromptQueue } from "../features/studio/domain/promptQueue";
import { canonicalRecipeFingerprint } from "../features/studio/domain/recipeFingerprint";
import {
  STUDIO_SETTINGS_FIELDS,
  STUDIO_SETTINGS_GROUPS,
  type StudioSettingsGroup,
} from "../features/studio/domain/sections";
import type { StudioStatus } from "../features/studio/domain/studioStatus";
import type { StudioForm } from "../features/studio/hooks/studioForm";
import { useEnhancementActions } from "../features/studio/hooks/useEnhancementActions";
import { useGuidanceWorkflows } from "../features/studio/hooks/useGuidanceWorkflows";
import { useImageDescriptionActions } from "../features/studio/hooks/useImageDescriptionActions";
import { useRecipeActions } from "../features/studio/hooks/useRecipeActions";
import { useRecipeDialogs } from "../features/studio/hooks/useRecipeDialogs";
import { useStructureReference } from "../features/studio/hooks/useStructureReference";
import { useStudioConfiguration } from "../features/studio/hooks/useStudioConfiguration";
import { useStudioFieldController } from "../features/studio/hooks/useStudioFieldController";
import { useStudioGuidanceSync } from "../features/studio/hooks/useStudioGuidanceSync";
import { useStudioSubmission } from "../features/studio/hooks/useStudioSubmission";
import { useStyleReferences } from "../features/studio/hooks/useStyleReferences";
import { useVisualRelayActions } from "../features/studio/hooks/useVisualRelayActions";
import { RecipeBar } from "../features/studio/recipes/RecipeBar";
import { RecipeDialogs } from "../features/studio/recipes/RecipeDialogs";
import {
  initialStudioFormState,
  studioFormReducer,
} from "../features/studio/state/studioFormReducer";
import { composerText, type ComposerTextParams } from "../features/studio/text";
import { useDismissiblePopover } from "../hooks/useDismissiblePopover";
import type { NotificationInput } from "../hooks/useNotifications";
import { useSidePanel } from "../hooks/useSidePanel";
import { useI18n } from "../i18n";
import {
  INITIAL_GENERATION_FORM,
  clampSteps,
  composerWorkflow,
  dlss5FormValues,
  expectedOutputSize,
  loraCollectionsFor,
  outputSizeRules,
  panelImageLimit,
  referenceMode,
  resolveBackendCapabilities,
  validateGenerationSettings,
  type ActiveVisualGuidanceSource,
  type GenerationDraft,
  type GenerationErrors,
  type GenerationField,
  type GenerationFormValues,
  type GenerationRemix,
  type PendingGenerationRemix,
  type VisualGuidanceSource,
} from "../lib/generation";
import { styleReferenceSettings } from "../lib/generation/references";
import type {
  ComposerChoiceOption,
  GenerationDefaults,
  IdentityReference,
  Job,
  Recipe,
  VisualRelayMode,
} from "../types/api";
import type { GalleryUpdate } from "./GalleryView";

const EMPTY_JOBS: Job[] = [];

interface CreateViewProps {
  status: StudioStatus | null;
  /** The status poll failed while the event stream is down. */
  serviceUnreachable?: boolean;
  acceptedJobs?: Job[];
  galleryUpdate?: GalleryUpdate;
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
  serviceUnreachable = false,
  acceptedJobs = EMPTY_JOBS,
  galleryUpdate,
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
  const initialOverrides = initialRemix?.values ?? initialDraft?.values ?? {};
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
  const [selectedRecipeId, setSelectedRecipeId] = useState(
    initialRemix ? "" : (initialDraft?.recipeId ?? ""),
  );
  const recipeSelectionEstablishedRef = useRef(
    Boolean(initialRemix || initialDraft),
  );

  const {
    defaults,
    setDefaults,
    setBaseOptions,
    options,
    recipes,
    setRecipes,
    recipesLoaded,
    defaultRecipeId,
    setDefaultRecipeId,
    originalRecipeId,
    setOriginalRecipeId,
    configurationError,
  } = useStudioConfiguration({
    c,
    latestOverridesRef,
    standardSamplingRef,
    recipeSelectionEstablishedRef,
    setSelectedRecipeId,
    dispatchForm,
    onNotify,
  });

  const recipeDialogs = useRecipeDialogs();
  const {
    recipeEditorOpen,
    editingRecipe,
    deletingRecipe,
    recipeName,
    setRecipeName,
    recipeDescription,
    setRecipeDescription,
    recipeBusy,
    recipeError,
    setRecipeError,
    recipeMenuOpen,
    setRecipeMenuOpen,
    recipeEditorReturnTargetRef,
    recipeManagementCancelRef,
    restoreRecipeFocusRef,
  } = recipeDialogs;

  const [openSettings, setOpenSettings] = useState<Set<StudioSettingsGroup>>(
    () => new Set(initialRemix ? STUDIO_SETTINGS_GROUPS : ["generation"]),
  );
  const [activeParamTab, setActiveParamTab] =
    useState<ParameterTabId>("generation");
  const [showAllParamTabs, setShowAllParamTabs] = useState<boolean>(() =>
    Boolean(initialRemix),
  );
  // At most one right-side panel is open: opening the inspector closes the
  // queue and the queue closes the inspector. Narrow, it overlays the page
  // and Escape closes it.
  const inspector = useSidePanel({
    initialOpen: initialRemix ? true : undefined,
    queueOpen,
    onCloseQueue,
    closeOnEscape: true,
  });
  const { open: inspectorOpen, setOpen: setInspectorOpen, toggle: togglePanel } =
    inspector;
  const [feedOpen, setFeedOpen] = useState<boolean>(true);
  const [promptExpanded, setPromptExpanded] = useState<boolean>(false);
  const [feedEmpty, setFeedEmpty] = useState<boolean>(true);

  const toggleInspector = useCallback(() => {
    setPromptExpanded(false);
    togglePanel();
  }, [togglePanel]);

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
      (initialOverrides.visualRelayMode &&
      initialOverrides.visualRelayMode !== "off"
        ? initialOverrides.visualRelayMode
        : ""),
  );
  const [structureUploadBusy, setStructureUploadBusy] = useState(false);
  const [structureUploadError, setStructureUploadError] = useState<
    string | null
  >(null);
  const initialStyleReference =
    initialRemix?.styleReference ??
    initialDraft?.styleReference ?? { enabled: false, references: [] };
  const [styleReferenceEnabled, setStyleReferenceEnabled] = useState(
    initialStyleReference.enabled,
  );
  const [styleReferences, setStyleReferences] = useState<IdentityReference[]>(
    initialStyleReference.references,
  );
  const [styleReferenceUploadBusy, setStyleReferenceUploadBusy] =
    useState(false);
  const [styleReferenceUploadError, setStyleReferenceUploadError] = useState<
    string | null
  >(null);
  const [editUploadBusy, setEditUploadBusy] = useState({
    source: false,
    mask: false,
  });
  const editUploadSeqRef = useRef({ source: 0, mask: 0 });
  const anyEditUploadBusy = editUploadBusy.source || editUploadBusy.mask;
  const [unavailableStyleReferenceIds, setUnavailableStyleReferenceIds] =
    useState<ReadonlySet<string>>(() => new Set());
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
  latestValuesRef.current = values;
  const latestVisualGuidanceSourceRef = useRef(visualGuidanceSource);
  latestVisualGuidanceSourceRef.current = visualGuidanceSource;

  const selectedBackend = options?.model_backends[values.model];
  const redrawBackend =
    options?.model_backends[values.tiledRedrawModel || values.model];
  const limits = options?.limits;
  const backendCaps = resolveBackendCapabilities(selectedBackend);
  const activeWorkflowPreset =
    backendCaps.hasWorkflows && values.workflow !== "standard"
      ? composerWorkflow(selectedBackend, values.workflow)
      : undefined;
  const latentControlsAvailable = backendCaps.supportsRefine;
  const loraControlsAvailable = backendCaps.supportsLoras;
  const cfgAvailable = backendCaps.supportsCfg;
  const negativeGuidanceAvailable = backendCaps.supportsNegativeGuidance;

  const structureControlCapability = options?.structure_control;
  const styleReferenceCapability = options?.style_reference;
  const styleReferenceAvailable = styleReferenceCapability?.available === true;
  const { styleReferenceCharacterPaths, styleReferenceCompatiblePaths } =
    useMemo(() => {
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
    }, [options?.lora_collections]);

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
    () =>
      validateGenerationSettings(
        settingsValidationValuesRef.current,
        locale,
        selectedBackend,
        limits,
        redrawBackend,
        options?.prompt_styles,
      ),
    [
      settingsOnlyKey,
      locale,
      selectedBackend,
      limits,
      redrawBackend,
      options?.prompt_styles,
    ],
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
  const selectedEnhancementPreset = matchingEnhancementType(
    options?.enhancement.presets ?? [],
    values,
  );
  const matchedModelPreset = matchingModelPreset(
    selectedBackend,
    values,
    options,
  );
  const carriedModelSizes = carriedModelPresetSizes(selectedBackend, values);
  const carriedPresetSizes = options?.enhancement.presets
    .map((preset) => preset.sizes)
    .find(
      (presetSizes) =>
        presetSizes && matchingSize(presetSizes, values.width, values.height),
    );
  const sizes =
    matchedModelPreset?.sizes ??
    carriedModelSizes ??
    selectedBackend?.sizes ??
    selectedEnhancementPreset?.sizes ??
    carriedPresetSizes ??
    standardSizes;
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
          ? dlss5FormValues(values)
          : {}),
      },
      recipeId: selectedRecipeId,
      ...(draftOnly ? { draftOnly: true } : {}),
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
    if (recipeEditorOpen) {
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
  }, [recipeEditorOpen]);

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

  const compatibleLoraCollections = useMemo(
    () => loraCollectionsFor(options?.lora_collections ?? [], selectedBackend),
    [options?.lora_collections, selectedBackend],
  );
  const stack = values.loras;
  const loraCatalog = useMemo(
    () => createLocalizedLoraCatalog(compatibleLoraCollections, locale),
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
  const styleStack = stack.filter((entry) => !characterPaths.has(entry.name));
  const activeStyleItems = styleReferenceEnabled
    ? stackableItems.filter((item) =>
        styleReferenceCompatiblePaths.has(item.path),
      )
    : stackableItems;
  const unusedStyles = activeStyleItems.filter(
    (item) => !stack.some((entry) => entry.name === item.path),
  );
  const triggerBuckets = loraTriggerBuckets(stack, semanticItemsByPath);

  const {
    setField,
    prefillNegativePrompt,
    selectSize,
    selectModelPreset,
    setLoras,
    setLoraTriggers,
    setCharacter,
  } = useStudioFieldController({
    c,
    options,
    defaults,
    selectedBackend,
    values,
    overrides,
    latestValuesRef,
    standardSamplingRef,
    formRef,
    sizes,
    deploymentSizes,
    characterItems,
    characterPaths,
    dispatchForm,
    setSubmitError,
    setStyleReferenceEnabled,
    setVisualGuidanceSource,
    setStructureReference,
  });

  useStudioGuidanceSync({
    options,
    visualGuidanceSource,
    setVisualGuidanceSource,
    lastVisualGuidanceSourceRef,
    lastVisualRelayModeRef,
    visualRelayMode: values.visualRelayMode,
    generatedVisualRelayModes,
    structureControlSourceAvailable,
    structureControlModes,
    structureReference,
    structureControlMode: values.structureControlMode,
    tiledRedrawEnabled: values.tiledRedrawEnabled,
    setField,
    setStructureUploadError,
    setSubmitError,
  });

  const form: StudioForm = {
    c,
    options,
    values,
    latestValuesRef,
    dispatchForm,
    setField,
    formRef,
    setTouched,
    setSubmitError,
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

  const { removeStructureReference, uploadStructureReference } =
    useStructureReference({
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

  const studioWorkflows = useMemo(() => options?.workflows ?? [], [options]);
  const guidanceCanvas =
    visualGuidanceSource !== "off" || styleReferenceEnabled;
  const activeWorkflow =
    studioWorkflows.find((wf) =>
      values.editMode
        ? wf.edit_mode === values.editMode
        : !wf.edit_mode &&
          wf.canvas === (guidanceCanvas ? "guidance-references" : "prompt"),
    ) ?? null;
  const activeWorkflowId = activeWorkflow?.id;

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
  const restoredSeed = restoredSeedRef.current;
  const recipeFingerprints = useMemo(
    () =>
      new Map(
        recipes.map((recipe) => [
          recipe.id,
          canonicalRecipeFingerprint(formForRecipe(recipe)),
        ]),
      ),
    [
      recipes,
      defaults,
      visualRelayPresets,
      options?.model_backends,
      originalRecipeId,
      restoredSeed,
    ],
  );
  const currentRecipeSnapshot = canonicalRecipeFingerprint(values);
  const recipeDirty =
    selectedRecipe !== null &&
    recipeFingerprints.get(selectedRecipe.id) !== currentRecipeSnapshot;
  const fallbackWorkflowId = studioWorkflows[0]?.id ?? "text-to-image";
  const modeRecipesForMatch = activeWorkflowId
    ? recipes.filter(
        (recipe) =>
          recipeWorkflowId(recipe, fallbackWorkflowId) === activeWorkflowId,
      )
    : recipes;
  const matchingSavedRecipe =
    modeRecipesForMatch.find(
      (recipe) =>
        recipe.id === defaultRecipeId &&
        recipeFingerprints.get(recipe.id) === currentRecipeSnapshot,
    ) ??
    modeRecipesForMatch.find(
      (recipe) => recipeFingerprints.get(recipe.id) === currentRecipeSnapshot,
    ) ??
    null;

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
      const invalid = [
        ...(formRef.current?.querySelectorAll<HTMLElement>(
          '.composer__core-bar [aria-invalid="true"], .composer__rail [aria-invalid="true"]',
        ) ?? []),
      ].find((el) => !el.closest("[hidden]"));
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
    closeDeleteConfirm,
    closeRecipeEditor,
    deleteRecipe,
    openDeleteConfirm,
    openRecipeEditor,
    openRenameEditor,
    saveEditorRecipe,
    saveRecipeOnEnter,
    selectRecipe,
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
    setOptions: setBaseOptions,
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

  const { applyGuidanceMode, guidanceCanvasMode, selectStudioWorkflow } =
    useGuidanceWorkflows({
      form,
      dialogs: recipeDialogs,
      activeWorkflow,
      applyRecipe,
      defaultRecipeId,
      guidanceAfterRenderRef,
      generatedVisualRelayModes,
      lastVisualGuidanceSourceRef,
      lastVisualRelayModeRef,
      preferredVisualRelayMode,
      recipes,
      selectedRecipeId,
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

  const { handleSubmit, insertEditTag, removeEditRef, uploadEdit } =
    useStudioSubmission({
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
  const serviceWarning = serviceUnreachable
    ? c("The local service is unreachable. Prompts cannot be queued right now.")
    : status && !status.ready && status.state !== "running"
      ? c("The service is not ready yet. Prompts will queue until it recovers.")
      : null;
  const stepsValue = clampSteps(
    Number(values.steps || Number.NaN),
    selectedBackend,
    values.workflow,
  );
  const sizeChoices = useMemo(() => {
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
  const negativePromptInert =
    Boolean(activeWorkflow?.edit_mode) &&
    (Number(values.cfg) || 1) <= 1 &&
    !values.negativePrompt.trim();
  const visibleSettingsGroups = STUDIO_SETTINGS_GROUPS.filter((group) => {
    if (activeWorkflow && !activeWorkflow.sections.includes(group)) return false;
    if (group === "negative") return cfgAvailable && !negativePromptInert;
    if (!loraControlsAvailable && ["style", "character"].includes(group)) {
      return false;
    }
    if (group === "character") return characterItems.length > 0;
    return true;
  });
  const settingsVisible = (group: StudioSettingsGroup) =>
    visibleSettingsGroups.includes(group);
  const allVisibleSettingsOpen = visibleSettingsGroups.every((group) =>
    openSettings.has(group),
  );
  const finalSize = expectedOutputSize(
    values,
    outputSizeRules(limits, redrawBackend),
  );
  const imagePipelineSummary =
    values.editMode && values.editUseSourceSize
      ? `${c("Match source")} · ${c(selectedEnhancementPreset?.label ?? "Custom")}`
      : `${selectedSize?.ratio ?? c("Custom")} · ${c(
          selectedEnhancementPreset?.label ?? "Custom",
        )}${finalSize ? ` · ${finalSize.width} × ${finalSize.height}` : ""}`;

  const dockModelChoices =
    activeWorkflow?.models && activeWorkflow.models.length > 0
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

  const paramTabDefs: ReadonlyArray<{
    id: ParameterTabId;
    label: string;
    icon: ComponentType<{ size?: number; "aria-hidden"?: boolean }>;
    count: number;
  }> = [
    {
      id: "generation",
      label: "Base generation",
      icon: SlidersHorizontal,
      count: activeWorkflowPreset ? 1 : 0,
    },
    {
      id: "style",
      label: "Style",
      icon: Palette,
      count: styleStack.length,
    },
    {
      id: "character",
      label: "Character",
      icon: UserRound,
      count: selectedCharacter ? 1 : 0,
    },
    {
      id: "upscale",
      label: "Refine & upscale",
      icon: Maximize2,
      count:
        (values.seedvr2Enabled ? 1 : 0) +
        (values.blendEnabled ? 1 : 0) +
        (values.modelUpscaleEnabled ? 1 : 0) +
        (values.tiledRedrawEnabled ? 1 : 0) +
        (values.colorMatchEnabled ? 1 : 0),
    },
    {
      id: "finishing",
      label: "Image enhancements",
      icon: WandSparkles,
      count:
        (values.dlss5Enabled ? 1 : 0) +
        (values.finalCleanup ? 1 : 0) +
        (values.restorationMode && values.restorationMode !== "off" ? 1 : 0) +
        (values.tonalBalance ? 1 : 0),
    },
    {
      id: "negative",
      label: "Negative prompt",
      icon: Ban,
      count:
        (values.negativePrompt.trim() ? 1 : 0) +
        (Number(values.negativeGuidanceStrength) > 0 ? 1 : 0),
    },
    {
      id: "delivery",
      label: "Saving",
      icon: Save,
      count: values.outputSubdir.trim() ? 1 : 0,
    },
  ];
  const visibleParamTabs = paramTabDefs.filter((tab) =>
    PARAM_TAB_GROUPS[tab.id].some((group) => settingsVisible(group)),
  );
  const effectiveParamTab: ParameterTabId = visibleParamTabs.some(
    (tab) => tab.id === activeParamTab,
  )
    ? activeParamTab
    : (visibleParamTabs[0]?.id ?? "generation");
  const allParamsExpanded = allVisibleSettingsOpen && showAllParamTabs;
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

  const pickStarter = useCallback(
    (starter: string) => {
      setField("prompt", starter);
      window.requestAnimationFrame(() => {
        formRef.current
          ?.querySelector<HTMLTextAreaElement>("#prompt")
          ?.focus();
      });
    },
    [setField],
  );

  return (
    <div className="view create-view">
      <h1 className="sr-only">{c("Studio")}</h1>
      <StudioWorkbench
        formRef={formRef}
        onSubmit={handleSubmit}
        inspectorOpen={inspectorOpen}
        feedOpen={feedOpen}
        feedEmpty={feedEmpty}
        promptExpanded={promptExpanded}
      >
        <div className="composer__topbar">
          <RecipeBar
            state={{
              workflows: studioWorkflows,
              activeWorkflowId,
              workflowBusy:
                recipeBusy || structureUploadBusy || styleReferenceUploadBusy,
              recipes,
              selectedRecipe,
              selectedRecipeId,
              originalRecipeId,
              defaultRecipeId,
              recipeDirty,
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
              selectRecipe,
              toggleMenu: () => setRecipeMenuOpen((current) => !current),
              openCopyEditor: (returnTarget = "save") =>
                openRecipeEditor(returnTarget),
              openRenameEditor,
              setAsDefault: (recipeId) => void setAsDefault(recipeId),
              openDeleteConfirm,
              revertSelectedChanges: () => {
                if (selectedRecipe) {
                  applyRecipe(selectedRecipe.id, true);
                }
              },
              saveSelectedChanges: () => updateRecipe(),
            }}
            focus={{
              menuRef: recipeMenuRef,
              menuButtonRef: recipeMenuButtonRef,
              saveButtonRef: saveRecipeRef,
              onMenuBlur: recipeMenu.onBlur,
              onMenuButtonKeyDown: recipeMenu.onTriggerKeyDown,
            }}
            trailing={
              !feedEmpty ? (
                <Tooltip
                  label={c(
                    feedOpen
                      ? "Hide recent creations"
                      : "Show recent creations",
                  )}
                  placement="bottom"
                >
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
                    onClick={() => setFeedOpen((open) => !open)}
                  >
                    {feedOpen ? (
                      <PanelBottomClose size={15} aria-hidden="true" />
                    ) : (
                      <PanelBottomOpen size={15} aria-hidden="true" />
                    )}
                    <span>{c("Recent creations")}</span>
                  </button>
                </Tooltip>
              ) : undefined
            }
            displayName={recipeDisplayName}
            text={c}
          />
        </div>

        <StudioCanvasDock
          c={c}
          locale={locale}
          formRef={formRef}
          initialRemix={initialRemix}
          activeWorkflow={activeWorkflow}
          options={options}
          defaults={defaults}
          selectedBackend={selectedBackend}
          values={values}
          latestValuesRef={latestValuesRef}
          dispatchForm={dispatchForm}
          setField={setField}
          touch={touch}
          displayedError={displayedError}
          guidanceCanvasMode={guidanceCanvasMode}
          styleReferenceAvailable={styleReferenceAvailable}
          styleReferences={styleReferences}
          styleReferenceUploadBusy={styleReferenceUploadBusy}
          styleReferenceError={styleReferenceError}
          unavailableStyleReferenceIds={unavailableStyleReferenceIds}
          applyGuidanceMode={applyGuidanceMode}
          uploadStyleFile={uploadStyleFile}
          removeStyleReference={removeStyleReference}
          swapStyleReferences={swapStyleReferences}
          setStyleReferencePreviewAvailable={setStyleReferencePreviewAvailable}
          structureReference={structureReference}
          structureUploadBusy={structureUploadBusy}
          structureError={structureError}
          structureControlModes={structureControlModes}
          uploadDepthFile={uploadDepthFile}
          removeStructureReference={removeStructureReference}
          visualRelayModes={visualRelayModes}
          generatedVisualRelayModes={generatedVisualRelayModes}
          lastVisualRelayModeRef={lastVisualRelayModeRef}
          selectVisualRelayPreset={selectVisualRelayPreset}
          customizeVisualRelayPrefix={customizeVisualRelayPrefix}
          editReferenceMode={editReferenceMode}
          allEditRefs={allEditRefs}
          maxEditRefs={maxEditRefs}
          editUploadBusy={editUploadBusy}
          anyEditUploadBusy={anyEditUploadBusy}
          uploadEdit={uploadEdit}
          insertEditTag={insertEditTag}
          removeEditRef={removeEditRef}
          promptExpanded={promptExpanded}
          onTogglePromptExpanded={() => setPromptExpanded((open) => !open)}
          draftOnly={draftOnly}
          setDraftOnly={setDraftOnly}
          queueEachLine={queueEachLine}
          setLocalQueueEachLine={setLocalQueueEachLine}
          onQueueEachLineChange={onQueueEachLineChange}
          promptError={promptError}
          promptQueue={promptQueue}
          promptQueueOverLimit={promptQueueOverLimit}
          triggerBuckets={triggerBuckets}
          handlePromptPaste={handlePromptPaste}
          pickStarter={pickStarter}
          setAttempted={setAttempted}
          setSubmitError={setSubmitError}
          setLoraTriggers={setLoraTriggers}
          submitting={submitting}
          descriptionDialog={descriptionDialog}
          setDescriptionDialog={setDescriptionDialog}
          describeFile={describeFile}
          useImageDescription={useImageDescription}
          serviceWarning={serviceWarning}
          configurationError={configurationError}
          attempted={attempted}
          submitError={submitError}
          inspectorOpen={inspectorOpen}
          collapsedSummaryText={collapsedSummaryText}
          toggleInspector={toggleInspector}
          repeatCount={repeatCount}
          setRepeatCount={setRepeatCount}
        />

        <StudioInspectorRail
          c={c}
          locale={locale}
          inspectorOpen={inspectorOpen}
          promptExpanded={promptExpanded}
          onCloseInspector={() => setInspectorOpen(false)}
          allParamsExpanded={allParamsExpanded}
          onToggleExpandAll={() => {
            if (allParamsExpanded) {
              setShowAllParamTabs(false);
              setOpenSettings(new Set());
            } else {
              setShowAllParamTabs(true);
              setOpenSettings(new Set(visibleSettingsGroups));
            }
          }}
          options={options}
          activeWorkflow={activeWorkflow}
          selectedBackend={selectedBackend}
          values={values}
          dockEffectiveModel={dockEffectiveModel}
          dockModelOptions={dockModelOptions}
          coreModelHint={coreModelHint}
          coreModelPresets={coreModelPresets}
          matchedModelPreset={matchedModelPreset}
          coreModelPresetHint={coreModelPresetHint}
          dockShowFraming={dockShowFraming}
          sizeChoices={sizeChoices}
          dimensionsError={dimensionsError}
          visibleParamTabs={visibleParamTabs}
          effectiveParamTab={effectiveParamTab}
          showAllParamTabs={showAllParamTabs}
          onSelectParamTab={selectParamTab}
          openSettings={openSettings}
          settingsVisible={settingsVisible}
          toggleSettings={toggleSettings}
          activeWorkflowPreset={activeWorkflowPreset}
          stepsValue={stepsValue}
          styleReferenceEnabled={styleReferenceEnabled}
          activeStructureReference={activeStructureReference}
          restoredSeedRef={restoredSeedRef}
          setField={setField}
          selectSize={selectSize}
          selectModelPreset={selectModelPreset}
          touch={touch}
          displayedError={displayedError}
          dispatchForm={dispatchForm}
          setSubmitError={setSubmitError}
          imagePipelineSummary={imagePipelineSummary}
          latentControlsAvailable={latentControlsAvailable}
          selectedEnhancementPreset={selectedEnhancementPreset}
          selectEnhancementPreset={selectEnhancementPreset}
          setEnhancementField={setEnhancementField}
          setEnhancementFields={setEnhancementFields}
          setPipelineStage={setPipelineStage}
          stack={stack}
          styleStack={styleStack}
          activeStyleItems={activeStyleItems}
          unusedStyles={unusedStyles}
          semanticItemsByPath={semanticItemsByPath}
          setLoras={setLoras}
          styleHint={styleHint}
          styleSummary={styleSummary}
          characterItems={characterItems}
          selectedCharacter={selectedCharacter}
          selectedCharacterItem={selectedCharacterItem}
          characterHint={characterHint}
          characterSummary={characterSummary}
          setCharacter={setCharacter}
          guidanceSummary={guidanceSummary}
          handleNegativePromptPaste={handleNegativePromptPaste}
          negativeGuidanceAvailable={negativeGuidanceAvailable}
          prefillNegativePrompt={prefillNegativePrompt}
          outputFormatLabel={outputFormatLabel}
        />

        <aside
          id="composer-feed"
          className="composer__feed"
          aria-label={c("Recent creations")}
          aria-hidden={!feedOpen || feedEmpty || promptExpanded || undefined}
        >
          <CreationFeed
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
          editingRecipe,
          deletingRecipe,
          selectedRecipe,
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
            void saveEditorRecipe(recipeName.trim(), recipeDescription.trim()),
          closeDelete: closeDeleteConfirm,
          deleteRecipe: () => void deleteRecipe(),
        }}
        focus={{
          nameRef: recipeNameRef,
          managementCancelRef: recipeManagementCancelRef,
        }}
        displayName={recipeDisplayName}
        text={c}
      />
    </div>
  );
}

// Callers pass stable callbacks and a memoized status slice, so the default
// shallow comparison skips the renders App makes for unrelated events.
export const CreateView = memo(CreateViewComponent);
