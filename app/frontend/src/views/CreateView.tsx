import {
  PanelBottomClose,
  PanelBottomOpen,
} from "lucide-react";
import {
  memo,
  type ChangeEvent,
  useCallback,
  useEffect,
  useReducer,
  useRef,
  useState,
} from "react";

import type { ImageDescriptionSession } from "../features/studio/components/ImageDescriptionPanel";
import { Button, Tooltip } from "../ui";
import { CreationFeed } from "../features/studio/components/CreationFeed";
import { StudioCanvasDock } from "../features/studio/components/StudioCanvasDock";
import { StudioInspectorRail } from "../features/studio/components/StudioInspectorRail";
import {
  PARAM_TAB_GROUPS,
  type ParameterTabId,
} from "../features/studio/components/StudioSettingsOrder";
import { StudioWorkbench } from "../features/studio/components/StudioWorkbench";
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
import { useStudioCapabilities } from "../features/studio/hooks/useStudioCapabilities";
import { useStudioConfiguration } from "../features/studio/hooks/useStudioConfiguration";
import { useStudioFieldController } from "../features/studio/hooks/useStudioFieldController";
import { useStudioGuidanceSync } from "../features/studio/hooks/useStudioGuidanceSync";
import { useStudioPresentation } from "../features/studio/hooks/useStudioPresentation";
import { useStudioRecipeSync } from "../features/studio/hooks/useStudioRecipeSync";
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
  dlss5FormValues,
  panelImageLimit,
  referenceMode,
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
  IdentityReference,
  Job,
  VisualRelayMode,
} from "../types/api";
import type { GalleryUpdate } from "../types/workspace";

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

  const {
    selectedBackend,
    redrawBackend,
    limits,
    activeWorkflowPreset,
    latentControlsAvailable,
    loraControlsAvailable,
    cfgAvailable,
    negativeGuidanceAvailable,
    structureControlCapability,
    styleReferenceCapability,
    styleReferenceAvailable,
    styleReferenceCharacterPaths,
    styleReferenceCompatiblePaths,
    structureControlModes,
    structureControlAvailable,
    structureControlSourceAvailable,
    activeStructureReference,
    promptQueue,
    promptQueueOverLimit,
    validation,
    settingsValidation,
    deploymentSizes,
    standardSizes,
    visualRelayModes,
    generatedVisualRelayModes,
    visualRelayPresets,
    selectedEnhancementPreset,
    matchedModelPreset,
    sizes,
    selectedSize,
    stack,
    semanticItemsByPath,
    characterItems,
    characterPaths,
    selectedCharacter,
    styleStack,
    activeStyleItems,
    unusedStyles,
    triggerBuckets,
  } = useStudioCapabilities({
    c,
    locale,
    options,
    values,
    queueEachLine,
    visualGuidanceSource,
    structureReference,
    styleReferenceEnabled,
    styleReferences,
    unavailableStyleReferenceIds,
  });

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

  const {
    studioWorkflows,
    activeWorkflow,
    activeWorkflowId,
    selectedRecipe,
    recipeDisplayName,
    formForRecipe,
    recipeDirty,
    revealSettingsErrors,
    leaveRecipeDialogsForInvalidSettings,
  } = useStudioRecipeSync({
    c,
    options,
    defaults,
    values,
    recipes,
    selectedRecipeId,
    setSelectedRecipeId,
    defaultRecipeId,
    originalRecipeId,
    recipeDataReady,
    visualGuidanceSource,
    styleReferenceEnabled,
    visualRelayPresets,
    restoredSeedRef,
    recipeSelectionEstablishedRef,
    settingsValidation,
    formRef,
    setTouched,
    setSubmitError,
    revealInvalidSettings,
    closeRecipeDialogs: recipeDialogs.closeRecipeDialogs,
    onNotify,
  });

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
  const {
    stepsValue,
    sizeChoices,
    styleHint,
    characterSummary,
    selectedCharacterItem,
    characterHint,
    styleSummary,
    guidanceSummary,
    outputFormatLabel,
    visibleSettingsGroups,
    settingsVisible,
    imagePipelineSummary,
    dockEffectiveModel,
    dockModelOptions,
    dockShowFraming,
    coreModelHint,
    coreModelPresets,
    coreModelPresetHint,
    visibleParamTabs,
    effectiveParamTab,
    allParamsExpanded,
    collapsedSummaryText,
  } = useStudioPresentation({
    c,
    locale,
    options,
    values,
    selectedBackend,
    redrawBackend,
    limits,
    activeWorkflow,
    activeWorkflowPreset,
    cfgAvailable,
    loraControlsAvailable,
    sizes,
    selectedSize,
    selectedEnhancementPreset,
    matchedModelPreset,
    stack,
    styleStack,
    characterItems,
    selectedCharacter,
    semanticItemsByPath,
    openSettings,
    activeParamTab,
    showAllParamTabs,
  });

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
    <div className="view create-view max-w-none mx-auto flex flex-col relative w-full h-[calc(_100dvh_-_var(--topbar-h)_-_var(--studio-main-pad,_var(--main-pad))_*_2_)] min-h-[440px] max-desktop:h-auto max-desktop:min-h-[calc(_100dvh_-_var(--topbar-h)_-_var(--studio-main-pad,_var(--main-pad))_*_2_)] max-tablet:h-auto max-tablet:min-h-[calc(100dvh_-_var(--topbar-h)_-_68px)]">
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
                  <Button
                    variant="secondary"
                    active={feedOpen}
                    className="recipe-bar__feed-toggle max-desktop:hidden"
                    aria-expanded={feedOpen}
                    aria-controls="composer-feed"
                    aria-label={c(
                      feedOpen
                        ? "Hide recent creations"
                        : "Show recent creations",
                    )}
                    icon={
                      feedOpen ? (
                        <PanelBottomClose size={15} aria-hidden="true" />
                      ) : (
                        <PanelBottomOpen size={15} aria-hidden="true" />
                      )
                    }
                    onClick={() => setFeedOpen((open) => !open)}
                  >
                    <span>{c("Recent creations")}</span>
                  </Button>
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
          className="composer__rail-backdrop hidden max-desktop:block max-desktop:fixed max-desktop:bg-scrim max-desktop:backdrop-blur-[2px]"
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
