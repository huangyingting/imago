import {
  ArrowLeftRight,
  Check,
  CircleAlert,
  ImagePlus,
  Info,
  LoaderCircle,
  Sparkles,
  X,
} from "lucide-react";
import {
  memo,
  type ChangeEvent,
  type ClipboardEvent,
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useEffectEvent,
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
import { PipelineControls } from "../features/studio/components/PipelineControls";
import { StudioWorkbench } from "../features/studio/components/StudioWorkbench";
import { StudioSettingsOrder } from "../features/studio/components/StudioSettingsOrder";
import { GenerationControls } from "../features/studio/components/GenerationControls";
import { WorkflowCanvas } from "../features/studio/components/WorkflowCanvas";
import {
  GuidanceCanvas,
  type GuidanceCanvasMode,
} from "../features/studio/components/GuidanceCanvas";
import { Tooltip } from "../components/Tooltip";
import {
  StudioField as Field,
  studioControlDescription as controlDescription,
} from "../features/studio/components/StudioField";
import {
  createLocalizedLoraCatalog,
  loraTriggerBuckets,
} from "../features/studio/conditioning/catalog";
import { SemanticControlGroupList } from "../features/studio/conditioning/SemanticControlGroupList";
import {
  selectCharacterInStack,
  setSemanticStrengthInStack,
} from "../features/studio/conditioning/stack";
import {
  initialLoraTriggers,
  loraMetadataHint,
  styleOptionHint,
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
import { canonicalRecipeFingerprint } from "../features/studio/domain/generationSpec";
import { composeVisualRelayModes, enhancementTypeFields, isActiveVisualRelayMode, localizedImageError, matchingEnhancementType, matchingSize, remapFraming, sizeKey, visualRelayHint } from "../features/studio/domain/presentation";
import {
  MAX_MULTILINE_PROMPT_BYTES,
  planPromptQueue,
} from "../features/studio/domain/promptQueue";
import {
  formFromDefaults,
  formFromRecipe,
  matchingVisualRelayPreset,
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
import { fileName, formatBytes } from "../lib/format";
import { clipboardImage, descriptionImageError } from "../lib/imageDescription";
import {
  DEFAULT_COMPOSER_STEPS,
  INITIAL_GENERATION_FORM,
  dlss5FormValues,
  restoreLegacyDlss5Draft,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  MAX_VISUAL_RELAY_PREFIX_LENGTH,
  OUTPUT_FORMATS,
  clampSteps,
  isMossModel,
  isMossDmdModel,
  expectedOutputSize,
  generationFormFromEnhancement,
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
  RecipeDraft,
  Job,
  LoraCollectionItem,
  LoraSelection,
  PerformanceMode,
  StructureControlMode,
  VariationMode,
  VisualRelayMode,
  ServiceStatus,
} from "../types/api";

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

const NEGATIVE_PROMPT_SUGGESTION = "Artifacts, text, blur";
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
    initialRemix?.values ?? restoreLegacyDlss5Draft(initialDraft?.values ?? {});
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
  const mossTwoPass = values.mossWorkflow === "two-pass" && (selectedBackend
    ? selectedBackend.family === "moss_image" && selectedBackend.variant !== "dmd"
    : isMossModel(values.model) && !isMossDmdModel(values.model));
  const latentControlsAvailable = selectedBackend
    ? selectedBackend.tasks.includes("refine")
    : !isMossModel(values.model);
  const loraControlsAvailable = selectedBackend
    ? selectedBackend.lora_formats.length > 0
    : !isMossModel(values.model);
  const cfgAvailable = selectedBackend
    ? selectedBackend.guidance_modes.includes("cfg")
    : !isMossDmdModel(values.model);
  const negativeGuidanceAvailable = selectedBackend
    ? selectedBackend.guidance_modes.includes("krea2_negative")
    : !isMossModel(values.model);
  const anatomyReviewAvailable = selectedBackend
    ? selectedBackend.capabilities.includes("review.anatomy")
    : !isMossModel(values.model);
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
  const visualRelayFieldHint = useMemo(
    () => visualRelayHint(locale),
    [locale],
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

  useEffect(() => {
    const controller = new AbortController();
    api
      .defaults(controller.signal)
      .then((response) => {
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
      })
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
      .then((response) => {
        setRecipes(response.recipes);
        setRecipesLoaded(true);
        setDefaultRecipeId(response.default_recipe_id);
        setOriginalRecipeId(response.original_recipe_id);
      })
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
      const backendId = (model: string) => options?.model_backends?.[model]?.id
        ?? (isMossDmdModel(model) ? "moss_image_dmd" : isMossModel(model) ? "moss_image" : "krea2");
      const samplingProfile = (model: string) =>
        options?.model_backends?.[model]?.sampling_profile ?? "";
      const backendChanged = typeof value === "string"
        && backendId(value) !== backendId(latestValuesRef.current.model);
      const samplingProfileChanged = typeof value === "string"
        && samplingProfile(value) !== samplingProfile(latestValuesRef.current.model);
      if (field === "model" && typeof value === "string" && (backendChanged || samplingProfileChanged)) {
        const moss = isMossModel(value);
        const withoutCfg = nextBackend
          ? !nextBackend.guidance_modes.includes("cfg")
          : isMossDmdModel(value);
        const nextSizes = nextBackend?.sizes ?? deploymentSizes;
        const remapped = remapFraming(latestValuesRef.current, sizes, nextSizes);
        const multiple = nextBackend?.resolution.multiple ?? 8;
        const snap = (dim: string) => {
          const n = Number(dim);
          if (!Number.isFinite(n) || n <= 0) return dim;
          return String(Math.max(multiple, Math.round(n / multiple) * multiple));
        };
        dispatchForm({
          type: "patch-fields",
          values: {
            model: value,
            width: snap(remapped.width),
            height: snap(remapped.height),
            steps: String(nextBackend?.default_steps ?? (moss && !withoutCfg ? 50 : 8)),
            cfg: String(nextBackend?.default_cfg ?? (moss && !withoutCfg ? 3 : 1)),
            sampler: nextBackend?.default_sampler ?? (moss ? "euler" : "er_sde"),
            scheduler: nextBackend?.default_scheduler ?? (moss ? "moss" : "simple"),
            performanceMode: "standard", variationMode: "stable",
            mossWorkflow: "standard",
            workflow: "standard",
            ...(latestValuesRef.current.editMode && !nextBackend?.edit_modes?.includes(latestValuesRef.current.editMode)
              ? { editMode: "", editSource: "", editReferences: [], editMask: "", editResolution: "", editUseSourceSize: false } : {}),
            loras: [],
            decodeVae: (nextBackend ? !nextBackend.backend_params.includes("decode_vae") : moss)
              ? "" : defaults?.params.decode_vae ?? "",
            negativeGuidanceStrength: "0", anatomyReview: false,
            visualRelayMode: "off",
            ...(withoutCfg ? { negativePrompt: "" } : {}),
            ...(latestValuesRef.current.tiledRedrawEnabled && !latestValuesRef.current.tiledRedrawModel
              ? {
                  tiledRedrawEnabled: false, colorMatchEnabled: false,
                  ...enhancementTypeFields(options?.enhancement?.presets ?? [], {
                    ...latestValuesRef.current, tiledRedrawEnabled: false, colorMatchEnabled: false,
                  }),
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
            ...(workflow ? {
              steps: String(workflow.steps ?? selectedBackend?.default_steps ?? 50),
              sampler: workflow.sampler ?? selectedBackend?.default_sampler ?? "euler",
              scheduler: workflow.scheduler ?? selectedBackend?.default_scheduler ?? "moss",
            } : value === "two-pass" ? { steps: "25", sampler: "er_sde", scheduler: "beta" }
              : field === "mossWorkflow" && value === "standard" ? { steps: "50", sampler: "euler", scheduler: "moss" } : {}),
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
      defaults?.params.decode_vae,
      deploymentSizes,
      options?.enhancement?.presets,
      options?.model_backends,
      selectedBackend,
      sizes,
    ],
  );

  const setStyleReferenceMode = useCallback(
    (enabled: boolean) => {
      if (enabled) {
        if (!styleReferenceAvailable) {
          setStyleReferenceUploadError(
            c("Style Reference is unavailable on this worker."),
          );
          return;
        }
        styleReferenceRestoreRef.current = {
          performanceMode: values.performanceMode,
          variationMode: values.variationMode,
          steps: values.steps,
          cfg: values.cfg,
          negativeGuidanceStrength: values.negativeGuidanceStrength,
          anatomyReview: values.anatomyReview,
          visualRelayMode: values.visualRelayMode,
          loras: values.loras,
          enhancementPreset: values.enhancementPreset,
          enhancementRevision: values.enhancementRevision,
          tiledRedrawEnabled: values.tiledRedrawEnabled,
          colorMatchEnabled: values.colorMatchEnabled,
        };
        styleReferenceGuidanceRestoreRef.current = visualGuidanceSource;
        dispatchForm({
          type: "patch-fields",
          values: {
            performanceMode: "standard",
            variationMode: "stable",
            steps: "8",
            cfg: "1",
            negativeGuidanceStrength: "0",
            anatomyReview: false,
            visualRelayMode: "off",
            loras: values.loras.filter(({ name }) =>
              styleReferenceCompatiblePaths.has(name)
            ),
            ...(values.tiledRedrawEnabled
              ? enhancementTypeFields(options?.enhancement?.presets ?? [], {
                  ...values, tiledRedrawEnabled: false, colorMatchEnabled: false,
                })
              : {}),
            tiledRedrawEnabled: false,
            colorMatchEnabled: false,
          },
        });
        setVisualGuidanceSource("off");
      } else {
        if (styleReferenceRestoreRef.current) {
          dispatchForm({
            type: "patch-fields",
            values: styleReferenceRestoreRef.current,
          });
        }
        if (styleReferenceGuidanceRestoreRef.current !== null) {
          setVisualGuidanceSource(
            styleReferenceGuidanceRestoreRef.current,
          );
        }
        styleReferenceRestoreRef.current = null;
        styleReferenceGuidanceRestoreRef.current = null;
      }
      setStyleReferenceEnabled(enabled);
      setStyleReferenceUploadError(null);
      setSubmitError(null);
    },
    [
      c,
      options?.enhancement?.presets,
      styleReferenceAvailable,
      styleReferenceCompatiblePaths,
      values,
      visualGuidanceSource,
    ],
  );

  const uploadStyleReference = async (
    event: ChangeEvent<HTMLInputElement>,
    replaceIndex?: number,
  ) => {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (!file) return;
    if (!styleReferenceCapability?.available) {
      setStyleReferenceUploadError(
        c("Style Reference is unavailable on this worker."),
      );
      return;
    }
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      setStyleReferenceUploadError(
        c("Choose a PNG, JPEG, or WebP image."),
      );
      return;
    }
    if (file.size > styleReferenceCapability.max_upload_bytes) {
      setStyleReferenceUploadError(
        c("Image must be at most {size}.", {
          size: formatBytes(styleReferenceCapability.max_upload_bytes),
        }),
      );
      return;
    }
    if (replaceIndex === undefined && styleReferences.length >= 2) {
      setStyleReferenceUploadError(
        c("Style Reference accepts at most two images."),
      );
      return;
    }
    setStyleReferenceUploadBusy(true);
    setStyleReferenceUploadError(null);
    try {
      const response = await api.uploadStyleReference(file);
      if (
        styleReferences.some(
          (reference, index) =>
            index !== replaceIndex &&
            reference.id === response.reference.id,
        )
      ) {
        setStyleReferenceUploadError(
          c("Choose a different second reference image."),
        );
        return;
      }
      setStyleReferences((current) => {
        if (replaceIndex === undefined) {
          return [...current, response.reference].slice(0, 2);
        }
        return current.map((reference, index) =>
          index === replaceIndex ? response.reference : reference
        );
      });
      if (!styleReferenceEnabled) {
        setStyleReferenceMode(true);
      }
      setTouched((current) => {
        const next = new Set(current);
        next.delete("styleReference");
        return next;
      });
    } catch (error) {
      setStyleReferenceUploadError(errorMessage(error));
    } finally {
      setStyleReferenceUploadBusy(false);
    }
  };

  const removeStyleReference = (index: number) => {
    setStyleReferences((current) =>
      current.filter((_reference, candidate) => candidate !== index)
    );
    setStyleReferenceUploadError(null);
    setSubmitError(null);
  };

  const setStyleReferencePreviewAvailable = useCallback(
    (referenceId: string, available: boolean) => {
      setUnavailableStyleReferenceIds((current) => {
        const unavailable = current.has(referenceId);
        if (
          (available && !unavailable) ||
          (!available && unavailable)
        ) {
          return current;
        }
        const next = new Set(current);
        if (available) {
          next.delete(referenceId);
        } else {
          next.add(referenceId);
        }
        return next;
      });
    },
    [],
  );

  const swapStyleReferences = () => {
    setStyleReferences((current) =>
      current.length === 2 ? [current[1], current[0]] : current
    );
    setSubmitError(null);
  };

  const restoreStandardModes = useCallback(() => {
    dispatchForm({
      type: "patch-fields",
      values: {
        performanceMode: "standard",
        variationMode: "stable",
        ...standardSamplingRef.current,
      },
    });
    setSubmitError(null);
  }, []);

  const selectPerformanceMode = useCallback(
    (mode: PerformanceMode) => {
      if (
        mode === "fast" &&
        values.performanceMode === "standard" &&
        values.variationMode === "stable"
      ) {
        standardSamplingRef.current = {
          steps: values.steps,
          cfg: values.cfg,
          sampler: values.sampler,
          scheduler: values.scheduler,
        };
      }
      dispatchForm({
        type: "patch-fields",
        values: mode === "fast"
          ? {
              performanceMode: "fast",
              variationMode: "stable",
              steps: "4",
              cfg: "1",
              sampler: "euler",
              scheduler: "simple",
              negativeGuidanceStrength: "0",
              visualRelayMode: "off",
            }
          : {
              performanceMode: "standard",
              ...(values.performanceMode === "fast"
                ? standardSamplingRef.current
                : {}),
            },
      });
      if (mode === "fast") {
        setVisualGuidanceSource("off");
      }
      setSubmitError(null);
    },
    [
      values.cfg,
      values.performanceMode,
      values.sampler,
      values.scheduler,
      values.steps,
      values.variationMode,
    ],
  );

  const selectVariationMode = useCallback(
    (mode: VariationMode) => {
      if (
        mode === "explore" &&
        values.performanceMode === "standard" &&
        values.variationMode === "stable"
      ) {
        standardSamplingRef.current = {
          steps: values.steps,
          cfg: values.cfg,
          sampler: values.sampler,
          scheduler: values.scheduler,
        };
      }
      dispatchForm({
        type: "patch-fields",
        values: mode === "explore"
          ? {
              performanceMode: "standard",
              variationMode: "explore",
              steps: "8",
              cfg: "1",
              sampler: "euler",
              scheduler: "simple",
              negativeGuidanceStrength: "0",
              visualRelayMode: "off",
              loras: [],
            }
          : {
              variationMode: "stable",
              ...(values.variationMode === "explore"
                ? standardSamplingRef.current
                : {}),
            },
      });
      if (mode === "explore") {
        setVisualGuidanceSource("off");
      }
      setSubmitError(null);
    },
    [
      values.cfg,
      values.performanceMode,
      values.sampler,
      values.scheduler,
      values.steps,
      values.variationMode,
    ],
  );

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

  const uploadStructureReference = async (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (!file) return;
    const capability = options?.structure_control;
    if (!capability?.available) {
      setStructureUploadError(
        c("Structure reference is unavailable on this worker."),
      );
      return;
    }
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      setStructureUploadError(c("Choose a PNG, JPEG, or WebP image."));
      return;
    }
    if (file.size > capability.max_upload_bytes) {
      setStructureUploadError(
        c("Image must be at most {size}.", {
          size: formatBytes(capability.max_upload_bytes),
        }),
      );
      return;
    }
    setStructureUploadBusy(true);
    setStructureUploadError(null);
    try {
      const response = await api.uploadStructureReference(file);
      setStructureReference(response.reference);
      const currentValues = latestValuesRef.current;
      const currentGuidanceSource =
        latestVisualGuidanceSourceRef.current;
      const referenceStillAvailable = (
        capability.modes ?? [{
          id: "fast" as const,
          label: "Fast",
          description: "",
          available: true,
          compatible_models: capability.compatible_models,
        }]
      ).some(
        (mode) =>
          mode.available !== false &&
          mode.compatible_models.includes(currentValues.model),
      );
      if (
        currentValues.tiledRedrawEnabled ||
        !referenceStillAvailable
      ) {
        if (currentGuidanceSource === "reference") {
          setVisualGuidanceSource("off");
          setField("visualRelayMode", "off");
        }
        return;
      }
      if (
        currentGuidanceSource !== "reference" ||
        currentValues.visualRelayMode !== "off"
      ) {
        return;
      }
      lastVisualGuidanceSourceRef.current = "reference";
      setField(
        "structureControlType",
        capability.default_type,
      );
      setField(
        "structureControlMode",
        capability.default_mode ?? "fast",
      );
      setField("visualRelayMode", "off");
      setTouched((current) => {
        const next = new Set(current);
        next.delete("structureControl");
        return next;
      });
      setSubmitError(null);
    } catch (error) {
      setStructureUploadError(errorMessage(error));
    } finally {
      setStructureUploadBusy(false);
    }
  };

  const removeStructureReference = () => {
    setStructureReference(null);
    setStructureUploadError(null);
    setSubmitError(null);
  };

  const preferredVisualRelayMode = ():
    | Exclude<VisualRelayMode, "off">
    | null => {
    const preferred = generatedVisualRelayModes.find(
      (mode) => mode.id === lastVisualRelayModeRef.current,
    );
    return preferred?.id ?? generatedVisualRelayModes[0]?.id ?? null;
  };

  const selectVisualGuidanceSource = (
    source: ActiveVisualGuidanceSource,
  ) => {
    if (structureUploadBusy || source === visualGuidanceSource) return;
    lastVisualGuidanceSourceRef.current = source;
    setVisualGuidanceSource(source);
    setStructureUploadError(null);
    setSubmitError(null);
    if (source === "generated") {
      const mode = preferredVisualRelayMode();
      if (!mode) return;
      lastVisualRelayModeRef.current = mode;
      setStructureReference(null);
      setField("visualRelayMode", mode);
      return;
    }
    if (values.visualRelayMode !== "off") {
      lastVisualRelayModeRef.current = values.visualRelayMode;
    }
    setField("visualRelayMode", "off");
  };

  const setVisualGuidanceEnabled = (enabled: boolean) => {
    if (structureUploadBusy) return;
    if (!enabled) {
      if (visualGuidanceSource !== "off") {
        lastVisualGuidanceSourceRef.current = visualGuidanceSource;
      }
      if (values.visualRelayMode !== "off") {
        lastVisualRelayModeRef.current = values.visualRelayMode;
      }
      setVisualGuidanceSource("off");
      setField("visualRelayMode", "off");
      setStructureUploadError(null);
      setSubmitError(null);
      return;
    }

    const generatedAvailable = generatedVisualRelayModes.length > 0;
    const referenceAvailable = structureControlSourceAvailable;
    const preferredSource = lastVisualGuidanceSourceRef.current;
    const source =
      preferredSource === "generated" && generatedAvailable
        ? "generated"
        : preferredSource === "reference" && referenceAvailable
          ? "reference"
          : generatedAvailable
            ? "generated"
            : "reference";
    lastVisualGuidanceSourceRef.current = source;
    setVisualGuidanceSource(source);
    if (source === "generated") {
      const mode = preferredVisualRelayMode();
      if (mode) {
        lastVisualRelayModeRef.current = mode;
        setField("visualRelayMode", mode);
      }
    } else {
      setField("visualRelayMode", "off");
    }
    setStructureUploadError(null);
    setSubmitError(null);
  };

  const selectVisualRelayPreset = (
    stage: "source" | "target",
    presetId: string,
  ) => {
    const preset = visualRelayPresets?.[stage].find(
      (entry) => entry.id === presetId,
    );
    const updates: Partial<GenerationFormValues> = stage === "source"
      ? {
          visualRelaySourcePreset: presetId,
          ...(preset ? { visualRelaySourcePrefix: preset.prefix } : {}),
        }
      : {
          visualRelayTargetPreset: presetId,
          ...(preset ? { visualRelayTargetPrefix: preset.prefix } : {}),
        };
    dispatchForm({ type: "patch-fields", values: updates });
    setSubmitError(null);
  };

  const customizeVisualRelayPrefix = (
    stage: "source" | "target",
    prefix: string,
  ) => {
    const updates: Partial<GenerationFormValues> = stage === "source"
      ? {
          visualRelaySourcePreset: matchingVisualRelayPreset(
            prefix,
            visualRelayPresets?.source,
          ),
          visualRelaySourcePrefix: prefix,
        }
      : {
          visualRelayTargetPreset: matchingVisualRelayPreset(
            prefix,
            visualRelayPresets?.target,
          ),
          visualRelayTargetPrefix: prefix,
        };
    dispatchForm({ type: "patch-fields", values: updates });
    setSubmitError(null);
  };

  const refineDefaultsPatch = (
    modelName: string,
    width: string,
    height: string,
  ): Partial<GenerationFormValues> => {
    const rd = options?.model_backends?.[modelName]?.refine_defaults;
    if (!rd) return {};
    const longestSide = Math.max(Number(width) || 0, Number(height) || 0);
    const upscaleBy = longestSide >= rd.large_canvas_threshold
      ? rd.large_canvas_upscale_by
      : rd.upscale_by;
    return {
      tiledRedrawSteps: String(rd.steps),
      tiledRedrawDenoise: String(rd.denoise),
      tiledRedrawSampler: rd.sampler,
      tiledRedrawScheduler: rd.scheduler,
      tiledRedrawUpscaleBy: String(upscaleBy),
      colorMatchEnabled: rd.color_match,
    };
  };

  const selectEnhancementPreset = (presetId: string) => {
    const preset = options?.enhancement?.presets.find(
      (entry) => entry.id === presetId,
    );
    if (!preset) return;
    const isNativeKrea = !selectedBackend || selectedBackend.family === "krea2";
    const targetSizes = isNativeKrea
      ? (preset.sizes ?? standardSizes)
      : (selectedBackend?.sizes ?? standardSizes);
    let next = remapFraming(
      {
        ...values,
        ...generationFormFromEnhancement(preset.settings),
        ...dlss5FormValues(values),
      },
      sizes,
      targetSizes,
    );
    if (next.tiledRedrawEnabled) {
      const nativeRedraw = !selectedBackend || selectedBackend.capabilities.includes("finish.tiled-redraw");
      const refinementModels = options?.enhancement?.refinement_models ?? [];
      if (!nativeRedraw && !next.tiledRedrawModel && refinementModels.length > 0) {
        const picked = refinementModels[0];
        next = {
          ...next,
          tiledRedrawModel: picked,
          ...refineDefaultsPatch(picked, next.width, next.height),
        };
      } else if (nativeRedraw && !next.tiledRedrawModel && selectedBackend?.refine_defaults) {
        next = {
          ...next,
          ...refineDefaultsPatch(next.model, next.width, next.height),
        };
      }
    }
    dispatchForm({ type: "replace-values", values: next });
    setSubmitError(null);
  };

  const setColorMatchEnabled = (enabled: boolean) => {
    setEnhancementFields({ colorMatchEnabled: enabled });
  };

  const setEnhancementFields = (updates: Partial<GenerationFormValues>) => {
    const next = { ...values, ...updates };
    dispatchForm({ type: "patch-fields", values: {
      ...updates,
      ...enhancementTypeFields(options?.enhancement?.presets ?? [], next),
    } });
    setSubmitError(null);
  };

  const setEnhancementField = <K extends keyof GenerationFormValues,>(field: K, value: GenerationFormValues[K]) => {
    setEnhancementFields({ [field]: value });
  };

  const setPipelineStage = (stage: "modelUpscaleEnabled" | "tiledRedrawEnabled" | "seedvr2Enabled" | "blendEnabled" | "colorMatchEnabled", enabled: boolean) => {
    if (stage === "colorMatchEnabled") {
      setColorMatchEnabled(enabled);
      return;
    }
    const updates: Partial<GenerationFormValues> = { [stage]: enabled };
    if (stage === "modelUpscaleEnabled" && enabled) {
      Object.assign(updates, { tiledRedrawEnabled: false, colorMatchEnabled: false, seedvr2Enabled: false, blendEnabled: false });
    } else if (enabled && ["tiledRedrawEnabled", "seedvr2Enabled", "blendEnabled"].includes(stage)) {
      updates.modelUpscaleEnabled = false;
    }
    if (stage === "tiledRedrawEnabled" && enabled && !values.tiledRedrawModel) {
      const nativeRedraw = !selectedBackend || selectedBackend.capabilities.includes("finish.tiled-redraw");
      const refinementModels = options?.enhancement?.refinement_models ?? [];
      if (!nativeRedraw && refinementModels.length > 0) {
        const picked = refinementModels[0];
        Object.assign(updates, {
          tiledRedrawModel: picked,
          ...refineDefaultsPatch(picked, values.width, values.height),
        });
      } else if (nativeRedraw && selectedBackend?.refine_defaults) {
        Object.assign(updates, refineDefaultsPatch(values.model, values.width, values.height));
      }
    }
    if (stage === "tiledRedrawEnabled" && !enabled) updates.colorMatchEnabled = false;
    if (stage === "seedvr2Enabled" && !enabled) updates.blendEnabled = false;
    if (stage === "blendEnabled" && enabled) updates.seedvr2Enabled = true;
    setEnhancementFields(updates);
  };

  const prefillNegativePrompt = useCallback(() => {
    if (
      defaults &&
      !values.negativePrompt &&
      overrides.negativePrompt === undefined
    ) {
      setField("negativePrompt", c(NEGATIVE_PROMPT_SUGGESTION));
    }
  }, [defaults, overrides.negativePrompt, values.negativePrompt, setField, c]);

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

  const describeFile = async (file: File) => {
    const validationError = localizedImageError(descriptionImageError(file), t);
    if (validationError) {
      descriptionRequestRef.current += 1;
      descriptionAbortRef.current?.abort();
      setDescriptionDialog({
        open: true,
        file: null,
        description: "",
        loading: false,
        error: validationError,
      });
      return;
    }

    const request = descriptionRequestRef.current + 1;
    descriptionRequestRef.current = request;
    descriptionAbortRef.current?.abort();
    const controller = new AbortController();
    descriptionAbortRef.current = controller;
    setDescriptionDialog({
      open: true,
      file,
      description: "",
      loading: true,
      error: null,
    });
    try {
      const response = await api.describeImage(file, controller.signal);
      if (descriptionRequestRef.current !== request || controller.signal.aborted) {
        return;
      }
      setDescriptionDialog((current) => ({
        ...current,
        description: response.description,
        loading: false,
      }));
    } catch (error) {
      if (descriptionRequestRef.current !== request || controller.signal.aborted) {
        return;
      }
      setDescriptionDialog((current) => ({
        ...current,
        loading: false,
        error: errorMessage(error),
      }));
    }
  };

  const handlePromptPaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const file = clipboardImage(event.clipboardData);
    if (!file) {
      return;
    }
    event.preventDefault();
    if (descriptionDialog.loading) {
      setDescriptionDialog((current) => ({ ...current, open: true }));
      return;
    }
    void describeFile(file);
  };

  const handleNegativePromptPaste = (
    event: ClipboardEvent<HTMLInputElement>,
  ) => {
    const text = event.clipboardData.getData("text/plain");
    if (!/[\r\n]/.test(text)) return;
    event.preventDefault();
    const input = event.currentTarget;
    input.setRangeText(
      text.replace(/[\r\n]+/g, ", "),
      input.selectionStart ?? input.value.length,
      input.selectionEnd ?? input.value.length,
      "end",
    );
    setField("negativePrompt", input.value);
  };

  const useImageDescription = () => {
    const description = descriptionDialog.description.trim();
    if (!description) {
      return;
    }
    setField("prompt", description);
    descriptionRequestRef.current += 1;
    descriptionAbortRef.current?.abort();
    setDescriptionDialog({
      open: false,
      file: null,
      description: "",
      loading: false,
      error: null,
    });
    window.requestAnimationFrame(() => {
      formRef.current?.querySelector<HTMLTextAreaElement>("#prompt")?.focus();
    });
  };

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
    controlItems,
    imageControlItems,
    styleItems,
    characterPaths,
    imageControlPaths,
    humanControlPaths,
    controlPaths,
    stylePaths,
    controlGroups,
    imageControlGroups,
  } = loraCatalog;
  const selectedCharacter =
    stack.find((entry) => characterPaths.has(entry.name)) ?? null;
  const styleStack = stack.filter(
    (entry) =>
      stylePaths.has(entry.name) ||
      (!characterPaths.has(entry.name) && !controlPaths.has(entry.name)),
  );
  const activeStyleItems = styleReferenceEnabled
    ? styleItems.filter((item) =>
      styleReferenceCompatiblePaths.has(item.path)
    )
    : styleItems;
  const activeControlGroups = styleReferenceEnabled
    ? controlGroups
      .map((group) => ({
        ...group,
        items: group.items.filter((item) =>
          styleReferenceCompatiblePaths.has(item.path)
        ),
      }))
      .filter((group) => group.items.length > 0)
    : controlGroups;
  const activeImageControlGroups = styleReferenceEnabled
    ? imageControlGroups
      .map((group) => ({
        ...group,
        items: group.items.filter((item) =>
          styleReferenceCompatiblePaths.has(item.path)
        ),
      }))
      .filter((group) => group.items.length > 0)
    : imageControlGroups;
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

  const setSemanticStrength = (item: LoraCollectionItem, strength: number) => {
    setLoras((current) =>
      setSemanticStrengthInStack(current, item, strength, {
        characterPaths,
        humanControlPaths,
        imageControlPaths,
      }),
    );
  };

  const selectedRecipe =
    recipes.find((recipe) => recipe.id === selectedRecipeId) ?? null;
  const recipeDisplayName = (recipe: Recipe) =>
    recipe.id === originalRecipeId ? c("Original") : recipe.name;
  const formForRecipe = (
    recipe: Recipe,
    baseDefaults: GenerationDefaults | null = defaults,
  ) => ({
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
    window.requestAnimationFrame(() => {
      const invalid = formRef.current?.querySelector<HTMLElement>(
        '.composer__rail [aria-invalid="true"]',
      );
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

  const studioWorkflows = options?.workflows ?? [];
  const activeWorkflowId =
    values.editMode === "remove_background"
      ? "remove-background"
      : values.editMode
        ? "image-edit"
        : visualGuidanceSource !== "off" || styleReferenceEnabled
          ? "visual-guidance"
          : "text-to-image";
  const activeWorkflow = studioWorkflows.find((wf) => wf.id === activeWorkflowId) ?? null;

  const selectStudioWorkflow = (workflowId: string) => {
    if (workflowId === activeWorkflowId) return;
    const target = studioWorkflows.find((wf) => wf.id === workflowId);
    const matchingRecipes = recipes.filter(
      (recipe) => (recipe.workflow ?? "text-to-image") === workflowId,
    );
    const preferredRecipe =
      matchingRecipes.find((recipe) => recipe.id === defaultRecipeId) ??
      matchingRecipes[0] ??
      null;

    if (preferredRecipe) {
      applyRecipe(preferredRecipe.id, false);
      if (workflowId === "visual-guidance") {
        setOpenSettings((current) => new Set(current).add("guidance"));
      }
      return;
    }

    // No saved recipe exists for this workflow yet: detach from the previous
    // workflow's recipe so switching workflows never marks e.g. KREA2 as Modified.
    setSelectedRecipeId("");
    setRecipeMenuOpen(false);
    setConfirmingRecipeAction(null);
    setPendingRecipeId(null);

    const currentModel = latestValuesRef.current.model;
    const needsModelSwitch = Boolean(
      target && target.models.length > 0 && !target.models.includes(currentModel),
    );
    if (needsModelSwitch && target) {
      setField("model", target.models[0]);
    }
    if (workflowId === "text-to-image") {
      setStyleReferenceEnabled(false);
      setVisualGuidanceSource("off");
      setStructureReference(null);
      dispatchForm({
        type: "patch-fields",
        values: { editMode: "", visualRelayMode: "off" },
      });
    } else if (workflowId === "image-edit" || workflowId === "remove-background") {
      setStyleReferenceEnabled(false);
      setVisualGuidanceSource("off");
      setStructureReference(null);
      const editMode = workflowId === "remove-background" ? "remove_background" : "instruction";
      dispatchForm({
        type: "patch-fields",
        values: {
          editMode,
          visualRelayMode: "off",
          editUseSourceSize: true,
          editResolution: "1024",
          outputFormat: "png",
          // Clean starter defaults for edit/cutout: do not inherit heavy 4K upscaling from T2I recipes.
          enhancementPreset: "base-only",
          enhancementRevision: "1",
          tiledRedrawEnabled: false,
          colorMatchEnabled: false,
          seedvr2Enabled: false,
          blendEnabled: false,
          modelUpscaleEnabled: false,
          negativePrompt: "",
        },
      });
    } else if (workflowId === "visual-guidance") {
      const clearConflictingRedraw = latestValuesRef.current.tiledRedrawEnabled;
      dispatchForm({
        type: "patch-fields",
        values: {
          editMode: "",
          ...(clearConflictingRedraw
            ? {
                tiledRedrawEnabled: false,
                colorMatchEnabled: false,
                ...enhancementTypeFields(options?.enhancement?.presets ?? [], {
                  ...latestValuesRef.current,
                  tiledRedrawEnabled: false,
                  colorMatchEnabled: false,
                }),
              }
            : {}),
        },
      });
      if (styleReferenceAvailable) {
        setStyleReferenceEnabled(true);
        setVisualGuidanceSource("off");
      } else if (structureControlSourceAvailable) {
        setStyleReferenceEnabled(false);
        setVisualGuidanceSource("reference");
      } else if (generatedVisualRelayModes.length > 0) {
        setStyleReferenceEnabled(false);
        setVisualGuidanceSource("generated");
        dispatchForm({
          type: "patch-fields",
          values: { visualRelayMode: generatedVisualRelayModes[0].id },
        });
      }
    }
    setSubmitError(null);
  };

  const guidanceCanvasMode: GuidanceCanvasMode = styleReferenceEnabled
    ? "style"
    : visualGuidanceSource === "reference"
      ? "depth"
      : "relay";

  const selectGuidanceCanvasMode = (nextMode: GuidanceCanvasMode) => {
    if (nextMode === "style") {
      setVisualGuidanceSource("off");
      setStructureReference(null);
      dispatchForm({ type: "patch-fields", values: { visualRelayMode: "off" } });
      setStyleReferenceMode(true);
    } else if (nextMode === "depth") {
      setStyleReferenceEnabled(false);
      if (!structureControlSourceAvailable) {
        const compatibleModel = structureControlCapability?.compatible_models?.[0];
        if (compatibleModel) {
          setField("model", compatibleModel);
        }
      }
      setVisualGuidanceSource("reference");
      dispatchForm({ type: "patch-fields", values: { visualRelayMode: "off" } });
    } else {
      setStyleReferenceEnabled(false);
      setStructureReference(null);
      const activeRelayModes = visualRelayModes.filter(isActiveVisualRelayMode);
      if (generatedVisualRelayModes.length === 0) {
        const compatibleModel = activeRelayModes.find((m) => m.compatible_models?.length)?.compatible_models?.[0];
        if (compatibleModel) {
          setField("model", compatibleModel);
        }
      }
      setVisualGuidanceSource("generated");
      const modeId = generatedVisualRelayModes[0]?.id ?? activeRelayModes[0]?.id ?? "fast";
      dispatchForm({ type: "patch-fields", values: { visualRelayMode: modeId } });
    }
    setSubmitError(null);
  };

  const uploadStyleFile = async (file: File) => {
    const fakeEvent = {
      currentTarget: { files: [file], value: "" },
    } as unknown as ChangeEvent<HTMLInputElement>;
    await uploadStyleReference(fakeEvent);
  };

  const uploadDepthFile = async (file: File) => {
    const fakeEvent = {
      currentTarget: { files: [file], value: "" },
    } as unknown as ChangeEvent<HTMLInputElement>;
    await uploadStructureReference(fakeEvent);
  };

  const recipeDraft = (
    name: string,
    description: string,
  ): RecipeDraft | null => {
    if (!settingsValidation.settings) {
      leaveRecipeDialogsForInvalidSettings();
      return null;
    }
    return {
      name,
      description,
      workflow: activeWorkflowId,
      ...settingsValidation.settings,
    };
  };

  const restoreRecipeSelectorFocus = () => {
    window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLButtonElement>("#generation-recipe")
        ?.focus({ preventScroll: true });
    });
  };

  const restoreRecipeMenuFocus = () => {
    window.requestAnimationFrame(() => {
      recipeMenuButtonRef.current?.focus({ preventScroll: true });
    });
  };

  const applyRecipe = (recipeId: string, restoreFocus = false) => {
    const recipe = recipes.find((item) => item.id === recipeId);
    if (!recipe) return;
    const defaultDecodeVae = defaults
      ? formFromDefaults(INITIAL_GENERATION_FORM, defaults).decodeVae
      : undefined;
    recipeSelectionEstablishedRef.current = true;
    setSelectedRecipeId(recipeId);
    setConfirmingRecipeAction(null);
    setPendingRecipeId(null);
    setSwitchCopyEditorOpen(false);
    setRecipeMenuOpen(false);
    setRecipeError(null);
    const recipeValues = {
      ...formFromRecipe(
        latestValuesRef.current,
        recipe,
        visualRelayPresets,
        defaultDecodeVae,
        options?.model_backends?.[recipe.params.model],
      ),
      ...(recipe.id === originalRecipeId &&
      restoredSeedRef.current !== null
        ? { seed: restoredSeedRef.current }
        : {}),
    };
    if (
      recipeValues.performanceMode !== "standard" ||
      recipeValues.variationMode !== "stable"
    ) {
      setVisualGuidanceSource("off");
      setStructureReference(null);
    } else if (recipeValues.visualRelayMode !== "off") {
      lastVisualRelayModeRef.current = recipeValues.visualRelayMode;
      lastVisualGuidanceSourceRef.current = "generated";
      setVisualGuidanceSource("generated");
      setStructureReference(null);
    } else if (!structureReference) {
      setVisualGuidanceSource("off");
    }
    if (recipe.workflow === "image-edit") {
      setStyleReferenceEnabled(false);
      recipeValues.editMode = "instruction";
    } else if (recipe.workflow === "remove-background") {
      setStyleReferenceEnabled(false);
      recipeValues.editMode = "remove_background";
      recipeValues.outputFormat = "png";
    } else if (recipe.workflow === "text-to-image") {
      setStyleReferenceEnabled(false);
      setVisualGuidanceSource("off");
      setStructureReference(null);
      recipeValues.editMode = "";
    }
    dispatchForm({ type: "apply-recipe", values: recipeValues });
    setTouched(new Set());
    setAttempted(false);
    setSubmitError(null);
    if (restoreFocus) {
      restoreRecipeSelectorFocus();
    }
  };

  const requestRecipeSelection = (recipeId: string) => {
    if (
      recipeBusy ||
      !recipeDataReady ||
      recipeId === selectedRecipeId
    ) {
      return;
    }
    if (hasUnsavedRecipeChanges) {
      setPendingRecipeId(recipeId);
      setConfirmingRecipeAction("switch");
      setRecipeError(null);
      return;
    }
    applyRecipe(recipeId);
  };

  const openRecipeEditor = (
    continuePendingSwitch = false,
    returnTarget: "save" | "more" = "save",
  ) => {
    if (!settingsValidation.settings) {
      if (continuePendingSwitch) {
        leaveRecipeDialogsForInvalidSettings();
      } else {
        revealSettingsErrors();
      }
      return;
    }
    setRecipeError(null);
    setRecipeMenuOpen(false);
    setRecipeName(
      selectedRecipe
        ? c("{name} copy", {
            name: recipeDisplayName(selectedRecipe).slice(0, 75),
          })
        : "",
    );
    setRecipeDescription(selectedRecipe?.description ?? "");
    if (continuePendingSwitch) {
      setSwitchCopyEditorOpen(true);
    } else {
      recipeEditorReturnTargetRef.current = returnTarget;
      setRecipeEditorOpen(true);
      setConfirmingRecipeAction(null);
      setPendingRecipeId(null);
    }
  };

  const createRecipe = async (name: string, description: string) => {
    if (!recipeDataReady) {
      return;
    }
    const draft = recipeDraft(name, description);
    if (!draft) {
      return;
    }
    const submittedValues = canonicalRecipeFingerprint(values);
    setRecipeBusy(true);
    setRecipeError(null);
    try {
      const switchTargetId = pendingRecipeId;
      const response = await api.createRecipe(draft);
      setRecipes((current) =>
        [...current, response.recipe].sort((left, right) =>
          left.name.localeCompare(right.name),
        ),
      );
      setSwitchCopyEditorOpen(false);
      if (switchTargetId) {
        if (
          canonicalRecipeFingerprint(latestValuesRef.current) ===
          submittedValues
        ) {
          applyRecipe(switchTargetId, true);
        } else {
          recipeSelectionEstablishedRef.current = true;
          setSelectedRecipeId(response.recipe.id);
          setConfirmingRecipeAction("switch");
          restoreRecipeSelectorFocus();
        }
        restoreRecipeFocusRef.current = false;
      } else {
        if (
          canonicalRecipeFingerprint(latestValuesRef.current) ===
          submittedValues
        ) {
          dispatchForm({
            type: "replace-values",
            values: {
              ...formForRecipe(response.recipe),
              prompt: latestValuesRef.current.prompt,
              editMode: latestValuesRef.current.editMode,
              editSource: latestValuesRef.current.editSource,
              editReferences: latestValuesRef.current.editReferences,
              editMask: latestValuesRef.current.editMask,
              editStrength: latestValuesRef.current.editStrength,
              editResolution: latestValuesRef.current.editResolution,
              editUseSourceSize: latestValuesRef.current.editUseSourceSize,
            },
          });
        } else {
          dispatchForm({ type: "sync-overrides" });
        }
        recipeSelectionEstablishedRef.current = true;
        setSelectedRecipeId(response.recipe.id);
        recipeEditorReturnTargetRef.current = "more";
        restoreRecipeFocusRef.current = true;
      }
      setRecipeEditorOpen(false);
      setRecipeName("");
      setRecipeDescription("");
      onNotify({
        tone: "success",
        title: c("Recipe saved"),
      });
    } catch (error) {
      setRecipeError(errorMessage(error));
    } finally {
      setRecipeBusy(false);
    }
  };

  const saveRecipeOnEnter = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Enter" || event.nativeEvent.isComposing) {
      return;
    }
    event.preventDefault();
    if (recipeBusy || !recipeName.trim()) {
      return;
    }
    void createRecipe(recipeName.trim(), recipeDescription.trim());
  };

  const closeRecipeEditor = () => {
    const restoreSelectorFocus = pendingRecipeId !== null;
    restoreRecipeFocusRef.current = !restoreSelectorFocus;
    setRecipeEditorOpen(false);
    setRecipeError(null);
    setPendingRecipeId(null);
    setConfirmingRecipeAction(null);
    if (restoreSelectorFocus) {
      restoreRecipeSelectorFocus();
    }
  };

  const updateRecipe = async (reconcile = true): Promise<boolean> => {
    if (
      !recipeDataReady ||
      !selectedRecipe ||
      selectedRecipe.id === originalRecipeId
    ) {
      return false;
    }
    const draft = recipeDraft(
      selectedRecipe.name,
      selectedRecipe.description,
    );
    if (!draft) {
      return false;
    }
    const submittedValues = canonicalRecipeFingerprint(values);
    setRecipeBusy(true);
    try {
      const response = await api.updateRecipe(selectedRecipe.id, draft);
      const nextDefaults =
        response.recipe.id === defaultRecipeId && defaults
          ? {
              ...defaults,
              params: response.recipe.params,
              enhancement: response.recipe.enhancement,
              output: {
                ...defaults.output,
                subdir: response.recipe.output.subdir,
                format:
                  response.recipe.output.format ?? defaults.output.format,
              },
            }
          : defaults;
      setRecipes((current) =>
        current.map((item) =>
          item.id === response.recipe.id ? response.recipe : item,
        ),
      );
      if (response.recipe.id === defaultRecipeId) {
        setDefaults((current) =>
          current
            ? {
                ...current,
                params: response.recipe.params,
                enhancement: response.recipe.enhancement,
                output: {
                  ...current.output,
                  subdir: response.recipe.output.subdir,
                  format:
                    response.recipe.output.format ?? current.output.format,
                },
              }
            : current,
        );
      }
      if (
        reconcile &&
        canonicalRecipeFingerprint(latestValuesRef.current) === submittedValues
      ) {
        dispatchForm({
          type: "replace-values",
          values: {
            ...formForRecipe(response.recipe, nextDefaults),
            prompt: latestValuesRef.current.prompt,
            editMode: latestValuesRef.current.editMode,
            editSource: latestValuesRef.current.editSource,
            editReferences: latestValuesRef.current.editReferences,
            editMask: latestValuesRef.current.editMask,
            editStrength: latestValuesRef.current.editStrength,
            editResolution: latestValuesRef.current.editResolution,
            editUseSourceSize: latestValuesRef.current.editUseSourceSize,
          },
        });
      }
      onNotify({
        tone: "success",
        title: c("Recipe updated"),
      });
      return true;
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not update recipe"),
        description: errorMessage(error),
      });
      return false;
    } finally {
      setRecipeBusy(false);
    }
  };

  const saveAndSwitchRecipe = async () => {
    const targetId = pendingRecipeId;
    const submittedValues = canonicalRecipeFingerprint(values);
    if (!targetId || !(await updateRecipe(false))) {
      return;
    }
    if (
      canonicalRecipeFingerprint(latestValuesRef.current) !== submittedValues
    ) {
      return;
    }
    applyRecipe(targetId, true);
  };

  const discardAndSwitchRecipe = () => {
    if (!pendingRecipeId) {
      return;
    }
    applyRecipe(pendingRecipeId, true);
  };

  const cancelRecipeSwitch = () => {
    setPendingRecipeId(null);
    setConfirmingRecipeAction(null);
    setSwitchCopyEditorOpen(false);
    setRecipeError(null);
  };

  const closeRecipeManagementDialog = () => {
    if (recipeBusy) {
      return;
    }
    setConfirmingRecipeAction(null);
    restoreRecipeMenuFocus();
  };

  const returnToRecipeSwitch = () => {
    setSwitchCopyEditorOpen(false);
    setRecipeError(null);
    window.requestAnimationFrame(() => {
      recipeSwitchCancelRef.current?.focus({ preventScroll: true });
    });
  };

  const deleteRecipe = async () => {
    if (
      !recipeDataReady ||
      !selectedRecipe ||
      selectedRecipe.id === originalRecipeId ||
      selectedRecipe.id === defaultRecipeId
    ) {
      return;
    }
    setRecipeBusy(true);
    try {
      const deletedRecipe = selectedRecipe;
      const nextRecipes = recipes.filter(
        (item) => item.id !== deletedRecipe.id,
      );
      await api.deleteRecipe(selectedRecipe.id);
      const currentSnapshot = canonicalRecipeFingerprint(
        latestValuesRef.current,
      );
      const matchingRecipe =
        nextRecipes.find(
          (recipe) =>
            recipe.id === defaultRecipeId &&
            canonicalRecipeFingerprint(formForRecipe(recipe)) ===
              currentSnapshot,
        ) ??
        nextRecipes.find(
          (recipe) =>
            canonicalRecipeFingerprint(formForRecipe(recipe)) ===
              currentSnapshot,
        ) ??
        null;
      setRecipes(nextRecipes);
      recipeSelectionEstablishedRef.current = true;
      setSelectedRecipeId(matchingRecipe?.id ?? "");
      setConfirmingRecipeAction(null);
      setRecipeMenuOpen(false);
      restoreRecipeSelectorFocus();
      onNotify({
        tone: "success",
        title: c("Recipe deleted"),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not delete recipe"),
        description: errorMessage(error),
      });
    } finally {
      setRecipeBusy(false);
    }
  };

  const setAsDefault = async () => {
    if (!recipeDataReady || !selectedRecipe || recipeDirty) {
      return;
    }
    setRecipeBusy(true);
    try {
      const response = await api.setDefaultRecipe(selectedRecipe.id);
      setDefaults(response);
      setOptions(response.options);
      setDefaultRecipeId(response.default_recipe_id);
      setOriginalRecipeId(response.original_recipe_id);
      setSelectedRecipeId(response.default_recipe_id);
      setConfirmingRecipeAction(null);
      restoreRecipeMenuFocus();
      onNotify({
        tone: "success",
        title: c("Default recipe changed"),
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: c("Could not change default recipe"),
        description: errorMessage(error),
      });
    } finally {
      setRecipeBusy(false);
    }
  };

  const maxEditRefs = selectedBackend?.max_references?.edit ?? 1;
  const multiEditRefsEnabled = maxEditRefs > 1 && values.editMode !== "remove_background";
  const allEditRefs = [
    ...(values.editSource ? [values.editSource] : []),
    ...(multiEditRefsEnabled ? (values.editReferences ?? []) : []),
  ];

  const handleEditModeChange = (mode: string) => {
    const nextPatch: Partial<GenerationFormValues> = { editMode: mode };
    if (mode === "remove_background" && selectedBackend?.output_alpha) {
      nextPatch.outputFormat = "png";
    }
    if (mode && (maxEditRefs > 1 || selectedBackend?.output_alpha)) {
      if (values.editUseSourceSize === undefined) {
        nextPatch.editUseSourceSize = true;
      }
      if (!values.editResolution) {
        nextPatch.editResolution = "1024";
      }
    }
    dispatchForm({ type: "patch-fields", values: nextPatch });
    setSubmitError(null);
  };

  const insertEditTag = (tag: string) => {
    const current = latestValuesRef.current.prompt;
    const trimmed = current.trimEnd();
    const next = trimmed ? `${trimmed} ${tag} ` : `${tag} `;
    setField("prompt", next);
  };

  const removeEditRef = (index: number) => {
    const current = [
      ...(latestValuesRef.current.editSource ? [latestValuesRef.current.editSource] : []),
      ...(latestValuesRef.current.editReferences ?? []),
    ];
    current.splice(index, 1);
    dispatchForm({
      type: "patch-fields",
      values: {
        editSource: current[0] ?? "",
        editReferences: current.slice(1),
      },
    });
  };

  const uploadEdit = async (
    files: FileList | File | null | undefined,
    kind: "source" | "mask",
  ) => {
    const list = !files
      ? []
      : files instanceof File
        ? [files]
        : Array.from(files);
    if (list.length === 0) return;
    const seq = editUploadSeqRef.current[kind] + 1;
    editUploadSeqRef.current[kind] = seq;
    setEditUploadBusy((current) => ({ ...current, [kind]: true }));
    try {
      if (kind === "mask" || !multiEditRefsEnabled) {
        const response = await api.uploadEditReference(list[0], kind);
        if (editUploadSeqRef.current[kind] !== seq) return;
        setField(kind === "source" ? "editSource" : "editMask", response.reference.id);
      } else {
        const existing = [
          ...(latestValuesRef.current.editSource ? [latestValuesRef.current.editSource] : []),
          ...(latestValuesRef.current.editReferences ?? []),
        ];
        const remaining = Math.max(0, maxEditRefs - existing.length);
        const batch = list.slice(0, remaining);
        const uploaded: string[] = [];
        for (const file of batch) {
          const response = await api.uploadEditReference(file, "source");
          if (editUploadSeqRef.current[kind] !== seq) return;
          uploaded.push(response.reference.id);
        }
        const combined = [...existing, ...uploaded];
        dispatchForm({
          type: "patch-fields",
          values: {
            editSource: combined[0] ?? "",
            editReferences: combined.slice(1),
          },
        });
      }
    } catch (error) {
      if (editUploadSeqRef.current[kind] !== seq) return;
      setSubmitError(errorMessage(error));
    } finally {
      if (editUploadSeqRef.current[kind] === seq) {
        setEditUploadBusy((current) => ({ ...current, [kind]: false }));
      }
    }
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (structureUploadBusy || styleReferenceUploadBusy || anyEditUploadBusy) {
      return;
    }
    if (styleReferenceEnabled && styleReferences.length === 0) {
      setStyleReferenceUploadError(
        c("Add one or two Style Reference images."),
      );
      setOpenSettings((current) => new Set(current).add("style"));
      window.requestAnimationFrame(() => {
        formRef.current
          ?.querySelector<HTMLInputElement>("#style-reference-add")
          ?.focus();
      });
      return;
    }
    if (
      visualGuidanceSource === "reference" &&
      !structureReference
    ) {
      setStructureUploadError(
        c("Upload a reference image before generating."),
      );
      setOpenSettings((current) => new Set(current).add("upscale"));
      window.requestAnimationFrame(() => {
        formRef.current
          ?.querySelector<HTMLInputElement>("#structure-reference")
          ?.focus();
      });
      return;
    }
    setAttempted(true);
    setSubmitError(null);
    const nextPlan = planPromptQueue(values, queueEachLine, locale, {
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
    });
    if (nextPlan.payloads.length === 0) {
      revealInvalidSettings(nextPlan.validation.errors);
      window.requestAnimationFrame(() => {
        const invalid = formRef.current?.querySelector<HTMLElement>(
          '[aria-invalid="true"]',
        );
        invalid?.focus();
      });
      return;
    }
    setSubmitting(true);
    if (!queueEachLine) {
      let queuedCount = 0;
      try {
        const basePayload = nextPlan.payloads[0];
        const count = repeatCount;
        let lastJob: Job | null = null;
        for (let index = 0; index < count; index += 1) {
          const itemPayload = count > 1 && basePayload.params
            ? { ...basePayload, params: { ...basePayload.params, seed: "random" as const } }
            : basePayload;
          const response = await api.submitJob(
            draftOnly ? { ...itemPayload, draft: true, enhancement: undefined } : itemPayload,
          );
          queuedCount += 1;
          lastJob = response.job;
          onAccepted(response.job);
        }
        onNotify({
          key: count === 1 && lastJob ? `job:${lastJob.id}` : undefined,
          tone: "success",
          title:
            queuedCount === 1
              ? c("Queued for generation")
              : c("Queued {count} renders", { count: queuedCount.toLocaleString(locale) }),
        });
      } catch (error) {
        const message = errorMessage(error);
        const detail =
          queuedCount > 0
            ? `${c("Queued {count} renders", { count: queuedCount.toLocaleString(locale) })} · ${message}`
            : message;
        setSubmitError(detail);
        onNotify({
          tone: "error",
          title: c("Could not queue that prompt"),
          description: detail,
        });
      } finally {
        setSubmitting(false);
      }
      return;
    }

    const failures: Array<{ line: number; error: unknown }> = [];
    let queued = 0;
    for (const [index, payload] of nextPlan.payloads.entries()) {
      try {
        const response = await api.submitJob(draftOnly ? {...payload, draft:true, enhancement:undefined} : payload);
        queued += 1;
        onAccepted(response.job);
      } catch (error) {
        failures.push({
          line: nextPlan.sourceLines[index] ?? index + 1,
          error,
        });
      }
    }
    if (failures.length === 0) {
      onNotify({
        tone: "success",
        title: c(
          queued === 1
            ? "Queued {count} prompt"
            : "Queued {count} prompts",
          { count: queued.toLocaleString(locale) },
        ),
      });
    } else {
      const firstError = errorMessage(failures[0].error);
      const failedLines = failures
        .map(({ line }) => line.toLocaleString(locale))
        .join(", ");
      const lineDetail = c(
        failures.length === 1
          ? "Failed line {lines}: {error}"
          : "Failed lines {lines}: {error}",
        { lines: failedLines, error: firstError },
      );
      const failureDetail = c(
        failures.length === 1
          ? "{count} prompt could not be queued. {error}"
          : "{count} prompts could not be queued. {error}",
        {
          count: failures.length.toLocaleString(locale),
          error: lineDetail,
        },
      );
      const title = queued > 0
        ? c("Queued {queued} of {total} prompts", {
            queued: queued.toLocaleString(locale),
            total: nextPlan.payloads.length.toLocaleString(locale),
          })
        : c("Could not queue these prompts");
      const message = queued > 0 ? `${title}. ${failureDetail}` : lineDetail;
      setSubmitError(message);
      onNotify({
        tone: "error",
        title,
        description: queued > 0 ? failureDetail : lineDetail,
      });
    }
    setSubmitting(false);
  };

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
      : clampSteps(Number(values.steps) || DEFAULT_COMPOSER_STEPS, values.model, selectedBackend, undefined, values.mossWorkflow);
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
  const activeHumanControlCount = controlItems.filter((item) =>
    stack.some((entry) => entry.name === item.path),
  ).length;
  const humanSummary =
    activeHumanControlCount === 0
      ? c("No controls")
      : c(
          activeHumanControlCount === 1
            ? "{count} control"
            : "{count} controls",
          { count: activeHumanControlCount },
        );
  const activeImageControlCount = imageControlItems.filter((item) =>
    stack.some((entry) => entry.name === item.path),
  ).length;
  const imageSummary =
    activeImageControlCount === 0
      ? c("Base image")
      : c(
          activeImageControlCount === 1
            ? "{count} control"
            : "{count} controls",
          { count: activeImageControlCount },
        );
  const styleSummary = styleReferenceEnabled
    ? c(
        styleReferences.length === 1
          ? "{count} style reference"
          : "{count} style references",
        { count: styleReferences.length },
      )
    : styleStack.length === 0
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
    if (activeWorkflowId === "remove-background" && ["guidance", "style", "character", "human", "image", "negative", "checks"].includes(group)) return false;
    if (group === "guidance" && (values.tiledRedrawEnabled || styleReferenceEnabled || (!structureControlSourceAvailable && generatedVisualRelayModes.length === 0))) return false;
    if (!cfgAvailable && group === "negative") return false;
    if (group === "negative" && activeWorkflowId === "image-edit" && (Number(values.cfg) || 1) <= 1 && !values.negativePrompt.trim()) return false;
    if (!loraControlsAvailable && ["style", "character", "human", "image"].includes(group)) return false;
    if (!anatomyReviewAvailable && group === "checks") return false;
    if (group === "character") return characterItems.length > 0;
    if (group === "human") return activeControlGroups.length > 0;
    if (group === "image") return activeImageControlGroups.length > 0;
    return true;
  });
  const allVisibleSettingsOpen = visibleSettingsGroups.every((group) =>
    openSettings.has(group),
  );
  const finalSize = expectedOutputSize(values);
  const selectedStructureMode = structureControlModes.find(
    (mode) => mode.id === values.structureControlMode,
  );
  const selectedRelayMode = visualRelayModes.find(
    (mode) => mode.id === values.visualRelayMode,
  );
  const visualGuidanceSummary =
    visualGuidanceSource === "reference"
      ? structureReference
        ? c("{mode} · Depth · {width} × {height}", {
            mode: selectedStructureMode?.label ?? c("Fast"),
            width: structureReference.width ?? c("unknown"),
            height: structureReference.height ?? c("unknown"),
          })
        : c("Reference image · choose an image")
      : visualGuidanceSource === "generated"
        ? c("Two-stage · {mode}", {
            mode: selectedRelayMode?.label ?? c("Fast"),
          })
        : c("Off · generate directly");
  const visualGuidanceSupported =
    structureControlSourceAvailable ||
    generatedVisualRelayModes.length > 0;
  const visualGuidanceEligible =
    visualGuidanceSupported &&
    !values.tiledRedrawEnabled &&
    !styleReferenceEnabled;
  const imagePipelineSummary =
    values.editMode && values.editUseSourceSize
      ? `${c("Match source")} · ${c(selectedEnhancementPreset?.label ?? "Custom")}`
      : `${selectedSize?.ratio ?? c("Custom")} · ${c(
          selectedEnhancementPreset?.label ?? "Custom",
        )}${finalSize ? ` · ${finalSize.width} × ${finalSize.height}` : ""}`;
  const structureStrength = Number(values.structureControlStrength);
  const structureStrengthLabel = Number.isFinite(structureStrength)
    ? structureStrength.toFixed(2)
    : "—";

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
              onModeChange={selectGuidanceCanvasMode}
              styleReferences={styleReferences}
              styleUploadBusy={styleReferenceUploadBusy}
              styleError={styleReferenceError}
              onAddStyleReference={(file) => void uploadStyleFile(file)}
              onRemoveStyleReference={removeStyleReference}
              onSwapStyleReferences={swapStyleReferences}
              depthReference={structureReference}
              depthUploadBusy={structureUploadBusy}
              depthError={structureError}
              depthMode={values.structureControlMode}
              depthModes={structureControlModes}
              depthStrength={values.structureControlStrength}
              onUploadDepthReference={(file) => void uploadDepthFile(file)}
              onRemoveDepthReference={removeStructureReference}
              onDepthModeChange={(mode) => setField("structureControlMode", mode)}
              onDepthStrengthChange={(value) => setField("structureControlStrength", value)}
              relayMode={values.visualRelayMode}
              relayModes={generatedVisualRelayModes}
              sourcePreset={values.visualRelaySourcePreset}
              targetPreset={values.visualRelayTargetPreset}
              sourcePresets={visualRelayPresets?.source ?? []}
              targetPresets={visualRelayPresets?.target ?? []}
              onRelayModeChange={(mode) => setField("visualRelayMode", mode)}
              onSourcePresetChange={(presetId) => selectVisualRelayPreset("source", presetId)}
              onTargetPresetChange={(presetId) => selectVisualRelayPreset("target", presetId)}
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

          <Field
            id="prompt"
            label={
              values.editMode === "remove_background"
                ? c("Optional instruction")
                : c("Prompt")
            }
            error={promptError}
            className={
              values.editMode === "remove_background"
                ? "field--compact-prompt"
                : "field--grow"
            }
            action={
              triggerBuckets.length > 0 ? (
                <div
                  className="prompt-trigger-buckets"
                  aria-label={c("Automatic LoRA triggers")}
                >
                  {triggerBuckets.flatMap(({ entry, item }) => {
                    const available = item.trigger_words ?? [];
                    const active = entry.triggers.filter((trigger) =>
                      available.includes(trigger),
                    );
                    if (item.trigger_policy === "required_one") {
                      if (entry.trigger_disabled) {
                        return [
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <button
                              type="button"
                              className="prompt-trigger-restore"
                              aria-label={c("Add trigger for {label}", {
                                label: item.label,
                              })}
                              onClick={() =>
                                setLoraTriggers(entry.name, [available[0]])
                              }
                            >
                              {c("Add trigger")}
                            </button>
                          </Tooltip>,
                        ];
                      }
                      return [
                        available.length === 1 ? (
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <button
                              type="button"
                              className="prompt-trigger-tag"
                              aria-label={c("Remove trigger {trigger}", {
                                trigger: available[0],
                              })}
                              onClick={() =>
                                setLoraTriggers(entry.name, [], true)
                              }
                            >
                              {available[0]}
                              <X size={12} aria-hidden="true" />
                            </button>
                          </Tooltip>
                        ) : (
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <div className="prompt-trigger-required">
                              <div className="prompt-trigger-select">
                                <Select
                                  id={`prompt-trigger-${item.id}`}
                                  compact
                                  ariaLabel={c("Prompt concept for {label}", {
                                    label: item.label,
                                  })}
                                  value={active[0] ?? ""}
                                  placeholder={c("Required trigger")}
                                  onChange={(trigger) =>
                                    setLoraTriggers(entry.name, [trigger])
                                  }
                                  options={available.map((trigger) => ({
                                    value: trigger,
                                    label: trigger.split(",", 1)[0],
                                    hint: trigger,
                                  }))}
                                />
                              </div>
                              <button
                                type="button"
                                className="prompt-trigger-remove"
                                aria-label={c("Remove trigger for {label}", {
                                  label: item.label,
                                })}
                                onClick={() =>
                                  setLoraTriggers(entry.name, [], true)
                                }
                              >
                                <X size={12} aria-hidden="true" />
                              </button>
                            </div>
                          </Tooltip>
                        ),
                      ];
                    }
                    return available.map((trigger) => {
                      const enabled = active.includes(trigger);
                      return (
                        <Tooltip
                          label={item.label}
                          placement="top"
                          key={`${entry.name}:${trigger}`}
                        >
                          <button
                            type="button"
                            className="prompt-trigger-chip"
                            aria-pressed={enabled}
                            aria-label={c(
                              enabled
                                ? "Disable {trigger}"
                                : "Enable {trigger}",
                              { trigger },
                            )}
                            onClick={() =>
                              setLoraTriggers(
                                entry.name,
                                enabled
                                  ? entry.triggers.filter(
                                      (candidate) => candidate !== trigger,
                                    )
                                  : [...entry.triggers, trigger],
                              )
                            }
                          >
                            {enabled && <Check size={12} aria-hidden="true" />}
                            {trigger}
                          </button>
                        </Tooltip>
                      );
                    });
                  })}
                </div>
              ) : undefined
            }
          >
            <div className="prompt-input">
              <textarea
                id="prompt"
                name="prompt"
                rows={values.editMode === "remove_background" ? 2 : 6}
                value={values.prompt}
                onChange={(event) => setField("prompt", event.target.value)}
                onPaste={handlePromptPaste}
                onBlur={() => {
                  if (values.prompt.trim()) touch("prompt");
                }}
                placeholder={c(
                  values.editMode === "remove_background"
                    ? "Leave blank for default background removal, or add a custom instruction..."
                    : values.editMode === "instruction"
                      ? "Describe how to edit <image1>, <image2>, e.g. keep the subject in <image1> and change the lighting..."
                      : "A cinematic editorial portrait, soft window light, tactile fabrics, quiet confidence...",
                )}
                aria-invalid={Boolean(promptError)}
                aria-describedby={controlDescription("prompt", promptError)}
              />
              <span className="prompt-input__count" aria-hidden="true">
                {values.prompt.length.toLocaleString()}
              </span>
            </div>
            {values.editMode !== "remove_background" && (
            <div className="prompt-queue-control">
              <label htmlFor="prompt-draft-only"><input id="prompt-draft-only" type="checkbox" checked={draftOnly} disabled={submitting} onChange={(event) => setDraftOnly(event.target.checked)} /><span>{c("Draft only")}</span></label>
              <label htmlFor="prompt-queue-each-line">
                <input
                  id="prompt-queue-each-line"
                  type="checkbox"
                  checked={queueEachLine}
                  disabled={submitting}
                  aria-describedby="prompt-queue-each-line-hint"
                  onChange={(event) => {
                    const enabled = event.target.checked;
                    setLocalQueueEachLine(enabled);
                    onQueueEachLineChange?.(enabled);
                    setAttempted(false);
                    setSubmitError(null);
                  }}
                />
                <span>{c("Queue each non-empty line separately")}</span>
              </label>
              {queueEachLine && (
                <span
                  className={`prompt-queue-control__count ${
                    promptQueueOverLimit ? "is-error" : ""
                  }`.trim()}
                  role="status"
                >
                  {promptQueueOverLimit
                    ? c("Over the 2 MB limit")
                    : c(
                        promptQueue.prompts.length === 1
                          ? "{count} prompt ready"
                          : "{count} prompts ready",
                        {
                          count:
                            promptQueue.prompts.length.toLocaleString(locale),
                        },
                      )}{" · "}
                  {formatBytes(promptQueue.totalBytes)} /{" "}
                  {formatBytes(MAX_MULTILINE_PROMPT_BYTES)}
                </span>
              )}
              <span className="sr-only" id="prompt-queue-each-line-hint">
                {c(
                  "Each line uses the same generation settings. Multiline mode accepts up to 2 MB total; each non-empty line remains limited to 32,768 characters.",
                )}
              </span>
            </div>
            )}
          </Field>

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

          <footer className="composer__footer">
            <div className="composer__submit">
              <div className="composer__primary-actions">
                {activeWorkflowId !== "remove-background" && (
                <button
                  type="button"
                  className="button button--secondary button--describe"
                  aria-expanded={descriptionDialog.open}
                  aria-controls="image-description"
                  aria-busy={descriptionDialog.loading}
                  onClick={() =>
                    setDescriptionDialog((current) => ({
                      ...current,
                      open: true,
                    }))
                  }
                >
                  {descriptionDialog.loading ? (
                    <LoaderCircle className="spin" size={15} aria-hidden="true" />
                  ) : (
                    <ImagePlus size={15} aria-hidden="true" />
                  )}
                  {c("Describe image")}
                </button>
                )}
                {!queueEachLine && activeWorkflowId !== "remove-background" && (
                  <div
                    id="generation-repeat"
                    className="segmented segmented--tight generation-repeat"
                    role="group"
                    aria-label={c("Repeat count")}
                  >
                    {([1, 2, 4, 8] as const).map((count) => (
                      <button
                        key={count}
                        type="button"
                        className={`segmented__option ${repeatCount === count ? "is-active" : ""}`}
                        aria-pressed={repeatCount === count}
                        disabled={submitting}
                        onClick={() => setRepeatCount(count)}
                      >
                        ×{count}
                      </button>
                    ))}
                  </div>
                )}
                <button
                  type="submit"
                  className="button button--primary button--generate"
                  disabled={
                    submitting ||
                    structureUploadBusy ||
                    styleReferenceUploadBusy ||
                    anyEditUploadBusy ||
                    defaults === null
                  }
                  aria-busy={
                    submitting ||
                    structureUploadBusy ||
                    styleReferenceUploadBusy
                  }
                >
                  {submitting ? (
                    <LoaderCircle
                      className="spin"
                      size={15}
                      aria-hidden="true"
                    />
                  ) : (
                    <Sparkles size={15} aria-hidden="true" />
                  )}
                  {queueEachLine
                    ? promptQueueOverLimit
                      ? c("Review prompt size")
                      : c(
                          promptQueue.prompts.length === 1
                            ? "Queue {count} prompt"
                            : "Queue {count} prompts",
                          {
                            count:
                              promptQueue.prompts.length.toLocaleString(locale),
                          },
                        )
                    : activeWorkflowId === "remove-background"
                      ? c("Remove background")
                      : repeatCount > 1
                        ? c("Generate ×{count}", { count: repeatCount })
                        : draftOnly
                          ? c("Generate draft")
                          : activeWorkflowId === "image-edit"
                            ? c("Apply edit")
                            : activeWorkflowId === "visual-guidance"
                              ? c("Generate guided")
                              : c("Generate")}
                </button>
              </div>
            </div>
          </footer>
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
          {genericEditModes.length > 0 && studioWorkflows.length === 0 && (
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
                  mossTwoPass
                    ? c("Two-pass (experimental)")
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

              {visualGuidanceEligible && <SettingsSection
                id="settings-guidance"
                title={c("Visual guidance")}
                summary={visualGuidanceSummary}
                open={openSettings.has("guidance")}
                onToggle={() => toggleSettings("guidance")}
              >
                <div className="advanced-grid">
                  {visualGuidanceEligible && (
                    <section
                      className="pipeline-subsection field--wide"
                      aria-labelledby="visual-guidance-heading"
                    >
                      <header className="pipeline-subsection__heading">
                        <h3 id="visual-guidance-heading">
                          {c("Visual guidance")}
                        </h3>
                        <span>{visualGuidanceSummary}</span>
                      </header>
                      <div className="advanced-grid">
                    <Field
                      id="visual-guidance-enabled"
                      label={c("Enable visual guidance")}
                      inline
                      hint={c(
                        "Use either a generated intermediate or an uploaded image to guide composition.",
                      )}
                      className="field--wide"
                    >
                      <label
                        className="field__switch"
                        htmlFor="visual-guidance-enabled"
                      >
                        <input
                          id="visual-guidance-enabled"
                          type="checkbox"
                          checked={visualGuidanceSource !== "off"}
                          disabled={structureUploadBusy}
                          onChange={(event) =>
                            setVisualGuidanceEnabled(event.target.checked)
                          }
                          aria-describedby={controlDescription(
                            "visual-guidance-enabled",
                            undefined,
                            c(
                              "Use either a generated intermediate or an uploaded image to guide composition.",
                            ),
                          )}
                        />
                        <span>
                          {c(
                            visualGuidanceSource === "off" ? "Off" : "On",
                          )}
                        </span>
                      </label>
                    </Field>
                    {visualGuidanceSource !== "off" && (
                      <>
                        <Field
                          id="visual-guidance-source"
                          label={c("Guidance source")}
                          groupLabel
                          hint={c(
                            visualGuidanceSource === "generated"
                              ? "Generate an intermediate image, then translate it to the target medium."
                              : "Use an uploaded image directly for Depth guidance.",
                          )}
                          className="field--wide"
                        >
                          <div
                            id="visual-guidance-source"
                            className="segmented visual-guidance__source"
                            role="group"
                            aria-labelledby="visual-guidance-source-label"
                          >
                            {generatedVisualRelayModes.length > 0 && (
                              <button
                                type="button"
                                className={`segmented__option ${
                                  visualGuidanceSource === "generated"
                                    ? "is-active"
                                    : ""
                                }`}
                                aria-pressed={
                                  visualGuidanceSource === "generated"
                                }
                                disabled={structureUploadBusy}
                                onClick={() =>
                                  selectVisualGuidanceSource("generated")
                                }
                              >
                                {c("Two-stage")}
                              </button>
                            )}
                            {structureControlSourceAvailable && (
                              <button
                                type="button"
                                className={`segmented__option ${
                                  visualGuidanceSource === "reference"
                                    ? "is-active"
                                    : ""
                                }`}
                                aria-pressed={
                                  visualGuidanceSource === "reference"
                                }
                                disabled={structureUploadBusy}
                                onClick={() =>
                                  selectVisualGuidanceSource("reference")
                                }
                              >
                                {c("Reference image")}
                              </button>
                            )}
                          </div>
                        </Field>
                        {visualGuidanceSource === "generated" && (
                          <>
                            <Field
                              id="visual-relay-mode"
                              label={c("Two-stage fidelity")}
                              inline
                              error={displayedError("visualRelayMode")}
                              hint={visualRelayFieldHint}
                              className="field--wide"
                            >
                              <Select
                                id="visual-relay-mode"
                                compact
                                value={values.visualRelayMode}
                                invalid={Boolean(
                                  displayedError("visualRelayMode"),
                                )}
                                describedBy={controlDescription(
                                  "visual-relay-mode",
                                  displayedError("visualRelayMode"),
                                  visualRelayFieldHint,
                                )}
                                onChange={(value) => {
                                  const mode = value as Exclude<
                                    VisualRelayMode,
                                    "off"
                                  >;
                                  lastVisualRelayModeRef.current = mode;
                                  setField("visualRelayMode", mode);
                                }}
                                options={generatedVisualRelayModes.map(
                                  (mode) => ({
                                    value: mode.id,
                                    label: mode.label,
                                    hint: mode.description,
                                  }),
                                )}
                              />
                            </Field>
                        <Field
                          id="visual-relay-source-preset"
                          label={c("Source medium")}
                          inline
                          hint={c("Use an exact built-in source template")}
                          className="field--wide"
                        >
                          <Select
                            id="visual-relay-source-preset"
                            compact
                            value={values.visualRelaySourcePreset}
                            onChange={(value) =>
                              selectVisualRelayPreset("source", value)
                            }
                            options={[
                              ...(visualRelayPresets?.source ?? []).map(
                                (preset) => ({
                                  value: preset.id,
                                  label: c(preset.label),
                                  hint: c(preset.description),
                                }),
                              ),
                              {
                                value: "custom",
                                label: c("Custom"),
                                hint: c(
                                  "Write custom source-medium instructions",
                                ),
                              },
                            ]}
                          />
                        </Field>
                        <Field
                          id="visual-relay-source-prefix"
                          label={c("Source instructions")}
                          error={displayedError("visualRelaySourcePrefix")}
                          hint={c(
                            "The first stage generates this intermediate medium. Editing the instructions switches the preset to Custom.",
                          )}
                          className="field--wide"
                        >
                          <textarea
                            id="visual-relay-source-prefix"
                            rows={3}
                            maxLength={MAX_VISUAL_RELAY_PREFIX_LENGTH + 1}
                            value={values.visualRelaySourcePrefix}
                            onChange={(event) =>
                              customizeVisualRelayPrefix(
                                "source",
                                event.target.value,
                              )
                            }
                            onBlur={() => touch("visualRelaySourcePrefix")}
                            aria-invalid={Boolean(
                              displayedError("visualRelaySourcePrefix"),
                            )}
                            aria-describedby={controlDescription(
                              "visual-relay-source-prefix",
                              displayedError("visualRelaySourcePrefix"),
                            )}
                          />
                        </Field>
                        <Field
                          id="visual-relay-target-preset"
                          label={c("Target medium")}
                          inline
                          hint={c("Use an exact built-in target template")}
                          className="field--wide"
                        >
                          <Select
                            id="visual-relay-target-preset"
                            compact
                            value={values.visualRelayTargetPreset}
                            onChange={(value) =>
                              selectVisualRelayPreset("target", value)
                            }
                            options={[
                              ...(visualRelayPresets?.target ?? []).map(
                                (preset) => ({
                                  value: preset.id,
                                  label: c(preset.label),
                                  hint: c(preset.description),
                                }),
                              ),
                              {
                                value: "custom",
                                label: c("Custom"),
                                hint: c(
                                  "Write custom target-medium instructions",
                                ),
                              },
                            ]}
                          />
                        </Field>
                        <Field
                          id="visual-relay-target-prefix"
                          label={c("Target instructions")}
                          error={displayedError("visualRelayTargetPrefix")}
                          hint={c(
                            "The second stage translates the intermediate into this medium. Editing the instructions switches the preset to Custom.",
                          )}
                          className="field--wide"
                        >
                          <textarea
                            id="visual-relay-target-prefix"
                            rows={3}
                            maxLength={MAX_VISUAL_RELAY_PREFIX_LENGTH + 1}
                            value={values.visualRelayTargetPrefix}
                            onChange={(event) =>
                              customizeVisualRelayPrefix(
                                "target",
                                event.target.value,
                              )
                            }
                            onBlur={() => touch("visualRelayTargetPrefix")}
                            aria-invalid={Boolean(
                              displayedError("visualRelayTargetPrefix"),
                            )}
                            aria-describedby={controlDescription(
                              "visual-relay-target-prefix",
                              displayedError("visualRelayTargetPrefix"),
                            )}
                          />
                        </Field>
                          </>
                        )}
                      </>
                    )}
                    {visualGuidanceSource === "reference" &&
                      structureControlSourceAvailable && (
                      <>
                    <Field
                      id="structure-reference"
                      label={c("Uploaded reference")}
                      error={structureError}
                      hint={c(
                        "Depth keeps the reference layout and pose while your prompt controls the new image. Use one reference at a time.",
                      )}
                      className="field--wide"
                    >
                      {structureReference && (
                        <div className="structure-control__card">
                          <img
                            src={
                              structureReference.thumbnail_url ??
                              structureReference.url
                            }
                            alt={c("Structure reference preview")}
                          />
                          <div className="structure-control__details">
                            <strong>{c("Depth reference ready")}</strong>
                            <span>
                              {structureReference.width &&
                              structureReference.height
                                ? `${structureReference.width} × ${structureReference.height}`
                                : c("Normalized upload")}
                            </span>
                          </div>
                          <button
                            type="button"
                            className="icon-button"
                            onClick={removeStructureReference}
                            aria-label={c("Remove structure reference")}
                            title={c("Remove structure reference")}
                          >
                            <X aria-hidden="true" size={15} />
                          </button>
                        </div>
                      )}
                      {!structureReference && (
                        <input
                          id="structure-reference"
                          className="structure-control__file"
                          type="file"
                          accept="image/png,image/jpeg,image/webp"
                          disabled={structureUploadBusy}
                          aria-invalid={Boolean(structureError)}
                          aria-describedby={controlDescription(
                            "structure-reference",
                            structureError,
                            c(
                              "Depth keeps the reference layout and pose while your prompt controls the new image. Use one reference at a time.",
                            ),
                          )}
                          onChange={uploadStructureReference}
                        />
                      )}
                      {structureUploadBusy && (
                        <span
                          className="structure-control__uploading"
                          role="status"
                        >
                          <LoaderCircle
                            aria-hidden="true"
                            className="spin"
                            size={14}
                          />
                          {c("Uploading reference…")}
                        </span>
                      )}
                    </Field>
                    {structureReference && (
                      <>
                      <Field
                        id="structure-control-mode"
                        label={c("Reference fidelity")}
                        inline
                        error={displayedError("structureControlMode")}
                        hint={c(
                          "Fast preserves structure; High fidelity also retains identity and source details.",
                        )}
                        className="field--wide"
                      >
                        <Select
                          id="structure-control-mode"
                          compact
                          value={values.structureControlMode}
                          invalid={Boolean(
                            displayedError("structureControlMode"),
                          )}
                          describedBy={controlDescription(
                            "structure-control-mode",
                            displayedError("structureControlMode"),
                            c(
                              "Fast preserves structure; High fidelity also retains identity and source details.",
                            ),
                          )}
                          onChange={(value) =>
                            setField(
                              "structureControlMode",
                              value as StructureControlMode,
                            )
                          }
                          options={structureControlModes.map((mode) => ({
                            value: mode.id,
                            label: mode.label,
                            hint: mode.description,
                          }))}
                        />
                      </Field>
                      <Field
                        id="structure-control-strength"
                        label={c("Structure strength")}
                        inline
                        error={displayedError(
                          "structureControlStrength",
                        )}
                        hint={c(
                          "Higher values follow depth more strictly; lower values give the prompt more freedom.",
                        )}
                        className="field--wide"
                      >
                        <div className="structure-control__strength">
                          <input
                            id="structure-control-strength"
                            className="slider"
                            type="range"
                            min={
                              structureControlCapability?.min_strength
                            }
                            max={
                              structureControlCapability?.max_strength
                            }
                            step="0.05"
                            value={values.structureControlStrength}
                            onChange={(event) =>
                              setField(
                                "structureControlStrength",
                                event.currentTarget.value,
                              )
                            }
                            aria-invalid={Boolean(
                              displayedError(
                                "structureControlStrength",
                              ),
                            )}
                            aria-describedby={controlDescription(
                              "structure-control-strength",
                              displayedError(
                                "structureControlStrength",
                              ),
                              c(
                                "Higher values follow depth more strictly; lower values give the prompt more freedom.",
                              ),
                            )}
                          />
                          <output htmlFor="structure-control-strength">
                            {structureStrengthLabel}
                          </output>
                        </div>
                      </Field>
                      </>
                    )}
                    <p className="field__hint field--wide">
                      {c(
                        "The uploaded image is used directly as the reference. Requires CFG 1; negative guidance, anatomy review, and tiled redraw must be off.",
                      )}
                    </p>
                      </>
                    )}
                      </div>
                    </section>
                  )}
                </div>
              </SettingsSection>}

              {activeWorkflow?.supports_finishing !== false && (
              <SettingsSection
                id="settings-upscale"
                title={c("Image pipeline")}
                summary={imagePipelineSummary}
                open={openSettings.has("upscale")}
                onToggle={() => toggleSettings("upscale")}
              >
                <div className="advanced-grid">
                  <Field
                    id="pipeline-preset"
                    label={c("Processing type")}
                    inline
                    error={displayedError("tiledRedrawEnabled")}
                    hint={c(
                      "Choose a processing type, then adjust its parameters.",
                    )}
                    className="field--wide"
                  >
                    <Select
                      id="pipeline-preset"
                      compact
                      disabled={styleReferenceEnabled}
                      value={selectedEnhancementPreset?.id ?? "custom"}
                      invalid={Boolean(
                        displayedError("tiledRedrawEnabled"),
                      )}
                      describedBy={controlDescription(
                        "pipeline-preset",
                        displayedError("tiledRedrawEnabled"),
                      )}
                      onChange={selectEnhancementPreset}
                      options={[
                        ...(!selectedEnhancementPreset
                          ? [
                              {
                                value: "custom",
                                label: c("Custom"),
                                hint: c(
                                  "This combination of stages has no named processing type.",
                                ),
                              },
                            ]
                          : []),
                        ...(options?.enhancement?.presets ?? [])
                          .filter((preset) => latentControlsAvailable || (options?.enhancement?.refinement_models?.length ?? 0) > 0 || !preset.settings.tiled_redraw.enabled).map(
                          (preset) => ({
                            value: preset.id,
                            label: c(preset.label),
                            hint: c(preset.description),
                          }),
                        ),
                      ]}
                    />
                  </Field>
                  <PipelineControls values={values} options={options} onChange={setEnhancementField} onFields={setEnhancementFields} onStage={setPipelineStage} onBlur={touch} errorFor={displayedError} text={c} />
                  {values.modelUpscaleEnabled && (
                    <>
                      <Field
                        id="model-upscale-model"
                        label={c("Upscale model")}
                        inline
                        error={displayedError("modelUpscaleModel")}
                        className="field--wide"
                      >
                        <Select
                          id="model-upscale-model"
                          compact
                          value={values.modelUpscaleModel}
                          onChange={(value) =>
                            setEnhancementField("modelUpscaleModel", value)
                          }
                          options={
                            options?.enhancement?.upscale_model_options?.map(
                              (model) => ({
                                value: model.id,
                                label: c(model.label),
                                hint: model.description
                                  ? c(model.description)
                                  : undefined,
                              }),
                            ) ??
                            (options?.enhancement?.upscale_models ?? []).map(
                              (model) => ({ value: model, label: model }),
                            )
                          }
                          invalid={Boolean(
                            displayedError("modelUpscaleModel"),
                          )}
                          describedBy={controlDescription(
                            "model-upscale-model",
                            displayedError("modelUpscaleModel"),
                          )}
                        />
                      </Field>
                      <Field
                        id="model-upscale-resolution"
                        label={c("Output longest side")}
                        inline
                        error={
                          displayedError("modelUpscaleResolution") ??
                          displayedError("modelUpscaleEnabled")
                        }
                        className="field--wide"
                      >
                        <input
                          id="model-upscale-resolution"
                          type="number"
                          min="64"
                          max="4096"
                          step="1"
                          value={values.modelUpscaleResolution}
                          onChange={(event) =>
                            setEnhancementField(
                              "modelUpscaleResolution",
                              event.target.value,
                            )
                          }
                          onBlur={() => touch("modelUpscaleResolution")}
                          aria-invalid={Boolean(
                            displayedError("modelUpscaleResolution"),
                          )}
                          aria-describedby={controlDescription(
                            "model-upscale-resolution",
                            displayedError("modelUpscaleResolution") ??
                              displayedError("modelUpscaleEnabled"),
                          )}
                        />
                      </Field>
                    </>
                  )}
                </div>
              </SettingsSection>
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
              <SettingsSection
                  id="settings-style"
                  title={c("Style")}
                  summary={styleSummary}
                  open={openSettings.has("style")}
                  onToggle={() => toggleSettings("style")}
                >
                  <div className="advanced-grid">
                    {(styleReferenceAvailable || styleReferenceEnabled) && (
                      <>
                        <Field
                          id="style-reference-enabled"
                          label={c("Style reference")}
                          inline
                          error={styleReferenceError}
                          hint={c(
                            "Use one or two images to carry visual language, texture, palette, and lighting into a new composition.",
                          )}
                          className="field--wide"
                        >
                          <label
                            className="field__switch"
                            htmlFor="style-reference-enabled"
                          >
                            <input
                              id="style-reference-enabled"
                              type="checkbox"
                              checked={styleReferenceEnabled}
                              disabled={
                                styleReferenceUploadBusy ||
                                (
                                  !styleReferenceAvailable &&
                                  !styleReferenceEnabled
                                )
                              }
                              onChange={(event) =>
                                setStyleReferenceMode(
                                  event.currentTarget.checked,
                                )
                              }
                              aria-describedby={controlDescription(
                                "style-reference-enabled",
                                styleReferenceError,
                                c(
                                  "Use one or two images to carry visual language, texture, palette, and lighting into a new composition.",
                                ),
                              )}
                            />
                            <span>
                              {c(styleReferenceEnabled ? "On" : "Off")}
                            </span>
                          </label>
                        </Field>
                        {styleReferenceEnabled && (
                          <div className="style-reference field--wide">
                            <p className="field__hint">
                              {c(
                                "Style Reference keeps the selected model, sampler, and scheduler while using 8 steps and CFG 1. One character and compatible Style, Human, or Image adapters can remain active; strong adapters may soften the transferred style.",
                              )}
                            </p>
                            {styleReferences.length > 0 && (
                              <div className="style-reference__list">
                                {styleReferences.map((reference, index) => (
                                  <div
                                    className="structure-control__card"
                                    key={`${reference.id}-${index}`}
                                  >
                                    <img
                                      src={
                                        reference.thumbnail_url ??
                                        reference.url
                                      }
                                      onLoad={() =>
                                        setStyleReferencePreviewAvailable(
                                          reference.id,
                                          true,
                                        )
                                      }
                                      onError={(event) => {
                                        if (
                                          reference.thumbnail_url &&
                                          event.currentTarget.dataset
                                            .fallback !== "source"
                                        ) {
                                          event.currentTarget.dataset
                                            .fallback = "source";
                                          event.currentTarget.src =
                                            reference.url;
                                          return;
                                        }
                                        setStyleReferencePreviewAvailable(
                                          reference.id,
                                          false,
                                        );
                                      }}
                                      alt={c(
                                        "Style reference {number} preview",
                                        { number: index + 1 },
                                      )}
                                    />
                                    <div className="structure-control__details">
                                      <strong>
                                        {c("Reference {number}", {
                                          number: index + 1,
                                        })}
                                      </strong>
                                      <span>
                                        {unavailableStyleReferenceIds.has(
                                          reference.id,
                                        )
                                          ? c(
                                              "Reference unavailable · replace or remove",
                                            )
                                          : reference.width &&
                                              reference.height
                                          ? `${reference.width} × ${reference.height}`
                                          : c("Ready")}
                                      </span>
                                    </div>
                                    <div className="style-reference__actions">
                                      <label className="button button--secondary button--small">
                                        {c("Replace")}
                                        <input
                                          className="sr-only"
                                          type="file"
                                          accept="image/png,image/jpeg,image/webp"
                                          disabled={styleReferenceUploadBusy}
                                          onChange={(event) =>
                                            void uploadStyleReference(
                                              event,
                                              index,
                                            )
                                          }
                                        />
                                      </label>
                                      <button
                                        type="button"
                                        className="icon-button"
                                        onClick={() =>
                                          removeStyleReference(index)
                                        }
                                        disabled={styleReferenceUploadBusy}
                                        aria-label={c(
                                          "Remove style reference {number}",
                                          { number: index + 1 },
                                        )}
                                        title={c(
                                          "Remove style reference {number}",
                                          { number: index + 1 },
                                        )}
                                      >
                                        <X aria-hidden="true" size={15} />
                                      </button>
                                    </div>
                                  </div>
                                ))}
                              </div>
                            )}
                            <div className="style-reference__footer">
                              {styleReferences.length < 2 && (
                                <label className="button button--secondary button--small">
                                  <ImagePlus size={14} aria-hidden="true" />
                                  {c(
                                    styleReferences.length === 0
                                      ? "Choose reference"
                                      : "Add second reference",
                                  )}
                                  <input
                                    id="style-reference-add"
                                    className="sr-only"
                                    type="file"
                                    accept="image/png,image/jpeg,image/webp"
                                    disabled={styleReferenceUploadBusy}
                                    aria-invalid={Boolean(
                                      styleReferenceError,
                                    )}
                                    onChange={(event) =>
                                      void uploadStyleReference(event)
                                    }
                                  />
                                </label>
                              )}
                              {styleReferences.length === 2 && (
                                <button
                                  type="button"
                                  className="button button--secondary button--small"
                                  onClick={swapStyleReferences}
                                  disabled={styleReferenceUploadBusy}
                                >
                                  <ArrowLeftRight
                                    size={14}
                                    aria-hidden="true"
                                  />
                                  {c("Swap order")}
                                </button>
                              )}
                              {styleReferenceUploadBusy && (
                                <span
                                  className="structure-control__uploading"
                                  role="status"
                                >
                                  <LoaderCircle
                                    aria-hidden="true"
                                    className="spin"
                                    size={14}
                                  />
                                  {c("Uploading reference…")}
                                </span>
                              )}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                    {(
                      !styleReferenceEnabled ||
                      activeStyleItems.length > 0 ||
                      styleStack.length > 0
                    ) && (
                    <Field
                      id="style-stack"
                      label={c("Style stack")}
                      optional
                      groupLabel
                      error={displayedError("loras")}
                      hint={styleHint}
                      className="field--wide"
                    >
                      <div
                        className="lora-stack"
                        id="style-stack"
                        role="group"
                        aria-labelledby="style-stack-label"
                        tabIndex={-1}
                        aria-invalid={Boolean(displayedError("loras"))}
                        aria-describedby={controlDescription(
                          "style-stack",
                          displayedError("loras"),
                          styleHint,
                        )}
                      >
                        {styleStack.length === 0 && (
                          <p className="lora-stack__empty">
                            {c(
                              "No visual style — the base checkpoint renders on its own.",
                            )}
                          </p>
                        )}
                        {styleStack.map((entry) => {
                          const item = semanticItemsByPath.get(entry.name);
                          const metadataHint = item?.guidance;
                          return (
                            <div className="lora-row" key={entry.name}>
                              <div className="lora-row__head">
                                {metadataHint ? (
                                  <Tooltip label={metadataHint} placement="top">
                                    <span
                                      className="lora-row__name lora-row__name--hint"
                                      tabIndex={0}
                                      aria-label={c("About {label}", {
                                        label: item?.label ?? entry.name,
                                      })}
                                    >
                                      {item?.label ??
                                        entry.name.replace(/\.[^.]+$/, "")}
                                      <Info size={13} aria-hidden="true" />
                                    </span>
                                  </Tooltip>
                                ) : (
                                  <Tooltip label={entry.name} placement="top">
                                    <span
                                      className="lora-row__name"
                                      tabIndex={0}
                                    >
                                      {item?.label ??
                                        entry.name.replace(/\.[^.]+$/, "")}
                                    </span>
                                  </Tooltip>
                                )}
                                <span className="lora-row__strength">
                                  {entry.strength.toFixed(2)}
                                </span>
                                <Tooltip
                                  label={c("Remove {label}", {
                                    label: item?.label ?? entry.name,
                                  })}
                                  placement="left"
                                >
                                  <button
                                    type="button"
                                    className="icon-button icon-button--quiet icon-button--danger"
                                    aria-label={c("Remove {label}", {
                                      label: item?.label ?? entry.name,
                                    })}
                                    onClick={() =>
                                      setLoras((current) =>
                                        current.filter(
                                          (candidate) =>
                                            candidate.name !== entry.name,
                                        ),
                                      )
                                    }
                                  >
                                    <X size={15} aria-hidden="true" />
                                  </button>
                                </Tooltip>
                              </div>
                              <input
                                className="slider"
                                type="range"
                                min={item?.min_strength ?? -MAX_LORA_STRENGTH}
                                max={item?.max_strength ?? MAX_LORA_STRENGTH}
                                step={item?.step ?? 0.05}
                                value={entry.strength}
                                aria-label={c("{label} strength", {
                                  label: item?.label ?? entry.name,
                                })}
                                onChange={(event) => {
                                  const strength = Number(event.target.value);
                                  setLoras((current) =>
                                    current.map((candidate) =>
                                      candidate.name === entry.name
                                        ? { ...candidate, strength }
                                        : candidate,
                                    ),
                                  );
                                }}
                              />
                            </div>
                          );
                        })}
                        {unusedStyles.length > 0 &&
                          stack.length < MAX_LORAS && (
                            <Select
                              id="style-add"
                              compact
                              ariaLabel={c("Add a style")}
                              value=""
                              placeholder={c("Add a style…")}
                              onChange={(path) => {
                                const selected = unusedStyles.find(
                                  (item) => item.path === path,
                                );
                                if (selected) {
                                  setLoras((current) => [
                                    ...current,
                                    {
                                      name: selected.path,
                                      strength: selected.default_strength,
                                      triggers: initialLoraTriggers(selected),
                                    },
                                  ]);
                                }
                              }}
                              options={unusedStyles.map((item) => ({
                                value: item.path,
                                label: item.label,
                                hint: styleOptionHint(item, locale),
                              }))}
                            />
                          )}
                      </div>
                    </Field>
                    )}
                  </div>
                </SettingsSection>
              {characterItems.length > 0 && (
                <SettingsSection
                  id="settings-character"
                  title={c("Character")}
                  summary={characterSummary}
                  open={openSettings.has("character")}
                  onToggle={() => toggleSettings("character")}
                >
                  <div className="advanced-grid">
                    <Field
                      id="character"
                      label={c("Character")}
                      inline
                      hint={characterHint}
                      className="field--wide"
                    >
                      <Select
                        id="character"
                        compact
                        value={selectedCharacter?.name ?? ""}
                        placeholder={c("No character")}
                        onChange={setCharacter}
                        options={[
                          { value: "", label: c("No character") },
                          ...characterItems.map((item) => ({
                            value: item.path,
                            label: item.label,
                            hint:
                              item.trigger_words?.join(", ") ||
                              item.native_label ||
                              `v${item.version}`,
                          })),
                        ]}
                      />
                    </Field>
                    {selectedCharacter && selectedCharacterItem && (
                      <Field id="character-weight" label={c("Character weight")} inline>
                        <div className="generation-settings__steps">
                          <input
                            id="character-weight"
                            className="slider"
                            type="range"
                            min={selectedCharacterItem.min_strength}
                            max={selectedCharacterItem.max_strength}
                            step={selectedCharacterItem.step}
                            value={selectedCharacter.strength}
                            onChange={(event) => {
                              const strength = Number(event.target.value);
                              setLoras((current) => current.map((entry) =>
                                entry.name === selectedCharacter.name
                                  ? { ...entry, strength }
                                  : entry
                              ));
                            }}
                          />
                          <output htmlFor="character-weight">
                            {selectedCharacter.strength}
                          </output>
                        </div>
                      </Field>
                    )}
                  </div>
                </SettingsSection>
              )}

              {activeControlGroups.length > 0 && (
                <SettingsSection
                  id="settings-human"
                  title={c("Human controls")}
                  summary={humanSummary}
                  open={openSettings.has("human")}
                  onToggle={() => toggleSettings("human")}
                >
                  <div className="semantic-controls">
                    <SemanticControlGroupList
                      groups={activeControlGroups}
                      idPrefix="human-control"
                      stack={stack}
                      onStrengthChange={setSemanticStrength}
                    />
                  </div>
                </SettingsSection>
              )}

              {activeImageControlGroups.length > 0 && (
                <SettingsSection
                  id="settings-image"
                  title={c("Image")}
                  summary={imageSummary}
                  open={openSettings.has("image")}
                  onToggle={() => toggleSettings("image")}
                >
                  <div className="semantic-controls">
                    <SemanticControlGroupList
                      groups={activeImageControlGroups}
                      idPrefix="image-control"
                      stack={stack}
                      onStrengthChange={setSemanticStrength}
                    />
                  </div>
                </SettingsSection>
              )}

              </>}
              {cfgAvailable &&
                activeWorkflowId !== "remove-background" &&
                !(
                  activeWorkflowId === "image-edit" &&
                  (Number(values.cfg) || 1) <= 1 &&
                  !values.negativePrompt.trim()
                ) && <SettingsSection
                id="settings-negative"
                title={c("Negative prompt")}
                summary={`${c(values.negativePrompt.trim() ? "Prompt set" : "No negative prompt")} · ${guidanceSummary}`}
                open={openSettings.has("negative")}
                onToggle={() => toggleSettings("negative")}
              >
                  <div className="advanced-grid">
                    <Field
                      id="negative-prompt"
                      label={c("Content to avoid")}
                      optional
                      error={displayedError("negativePrompt")}
                      className="field--wide"
                    >
                      <input
                        id="negative-prompt"
                        type="text"
                        value={values.negativePrompt.replace(/[\r\n]+/g, ", ")}
                        onChange={(event) =>
                          setField("negativePrompt", event.target.value)
                        }
                        onFocus={prefillNegativePrompt}
                        onBlur={() => touch("negativePrompt")}
                        onPaste={handleNegativePromptPaste}
                        placeholder={c(NEGATIVE_PROMPT_SUGGESTION)}
                        aria-invalid={Boolean(displayedError("negativePrompt"))}
                        aria-describedby={controlDescription(
                          "negative-prompt",
                          displayedError("negativePrompt"),
                        )}
                      />
                    </Field>

                    <Field
                      id="negative-guidance-strength"
                      label={c("Negative guidance strength")}
                      inline
                      error={displayedError("negativeGuidanceStrength")}
                      hint={c(
                        "Negative guidance strength, 0–1. Values above zero require a negative prompt.",
                      )}
                    >
                      <input
                        id="negative-guidance-strength"
                        disabled={!negativeGuidanceAvailable}
                        type="number"
                        inputMode="decimal"
                        min="0"
                        max="1"
                        step="0.05"
                        value={values.negativeGuidanceStrength}
                        onChange={(event) =>
                          setField(
                            "negativeGuidanceStrength",
                            event.target.value,
                          )
                        }
                        onBlur={() => touch("negativeGuidanceStrength")}
                        placeholder={c("Required")}
                        aria-invalid={Boolean(
                          displayedError("negativeGuidanceStrength"),
                        )}
                        aria-describedby={controlDescription(
                          "negative-guidance-strength",
                          displayedError("negativeGuidanceStrength"),
                          c(
                            "Range 0–1. Values above zero require a negative prompt.",
                          ),
                        )}
                      />
                    </Field>

                    <Field
                      id="negative-guidance-steps"
                      label={c("Steps using negative guidance")}
                      inline
                      error={displayedError("negativeGuidanceSteps")}
                      hint={c(
                        "How many leading sampling steps evaluate negative guidance.",
                      )}
                    >
                      <input
                        id="negative-guidance-steps"
                        disabled={!negativeGuidanceAvailable}
                        type="number"
                        inputMode="numeric"
                        min="1"
                        max="100"
                        step="1"
                        value={values.negativeGuidanceSteps}
                        onChange={(event) =>
                          setField("negativeGuidanceSteps", event.target.value)
                        }
                        onBlur={() => touch("negativeGuidanceSteps")}
                        placeholder={c("Required")}
                        aria-invalid={Boolean(
                          displayedError("negativeGuidanceSteps"),
                        )}
                        aria-describedby={controlDescription(
                          "negative-guidance-steps",
                          displayedError("negativeGuidanceSteps"),
                          c(
                            "How many leading sampling steps evaluate negative guidance.",
                          ),
                        )}
                      />
                    </Field>
                  </div>
              </SettingsSection>}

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
