import {
  ArrowLeftRight,
  Check,
  CircleAlert,
  Dices,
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
import { useI18n, type Locale, type Translate } from "../i18n";
import { composerText, type ComposerTextParams } from "../features/studio/text";
import { canonicalRecipeFingerprint } from "../features/studio/domain/generationSpec";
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
  DLSS5_BRIGHT_NATURAL_FORM,
  restoreLegacyDlss5Draft,
  MAX_COMPOSER_STEPS,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  MAX_VISUAL_RELAY_PREFIX_LENGTH,
  MIN_COMPOSER_STEPS,
  OUTPUT_FORMATS,
  VISUAL_RELAY_MODES,
  SCHEDULERS,
  SAMPLERS,
  clampSteps,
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
  SizePresetOption,
} from "../types/api";

function isActiveVisualRelayMode(
  mode: ComposerChoiceOption<VisualRelayMode>,
): mode is ComposerChoiceOption<Exclude<VisualRelayMode, "off">> {
  return mode.id !== "off";
}

function fallbackVisualRelayLabel(mode: VisualRelayMode): string {
  switch (mode) {
    case "off":
      return "Off";
    case "fast":
      return "Fast";
    case "fidelity":
      return "Fidelity";
  }
}

function visualRelayDescription(
  locale: Locale,
  mode: VisualRelayMode,
): string {
  switch (mode) {
    case "off":
      return composerText(locale, "Generate the requested image directly.");
    case "fast":
      return composerText(
        locale,
        "Faster. Preserves composition with a reference image and depth guidance.",
      );
    case "fidelity":
      return composerText(
        locale,
        "Slower. Adds identity guidance to preserve the subject more closely.",
      );
  }
}

function visualRelayHint(locale: Locale): string {
  return composerText(
    locale,
    "Generates an intermediate first, then translates it to the target medium.",
  );
}

function composeVisualRelayModes(
  locale: Locale,
  options: ComposerChoiceOption<VisualRelayMode>[] | undefined,
): ComposerChoiceOption<VisualRelayMode>[] {
  const provided = new Map(
    (options ?? [])
      .filter((option) => VISUAL_RELAY_MODES.includes(option.id))
      .map((option) => [option.id, option] as const),
  );
  return VISUAL_RELAY_MODES
    .filter((mode) => mode === "off" || provided.get(mode)?.available !== false)
    .map((mode) => ({
      id: mode,
      label: composerText(
        locale,
        provided.get(mode)?.label.trim() || fallbackVisualRelayLabel(mode),
      ),
      native_label: provided.get(mode)?.native_label,
      description: visualRelayDescription(locale, mode),
      available: provided.get(mode)?.available,
      compatible_models: provided.get(mode)?.compatible_models,
    }));
}

function localizedImageError(
  error: string | null,
  t: Translate,
): string | null {
  if (
    error === "Choose a PNG, JPEG, or WebP image." ||
    error === "The selected image is empty." ||
    error === "Choose an image no larger than 20 MB."
  ) {
    return t(error);
  }
  return error;
}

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

/** Pixels remain internal while still providing a stable value for the ratio
 * selector and off-catalogue remixes. */
function sizeKey(width: number | string, height: number | string) {
  return `${width}x${height}`;
}

function matchingSize(
  sizes: SizePresetOption[],
  width: string,
  height: string,
): SizePresetOption | null {
  return (
    sizes.find(
      (preset) =>
        String(preset.width) === width && String(preset.height) === height,
    ) ?? null
  );
}

function remapFraming(
  values: GenerationFormValues,
  fromSizes: SizePresetOption[],
  toSizes: SizePresetOption[],
): GenerationFormValues {
  if (
    matchingSize(toSizes, values.width, values.height) ||
    toSizes.length === 0
  ) {
    return values;
  }
  const ratio = matchingSize(fromSizes, values.width, values.height)?.ratio;
  const target =
    toSizes.find((preset) => preset.ratio === ratio) ??
    toSizes.find((preset) => preset.ratio === "1:1") ??
    toSizes[0];
  return {
    ...values,
    width: String(target.width),
    height: String(target.height),
  };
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
          : ["intent", "upscale"],
      ),
  );
  const [attempted, setAttempted] = useState(false);
  const [touched, setTouched] = useState<Set<GenerationField>>(new Set());
  const [submitting, setSubmitting] = useState(false);
  const [localQueueEachLine, setLocalQueueEachLine] = useState(false);
  const queueEachLine = controlledQueueEachLine ?? localQueueEachLine;
  const [submitError, setSubmitError] = useState<string | null>(null);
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
  const latestValuesRef = useRef(values);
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
    ],
  );
  const promptQueueOverLimit =
    queueEachLine &&
    promptQueue.totalBytes > MAX_MULTILINE_PROMPT_BYTES;
  const validation = promptQueue.validation;
  const settingsValidation = useMemo(
    () => validateGenerationSettings(values, locale),
    [values, locale],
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
  const standardSizes = options?.sizes ?? [];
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
  const selectedEnhancementPreset = options?.enhancement?.presets.find(
    (preset) => preset.id === values.enhancementPreset,
  );
  const carriedPresetSizes = options?.enhancement?.presets
    .map((preset) => preset.sizes)
    .find(
      (presetSizes) =>
        presetSizes &&
        matchingSize(presetSizes, values.width, values.height),
    );
  const sizes =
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
        ...(Object.keys(overrides).some((field) => field.startsWith("dlss5")) ? {
          dlss5Enabled: values.dlss5Enabled,
          dlss5Intensity: values.dlss5Intensity,
          dlss5Style: values.dlss5Style,
          dlss5Tone: values.dlss5Tone,
          dlss5Structure: values.dlss5Structure,
          dlss5Skin: values.dlss5Skin,
          dlss5AutoMask: values.dlss5AutoMask,
          dlss5Seed: values.dlss5Seed,
        } : {}),
      },
      recipeId: selectedRecipeId,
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
    values.dlss5Intensity,
    values.dlss5Style,
    values.dlss5Tone,
    values.dlss5Structure,
    values.dlss5Skin,
    values.dlss5AutoMask,
    values.dlss5Seed,
    selectedRecipeId,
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
    return validation.errors[field];
  };

  const setField = useCallback(
    <K extends keyof GenerationFormValues>(
      field: K,
      value: GenerationFormValues[K],
    ) => {
      dispatchForm({ type: "patch-fields", values: { [field]: value } });
      setSubmitError(null);
    },
    [],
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
            enhancementPreset: values.tiledRedrawEnabled
              ? "custom"
              : values.enhancementPreset,
            enhancementRevision: values.tiledRedrawEnabled
              ? ""
              : values.enhancementRevision,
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

  const selectEnhancementPreset = (presetId: string) => {
    const preset = options?.enhancement?.presets.find(
      (entry) => entry.id === presetId,
    );
    if (!preset) return;
    const targetSizes = preset.sizes ?? standardSizes;
    const next = remapFraming(
      {
        ...values,
        ...generationFormFromEnhancement(preset.settings),
      },
      sizes,
      targetSizes,
    );
    dispatchForm({ type: "replace-values", values: next });
    setSubmitError(null);
  };

  const setColorMatchEnabled = (enabled: boolean) => {
    const updates = {
      colorMatchEnabled: enabled,
      enhancementPreset: "custom",
      enhancementRevision: "",
    } satisfies Partial<GenerationFormValues>;
    dispatchForm({ type: "patch-fields", values: updates });
    setSubmitError(null);
  };

  const setEnhancementField = <K extends keyof GenerationFormValues,>(
    field: K,
    value: GenerationFormValues[K],
  ) => {
    dispatchForm({
      type: "patch-fields",
      values: {
        [field]: value,
        enhancementPreset: "custom",
        enhancementRevision: "",
      },
    });
    setSubmitError(null);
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
    setDescriptionDialog({
      open: true,
      file,
      description: "",
      loading: true,
      error: null,
    });
    try {
      const response = await api.describeImage(file);
      if (descriptionRequestRef.current !== request) {
        return;
      }
      setDescriptionDialog((current) => ({
        ...current,
        description: response.description,
        loading: false,
      }));
    } catch (error) {
      if (descriptionRequestRef.current !== request) {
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

  const stack = values.loras;
  const loraCatalog = useMemo(
    () =>
      createLocalizedLoraCatalog(options?.lora_collections ?? [], locale),
    [options?.lora_collections, locale],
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
  const formForRecipe = (recipe: Recipe) => ({
    ...formFromRecipe(
      defaults
        ? formFromDefaults(INITIAL_GENERATION_FORM, defaults)
        : INITIAL_GENERATION_FORM,
      recipe,
      visualRelayPresets,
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
    window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLElement>(
          '.composer__rail [aria-invalid="true"]',
        )
        ?.focus();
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
        dispatchForm({ type: "sync-overrides" });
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

  const updateRecipe = async (): Promise<boolean> => {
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
    setRecipeBusy(true);
    try {
      const response = await api.updateRecipe(selectedRecipe.id, draft);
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
    if (!targetId || !(await updateRecipe())) {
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

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (structureUploadBusy || styleReferenceUploadBusy) {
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
      try {
        const response = await api.submitJob(nextPlan.payloads[0]);
        onNotify({
          key: `job:${response.job.id}`,
          tone: "success",
          title: c("Queued for generation"),
        });
        onAccepted(response.job);
      } catch (error) {
        const message = errorMessage(error);
        setSubmitError(message);
        onNotify({
          tone: "error",
          title: c("Could not queue that prompt"),
          description: message,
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
        const response = await api.submitJob(payload);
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
  const minimumSteps =
    values.performanceMode === "fast" ? 4 : MIN_COMPOSER_STEPS;
  const stepsValue =
    values.performanceMode === "fast"
      ? 4
      : clampSteps(Number(values.steps) || DEFAULT_COMPOSER_STEPS);
  const stepsHint =
    stepsValue === DEFAULT_COMPOSER_STEPS
      ? c("8 is the tuned default for this pipeline.")
      : stepsValue < DEFAULT_COMPOSER_STEPS
        ? c("Fewer steps render sooner with looser detail.")
        : c("More steps sharpen detail and take longer.");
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
  // The seed is no longer an input: new work is always random, and only a
  // remix can pin one, which is worth saying out loud.
  const modelChoices = options?.models ?? [];
  const decodeVaeChoices = options?.decode_vaes ??
    (values.decodeVae ? [values.decodeVae] : []);
  const modelHint = options
    ? c(
        modelChoices.length === 1
          ? "{count} base model is available on this machine."
          : "{count} base models are available on this machine.",
        { count: modelChoices.length },
      )
    : c("Filename or model ID only; paths are not accepted.");
  const styleHint =
    stack.length >= MAX_LORAS
      ? c("Adapter stack full at {count}.", { count: MAX_LORAS })
      : c("Selected visual styles are blended after character controls.");
  const pinnedSeed =
    values.seed && values.seed !== "random" ? values.seed : null;
  const characterSummary = selectedCharacter
    ? (semanticItemsByPath.get(selectedCharacter.name)?.label ??
      selectedCharacter.name.replace(/\.[^.]+$/, ""))
    : c("No character");
  const selectedCharacterItem = selectedCharacter
    ? semanticItemsByPath.get(selectedCharacter.name)
    : undefined;
  const characterHint =
    loraMetadataHint(selectedCharacterItem, locale) ??
    c("Select one named character. Strength is tuned by the collection.");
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
  const semanticSampling =
    values.performanceMode === "fast"
      ? {
          steps: 4,
          label: c("Fast"),
          hint: c(
            "Fixed 4-step distilled rendering for lower latency.",
          ),
        }
      : values.variationMode === "explore"
        ? {
            steps: 8,
            label: c("Explore"),
            hint: c(
              "Uses the SDA adapter only during the first two steps to increase variation across seeds.",
            ),
          }
        : null;
  const visibleSettingsGroups = STUDIO_SETTINGS_GROUPS.filter((group) => {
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
  const imagePipelineSummary = `${
    selectedSize?.ratio ?? c("Custom")
  } · ${c(selectedEnhancementPreset?.label ?? "Custom")}${
    visualGuidanceEligible && visualGuidanceSource !== "off"
      ? ` · ${visualGuidanceSummary}`
      : ""
  }${finalSize ? ` · ${finalSize.width} × ${finalSize.height}` : ""}`;
  const structureStrength = Number(values.structureControlStrength);
  const structureStrengthLabel = Number.isFinite(structureStrength)
    ? structureStrength.toFixed(2)
    : "—";

  return (
    <div className="view create-view">
      <h1 className="sr-only">{c("Studio")}</h1>
      <form
        className="composer"
        onSubmit={handleSubmit}
        noValidate
        ref={formRef}
      >
        <section className="composer__canvas">
          <RecipeBar
            state={{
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
              saveSelectedChanges: updateRecipe,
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

          <Field
            id="prompt"
            label={c("Prompt")}
            error={promptError}
            className="field--grow"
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
                rows={6}
                value={values.prompt}
                onChange={(event) => setField("prompt", event.target.value)}
                onPaste={handlePromptPaste}
                onBlur={() => {
                  if (values.prompt.trim()) touch("prompt");
                }}
                placeholder={c(
                  "A cinematic editorial portrait, soft window light, tactile fabrics, quiet confidence...",
                )}
                aria-invalid={Boolean(promptError)}
                aria-describedby={controlDescription("prompt", promptError)}
              />
              <span className="prompt-input__count" aria-hidden="true">
                {values.prompt.length.toLocaleString()}
              </span>
            </div>
            <div className="prompt-queue-control">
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
                  c("Review the highlighted fields before generating.")}
              </span>
            </div>
          ) : null}

          <footer className="composer__footer">
            <div className="composer__submit">
              <div className="composer__primary-actions">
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
                <button
                  type="submit"
                  className="button button--primary button--generate"
                  disabled={
                    submitting ||
                    structureUploadBusy ||
                    styleReferenceUploadBusy ||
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
              <span>{c("Studio")}</span>
              <h2>{c("Generation setup")}</h2>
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
          <div className="composer__rail-scroll">
            <div id="advanced-controls">
              <SettingsSection
                id="settings-intent"
                title={c("Render behavior")}
                summary={`${c(
                  values.performanceMode === "fast" ? "Fast" : "Standard",
                )} · ${c(
                  values.variationMode === "explore" ? "Explore" : "Stable",
                )}`}
                open={openSettings.has("intent")}
                onToggle={() => toggleSettings("intent")}
              >
                <div className="advanced-grid">
                  <Field
                    id="performance-mode"
                    label={c("Performance")}
                    groupLabel
                    error={displayedError("performanceMode")}
                    hint={c(
                      "Standard preserves recipe sampling; Fast uses a fixed four-step distilled program.",
                    )}
                    className="field--wide"
                  >
                    <div
                      id="performance-mode"
                      className="segmented segmented--tight"
                      role="group"
                      aria-labelledby="performance-mode-label"
                    >
                      {(["standard", "fast"] as const).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          className={`segmented__option ${
                            values.performanceMode === mode ? "is-active" : ""
                          }`}
                          aria-pressed={values.performanceMode === mode}
                          disabled={styleReferenceEnabled}
                          onClick={() => selectPerformanceMode(mode)}
                        >
                          {c(mode === "fast" ? "Fast" : "Standard")}
                          <small>
                            {c(mode === "fast" ? "4-step" : "Full quality")}
                          </small>
                        </button>
                      ))}
                    </div>
                  </Field>
                  <Field
                    id="variation-mode"
                    label={c("Variation")}
                    groupLabel
                    error={displayedError("variationMode")}
                    hint={c(
                      "Stable preserves the selected style; Explore uses the base model and increases variation across seeds.",
                    )}
                    className="field--wide"
                  >
                    <div
                      id="variation-mode"
                      className="segmented segmented--tight"
                      role="group"
                      aria-labelledby="variation-mode-label"
                    >
                      {(["stable", "explore"] as const).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          className={`segmented__option ${
                            values.variationMode === mode ? "is-active" : ""
                          }`}
                          aria-pressed={values.variationMode === mode}
                          disabled={styleReferenceEnabled}
                          onClick={() => selectVariationMode(mode)}
                        >
                          {c(mode === "explore" ? "Explore" : "Stable")}
                          <small>
                            {c(
                              mode === "explore"
                                ? "More variety"
                                : "Repeatable style",
                            )}
                          </small>
                        </button>
                      ))}
                    </div>
                  </Field>
                  <Field
                    id="decode-vae"
                    label={c("Decode VAE")}
                    inline
                    error={displayedError("decodeVae")}
                    hint={c(
                      "Controls final pixel decoding only. Qwen Image VAE remains responsible for image and reference encoding.",
                    )}
                    className="field--wide"
                  >
                    {options ? (
                      <Select
                        id="decode-vae"
                        compact
                        invalid={Boolean(displayedError("decodeVae"))}
                        describedBy={controlDescription(
                          "decode-vae",
                          displayedError("decodeVae"),
                          c(
                            "Controls final pixel decoding only. Qwen Image VAE remains responsible for image and reference encoding.",
                          ),
                        )}
                        value={values.decodeVae ?? ""}
                        onChange={(value) => setField("decodeVae", value)}
                        options={decodeVaeChoices.map((name) => ({
                          value: name,
                          label:
                            name === "qwen_image_vae.safetensors"
                              ? c("Qwen Image VAE (recommended)")
                              : name.replace(/\.[^.]+$/, ""),
                          hint: /\.[^.]+$/.exec(name)?.[0],
                        }))}
                      />
                    ) : (
                      <p className="field__hint">
                        {c("Loading decode VAEs…")}
                      </p>
                    )}
                  </Field>
                </div>
              </SettingsSection>

              <SettingsSection
                id="settings-upscale"
                title={c("Image pipeline")}
                summary={imagePipelineSummary}
                open={openSettings.has("upscale")}
                onToggle={() => toggleSettings("upscale")}
              >
                <div className="advanced-grid">
                  <Field
                    id="size-preset"
                    label={c("Framing")}
                    inline
                    error={dimensionsError}
                    className="field--wide"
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
                  <Field
                    id="pipeline-preset"
                    label={c("Output processing")}
                    inline
                    error={displayedError("tiledRedrawEnabled")}
                    hint={c(
                      "Choose how the generated image is processed before delivery.",
                    )}
                    className="field--wide"
                  >
                    <Select
                      id="pipeline-preset"
                      compact
                      disabled={styleReferenceEnabled}
                      value={values.enhancementPreset}
                      invalid={Boolean(
                        displayedError("tiledRedrawEnabled"),
                      )}
                      describedBy={controlDescription(
                        "pipeline-preset",
                        displayedError("tiledRedrawEnabled"),
                      )}
                      onChange={selectEnhancementPreset}
                      options={[
                        ...(values.enhancementPreset === "custom"
                          ? [
                              {
                                value: "custom",
                                label: c("Custom"),
                                hint: c(
                                  "Stage settings differ from every preset",
                                ),
                              },
                            ]
                          : []),
                        ...(options?.enhancement?.presets ?? []).map(
                          (preset) => ({
                            value: preset.id,
                            label: c(preset.label),
                            hint: c(preset.description),
                          }),
                        ),
                      ]}
                    />
                  </Field>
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
                          options={(options?.enhancement?.upscale_models ?? []).map(
                            (model) => ({ value: model, label: model }),
                          )}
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
                  {values.tiledRedrawEnabled && (
                    <Field
                      id="color-match-enabled"
                      label="ColorMatch"
                      inline
                      optional
                      hint={c(
                        "Matches tiled-redraw color back to the base render. It is unavailable when tiled redraw is disabled.",
                      )}
                      className="field--wide"
                    >
                      <label
                        className="field__switch"
                        htmlFor="color-match-enabled"
                      >
                        <input
                          id="color-match-enabled"
                          type="checkbox"
                          checked={values.colorMatchEnabled}
                          onChange={(event) =>
                            setColorMatchEnabled(event.target.checked)
                          }
                          aria-describedby={controlDescription(
                            "color-match-enabled",
                            undefined,
                            c(
                              "Matches tiled-redraw color back to the base render. It is unavailable when tiled redraw is disabled.",
                            ),
                          )}
                        />
                        <span>
                          {c(values.colorMatchEnabled ? "On" : "Off")}
                        </span>
                      </label>
                    </Field>
                  )}
                  {finalSize && (
                    <p className="pipeline-summary field--wide">
                      {c("Final image: {width} × {height}", finalSize)}
                    </p>
                  )}
                  {values.blendEnabled && (
                    <div
                      id="pipeline-blend-summary"
                      className="pipeline-stage-summary field--wide"
                    >
                      <span>{c("Final blend")}</span>
                      <strong>
                        {c("{percent}% conventional detail", {
                          percent: Math.round(Number(values.blendFactor) * 100),
                        })}
                      </strong>
                    </div>
                  )}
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
              </SettingsSection>

              <SettingsSection
                id="settings-model"
                title={c("Model")}
                summary={
                  values.model.replace(/\.[^.]+$/, "") ||
                  c("Choose a base model")
                }
                open={openSettings.has("model")}
                onToggle={() => toggleSettings("model")}
              >
                <div className="advanced-grid">
                  <Field
                    id="model"
                    label={c("Model")}
                    inline
                    error={displayedError("model")}
                    hint={modelHint}
                    className="field--wide"
                  >
                    {options ? (
                      <Select
                        id="model"
                        compact
                        invalid={Boolean(displayedError("model"))}
                        describedBy={controlDescription(
                          "model",
                          displayedError("model"),
                          modelHint,
                        )}
                        value={values.model}
                        onChange={(value) => setField("model", value)}
                        options={modelChoices.map((name) => ({
                          value: name,
                          label: name.replace(/\.[^.]+$/, ""),
                          hint: /\.[^.]+$/.exec(name)?.[0],
                        }))}
                      />
                    ) : (
                      <p className="field__hint">{c("Loading checkpoints…")}</p>
                    )}
                  </Field>
                </div>
              </SettingsSection>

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

              <SettingsSection
                id="settings-sampling"
                title={c("Sampling")}
                summary={`${c("{count} steps", {
                  count: semanticSampling?.steps ?? stepsValue,
                })} · ${semanticSampling ? "euler / simple · CFG 1" : `${values.sampler || c("loading")} / ${values.scheduler || c("loading")} · CFG ${values.cfg || c("loading")}`}`}
                open={openSettings.has("sampling")}
                onToggle={() => toggleSettings("sampling")}
              >
                {semanticSampling && (
                  <p className="field__hint">
                    {c("{mode} uses a fixed sampling program.", {
                      mode: semanticSampling.label,
                    })}{" "}
                    {c(
                      "Switch to Standard and Stable to edit these advanced controls.",
                    )}
                  </p>
                )}
                <div className="advanced-grid">
                  <Field id="sampler" label={c("Sampler")} inline>
                    <Select
                      id="sampler"
                      compact
                      disabled={semanticSampling !== null}
                      value={values.sampler}
                      onChange={(value) =>
                        setField(
                          "sampler",
                          value as GenerationFormValues["sampler"],
                        )
                      }
                      options={SAMPLERS.map((sampler) => ({
                        value: sampler,
                        label: sampler,
                      }))}
                    />
                  </Field>

                  <Field id="scheduler" label={c("Scheduler")} inline>
                    <Select
                      id="scheduler"
                      compact
                      disabled={semanticSampling !== null}
                      value={values.scheduler}
                      onChange={(value) =>
                        setField(
                          "scheduler",
                          value as GenerationFormValues["scheduler"],
                        )
                      }
                      options={SCHEDULERS.map((scheduler) => ({
                        value: scheduler,
                        label: scheduler,
                      }))}
                    />
                  </Field>
                  <Field
                    id="cfg"
                    label="CFG"
                    inline
                    error={displayedError("cfg")}
                    hint={c("Must be 1 when negative guidance is enabled.")}
                  >
                    <input
                      id="cfg"
                      type="number"
                      inputMode="decimal"
                      min="0.01"
                      step="0.1"
                      disabled={
                        semanticSampling !== null ||
                        styleReferenceEnabled
                      }
                      value={values.cfg}
                      onChange={(event) => setField("cfg", event.target.value)}
                      onBlur={() => touch("cfg")}
                      placeholder={c("Required")}
                      aria-invalid={Boolean(displayedError("cfg"))}
                      aria-describedby={controlDescription(
                        "cfg",
                        displayedError("cfg"),
                        c("Must be 1 when negative guidance is enabled."),
                      )}
                    />
                  </Field>
                </div>
                <Field
                  id="steps"
                  label={c("Base render steps")}
                  error={displayedError("steps")}
                  hint={stepsHint}
                  action={<span className="field__readout">{stepsValue}</span>}
                >
                  <input
                    id="steps"
                    className="slider"
                    type="range"
                    min={minimumSteps}
                    max={MAX_COMPOSER_STEPS}
                    step={1}
                    disabled={
                      semanticSampling !== null ||
                      styleReferenceEnabled
                    }
                    value={stepsValue}
                    onChange={(event) => setField("steps", event.target.value)}
                    aria-invalid={Boolean(displayedError("steps"))}
                    aria-describedby={controlDescription(
                      "steps",
                      displayedError("steps"),
                      stepsHint,
                    )}
                  />
                  <div className="slider__scale" aria-hidden="true">
                    <span>{minimumSteps}</span>
                    <span>{c("Faster · Finer")}</span>
                    <span>{MAX_COMPOSER_STEPS}</span>
                  </div>
                </Field>
                {pinnedSeed && (
                  <p className="seed-note" role="status">
                    <Dices size={15} aria-hidden="true" />
                    <span>
                      {c("Seed {seed} restored from the source.", {
                        seed: pinnedSeed,
                      })}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        restoredSeedRef.current = null;
                        setField("seed", "random");
                      }}
                    >
                      {c("Randomize")}
                    </button>
                  </p>
                )}
              </SettingsSection>

              <SettingsSection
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
              </SettingsSection>

              <SettingsSection
                id="settings-delivery"
                title={c("Finishing & safety checks")}
                summary={`${c(values.anatomyReview ? "Anatomy check on" : "Anatomy check off")} · ${c(values.finalCleanup ? "Artifact cleanup on" : "Artifact cleanup off")} · ${c(values.tonalBalance ? "Tonal correction on" : "Tonal correction off")}${values.dlss5Enabled ? " · DLSS 5" : ""} · ${outputFormatLabel}`}
                open={openSettings.has("delivery")}
                onToggle={() => toggleSettings("delivery")}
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

                  <Field
                    id="final-cleanup"
                    label={c("Artifact cleanup")}
                    inline
                    optional
                    hint={c(
                      "Suppresses low-contrast artifacts in flat regions while protecting hair, facial features, fabric, and structural edges.",
                    )}
                    className="field--wide"
                  >
                    <label className="field__switch" htmlFor="final-cleanup">
                      <input
                        id="final-cleanup"
                        type="checkbox"
                        checked={values.finalCleanup}
                        onChange={(event) =>
                          setField("finalCleanup", event.target.checked)
                        }
                        aria-describedby={controlDescription(
                          "final-cleanup",
                          undefined,
                          c(
                            "Suppresses low-contrast artifacts in flat regions while protecting hair, facial features, fabric, and structural edges.",
                          ),
                        )}
                      />
                      <span>{c(values.finalCleanup ? "On" : "Off")}</span>
                    </label>
                  </Field>

                  <Field
                    id="final-cleanup-strength"
                    label={c("Cleanup strength")}
                    inline
                    error={displayedError("finalCleanupStrength")}
                    hint={c(
                      "0.4 is validated for 4096-pixel output; stronger values may soften fine textures.",
                    )}
                    className="field--wide"
                  >
                    <input
                      id="final-cleanup-strength"
                      type="number"
                      min="0"
                      max="1"
                      step="0.05"
                      value={values.finalCleanupStrength}
                      disabled={!values.finalCleanup}
                      onChange={(event) =>
                        setField("finalCleanupStrength", event.target.value)
                      }
                      onBlur={() => touch("finalCleanupStrength")}
                      aria-invalid={Boolean(
                        displayedError("finalCleanupStrength"),
                      )}
                      aria-describedby={controlDescription(
                        "final-cleanup-strength",
                        displayedError("finalCleanupStrength"),
                        c(
                          "0.4 is validated for 4096-pixel output; stronger values may soften fine textures.",
                        ),
                      )}
                    />
                  </Field>

                  <Field
                    id="tonal-balance"
                    label={c("Automatic tonal correction")}
                    inline
                    optional
                    hint={c(
                      "Preserves image color while correcting a conservative global cast and mapping perceptual endpoints to deep black and true white.",
                    )}
                    className="field--wide"
                  >
                    <label className="field__switch" htmlFor="tonal-balance">
                      <input
                        id="tonal-balance"
                        type="checkbox"
                        checked={values.tonalBalance}
                        onChange={(event) =>
                          setField("tonalBalance", event.target.checked)
                        }
                        aria-describedby={controlDescription(
                          "tonal-balance",
                          undefined,
                          c(
                            "Preserves image color while correcting a conservative global cast and mapping perceptual endpoints to deep black and true white.",
                          ),
                        )}
                      />
                      <span>{c(values.tonalBalance ? "On" : "Off")}</span>
                    </label>
                  </Field>

                  <Field
                    id="dlss5-enabled"
                    label={c("DLSS 5 final enhancement")}
                    inline
                    optional
                    error={displayedError("dlss5Enabled")}
                    hint={c(
                      "Runs DLSS5NR after all other processing, without changing image size. Requires locally installed weights.",
                    )}
                    className="field--wide"
                  >
                    <label className="field__switch" htmlFor="dlss5-enabled">
                      <input
                        id="dlss5-enabled"
                        type="checkbox"
                        checked={values.dlss5Enabled}
                        onChange={(event) =>
                          setEnhancementField("dlss5Enabled", event.target.checked)
                        }
                        aria-invalid={Boolean(displayedError("dlss5Enabled"))}
                        aria-describedby={controlDescription(
                          "dlss5-enabled",
                          displayedError("dlss5Enabled"),
                          c(
                            "Runs DLSS5NR after all other processing, without changing image size. Requires locally installed weights.",
                          ),
                        )}
                      />
                      <span>{c(values.dlss5Enabled ? "On" : "Off")}</span>
                    </label>
                  </Field>
                  {values.dlss5Enabled && (
                    <>
                      <Field id="dlss5-bright-natural" label={c("DLSS 5 defaults")} inline className="field--wide">
                        <button
                          id="dlss5-bright-natural"
                          type="button"
                          className="button button--secondary button--small"
                          onClick={() => {
                            dispatchForm({
                              type: "patch-fields",
                              values: {
                                ...DLSS5_BRIGHT_NATURAL_FORM,
                                enhancementPreset: "custom",
                                enhancementRevision: "",
                              },
                            });
                            setSubmitError(null);
                          }}
                        >
                          {c("Reset to bright natural")}
                        </button>
                      </Field>
                      <Field
                        id="dlss5-style"
                        label={c("DLSS 5 style")}
                        inline
                        error={displayedError("dlss5Style")}
                        className="field--wide"
                      >
                        <Select
                          id="dlss5-style"
                          compact
                          value={values.dlss5Style}
                          onChange={(value) => setEnhancementField("dlss5Style", value)}
                          invalid={Boolean(displayedError("dlss5Style"))}
                          describedBy={controlDescription("dlss5-style", displayedError("dlss5Style"))}
                          options={[
                            { value: "0", label: c("Style 0 (recommended)") },
                            { value: "1", label: c("Style 1") },
                            { value: "2", label: c("Style 2") },
                          ]}
                        />
                      </Field>
                      {([
                        {
                          id: "dlss5-intensity", field: "dlss5Intensity",
                          label: "DLSS 5 intensity", min: 0,
                          hint: "0.5 is the bright-natural default. Lower values preserve more of the source; 0 leaves it unchanged.",
                        },
                        {
                          id: "dlss5-tone", field: "dlss5Tone",
                          label: "DLSS 5 tone", min: 0,
                          hint: "Tone conditioning from 0 to 2. Bright natural uses 1.5; this is not an exposure adjustment.",
                        },
                        {
                          id: "dlss5-structure", field: "dlss5Structure",
                          label: "DLSS 5 structure", min: 0,
                          hint: "Structure conditioning from 0 to 2. Keep 1 for the recommended natural response.",
                        },
                        {
                          id: "dlss5-skin", field: "dlss5Skin",
                          label: "DLSS 5 skin response", min: -1,
                          hint: "Negative values use automatic skin conditioning. 0 to 2 sets a fixed response, not skin brightness.",
                        },
                      ] as const).map(({ id, field, label, min, hint }) => (
                        <Field
                          key={id}
                          id={id}
                          label={c(label)}
                          inline
                          error={displayedError(field)}
                          hint={c(hint)}
                          className="field--wide"
                        >
                          <input
                            id={id}
                            type="number"
                            min={min}
                            max="2"
                            step="0.1"
                            value={values[field]}
                            onChange={(event) => setEnhancementField(field, event.target.value)}
                            onBlur={() => touch(field)}
                            aria-invalid={Boolean(displayedError(field))}
                            aria-describedby={controlDescription(id, displayedError(field), c(hint))}
                          />
                        </Field>
                      ))}
                      <Field
                        id="dlss5-auto-mask"
                        label={c("DLSS 5 automatic mask")}
                        inline
                        hint={c("Uses automatic mask conditioning. Disable for manual structure conditioning; skin response is then ignored.")}
                        className="field--wide"
                      >
                        <label className="field__switch" htmlFor="dlss5-auto-mask">
                          <input
                            id="dlss5-auto-mask"
                            type="checkbox"
                            checked={values.dlss5AutoMask}
                            onChange={(event) => setEnhancementField("dlss5AutoMask", event.target.checked)}
                            aria-describedby={controlDescription(
                              "dlss5-auto-mask", undefined,
                              c("Uses automatic mask conditioning. Disable for manual structure conditioning; skin response is then ignored."),
                            )}
                          />
                          <span>{c(values.dlss5AutoMask ? "On" : "Off")}</span>
                        </label>
                      </Field>
                      <Field
                        id="dlss5-seed"
                        label={c("DLSS 5 seed")}
                        inline
                        error={displayedError("dlss5Seed")}
                        hint={c("Use 0 for bright natural, any integer up to 4294967295, or generation to follow the image seed. Each batch image increments it.")}
                        className="field--wide"
                      >
                        <input
                          id="dlss5-seed"
                          type="text"
                          value={values.dlss5Seed}
                          onChange={(event) => setEnhancementField("dlss5Seed", event.target.value)}
                          onBlur={() => touch("dlss5Seed")}
                          aria-invalid={Boolean(displayedError("dlss5Seed"))}
                          aria-describedby={controlDescription(
                            "dlss5-seed", displayedError("dlss5Seed"),
                            c("Use 0 for bright natural, any integer up to 4294967295, or generation to follow the image seed. Each batch image increments it."),
                          )}
                        />
                      </Field>
                    </>
                  )}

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
            </div>
          </div>
        </aside>
      </form>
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
