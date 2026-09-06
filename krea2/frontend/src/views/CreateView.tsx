import {
  BookmarkPlus,
  Check,
  CircleAlert,
  Dices,
  ImagePlus,
  Info,
  LoaderCircle,
  RotateCcw,
  Save,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  memo,
  type ClipboardEvent,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useMemo,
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
import type { NotificationInput } from "../hooks/useNotifications";
import { api, errorMessage } from "../lib/api";
import { fileName } from "../lib/format";
import {
  clipboardImage,
  descriptionImageError,
} from "../lib/imageDescription";
import {
  DEFAULT_COMPOSER_STEPS,
  INITIAL_GENERATION_FORM,
  MAX_COMPOSER_STEPS,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  MIN_COMPOSER_STEPS,
  SCHEDULERS,
  SAMPLERS,
  clampSteps,
  type GenerationErrors,
  type GenerationDraft,
  type GenerationField,
  type GenerationFormValues,
  type PendingGenerationRemix,
  validateGenerationForm,
  validateGenerationSettings,
} from "../lib/generation";
import type {
  ComposerOptions,
  GenerationDefaults,
  GenerationTemplate,
  GenerationTemplateDraft,
  Job,
  LoraSelection,
  ServiceStatus,
  SizePresetOption,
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
}

interface FieldProps {
  id: string;
  label: string;
  error?: string;
  hint?: string;
  optional?: boolean;
  /** Put the label beside the control instead of above it, so short controls
   * share one baseline and cost a single row of rail. */
  inline?: boolean;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}

/** Framings are identified by their pixels so an off-catalogue remix still
 * has a value the dropdown can show. */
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

/** Service defaults become concrete field values so nothing reads "Default". */
function formFromDefaults(
  current: GenerationFormValues,
  defaults: GenerationDefaults,
): GenerationFormValues {
  const params = defaults.params;
  return {
    ...current,
    width: String(params.width),
    height: String(params.height),
    // The slider cannot represent a service default outside its band, so the
    // form clamps rather than carrying a value it cannot show or submit.
    steps: String(clampSteps(params.steps)),
    model: params.model,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    anatomyReview: params.anatomy_review,
    outputSubdir: defaults.output.subdir,
    loras: params.loras.map((entry) => ({ ...entry })),
  };
}

function formFromTemplate(
  current: GenerationFormValues,
  template: GenerationTemplate,
): GenerationFormValues {
  const params = template.params;
  return {
    ...current,
    prompt: template.prompt,
    width: String(params.width),
    height: String(params.height),
    steps: String(clampSteps(params.steps)),
    seed: String(params.seed),
    model: params.model,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: params.sampler,
    scheduler: params.scheduler,
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    anatomyReview: params.anatomy_review,
    outputSubdir: template.output.subdir,
    loras: params.loras.map((entry) => ({ ...entry })),
  };
}

const NEGATIVE_PROMPT_SUGGESTION = "Artifacts, text, blur";
const SETTINGS_GROUPS = ["model", "guidance", "output"] as const;
type SettingsGroup = (typeof SETTINGS_GROUPS)[number];

const SETTINGS_FIELDS: Record<SettingsGroup, readonly GenerationField[]> = {
  model: ["model", "loras"],
  guidance: [
    "negativePrompt",
    "cfg",
    "negativeGuidanceStrength",
    "negativeGuidanceSteps",
  ],
  output: ["sampler", "scheduler", "anatomyReview", "outputSubdir"],
};

function Field({
  id,
  label,
  error,
  hint,
  optional = false,
  inline = false,
  action,
  children,
  className = "",
}: FieldProps) {
  return (
    <div
      className={`field ${inline ? "field--inline" : ""} ${
        error ? "field--error" : ""
      } ${className}`}
    >
      <div className="field__label-row">
        <span className="field__label">
          <label htmlFor={id}>{label}</label>
          {hint && (
            <Tooltip label={hint} placement="top">
              <button
                type="button"
                className="field__info"
                aria-label={`About ${label}`}
              >
                <Info size={13} aria-hidden="true" />
              </button>
            </Tooltip>
          )}
        </span>
        {action ?? (optional && !inline && <span>Optional</span>)}
      </div>
      {children}
      {/* Errors have to be seen, but a standing line of hint prose under every
          control costs more rail than the guidance is worth; the hint moves to
          the label tooltip and stays readable to assistive technology. */}
      {error ? (
        <p className="field__error" id={`${id}-error`}>
          <CircleAlert size={14} aria-hidden="true" />
          {error}
        </p>
      ) : hint ? (
        <p className="sr-only" id={`${id}-hint`}>
          {hint}
        </p>
      ) : null}
    </div>
  );
}

function controlDescription(id: string, error?: string, hint?: string) {
  if (error) {
    return `${id}-error`;
  }
  return hint ? `${id}-hint` : undefined;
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
}: CreateViewProps) {
  const initialRemixRef = useRef(remix);
  const initialRemix = initialRemixRef.current;
  const overridesRef = useRef<Partial<GenerationFormValues>>(
    initialRemix?.values ?? draft?.values ?? {},
  );
  const [values, setValues] = useState<GenerationFormValues>(() => ({
    ...INITIAL_GENERATION_FORM,
    ...overridesRef.current,
  }));
  const [defaults, setDefaults] = useState<GenerationDefaults | null>(null);
  const [options, setOptions] = useState<ComposerOptions | null>(null);
  const [templates, setTemplates] = useState<GenerationTemplate[]>([]);
  const [selectedTemplateId, setSelectedTemplateId] = useState(
    initialRemix ? "" : draft?.templateId ?? "",
  );
  const [templateEditorOpen, setTemplateEditorOpen] = useState(false);
  const [templateName, setTemplateName] = useState("");
  const [templateDescription, setTemplateDescription] = useState("");
  const [templateDescriptionOpen, setTemplateDescriptionOpen] = useState(false);
  const [templateBusy, setTemplateBusy] = useState(false);
  const [templateError, setTemplateError] = useState<string | null>(null);
  const [confirmingTemplateAction, setConfirmingTemplateAction] = useState<
    "defaults" | "delete" | null
  >(null);
  const [openSettings, setOpenSettings] = useState<Set<SettingsGroup>>(
    () => new Set(initialRemix ? SETTINGS_GROUPS : ["model"]),
  );
  const advancedOpen = SETTINGS_GROUPS.every((group) => openSettings.has(group));
  const [attempted, setAttempted] = useState(false);
  const [touched, setTouched] = useState<Set<GenerationField>>(new Set());
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [configurationError, setConfigurationError] = useState<string | null>(
    null,
  );
  const [descriptionDialog, setDescriptionDialog] = useState<
    ImageDescriptionSession & { open: boolean }
  >({
    open: false,
    file: null,
    description: "",
    loading: false,
    error: null,
    image: null,
  });
  const descriptionRequestRef = useRef(0);
  const validation = useMemo(() => validateGenerationForm(values), [values]);
  const settingsValidation = useMemo(
    () => validateGenerationSettings(values),
    [values],
  );
  const formRef = useRef<HTMLFormElement>(null);
  const recipeNameRef = useRef<HTMLInputElement>(null);
  const saveRecipeRef = useRef<HTMLButtonElement>(null);
  const restoreRecipeFocusRef = useRef(false);
  const sizes = options?.sizes ?? [];
  const selectedSize = matchingSize(sizes, values.width, values.height);
  const toggleSettings = (group: SettingsGroup) => {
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
      for (const group of SETTINGS_GROUPS) {
        if (SETTINGS_FIELDS[group].some((field) => errors[field])) {
          next.add(group);
        }
      }
      return next;
    });
  };

  useEffect(() => {
    onDraftChange?.({
      values: { ...overridesRef.current },
      templateId: selectedTemplateId,
    });
  }, [values, selectedTemplateId, onDraftChange]);

  useEffect(() => onDraftFlush, [onDraftFlush]);

  useEffect(() => {
    if (templateEditorOpen) {
      recipeNameRef.current?.focus();
      recipeNameRef.current?.select();
    } else if (restoreRecipeFocusRef.current) {
      restoreRecipeFocusRef.current = false;
      saveRecipeRef.current?.focus({ preventScroll: true });
    }
  }, [templateEditorOpen]);

  useEffect(() => {
    const controller = new AbortController();
    api
      .defaults(controller.signal)
      .then((response) => {
        setConfigurationError(null);
        setDefaults(response);
        setOptions(response.options);
        setValues((current) => ({
          ...formFromDefaults(current, response),
          ...overridesRef.current,
        }));
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          setConfigurationError(
            `Could not load Studio configuration: ${errorMessage(error)}`,
          );
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api
      .templates(controller.signal)
      .then((response) => setTemplates(response.templates))
      .catch((error) => {
        if (!controller.signal.aborted) {
          onNotify({
            key: "studio:templates",
            tone: "error",
            title: "Could not load recipes",
            description: errorMessage(error),
          });
        }
      });
    return () => controller.abort();
  }, [onNotify]);

  useEffect(() => {
    if (!initialRemix) {
      return;
    }
    onRemixHandled?.(initialRemix.token);
    const frame = window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLTextAreaElement>("#prompt")
        ?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [initialRemix, onRemixHandled]);

  const displayedError = (field: GenerationField): string | undefined => {
    if (!attempted && !touched.has(field)) {
      return undefined;
    }
    return validation.errors[field];
  };

  const setField = useCallback(<K extends keyof GenerationFormValues>(
    field: K,
    value: GenerationFormValues[K],
  ) => {
    overridesRef.current = { ...overridesRef.current, [field]: value };
    setValues((current) => ({ ...current, [field]: value }));
    setSubmitError(null);
  }, []);

  const prefillNegativePrompt = useCallback(() => {
    if (
      defaults &&
      !values.negativePrompt &&
      overridesRef.current.negativePrompt === undefined
    ) {
      setField("negativePrompt", NEGATIVE_PROMPT_SUGGESTION);
    }
  }, [defaults, values.negativePrompt, setField]);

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
    const validationError = descriptionImageError(file);
    if (validationError) {
      descriptionRequestRef.current += 1;
      setDescriptionDialog({
        open: true,
        file: null,
        description: "",
        loading: false,
        error: validationError,
        image: null,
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
      image: null,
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
        image: response.image,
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

  const handleNegativePromptPaste = (event: ClipboardEvent<HTMLInputElement>) => {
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
      image: null,
    });
    window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLTextAreaElement>("#prompt")
        ?.focus();
    });
  };

  const selectSize = (key: string) => {
    const preset = sizes.find(
      (option) => sizeKey(option.width, option.height) === key,
    );
    if (!preset) return;
    overridesRef.current = {
      ...overridesRef.current,
      width: String(preset.width),
      height: String(preset.height),
    };
    setValues((current) => ({
      ...current,
      width: String(preset.width),
      height: String(preset.height),
    }));
    setSubmitError(null);
  };

  const setLoras = (
    update: (stack: LoraSelection[]) => LoraSelection[],
  ) => {
    setValues((current) => {
      const loras = update(current.loras ?? []);
      overridesRef.current = { ...overridesRef.current, loras };
      return { ...current, loras };
    });
    setSubmitError(null);
  };

  const stack = values.loras;
  const unusedLoras = (options?.loras ?? []).filter(
    (name) => !stack.some((entry) => entry.name === name),
  );

  const resetToDefaults = () => {
    if (!defaults) {
      return;
    }
    overridesRef.current = { prompt: values.prompt, seed: values.seed };
    setValues((current) => formFromDefaults(current, defaults));
    setSubmitError(null);
  };

  const selectedTemplate =
    templates.find((template) => template.id === selectedTemplateId) ?? null;
  const selectedTemplateForm = selectedTemplate
    ? formFromTemplate(INITIAL_GENERATION_FORM, selectedTemplate)
    : null;
  const templateDirty =
    selectedTemplateForm !== null &&
    JSON.stringify(selectedTemplateForm) !== JSON.stringify(values);

  const revealSettingsErrors = () => {
    setAttempted(true);
    revealInvalidSettings(settingsValidation.errors);
    window.requestAnimationFrame(() => {
      formRef.current
        ?.querySelector<HTMLElement>('[aria-invalid="true"]')
        ?.focus();
    });
  };

  const templateDraft = (
    name: string,
    description: string,
  ): GenerationTemplateDraft | null => {
    if (!settingsValidation.settings) {
      revealSettingsErrors();
      return null;
    }
    return {
      name,
      description,
      prompt: values.prompt.trim(),
      ...settingsValidation.settings,
    };
  };

  const selectTemplate = (templateId: string) => {
    if (templateBusy) return;
    setSelectedTemplateId(templateId);
    setConfirmingTemplateAction(null);
    setTemplateError(null);
    const template = templates.find((item) => item.id === templateId);
    if (!template) {
      return;
    }
    const next = formFromTemplate(values, template);
    overridesRef.current = next;
    setValues(next);
    setTouched(new Set());
    setAttempted(false);
  };

  const createTemplate = async (name: string, description: string) => {
    const draft = templateDraft(name, description);
    if (!draft) {
      return;
    }
    setTemplateBusy(true);
    setTemplateError(null);
    try {
      const response = await api.createTemplate(draft);
      overridesRef.current = { ...values, ...overridesRef.current };
      setTemplates((current) =>
        [...current, response.template].sort((left, right) =>
          left.name.localeCompare(right.name),
        ),
      );
      setSelectedTemplateId(response.template.id);
      restoreRecipeFocusRef.current = true;
      setTemplateEditorOpen(false);
      setTemplateName("");
      setTemplateDescription("");
      onNotify({
        tone: "success",
        title: "Recipe saved",
        description: `${response.template.name} is ready to reuse.`,
      });
    } catch (error) {
      setTemplateError(errorMessage(error));
    } finally {
      setTemplateBusy(false);
    }
  };

  const saveTemplateOnEnter = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Enter" || event.nativeEvent.isComposing) {
      return;
    }
    event.preventDefault();
    if (templateBusy || !templateName.trim()) {
      return;
    }
    void createTemplate(
      templateName.trim(),
      templateDescription.trim(),
    );
  };

  const closeTemplateEditor = () => {
    restoreRecipeFocusRef.current = true;
    setTemplateEditorOpen(false);
    setTemplateError(null);
  };

  const updateTemplate = async () => {
    if (!selectedTemplate) {
      return;
    }
    const draft = templateDraft(
      selectedTemplate.name,
      selectedTemplate.description,
    );
    if (!draft) {
      return;
    }
    setTemplateBusy(true);
    try {
      const response = await api.updateTemplate(selectedTemplate.id, draft);
      setTemplates((current) =>
        current.map((item) =>
          item.id === response.template.id ? response.template : item,
        ),
      );
      onNotify({
        tone: "success",
        title: "Recipe updated",
        description: `${response.template.name} now matches the canvas.`,
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: "Could not update recipe",
        description: errorMessage(error),
      });
    } finally {
      setTemplateBusy(false);
    }
  };

  const deleteTemplate = async () => {
    if (!selectedTemplate) {
      return;
    }
    setTemplateBusy(true);
    try {
      await api.deleteTemplate(selectedTemplate.id);
      setTemplates((current) =>
        current.filter((item) => item.id !== selectedTemplate.id),
      );
      setSelectedTemplateId("");
      setConfirmingTemplateAction(null);
      onNotify({
        tone: "success",
        title: "Recipe deleted",
        description: `${selectedTemplate.name} was removed.`,
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: "Could not delete recipe",
        description: errorMessage(error),
      });
    } finally {
      setTemplateBusy(false);
    }
  };

  const applyAsDefaults = async () => {
    if (!settingsValidation.settings) {
      revealSettingsErrors();
      setConfirmingTemplateAction(null);
      return;
    }
    setTemplateBusy(true);
    try {
      const response = await api.applyDefaults(settingsValidation.settings);
      setDefaults(response);
      setOptions(response.options);
      setConfirmingTemplateAction(null);
      onNotify({
        tone: "success",
        title: "Generation defaults updated",
        description:
          "New jobs and source renders now use these settings. A TOML backup was created.",
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: "Could not update defaults",
        description: errorMessage(error),
      });
    } finally {
      setTemplateBusy(false);
    }
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setAttempted(true);
    setSubmitError(null);
    const nextValidation = validateGenerationForm(values);
    if (!nextValidation.payload) {
      revealInvalidSettings(nextValidation.errors);
      window.requestAnimationFrame(() => {
        const invalid = formRef.current?.querySelector<HTMLElement>(
          '[aria-invalid="true"]',
        );
        invalid?.focus();
      });
      return;
    }

    setSubmitting(true);
    try {
      const response = await api.submitJob(nextValidation.payload);
      onNotify({
        tone: "success",
        title: "Queued for generation",
        description: "You will be notified the moment it is ready.",
      });
      onAccepted(response.job);
    } catch (error) {
      const message = errorMessage(error);
      setSubmitError(message);
      onNotify({
        tone: "error",
        title: "Could not queue that prompt",
        description: message,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const dimensionsError =
    displayedError("dimensions") ??
    displayedError("width") ??
    displayedError("height");
  const promptError = displayedError("prompt");
  const serviceWarning = statusError
    ? "The local service is unreachable. Prompts cannot be queued right now."
    : status && !status.ready && status.state !== "running"
      ? "The service is not ready yet. Prompts will queue until it recovers."
      : null;
  const stepsValue = clampSteps(Number(values.steps) || DEFAULT_COMPOSER_STEPS);
  const stepsHint =
    stepsValue === DEFAULT_COMPOSER_STEPS
      ? "8 is the tuned default for this pipeline."
      : stepsValue < DEFAULT_COMPOSER_STEPS
        ? "Fewer steps render sooner with looser detail."
        : "More steps sharpen detail and take longer.";
  const sizeHint = selectedSize
    ? `${selectedSize.width} × ${selectedSize.height} · the long side is always 2048.`
    : values.width && values.height
      ? `${values.width} × ${values.height} · carried over from a remix.`
      : sizes.length > 0
        ? "Pick a framing; the long side is always 2048."
        : undefined;
  // A remix can carry a size this deployment no longer offers, so it gets an
  // entry of its own rather than leaving the control looking unset.
  const sizeChoices = useMemo(() => {
    // The glyph carries the framing's shape, so the descriptive word it used
    // to spell out ("Widescreen", "Tall Portrait") is redundant.
    const listed = sizes.map((preset) => ({
      value: sizeKey(preset.width, preset.height),
      label: preset.ratio,
      hint: `${preset.width} × ${preset.height}`,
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
        label: "Custom",
        hint: `${values.width} × ${values.height}`,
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
  }, [selectedSize, sizes, values.height, values.width]);
  // The seed is no longer an input: new work is always random, and only a
  // remix can pin one, which is worth saying out loud.
  const modelChoices = options?.models ?? [];
  const modelHint = options
    ? `${modelChoices.length} checkpoint${
        modelChoices.length === 1 ? "" : "s"
      } in the model library.`
    : "Filename or model ID only; paths are not accepted.";
  const loraHint =
    stack.length >= MAX_LORAS
      ? `Stack full at ${MAX_LORAS} adapters.`
      : "Adapters are blended in listed order.";
  const pinnedSeed =
    values.seed && values.seed !== "random" ? values.seed : null;
  const dirty =
    defaults !== null &&
    JSON.stringify(formFromDefaults(values, defaults)) !==
      JSON.stringify(values);
  const loraSummary = `${stack.length} LoRA${stack.length === 1 ? "" : "s"}`;
  const guidanceSummary = values.negativeGuidanceStrength === ""
    ? "Loading guidance"
    : Number(values.negativeGuidanceStrength) > 0
      ? `Negative guidance ${values.negativeGuidanceStrength}`
      : "Negative guidance off";

  return (
    <div className="view create-view">
      <h1 className="sr-only">Studio</h1>
      <form
        className="composer"
        onSubmit={handleSubmit}
        noValidate
        ref={formRef}
      >
        <section
          className={`recipe-bar${templateEditorOpen ? " is-editing" : ""}`}
          aria-label="Generation recipes"
        >
          <div className="recipe-bar__identity">
            <span className="recipe-bar__mark">
              <BookmarkPlus size={17} aria-hidden="true" />
            </span>
            <div>
              <label htmlFor={templateEditorOpen ? "recipe-name" : "generation-recipe"}>Recipe</label>
            </div>
          </div>
          {!templateEditorOpen && <>
          <div className="recipe-bar__picker">
            <Select
              id="generation-recipe"
              compact
              disabled={templateBusy}
              value={selectedTemplateId}
              onChange={selectTemplate}
              placeholder="Custom settings"
              options={[
                { value: "", label: "Custom settings" },
                ...templates.map((template) => ({
                  value: template.id,
                  label: template.name,
                  hint: template.description || "Saved recipe",
                })),
              ]}
            />
            {selectedTemplate && (
              <span
                className={`recipe-bar__state ${
                  templateDirty ? "is-dirty" : ""
                }`}
              >
                {templateDirty ? "Modified" : "Saved"}
              </span>
            )}
          </div>
          <div className="recipe-bar__actions">
            {confirmingTemplateAction === "delete" && selectedTemplate ? (
              <div className="recipe-bar__confirm" role="alert">
                <span>Delete {selectedTemplate.name}?</span>
                <button
                  type="button"
                  className="button button--danger button--small"
                  onClick={deleteTemplate}
                  disabled={templateBusy}
                >
                  Delete
                </button>
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setConfirmingTemplateAction(null)}
                >
                  Cancel
                </button>
              </div>
            ) : confirmingTemplateAction === "defaults" ? (
              <div className="recipe-bar__confirm" role="alert">
                <span>Use these settings for every future render?</span>
                <button
                  type="button"
                  className="button button--primary button--small"
                  onClick={applyAsDefaults}
                  disabled={templateBusy}
                >
                  Apply
                </button>
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setConfirmingTemplateAction(null)}
                >
                  Cancel
                </button>
              </div>
            ) : (
              <>
                {selectedTemplate && templateDirty && (
                  <button
                    type="button"
                    className="button button--secondary button--small"
                    onClick={updateTemplate}
                    disabled={templateBusy || !templateDirty}
                  >
                    <Save size={15} aria-hidden="true" />
                    Update
                  </button>
                )}
                <button
                  type="button"
                  className="button button--secondary button--small"
                  ref={saveRecipeRef}
                  onClick={() => {
                    setTemplateError(null);
                    setTemplateName(
                      selectedTemplate ? `${selectedTemplate.name.slice(0, 75)} copy` : "",
                    );
                    setTemplateDescription(selectedTemplate?.description ?? "");
                    setTemplateDescriptionOpen(Boolean(selectedTemplate?.description));
                    setTemplateEditorOpen(true);
                    setConfirmingTemplateAction(null);
                  }}
                  disabled={templateBusy}
                >
                  <BookmarkPlus size={15} aria-hidden="true" />
                  Save as
                </button>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() => setConfirmingTemplateAction("defaults")}
                  disabled={templateBusy}
                >
                  <Check size={15} aria-hidden="true" />
                  Make default
                </button>
                {selectedTemplate && (
                  <button
                    type="button"
                    className="icon-button recipe-bar__delete"
                    onClick={() => setConfirmingTemplateAction("delete")}
                    disabled={templateBusy}
                    aria-label={`Delete ${selectedTemplate.name}`}
                  >
                    <Trash2 size={16} aria-hidden="true" />
                  </button>
                )}
              </>
            )}
          </div>
          </>}
          {templateEditorOpen && (
            <div
              className="recipe-bar__editor"
              role="group"
              aria-label="Save recipe"
              onKeyDown={(event) => {
                if (
                  event.key === "Escape" &&
                  !event.nativeEvent.isComposing &&
                  !templateBusy
                ) {
                  event.preventDefault();
                  event.stopPropagation();
                  closeTemplateEditor();
                }
              }}
            >
              <label className="recipe-bar__editor-field">
                <span className="sr-only">Recipe name</span>
                <input
                  id="recipe-name"
                  ref={recipeNameRef}
                  value={templateName}
                  maxLength={80}
                  onChange={(event) => {
                    setTemplateName(event.target.value);
                    setTemplateError(null);
                  }}
                  onKeyDown={saveTemplateOnEnter}
                  placeholder="Recipe name"
                  disabled={templateBusy}
                  aria-invalid={Boolean(templateError)}
                  aria-describedby={templateError ? "recipe-save-error" : undefined}
                  required
                />
              </label>
              <div className="recipe-bar__editor-actions">
                <button
                  type="button"
                  className="text-button"
                  disabled={templateBusy}
                  aria-expanded={templateDescriptionOpen}
                  aria-controls="recipe-description"
                  onClick={() => setTemplateDescriptionOpen((open) => !open)}
                >
                  Description
                </button>
                <button
                  type="button"
                  className="button button--primary button--small"
                  disabled={templateBusy || !templateName.trim()}
                  onClick={() =>
                    void createTemplate(
                      templateName.trim(),
                      templateDescription.trim(),
                    )
                  }
                >
                  {templateBusy && (
                    <LoaderCircle className="spin" size={15} aria-hidden="true" />
                  )}
                  {templateBusy ? "Saving…" : "Save recipe"}
                </button>
                <button
                  type="button"
                  className="text-button"
                  disabled={templateBusy}
                  onClick={closeTemplateEditor}
                >
                  Cancel
                </button>
              </div>
              {templateDescriptionOpen && (
                <label className="recipe-bar__editor-field recipe-bar__description">
                  <span className="sr-only">Description</span>
                  <input
                    id="recipe-description"
                    value={templateDescription}
                    maxLength={280}
                    disabled={templateBusy}
                    onChange={(event) => setTemplateDescription(event.target.value)}
                    onKeyDown={saveTemplateOnEnter}
                    placeholder="Description (optional)"
                  />
                </label>
              )}
              {templateError && (
                <p className="recipe-bar__editor-error" id="recipe-save-error" role="alert">
                  {templateError}
                </p>
              )}
            </div>
          )}
        </section>

        <section className="composer__canvas">
          {initialRemix && (
            <div className="composer__remix" role="status">
              <Sparkles size={17} aria-hidden="true" />
              <div>
                <strong>Remixing {fileName(initialRemix.source)}</strong>
              </div>
            </div>
          )}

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
                    ?.querySelector<HTMLButtonElement>(".field__label-action")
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

          <Field
            id="prompt"
            label="Prompt"
            error={promptError}
            className="field--grow"
            action={
              <button
                type="button"
                className="field__label-action"
                aria-expanded={descriptionDialog.open}
                aria-controls="image-description"
                onClick={() =>
                  setDescriptionDialog((current) => ({
                    ...current,
                    open: true,
                  }))
                }
              >
                {descriptionDialog.loading ? (
                  <LoaderCircle className="spin" size={14} aria-hidden="true" />
                ) : (
                  <ImagePlus size={14} aria-hidden="true" />
                )}
                {descriptionDialog.loading
                  ? "Describing…"
                  : "Describe image"}
              </button>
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
                placeholder="A cinematic editorial portrait, soft window light, tactile fabrics, quiet confidence..."
                aria-invalid={Boolean(promptError)}
                aria-describedby={controlDescription(
                  "prompt",
                  promptError,
                )}
                autoFocus
              />
              <span className="prompt-input__count" aria-hidden="true">
                {values.prompt.length.toLocaleString()}
              </span>
            </div>
          </Field>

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
                  "Review the highlighted fields before generating."}
              </span>
            </div>
          ) : null}

          <footer className="composer__footer">
            <div className="composer__submit">
              {dirty && (
                <button
                  type="button"
                  className="text-button"
                  onClick={resetToDefaults}
                >
                  <RotateCcw size={13} aria-hidden="true" />
                  Reset settings
                </button>
              )}
              <button
                type="submit"
                className="button button--primary button--generate"
                disabled={submitting || defaults === null}
              >
                {submitting ? (
                  <LoaderCircle className="spin" size={17} aria-hidden="true" />
                ) : (
                  <Sparkles size={17} aria-hidden="true" />
                )}
                {submitting ? "Submitting…" : "Generate"}
              </button>
            </div>
          </footer>
        </section>

        <aside className="composer__rail" aria-label="Generation settings">
          <div className="inspector-heading">
            <h2>Configuration</h2>
            <button
              type="button"
              className="advanced__toggle"
              onClick={() =>
                setOpenSettings(new Set(advancedOpen ? [] : SETTINGS_GROUPS))
              }
              aria-expanded={advancedOpen}
              aria-controls="advanced-controls"
            >
              {advancedOpen ? "Collapse all" : "Expand all"}
            </button>
          </div>
          <div className="composer__rail-scroll">
            <div className="essential-controls">
            <Field
              id="size-preset"
              label="Framing"
              inline
              error={dimensionsError}
              hint={sizeHint}
            >
              {sizeChoices.length > 0 ? (
                <Select
                  id="size-preset"
                  compact
                  describedBy={controlDescription(
                    "size-preset", dimensionsError, sizeHint,
                  )}
                  value={sizeKey(values.width, values.height)}
                  onChange={selectSize}
                  options={sizeChoices}
                  placeholder="Choose framing"
                  invalid={Boolean(dimensionsError)}
                />
              ) : (
                <p className="field__hint">
                  This service does not publish framings; the configured size
                  is used.
                </p>
              )}
            </Field>

            <Field
              id="steps"
              label="Steps"
              error={displayedError("steps")}
              hint={stepsHint}
              action={<span className="field__readout">{stepsValue}</span>}
            >
              <input
                id="steps"
                className="slider"
                type="range"
                min={MIN_COMPOSER_STEPS}
                max={MAX_COMPOSER_STEPS}
                step={1}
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
                <span>{MIN_COMPOSER_STEPS}</span>
                <span>Faster · Finer</span>
                <span>{MAX_COMPOSER_STEPS}</span>
              </div>
            </Field>

            {pinnedSeed && (
              <p className="seed-note" role="status">
                <Dices size={15} aria-hidden="true" />
                <span>Seed {pinnedSeed} restored from the source.</span>
                <button type="button" onClick={() => setField("seed", "random")}>
                  Randomize
                </button>
              </p>
            )}
            </div>

            <div id="advanced-controls">
              <SettingsSection
                id="settings-model"
                title="Model & adapters"
                summary={`${values.model.replace(/\.[^.]+$/, "") || "Service checkpoint"} · ${loraSummary}`}
                open={openSettings.has("model")}
                onToggle={() => toggleSettings("model")}
              >
                <div className="advanced-grid">
                  <Field
                    id="model"
                    label="Model"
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
                          "model", displayedError("model"), modelHint,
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
                      <p className="field__hint">Loading checkpoints…</p>
                    )}
                  </Field>

                  <Field
                    id="lora-stack"
                    label="LoRA stack"
                    optional
                    error={displayedError("loras")}
                    hint={loraHint}
                    className="field--wide"
                  >
                    <div
                      className="lora-stack"
                      id="lora-stack"
                      tabIndex={-1}
                      aria-invalid={Boolean(displayedError("loras"))}
                      aria-describedby={controlDescription(
                        "lora-stack", displayedError("loras"), loraHint,
                      )}
                    >
                      {stack.length === 0 && (
                        <p className="lora-stack__empty">
                          No adapters — the base checkpoint renders on its own.
                        </p>
                      )}
                      {stack.map((entry, index) => (
                        <div className="lora-row" key={entry.name}>
                          <div className="lora-row__head">
                            <span
                              className="lora-row__name"
                              title={entry.name}
                            >
                              {entry.name.replace(/\.[^.]+$/, "")}
                            </span>
                            <span className="lora-row__strength">
                              {entry.strength.toFixed(2)}
                            </span>
                            <Tooltip
                              label={`Remove ${entry.name}`}
                              placement="left"
                            >
                              <button
                                type="button"
                                className="icon-button icon-button--quiet icon-button--danger"
                                aria-label={`Remove ${entry.name}`}
                                onClick={() =>
                                  setLoras((current) =>
                                    current.filter((_, at) => at !== index),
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
                            min={-MAX_LORA_STRENGTH}
                            max={MAX_LORA_STRENGTH}
                            step={0.05}
                            value={entry.strength}
                            aria-label={`${entry.name} strength`}
                            onChange={(event) => {
                              const strength = Number(event.target.value);
                              setLoras((current) =>
                                current.map((item, at) =>
                                  at === index ? { ...item, strength } : item,
                                ),
                              );
                            }}
                          />
                        </div>
                      ))}
                      {unusedLoras.length > 0 &&
                        stack.length < MAX_LORAS && (
                          <Select
                            id="lora-add"
                            compact
                            ariaLabel="Add a LoRA"
                            value=""
                            placeholder="Add a LoRA…"
                            onChange={(name) =>
                              setLoras((current) => [
                                ...current,
                                { name, strength: 0.5 },
                              ])
                            }
                            options={unusedLoras.map((name) => ({
                              value: name,
                              label: name.replace(/\.[^.]+$/, ""),
                              hint: /\.[^.]+$/.exec(name)?.[0],
                            }))}
                          />
                        )}
                    </div>
                  </Field>
                </div>
              </SettingsSection>

              <SettingsSection
                id="settings-guidance"
                title="Prompt guidance"
                summary={`${values.negativePrompt.trim() ? `${values.negativePrompt.trim()} · ` : ""}CFG ${values.cfg || "loading"} · ${guidanceSummary}`}
                open={openSettings.has("guidance")}
                onToggle={() => toggleSettings("guidance")}
              >
                  <fieldset className="control-group field--wide">
                    <legend>
                      Negative prompt
                      <Tooltip
                        label="What to steer away from, and how hard. The prompt is only applied when CFG is above 1 or negative guidance has a strength."
                        placement="top"
                      >
                        <button
                          type="button"
                          className="field__info"
                          aria-label="About negative prompting"
                        >
                          <Info size={13} aria-hidden="true" />
                        </button>
                      </Tooltip>
                    </legend>
                    <div className="advanced-grid">
                  <Field
                    id="negative-prompt"
                    label="Prompt"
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
                      placeholder={NEGATIVE_PROMPT_SUGGESTION}
                      aria-invalid={Boolean(
                        displayedError("negativePrompt"),
                      )}
                      aria-describedby={controlDescription(
                        "negative-prompt",
                        displayedError("negativePrompt"),
                      )}
                    />
                  </Field>

                  <Field
                    id="cfg"
                    label="CFG"
                    inline
                    error={displayedError("cfg")}
                    hint="Must be 1 when negative guidance is enabled."
                  >
                    <input
                      id="cfg"
                      type="number"
                      inputMode="decimal"
                      min="0.01"
                      step="0.1"
                      value={values.cfg}
                      onChange={(event) => setField("cfg", event.target.value)}
                      onBlur={() => touch("cfg")}
                      placeholder="Required"
                      aria-invalid={Boolean(displayedError("cfg"))}
                      aria-describedby={controlDescription(
                        "cfg",
                        displayedError("cfg"),
                        "Must be 1 when negative guidance is enabled.",
                      )}
                    />
                  </Field>

                  <Field
                    id="negative-guidance-strength"
                    label="Strength"
                    inline
                    error={displayedError("negativeGuidanceStrength")}
                    hint="Negative guidance strength, 0–1. Values above zero require a negative prompt."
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
                      placeholder="Required"
                      aria-invalid={Boolean(
                        displayedError("negativeGuidanceStrength"),
                      )}
                      aria-describedby={controlDescription(
                        "negative-guidance-strength",
                        displayedError("negativeGuidanceStrength"),
                        "Range 0–1. Values above zero require a negative prompt.",
                      )}
                    />
                  </Field>

                  <Field
                    id="negative-guidance-steps"
                    label="Lead steps"
                    inline
                    error={displayedError("negativeGuidanceSteps")}
                    hint="How many leading sampling steps evaluate negative guidance."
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
                      placeholder="Required"
                      aria-invalid={Boolean(
                        displayedError("negativeGuidanceSteps"),
                      )}
                      aria-describedby={controlDescription(
                        "negative-guidance-steps",
                        displayedError("negativeGuidanceSteps"),
                        "How many leading sampling steps evaluate negative guidance.",
                      )}
                    />
                  </Field>

                    </div>
                  </fieldset>
              </SettingsSection>

              <SettingsSection
                id="settings-output"
                title="Sampling & output"
                summary={`${values.sampler || "Loading sampler"} / ${values.scheduler || "loading schedule"} · Review ${values.anatomyReview ? "on" : "off"}`}
                open={openSettings.has("output")}
                onToggle={() => toggleSettings("output")}
              >
                <div className="advanced-grid">
                  <Field id="sampler" label="Sampler" inline>
                    <Select
                      id="sampler"
                      compact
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

                  <Field id="scheduler" label="Scheduler" inline>
                    <Select
                      id="scheduler"
                      compact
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
                    id="anatomy-review"
                    label="Anatomy review"
                    inline
                    optional
                    hint="Screens the base render with the vision model and retries with a new seed, or aborts, when anatomy is clearly broken."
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
                        aria-describedby={controlDescription(
                          "anatomy-review",
                          undefined,
                          "Screens the base render with the vision model and retries with a new seed, or aborts, when anatomy is clearly broken.",
                        )}
                      />
                      <span>{values.anatomyReview ? "On" : "Off"}</span>
                    </label>
                  </Field>

                  <Field
                    id="output-subdir"
                    label="Output folder"
                    inline
                    optional
                    error={displayedError("outputSubdir")}
                    hint="Relative to the configured job output directory."
                    className="field--wide"
                  >
                    <input
                      id="output-subdir"
                      type="text"
                      value={values.outputSubdir}
                      onChange={(event) =>
                        setField("outputSubdir", event.target.value)
                      }
                      onBlur={() => touch("outputSubdir")}
                      placeholder="campaign/concept-a"
                      spellCheck={false}
                      aria-invalid={Boolean(displayedError("outputSubdir"))}
                      aria-describedby={controlDescription(
                        "output-subdir",
                        displayedError("outputSubdir"),
                        "Relative to the configured job output directory.",
                      )}
                    />
                  </Field>
                </div>
              </SettingsSection>
            </div>
          </div>
        </aside>
      </form>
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
    previous.onAccepted === next.onAccepted &&
    previous.onNotify === next.onNotify,
);
