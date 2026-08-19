import {
  ChevronDown,
  CircleAlert,
  Dices,
  LoaderCircle,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import {
  memo,
  type FormEvent,
  type ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { Select } from "../components/Select";
import { Tooltip } from "../components/Tooltip";
import type { NotificationInput } from "../hooks/useNotifications";
import { api, errorMessage } from "../lib/api";
import {
  INITIAL_GENERATION_FORM,
  SCHEDULERS,
  SAMPLERS,
  type GenerationErrors,
  type GenerationField,
  type GenerationFormValues,
  validateGenerationForm,
} from "../lib/generation";
import type { GenerationDefaults, Job, ServiceStatus } from "../types/api";

interface CreateViewProps {
  status: ServiceStatus | null;
  statusError: unknown;
  onAccepted: (job: Job) => void;
  onNotify: (input: NotificationInput) => void;
}

interface FieldProps {
  id: string;
  label: string;
  error?: string;
  hint?: string;
  optional?: boolean;
  children: ReactNode;
  className?: string;
}

interface SizePreset {
  value: string;
  label: string;
  width: string;
  height: string;
}

const SIZE_PRESETS: SizePreset[] = [
  { value: "square", label: "Square", width: "1024", height: "1024" },
  { value: "portrait", label: "Portrait", width: "896", height: "1152" },
  { value: "landscape", label: "Landscape", width: "1152", height: "896" },
  { value: "wide", label: "Wide", width: "1344", height: "768" },
];

function sizePresets(defaults: GenerationDefaults | null): SizePreset[] {
  const presets = [...SIZE_PRESETS];
  if (defaults) {
    presets.unshift({
      value: "default",
      label: "Service default",
      width: String(defaults.params.width),
      height: String(defaults.params.height),
    });
  }
  return presets;
}

function presetFor(presets: SizePreset[], width: string, height: string) {
  if (!width && !height) {
    return "custom";
  }
  return (
    presets.find(
      (preset) => preset.width === width && preset.height === height,
    )?.value ?? "custom"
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
    steps: String(params.steps),
    model: params.model,
    negativePrompt: params.negative_prompt,
    cfg: String(params.cfg),
    sampler: (SAMPLERS as readonly string[]).includes(params.sampler)
      ? (params.sampler as GenerationFormValues["sampler"])
      : "",
    scheduler: (SCHEDULERS as readonly string[]).includes(params.scheduler)
      ? (params.scheduler as GenerationFormValues["scheduler"])
      : "",
    negativeGuidanceStrength: String(params.negative_guidance_strength),
    negativeGuidanceSteps: String(params.negative_guidance_steps),
    anatomyReview: params.anatomy_review,
    outputSubdir: defaults.output.subdir,
  };
}

const ADVANCED_FIELDS = new Set<GenerationField>([
  "model",
  "negativePrompt",
  "cfg",
  "sampler",
  "scheduler",
  "negativeGuidanceStrength",
  "negativeGuidanceSteps",
  "anatomyReview",
  "outputSubdir",
]);

function Field({
  id,
  label,
  error,
  hint,
  optional = false,
  children,
  className = "",
}: FieldProps) {
  return (
    <div className={`field ${error ? "field--error" : ""} ${className}`}>
      <div className="field__label-row">
        <label htmlFor={id}>{label}</label>
        {optional && <span>Optional</span>}
      </div>
      {children}
      {error ? (
        <p className="field__error" id={`${id}-error`}>
          <CircleAlert size={14} aria-hidden="true" />
          {error}
        </p>
      ) : hint ? (
        <p className="field__hint" id={`${id}-hint`}>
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
  onAccepted,
  onNotify,
}: CreateViewProps) {
  const [values, setValues] = useState<GenerationFormValues>(
    INITIAL_GENERATION_FORM,
  );
  const [defaults, setDefaults] = useState<GenerationDefaults | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [attempted, setAttempted] = useState(false);
  const [touched, setTouched] = useState<Set<GenerationField>>(new Set());
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const validation = useMemo(() => validateGenerationForm(values), [values]);
  const formRef = useRef<HTMLFormElement>(null);
  const presets = useMemo(() => sizePresets(defaults), [defaults]);
  const sizePreset = presetFor(presets, values.width, values.height);

  useEffect(() => {
    const controller = new AbortController();
    api
      .defaults(controller.signal)
      .then((response) => {
        setDefaults(response);
        setValues((current) =>
          current === INITIAL_GENERATION_FORM
            ? formFromDefaults(current, response)
            : current,
        );
      })
      .catch(() => {
        // An older service has no defaults endpoint; blank fields still
        // inherit whatever the service is configured with.
      });
    return () => controller.abort();
  }, []);

  const displayedError = (field: GenerationField): string | undefined => {
    if (!attempted && !touched.has(field)) {
      return undefined;
    }
    return validation.errors[field];
  };

  const setField = <K extends keyof GenerationFormValues>(
    field: K,
    value: GenerationFormValues[K],
  ) => {
    setValues((current) => ({ ...current, [field]: value }));
    setSubmitError(null);
  };

  const touch = (field: GenerationField) => {
    setTouched((current) => {
      const next = new Set(current);
      next.add(field);
      return next;
    });
  };

  const handlePreset = (value: string) => {
    const selected = presets.find((preset) => preset.value === value);
    if (!selected) {
      return;
    }
    setValues((current) => ({
      ...current,
      width: selected.width,
      height: selected.height,
    }));
    setSubmitError(null);
  };

  const resetToDefaults = () => {
    if (!defaults) {
      return;
    }
    setValues((current) => formFromDefaults(current, defaults));
    setSubmitError(null);
  };

  const advancedHasErrors = (errors: GenerationErrors) =>
    Object.keys(errors).some((field) =>
      ADVANCED_FIELDS.has(field as GenerationField),
    );

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setAttempted(true);
    setSubmitError(null);
    const nextValidation = validateGenerationForm(values);
    if (!nextValidation.payload) {
      if (advancedHasErrors(nextValidation.errors)) {
        setAdvancedOpen(true);
      }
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
  const stepsHint = defaults
    ? "Prefilled from the service. Clear to inherit at render time."
    : "Leave blank to inherit the service default.";
  const dirty =
    defaults !== null &&
    JSON.stringify(formFromDefaults(values, defaults)) !==
      JSON.stringify(values);
  const seedHint = "Use “random”, leave blank to inherit, or enter a uint64.";

  return (
    <div className="view create-view">
      <form
        className="composer"
        onSubmit={handleSubmit}
        noValidate
        ref={formRef}
      >
        <section className="composer__canvas panel">
          <header className="composer__head">
            <p className="eyebrow">Local image generation</p>
            <h1>
              Turn an idea into <span>something tangible.</span>
            </h1>
          </header>

          <Field
            id="prompt"
            label="Describe your image"
            error={promptError}
            className="field--grow"
          >
            <div className="prompt-input">
              <textarea
                id="prompt"
                name="prompt"
                rows={4}
                value={values.prompt}
                onChange={(event) => setField("prompt", event.target.value)}
                onBlur={() => touch("prompt")}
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

          {(attempted && !validation.payload) || submitError ? (
            <div className="composer__error-summary" role="alert">
              <CircleAlert size={17} aria-hidden="true" />
              <span>
                {submitError ??
                  "Review the highlighted fields before generating."}
              </span>
            </div>
          ) : null}

          <div className="composer__footer">
            <p>
              Images stay local.{" "}
              {dirty ? (
                <button
                  type="button"
                  className="text-button"
                  onClick={resetToDefaults}
                >
                  <RotateCcw size={13} aria-hidden="true" />
                  Reset to service defaults
                </button>
              ) : defaults ? (
                "Settings match the service defaults."
              ) : (
                "Blank settings inherit service defaults."
              )}
            </p>
            <button
              type="submit"
              className="button button--primary button--generate"
              disabled={submitting}
            >
              {submitting ? (
                <LoaderCircle className="spin" size={18} aria-hidden="true" />
              ) : (
                <Sparkles size={18} aria-hidden="true" />
              )}
              {submitting ? "Submitting…" : "Generate"}
            </button>
          </div>
        </section>

        <aside className="composer__rail panel">
          <div className="composer__rail-scroll">
            <div className="essential-controls">
            <Field id="size-preset" label="Size preset">
              <Select
                id="size-preset"
                value={sizePreset}
                onChange={handlePreset}
                options={[
                  ...presets.map((preset) => ({
                    value: preset.value,
                    label: preset.label,
                    hint: `${preset.width} × ${preset.height}`,
                  })),
                  { value: "custom", label: "Custom" },
                ]}
              />
            </Field>

            <div className="dimension-fields">
              <Field
                id="width"
                label="Width"
                error={dimensionsError}
                className="field--dimension"
              >
                <div className="input-suffix">
                  <input
                    id="width"
                    type="number"
                    inputMode="numeric"
                    min="8"
                    max="4096"
                    step="8"
                    value={values.width}
                    onChange={(event) =>
                      setField("width", event.target.value)
                    }
                    onBlur={() => {
                      touch("width");
                      touch("dimensions");
                    }}
                    placeholder="Inherit"
                    aria-invalid={Boolean(dimensionsError)}
                    aria-describedby={
                      dimensionsError ? "width-error" : undefined
                    }
                  />
                  <span>px</span>
                </div>
              </Field>
              <span className="dimension-fields__by" aria-hidden="true">
                ×
              </span>
              <Field
                id="height"
                label="Height"
                className="field--dimension"
              >
                <div className="input-suffix">
                  <input
                    id="height"
                    type="number"
                    inputMode="numeric"
                    min="8"
                    max="4096"
                    step="8"
                    value={values.height}
                    onChange={(event) =>
                      setField("height", event.target.value)
                    }
                    onBlur={() => {
                      touch("height");
                      touch("dimensions");
                    }}
                    placeholder="Inherit"
                    aria-invalid={Boolean(dimensionsError)}
                    aria-describedby={
                      dimensionsError ? "width-error" : undefined
                    }
                  />
                  <span>px</span>
                </div>
              </Field>
            </div>

            <Field
              id="steps"
              label="Steps"
              error={displayedError("steps")}
              hint={stepsHint}
            >
              <input
                id="steps"
                type="number"
                inputMode="numeric"
                min="1"
                max="100"
                step="1"
                value={values.steps}
                onChange={(event) => setField("steps", event.target.value)}
                onBlur={() => touch("steps")}
                placeholder="Inherit"
                aria-invalid={Boolean(displayedError("steps"))}
                aria-describedby={controlDescription(
                  "steps",
                  displayedError("steps"),
                  stepsHint,
                )}
              />
            </Field>

            <Field
              id="seed"
              label="Seed"
              error={displayedError("seed")}
              hint={seedHint}
            >
              <div className="input-action">
                <input
                  id="seed"
                  type="text"
                  inputMode="numeric"
                  value={values.seed}
                  onChange={(event) => setField("seed", event.target.value)}
                  onBlur={() => touch("seed")}
                  placeholder="random"
                  spellCheck={false}
                  aria-invalid={Boolean(displayedError("seed"))}
                  aria-describedby={controlDescription(
                    "seed",
                    displayedError("seed"),
                    seedHint,
                  )}
                />
                <Tooltip label="Use a random seed" placement="left">
                  <button
                    type="button"
                    onClick={() => setField("seed", "random")}
                    aria-label="Use a random seed"
                  >
                    <Dices size={17} aria-hidden="true" />
                  </button>
                </Tooltip>
              </div>
            </Field>
            </div>

            <div className="advanced">
            <button
              type="button"
              className="advanced__toggle"
              onClick={() => setAdvancedOpen((open) => !open)}
              aria-expanded={advancedOpen}
              aria-controls="advanced-controls"
            >
              <span>
                <SlidersHorizontal size={16} aria-hidden="true" />
                Advanced
              </span>
              <span className="advanced__toggle-meta">
                <span>{defaults ? "Prefilled" : "Inherited"}</span>
                <ChevronDown
                  size={16}
                  className={advancedOpen ? "rotate" : undefined}
                  aria-hidden="true"
                />
              </span>
            </button>

            {advancedOpen && (
              <div id="advanced-controls" className="advanced__panel">
                <div className="advanced-grid">
                  <Field
                    id="model"
                    label="Model checkpoint"
                    optional
                    error={displayedError("model")}
                    hint="Filename or model ID only; paths are not accepted."
                    className="field--wide"
                  >
                    <input
                      id="model"
                      type="text"
                      value={values.model}
                      onChange={(event) =>
                        setField("model", event.target.value)
                      }
                      onBlur={() => touch("model")}
                      placeholder="Inherit active checkpoint"
                      spellCheck={false}
                      aria-invalid={Boolean(displayedError("model"))}
                      aria-describedby={controlDescription(
                        "model",
                        displayedError("model"),
                        "Filename or model ID only; paths are not accepted.",
                      )}
                    />
                  </Field>

                  <Field
                    id="negative-prompt"
                    label="Negative prompt"
                    optional
                    error={displayedError("negativePrompt")}
                    className="field--wide"
                  >
                    <textarea
                      id="negative-prompt"
                      rows={3}
                      value={values.negativePrompt}
                      onChange={(event) =>
                        setField("negativePrompt", event.target.value)
                      }
                      onBlur={() => touch("negativePrompt")}
                      placeholder="Artifacts, text, blur..."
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
                    optional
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
                      placeholder="Inherit"
                      aria-invalid={Boolean(displayedError("cfg"))}
                      aria-describedby={controlDescription(
                        "cfg",
                        displayedError("cfg"),
                        "Must be 1 when negative guidance is enabled.",
                      )}
                    />
                  </Field>

                  <Field id="sampler" label="Sampler" optional>
                    <Select
                      id="sampler"
                      value={values.sampler}
                      onChange={(value) =>
                        setField(
                          "sampler",
                          value as GenerationFormValues["sampler"],
                        )
                      }
                      options={[
                        { value: "", label: "Inherit" },
                        ...SAMPLERS.map((sampler) => ({
                          value: sampler,
                          label: sampler,
                        })),
                      ]}
                    />
                  </Field>

                  <Field id="scheduler" label="Scheduler" optional>
                    <Select
                      id="scheduler"
                      value={values.scheduler}
                      onChange={(value) =>
                        setField(
                          "scheduler",
                          value as GenerationFormValues["scheduler"],
                        )
                      }
                      options={[
                        { value: "", label: "Inherit" },
                        ...SCHEDULERS.map((scheduler) => ({
                          value: scheduler,
                          label: scheduler,
                        })),
                      ]}
                    />
                  </Field>

                  <Field
                    id="negative-guidance-strength"
                    label="Negative guidance strength"
                    optional
                    error={displayedError("negativeGuidanceStrength")}
                    hint="Range 0–1. Blank negative prompt inherits the service value."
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
                      placeholder="Inherit"
                      aria-invalid={Boolean(
                        displayedError("negativeGuidanceStrength"),
                      )}
                      aria-describedby={controlDescription(
                        "negative-guidance-strength",
                        displayedError("negativeGuidanceStrength"),
                        "Range 0–1. Blank negative prompt inherits the service value.",
                      )}
                    />
                  </Field>

                  <Field
                    id="negative-guidance-steps"
                    label="Negative guidance steps"
                    optional
                    error={displayedError("negativeGuidanceSteps")}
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
                      placeholder="Inherit"
                      aria-invalid={Boolean(
                        displayedError("negativeGuidanceSteps"),
                      )}
                      aria-describedby={controlDescription(
                        "negative-guidance-steps",
                        displayedError("negativeGuidanceSteps"),
                      )}
                    />
                  </Field>

                  <Field
                    id="anatomy-review"
                    label="Anatomy review"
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
                      <span>
                        {values.anatomyReview
                          ? "Reject broken anatomy before upscaling"
                          : "Off — every render is upscaled"}
                      </span>
                    </label>
                  </Field>

                  <Field
                    id="output-subdir"
                    label="Output subdirectory"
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
              </div>
            )}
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
    previous.onAccepted === next.onAccepted &&
    previous.onNotify === next.onNotify,
);
