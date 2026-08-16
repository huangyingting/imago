import {
  ChevronDown,
  CircleAlert,
  Dices,
  LoaderCircle,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import {
  type ChangeEvent,
  type FormEvent,
  type ReactNode,
  useMemo,
  useRef,
  useState,
} from "react";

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
import type { Job, ServiceStatus } from "../types/api";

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

const SIZE_PRESETS = [
  { value: "default", label: "Service default", width: "", height: "" },
  { value: "square", label: "Square · 1024 × 1024", width: "1024", height: "1024" },
  { value: "portrait", label: "Portrait · 896 × 1152", width: "896", height: "1152" },
  { value: "landscape", label: "Landscape · 1152 × 896", width: "1152", height: "896" },
  { value: "wide", label: "Wide · 1344 × 768", width: "1344", height: "768" },
  { value: "custom", label: "Custom", width: "", height: "" },
] as const;

const ADVANCED_FIELDS = new Set<GenerationField>([
  "model",
  "negativePrompt",
  "cfg",
  "sampler",
  "scheduler",
  "negativeGuidanceStrength",
  "negativeGuidanceSteps",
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

export function CreateView({
  status,
  statusError,
  onAccepted,
  onNotify,
}: CreateViewProps) {
  const [values, setValues] = useState<GenerationFormValues>(
    INITIAL_GENERATION_FORM,
  );
  const [sizePreset, setSizePreset] = useState("default");
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [attempted, setAttempted] = useState(false);
  const [touched, setTouched] = useState<Set<GenerationField>>(new Set());
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const validation = useMemo(() => validateGenerationForm(values), [values]);
  const formRef = useRef<HTMLFormElement>(null);

  const displayedError = (field: GenerationField): string | undefined => {
    if (!attempted && !touched.has(field)) {
      return undefined;
    }
    return validation.errors[field];
  };

  const setField = (
    field: keyof GenerationFormValues,
    value: string,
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

  const handlePreset = (event: ChangeEvent<HTMLSelectElement>) => {
    const selected = SIZE_PRESETS.find(
      (preset) => preset.value === event.target.value,
    );
    if (!selected) {
      return;
    }
    setSizePreset(selected.value);
    if (selected.value !== "custom") {
      setValues((current) => ({
        ...current,
        width: selected.width,
        height: selected.height,
      }));
    }
  };

  const handleDimension = (
    field: "width" | "height",
    value: string,
  ) => {
    setSizePreset("custom");
    setField(field, value);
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
  const stepsHint = "Leave blank to inherit the service default.";
  const seedHint = "Use “random”, leave blank to inherit, or enter a uint64.";

  return (
    <div className="view create-view">
      <section className="create-hero">
        <div className="create-hero__intro">
          <p className="eyebrow">Local image generation</p>
          <h1>
            Turn an idea into
            <span>something tangible.</span>
          </h1>
        </div>

        <form
          className="composer panel"
          onSubmit={handleSubmit}
          noValidate
          ref={formRef}
        >
          <Field id="prompt" label="Describe your image" error={promptError}>
            <div className="prompt-input">
              <textarea
                id="prompt"
                name="prompt"
                rows={5}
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

          <div className="essential-controls">
            <Field id="size-preset" label="Size preset">
              <select
                id="size-preset"
                value={sizePreset}
                onChange={handlePreset}
              >
                {SIZE_PRESETS.map((preset) => (
                  <option value={preset.value} key={preset.value}>
                    {preset.label}
                  </option>
                ))}
              </select>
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
                      handleDimension("width", event.target.value)
                    }
                    onBlur={() => {
                      touch("width");
                      touch("dimensions");
                    }}
                    placeholder="Default"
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
                      handleDimension("height", event.target.value)
                    }
                    onBlur={() => {
                      touch("height");
                      touch("dimensions");
                    }}
                    placeholder="Default"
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
                <button
                  type="button"
                  onClick={() => setField("seed", "random")}
                  aria-label="Use a random seed"
                  title="Use a random seed"
                >
                  <Dices size={17} aria-hidden="true" />
                </button>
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
                <SlidersHorizontal size={17} aria-hidden="true" />
                Advanced controls
              </span>
              <span className="advanced__toggle-meta">
                Defaults inherit from the service
                <ChevronDown
                  size={17}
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
                    <select
                      id="sampler"
                      value={values.sampler}
                      onChange={(event) =>
                        setField("sampler", event.target.value)
                      }
                    >
                      <option value="">Inherit</option>
                      {SAMPLERS.map((sampler) => (
                        <option key={sampler} value={sampler}>
                          {sampler}
                        </option>
                      ))}
                    </select>
                  </Field>

                  <Field id="scheduler" label="Scheduler" optional>
                    <select
                      id="scheduler"
                      value={values.scheduler}
                      onChange={(event) =>
                        setField("scheduler", event.target.value)
                      }
                    >
                      <option value="">Inherit</option>
                      {SCHEDULERS.map((scheduler) => (
                        <option key={scheduler} value={scheduler}>
                          {scheduler}
                        </option>
                      ))}
                    </select>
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
              Images stay local. Blank settings inherit service defaults.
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
        </form>
      </section>

    </div>
  );
}
