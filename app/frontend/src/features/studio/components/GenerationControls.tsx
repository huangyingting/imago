import type { ReactNode } from "react";
import { Dices } from "lucide-react";

import { Select } from "../../../components/Select";
import {
  DEFAULT_COMPOSER_STEPS,
  MAX_COMPOSER_STEPS,
  MIN_COMPOSER_STEPS,
  MAX_STEPS,
  SAMPLERS,
  SCHEDULERS,
  clampSteps,
  isMossModel,
  isMossDmdModel,
  type GenerationField,
  type GenerationFormValues,
} from "../../../lib/generation";
import type { ComposerOptions } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { StudioDisclosure } from "./StudioDisclosure";
import { StudioField as Field, studioControlDescription as description } from "./StudioField";

interface Props {
  values: GenerationFormValues;
  options: ComposerOptions | null;
  allowedModels?: string[];
  styleReferenceEnabled: boolean;
  onFieldChange: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  onPerformanceChange: (mode: GenerationFormValues["performanceMode"]) => void;
  onVariationChange: (mode: GenerationFormValues["variationMode"]) => void;
  onRandomizeSeed: () => void;
  onBlur: (field: GenerationField) => void;
  errorFor: (field: GenerationField) => string | undefined;
  framing?: ReactNode;
  text: ComposerTranslate;
}

const ADVANCED_FIELDS = ["sampler", "scheduler", "cfg", "decodeVae", "vaeDegrid"] as const;

export function GenerationControls({
  values, options, allowedModels, styleReferenceEnabled, onFieldChange, onPerformanceChange,
  onVariationChange, onRandomizeSeed, onBlur, errorFor, framing, text: c,
}: Props) {
  const backend = options?.model_backends?.[values.model];
  const moss = backend ? backend.family === "moss_image" : isMossModel(values.model);
  const dmd = backend ? backend.variant === "dmd" : isMossDmdModel(values.model);
  const policy = backend?.composer;
  const workflowOptions = policy?.workflows ?? (moss && !dmd ? [
    { id: "standard", label: "Standard (25 steps)", description: "", steps: 25, sampler: "er_sde" as const, scheduler: "beta" as const, fixed_steps: false },
    { id: "fast", label: "Fast · 12-step DMD", description: "", steps: 12, sampler: "er_sde" as const, scheduler: "simple" as const, fixed_steps: false },
  ] : []);
  const activeWorkflowId =
    values.workflow && workflowOptions.some((item) => item.id === values.workflow)
      ? values.workflow
      : values.mossWorkflow && workflowOptions.some((item) => item.id === values.mossWorkflow)
        ? values.mossWorkflow
        : (workflowOptions[0]?.id ?? "standard");
  const workflow = workflowOptions.find((item) => item.id === activeWorkflowId);
  const twoPass = moss && !dmd && values.mossWorkflow === "two-pass";
  const fastMoss = moss && !dmd && activeWorkflowId === "fast";
  const fixedSteps = workflow?.fixed_steps
    ? workflow.steps
    : (policy ? policy.fixed_steps : backend ? backend.fixed_steps : dmd ? 8 : undefined);
  const fullStepRange = policy ? policy.steps_max > MAX_COMPOSER_STEPS : backend
    ? !backend.capabilities.includes("denoise.fast-4") : moss;
  const fastAvailable = backend
    ? backend.capabilities.includes("denoise.fast-4")
    : !moss;
  const exploreAvailable = backend
    ? backend.capabilities.includes("denoise.explore-8")
    : !moss;
  const cfgAvailable = backend ? backend.guidance_modes.includes("cfg") : !dmd;
  const decodeVaeAvailable = backend ? backend.backend_params.includes("decode_vae") : !moss;
  const vaeDegridAvailable = backend ? backend.backend_params.includes("vae_degrid") : !moss;
  const samplers = workflow?.fixed_steps && workflow.sampler ? [workflow.sampler] : backend?.samplers ?? (moss ? ["er_sde", "euler"] : SAMPLERS);
  const schedulers = workflow?.fixed_steps && workflow.scheduler ? [workflow.scheduler] : backend?.schedulers ?? (moss ? ["beta", "simple", "moss"] : SCHEDULERS.filter((scheduler) => scheduler !== "moss"));
  const effectiveSampler = samplers.includes(values.sampler) ? values.sampler : (samplers[0] ?? values.sampler);
  const effectiveScheduler = schedulers.includes(values.scheduler) ? values.scheduler : (schedulers[0] ?? values.scheduler);
  const fixedMode = values.performanceMode === "fast" ? "Fast"
    : values.variationMode === "explore" ? "Explore" : null;
  const steps = fixedMode === "Fast" ? 4 : fixedMode === "Explore" ? 8
    : clampSteps(Number(values.steps) || (backend?.default_steps ?? (moss ? 25 : DEFAULT_COMPOSER_STEPS)), values.model, backend, undefined, activeWorkflowId);
  const minimumSteps = fixedSteps ?? (fixedMode === "Fast" ? 4 : policy?.steps_min ?? (fullStepRange ? 1 : MIN_COMPOSER_STEPS));
  const maximumSteps = fixedSteps ?? (policy?.steps_max ?? (fullStepRange ? MAX_STEPS : MAX_COMPOSER_STEPS));
  const samplingLocked = fixedMode !== null || fixedSteps != null;
  const modelChoices = allowedModels && allowedModels.length > 0
    ? allowedModels
    : (options?.models ?? []);
  const effectiveModel = modelChoices.includes(values.model) ? values.model : (modelChoices[0] ?? values.model);
  const rawDecodeVaeChoices = options?.decode_vaes ?? (values.decodeVae ? [values.decodeVae] : []);
  const decodeVaeChoices =
    backend?.decode_vaes && backend.decode_vaes.length > 0
      ? backend.decode_vaes
      : backend?.family === "moss_image"
        ? rawDecodeVaeChoices.filter((name) => name.toLowerCase().includes("flux2"))
        : rawDecodeVaeChoices;
  const effectiveDecodeVae =
    values.decodeVae && decodeVaeChoices.includes(values.decodeVae)
      ? values.decodeVae
      : (decodeVaeChoices[0] ?? values.decodeVae ?? "");
  const modelHint = options
    ? c(modelChoices.length === 1
      ? "{count} base model is available on this machine."
      : "{count} base models are available on this machine.", { count: modelChoices.length })
    : c("Filename or model ID only; paths are not accepted.");
  const stepsHint = policy && (policy.steps_hints[workflow?.id ?? ""] || policy.steps_hint)
    ? c(policy.steps_hints[workflow?.id ?? ""] || policy.steps_hint)
    : fastMoss ? c("Fast 12-step DMD: attaches built-in DMD LoRA at 0.50 with CFG 3, ER-SDE, simple schedule (~4.5s base). Raise steps to 16-20 when pairing with character LoRAs.")
    : dmd ? c("MOSS DMD: 8 steps, no CFG, Euler, shift 5.")
    : moss ? c("MOSS Universal: 25 steps, CFG 3, ER-SDE, beta schedule, 2 MP (works across all MOSS models).")
    : fixedMode
    ? c("{mode} uses a fixed sampling program.", { mode: c(fixedMode) })
    : styleReferenceEnabled
      ? c("Style Reference fixes steps and CFG; other sampling controls remain available.")
      : steps === DEFAULT_COMPOSER_STEPS
        ? c("8 is the tuned default for this pipeline.")
        : c(steps < DEFAULT_COMPOSER_STEPS
          ? "Fewer steps render sooner with looser detail."
          : "More steps sharpen detail and take longer.");

  const samplingMode: "standard" | "fast" | "explore" =
    values.performanceMode === "fast"
      ? "fast"
      : values.variationMode === "explore"
        ? "explore"
        : "standard";
  const samplingModeOptions: Array<{ id: "standard" | "fast" | "explore"; label: string }> = [
    { id: "standard", label: "Standard" },
    ...(fastAvailable ? [{ id: "fast" as const, label: "Fast" }] : []),
    ...(exploreAvailable ? [{ id: "explore" as const, label: "Explore" }] : []),
  ];
  const selectSamplingMode = (mode: "standard" | "fast" | "explore") => {
    if (mode === "fast") {
      onPerformanceChange("fast");
    } else if (mode === "explore") {
      onVariationChange("explore");
    } else {
      if (values.performanceMode === "fast") onPerformanceChange("standard");
      if (values.variationMode === "explore") onVariationChange("stable");
    }
  };
  const samplingModeError = errorFor("performanceMode") ?? errorFor("variationMode");
  const samplingModeHint = c(
    "Standard preserves recipe sampling; Fast uses a fixed 4-step acceleration; Explore uses 8 steps without LoRAs for wider variation.",
  );
  const accelerationMode = values.accelerationMode ?? "standard";
  const accelerationModeError = errorFor("accelerationMode");
  const accelerationModeHint = c(
    "Standard uses lossless compute precision. INT8 Turbo enables dynamic ConvRot INT8 and INT8 attention across DiT and SeedVR2 for ~2x faster inference on A100/Ampere+ GPUs.",
  );

  const promptStyles = options?.prompt_styles ?? [];
  const promptStyleValue =
    values.promptStyle === "off" ||
    values.promptStyle === "custom" ||
    promptStyles.some((item) => item.id === values.promptStyle)
      ? values.promptStyle
      : "off";
  const selectedPromptStyle = promptStyles.find((item) => item.id === promptStyleValue);
  const promptStyleHint = selectedPromptStyle
    ? c(selectedPromptStyle.description)
    : c("Prepends a tested HD photography, cinema, or art-style prefix before your prompt (works on every model, zero extra render time).");

  return (
    <div className="generation-settings">
      <Field id="model" label={c("Model")} inline error={errorFor("model")} hint={modelHint}>
        {options ? (
          <Select
            id="model" compact showHintInTrigger
            invalid={Boolean(errorFor("model"))}
            describedBy={description("model", errorFor("model"), modelHint)}
            value={effectiveModel}
            onChange={(value) => onFieldChange("model", value)}
            options={modelChoices.map((name) => {
              const meta = options.model_backends?.[name];
              const fallbackStem = name.split("/").pop()?.replace(/\.[^.]+$/, "") ?? name;
              const fallbackExt = /\.[^.]+$/.exec(name)?.[0];
              return {
                value: name,
                label: meta?.model_label || fallbackStem,
                hint: meta?.model_badge || fallbackExt,
                group: meta?.family_label,
              };
            })}
          />
        ) : <p className="field__hint">{c("Loading checkpoints…")}</p>}
      </Field>
      {framing}
      {promptStyles.length > 0 && values.editMode !== "remove_background" && (
        <>
          <Field
            id="prompt-style" label={c("Style look")} inline
            error={errorFor("promptStyle")}
            hint={promptStyleHint}
          >
            <Select
              id="prompt-style" compact
              value={promptStyleValue}
              invalid={Boolean(errorFor("promptStyle"))}
              describedBy={description("prompt-style", errorFor("promptStyle"), promptStyleHint)}
              onChange={(value) => onFieldChange("promptStyle", value)}
              options={[
                { value: "off", label: c("Off (use prompt as-is)") },
                ...promptStyles.map((item) => ({
                  value: item.id,
                  label: c(item.label),
                  group: c(item.group),
                })),
                { value: "custom", label: c("Custom prefix"), group: c("Custom") },
              ]}
            />
          </Field>
          {promptStyleValue === "custom" && (
            <Field
              id="prompt-prefix" label={c("Custom prefix")} inline
              error={errorFor("promptPrefix")}
              hint={c("Prepended before your prompt on every render and saved in recipes.")}
            >
              <input
                id="prompt-prefix" type="text"
                value={values.promptPrefix}
                onChange={(event) => onFieldChange("promptPrefix", event.target.value)}
                onBlur={() => onBlur("promptPrefix")}
                placeholder={c("e.g. Cinematic 35mm film still, dramatic lighting...")}
                aria-invalid={Boolean(errorFor("promptPrefix"))}
                aria-describedby={description("prompt-prefix", errorFor("promptPrefix"))}
              />
            </Field>
          )}
        </>
      )}
      {samplingModeOptions.length > 1 && (
        <Field
          id="sampling-mode" label={c("Sampling mode")} groupLabel inline
          error={samplingModeError}
          hint={samplingModeHint}
        >
          <div
            id="sampling-mode" className="segmented segmented--tight"
            role="group" aria-labelledby="sampling-mode-label"
            aria-describedby={description("sampling-mode", samplingModeError, samplingModeHint)}
          >
            {samplingModeOptions.map((option) => (
              <button
                key={option.id} type="button"
                className={`segmented__option ${samplingMode === option.id ? "is-active" : ""}`}
                aria-pressed={samplingMode === option.id}
                disabled={styleReferenceEnabled}
                onClick={() => selectSamplingMode(option.id)}
              >
                {c(option.label)}
              </button>
            ))}
          </div>
        </Field>
      )}
      {workflowOptions.length > 0 && <Field
        id="moss-workflow" label={c(policy?.workflow_label ?? "MOSS workflow")} inline
        error={errorFor("mossWorkflow")}
        hint={c(policy?.workflow_hint ?? "Standard is unchanged. Two-pass is experimental and does not replace existing recipes.")}
      >
        <Select
          id="moss-workflow" compact value={activeWorkflowId}
          invalid={Boolean(errorFor("mossWorkflow"))}
          describedBy={description("moss-workflow", errorFor("mossWorkflow"),
            c(policy?.workflow_hint ?? "Standard is unchanged. Two-pass is experimental and does not replace existing recipes."))}
          onChange={(value) => onFieldChange(policy?.workflow_param === "workflow" ? "workflow" : "mossWorkflow", value)}
          options={workflowOptions.map((option) => ({ value: option.id, label: c(option.label) }))}
        />
      </Field>}
      <Field
        id="acceleration-mode" label={c("Compute acceleration")} groupLabel inline
        error={accelerationModeError}
        hint={accelerationModeHint}
      >
        <div
          id="acceleration-mode" className="segmented segmented--tight"
          role="group" aria-labelledby="acceleration-mode-label"
          aria-describedby={description("acceleration-mode", accelerationModeError, accelerationModeHint)}
        >
          {(
            [
              { id: "standard", label: "Standard" },
              { id: "turbo", label: "INT8 Turbo" },
            ] as const
          ).map((option) => (
            <button
              key={option.id} type="button"
              className={`segmented__option ${accelerationMode === option.id ? "is-active" : ""}`}
              aria-pressed={accelerationMode === option.id}
              onClick={() => onFieldChange("accelerationMode", option.id)}
            >
              {c(option.label)}
            </button>
          ))}
        </div>
      </Field>
      <Field id="steps" label={c("Base render steps")} inline error={errorFor("steps")} hint={stepsHint}>
        <div className="generation-settings__steps">
          <input
            id="steps" className="slider" type="range"
            min={minimumSteps} max={maximumSteps} step={1}
            disabled={samplingLocked || styleReferenceEnabled}
            value={steps}
            onChange={(event) => onFieldChange("steps", event.target.value)}
            onBlur={() => onBlur("steps")}
            aria-invalid={Boolean(errorFor("steps"))}
            aria-describedby={description("steps", errorFor("steps"), stepsHint)}
          />
          <output htmlFor="steps">{steps}</output>
        </div>
      </Field>
      {(fixedMode || styleReferenceEnabled) && (
        <p className="generation-settings__mode-note" role="status">
          {fixedMode
            ? c("{mode}: {steps} steps, euler / simple, CFG 1. Controlled by mode.", {
              mode: c(fixedMode), steps,
            })
            : c("Style Reference fixes steps and CFG; other sampling controls remain available.")}
        </p>
      )}
      {values.seed && values.seed !== "random" && (
        <p className="seed-note" role="status">
          <Dices size={15} aria-hidden="true" />
          <span>{c("Seed {seed} restored from the source.", { seed: values.seed })}</span>
          <button type="button" onClick={onRandomizeSeed}>{c("Randomize")}</button>
        </p>
      )}
      <StudioDisclosure
        id="generation-advanced" title={c("Advanced settings")}
        forceOpen={ADVANCED_FIELDS.some((field) => Boolean(errorFor(field)))}
      >
        {fixedMode && (
          <p className="generation-settings__mode-note">
            {c("Switch to Standard and Stable to edit these advanced controls.")}
          </p>
        )}
        <Field id="sampler" label={c("Sampler")} inline error={errorFor("sampler")}>
          <Select
            id="sampler" compact disabled={samplingLocked || samplers.length === 1}
            value={effectiveSampler}
            invalid={Boolean(errorFor("sampler"))}
            describedBy={description("sampler", errorFor("sampler"))}
            onChange={(value) => onFieldChange("sampler", value as GenerationFormValues["sampler"])}
            options={samplers.map((sampler) => ({ value: sampler, label: sampler }))}
          />
        </Field>
        <Field id="scheduler" label={c("Scheduler")} inline error={errorFor("scheduler")}>
          <Select
            id="scheduler" compact disabled={samplingLocked || schedulers.length === 1}
            value={effectiveScheduler}
            invalid={Boolean(errorFor("scheduler"))}
            describedBy={description("scheduler", errorFor("scheduler"))}
            onChange={(value) => onFieldChange("scheduler", value as GenerationFormValues["scheduler"])}
            options={schedulers.map((scheduler) => ({ value: scheduler, label: scheduler }))}
          />
        </Field>
        <Field
          id="cfg" label="CFG" inline error={errorFor("cfg")}
          hint={c("Must be 1 when negative guidance is enabled.")}
        >
          <input
            id="cfg" type="number" inputMode="decimal" min={backend?.minimum_cfg ?? 0.01} step="0.1"
            disabled={(samplingLocked && !twoPass) || styleReferenceEnabled || !cfgAvailable}
            value={values.cfg}
            onChange={(event) => onFieldChange("cfg", event.target.value)}
            onBlur={() => onBlur("cfg")}
            placeholder={c("Required")}
            aria-invalid={Boolean(errorFor("cfg"))}
            aria-describedby={description("cfg", errorFor("cfg"), c("Must be 1 when negative guidance is enabled."))}
          />
        </Field>
        {decodeVaeAvailable && <Field
          id="decode-vae" label={c("Decode VAE")} inline error={errorFor("decodeVae")}
          hint={c("Controls final pixel decoding only. Qwen Image VAE remains responsible for image and reference encoding.")}
        >
          {options ? (
            <Select
              id="decode-vae" compact
              invalid={Boolean(errorFor("decodeVae"))}
              describedBy={description("decode-vae", errorFor("decodeVae"),
                c("Controls final pixel decoding only. Qwen Image VAE remains responsible for image and reference encoding."))}
              value={effectiveDecodeVae}
              onChange={(value) => onFieldChange("decodeVae", value)}
              options={decodeVaeChoices.map((name) => ({
                value: name,
                label: name === "qwen-image-16ch__bf16.safetensors"
                  ? c("Qwen Image VAE (recommended)")
                  : name === "flux2-vae__f32.safetensors"
                    ? "FLUX.2 VAE (Full)"
                    : name === "flux2-vae__moss-slim-f32.safetensors"
                      ? "FLUX.2 VAE (MOSS Slim)"
                      : name.replace(/\.[^.]+$/, ""),
                hint: /\.[^.]+$/.exec(name)?.[0],
              }))}
            />
          ) : <p className="field__hint">{c("Loading decode VAEs…")}</p>}
        </Field>}
        {vaeDegridAvailable && <Field
          id="vae-degrid"
          label={c("VAE degrid")}
          inline
          error={errorFor("vaeDegrid")}
          hint={c("Removes the faint 2px Nyquist lattice produced by Qwen/Wan VAEs before upscaling without softening real detail.")}
        >
          <label className="field__switch" htmlFor="vae-degrid">
            <input
              id="vae-degrid"
              type="checkbox"
              checked={values.vaeDegrid}
              onChange={(event) => onFieldChange("vaeDegrid", event.target.checked)}
              aria-invalid={Boolean(errorFor("vaeDegrid"))}
              aria-describedby={description(
                "vae-degrid",
                errorFor("vaeDegrid"),
                c("Removes the faint 2px Nyquist lattice produced by Qwen/Wan VAEs before upscaling without softening real detail."),
              )}
            />
            <span>{c(values.vaeDegrid ? "On" : "Off")}</span>
          </label>
        </Field>}
      </StudioDisclosure>
    </div>
  );
}
