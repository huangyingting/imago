import type { ReactNode } from "react";
import { Dices } from "lucide-react";

import { Select } from "../../../components/Select";
import { Switch } from "../../../components/ui";
import {
  clampSteps,
  compatibleDecodeVae,
  offeredPromptStyle,
  referenceMode,
  resolveBackendCapabilities,
  stepPolicy,
  type GenerationField,
  type GenerationFormValues,
} from "../../../lib/generation";
import type { ComposerOptions, ModelPresetOption } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { StudioDisclosure } from "./StudioDisclosure";
import { StudioField as Field, studioControlDescription as description } from "./StudioField";

interface Props {
  values: GenerationFormValues;
  options: ComposerOptions | null;
  allowedModels?: string[];
  styleReferenceEnabled: boolean;
  structureControlEnabled?: boolean;
  matchedModelPreset?: ModelPresetOption | null;
  onSelectModelPreset?: (presetId: string) => void;
  onFieldChange: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  onRandomizeSeed: () => void;
  onBlur: (field: GenerationField) => void;
  errorFor: (field: GenerationField) => string | undefined;
  framing?: ReactNode;
  showCoreFields?: boolean;
  text: ComposerTranslate;
}

const ADVANCED_FIELDS = [
  "sampler",
  "scheduler",
  "cfg",
  "promptAdherenceStrength",
  "decodeVae",
  "vaeDegrid",
] as const;
const CUSTOM_PRESET_ID = "__custom__";

export function GenerationControls({
  values, options, allowedModels, styleReferenceEnabled, structureControlEnabled = false,
  matchedModelPreset, onSelectModelPreset, onFieldChange,
  onRandomizeSeed, onBlur, errorFor, framing, showCoreFields = true, text: c,
}: Props) {
  const backend = options?.model_backends[values.model];
  const cfgHint = options
    ? c("Must be {cfg} when negative guidance is enabled.", { cfg: String(options.limits.negative_guidance_cfg) })
    : undefined;
  const caps = resolveBackendCapabilities(backend);
  const policy = backend?.composer;
  // Every per-model preset (workflows, steps, samplers, schedulers) is
  // published by the server.
  const workflowOptions = policy?.workflows ?? [];
  const activeWorkflowId = workflowOptions.some((item) => item.id === values.workflow)
    ? values.workflow
    : (workflowOptions[0]?.id ?? "standard");
  const workflow = workflowOptions.find((item) => item.id === activeWorkflowId);
  const sampling = stepPolicy(backend, activeWorkflowId);
  // A fixed workflow is a complete sampling program the model declares.
  const fixedWorkflow = sampling.fixedWorkflow;
  const cfgAvailable = caps.supportsCfg;
  const promptAdherenceAvailable = caps.supportsPromptAdherence;
  const promptAdherenceDisabled = Boolean(
    workflow?.unsupported?.includes("prompt_adherence") ||
    styleReferenceEnabled ||
    structureControlEnabled ||
    values.visualRelayMode !== "off",
  );
  const tunedPromptAdherence = backend?.default_prompt_adherence_strength;
  const promptAdherenceHint = tunedPromptAdherence
    ? c(
        "Strengthens prompt adherence during text conditioning at zero extra render time (0 disables; {value} is tuned for this model).",
        { value: String(tunedPromptAdherence) },
      )
    : c("Strengthens prompt adherence during text conditioning at zero extra render time (0 disables).");
  const decodeVaeAvailable = caps.supportsDecodeVae;
  const vaeDegridAvailable = caps.supportsVaeDegrid;
  const magicPromptAvailable = caps.supportsMagicPrompt;
  const snapbackAvailable = caps.supportsSnapback;
  const samplers = fixedWorkflow?.sampler ? [fixedWorkflow.sampler] : backend?.samplers ?? [values.sampler];
  const schedulers = fixedWorkflow?.scheduler ? [fixedWorkflow.scheduler] : backend?.schedulers ?? [values.scheduler];
  const effectiveSampler = samplers.includes(values.sampler) ? values.sampler : (samplers[0] ?? values.sampler);
  const effectiveScheduler = schedulers.includes(values.scheduler) ? values.scheduler : (schedulers[0] ?? values.scheduler);
  const steps = clampSteps(Number(values.steps || Number.NaN), backend, activeWorkflowId);
  const samplingLocked = sampling.fixedSteps != null;
  const cfgLocked = sampling.fixedCfg != null;
  const modelChoices = allowedModels && allowedModels.length > 0
    ? allowedModels
    : (options?.models ?? []);
  const effectiveModel = modelChoices.includes(values.model) ? values.model : (modelChoices[0] ?? values.model);
  // The decoders a model takes, as the server labels them.
  const decodeVaeChoices = backend
    ? backend.decode_vaes.map((name) => ({
      value: name,
      label: backend.decode_vae_labels[name],
      hint: /\.[^.]+$/.exec(name)?.[0],
    }))
    : [];
  const effectiveDecodeVae = compatibleDecodeVae(backend, values.decodeVae) || (decodeVaeChoices[0]?.value ?? "");
  const modelHint = options
    ? c(modelChoices.length === 1
      ? "{count} base model is available on this machine."
      : "{count} base models are available on this machine.", { count: modelChoices.length })
    : c("Filename or model ID only; paths are not accepted.");
  const stepsHint = policy && (policy.steps_hints[workflow?.id ?? ""] || policy.steps_hint)
    ? c(policy.steps_hints[workflow?.id ?? ""] || policy.steps_hint)
    : fixedWorkflow
    ? c("{mode} uses a fixed sampling program.", { mode: c(fixedWorkflow.label) })
    : styleReferenceEnabled
      ? c("Style Reference fixes steps and CFG; other sampling controls remain available.")
      : c("Fewer steps render sooner; more steps sharpen detail.");

  const vaeDegridHint = c("Removes the faint 2px Nyquist lattice some VAE decoders leave before upscaling, without softening real detail.");
  const accelerationMode = values.accelerationMode ?? "standard";
  const accelerationModeError = errorFor("accelerationMode");
  const accelerationModeHint = c(
    "Standard uses lossless compute precision. INT8 Turbo runs the DiT and SeedVR2 linears in dynamic ConvRot INT8, and their attention in INT8 on GPUs where that is faster, for quicker inference.",
  );

  const promptStyles = options?.prompt_styles ?? [];
  const promptStyleValue = offeredPromptStyle(values.promptStyle, promptStyles);
  const selectedPromptStyle = promptStyles.find((item) => item.id === promptStyleValue);
  const promptStyleHint = selectedPromptStyle
    ? c(selectedPromptStyle.description)
    : c("Applies a tested photorealistic cinema, film-stock, or photography look (prefix, suffix, and CFG negative terms) without extra render time.");

  const modelPresets = backend?.model_presets ?? [];
  const modelPresetValue = matchedModelPreset?.id ?? CUSTOM_PRESET_ID;
  const modelPresetHint = matchedModelPreset
    ? matchedModelPreset.missing_loras?.length
      ? c("{description} Optional preset LoRA is not installed on this worker and was skipped.", {
        description: c(matchedModelPreset.description),
      })
      : c(matchedModelPreset.description)
    : c("Quickly apply a tested resolution, sampling, and finishing preset for the selected model without changing your aspect ratio or style look.");

  return (
    <div className="generation-settings grid min-w-0">
      {showCoreFields && (
        <>
          <Field id="model" label={c("Model")} inline error={errorFor("model")} hint={modelHint}>
            {options ? (
              <Select
                id="model" compact showHintInTrigger
                invalid={Boolean(errorFor("model"))}
                describedBy={description("model", errorFor("model"), modelHint)}
                value={effectiveModel}
                onChange={(value) => onFieldChange("model", value)}
                options={modelChoices.map((name) => {
                  const meta = options.model_backends[name];
                  return {
                    value: name,
                    label: meta.model_label,
                    hint: meta.model_badge || undefined,
                    group: meta.family_label,
                  };
                })}
              />
            ) : <p className="field__hint">{c("Loading checkpoints…")}</p>}
          </Field>
          {modelPresets.length > 0 && !values.editMode && onSelectModelPreset && (
            <Field
              id="model-preset"
              label={c("Model preset")}
              inline
              hint={modelPresetHint}
            >
              <Select
                id="model-preset"
                compact
                disabled={styleReferenceEnabled}
                describedBy={description("model-preset", undefined, modelPresetHint)}
                value={modelPresetValue}
                onChange={(value) => {
                  if (value !== CUSTOM_PRESET_ID) {
                    onSelectModelPreset(value);
                  }
                }}
                options={[
                  ...modelPresets.map((preset) => ({
                    value: preset.id,
                    label: c(preset.label),
                    hint: preset.description ? c(preset.description) : undefined,
                  })),
                  ...(matchedModelPreset ? [] : [{ value: CUSTOM_PRESET_ID, label: c("Custom") }]),
                ]}
              />
            </Field>
          )}
          {framing}
        </>
      )}
      {promptStyles.length > 0 && !referenceMode(backend, values.editMode)?.instructs && (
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
      {workflowOptions.length > 0 && <Field
        id="model-workflow" label={c(policy?.workflow_label ?? "Workflow")} inline
        error={errorFor("workflow")}
        hint={policy?.workflow_hint ? c(policy.workflow_hint) : undefined}
      >
        <Select
          id="model-workflow" compact value={activeWorkflowId} disabled={styleReferenceEnabled}
          invalid={Boolean(errorFor("workflow"))}
          describedBy={description("model-workflow", errorFor("workflow"),
            policy?.workflow_hint ? c(policy.workflow_hint) : "")}
          onChange={(value) => onFieldChange("workflow", value)}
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
        <div className="generation-settings__steps grid grid-cols-[minmax(0,1fr)_minmax(24px,max-content)] items-center gap-2">
          <input
            id="steps" className="slider" type="range"
            min={sampling.minimum} max={sampling.maximum ?? options?.limits.max_steps} step={1}
            disabled={samplingLocked || styleReferenceEnabled}
            value={steps}
            onChange={(event) => onFieldChange("steps", event.target.value)}
            onBlur={() => onBlur("steps")}
            aria-invalid={Boolean(errorFor("steps"))}
            aria-describedby={description("steps", errorFor("steps"), stepsHint)}
          />
          <output className="text-accent font-mono text-2xs font-semibold tabular-nums text-right" htmlFor="steps">{steps}</output>
        </div>
      </Field>
      {magicPromptAvailable && (
        <Field
          id="magic-prompt"
          label={c("Magic Prompt")}
          inline
          error={errorFor("magicPrompt")}
          hint={c("Expands a short prompt into the model's own structured caption, or an edit instruction when references are attached, before encoding.")}
        >
          <Switch
            id="magic-prompt"
            checked={values.magicPrompt}
            onChange={(checked) => onFieldChange("magicPrompt", checked)}
            label={c(values.magicPrompt ? "On" : "Off")}
            invalid={Boolean(errorFor("magicPrompt"))}
            describedBy={description(
              "magic-prompt",
              errorFor("magicPrompt"),
              c("Expands a short prompt into the model's own structured caption, or an edit instruction when references are attached, before encoding."),
            )}
          />
        </Field>
      )}
      {snapbackAvailable && (
        <Field
          id="snapback"
          label={c("Snapback")}
          inline
          error={errorFor("snapback")}
          hint={c("On preserves unedited pixels when editing; turn Off for major scene, pose, or outfit changes.")}
        >
          <Switch
            id="snapback"
            checked={values.snapback}
            onChange={(checked) => onFieldChange("snapback", checked)}
            label={c(values.snapback ? "On" : "Off")}
            invalid={Boolean(errorFor("snapback"))}
            describedBy={description(
              "snapback",
              errorFor("snapback"),
              c("On preserves unedited pixels when editing; turn Off for major scene, pose, or outfit changes."),
            )}
          />
        </Field>
      )}
      {(fixedWorkflow || styleReferenceEnabled) && (
        <p className="generation-settings__mode-note m-0 text-muted font-normal leading-[1.55]" role="status">
          {fixedWorkflow
            ? c("{mode}: {steps} steps, {sampler} / {scheduler}. Set by the workflow.", {
              mode: c(fixedWorkflow.label), steps,
              sampler: fixedWorkflow.sampler ?? effectiveSampler,
              scheduler: fixedWorkflow.scheduler ?? effectiveScheduler,
            })
            : c("Style Reference fixes steps and CFG; other sampling controls remain available.")}
        </p>
      )}
      {values.seed && values.seed !== "random" && (
        <p className="seed-note flex items-center gap-2 py-2 px-[11px] bg-surface-2 border border-line rounded-sm text-muted text-2xs font-normal" role="status">
          <Dices size={15} aria-hidden="true" />
          <span className="u-truncate flex-1 font-mono text-2xs font-normal">{c("Seed {seed} restored from the source.", { seed: values.seed })}</span>
          <button className="flex-none p-0 bg-transparent border-0 text-accent cursor-pointer hover:underline" type="button" onClick={onRandomizeSeed}>{c("Randomize")}</button>
        </p>
      )}
      <StudioDisclosure
        id="generation-advanced" title={c("Advanced settings")}
        forceOpen={ADVANCED_FIELDS.some((field) => Boolean(errorFor(field)))}
      >
        {fixedWorkflow && (
          <p className="generation-settings__mode-note m-0 text-muted font-normal leading-[1.55]">
            {c("Switch to the Standard workflow to edit these advanced controls.")}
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
          hint={cfgHint}
        >
          <input
            id="cfg" type="number" inputMode="decimal" min={backend?.minimum_cfg ?? 0.01} step="0.1"
            disabled={cfgLocked || styleReferenceEnabled || !cfgAvailable}
            value={values.cfg}
            onChange={(event) => onFieldChange("cfg", event.target.value)}
            onBlur={() => onBlur("cfg")}
            placeholder={c("Required")}
            aria-invalid={Boolean(errorFor("cfg"))}
            aria-describedby={description("cfg", errorFor("cfg"), cfgHint)}
          />
        </Field>
        {promptAdherenceAvailable && (
          <Field
            id="prompt-adherence-strength"
            label={c("Prompt adherence")}
            inline
            error={errorFor("promptAdherenceStrength")}
            hint={promptAdherenceHint}
          >
            <input
              id="prompt-adherence-strength"
              type="number"
              inputMode="decimal"
              min={options?.limits.prompt_adherence_strength.min ?? 0}
              max={options?.limits.prompt_adherence_strength.max ?? 2}
              step="0.1"
              disabled={promptAdherenceDisabled}
              value={values.promptAdherenceStrength}
              onChange={(event) => onFieldChange("promptAdherenceStrength", event.target.value)}
              onBlur={() => onBlur("promptAdherenceStrength")}
              aria-invalid={Boolean(errorFor("promptAdherenceStrength"))}
              aria-describedby={description(
                "prompt-adherence-strength",
                errorFor("promptAdherenceStrength"),
                promptAdherenceHint,
              )}
            />
          </Field>
        )}
        {decodeVaeAvailable && <Field
          id="decode-vae" label={c("Decode VAE")} inline error={errorFor("decodeVae")}
          hint={c("Controls final pixel decoding only. The model's own VAE still encodes images and references.")}
        >
          {options ? (
            <Select
              id="decode-vae" compact
              invalid={Boolean(errorFor("decodeVae"))}
              describedBy={description("decode-vae", errorFor("decodeVae"),
                c("Controls final pixel decoding only. The model's own VAE still encodes images and references."))}
              value={effectiveDecodeVae}
              onChange={(value) => onFieldChange("decodeVae", value)}
              options={decodeVaeChoices}
            />
          ) : <p className="field__hint">{c("Loading decode VAEs…")}</p>}
        </Field>}
        {vaeDegridAvailable && <Field
          id="vae-degrid"
          label={c("VAE degrid")}
          inline
          error={errorFor("vaeDegrid")}
          hint={vaeDegridHint}
        >
          <Switch
            id="vae-degrid"
            checked={values.vaeDegrid}
            onChange={(checked) => onFieldChange("vaeDegrid", checked)}
            label={c(values.vaeDegrid ? "On" : "Off")}
            invalid={Boolean(errorFor("vaeDegrid"))}
            describedBy={description(
              "vae-degrid",
              errorFor("vaeDegrid"),
              vaeDegridHint,
            )}
          />
        </Field>}
      </StudioDisclosure>
    </div>
  );
}
