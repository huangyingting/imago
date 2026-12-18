import { Select } from "../../../components/Select";
import type { GenerationField, GenerationFormValues } from "../../../lib/generation";
import type { ComposerOptions } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { StudioDisclosure } from "./StudioDisclosure";
import { StudioField as Field } from "./StudioField";

type PipelineField = "modelUpscaleModel" | "modelUpscaleResolution" | "tiledRedrawUpscaleModel" | "tiledRedrawUpscaleBy" | "tiledRedrawSteps" | "tiledRedrawSampler" | "tiledRedrawScheduler" | "tiledRedrawDenoise" | "tiledRedrawTraversal" | "tiledRedrawSeed" | "colorMatchMethod" | "colorMatchStrength" | "seedvr2Model" | "seedvr2Resolution" | "seedvr2MaxResolution" | "seedvr2ColorCorrection" | "seedvr2Seed" | "blendUpscaleModel" | "blendRefinerModel" | "blendFactor" | "blendMode";

interface Props {
  values: GenerationFormValues;
  options: ComposerOptions | null;
  onChange: (field: PipelineField, value: string) => void;
  onFields: (updates: Partial<GenerationFormValues>) => void;
  onStage: (stage: "modelUpscaleEnabled" | "tiledRedrawEnabled" | "seedvr2Enabled" | "blendEnabled" | "colorMatchEnabled", enabled: boolean) => void;
  onBlur: (field: GenerationField) => void;
  errorFor: (field: GenerationField) => string | undefined;
  text: ComposerTranslate;
}

export function PipelineControls({ values, options, onChange, onFields, onStage, onBlur, errorFor, text: c }: Props) {
  const enhancement = options?.enhancement;
  const backend = options?.model_backends?.[values.model];
  const available = (stage: string) => !backend || backend.capabilities.includes(`finish.${stage}`);
  const choices = (items: string[] | undefined, current: string, none = false) => [
    ...(none ? [{ value: "", label: c("None") }] : []),
    ...Array.from(new Set([...(items ?? []), ...(current ? [current] : [])])).map((value) => ({ value, label: value })),
  ];
  const upscalers = (current: string, none = false) => [
    ...(none ? [{ value: "", label: c("None") }] : []),
    ...(enhancement?.upscale_model_options ?? []).map((item) => ({ value: item.id, label: c(item.label), hint: item.description ? c(item.description) : undefined })),
    ...Array.from(new Set([...(enhancement?.upscale_models ?? []), ...(current ? [current] : [])])).filter((value) => !enhancement?.upscale_model_options?.some((item) => item.id === value)).map((value) => ({ value, label: value })),
  ];
  const blendPresets = enhancement?.blend_presets ?? upscalers("", false)
    .filter((item) => !enhancement?.refiner_models?.includes(item.value) && !/^1x/i.test(item.value))
    .map((item) => ({
      id: item.value,
      label: item.label,
      description: "hint" in item ? (item.hint ?? "") : "",
      upscale_model: item.value,
      refiner_model: null as string | null,
    }));
  const matchedBlendPreset = blendPresets.find(
    (preset) =>
      preset.upscale_model === values.blendUpscaleModel &&
      (preset.refiner_model ?? "") === values.blendRefinerModel,
  );
  const customBlendSummary = values.blendRefinerModel
    ? `${values.blendUpscaleModel} + ${values.blendRefinerModel}`
    : values.blendUpscaleModel;
  const blendPresetOptions = [
    ...(!matchedBlendPreset && values.blendUpscaleModel
      ? [{
          value: "__custom__",
          label: c("Custom"),
          hint: customBlendSummary,
        }]
      : []),
    ...blendPresets.map((preset) => ({
      value: preset.id,
      label: c(preset.label),
      hint: preset.description ? c(preset.description) : undefined,
    })),
  ];
  const selectBlendPreset = (presetId: string) => {
    const preset = blendPresets.find((entry) => entry.id === presetId);
    if (!preset) return;
    onFields({
      blendUpscaleModel: preset.upscale_model,
      blendRefinerModel: preset.refiner_model ?? "",
      blendMode: "normal",
    });
  };
  const field = (id: string, key: GenerationField, label: string, children: React.ReactNode, hint?: string) => (
    <Field id={id} label={c(label)} inline error={errorFor(key)} hint={hint ? c(hint) : undefined} className="field--wide">{children}</Field>
  );
  const number = (id: string, key: PipelineField, label: string, min: number, max: number, step: number) => field(id, key, label,
    <input id={id} type="number" min={min} max={max} step={step} value={String(values[key])} onChange={(event) => onChange(key, event.target.value)} onBlur={() => onBlur(key)} aria-invalid={Boolean(errorFor(key))} />);
  const select = (id: string, key: PipelineField, label: string, items: { value: string; label: string; hint?: string }[], hint?: string) => field(id, key, label,
    <Select id={id} compact value={String(values[key])} options={items} onChange={(value) => onChange(key, value)} invalid={Boolean(errorFor(key))} />, hint);
  const toggle = (id: string, key: "modelUpscaleEnabled" | "tiledRedrawEnabled" | "seedvr2Enabled" | "blendEnabled" | "colorMatchEnabled", label: string) => field(id, key, label,
    <label className="field__switch" htmlFor={id}><input id={id} type="checkbox" checked={values[key]} onChange={(event) => onStage(key, event.target.checked)} aria-invalid={Boolean(errorFor(key))} /><span>{c(values[key] ? "On" : "Off")}</span></label>);

  const hasError = (...keys: GenerationField[]) => keys.some((key) => Boolean(errorFor(key)));

  return <div className="pipeline-controls field--wide" aria-describedby="pipeline-stage-hint">
    <p className="sr-only" id="pipeline-stage-hint">{c("Stages run in order. Direct upscale cannot be combined with tiled redraw, SeedVR2, or blend.")}</p>
    {available("model-upscale") && toggle("pipeline-model-upscale", "modelUpscaleEnabled", "Direct model upscale")}
    {available("tiled-redraw") && toggle("pipeline-tiled-redraw", "tiledRedrawEnabled", "Tiled redraw")}
    {values.tiledRedrawEnabled && <StudioDisclosure
      id="tiled-redraw-settings" title={c("Tiled redraw settings")}
      forceOpen={hasError("tiledRedrawUpscaleModel", "tiledRedrawUpscaleBy", "tiledRedrawSteps", "tiledRedrawSampler", "tiledRedrawScheduler", "tiledRedrawDenoise", "tiledRedrawTraversal", "tiledRedrawSeed")}
    >
      {select("tiled-redraw-model", "tiledRedrawUpscaleModel", "Upscale model", upscalers(values.tiledRedrawUpscaleModel))}
      {number("tiled-redraw-scale", "tiledRedrawUpscaleBy", "Redraw scale", 1, 4, 0.5)}
      {number("tiled-redraw-steps", "tiledRedrawSteps", "Redraw steps", 1, 100, 1)}
      {select("tiled-redraw-sampler", "tiledRedrawSampler", "Sampler", choices(enhancement?.samplers, values.tiledRedrawSampler))}
      {select("tiled-redraw-scheduler", "tiledRedrawScheduler", "Scheduler", choices(enhancement?.schedulers, values.tiledRedrawScheduler))}
      {number("tiled-redraw-denoise", "tiledRedrawDenoise", "Denoise", 0, 1, 0.05)}
      {select("tiled-redraw-traversal", "tiledRedrawTraversal", "Traversal", choices(["checkerboard", "linear", "disabled"], values.tiledRedrawTraversal))}
      {number("tiled-redraw-seed", "tiledRedrawSeed", "Seed", 0, Number.MAX_SAFE_INTEGER, 1)}
    </StudioDisclosure>}
    {values.tiledRedrawEnabled && <>
      {toggle("color-match-enabled", "colorMatchEnabled", "ColorMatch")}
      {values.colorMatchEnabled && <StudioDisclosure
        id="color-match-settings" title={c("ColorMatch settings")}
        forceOpen={hasError("colorMatchMethod", "colorMatchStrength")}
      >
        {select("color-match-method", "colorMatchMethod", "Color matching", choices(enhancement?.color_match_methods, values.colorMatchMethod))}
        {number("color-match-strength", "colorMatchStrength", "Color match strength", 0, 1, 0.05)}
      </StudioDisclosure>}
    </>}
    {available("seedvr2") && toggle("pipeline-seedvr2", "seedvr2Enabled", "SeedVR2")}
    {values.seedvr2Enabled && <StudioDisclosure
      id="seedvr2-settings" title={c("SeedVR2 settings")}
      forceOpen={hasError("seedvr2Model", "seedvr2Resolution", "seedvr2MaxResolution", "seedvr2ColorCorrection", "seedvr2Seed")}
    >
      {select("seedvr2-model", "seedvr2Model", "SeedVR2 model", choices(enhancement?.seedvr2_models, values.seedvr2Model))}
      {number("seedvr2-resolution", "seedvr2Resolution", "Output longest side", 64, 4096, 1)}
      {number("seedvr2-max-resolution", "seedvr2MaxResolution", "Maximum resolution", 64, 4096, 1)}
      {select("seedvr2-color-correction", "seedvr2ColorCorrection", "Color correction", choices(enhancement?.color_corrections, values.seedvr2ColorCorrection))}
      {number("seedvr2-seed", "seedvr2Seed", "Seed", 0, 4294967295, 1)}
    </StudioDisclosure>}
    {available("blend") && toggle("pipeline-blend", "blendEnabled", "Final blend")}
    {values.blendEnabled && <div id="pipeline-blend-controls" className="pipeline-blend-controls">
      {field("blend-preset", "blendUpscaleModel", "Blend preset",
        <Select
          id="blend-preset"
          compact
          value={matchedBlendPreset?.id ?? "__custom__"}
          options={blendPresetOptions}
          onChange={selectBlendPreset}
          invalid={Boolean(errorFor("blendUpscaleModel") || errorFor("blendRefinerModel"))}
        />,
        "Recommended upscaler and refiner pairing for conventional detail.",
      )}
      {field("blend-factor", "blendFactor", "Conventional detail", <div className="generation-settings__steps">
        <input id="blend-factor" className="slider" type="range" min="0" max="1" step="0.05" value={values.blendFactor} onChange={(event) => onChange("blendFactor", event.target.value)} onBlur={() => onBlur("blendFactor")} aria-invalid={Boolean(errorFor("blendFactor"))} />
        <output htmlFor="blend-factor">{Math.round(Number(values.blendFactor) * 100)}%</output>
      </div>, "0 keeps SeedVR2; 1 uses all conventional detail. The selected type supplies the initial value.")}
    </div>}
  </div>;
}
