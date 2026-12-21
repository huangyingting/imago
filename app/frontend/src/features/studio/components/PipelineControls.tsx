import { Fragment } from "react";

import { Select } from "../../../components/Select";
import { expectedOutputSize, type GenerationField, type GenerationFormValues } from "../../../lib/generation";
import type { ComposerOptions } from "../../../types/api";
import type { ComposerTranslate } from "../text";
import { StudioDisclosure } from "./StudioDisclosure";
import { StudioField as Field } from "./StudioField";

type PipelineField = "modelUpscaleModel" | "modelUpscaleResolution" | "tiledRedrawModel" | "tiledRedrawUpscaleModel" | "tiledRedrawUpscaleBy" | "tiledRedrawSteps" | "tiledRedrawSampler" | "tiledRedrawScheduler" | "tiledRedrawDenoise" | "tiledRedrawTraversal" | "tiledRedrawSeed" | "colorMatchMethod" | "colorMatchStrength" | "seedvr2Model" | "seedvr2Resolution" | "seedvr2MaxResolution" | "seedvr2ColorCorrection" | "seedvr2Seed" | "blendUpscaleModel" | "blendRefinerModel" | "blendFactor" | "blendMode";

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
  const refinementModels = enhancement?.refinement_models ?? [];
  const tiledRedrawNative = available("tiled-redraw");
  const tiledRedrawAvailable = tiledRedrawNative || refinementModels.length > 0;
  const refinementChoices = [
    ...(tiledRedrawNative
      ? [{
          value: "",
          label: c("Same as base model"),
          hint: backend?.model_label ?? backend?.display_name,
        }]
      : []),
    ...Array.from(new Set([...refinementModels, ...(values.tiledRedrawModel ? [values.tiledRedrawModel] : [])])).map((value) => {
      const meta = options?.model_backends?.[value];
      const fallbackLabel = value.split("/").pop() ?? value;
      return {
        value,
        label: meta?.model_label || fallbackLabel,
        hint: meta?.model_badge || meta?.display_name,
        group: meta?.family_label,
      };
    }),
  ];
  const refineModelId = values.tiledRedrawModel || values.model;
  const refineBackend = options?.model_backends?.[refineModelId];
  const refineSupportsLoras = Boolean(refineBackend && refineBackend.lora_formats.length > 0);
  const refineLoraCandidates = refineSupportsLoras
    ? (options?.lora_collections ?? []).flatMap((collection) => {
        const families = refineBackend?.lora_families ?? [];
        return collection.items
          .filter((item) => {
            if (families.length === 0) return true;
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
            return targets.some((f) => families.includes(f));
          })
          .map((item) => ({
            value: item.path,
            label: item.label,
            hint: collection.label,
            group: collection.label,
            defaultStrength: item.default_strength,
          }));
      })
    : [];
  const availableRefineLoraChoices = refineLoraCandidates.filter(
    (item) => !values.tiledRedrawLoras.some((entry) => entry.name === item.value),
  );
  const addRefineLora = (path: string) => {
    const match = refineLoraCandidates.find((item) => item.value === path);
    if (!match) return;
    onFields({
      tiledRedrawLoras: [
        ...values.tiledRedrawLoras,
        { name: path, strength: match.defaultStrength, triggers: [] },
      ],
    });
  };
  const updateRefineLoraStrength = (index: number, raw: string) => {
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return;
    onFields({
      tiledRedrawLoras: values.tiledRedrawLoras.map((entry, idx) =>
        idx === index ? { ...entry, strength: parsed } : entry,
      ),
    });
  };
  const removeRefineLora = (index: number) => {
    onFields({
      tiledRedrawLoras: values.tiledRedrawLoras.filter((_, idx) => idx !== index),
    });
  };
  const selectRefineModel = (modelName: string) => {
    const targetModel = modelName || values.model;
    const nextBackend = options?.model_backends?.[targetModel];
    const prevFamily = refineBackend?.family;
    const nextFamily = nextBackend?.family;
    const resetLoras =
      !nextBackend?.lora_formats.length || (prevFamily && nextFamily && prevFamily !== nextFamily);
    const rd = nextBackend?.refine_defaults;
    if (!rd) {
      onFields({
        tiledRedrawModel: modelName,
        ...(resetLoras ? { tiledRedrawLoras: [] } : {}),
      });
      return;
    }
    const longestSide = Math.max(Number(values.width) || 0, Number(values.height) || 0);
    const upscaleBy = longestSide >= rd.large_canvas_threshold
      ? rd.large_canvas_upscale_by
      : rd.upscale_by;
    onFields({
      tiledRedrawModel: modelName,
      ...(resetLoras ? { tiledRedrawLoras: [] } : {}),
      tiledRedrawSteps: String(rd.steps),
      tiledRedrawDenoise: String(rd.denoise),
      tiledRedrawSampler: rd.sampler,
      tiledRedrawScheduler: rd.scheduler,
      tiledRedrawUpscaleBy: String(upscaleBy),
      colorMatchEnabled: rd.color_match,
    });
  };
  const choices = (items: string[] | undefined, current: string, none = false) => [
    ...(none ? [{ value: "", label: c("None") }] : []),
    ...Array.from(new Set([...(items ?? []), ...(current ? [current] : [])])).map((value) => ({ value, label: value })),
  ];
  const upscalers = (current: string, none = false) => [
    ...(none ? [{ value: "", label: c("None") }] : []),
    ...(enhancement?.upscale_model_options ?? []).map((item) => ({ value: item.id, label: c(item.label), hint: item.description ? c(item.description) : undefined })),
    ...Array.from(new Set([...(enhancement?.upscale_models ?? []), ...(current ? [current] : [])])).filter((value) => !enhancement?.upscale_model_options?.some((item) => item.id === value)).map((value) => ({ value, label: value })),
  ];
  const refiners = (current: string) => {
    const names = enhancement?.refiner_models ?? (enhancement?.upscale_models ?? []).filter((name) => /^1x/i.test(name));
    return [
      { value: "", label: c("None") },
      ...upscalers("", false).filter((item) => names.includes(item.value)),
      ...(current && !names.includes(current) ? [{ value: current, label: `${current} (${c("Invalid: 1x required")})` }] : []),
    ];
  };
  const blendUpscalers = (current: string) => {
    const refinerNames = new Set(
      enhancement?.refiner_models ?? (enhancement?.upscale_models ?? []).filter((name) => /^1x/i.test(name)),
    );
    return upscalers(current, false).filter(
      (item) => item.value === current || !refinerNames.has(item.value),
    );
  };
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
  const select = (id: string, key: PipelineField, label: string, items: { value: string; label: string; hint?: string }[], hint?: string) => {
    const raw = String(values[key]);
    const effective = items.some((item) => item.value === raw) ? raw : (items[0]?.value ?? raw);
    return field(id, key, label,
      <Select id={id} compact value={effective} options={items} onChange={(value) => onChange(key, value)} invalid={Boolean(errorFor(key))} />, hint);
  };
  const toggle = (id: string, key: "modelUpscaleEnabled" | "tiledRedrawEnabled" | "seedvr2Enabled" | "blendEnabled" | "colorMatchEnabled", label: string, hint?: string) => field(id, key, label,
    <label className="field__switch" htmlFor={id}><input id={id} type="checkbox" checked={values[key]} onChange={(event) => onStage(key, event.target.checked)} aria-invalid={Boolean(errorFor(key))} /><span>{c(values[key] ? "On" : "Off")}</span></label>, hint);

  const hasError = (...keys: GenerationField[]) => keys.some((key) => Boolean(errorFor(key)));

  const baseW = Number(values.width);
  const baseH = Number(values.height);
  const baseDim = values.editMode && values.editUseSourceSize
    ? c("Match source")
    : Number.isFinite(baseW) && Number.isFinite(baseH) && baseW > 0 && baseH > 0
      ? `${baseW}×${baseH}` : "";
  const redrawSize = values.tiledRedrawEnabled
    ? expectedOutputSize({ ...values, seedvr2Enabled: false, modelUpscaleEnabled: false })
    : null;
  const finalSize = expectedOutputSize(values);
  const refineTargetModel = values.tiledRedrawModel || values.model;
  const refineBackendLabel = options?.model_backends?.[refineTargetModel]?.display_name ?? refineTargetModel;
  const flowSteps: Array<{ key: string; label: string; detail?: string }> = [
    {
      key: "base",
      label: c("Base"),
      detail: [backend?.display_name, baseDim].filter(Boolean).join(" · ") || undefined,
    },
  ];
  if (values.dlss5Enabled && values.dlss5Position === "before-upscale") {
    flowSteps.push({ key: "dlss5-before", label: "DLSS 5" });
  }
  if (values.modelUpscaleEnabled) {
    flowSteps.push({
      key: "direct",
      label: c("Direct model upscale"),
      detail: finalSize ? `${finalSize.width}×${finalSize.height}` : undefined,
    });
  }
  if (values.tiledRedrawEnabled) {
    const strengthPct = `${Math.round((Number(values.tiledRedrawDenoise) || 0) * 100)}%`;
    flowSteps.push({
      key: "refine",
      label: c("Refine"),
      detail: [
        refineBackendLabel,
        redrawSize ? `${redrawSize.width}×${redrawSize.height}` : "",
        strengthPct,
      ].filter(Boolean).join(" · "),
    });
    if (values.colorMatchEnabled) {
      flowSteps.push({ key: "color-match", label: c("ColorMatch") });
    }
  }
  if (values.seedvr2Enabled) {
    flowSteps.push({
      key: "seedvr2",
      label: "SeedVR2",
      detail: finalSize ? `${finalSize.width}×${finalSize.height}` : undefined,
    });
    if (values.blendEnabled) {
      flowSteps.push({
        key: "blend",
        label: c("Blend"),
        detail: `${Math.round((Number(values.blendFactor) || 0) * 100)}%`,
      });
    }
  }
  if (values.finalCleanup) flowSteps.push({ key: "cleanup", label: c("Artifact cleanup") });
  if (values.restorationMode !== "off") flowSteps.push({ key: "restoration", label: c("Restoration") });
  if (values.tonalBalance) flowSteps.push({ key: "tonal", label: c("Tonal correction") });
  if (values.dlss5Enabled && values.dlss5Position !== "before-upscale") {
    flowSteps.push({ key: "dlss5-final", label: "DLSS 5" });
  }
  flowSteps.push({
    key: "format",
    label: values.outputFormat === "jpg" ? "JPEG" : values.outputFormat.toUpperCase(),
  });

  return <div className="pipeline-controls field--wide" aria-describedby="pipeline-stage-hint">
    <p className="sr-only" id="pipeline-stage-hint">{c("Stages run in order. Direct upscale cannot be combined with tiled redraw, SeedVR2, or blend.")}</p>
    <div id="pipeline-flow-summary" className="pipeline-flow" aria-label={c("Execution flow")}>
      {flowSteps.map((step, index) => (
        <Fragment key={step.key}>
          {index > 0 && <span className="pipeline-flow__arrow" aria-hidden="true">→</span>}
          <span className="pipeline-flow__step">
            <strong>{step.label}</strong>
            {step.detail ? <em>{step.detail}</em> : null}
          </span>
        </Fragment>
      ))}
    </div>
    {available("model-upscale") && toggle("pipeline-model-upscale", "modelUpscaleEnabled", "Direct model upscale", "Enlarge directly with an upscale model only. Fastest, without AI redraw.")}
    {tiledRedrawAvailable && toggle("pipeline-tiled-redraw", "tiledRedrawEnabled", "Tiled redraw", "Run a second-stage diffusion pass (same or different model) to refine skin and texture before final upscaling.")}
    {values.tiledRedrawEnabled && <div id="pipeline-redraw-controls" className="pipeline-blend-controls">
      {refinementChoices.length > 0 && field("tiled-redraw-refine-model", "tiledRedrawModel", "Refine model",
        <Select
          id="tiled-redraw-refine-model"
          compact
          showHintInTrigger
          value={
            refinementChoices.some((item) => item.value === values.tiledRedrawModel)
              ? values.tiledRedrawModel
              : (refinementChoices[0]?.value ?? values.tiledRedrawModel)
          }
          options={refinementChoices}
          onChange={selectRefineModel}
          invalid={Boolean(errorFor("tiledRedrawModel"))}
        />,
        "Reuse the base model or choose any installed refine-capable model; recommended steps and scale update automatically.",
      )}
      {field("tiled-redraw-denoise", "tiledRedrawDenoise", "Refine strength", <div className="generation-settings__steps">
        <input id="tiled-redraw-denoise" className="slider" type="range" min="0" max="1" step="0.05" value={values.tiledRedrawDenoise} onChange={(event) => onChange("tiledRedrawDenoise", event.target.value)} onBlur={() => onBlur("tiledRedrawDenoise")} aria-invalid={Boolean(errorFor("tiledRedrawDenoise"))} />
        <output htmlFor="tiled-redraw-denoise">{Math.round(Number(values.tiledRedrawDenoise) * 100)}%</output>
      </div>, "Lower stays closer to the base image; higher redraws more texture and fine detail.")}
      {refineSupportsLoras && (
        <div id="tiled-redraw-loras" className="refine-loras">
          {values.tiledRedrawLoras.length > 0 && (
            <div className="refine-loras__list">
              {values.tiledRedrawLoras.map((entry, index) => {
                const match = refineLoraCandidates.find((item) => item.value === entry.name);
                const label = match?.label ?? entry.name.split("/").pop()?.replace(/\.[^.]+$/, "") ?? entry.name;
                return (
                  <div className="refine-loras__item" key={entry.name}>
                    <span className="refine-loras__name">{label}</span>
                    <input
                      type="number"
                      className="refine-loras__strength"
                      min="-4"
                      max="4"
                      step="0.05"
                      aria-label={`${label} ${c("Strength")}`}
                      value={entry.strength}
                      onChange={(event) => updateRefineLoraStrength(index, event.target.value)}
                    />
                    <button
                      type="button"
                      className="button button--ghost button--sm"
                      onClick={() => removeRefineLora(index)}
                    >
                      {c("Remove")}
                    </button>
                  </div>
                );
              })}
            </div>
          )}
          {availableRefineLoraChoices.length > 0 && field(
            "tiled-redraw-add-lora",
            "tiledRedrawLoras",
            "Refine LoRAs",
            <Select
              id="tiled-redraw-add-lora"
              compact
              value=""
              placeholder={c("Add refine LoRA")}
              options={availableRefineLoraChoices}
              onChange={addRefineLora}
            />,
            "Attach independent LoRAs exclusively to the refine diffusion stage.",
          )}
        </div>
      )}
      <StudioDisclosure
        id="tiled-redraw-settings" title={c("Advanced redraw settings")}
        forceOpen={hasError("tiledRedrawUpscaleModel", "tiledRedrawUpscaleBy", "tiledRedrawSteps", "tiledRedrawSampler", "tiledRedrawScheduler", "tiledRedrawTraversal", "tiledRedrawSeed")}
      >
        {select("tiled-redraw-model", "tiledRedrawUpscaleModel", "Upscale model", blendUpscalers(values.tiledRedrawUpscaleModel))}
        {number("tiled-redraw-scale", "tiledRedrawUpscaleBy", "Redraw scale", 1, 4, 0.5)}
        {number("tiled-redraw-steps", "tiledRedrawSteps", "Redraw steps", 1, 100, 1)}
        {select("tiled-redraw-sampler", "tiledRedrawSampler", "Sampler", choices(enhancement?.samplers, values.tiledRedrawSampler))}
        {select("tiled-redraw-scheduler", "tiledRedrawScheduler", "Scheduler", choices(enhancement?.schedulers, values.tiledRedrawScheduler))}
        {select("tiled-redraw-traversal", "tiledRedrawTraversal", "Traversal", choices(["checkerboard", "linear", "disabled"], values.tiledRedrawTraversal))}
        {field(
          "tiled-redraw-seed",
          "tiledRedrawSeed",
          "Seed",
          <div className="seed-inline">
            <input
              id="tiled-redraw-seed"
              type="text"
              inputMode="numeric"
              value={String(values.tiledRedrawSeed)}
              onChange={(event) => onChange("tiledRedrawSeed", event.target.value)}
              onBlur={() => onBlur("tiledRedrawSeed")}
              aria-invalid={Boolean(errorFor("tiledRedrawSeed"))}
            />
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={() => onChange("tiledRedrawSeed", "random")}
            >
              {c("Random")}
            </button>
          </div>,
          "Enter a fixed seed or click Random for fresh texture per render.",
        )}
      </StudioDisclosure>
    </div>}
    {values.tiledRedrawEnabled && <>
      {toggle("color-match-enabled", "colorMatchEnabled", "ColorMatch", "Pull tiled-redraw colors back to match the original image.")}
      {values.colorMatchEnabled && <StudioDisclosure
        id="color-match-settings" title={c("ColorMatch settings")}
        forceOpen={hasError("colorMatchMethod", "colorMatchStrength")}
      >
        {select("color-match-method", "colorMatchMethod", "Color matching", choices(enhancement?.color_match_methods, values.colorMatchMethod))}
        {number("color-match-strength", "colorMatchStrength", "Color match strength", 0, 1, 0.05)}
      </StudioDisclosure>}
    </>}
    {available("seedvr2") && toggle("pipeline-seedvr2", "seedvr2Enabled", "SeedVR2", "AI diffusion super-resolution to 4K for rich, realistic textures.")}
    {values.seedvr2Enabled && <StudioDisclosure
      id="seedvr2-settings" title={c("SeedVR2 settings")}
      forceOpen={hasError("seedvr2Model", "seedvr2Resolution", "seedvr2MaxResolution", "seedvr2ColorCorrection", "seedvr2Seed", "seedvr2Degrid")}
    >
      {select("seedvr2-model", "seedvr2Model", "SeedVR2 model", choices(enhancement?.seedvr2_models, values.seedvr2Model))}
      {number("seedvr2-resolution", "seedvr2Resolution", "Output longest side", 64, 4096, 1)}
      {number("seedvr2-max-resolution", "seedvr2MaxResolution", "Maximum resolution", 64, 4096, 1)}
      {select("seedvr2-color-correction", "seedvr2ColorCorrection", "Color correction", choices(enhancement?.color_corrections, values.seedvr2ColorCorrection))}
      {field(
        "seedvr2-degrid",
        "seedvr2Degrid",
        "SeedVR2 degrid",
        <label className="field__switch" htmlFor="seedvr2-degrid">
          <input
            id="seedvr2-degrid"
            type="checkbox"
            checked={values.seedvr2Degrid}
            onChange={(event) => onFields({ seedvr2Degrid: event.target.checked })}
            aria-invalid={Boolean(errorFor("seedvr2Degrid"))}
          />
          <span>{c(values.seedvr2Degrid ? "On" : "Off")}</span>
        </label>,
        "Suppresses the subtle 2px micro-grid on 4K SeedVR2 and spatial upscaler outputs.",
      )}
      {number("seedvr2-seed", "seedvr2Seed", "Seed", 0, 4294967295, 1)}
    </StudioDisclosure>}
    {available("blend") && toggle("pipeline-blend", "blendEnabled", "Final blend", "Mix a conventional upscaler into SeedVR2 to keep faces and edges crisp.")}
    {values.blendEnabled && <div id="pipeline-blend-controls" className="pipeline-blend-controls">
      {field("blend-preset", "blendUpscaleModel", "Blend preset",
        <Select
          id="blend-preset"
          compact
          value={
            matchedBlendPreset?.id ??
            (blendPresetOptions.some((item) => item.value === "__custom__")
              ? "__custom__"
              : (blendPresetOptions[0]?.value ?? ""))
          }
          options={blendPresetOptions}
          onChange={selectBlendPreset}
          invalid={Boolean(errorFor("blendUpscaleModel") || errorFor("blendRefinerModel"))}
        />,
        "Recommended upscaler and refiner pairing for conventional detail.",
      )}
      {field("blend-factor", "blendFactor", "Conventional detail", <div className="generation-settings__steps">
        <input id="blend-factor" className="slider" type="range" min="0" max="1" step="0.05" value={values.blendFactor} onChange={(event) => onChange("blendFactor", event.target.value)} onBlur={() => onBlur("blendFactor")} aria-invalid={Boolean(errorFor("blendFactor"))} />
        <output htmlFor="blend-factor">{Math.round(Number(values.blendFactor) * 100)}%</output>
      </div>, "0% keeps pure SeedVR2; 100% uses only the conventional upscaler. 30–40% balances natural skin and crisp edges.")}
      <StudioDisclosure
        id="blend-models" title={c("Custom models")}
        forceOpen={hasError("blendUpscaleModel", "blendRefinerModel")}
      >
        {field("blend-upscale-model", "blendUpscaleModel", "Blend upscaler",
          <Select
            id="blend-upscale-model"
            compact
            value={values.blendUpscaleModel}
            options={blendUpscalers(values.blendUpscaleModel)}
            onChange={(value) => onFields({ blendUpscaleModel: value, blendMode: "normal" })}
            invalid={Boolean(errorFor("blendUpscaleModel"))}
          />,
          "Conventional upscaler used for the detail branch.",
        )}
        {field("blend-refiner-model", "blendRefinerModel", "Optional refiner",
          <Select
            id="blend-refiner-model"
            compact
            value={values.blendRefinerModel}
            options={refiners(values.blendRefinerModel)}
            onChange={(value) => onFields({ blendRefinerModel: value, blendMode: "normal" })}
            invalid={Boolean(errorFor("blendRefinerModel"))}
          />,
          "A 1x model can refine conventional detail before blending.",
        )}
      </StudioDisclosure>
    </div>}
  </div>;
}
