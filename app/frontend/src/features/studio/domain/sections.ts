import type { GenerationField } from "../../../lib/generation";

export const STUDIO_SETTINGS_SECTIONS = [
  {
    group: "generation",
    id: "settings-generation",
    fields: [
      "performanceMode", "accelerationMode", "variationMode", "mossWorkflow", "model", "decodeVae",
      "dimensions", "width", "height",
      "steps", "seed", "sampler", "scheduler", "cfg", "editMode", "editSource", "editReferences", "editMask", "editStrength", "editResolution", "editUseSourceSize",
    ],
  },
  {
    group: "guidance",
    id: "settings-guidance",
    fields: ["structureControl", "structureControlType", "structureControlMode", "structureControlStrength", "visualRelayMode", "visualRelaySourcePreset", "visualRelaySourcePrefix", "visualRelayTargetPreset", "visualRelayTargetPrefix"],
  },
  { group: "style", id: "settings-style", fields: ["styleReference", "loras"] },
  { group: "character", id: "settings-character", fields: ["loras"] },
  { group: "human", id: "settings-human", fields: ["loras"] },
  { group: "image", id: "settings-image", fields: ["loras"] },
  { group: "negative", id: "settings-negative", fields: ["negativePrompt", "negativeGuidanceStrength", "negativeGuidanceSteps"] },
  { group: "checks", id: "settings-checks", fields: ["anatomyReview", "identity"] },
  {
    group: "upscale",
    id: "settings-upscale",
    fields: [
      "enhancementPreset",
      "enhancementRevision",
      "modelUpscaleEnabled",
      "modelUpscaleModel",
      "modelUpscaleResolution",
      "tiledRedrawEnabled",
      "tiledRedrawModel",
      "tiledRedrawLoras",
      "tiledRedrawUpscaleModel",
      "tiledRedrawUpscaleBy",
      "tiledRedrawSteps",
      "tiledRedrawSampler",
      "tiledRedrawScheduler",
      "tiledRedrawDenoise",
      "tiledRedrawTraversal",
      "tiledRedrawSeed",
      "colorMatchEnabled",
      "colorMatchMethod",
      "colorMatchStrength",
      "seedvr2Enabled",
      "seedvr2Model",
      "seedvr2Resolution",
      "seedvr2MaxResolution",
      "seedvr2ColorCorrection",
      "seedvr2Seed",
      "blendEnabled",
      "blendUpscaleModel",
      "blendRefinerModel",
      "blendFactor",
      "blendMode",
    ],
  },
  {
    group: "finishing",
    id: "settings-finishing",
    fields: [
      "finalCleanup",
      "finalCleanupStrength",
      "restorationMode",
      "restorationStrength",
      "tonalBalance",
      "dlss5Enabled",
      "dlss5Position",
      "dlss5Intensity",
      "dlss5Style",
      "dlss5Tone",
      "dlss5Structure",
      "dlss5Skin",
      "dlss5AutoMask",
      "dlss5Seed",
    ],
  },
  {
    group: "delivery",
    id: "settings-delivery",
    fields: [
      "outputSubdir",
      "outputFormat",
    ],
  },
] as const satisfies readonly {
  group: string;
  id: string;
  fields: readonly GenerationField[];
}[];

export type StudioSettingsGroup =
  (typeof STUDIO_SETTINGS_SECTIONS)[number]["group"];

export const STUDIO_SETTINGS_GROUPS =
  STUDIO_SETTINGS_SECTIONS.map((section) => section.group);

export const STUDIO_SETTINGS_FIELDS = Object.fromEntries(
  STUDIO_SETTINGS_SECTIONS.map((section) => [section.group, section.fields]),
) as unknown as Record<StudioSettingsGroup, readonly GenerationField[]>;

export const STUDIO_SECTION_ORDER = Object.fromEntries(
  STUDIO_SETTINGS_SECTIONS.map((section, order) => [section.id, order]),
) as Readonly<Record<string, number>>;
