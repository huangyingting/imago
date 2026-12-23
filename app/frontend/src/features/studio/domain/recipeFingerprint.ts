import type { GenerationFormValues } from "../../../lib/generation";

/** The prompt and edit inputs of one image: applying a recipe keeps them. */
const IMAGE_INPUT_FIELDS = [
  "prompt",
  "editMode",
  "editSource",
  "editReferences",
  "editMask",
  "editStrength",
  "editResolution",
  "editUseSourceSize",
] as const satisfies readonly (keyof GenerationFormValues)[];

export type ImageInputs = Pick<GenerationFormValues, (typeof IMAGE_INPUT_FIELDS)[number]>;

/** The per-image inputs of ``values``, carried over when a recipe replaces the form. */
export function imageInputs(values: GenerationFormValues): ImageInputs {
  return Object.fromEntries(
    IMAGE_INPUT_FIELDS.map((field) => [field, values[field]]),
  ) as ImageInputs;
}

// Per-image inputs that never belong to a recipe: the prompt, edit sources and
// structure references, plus Visual Relay selector IDs (the resolved prefixes
// are compared instead).
const TRANSIENT_FIELDS = new Set<keyof GenerationFormValues>([
  ...IMAGE_INPUT_FIELDS,
  "structureControlMode",
  "structureControlStrength",
  "visualRelaySourcePreset",
  "visualRelayTargetPreset",
]);

export function canonicalRecipeFingerprint(values: GenerationFormValues): string {
  const normalized: Partial<GenerationFormValues> = {
    ...values,
    promptStyle: values.promptStyle || "off",
    // Recipes store a prefix only for the custom style.
    promptPrefix: values.promptStyle === "custom" ? values.promptPrefix : "",
    workflow: values.workflow !== "standard" ? values.workflow : undefined,
  };
  const keys = (Object.keys(normalized) as (keyof GenerationFormValues)[])
    .filter((key) => !TRANSIENT_FIELDS.has(key))
    .sort();
  return JSON.stringify(Object.fromEntries(keys.map((key) => [key, normalized[key]])));
}
