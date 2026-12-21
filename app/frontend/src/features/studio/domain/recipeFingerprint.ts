import type { GenerationFormValues } from "../../../lib/generation";

// Per-image inputs that never belong to a recipe: the prompt, edit sources and
// structure references, plus Visual Relay selector IDs (the resolved prefixes
// are compared instead).
const TRANSIENT_FIELDS = new Set<keyof GenerationFormValues>([
  "prompt",
  "editMode",
  "editSource",
  "editReferences",
  "editMask",
  "editStrength",
  "editResolution",
  "editUseSourceSize",
  "structureControlMode",
  "structureControlStrength",
  "structureControlType",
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
