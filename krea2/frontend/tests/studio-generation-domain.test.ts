import { describe, expect, it } from "vitest";

import {
  canonicalRecipeFingerprint,
  generationFormFromSpec,
  generationSpecFromForm,
  generationSpecFromJobSubmission,
  generationSpecFromRecipeSettings,
  jobSubmissionFromGenerationSpec,
  recipeSettingsFromGenerationSpec,
  STUDIO_GENERATION_SPEC_VERSION,
} from "../src/features/studio/domain/generationSpec";
import {
  INITIAL_GENERATION_FORM,
  type GenerationFormValues,
} from "../src/lib/generation";

const FORM: GenerationFormValues = {
  ...INITIAL_GENERATION_FORM,
  prompt: "  portrait in rain  ",
  negativePrompt: " text ",
  width: "1376",
  height: "2048",
  model: "portrait.safetensors",
  seed: "18446744073709551615",
  steps: "10",
  cfg: "1",
  sampler: "euler",
  scheduler: "simple",
  negativeGuidanceStrength: "0",
  negativeGuidanceSteps: "5",
  anatomyReview: false,
  finalCleanup: true,
  finalCleanupStrength: "0.35",
  tonalBalance: true,
  visualRelayMode: "fidelity",
  visualRelaySourcePreset: "editorial-caricature",
  visualRelaySourcePrefix: "flat source",
  visualRelayTargetPreset: "cinematic-photo",
  visualRelayTargetPrefix: "photo target",
  outputSubdir: "campaign/portraits",
  outputFormat: "webp",
  loras: [{
    name: "styles/editorial.safetensors",
    strength: -0.4,
    triggers: ["editorial"],
  }],
};

describe("StudioGenerationSpec", () => {
  it("round-trips every flat form field through the versioned nested model", () => {
    const spec = generationSpecFromForm(FORM);

    expect(spec.version).toBe(STUDIO_GENERATION_SPEC_VERSION);
    expect(Object.keys(spec)).toEqual([
      "version",
      "prompt",
      "canvas",
      "mode",
      "render",
      "conditioning",
      "quality",
      "postprocess",
      "output",
    ]);
    expect(generationFormFromSpec(spec)).toEqual(FORM);
  });

  it("round-trips the existing job submission shape without new wire fields", () => {
    const spec = generationSpecFromForm(FORM);
    const submission = jobSubmissionFromGenerationSpec(spec);
    const restored = generationSpecFromJobSubmission(submission, spec);

    expect(jobSubmissionFromGenerationSpec(restored)).toEqual(submission);
    expect(Object.keys(submission).sort()).toEqual([
      "enhancement",
      "output",
      "params",
      "prompt",
    ]);
    expect(submission).not.toHaveProperty("version");
  });

  it("normalizes whitespace around the existing random seed token", () => {
    const spec = generationSpecFromForm({
      ...FORM,
      seed: " RANDOM ",
    });

    expect(jobSubmissionFromGenerationSpec(spec).params?.seed).toBe("random");
  });

  it("round-trips the existing recipe settings shape", () => {
    const spec = generationSpecFromForm(FORM);
    const settings = recipeSettingsFromGenerationSpec(spec);
    const restored = generationSpecFromRecipeSettings(settings, spec);

    expect(recipeSettingsFromGenerationSpec(restored)).toEqual(settings);
    expect(Object.keys(settings).sort()).toEqual([
      "enhancement",
      "output",
      "params",
    ]);
    expect(settings).not.toHaveProperty("version");
  });

  it("uses recipe-v1 defaults when legacy cleanup fields are absent", () => {
    const spec = generationSpecFromForm(FORM);
    const settings = recipeSettingsFromGenerationSpec(spec);
    delete settings.params.final_cleanup;
    delete settings.params.final_cleanup_strength;

    const restored = generationSpecFromRecipeSettings(
      settings,
      generationSpecFromForm({
        ...FORM,
        finalCleanup: true,
        finalCleanupStrength: "0.9",
      }),
    );

    expect(restored.postprocess.finalCleanup).toEqual({
      enabled: false,
      strength: "0.4",
    });
  });
});

describe("canonicalRecipeFingerprint", () => {
  it("ignores prompt text and derivable Visual Relay selector IDs", () => {
    const changed = {
      ...FORM,
      prompt: "a different prompt",
      visualRelaySourcePreset: "custom",
      visualRelayTargetPreset: "renamed-catalog-entry",
    };

    expect(canonicalRecipeFingerprint(changed)).toBe(
      canonicalRecipeFingerprint(FORM),
    );
  });

  it("preserves exact resolved values and versioned finish preset references", () => {
    expect(canonicalRecipeFingerprint({
      ...FORM,
      visualRelaySourcePrefix: "different source",
    })).not.toBe(canonicalRecipeFingerprint(FORM));
    expect(canonicalRecipeFingerprint({
      ...FORM,
      enhancementRevision: "2",
    })).not.toBe(canonicalRecipeFingerprint(FORM));
  });
});
