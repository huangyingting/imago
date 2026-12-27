import { describe, expect, it } from "vitest";

import { canonicalRecipeFingerprint } from "../../src/features/studio/domain/recipeFingerprint";
import {
  planPromptQueue,
} from "../../src/features/studio/domain/promptQueue";
import { formatBytes } from "../../src/lib/format";
import {
  INITIAL_GENERATION_FORM,
  validateGenerationForm,
  type GenerationFormValues,
} from "../../src/lib/generation";
import {
  COMPOSER_LIMITS,
  DEFAULT_FORM,
  KREA2_MODEL,
  QWEN_MODEL,
  backendFor,
} from "../backendFixtures";

const FORM: GenerationFormValues = {
  ...DEFAULT_FORM,
  prompt: "  portrait in rain  ",
  negativePrompt: " text ",
  width: "1376",
  height: "2048",
  model: "portrait.safetensors",
  decodeVae: "Wan2.1_VAE.pth",
  seed: "18446744073709551615",
  steps: "10",
  cfg: "1",
  sampler: "euler",
  scheduler: "simple",
  negativeGuidanceStrength: "0",
  negativeGuidanceSteps: "5",
  finalCleanup: true,
  finalCleanupStrength: "0.35",
  restorationMode: "scunet-real-gan",
  restorationStrength: "0.7",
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

describe("canonicalRecipeFingerprint", () => {
  it("ignores prompt text and derivable Visual Relay selector IDs", () => {
    const changed = {
      ...FORM,
      prompt: "a different prompt",
      workflow: "standard",
      editMode: "instruction",
      editSource: "abc",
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

  it("does not depend on field order", () => {
    const reversed = Object.fromEntries(Object.entries(FORM).reverse()) as GenerationFormValues;
    expect(canonicalRecipeFingerprint(reversed)).toBe(canonicalRecipeFingerprint(FORM));
  });

  it("distinguishes MOSS workflows and every DLSS setting", () => {
    expect(canonicalRecipeFingerprint({ ...FORM, workflow: "two-pass" }))
      .not.toBe(canonicalRecipeFingerprint(FORM));
    const dlss = {
      ...FORM, dlss5Enabled: true, dlss5Position: "final", dlss5Intensity: "0.7",
      dlss5Style: "2", dlss5Tone: "0.8", dlss5Structure: "1.3", dlss5Skin: "0.2",
      dlss5AutoMask: false, dlss5Seed: "42",
    };
    expect(canonicalRecipeFingerprint(dlss)).not.toBe(canonicalRecipeFingerprint(FORM));
    for (const [field, value] of Object.entries({
      dlss5Position: "before-upscale",
      dlss5Style: "0", dlss5Intensity: "0.5", dlss5Tone: "1.5",
      dlss5Structure: "1", dlss5Skin: "-1", dlss5AutoMask: true,
      dlss5Seed: "generation",
    })) {
      expect(canonicalRecipeFingerprint({ ...dlss, [field]: value }))
        .not.toBe(canonicalRecipeFingerprint(dlss));
    }
  });
});

describe("planPromptQueue", () => {
  const queueForm: GenerationFormValues = {
    ...FORM,
    visualRelayMode: "off",
    loras: [],
  };

  it("accepts exactly 2 MiB of UTF-8 text across valid prompt lines", () => {
    const lines = Array.from(
      { length: 64 },
      (_, index) => "x".repeat(index === 63 ? 32_768 : 32_767),
    );
    const prompt = lines.join("\n");

    const plan = planPromptQueue({ ...queueForm, prompt }, true, "en-US", { limits: COMPOSER_LIMITS });

    expect(plan.totalBytes).toBe(COMPOSER_LIMITS.max_multiline_prompt_bytes);
    expect(plan.payloads).toHaveLength(64);
    expect(plan.validation.errors.prompt).toBeUndefined();
  });

  it("rejects aggregate text above 2 MiB before creating job payloads", () => {
    const lines = Array.from(
      { length: 64 },
      (_, index) => "x".repeat(index === 63 ? 32_768 : 32_767),
    );
    lines[0] += "x";

    const plan = planPromptQueue(
      { ...queueForm, prompt: lines.join("\n") },
      true,
      "en-US",
      { limits: COMPOSER_LIMITS },
    );

    expect(plan.totalBytes).toBe(COMPOSER_LIMITS.max_multiline_prompt_bytes + 1);
    expect(plan.payloads).toEqual([]);
    expect(plan.validation.errors.prompt).toBe(
      `Multiline prompt text must be at most ${formatBytes(COMPOSER_LIMITS.max_multiline_prompt_bytes)}.`,
    );
  });

  it("measures the multiline limit in UTF-8 bytes", () => {
    const prompt = Array.from(
      { length: 700 },
      () => "你".repeat(1_000),
    ).join("\n");
    expect(prompt.length).toBeLessThan(COMPOSER_LIMITS.max_multiline_prompt_bytes);

    const plan = planPromptQueue({ ...queueForm, prompt }, true, "zh-CN", { limits: COMPOSER_LIMITS });

    expect(plan.totalBytes).toBeGreaterThan(COMPOSER_LIMITS.max_multiline_prompt_bytes);
    expect(plan.payloads).toEqual([]);
    expect(plan.validation.errors.prompt).toBe(
      `多行提示词文本总大小最多为 ${formatBytes(COMPOSER_LIMITS.max_multiline_prompt_bytes)}。`,
    );
  });

  it("attaches the same structure reference to every queued prompt", () => {
    const reference = {
      id: "d".repeat(32),
      url: `/v1/identity-references/${"d".repeat(32)}`,
    };
    const plan = planPromptQueue(
      {
        ...queueForm, model: KREA2_MODEL, decodeVae: "", prompt: "first scene\n\nsecond scene",
        // Hydration selects the server's default structure mode and strength.
        structureControlMode: "fast",
        structureControlStrength: "1",
      },
      true,
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
        structureControlAvailable: true,
        structureControlReference: reference,
      },
    );

    expect(plan.payloads).toHaveLength(2);
    expect(plan.sourceLines).toEqual([1, 3]);
    const structure = {
      mode: "structure", images: { structure: [reference.id] }, variant: "fast", strength: 1,
    };
    expect(plan.payloads.map((payload) => payload.references)).toEqual([structure, structure]);
  });
});

describe("Qwen Image 2.1 multi-image edit and remove background", () => {
  // Qwen Image 2.1 as the service publishes it.
  const qwenBackend = backendFor(QWEN_MODEL);

  it("submits multi-image edit references and sizing metadata", () => {
    const result = validateGenerationForm(
      {
        ...FORM,
        model: "qwen_image_2.1_bf16.safetensors",
        decodeVae: "",
        prompt: "Place <image2> on the table in <image1>",
        width: "1024",
        height: "1024",
        steps: "25",
        cfg: "1",
        sampler: "euler",
        scheduler: "simple",
        loras: [],
        visualRelayMode: "off",
        tiledRedrawEnabled: false,
        negativeGuidanceStrength: "0",
        negativeGuidanceSteps: "2",
        editMode: "instruction",
        editSource: "ref1",
        editReferences: ["ref2", "ref3"],
        editResolution: "1024",
        editUseSourceSize: true,
      },
      "en-US",
      { backend: qwenBackend },
    );
    expect(result.errors).toEqual({});
    // The panel's first image is the declared source; the rest are references.
    expect(result.payload?.references).toEqual({
      mode: "instruction",
      images: { source: ["ref1"], reference: ["ref2", "ref3"] },
      resolution: 1024,
      use_source_size: true,
    });
  });

  it("checks the edit reference resolution against the service's bound", () => {
    const { max, multiple } = COMPOSER_LIMITS.reference_resolution;
    const edit = (editResolution: string) => validateGenerationForm(
      {
        ...FORM,
        model: "qwen_image_2.1_bf16.safetensors",
        decodeVae: "",
        width: "1024",
        height: "1024",
        steps: "25",
        loras: [],
        editMode: "instruction",
        editSource: "ref1",
        editResolution,
      },
      "en-US",
      { backend: qwenBackend, limits: COMPOSER_LIMITS },
    ).errors.editResolution;
    const message = `Reference resolution must be 0 or a multiple of ${multiple} up to ${max}.`;
    expect(edit(String(max))).toBeUndefined();
    expect(edit("0")).toBeUndefined();
    expect(edit(String(max + multiple))).toBe(message);
    expect(edit(String(multiple + 1))).toBe(message);
    expect(edit("1024.5")).toBe("Reference resolution must be a whole number.");
  });

  it("allows blank prompt and promotes PNG format for remove_background", () => {
    const result = validateGenerationForm(
      {
        ...FORM,
        model: "qwen_image_2.1_bf16.safetensors",
        decodeVae: "",
        prompt: "",
        width: "1024",
        height: "1024",
        steps: "25",
        cfg: "1",
        sampler: "euler",
        scheduler: "simple",
        loras: [],
        visualRelayMode: "off",
        tiledRedrawEnabled: false,
        negativeGuidanceStrength: "0",
        negativeGuidanceSteps: "2",
        outputFormat: "jpg",
        editMode: "remove_background",
        editSource: "ref1",
        editResolution: "1024",
        editUseSourceSize: true,
      },
      "en-US",
      { backend: qwenBackend, limits: COMPOSER_LIMITS },
    );
    expect(result.errors).toEqual({});
    expect(result.payload?.output?.format).toBe(COMPOSER_LIMITS.alpha_output_format);
    expect(result.payload?.references?.mode).toBe("remove_background");
  });
});

describe("settings section summaries", () => {
  const text = (key: string, params?: Record<string, string | number>) =>
    params ? key.replace(/\{(\w+)\}/g, (_match, name: string) => String(params[name])) : key;

  it("summarizes base generation from the form and the model", async () => {
    const { generationSummary } = await import("../../src/features/studio/domain/presentation");
    const values = { ...INITIAL_GENERATION_FORM, accelerationMode: "turbo", sampler: "euler", scheduler: "simple", cfg: "1" };
    expect(generationSummary(values as typeof INITIAL_GENERATION_FORM, { workflowLabel: "Fast", quantizedModel: false, steps: 4 }, text))
      .toBe("Fast · INT8 Turbo · 4 steps · euler / simple · CFG 1");
    expect(generationSummary(values as typeof INITIAL_GENERATION_FORM, { workflowLabel: null, quantizedModel: true, steps: 4 }, text))
      .toBe("4 steps · euler / simple · CFG 1");
  });

  it("lists the enabled enhancements, or says they are optional", async () => {
    const { finishingSummary } = await import("../../src/features/studio/domain/presentation");
    expect(finishingSummary({ ...INITIAL_GENERATION_FORM, finalCleanup: false, restorationMode: "off", tonalBalance: false, dlss5Enabled: false }, undefined, text))
      .toBe("Optional enhancements");
    expect(finishingSummary(
      { ...INITIAL_GENERATION_FORM, finalCleanup: true, restorationMode: "off", tonalBalance: true, dlss5Enabled: true, dlss5Position: "before-upscale" },
      undefined,
      text,
    )).toBe("Artifact cleanup · Tonal correction · DLSS 5 before upscaling");
  });
});
