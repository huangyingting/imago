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
import { formFromRecipe } from "../src/features/studio/domain/hydration";
import {
  MAX_MULTILINE_PROMPT_BYTES,
  planPromptQueue,
} from "../src/features/studio/domain/promptQueue";
import {
  INITIAL_GENERATION_FORM,
  validateGenerationForm,
  type GenerationFormValues,
} from "../src/lib/generation";
import type { ModelBackend } from "../src/types/api";
import type { Recipe } from "../src/types/api";

const FORM: GenerationFormValues = {
  ...INITIAL_GENERATION_FORM,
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
  anatomyReview: false,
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

describe("StudioGenerationSpec", () => {
  it("preserves the opt-in MOSS workflow through form, job and recipe round trips", () => {
    const form = {
      ...FORM, model: "pornmasterMoss_v1.safetensors", decodeVae: "",
      mossWorkflow: "two-pass" as const, steps: "25",
      sampler: "er_sde" as const, scheduler: "beta" as const,
    };
    const spec = generationSpecFromForm(form);
    expect(generationFormFromSpec(spec)).toEqual(form);
    const submission = jobSubmissionFromGenerationSpec(spec);
    expect(submission.params?.moss_workflow).toBe("two-pass");
    const settings = recipeSettingsFromGenerationSpec(spec);
    expect(settings.params.moss_workflow).toBe("two-pass");
    expect(generationSpecFromRecipeSettings(settings, generationSpecFromForm(FORM)).render.mossWorkflow)
      .toBe("two-pass");
    expect(canonicalRecipeFingerprint(form)).not.toBe(canonicalRecipeFingerprint({
      ...form, mossWorkflow: "standard",
    }));
    delete settings.params.moss_workflow;
    expect(generationSpecFromRecipeSettings(settings, spec).render.mossWorkflow).toBe("standard");
    const standard = generationSpecFromForm({
      ...form, mossWorkflow: "standard", sampler: "euler", scheduler: "moss", steps: "50",
    });
    // Standard is the service's default for MOSS models; only explicit
    // workflow choices travel.
    expect(jobSubmissionFromGenerationSpec(standard).params).not.toHaveProperty("moss_workflow");
  });

  it.each(["before-upscale", "final"])("round-trips %s DLSS through jobs and named recipes", (position) => {
    const form = {
      ...FORM,
      modelUpscaleEnabled: true,
      modelUpscaleModel: "direct.pth",
      modelUpscaleResolution: "3072",
      seedvr2Enabled: false,
      blendEnabled: false,
      dlss5Enabled: true,
      dlss5Position: position,
      dlss5Intensity: "0.7",
      dlss5Style: "2",
      dlss5Tone: "0.8",
      dlss5Structure: "1.3",
      dlss5Skin: "0.2",
      dlss5AutoMask: false,
      dlss5Seed: "42",
    };
    const spec = generationSpecFromForm(form);
    expect(generationFormFromSpec(spec)).toEqual(form);
    const settings = recipeSettingsFromGenerationSpec(spec);
    expect(settings.enhancement?.model_upscale).toEqual({
      enabled: true, model: "direct.pth", resolution: 3072,
    });
    expect(settings.enhancement?.dlss5).toEqual({
      position,
      enabled: true, intensity: 0.7, style: 2, tone: 0.8,
      structure: 1.3, skin: 0.2, auto_mask: false, seed: 42,
    });
    expect(recipeSettingsFromGenerationSpec(
      generationSpecFromRecipeSettings(settings, generationSpecFromForm(FORM)),
    )).toEqual(settings);
    const submission = jobSubmissionFromGenerationSpec(spec);
    expect(jobSubmissionFromGenerationSpec(
      generationSpecFromJobSubmission(submission, generationSpecFromForm(FORM)),
    )).toEqual(submission);
    expect(canonicalRecipeFingerprint(form)).not.toBe(canonicalRecipeFingerprint({
      ...form, dlss5Enabled: false,
    }));
    for (const [field, value] of Object.entries({
      dlss5Position: position === "final" ? "before-upscale" : "final",
      dlss5Style: "0", dlss5Intensity: "0.5", dlss5Tone: "1.5",
      dlss5Structure: "1", dlss5Skin: "-1", dlss5AutoMask: true,
      dlss5Seed: "generation",
    })) {
      expect(canonicalRecipeFingerprint({ ...form, [field]: value }))
        .not.toBe(canonicalRecipeFingerprint(form));
    }
  });

  it("keeps generation-derived DLSS seeds in historical recipes and retries", () => {
    const spec = generationSpecFromForm(FORM);
    const settings = recipeSettingsFromGenerationSpec(spec);
    settings.enhancement!.dlss5 = { enabled: true, intensity: 0.7 };
    const restored = generationSpecFromRecipeSettings(settings, spec);
    expect(restored.postprocess.dlss5).toEqual({
      position: "final",
      enabled: true, intensity: "0.7", style: "0", tone: "1",
      structure: "1", skin: "-1", autoMask: true, seed: "generation",
    });
    expect(jobSubmissionFromGenerationSpec(restored).enhancement?.dlss5?.seed)
      .toBe("generation");
  });

  it("restores final placement for modern saved recipes missing only placement", () => {
    const fallback = generationSpecFromForm({ ...FORM, dlss5Position: "before-upscale" });
    const settings = recipeSettingsFromGenerationSpec(fallback);
    delete settings.enhancement!.dlss5!.position;
    const restored = generationSpecFromRecipeSettings(settings, fallback);
    expect(restored.postprocess.dlss5.position).toBe("final");
    expect(restored.postprocess.dlss5.tone).toBe("1.5");
    expect(restored.postprocess.dlss5.seed).toBe("0");
  });

  it("does not inherit DLSS or direct upscaling from legacy recipes", () => {
    const previous = generationSpecFromForm({
      ...FORM, dlss5Enabled: true, modelUpscaleEnabled: true,
    });
    const settings = recipeSettingsFromGenerationSpec(previous);
    delete settings.enhancement?.dlss5;
    delete settings.enhancement?.model_upscale;
    const restored = generationSpecFromRecipeSettings(settings, previous);
    expect(restored.postprocess.dlss5.enabled).toBe(false);
    expect(restored.postprocess.modelUpscale.enabled).toBe(false);
  });

  it("separates legacy combined recipe names without changing DLSS settings", () => {
    const spec = generationSpecFromForm({
      ...FORM,
      modelUpscaleEnabled: true,
      seedvr2Enabled: false,
      blendEnabled: false,
    });
    const settings = recipeSettingsFromGenerationSpec(spec);
    settings.enhancement!.preset = "model-upscale-dlss5";
    settings.enhancement!.revision = 1;
    settings.enhancement!.dlss5 = { enabled: true, intensity: 1 };
    const restored = generationFormFromSpec(generationSpecFromRecipeSettings(settings, spec));
    expect(restored).toMatchObject({
      enhancementPreset: "model-upscale",
      enhancementRevision: "1",
      modelUpscaleEnabled: true,
      seedvr2Enabled: false,
      blendEnabled: false,
      dlss5Enabled: true,
      dlss5Intensity: "1",
      dlss5Tone: "1",
      dlss5Seed: "generation",
    });
  });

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

  it("round-trips multi-reference edit fields through the job submission", () => {
    const spec = generationSpecFromForm({
      ...FORM,
      editMode: "instruction",
      editSource: "source-id",
      editReferences: ["ref-a", "", "ref-b"],
      editResolution: "1024",
      editUseSourceSize: true,
    });
    const submission = jobSubmissionFromGenerationSpec(spec);

    expect(submission.edit).toEqual({
      mode: "instruction",
      source: "source-id",
      references: ["ref-a", "ref-b"],
      resolution: 1024,
      use_source_size: true,
    });
    const restored = generationSpecFromJobSubmission(submission, spec);
    expect(jobSubmissionFromGenerationSpec(restored)).toEqual(submission);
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

  it("uses disabled restoration defaults for legacy recipes", () => {
    const spec = generationSpecFromForm(FORM);
    const settings = recipeSettingsFromGenerationSpec(spec);
    delete settings.params.restoration_mode;
    delete settings.params.restoration_strength;

    const restored = generationSpecFromRecipeSettings(
      settings,
      generationSpecFromForm({
        ...FORM,
        restorationMode: "scunet-real-psnr",
        restorationStrength: "0.5",
      }),
    );

    expect(restored.postprocess.restoration).toEqual({
      mode: "off",
      strength: "1",
    });
  });

  it("uses the service decode VAE for legacy recipes", () => {
    const settings = recipeSettingsFromGenerationSpec(
      generationSpecFromForm(FORM),
    );
    delete settings.params.decode_vae;
    const recipe: Recipe = {
      id: "legacy",
      name: "Legacy",
      description: "",
      ...settings,
      params: {
        ...settings.params,
        seed: String(settings.params.seed),
      },
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    };

    const restored = formFromRecipe(
      {
        ...FORM,
        prompt: "keep this prompt",
        decodeVae: "stale-decoder.pth",
      },
      recipe,
      undefined,
      "qwen_image_vae.safetensors",
    );

    expect(restored.prompt).toBe("keep this prompt");
    expect(restored.decodeVae).toBe("qwen_image_vae.safetensors");
  });
});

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
});

describe("planPromptQueue", () => {
  const queueForm: GenerationFormValues = {
    ...FORM,
    visualRelayMode: "off",
    anatomyReview: false,
    loras: [],
  };

  it("accepts exactly 2 MiB of UTF-8 text across valid prompt lines", () => {
    const lines = Array.from(
      { length: 64 },
      (_, index) => "x".repeat(index === 63 ? 32_768 : 32_767),
    );
    const prompt = lines.join("\n");

    const plan = planPromptQueue({ ...queueForm, prompt }, true, "en-US");

    expect(plan.totalBytes).toBe(MAX_MULTILINE_PROMPT_BYTES);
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
    );

    expect(plan.totalBytes).toBe(MAX_MULTILINE_PROMPT_BYTES + 1);
    expect(plan.payloads).toEqual([]);
    expect(plan.validation.errors.prompt).toBe(
      "Multiline prompt text must be at most 2 MB.",
    );
  });

  it("measures the multiline limit in UTF-8 bytes", () => {
    const prompt = Array.from(
      { length: 700 },
      () => "你".repeat(1_000),
    ).join("\n");
    expect(prompt.length).toBeLessThan(MAX_MULTILINE_PROMPT_BYTES);

    const plan = planPromptQueue({ ...queueForm, prompt }, true, "zh-CN");

    expect(plan.totalBytes).toBeGreaterThan(MAX_MULTILINE_PROMPT_BYTES);
    expect(plan.payloads).toEqual([]);
    expect(plan.validation.errors.prompt).toBe(
      "多行提示词文本总大小最多为 2 MB。",
    );
  });

  it("attaches the same structure reference to every queued prompt", () => {
    const reference = {
      id: "d".repeat(32),
      url: `/v1/identity-references/${"d".repeat(32)}`,
    };
    const plan = planPromptQueue(
      { ...queueForm, prompt: "first scene\n\nsecond scene" },
      true,
      "en-US",
      {
        structureControlAvailable: true,
        structureControlReference: reference,
      },
    );

    expect(plan.payloads).toHaveLength(2);
    expect(plan.sourceLines).toEqual([1, 3]);
    expect(plan.payloads.map((payload) => payload.control)).toEqual([
      { image: reference.id, type: "depth", mode: "fast", strength: 1 },
      { image: reference.id, type: "depth", mode: "fast", strength: 1 },
    ]);
  });
});

describe("Qwen Image 2.1 multi-image edit and remove background", () => {
  const qwenBackend: ModelBackend = {
    id: "qwen_image",
    family: "qwen_image",
    variant: "2.1",
    display_name: "Qwen Image 2.1",
    tasks: ["text_to_image", "edit", "refine"],
    capabilities: ["denoise.qwen-image"],
    guidance_modes: ["none", "cfg"],
    backend_params: ["model", "steps", "seed", "cfg", "sampler", "scheduler"],
    samplers: ["euler"],
    schedulers: ["simple"],
    default_steps: 25,
    default_cfg: 1,
    default_sampler: "euler",
    default_scheduler: "simple",
    composer: {
      steps_min: 4,
      steps_max: 50,
      workflow_label: "",
      workflow_hint: "",
      steps_hint: "",
      steps_hints: {},
      workflows: [],
    },
    max_references: { edit: 10 },
    output_alpha: true,
    edit_modes: ["instruction", "remove_background"],
    edit_mask: false,
    lora_formats: [],
    resolution: { multiple: 32, max_dimension: 4096, max_pixels: 16_777_216 },
  };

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
        anatomyReview: false,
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
    expect(result.payload?.edit).toEqual({
      source: "ref1",
      mode: "instruction",
      references: ["ref2", "ref3"],
      resolution: 1024,
      use_source_size: true,
    });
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
        anatomyReview: false,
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
      { backend: qwenBackend },
    );
    expect(result.errors).toEqual({});
    expect(result.payload?.output?.format).toBe("png");
    expect(result.payload?.edit?.mode).toBe("remove_background");
  });
});
