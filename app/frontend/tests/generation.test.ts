import { describe, expect, it } from "vitest";

import { serializeJobSubmission } from "../src/lib/api";
import type { Job } from "../src/types/api";
import {
  expectedOutputSize,
  clampSteps,
  generationRemixFromJob,
  generationRemixFromMetadata,
  INITIAL_GENERATION_FORM,
  MAX_LORAS,
  MAX_LORA_STRENGTH,
  MAX_PROMPT_LENGTH,
  MAX_UINT64,
  jobResubmission,
  validateGenerationForm,
  validateGenerationSettings,
} from "../src/lib/generation";

const COMPLETE_FORM = {
  ...INITIAL_GENERATION_FORM,
  width: "2048",
  height: "2048",
  seed: "random",
  model: "base.safetensors",
  decodeVae: "Wan2.1_VAE.pth",
  cfg: "1",
  sampler: "er_sde" as const,
  scheduler: "simple" as const,
  negativeGuidanceStrength: "0",
  negativeGuidanceSteps: "5",
};

const EXPECTED_ENHANCEMENT = {
  model_upscale: {
    enabled: false,
    model: "4x-UltraSharpV2_Lite.pth",
    resolution: 4096,
  },
  dlss5: {
    enabled: false, position: "final", intensity: 0.5, style: 0, tone: 1.5,
    structure: 1, skin: -1, auto_mask: true, seed: 0,
  },
  preset: "seedvr2-blend",
  revision: 1,
  tiled_redraw: {
    enabled: false,
    model: null,
    upscale_model: "4x-UltraSharpV2_Lite.pth",
    upscale_by: 2,
    steps: 2,
    sampler: "euler",
    scheduler: "simple",
    denoise: 0.1,
    traversal: "checkerboard",
    seed: "82616517812345",
  },
  color_match: {
    enabled: false,
    method: "hm-mkl-hm",
    strength: 0.22,
  },
  seedvr2: {
    enabled: true,
    model: "seedvr2_ema_7b_fp16.safetensors",
    resolution: 4096,
    max_resolution: 4096,
    color_correction: "lab",
    seed: 1234567892,
    degrid: true,
  },
  blend: {
    enabled: true,
    upscale_model: "4x-UltraSharpV2_Lite.pth",
    refiner_model: null,
    factor: 0.4,
    mode: "normal",
  },
};

describe("MOSS generation settings", () => {
  const form = {
    ...COMPLETE_FORM, model: "moss_image_sft", decodeVae: "",
    steps: "50", cfg: "3", sampler: "euler" as const, scheduler: "moss" as const,
    width: "1024", height: "1024", loras: [],
  };

  it("keeps two-pass explicit, validates its fixed program, and restores it from metadata and jobs", () => {
    const values = {
      ...form, prompt: "A geometric poster", model: "pornmasterMoss_v1.safetensors",
      mossWorkflow: "two-pass" as const, steps: "25",
      sampler: "er_sde" as const, scheduler: "simple" as const,
    };
    const result = validateGenerationForm(values);
    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      moss_workflow: "two-pass", steps: 25, sampler: "er_sde", scheduler: "simple",
    });
    expect(validateGenerationForm({ ...values, height: "1040" }).errors.dimensions).toContain("32");
    expect(validateGenerationForm({ ...values, steps: "50" }).errors.steps).toBeTruthy();
    expect(validateGenerationForm({ ...values, model: "moss_image_sft_dmd" }).errors.mossWorkflow).toBeTruthy();
    // Fast 12-step DMD allows flexible steps and native self-refine
    const fastResult = validateGenerationForm({
      ...form, prompt: "A geometric poster", model: "moss_image/moss-pornmaster__v2-int8_convrot.safetensors",
      mossWorkflow: "fast" as const, steps: "16",
      sampler: "er_sde" as const, scheduler: "simple" as const,
      tiledRedrawEnabled: true, tiledRedrawModel: "",
    });
    expect(fastResult.errors).toEqual({});
    expect(fastResult.payload?.params).toMatchObject({
      moss_workflow: "fast", steps: 16, sampler: "er_sde", scheduler: "simple",
    });
    const remix = generationRemixFromMetadata({
      prompt: { positive: values.prompt },
      models: { diffusion: values.model, decode_vae: "moss_image_flux2" },
      base: { steps: 25, sampler: "er_sde", scheduler: "simple", moss_image: { workflow: "two-pass" } },
    }, "two-pass.png");
    expect(remix?.values).toMatchObject({ mossWorkflow: "two-pass", steps: "25" });
    expect(remix?.values).not.toHaveProperty("decodeVae");
    const fastRemix = generationRemixFromMetadata({
      prompt: { positive: values.prompt },
      models: { diffusion: "moss_image/moss-pornmaster__v2-int8_convrot.safetensors", decode_vae: "flux2-vae__moss-slim-f32.safetensors" },
      base: { steps: 16, sampler: "er_sde", scheduler: "simple", moss_image: { workflow: "fast" } },
    }, "fast.png");
    expect(fastRemix?.values).toMatchObject({
      mossWorkflow: "fast",
      steps: "16",
      decodeVae: "flux2-vae__moss-slim-f32.safetensors",
    });
    const job: Job = {
      id: "two-pass", state: "succeeded",
      request: { prompt: values.prompt, params: {
        model: values.model, moss_workflow: "two-pass", steps: 25,
        sampler: "er_sde", scheduler: "simple",
      } },
      attempts: 1, created_at: "", started_at: null, finished_at: null,
      result: { paths: [] }, error: null, url: "/v1/jobs/two-pass",
    };
    expect(generationRemixFromJob(job)?.values).toMatchObject({ mossWorkflow: "two-pass", steps: "25" });
  });

  it("preserves the official 50-step program without changing Krea limits", () => {
    expect(clampSteps(50, "base.safetensors")).toBe(12);
    expect(clampSteps(50, "moss_image_sft")).toBe(50);
    expect(clampSteps(50, "moss_image_sft_dmd")).toBe(8);
    const result = validateGenerationForm({ ...form, prompt: "A poster" });
    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      model: "moss_image_sft", steps: 50, cfg: 3, sampler: "euler", scheduler: "moss",
    });
    expect(result.payload?.params).not.toHaveProperty("decode_vae");
  });

  it("retains MOSS settings when remixing saved metadata", () => {
    const remix = generationRemixFromMetadata({
      prompt: { positive: '{"summary":{"caption":"A poster"}}' },
      models: { diffusion: "moss_image_sft", decode_vae: "moss_image_flux2" },
      base: { steps: 50, cfg: 3, sampler: "euler", scheduler: "moss" },
    }, "moss.png");
    expect(remix?.values).toMatchObject({ steps: "50", model: "moss_image_sft", scheduler: "moss" });
    expect(remix?.values).not.toHaveProperty("decodeVae");
  });

  it("preserves local MOSS checkpoint steps and shared VAE rules in image and job remixes", () => {
    const model = "custom_checkpoint.safetensors";
    const metadata = generationRemixFromMetadata({
      prompt: { positive: "A geometric poster" },
      backend: { id: "moss_image", family: "moss_image" },
      models: { diffusion: model, decode_vae: "moss_image_flux2" },
      base: { steps: 50, cfg: 3, sampler: "euler", scheduler: "moss" },
    }, "poster.png");
    expect(metadata?.values).toMatchObject({ model, steps: "50", cfg: "3", scheduler: "moss" });
    expect(metadata?.values).not.toHaveProperty("decodeVae");
    const job: Job = {
      id: "moss-remix", state: "succeeded", attempts: 1, created_at: "",
      started_at: null, finished_at: null, result: { paths: [] }, error: null,
      url: "/v1/jobs/moss-remix",
      request: {
        prompt: "A geometric poster",
        params: { model, steps: 50, cfg: 3, sampler: "euler", scheduler: "moss" },
      },
    };
    expect(generationRemixFromJob(job)?.values).toMatchObject({
      model, steps: "50", cfg: "3", scheduler: "moss",
    });
  });

  it("rejects incompatible controls and VAE overrides", () => {
    const result = validateGenerationForm({
      ...form, prompt: "A poster", anatomyReview: true,
      decodeVae: "qwen_image_vae.safetensors", width: "1016",
      performanceMode: "fast",
    });
    expect(result.payload).toBeNull();
    expect(result.errors).toHaveProperty("anatomyReview");
    expect(result.errors).toHaveProperty("decodeVae");
    expect(result.errors).toHaveProperty("dimensions");
    expect(result.errors).toHaveProperty("performanceMode");
  });

  it("retains the distilled eight-step program in remixes and validates no CFG", () => {
    const dmd = { ...form, model: "moss_image_sft_dmd", steps: "8", cfg: "1", prompt: "A poster" };
    expect(clampSteps(50, dmd.model)).toBe(8);
    const result = validateGenerationForm(dmd);
    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      model: dmd.model, steps: 8, cfg: 1, negative_prompt: "",
    });
    const invalid = validateGenerationForm({ ...dmd, steps: "50", cfg: "3", negativePrompt: "blur" });
    expect(invalid.payload).toBeNull();
    expect(invalid.errors).toHaveProperty("steps");
    expect(invalid.errors).toHaveProperty("cfg");
    expect(invalid.errors).toHaveProperty("negativePrompt");
    const remix = generationRemixFromMetadata({
      prompt: { positive: "A poster" },
      models: { diffusion: dmd.model, decode_vae: "moss_image_flux2" },
      base: { steps: 8, cfg: 1, sampler: "euler", scheduler: "moss" },
    }, "dmd.png");
    expect(remix?.values).toMatchObject({ steps: "8", cfg: "1", model: dmd.model });
    expect(remix?.values).not.toHaveProperty("decodeVae");
  });
});

describe("expectedOutputSize", () => {
  it("reports direct model upscale dimensions without DLSS changing them", () => {
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "1376",
      height: "2048",
      seedvr2Enabled: false,
      modelUpscaleEnabled: true,
      modelUpscaleResolution: "3072",
    })).toEqual({ width: 2064, height: 3072 });
  });
  it("distinguishes the base canvas from the enhanced output", () => {
    expect(expectedOutputSize(COMPLETE_FORM)).toEqual({
      width: 4096,
      height: 4096,
    });
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "1536",
      height: "1024",
    })).toEqual({
      width: 4096,
      height: 2720,
    });
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "496",
      height: "264",
      seedvr2MaxResolution: "8192",
    })).toEqual({
      width: 7680,
      height: 4096,
    });
  });

  it("uses the runtime's ties-to-even tiled redraw snapping", () => {
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "1016",
      height: "1016",
      tiledRedrawEnabled: true,
      tiledRedrawUpscaleBy: "1.5",
      seedvr2Enabled: false,
    })).toEqual({
      width: 1520,
      height: 1520,
    });
  });
});

describe("validateGenerationForm", () => {
  it("validates DLSS intensity and rejects competing direct upscale paths", () => {
    for (const intensity of ["-1", "2.1", "NaN", ""]) {
      expect(validateGenerationForm({
        ...COMPLETE_FORM, prompt: "image", dlss5Enabled: true,
        dlss5Intensity: intensity,
      }).errors.dlss5Intensity).toBeTruthy();
    }
    expect(validateGenerationForm({
      ...COMPLETE_FORM, prompt: "image", modelUpscaleEnabled: true,
    }).errors.modelUpscaleEnabled).toBeTruthy();
    const result = validateGenerationForm({
      ...COMPLETE_FORM, prompt: "image", modelUpscaleEnabled: true,
      seedvr2Enabled: false, blendEnabled: false, dlss5Enabled: true,
      dlss5Intensity: "0.5",
    });
    expect(result.errors).toEqual({});
    expect(result.payload?.enhancement?.dlss5).toEqual({
      ...EXPECTED_ENHANCEMENT.dlss5, enabled: true,
    });
  });

  it("restores direct upscaling and final DLSS settings from image metadata", () => {
    const remix = generationRemixFromMetadata({
      prompt: { user: "a synthetic image" },
      stages: {
        model_upscale: { enabled: true, model: "upscale.pth", resolution: 3072 },
        dlss5: { enabled: true, intensity: 0.7 },
      },
    }, "image.png");
    expect(remix?.values).toMatchObject({
      modelUpscaleEnabled: true,
      modelUpscaleModel: "upscale.pth",
      modelUpscaleResolution: "3072",
      dlss5Enabled: true,
      dlss5Position: "final",
      dlss5Intensity: "0.7",
      dlss5Tone: "1",
      dlss5Seed: "generation",
    });
  });

  it.each([
    ["dlss5Position", ""], ["dlss5Position", "after-upscale"],
    ["dlss5Style", "-1"], ["dlss5Style", "3"], ["dlss5Style", "0.5"],
    ["dlss5Tone", "-0.1"], ["dlss5Tone", "2.1"], ["dlss5Tone", ""],
    ["dlss5Structure", "-1"], ["dlss5Structure", "NaN"],
    ["dlss5Skin", "-1.1"], ["dlss5Skin", "2.1"],
    ["dlss5Seed", "-1"], ["dlss5Seed", "4294967296"],
    ["dlss5Seed", "0.5"], ["dlss5Seed", "random"],
  ] as const)("rejects invalid DLSS control %s=%s", (field, value) => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM, prompt: "image", [field]: value,
    });
    expect(result.errors[field]).toBeTruthy();
    expect(result.payload).toBeNull();
  });

  it.each(["0", "4294967295", "generation"])("submits the independent DLSS seed %s", (seed) => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM, prompt: "image", dlss5Enabled: true, dlss5Seed: seed,
    });
    expect(result.errors).toEqual({});
    expect(result.payload?.enhancement?.dlss5?.seed)
      .toBe(seed === "generation" ? seed : Number(seed));
  });

  it.each(["before-upscale", "final"])("remixes every explicit DLSS control at %s", (position) => {
    const remix = generationRemixFromMetadata({
      schema_version: 15,
      prompt: { user: "image" },
      stages: {
        dlss5: {
          position,
          enabled: true, intensity: 0.7, style: 2, tone: 0.8,
          structure: 1.3, skin: 0.2, auto_mask: false,
          configured_seed: 42, seed: 42,
        },
      },
    }, "image.png");
    expect(remix?.values).toMatchObject({
      dlss5Position: position,
      dlss5Enabled: true, dlss5Intensity: "0.7", dlss5Style: "2",
      dlss5Tone: "0.8", dlss5Structure: "1.3", dlss5Skin: "0.2",
      dlss5AutoMask: false, dlss5Seed: "42",
    });
  });

  it("validates the actual DLSS input size before or after upscaling", () => {
    const form = {
      ...COMPLETE_FORM, prompt: "image", width: "32", height: "64",
      dlss5Enabled: true, modelUpscaleEnabled: true, modelUpscaleResolution: "128",
      seedvr2Enabled: false, blendEnabled: false,
    };
    expect(validateGenerationForm({ ...form, dlss5Position: "final" }).errors).toEqual({});
    const early = validateGenerationForm({ ...form, dlss5Position: "before-upscale" });
    expect(early.errors.dlss5Enabled).toContain("each input side");
    expect(early.payload).toBeNull();
    expect(validateGenerationForm({
      ...form, dlss5Position: "before-upscale", dlss5Intensity: "0",
    }).errors).toEqual({});
  });

  it("submits a decode-only VAE independently of the diffusion model", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      model: "base.safetensors",
      decodeVae: "Wan2.1_VAE.pth",
    });

    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      model: "base.safetensors",
      decode_vae: "Wan2.1_VAE.pth",
    });
  });

  it("rejects a decode VAE path", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      decodeVae: "../Wan2.1_VAE.pth",
    });

    expect(result.errors.decodeVae).toContain("not a path");
    expect(result.payload).toBeNull();
  });

  it("returns localized validation messages without changing English defaults", () => {
    const chinese = validateGenerationForm(
      {
        ...INITIAL_GENERATION_FORM,
        prompt: "",
        width: "",
        height: "",
      },
      "zh-CN",
    );
    const english = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "",
      width: "",
      height: "",
    });

    expect(chinese.errors.prompt).toBe("请输入用于生成图像的提示词。");
    expect(chinese.errors.dimensions).toBe("请选择画幅。");
    expect(chinese.errors.model).toBe("请选择模型。");
    expect(english.errors.prompt).toBe("Enter a prompt to generate an image.");
    expect(english.errors.dimensions).toBe("Choose a framing.");
  });

  it.each([-MAX_LORA_STRENGTH, -0.65, 0, MAX_LORA_STRENGTH])(
    "accepts a signed LoRA strength of %s",
    (strength) => {
      const loras = [{ name: "grain.safetensors", strength, triggers: [] }];
      const result = validateGenerationForm({
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        loras,
      });
      expect(result.errors).toEqual({});
      expect(result.payload?.params?.loras).toEqual(loras);
    },
  );

  it.each([-10.01, 10.01, NaN, Infinity, -Infinity])(
    "rejects an invalid LoRA strength of %s",
    (strength) => {
      const result = validateGenerationForm({
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        loras: [{ name: "grain.safetensors", strength, triggers: [] }],
      });
      expect(result.errors.loras).toContain("between -10 and 10");
      expect(result.payload).toBeNull();
    },
  );

  it("preserves ordered per-LoRA trigger buckets", () => {
    const loras = [{
      name: "styles/concept.safetensors",
      strength: 1,
      triggers: ["first trigger", "second trigger"],
    }];
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras,
    });

    expect(result.errors).toEqual({});
    expect(result.payload?.prompt).toBe("A quiet street");
    expect(result.payload?.params?.loras).toEqual(loras);
  });

  it.each([
    ["empty", [""]],
    ["duplicate", ["same", "same"]],
  ])("rejects an %s LoRA trigger bucket", (_label, triggers) => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras: [{ name: "styles/concept.safetensors", strength: 1, triggers }],
    });

    expect(result.errors.loras).toContain(
      _label === "empty" ? "valid" : "duplicate",
    );
    expect(result.payload).toBeNull();
  });

  it("preserves an explicit automatic-trigger override", () => {
    const disabled = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras: [{
        name: "styles/concept.safetensors",
        strength: 1,
        triggers: [],
        trigger_disabled: true,
      }],
    });
    const contradictory = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras: [{
        name: "styles/concept.safetensors",
        strength: 1,
        triggers: ["concept"],
        trigger_disabled: true,
      }],
    });

    expect(disabled.errors).toEqual({});
    expect(disabled.payload?.params?.loras).toEqual([{
      name: "styles/concept.safetensors",
      strength: 1,
      triggers: [],
      trigger_disabled: true,
    }]);
    expect(contradictory.errors.loras).toContain(
      "cannot disable automatic triggers",
    );
    expect(contradictory.payload).toBeNull();
  });

  it("accepts 16 LoRAs and rejects a seventeenth", () => {
    const stack = Array.from({ length: MAX_LORAS }, (_, index) => ({
      name: `${index}.safetensors`,
      strength: 1,
      triggers: [],
    }));
    const accepted = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras: stack,
    });
    const rejected = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras: [
        ...stack,
        { name: `${MAX_LORAS}.safetensors`, strength: 1, triggers: [] },
      ],
    });

    expect(accepted.errors).toEqual({});
    expect(accepted.payload?.params?.loras).toHaveLength(16);
    expect(rejected.errors.loras).toBe("Use at most 16 LoRAs.");
    expect(rejected.payload).toBeNull();
  });

  it("requires the complete current generation contract", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "  soft editorial portrait  ",
      seed: "",
    });

    expect(result.payload).toBeNull();
    expect(result.errors).toMatchObject({
      dimensions: expect.any(String),
      seed: expect.any(String),
      model: expect.any(String),
      cfg: expect.any(String),
      sampler: expect.any(String),
      scheduler: expect.any(String),
      negativeGuidanceStrength: expect.any(String),
      negativeGuidanceSteps: expect.any(String),
    });
  });

  it("always sends pixel-affecting switches so defaults can be turned off", () => {
    const off = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      anatomyReview: false,
      finalCleanup: false,
      restorationMode: "off",
      tonalBalance: false,
    });

    const on = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      anatomyReview: true,
      finalCleanup: true,
      restorationMode: "scunet-real-psnr",
      tonalBalance: true,
    });

    expect(off.payload?.params?.anatomy_review).toBe(false);
    expect(off.payload?.params?.final_cleanup).toBe(false);
    expect(off.payload?.params?.final_cleanup_strength).toBe(0.4);
    expect(off.payload?.params?.restoration_mode).toBe("off");
    expect(off.payload?.params?.restoration_strength).toBe(1);
    expect(off.payload?.params?.tonal_balance).toBe(false);
    expect(on.payload?.params?.anatomy_review).toBe(true);
    expect(on.payload?.params?.final_cleanup).toBe(true);
    expect(on.payload?.params?.restoration_mode).toBe(
      "scunet-real-psnr",
    );
    expect(on.payload?.params?.tonal_balance).toBe(true);
  });

  it.each([
    ["cfg", { cfg: "1.5" }, "Visual Relay requires CFG 1."],
    [
      "negativeGuidanceStrength",
      { negativeGuidanceStrength: "0.2", negativePrompt: "blur" },
      "Visual Relay does not support negative guidance.",
    ],
    [
      "anatomyReview",
      { anatomyReview: true },
      "Visual Relay does not support anatomy review.",
    ],
    [
      "tiledRedrawEnabled",
      { tiledRedrawEnabled: true },
      "Visual Relay does not support tiled redraw.",
    ],
  ] as const)(
    "reports the Visual Relay conflict on %s",
    (field, conflicting, message) => {
      const result = validateGenerationForm({
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        visualRelayMode: "fast",
        ...conflicting,
      });

      expect(result.errors[field]).toBe(message);
      expect(result.payload).toBeNull();
    },
  );

  it("reports uploaded Identity Edit as a Visual Relay conflict", () => {
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        visualRelayMode: "fidelity",
      },
      "en-US",
      { identityEnabled: true },
    );

    expect(result.errors.identity).toBe(
      "Visual Relay cannot be combined with uploaded Identity Edit references.",
    );
    expect(result.payload).toBeNull();
  });

  it("rejects Visual Relay canvases above the runtime pixel limit", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      width: "4096",
      height: "4096",
      visualRelayMode: "fast",
    });

    expect(result.errors.dimensions).toBe(
      "Visual Relay target must not exceed 4,300,000 pixels; use SeedVR2 for larger output.",
    );
    expect(result.payload).toBeNull();
  });

  it("submits an uploaded depth reference as per-job control", () => {
    const reference = {
      id: "a".repeat(32),
      url: `/v1/identity-references/${"a".repeat(32)}`,
      width: 1200,
      height: 800,
    };
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "A paper city in this composition",
        structureControlMode: "fidelity",
        structureControlStrength: "0.85",
      },
      "en-US",
      {
        structureControlAvailable: true,
        structureControlReference: reference,
      },
    );

    expect(result.errors).toEqual({});
    expect(result.payload?.control).toEqual({
      image: reference.id,
      type: "depth",
      mode: "fidelity",
      strength: 0.85,
    });
  });

  it.each([
    [
      { structureControlAvailable: false },
      "structureControl",
      "Structure control is unavailable on this worker.",
    ],
    [
      { structureControlAvailable: true },
      "structureControlStrength",
      "Structure strength must be between 0.01 and 2.",
    ],
  ] as const)(
    "rejects unusable structure control",
    (context, field, message) => {
      const result = validateGenerationForm(
        {
          ...COMPLETE_FORM,
          prompt: "A paper city",
          structureControlStrength: "3",
        },
        "en-US",
        {
          ...context,
          structureControlReference: {
            id: "b".repeat(32),
            url: `/v1/identity-references/${"b".repeat(32)}`,
          },
        },
      );

      expect(result.payload).toBeNull();
      expect(result.errors[field]).toBe(message);
    },
  );

  it("rejects structure control combined with Visual Relay", () => {
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "A paper city",
        visualRelayMode: "fast",
      },
      "en-US",
      {
        structureControlAvailable: true,
        structureControlReference: {
          id: "c".repeat(32),
          url: `/v1/identity-references/${"c".repeat(32)}`,
        },
      },
    );

    expect(result.payload).toBeNull();
    expect(result.errors.structureControl).toBe(
      "Structure control cannot be combined with Visual Relay.",
    );
  });

  it("validates final cleanup strength", () => {
    const invalid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      finalCleanup: true,
      finalCleanupStrength: "1.1",
    });
    const valid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      finalCleanup: true,
      finalCleanupStrength: "0.4",
    });

    expect(invalid.errors.finalCleanupStrength).toMatch(/between 0 and 1/i);
    expect(valid.errors.finalCleanupStrength).toBeUndefined();
    expect(valid.payload?.params?.final_cleanup).toBe(true);
    expect(valid.payload?.params?.final_cleanup_strength).toBe(0.4);
  });

  it("validates restoration mode and strength", () => {
    const invalid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      restorationMode: "unknown" as never,
      restorationStrength: "1.1",
    });
    const valid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      restorationMode: "dncnn-color-blind",
      restorationStrength: "0.7",
    });

    expect(invalid.errors.restorationMode).toMatch(/supported/i);
    expect(invalid.errors.restorationStrength).toMatch(/between 0 and 1/i);
    expect(valid.errors.restorationMode).toBeUndefined();
    expect(valid.errors.restorationStrength).toBeUndefined();
    expect(valid.payload?.params?.restoration_mode).toBe(
      "dncnn-color-blind",
    );
    expect(valid.payload?.params?.restoration_strength).toBe(0.7);
  });

  it("builds the complete supported job payload", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "A quiet mountain observatory at dusk",
      performanceMode: "standard",
      variationMode: "stable",
      width: "1344",
      height: "768",
      steps: "12",
      seed: "18446744073709551615",
      model: "moodyKrea2Mix_v50BF16.safetensors",
      negativePrompt: "text, watermark",
      cfg: "1",
      sampler: "er_sde",
      scheduler: "simple",
      negativeGuidanceStrength: "0",
      negativeGuidanceSteps: "5",
      anatomyReview: false,
      visualRelayMode: "fast",
      outputSubdir: "editorial/dusk",
      loras: [{ name: "grain.safetensors", strength: 0.65, triggers: [] }],
    });

    expect(result.errors).toEqual({});
    expect(result.payload).toEqual({
      prompt: "A quiet mountain observatory at dusk",
      params: {
        performance_mode: "standard",
        acceleration_mode: "standard",
        variation_mode: "stable",
        width: 1344,
        height: 768,
        steps: 12,
        seed: MAX_UINT64,
        model: "moodyKrea2Mix_v50BF16.safetensors",
        vae_degrid: true,
        negative_prompt: "text, watermark",
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        negative_guidance_strength: 0,
        negative_guidance_steps: 5,
        anatomy_review: false,
        final_cleanup: false,
        final_cleanup_strength: 0.4,
        restoration_mode: "off",
        restoration_strength: 1,
        tonal_balance: false,
        prompt_style: "off",
        visual_relay_mode: "fast",
        visual_relay_source_prefix:
          INITIAL_GENERATION_FORM.visualRelaySourcePrefix,
        visual_relay_target_prefix:
          INITIAL_GENERATION_FORM.visualRelayTargetPrefix,
        loras: [{ name: "grain.safetensors", strength: 0.65, triggers: [] }],
      },
      enhancement: EXPECTED_ENHANCEMENT,
      output: {
        subdir: "editorial/dusk",
        format: "jpg",
      },
    });
  });

  it("submits Fast as a fixed four-step semantic kernel", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "Portrait in soft window light",
      performanceMode: "fast",
      variationMode: "stable",
      steps: "4",
      cfg: "1",
      sampler: "euler",
      scheduler: "simple",
      negativeGuidanceStrength: "0",
      visualRelayMode: "off",
    });

    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      performance_mode: "fast",
      variation_mode: "stable",
      steps: 4,
      cfg: 1,
      sampler: "euler",
      scheduler: "simple",
    });
  });

  it("rejects incompatible semantic mode combinations", () => {
    const combined = validateGenerationForm({
      ...COMPLETE_FORM,
      performanceMode: "fast",
      variationMode: "explore",
      loras: [],
    });
    const styledExplore = validateGenerationForm({
      ...COMPLETE_FORM,
      performanceMode: "standard",
      variationMode: "explore",
      loras: [{ name: "style.safetensors", strength: 0.5, triggers: [] }],
    });
    const tiledFast = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "Portrait in soft window light",
      performanceMode: "fast",
      variationMode: "stable",
      steps: "4",
      sampler: "euler",
      tiledRedrawEnabled: true,
    });

    expect(combined.errors.performanceMode).toMatch(/cannot be combined/i);
    expect(styledExplore.errors.loras).toMatch(/base model without LoRAs/i);
    expect(tiledFast.errors.tiledRedrawEnabled).toMatch(
      /do not support tiled redraw/i,
    );
  });

  it("submits exact custom visual relay instructions", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "Three people crossing a busy street",
      visualRelayMode: "fidelity",
      visualRelaySourcePreset: "custom",
      visualRelaySourcePrefix: "A loose charcoal gesture drawing.",
      visualRelayTargetPreset: "custom",
      visualRelayTargetPrefix: "A handcrafted stop-motion scene.",
    });

    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      visual_relay_mode: "fidelity",
      visual_relay_source_prefix: "A loose charcoal gesture drawing.",
      visual_relay_target_prefix: "A handcrafted stop-motion scene.",
    });
  });

  it("rejects oversized visual relay instructions", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A relay scene",
      visualRelayMode: "fast",
      visualRelayTargetPreset: "custom",
      visualRelayTargetPrefix: "x".repeat(4097),
    });

    expect(result.payload).toBeNull();
    expect(result.errors.visualRelayTargetPrefix).toMatch(
      /at most 4,096 characters/,
    );
  });

  it("rejects unpaired, unaligned, oversized dimensions and invalid steps", () => {
    const unpaired = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      width: "1024",
      height: "",
    });

    expect(unpaired.errors.dimensions).toMatch(/framing/i);

    const unaligned = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      width: "1025",
      height: "1024",
    });
    expect(unaligned.errors.dimensions).toMatch(/multiples of 8/i);

    const oversized = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      width: "4096",
      height: "4104",
      steps: "101",
    });
    expect(oversized.errors.dimensions).toMatch(/cannot exceed 4,096 px/i);
    expect(oversized.errors.steps).toMatch(/between 6 and 12/i);
  });

  it("rejects enhancement stages whose prerequisites are disabled", () => {
    const color = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      colorMatchEnabled: true,
      tiledRedrawEnabled: false,
    });
    const blend = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      blendEnabled: true,
      seedvr2Enabled: false,
    });

    expect(color.errors.colorMatchEnabled).toContain(
      "requires tiled redraw",
    );
    expect(blend.errors.blendEnabled).toContain("requires SeedVR2");
  });

  it("validates negative guidance and safe relative output paths", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      cfg: "2",
      negativeGuidanceStrength: "0.4",
      outputSubdir: "../private",
    });

    expect(result.errors.negativePrompt).toMatch(/negative prompt/i);
    expect(result.errors.cfg).toMatch(/must be 1/i);
    expect(result.errors.outputSubdir).toMatch(/cannot contain/i);
  });

  it("reserves the comparison output tree for evaluations", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      outputSubdir: "comparisons/manual",
    });

    expect(result.payload).toBeNull();
    expect(result.errors.outputSubdir).toMatch(/reserved for evaluations/i);
  });

  it("requires an explicit negative prompt when guidance is enabled", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      negativeGuidanceStrength: "0.4",
    });

    expect(result.errors.negativePrompt).toMatch(/negative prompt/i);
    expect(result.payload).toBeNull();
  });

  it("requires an explicit negative prompt in reusable settings", () => {
    const result = validateGenerationSettings({
      ...INITIAL_GENERATION_FORM,
      width: "2048",
      height: "2048",
      model: "base.safetensors",
      cfg: "1",
      sampler: "er_sde",
      scheduler: "simple",
      negativeGuidanceStrength: "0.4",
      negativeGuidanceSteps: "5",
      loras: [],
    });

    expect(result.errors.negativePrompt).toMatch(/negative prompt/i);
    expect(result.settings).toBeNull();
  });

  it("submits one or two Style Reference images as a separate protocol", () => {
    const references = ["a".repeat(32), "b".repeat(32)].map((id) => ({
      id,
      url: `/v1/identity-references/${id}`,
    }));
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "A new composition in this visual language",
        steps: "8",
        loras: [],
      },
      "en-US",
      {
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: references,
      },
    );

    expect(result.errors).toEqual({});
    expect(result.payload?.style_reference).toEqual({
      images: references.map((reference) => reference.id),
    });
    expect(result.payload?.params).toMatchObject({
      model: "base.safetensors",
      sampler: "er_sde",
      scheduler: "simple",
      steps: 8,
      cfg: 1,
    });
    expect(result.payload).not.toHaveProperty("identity");
    expect(result.payload).not.toHaveProperty("control");
  });

  it("submits one catalogued character with Style Reference", () => {
    const character =
      "characters/portrait-character__v1.0.0.safetensors";
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "A styled character portrait",
        steps: "8",
        loras: [{
          name: character,
          strength: 0.8,
          triggers: ["portrait-character"],
        }],
      },
      "en-US",
      {
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: [{
          id: "a".repeat(32),
          url: `/v1/identity-references/${"a".repeat(32)}`,
        }],
        characterPaths: new Set([character]),
        styleReferenceCompatiblePaths: new Set([character]),
      },
    );

    expect(result.errors).toEqual({});
    expect(result.payload?.params?.loras).toEqual([{
      name: character,
      strength: 0.8,
      triggers: ["portrait-character"],
    }]);
  });

  it("rejects two catalogued characters with Style Reference", () => {
    const characters = [
      "characters/alice__v1.0.0.safetensors",
      "characters/bob__v1.0.0.safetensors",
    ];
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "Styled portrait",
        steps: "8",
        loras: characters.map((name) => ({
          name,
          strength: 1,
          triggers: [],
        })),
      },
      "en-US",
      {
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: [{
          id: "a".repeat(32),
          url: `/v1/identity-references/${"a".repeat(32)}`,
        }],
        characterPaths: new Set(characters),
        styleReferenceCompatiblePaths: new Set(characters),
      },
    );

    expect(result.payload).toBeNull();
    expect(result.errors.loras).toContain("one character");
  });

  it("submits a catalog-approved Loraholic stack with Style Reference", () => {
    const character =
      "characters/portrait-character__v1.0.0.safetensors";
    const approved = [
      character,
      "human-controls/loraholic-hair-length__v1.0.0.safetensors",
      "image-controls/loraholic-brightness__v1.0.0.safetensors",
      "styles/loraholic-candid__v0.1.0.safetensors",
    ];
    const loras = approved.map((name, index) => ({
      name,
      strength: index === 3 ? 3 : 1,
      triggers: index === 0 ? ["portrait-character"] : [],
    }));
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "A candid styled portrait",
        steps: "8",
        loras,
      },
      "en-US",
      {
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: [{
          id: "a".repeat(32),
          url: `/v1/identity-references/${"a".repeat(32)}`,
        }],
        characterPaths: new Set([character]),
        styleReferenceCompatiblePaths: new Set(approved),
      },
    );

    expect(result.errors).toEqual({});
    expect(result.payload?.params?.loras).toEqual(loras);
  });

  it("rejects incompatible Style Reference settings before submission", () => {
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "Styled portrait",
        steps: "9",
        loras: [{ name: "creative.safetensors", strength: 1, triggers: [] }],
      },
      "en-US",
      {
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: [{
          id: "a".repeat(32),
          url: `/v1/identity-references/${"a".repeat(32)}`,
        }],
      },
    );

    expect(result.payload).toBeNull();
    expect(result.errors.loras).toContain("explicitly marked compatible");
    expect(result.errors.steps).toContain("exactly 8");
  });

  it("rejects duplicate Style Reference IDs restored outside the uploader", () => {
    const reference = {
      id: "a".repeat(32),
      url: `/v1/identity-references/${"a".repeat(32)}`,
    };
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "Styled portrait",
        steps: "8",
        loras: [],
      },
      "en-US",
      {
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: [reference, { ...reference }],
      },
    );

    expect(result.payload).toBeNull();
    expect(result.errors.styleReference).toContain("must be different");
  });

  it("rejects a Style Reference whose managed preview is unavailable", () => {
    const id = "a".repeat(32);
    const result = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        prompt: "Styled portrait",
        steps: "8",
        cfg: "1",
        loras: [],
      },
      "en-US",
      {
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: [{
          id,
          url: `/v1/identity-references/${id}`,
        }],
        unavailableStyleReferenceIds: new Set([id]),
      },
    );

    expect(result.payload).toBeNull();
    expect(result.errors.styleReference).toContain("no longer available");
  });

  it("rejects visual relay modes outside the contract", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      visualRelayMode: "turbo" as never,
    });

    expect(result.payload).toBeNull();
    expect(result.errors.visualRelayMode).toMatch(
      /off, fast, or fidelity/i,
    );
  });
});

describe("serializeJobSubmission", () => {
  it("preserves the full uint64 seed as an unquoted JSON integer", () => {
    const serialized = serializeJobSubmission({
      prompt: "exact seed",
      params: { seed: MAX_UINT64 },
    });

    expect(serialized).toBe(
      '{"prompt":"exact seed","params":{"seed":18446744073709551615}}',
    );
  });
});

describe("identity job reuse", () => {
  const identityJob: Job = {
    id: "abc12345",
    state: "failed",
    request: {
      prompt: "Restage this person",
      identity: {
        subject: "0123456789abcdef0123456789abcdef",
        scene: "fedcba9876543210fedcba9876543210",
      },
      params: {
        width: 1_408,
        height: 1_408,
        sampler: "euler",
        scheduler: "simple",
        loras: [],
      },
    },
    attempts: 1,
    created_at: "",
    started_at: null,
    finished_at: null,
    result: null,
    error: "failed",
    url: "/v1/jobs/abc12345",
  };

  it("retries with the exact durable reference ids", () => {
    expect(jobResubmission(identityJob)?.identity).toEqual(
      identityJob.request.identity,
    );
  });

  it.each(["before-upscale", "final", undefined])("preserves DLSS order %s in Retry and Remix", (position) => {
    const item = structuredClone(identityJob);
    item.request.enhancement = {
      ...EXPECTED_ENHANCEMENT,
      dlss5: { ...EXPECTED_ENHANCEMENT.dlss5, enabled: true, position },
    };
    const retry = jobResubmission(item);
    expect(retry?.enhancement?.dlss5?.position).toBe(position ?? "final");
    const remix = generationRemixFromJob(item);
    expect(remix?.values.dlss5Position).toBe(position ?? "final");
  });

  it("reopens Identity Edit with prepared reference previews", () => {
    const remix = generationRemixFromJob(identityJob);

    expect(remix?.identity?.subject).toEqual({
      id: identityJob.request.identity?.subject,
      url:
        "/v1/identity-references/" +
        identityJob.request.identity?.subject,
    });
    expect(remix?.identity?.scene?.id).toBe(
      identityJob.request.identity?.scene,
    );
  });
});

describe("generationRemixFromMetadata", () => {
  it("prefers the raw user prompt over the rendered trigger-prefixed prompt", () => {
    const remix = generationRemixFromMetadata(
      {
        prompt: {
          user: "A quiet street",
          positive: "Leejieun, A quiet street",
        },
      },
      "source.jpg",
    );

    expect(remix?.values.prompt).toBe("A quiet street");
  });

  it.each([
    { loras: [] },
    { loras: [{ name: "grain.safetensors", strength: -0.75, triggers: [] }] },
  ])("restores an explicit LoRA stack from image metadata: $loras", ({ loras }) => {
    const remix = generationRemixFromMetadata(
      { prompt: { positive: "A quiet street" }, models: { loras } },
      "source.jpg",
    );
    expect(remix?.values.loras).toEqual(loras);
  });

  it.each([
    undefined,
    null,
    "grain.safetensors",
    [null],
    [{ name: "grain.safetensors", strength: "-0.5" }],
    [{ name: "../grain.safetensors", strength: -0.5 }],
    [{ name: "characters/girlslike/person.safetensors", strength: 1 }],
    [{ name: "grain.safetensors", strength: -10.01 }],
    [
      { name: "grain.safetensors", strength: -0.5 },
      { name: "grain.safetensors", strength: 0.5 },
    ],
  ].map((loras) => ({ loras })))("ignores an invalid metadata LoRA stack: $loras", ({ loras }) => {
    const remix = generationRemixFromMetadata(
      { prompt: { positive: "A quiet street" }, models: { loras } },
      "source.jpg",
    );
    expect(remix?.values.loras).toBeUndefined();
  });

  it("restores reproducible settings while keeping submission explicit", () => {
    const remix = generationRemixFromMetadata(
      {
        prompt: {
          positive: "  a quiet observatory at dusk  ",
          negative: "text, watermark",
        },
        models: {
          diffusion: "moodyKrea2Mix_v50BF16.safetensors",
        },
        base: {
          width: 1344,
          height: 768,
          steps: 18,
          seed: "18446744073709551615",
          cfg: 1,
          sampler: "er_sde",
          scheduler: "simple",
          negative_guidance: {
            strength: 0.35,
            steps: 5,
          },
          anatomy_review: { enabled: true },
          visual_relay: {
            mode: "fidelity",
            source_prefix: "A custom line-art source.",
            target_prefix: "A custom miniature set.",
          },
        },
        stages: {
          final_cleanup: { enabled: true, strength: 0.55 },
          tonal_balance: { enabled: true },
        },
      },
      "editorial/result.jpg",
    );

    expect(remix).toEqual({
      source: "editorial/result.jpg",
      values: {
        prompt: "a quiet observatory at dusk",
        mossWorkflow: "standard",
        modelUpscaleEnabled: false,
        dlss5Enabled: false,
        dlss5Position: "final",
        negativePrompt: "text, watermark",
        width: "1344",
        height: "768",
        // 18 is outside the composer's slider band, so it is clamped rather
        // than dropped or left unrepresentable.
        steps: "12",
        seed: "18446744073709551615",
        cfg: "1",
        sampler: "er_sde",
        scheduler: "simple",
        model: "moodyKrea2Mix_v50BF16.safetensors",
        negativeGuidanceStrength: "0",
        negativeGuidanceSteps: "5",
        anatomyReview: false,
        finalCleanup: true,
        finalCleanupStrength: "0.55",
        restorationMode: "off",
        restorationStrength: "1",
        tonalBalance: true,
        promptStyle: "off",
        promptPrefix: "",
        visualRelayMode: "fidelity",
        visualRelaySourcePreset: "custom",
        visualRelaySourcePrefix: "A custom line-art source.",
        visualRelayTargetPreset: "custom",
        visualRelayTargetPrefix: "A custom miniature set.",
      },
    });
    expect(
      validateGenerationForm({
        ...INITIAL_GENERATION_FORM,
        ...remix?.values,
      }).errors,
    ).toEqual({});
  });

  it("normalizes imported Visual Relay settings that the runtime rejects", () => {
    const remix = generationRemixFromMetadata(
      {
        prompt: { positive: "A quiet street" },
        base: {
          width: 4096,
          height: 4096,
          cfg: 1.5,
          negative_guidance: { strength: 0.3, steps: 5 },
          visual_relay: { mode: "fast" },
        },
        stages: {
          tiled_redraw: {
            enabled: true,
            upscale_by: 2,
            steps: 2,
            denoise: 0.1,
            sampler: "euler",
            scheduler: "simple",
            traversal: "checkerboard",
            seed: 1,
          },
          color_match: {
            enabled: true,
            method: "hm-mkl-hm",
            strength: 0.22,
          },
          seedvr2: {
            enabled: false,
            resolution: 4096,
            max_resolution: 4096,
            color_correction: "lab",
            seed: 1,
          },
          blend: {
            enabled: false,
            factor: 0.4,
            mode: "normal",
          },
        },
        models: {
          tiled_redraw_upscaler: "upscale.pth",
          seedvr2_dit: "seedvr2.safetensors",
          blend_upscaler: "upscale.pth",
          blend_refiner: null,
        },
      },
      "source.png",
    );

    expect(remix?.values).toMatchObject({
      cfg: "1",
      negativeGuidanceStrength: "0",
      anatomyReview: false,
      enhancementPreset: "custom",
      enhancementRevision: "",
      tiledRedrawEnabled: false,
      colorMatchEnabled: false,
      visualRelayMode: "fast",
    });
    expect(remix?.values).not.toHaveProperty("width");
    expect(remix?.values).not.toHaveProperty("height");
  });

  it("omits invalid metadata values instead of creating an invalid form", () => {
    const remix = generationRemixFromMetadata(
      {
        prompt: { positive: "safe prompt" },
        models: { diffusion: "../private/model.safetensors" },
        base: {
          width: 1025,
          height: 1024,
          steps: 101,
          seed: "18446744073709551616",
          cfg: 0,
          sampler: "removed_sampler",
          scheduler: "removed_scheduler",
          negative_guidance: { strength: 4, steps: 200 },
        },
      },
      "unsupported.jpg",
    );

    expect(remix?.values).toEqual({
      prompt: "safe prompt",
      mossWorkflow: "standard",
      modelUpscaleEnabled: false,
      dlss5Enabled: false,
      dlss5Position: "final",
      anatomyReview: false,
      finalCleanup: false,
      finalCleanupStrength: "0.4",
      restorationMode: "off",
      restorationStrength: "1",
      tonalBalance: false,
      promptStyle: "off",
      promptPrefix: "",
      visualRelayMode: "off",
    });
  });

  it("does not offer remixing when no usable positive prompt exists", () => {
    expect(
      generationRemixFromMetadata({ prompt: { negative: "blur" } }, "x.jpg"),
    ).toBeNull();
  });

  it("restores durable Style Reference IDs from image metadata", () => {
    const ids = ["a".repeat(32), "b".repeat(32)];
    const remix = generationRemixFromMetadata(
      {
        prompt: { positive: "A new composition" },
        base: {
          style_reference: {
            enabled: true,
            protocol: "ostris-krea2-style-reference",
            references: ids.map((id) => ({ id, sha256: `${id}-sha` })),
          },
        },
      },
      "style-reference.webp",
    );

    expect(remix?.styleReference).toEqual({
      enabled: true,
      references: ids.map((id) => ({
        id,
        url: `/v1/identity-references/${id}`,
        thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
      })),
    });
  });
});

describe("generationRemixFromJob", () => {
  it.each(["text, watermark", ""])(
    "restores explicit negative prompting, including a cleared prompt: %s",
    (negative) => {
      const job: Job = {
        id: "negative-remix",
        state: "succeeded",
        attempts: 1,
        created_at: "",
        started_at: null,
        finished_at: null,
        request: {
          prompt: "A quiet street",
          params: {
            negative_prompt: negative,
            negative_guidance_strength: 0.35,
            negative_guidance_steps: 4,
            cfg: 1,
          },
        },
        result: { paths: [] },
        error: null,
        url: "/v1/jobs/negative-remix",
      };
      expect(generationRemixFromJob(job)?.values).toMatchObject({
        negativePrompt: negative,
        negativeGuidanceStrength: "0.35",
        negativeGuidanceSteps: "4",
        cfg: "1",
      });
    },
  );

  it.each([
    { loras: [] },
    { loras: [{ name: "grain.safetensors", strength: -0.75, triggers: [] }] },
  ])("restores an explicit LoRA stack: $loras", ({ loras }) => {
    const job: Job = {
      id: "abc12345",
      state: "succeeded",
      attempts: 1,
      created_at: "",
      started_at: null,
      finished_at: null,
      request: { prompt: "A quiet street", params: { loras } },
      result: { paths: [] },
      error: null,
      url: "/v1/jobs/abc12345",
    };
    expect(generationRemixFromJob(job)?.values.loras).toEqual(loras);
    const effective: NonNullable<Job["effective"]> = {
      params: {
        seed: 1, width: 2048, height: 2048, steps: 8,
        model: "base.safetensors", negative_prompt: "Effective negative text",
        negative_guidance_strength: 0.2, negative_guidance_steps: 5,
        cfg: 1, sampler: "euler", scheduler: "simple", anatomy_review: false,
        final_cleanup: false, final_cleanup_strength: 0.4,
        tonal_balance: false,
        visual_relay_mode: "off",
        loras: [],
      },
      enhancement: EXPECTED_ENHANCEMENT,
      output: {
        subdir: "",
        format: "jpg",
      },
    };
    expect(generationRemixFromJob({ ...job, effective })?.values).toMatchObject({
      negativePrompt: "Effective negative text",
      negativeGuidanceStrength: "0.2",
      negativeGuidanceSteps: "5",
      cfg: "1",
      seed: "1",
      width: "2048",
      height: "2048",
      steps: "8",
      model: "base.safetensors",
      sampler: "euler",
      scheduler: "simple",
      visualRelayMode: "off",
      loras,
    });
  });

  it("prefers the requested visual relay mode and falls back to effective", () => {
    const effective: NonNullable<Job["effective"]> = {
      params: {
        seed: 1,
        width: 2048,
        height: 2048,
        steps: 8,
        model: "base.safetensors",
        negative_prompt: "",
        negative_guidance_strength: 0,
        negative_guidance_steps: 5,
        cfg: 1,
        sampler: "euler",
        scheduler: "simple",
        anatomy_review: false,
        final_cleanup: false,
        final_cleanup_strength: 0.4,
        restoration_mode: "off",
        restoration_strength: 1,
        tonal_balance: false,
        visual_relay_mode: "fidelity",
        loras: [],
      },
      enhancement: EXPECTED_ENHANCEMENT,
      output: {
        subdir: "",
        format: "jpg",
      },
    };
    expect(generationRemixFromJob({
      id: "relay-remix",
      state: "succeeded",
      attempts: 1,
      created_at: "",
      started_at: null,
      finished_at: null,
      request: {
        prompt: "A quiet street",
        params: {
          visual_relay_mode: "fast",
          visual_relay_source_prefix: "A requested source.",
          visual_relay_target_prefix: "A requested target.",
        },
      },
      effective,
      result: { paths: [] },
      error: null,
      url: "/v1/jobs/relay-remix",
    })?.values).toMatchObject({
      visualRelayMode: "fast",
      visualRelaySourcePreset: "custom",
      visualRelaySourcePrefix: "A requested source.",
      visualRelayTargetPreset: "custom",
      visualRelayTargetPrefix: "A requested target.",
    });
    expect(generationRemixFromJob({
      id: "relay-effective",
      state: "succeeded",
      attempts: 1,
      created_at: "",
      started_at: null,
      finished_at: null,
      request: { prompt: "A quiet street" },
      effective,
      result: { paths: [] },
      error: null,
      url: "/v1/jobs/relay-effective",
    })?.values.visualRelayMode).toBe("fidelity");
  });

  it("restores and retries the exact uploaded structure control", () => {
    const id = "f".repeat(32);
    const job: Job = {
      id: "structure-control",
      state: "failed",
      request: {
        prompt: "A ceramic garden",
        control: {
          image: id,
          type: "depth",
          mode: "fidelity",
          strength: 0.7,
        },
      },
      attempts: 1,
      created_at: "2026-01-01T00:00:00Z",
      started_at: "2026-01-01T00:00:01Z",
      finished_at: "2026-01-01T00:00:02Z",
      result: null,
      error: "worker restarted",
      url: "/v1/jobs/structure-control",
    };

    const remix = generationRemixFromJob(job);

    expect(remix?.values).toMatchObject({
      structureControlType: "depth",
      structureControlMode: "fidelity",
      structureControlStrength: "0.7",
    });
    expect(remix?.structureControl?.reference).toEqual({
      id,
      url: `/v1/identity-references/${id}`,
      thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
    });
    expect(jobResubmission(job)?.control).toEqual(
      job.request.control,
    );
  });

  it("restores and retries Style Reference IDs in order", () => {
    const ids = ["a".repeat(32), "b".repeat(32)];
    const job: Job = {
      id: "style-reference",
      state: "failed",
      request: {
        prompt: "A new composition",
        style_reference: { images: ids },
      },
      attempts: 1,
      created_at: "2026-01-01T00:00:00Z",
      started_at: null,
      finished_at: null,
      result: null,
      error: "worker restarted",
      url: "/v1/jobs/style-reference",
    };

    expect(jobResubmission(job)?.style_reference).toEqual({
      images: ids,
    });
    expect(generationRemixFromJob(job)?.styleReference).toEqual({
      enabled: true,
      references: ids.map((id) => ({
        id,
        url: `/v1/identity-references/${id}`,
        thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
      })),
    });
  });
});

describe("validateGenerationSettings", () => {
  it("captures a complete reusable setup even when prompt and negatives are blank", () => {
    const result = validateGenerationSettings({
      ...INITIAL_GENERATION_FORM,
      width: "2048",
      height: "2048",
      model: "base.safetensors",
      cfg: "1",
      sampler: "er_sde",
      scheduler: "simple",
      negativeGuidanceStrength: "0",
      negativeGuidanceSteps: "5",
      loras: [],
    });

    expect(result.errors).toEqual({});
    expect(result.settings).toEqual({
      params: {
        seed: "random",
        performance_mode: "standard",
        acceleration_mode: "standard",
        variation_mode: "stable",
        width: 2048,
        height: 2048,
        steps: 8,
        model: "base.safetensors",
        vae_degrid: true,
        negative_prompt: "",
        negative_guidance_strength: 0,
        negative_guidance_steps: 5,
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        anatomy_review: false,
        final_cleanup: false,
        final_cleanup_strength: 0.4,
        restoration_mode: "off",
        restoration_strength: 1,
        tonal_balance: false,
        prompt_style: "off",
        visual_relay_mode: "off",
        loras: [],
      },
      enhancement: EXPECTED_ENHANCEMENT,
      output: {
        subdir: "",
        format: "jpg",
      },
    });
  });

  it("submits independent vae_degrid and seedvr2.degrid toggles and omits vae_degrid for MOSS", () => {
    const kreaResult = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet studio portrait",
      vaeDegrid: false,
      seedvr2Degrid: false,
    });
    expect(kreaResult.errors).toEqual({});
    expect(kreaResult.payload?.params?.vae_degrid).toBe(false);
    expect(kreaResult.payload?.enhancement?.seedvr2.degrid).toBe(false);

    const mossResult = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet studio portrait",
      model: "moss_image_sft",
      decodeVae: "",
      steps: "50",
      cfg: "3",
      sampler: "euler",
      scheduler: "moss",
      width: "1024",
      height: "1024",
      loras: [],
      vaeDegrid: false,
      seedvr2Degrid: false,
    });
    expect(mossResult.errors).toEqual({});
    expect(mossResult.payload?.params).not.toHaveProperty("vae_degrid");
    expect(mossResult.payload?.enhancement?.seedvr2.degrid).toBe(false);
  });

  it("ignores positive prompt length because recipes do not store prompts", () => {
    const result = validateGenerationSettings({
      ...COMPLETE_FORM,
      prompt: "x".repeat(MAX_PROMPT_LENGTH + 1),
    });

    expect(result.errors.prompt).toBeUndefined();
    expect(result.settings).not.toBeNull();
  });

  it("requires complete fields before settings can be persisted", () => {
    const result = validateGenerationSettings(INITIAL_GENERATION_FORM);

    expect(result.settings).toBeNull();
    expect(result.errors).toMatchObject({
      dimensions: expect.any(String),
      model: expect.any(String),
      sampler: expect.any(String),
      scheduler: expect.any(String),
    });
  });

  it("allows MOSS base renders with an explicit cross-model Z-Image refiner", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "Editorial portrait in soft window light",
      model: "moss_image_sft",
      decodeVae: "",
      steps: "50",
      cfg: "3",
      sampler: "euler",
      scheduler: "moss",
      width: "1024",
      height: "1024",
      loras: [],
      tiledRedrawEnabled: true,
      tiledRedrawModel: "z_image_turbo_bf16.safetensors",
      tiledRedrawSteps: "9",
      tiledRedrawDenoise: "0.35",
    });

    expect(result.errors).toEqual({});
    expect(result.payload?.enhancement?.tiled_redraw.model).toBe(
      "z_image_turbo_bf16.safetensors",
    );
  });

  it("submits acceleration_mode turbo across both Krea 2 and MOSS models", () => {
    const krea = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "Sunlit botanical greenhouse",
      accelerationMode: "turbo",
    });
    expect(krea.errors).toEqual({});
    expect(krea.payload?.params?.acceleration_mode).toBe("turbo");

    const moss = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "Sunlit botanical greenhouse",
      model: "moss_image_sft",
      decodeVae: "",
      steps: "50",
      cfg: "3",
      sampler: "euler",
      scheduler: "moss",
      width: "1024",
      height: "1024",
      loras: [],
      accelerationMode: "turbo",
    });
    expect(moss.errors).toEqual({});
    expect(moss.payload?.params?.acceleration_mode).toBe("turbo");
  });

  it("allows MOSS LoRAs on MOSS-Image-SFT and rejects them on MOSS DMD", () => {
    const sft = validateGenerationSettings({
      ...COMPLETE_FORM,
      model: "moss_image/moss-moody-mix__v7.2-fp8.safetensors",
      decodeVae: "flux2-vae__f32.safetensors",
      steps: "25",
      cfg: "3",
      sampler: "euler",
      scheduler: "moss",
      width: "1024",
      height: "1024",
      loras: [{
        name: "moss_image/styles/moss-cinematic-photography__v1.0.0.safetensors",
        strength: 0.8,
        triggers: [],
      }],
    });
    expect(sft.errors).toEqual({});
    expect(sft.settings?.params.loras).toEqual([
      {
        name: "moss_image/styles/moss-cinematic-photography__v1.0.0.safetensors",
        strength: 0.8,
        triggers: [],
      },
    ]);

    const dmd = validateGenerationSettings({
      ...COMPLETE_FORM,
      model: "moss_image_sft_dmd",
      decodeVae: "",
      steps: "8",
      cfg: "1",
      sampler: "euler",
      scheduler: "moss",
      width: "1024",
      height: "1024",
      negativePrompt: "",
      loras: [{
        name: "moss_image/styles/moss-cinematic-photography__v1.0.0.safetensors",
        strength: 0.8,
        triggers: [],
      }],
    });
    expect(dmd.errors.loras).toContain("MOSS-Image-SFT");
  });

  it("serializes empty custom prompt_prefix explicitly so it overrides inherited prefixes", () => {
    const result = validateGenerationSettings({
      ...COMPLETE_FORM,
      promptStyle: "custom",
      promptPrefix: "   ",
    });
    expect(result.errors.promptPrefix).toBeUndefined();
    expect(result.settings?.params?.prompt_style).toBe("custom");
    expect(result.settings?.params?.prompt_prefix).toBe("");
  });
});
