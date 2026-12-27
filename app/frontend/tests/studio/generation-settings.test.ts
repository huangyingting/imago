import { describe, expect, it } from "vitest";

import { serializeExactJson } from "../../src/lib/api";
import type { ComposerOptions, Job, ModelBackend } from "../../src/types/api";
import {
  expectedOutputSize,
  outputSizeRules,
  clampSteps,
  generationRemixFromJob,
  generationRemixFromMetadata,
  INITIAL_GENERATION_FORM,
  defaultRedrawFields,
  compatibleDecodeVae,
  jobResubmission,
  lorasCarryOver,
  stepPolicy,
  validateGenerationForm,
  validateGenerationSettings,
} from "../../src/lib/generation";
import {
  COMPOSER_LIMITS,
  DEFAULT_ENHANCEMENT,
  DEFAULT_FORM,
  IDEOGRAM_MODEL,
  KREA2_MODEL,
  MOSS_DMD_MODEL,
  MOSS_MODEL,
  QWEN_MODEL,
  backendFor,
} from "../backendFixtures";

const {
  max_loras: MAX_LORAS,
  max_lora_strength: MAX_LORA_STRENGTH,
  max_prompt_length: MAX_PROMPT_LENGTH,
} = COMPOSER_LIMITS;

const WITH_LIMITS = { limits: COMPOSER_LIMITS };
const DLSS5_LIMITS = COMPOSER_LIMITS.enhancement.dlss5;

const COMPLETE_FORM = {
  ...DEFAULT_FORM,
  width: "2048",
  height: "2048",
  seed: "random",
  model: "base.safetensors",
  decodeVae: "Wan2.1_VAE.pth",
  steps: "8",
  cfg: "1",
  sampler: "er_sde" as const,
  scheduler: "simple" as const,
  negativeGuidanceStrength: "0",
  negativeGuidanceSteps: "5",
};

const EXPECTED_ENHANCEMENT = DEFAULT_ENHANCEMENT;

describe("MOSS generation settings", () => {
  // Presets come from the service's published descriptions, never the UI.
  const moss = backendFor(MOSS_MODEL);
  const dmdBackend = backendFor(MOSS_DMD_MODEL);
  const form = {
    ...COMPLETE_FORM, model: MOSS_MODEL, decodeVae: "",
    steps: String(moss.default_steps), cfg: String(moss.default_cfg),
    sampler: moss.default_sampler, scheduler: moss.default_scheduler,
    width: "1024", height: "1024", loras: [],
  };

  it("clamps steps to each model's published range", () => {
    const krea = backendFor(KREA2_MODEL);
    const beyond = Math.max(krea.composer.steps_max, moss.composer.steps_max) + 1;
    expect(clampSteps(beyond, krea)).toBe(krea.composer.steps_max);
    expect(clampSteps(moss.composer.steps_max, moss)).toBe(moss.composer.steps_max);
    expect(clampSteps(beyond, moss)).toBe(moss.composer.steps_max);
    expect(clampSteps(beyond, dmdBackend)).toBe(dmdBackend.composer.fixed_steps);
    // Without the service's description no model range applies.
    expect(clampSteps(beyond)).toBe(beyond);
    const result = validateGenerationForm({ ...form, prompt: "A poster" }, "en-US", { backend: moss });
    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      model: MOSS_MODEL, steps: moss.default_steps, cfg: moss.default_cfg,
      sampler: moss.default_sampler, scheduler: moss.default_scheduler,
    });
    expect(result.payload?.params).not.toHaveProperty("decode_vae");
  });

  it("reads fixed steps and CFG from the published workflow and model protocol", () => {
    const krea = backendFor(KREA2_MODEL);
    const fast = krea.composer.workflows.find((item) => item.id === "fast")!;
    expect(stepPolicy(krea, "fast")).toMatchObject({
      fixedWorkflow: fast, fixedSteps: fast.steps, minimum: fast.steps, maximum: fast.steps,
      distilled: false, fixedCfg: fast.cfg,
    });
    expect(stepPolicy(krea, "standard")).toMatchObject({
      fixedWorkflow: null, fixedSteps: null, fixedCfg: null,
      minimum: krea.composer.steps_min, maximum: krea.composer.steps_max,
    });
    expect(stepPolicy(dmdBackend)).toMatchObject({
      fixedSteps: dmdBackend.composer.fixed_steps, distilled: true, fixedCfg: 1,
    });
    expect(stepPolicy(undefined)).toMatchObject({
      fixedSteps: null, minimum: 1, maximum: null, defaultSteps: null, fixedCfg: null,
    });
  });

  it("keeps only a decode VAE the selected model lists", () => {
    const listed = moss.decode_vaes[0];
    expect(compatibleDecodeVae(moss, "other.safetensors", listed)).toBe(listed);
    expect(compatibleDecodeVae(moss, "other.safetensors")).toBe("");
    expect(compatibleDecodeVae(backendFor(QWEN_MODEL), listed)).toBe("");
    // Without the service's description the request stands as chosen.
    expect(compatibleDecodeVae(undefined, "", "chosen.safetensors")).toBe("chosen.safetensors");
  });

  it("carries LoRAs only between models that take them and share a LoRA family", () => {
    const krea = backendFor(KREA2_MODEL);
    expect(lorasCarryOver(moss, backendFor("moss_image/moss-local-finetune__bf16.safetensors"))).toBe(true);
    expect(lorasCarryOver(krea, moss)).toBe(false);
    expect(lorasCarryOver(moss, dmdBackend)).toBe(false);
    expect(lorasCarryOver(undefined, moss)).toBe(false);
  });

  it("restores recorded settings verbatim from metadata and jobs", () => {
    const model = "custom_checkpoint.safetensors";
    const metadata = generationRemixFromMetadata({
      prompt: { positive: "A geometric poster", user: "A geometric poster" },
      backend: { id: "moss_image", family: "moss_image" },
      models: { diffusion: model, decode_vae: "moss_image_flux2" },
      base: { steps: 50, cfg: 3, sampler: "euler", scheduler: "moss" },
    }, "poster.png");
    // The composer normalizes against the model's presets once it loads.
    expect(metadata?.values).toMatchObject({
      model, steps: "50", cfg: "3", scheduler: "moss", decodeVae: "moss_image_flux2",
    });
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
      ...form, prompt: "A poster",
      decodeVae: "qwen_image_vae.safetensors", width: "1016",
      workflow: "explore",
    }, "en-US", { backend: moss });
    expect(result.payload).toBeNull();
    expect(result.errors).toHaveProperty("decodeVae");
    expect(result.errors).toHaveProperty("dimensions");
    expect(result.errors).toHaveProperty("workflow");
  });

  it("validates the published distilled protocol", () => {
    const steps = dmdBackend.composer.fixed_steps!;
    const cfg = dmdBackend.default_cfg;
    const dmd = {
      ...form, model: MOSS_DMD_MODEL, steps: String(steps), cfg: String(cfg), prompt: "A poster",
      sampler: dmdBackend.default_sampler, scheduler: dmdBackend.default_scheduler,
    };
    const context = { backend: dmdBackend };
    const result = validateGenerationForm(dmd, "en-US", context);
    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      model: dmd.model, steps, cfg, negative_prompt: "",
    });
    const invalid = validateGenerationForm(
      { ...dmd, steps: String(steps + 1), cfg: String(cfg + 2), negativePrompt: "blur" }, "en-US", context,
    );
    expect(invalid.payload).toBeNull();
    expect(invalid.errors).toHaveProperty("steps");
    expect(invalid.errors).toHaveProperty("cfg");
    expect(invalid.errors).toHaveProperty("negativePrompt");
    const remix = generationRemixFromMetadata({
      prompt: { positive: "A poster", user: "A poster" },
      models: { diffusion: dmd.model },
      base: { steps, cfg, sampler: dmd.sampler, scheduler: dmd.scheduler },
    }, "dmd.png");
    expect(remix?.values).toMatchObject({ steps: dmd.steps, cfg: dmd.cfg, model: dmd.model });
  });
});

describe("expectedOutputSize", () => {
  // Krea 2 redraws itself; its published tile multiple and SeedVR2's
  // published output multiple size the output.
  const rules = outputSizeRules(COMPOSER_LIMITS, backendFor(KREA2_MODEL));

  it("knows no size before the service publishes its stage rules", () => {
    expect(expectedOutputSize(COMPLETE_FORM, outputSizeRules(undefined, undefined))).toBeNull();
  });
  it("reports direct model upscale dimensions without DLSS changing them", () => {
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "1376",
      height: "2048",
      seedvr2Enabled: false,
      modelUpscaleEnabled: true,
      modelUpscaleResolution: "3072",
    }, rules)).toEqual({ width: 2064, height: 3072 });
  });
  it("distinguishes the base canvas from the enhanced output", () => {
    expect(expectedOutputSize(COMPLETE_FORM, rules)).toEqual({
      width: 4096,
      height: 4096,
    });
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "1536",
      height: "1024",
    }, rules)).toEqual({
      width: 4096,
      height: 2720,
    });
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "496",
      height: "264",
      seedvr2MaxResolution: "8192",
    }, rules)).toEqual({
      width: 7680,
      height: 4096,
    });
  });

  it("snaps a tiled redraw to the redraw model's multiple, ties to even", () => {
    // 1008 x 1.5 = 1512, halfway between two multiples of 16.
    expect(rules.redrawMultiple).toBe(16);
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "1008",
      height: "1008",
      tiledRedrawEnabled: true,
      tiledRedrawUpscaleBy: "1.5",
      seedvr2Enabled: false,
    }, rules)).toEqual({
      width: 1504,
      height: 1504,
    });
    // 1016 x 1.5 = 1524: 1520 on a 16-pixel redraw, 1536 on a 32-pixel one.
    expect(expectedOutputSize({
      ...COMPLETE_FORM,
      width: "1016",
      height: "1016",
      tiledRedrawEnabled: true,
      tiledRedrawUpscaleBy: "1.5",
      seedvr2Enabled: false,
    }, { ...rules, redrawMultiple: 32 })).toEqual({
      width: 1536,
      height: 1536,
    });
  });
});

describe("validateGenerationForm", () => {
  it("validates DLSS intensity and rejects competing direct upscale paths", () => {
    const { min, max } = DLSS5_LIMITS.intensity;
    for (const intensity of [String(min - 1), String(max + 0.1), "NaN", ""]) {
      expect(validateGenerationForm({
        ...COMPLETE_FORM, prompt: "image", dlss5Enabled: true,
        dlss5Intensity: intensity,
      }, "en-US", WITH_LIMITS).errors.dlss5Intensity).toBeTruthy();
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
        dlss5: {
          enabled: true, position: "final", intensity: 0.7, style: 0, tone: 1,
          structure: 1, skin: -1, auto_mask: true, configured_seed: "generation",
        },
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
    ["dlss5Style", "-1"], ["dlss5Style", String(DLSS5_LIMITS.style.max + 1)], ["dlss5Style", "0.5"],
    ["dlss5Tone", String(DLSS5_LIMITS.tone.min - 0.1)],
    ["dlss5Tone", String(DLSS5_LIMITS.tone.max + 0.1)], ["dlss5Tone", ""],
    ["dlss5Structure", String(DLSS5_LIMITS.structure.min - 1)], ["dlss5Structure", "NaN"],
    ["dlss5Skin", String(DLSS5_LIMITS.skin.min - 0.1)],
    ["dlss5Skin", String(DLSS5_LIMITS.skin.max + 0.1)],
    ["dlss5Seed", "-1"], ["dlss5Seed", String(DLSS5_LIMITS.seed.max + 1)],
    ["dlss5Seed", "0.5"], ["dlss5Seed", "random"],
  ] as const)("rejects invalid DLSS control %s=%s", (field, value) => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM, prompt: "image", [field]: value,
    }, "en-US", WITH_LIMITS);
    expect(result.errors[field]).toBeTruthy();
    expect(result.payload).toBeNull();
  });

  it.each(["0", String(DLSS5_LIMITS.seed.max), "generation"])("submits the independent DLSS seed %s", (seed) => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM, prompt: "image", dlss5Enabled: true, dlss5Seed: seed,
    }, "en-US", WITH_LIMITS);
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
    const side = COMPOSER_LIMITS.min_dlss5_input_side;
    const form = {
      ...COMPLETE_FORM, prompt: "image", width: String(side - 1), height: "64",
      dlss5Enabled: true, modelUpscaleEnabled: true, modelUpscaleResolution: "128",
      seedvr2Enabled: false, blendEnabled: false,
    };
    expect(validateGenerationForm({ ...form, dlss5Position: "final" }, "en-US", WITH_LIMITS).errors)
      .toEqual({});
    const early = validateGenerationForm({ ...form, dlss5Position: "before-upscale" }, "en-US", WITH_LIMITS);
    expect(early.errors.dlss5Enabled).toBe(`DLSS 5 needs at least ${side} pixels on each input side.`);
    expect(early.payload).toBeNull();
    expect(validateGenerationForm({
      ...form, dlss5Position: "before-upscale", dlss5Intensity: "0",
    }, "en-US", WITH_LIMITS).errors).toEqual({});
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

  it("holds model IDs to the part counts the service publishes", () => {
    const parts = (count: number) => Array.from({ length: count }, (_, index) => `p${index}`).join("/");
    const valid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      model: parts(COMPOSER_LIMITS.max_model_id_parts),
      loras: [{ name: parts(COMPOSER_LIMITS.max_lora_id_parts), strength: 1, triggers: [] }],
    }, "en-US", WITH_LIMITS);
    expect(valid.errors.model).toBeUndefined();
    expect(valid.errors.loras).toBeUndefined();

    const invalid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      model: parts(COMPOSER_LIMITS.max_model_id_parts + 1),
      decodeVae: parts(COMPOSER_LIMITS.max_decode_vae_id_parts + 1),
      loras: [{ name: parts(COMPOSER_LIMITS.max_lora_id_parts + 1), strength: 1, triggers: [] }],
    }, "en-US", WITH_LIMITS);
    expect(invalid.errors.model).toContain("not a path");
    expect(invalid.errors.decodeVae).toContain("not a path");
    expect(invalid.errors.loras).toBe("Use a safe LoRA library identifier.");
  });

  it("accepts only the choices the service publishes", () => {
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      outputFormat: "gif",
      restorationMode: "unknown",
      dlss5Position: "middle",
      tiledRedrawTraversal: "spiral",
    }, "en-US", WITH_LIMITS);

    expect(result.errors).toMatchObject({
      outputFormat: `Output format must be one of: ${COMPOSER_LIMITS.output_formats.join(", ")}.`,
      restorationMode: "Choose a supported restoration mode.",
      dlss5Position: `DLSS 5 position must be one of: ${DLSS5_LIMITS.positions.join(", ")}.`,
      tiledRedrawTraversal:
        `Tiled redraw traversal must be one of: ${COMPOSER_LIMITS.enhancement.tiled_redraw.traversals.join(", ")}.`,
    });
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
      }, "en-US", { limits: COMPOSER_LIMITS });
      expect(result.errors).toEqual({});
      expect(result.payload?.params?.loras).toEqual(loras);
    },
  );

  it.each([-MAX_LORA_STRENGTH - 0.01, MAX_LORA_STRENGTH + 0.01, NaN, Infinity, -Infinity])(
    "rejects an invalid LoRA strength of %s",
    (strength) => {
      const result = validateGenerationForm({
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        loras: [{ name: "grain.safetensors", strength, triggers: [] }],
      }, "en-US", { limits: COMPOSER_LIMITS });
      expect(result.errors.loras).toContain(`between -${MAX_LORA_STRENGTH} and ${MAX_LORA_STRENGTH}`);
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

  it("accepts the published LoRA stack size and rejects one more", () => {
    const stack = Array.from({ length: MAX_LORAS }, (_, index) => ({
      name: `${index}.safetensors`,
      strength: 1,
      triggers: [],
    }));
    const accepted = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras: stack,
    }, "en-US", { limits: COMPOSER_LIMITS });
    const rejected = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      loras: [
        ...stack,
        { name: `${MAX_LORAS}.safetensors`, strength: 1, triggers: [] },
      ],
    }, "en-US", { limits: COMPOSER_LIMITS });

    expect(accepted.errors).toEqual({});
    expect(accepted.payload?.params?.loras).toHaveLength(MAX_LORAS);
    expect(rejected.errors.loras).toBe(`Use at most ${MAX_LORAS} LoRAs.`);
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
      finalCleanup: false,
      restorationMode: "off",
      tonalBalance: false,
    });

    const on = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      finalCleanup: true,
      restorationMode: "scunet-real-psnr",
      tonalBalance: true,
    });

    expect(off.payload?.params?.final_cleanup).toBe(false);
    expect(off.payload?.params?.final_cleanup_strength).toBe(0.4);
    expect(off.payload?.params?.restoration_mode).toBe("off");
    expect(off.payload?.params?.restoration_strength).toBe(1);
    expect(off.payload?.params?.tonal_balance).toBe(false);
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
      "tiledRedrawEnabled",
      { tiledRedrawEnabled: true },
      "Visual Relay does not support tiled redraw.",
    ],
  ] as const)(
    "reports the Visual Relay conflict on %s",
    (field, conflicting, message) => {
      // Krea 2 publishes visual relay among its CFG-free tasks.
      const result = validateGenerationForm({
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        visualRelayMode: "fast",
        ...conflicting,
      }, "en-US", { backend: backendFor(KREA2_MODEL) });

      expect(result.errors[field]).toBe(message);
      expect(result.payload).toBeNull();
    },
  );

  it("leaves CFG free for visual relay on a model that guides it", () => {
    const krea = backendFor(KREA2_MODEL);
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet street",
      visualRelayMode: "fast",
      cfg: "1.5",
    }, "en-US", { backend: { ...krea, cfg_free_tasks: [] } });

    expect(result.errors.cfg).toBeUndefined();
  });

  it("rejects canvases above the selected model's visual relay pixel budget", () => {
    const krea = backendFor(KREA2_MODEL);
    const budget = krea.resolution.task_max_pixels.visual_relay;
    const height = 2048;
    const width = Math.ceil((budget + 1) / height / krea.resolution.multiple) * krea.resolution.multiple;
    const form = {
      ...COMPLETE_FORM,
      model: KREA2_MODEL,
      prompt: "A quiet street",
      width: String(width),
      height: String(height),
    };
    const result = validateGenerationForm(
      { ...form, visualRelayMode: "fast" }, "en-US", { backend: krea },
    );

    expect(result.errors.dimensions).toBe(
      `Visual Relay target must not exceed ${budget.toLocaleString("en-US")} pixels; use SeedVR2 for larger output.`,
    );
    expect(result.payload).toBeNull();
    // A direct render takes the model's full canvas.
    expect(validateGenerationForm(form, "en-US", { backend: krea }).errors.dimensions).toBeUndefined();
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
        model: KREA2_MODEL,
        decodeVae: "",
        prompt: "A paper city in this composition",
        structureControlMode: "fidelity",
        structureControlStrength: "0.85",
      },
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
        structureControlAvailable: true,
        structureControlReference: reference,
      },
    );

    expect(result.errors).toEqual({});
    // The panel's image fills the role the model's structure mode declares.
    expect(result.payload?.references).toEqual({
      mode: "structure",
      images: { structure: [reference.id] },
      variant: "fidelity",
      strength: 0.85,
    });

    // Variants come from the model's declared structure mode.
    const undeclared = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        model: KREA2_MODEL,
        decodeVae: "",
        prompt: "A paper city in this composition",
        structureControlMode: "turbo",
        structureControlStrength: "0.85",
      },
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
        structureControlAvailable: true,
        structureControlReference: reference,
      },
    );
    expect(undeclared.errors.structureControl).toBe("Choose a structure control mode this model offers.");
  });

  const kreaStructure = backendFor(KREA2_MODEL).reference_modes!
    .find((mode) => mode.task === "structure_control")!;
  const [minStructure, maxStructure] = kreaStructure.strength!;

  it.each([
    [
      { structureControlAvailable: false },
      "structureControl",
      "Structure control is unavailable on this worker.",
    ],
    [
      { structureControlAvailable: true, backend: backendFor(KREA2_MODEL) },
      "structureControlStrength",
      `Structure strength must be between ${minStructure} and ${maxStructure}.`,
    ],
  ] as const)(
    "rejects unusable structure control",
    (context, field, message) => {
      const result = validateGenerationForm(
        {
          ...COMPLETE_FORM,
          prompt: "A paper city",
          structureControlMode: kreaStructure.variants[0],
          structureControlStrength: String(maxStructure + 1),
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

  it("bounds enhancement values by the service's published limits", () => {
    const { min, max } = COMPOSER_LIMITS.enhancement.model_upscale.resolution;
    const cfgMin = COMPOSER_LIMITS.enhancement.tiled_redraw.cfg.min;
    const form = {
      ...COMPLETE_FORM, prompt: "image",
      modelUpscaleResolution: String(max + 1), tiledRedrawCfg: String(cfgMin - 0.5),
    };
    const bounded = validateGenerationForm(form, "en-US", WITH_LIMITS);
    expect(bounded.errors.modelUpscaleResolution).toBe(
      `Model upscale target must be between ${min} and ${max}.`,
    );
    expect(bounded.errors.tiledRedrawCfg).toBe(`Tiled redraw CFG must be at least ${cfgMin}.`);
    // Until the service answers, its bounds stay with the service.
    const unbounded = validateGenerationForm(form);
    expect(unbounded.errors.modelUpscaleResolution).toBeUndefined();
    expect(unbounded.errors.tiledRedrawCfg).toBeUndefined();

    const subdirLimit = COMPOSER_LIMITS.max_output_subdir_length;
    expect(validateGenerationForm(
      { ...COMPLETE_FORM, prompt: "image", outputSubdir: "a".repeat(subdirLimit + 1) },
      "en-US",
      WITH_LIMITS,
    ).errors.outputSubdir).toBe(
      `Output subdirectory must be at most ${subdirLimit.toLocaleString("en-US")} characters.`,
    );
  });

  it("validates final cleanup strength", () => {
    const { min, max } = COMPOSER_LIMITS.final_cleanup_strength;
    const invalid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      finalCleanup: true,
      finalCleanupStrength: String(max + 0.1),
    }, "en-US", WITH_LIMITS);
    const valid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      finalCleanup: true,
      finalCleanupStrength: "0.4",
    });

    expect(invalid.errors.finalCleanupStrength).toBe(
      `Final cleanup strength must be between ${min} and ${max}.`,
    );
    expect(valid.errors.finalCleanupStrength).toBeUndefined();
    expect(valid.payload?.params?.final_cleanup).toBe(true);
    expect(valid.payload?.params?.final_cleanup_strength).toBe(0.4);
  });

  it("validates restoration mode and strength", () => {
    const { min, max } = COMPOSER_LIMITS.restoration_strength;
    const invalid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      restorationMode: "unknown" as never,
      restorationStrength: String(max + 0.1),
    }, "en-US", WITH_LIMITS);
    const valid = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      restorationMode: "dncnn-color-blind",
      restorationStrength: "0.7",
    });

    expect(invalid.errors.restorationMode).toMatch(/supported/i);
    expect(invalid.errors.restorationStrength).toBe(
      `Restoration strength must be between ${min} and ${max}.`,
    );
    expect(valid.errors.restorationMode).toBeUndefined();
    expect(valid.errors.restorationStrength).toBeUndefined();
    expect(valid.payload?.params?.restoration_mode).toBe(
      "dncnn-color-blind",
    );
    expect(valid.payload?.params?.restoration_strength).toBe(0.7);
  });

  it("builds the complete supported job payload", () => {
    const result = validateGenerationForm({
      ...DEFAULT_FORM,
      prompt: "A quiet mountain observatory at dusk",
      width: "1344",
      height: "768",
      steps: "12",
      seed: "18446744073709551615",
      model: "moodyKrea2Mix_v50BF16.safetensors",
      decodeVae: "",
      negativePrompt: "text, watermark",
      cfg: "1",
      sampler: "er_sde",
      scheduler: "simple",
      negativeGuidanceStrength: "0",
      negativeGuidanceSteps: "5",
      promptAdherenceStrength: "0",
      visualRelayMode: "fast",
      outputSubdir: "editorial/dusk",
      loras: [{ name: "grain.safetensors", strength: 0.65, triggers: [] }],
    });

    expect(result.errors).toEqual({});
    expect(result.payload).toEqual({
      prompt: "A quiet mountain observatory at dusk",
      params: {
        acceleration_mode: "standard",
        width: 1344,
        height: 768,
        steps: 12,
        seed: BigInt(COMPOSER_LIMITS.max_seed),
        model: "moodyKrea2Mix_v50BF16.safetensors",
        vae_degrid: true,
        negative_prompt: "text, watermark",
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        negative_guidance_strength: 0,
        negative_guidance_steps: 5,
        prompt_adherence_strength: 0,
        final_cleanup: false,
        final_cleanup_strength: 0.4,
        restoration_mode: "off",
        restoration_strength: 1,
        tonal_balance: false,
        prompt_style: "off",
        visual_relay_mode: "fast",
        visual_relay_source_prefix: DEFAULT_FORM.visualRelaySourcePrefix,
        visual_relay_target_prefix: DEFAULT_FORM.visualRelayTargetPrefix,
        loras: [{ name: "grain.safetensors", strength: 0.65, triggers: [] }],
      },
      enhancement: EXPECTED_ENHANCEMENT,
      output: {
        subdir: "editorial/dusk",
        format: "jpg",
      },
    });
  });

  it("submits a fixed workflow with the sampling program it declares", () => {
    const krea = backendFor(KREA2_MODEL);
    const fast = krea.composer?.workflows.find((item) => item.id === "fast");
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      model: KREA2_MODEL,
      decodeVae: "",
      prompt: "Portrait in soft window light",
      workflow: "fast",
      steps: String(fast?.steps),
      cfg: String(fast?.cfg),
      sampler: fast?.sampler as typeof COMPLETE_FORM.sampler,
      scheduler: fast?.scheduler as typeof COMPLETE_FORM.scheduler,
      negativeGuidanceStrength: "0",
      visualRelayMode: "off",
      loras: [],
    }, "en-US", { backend: krea });

    expect(result.errors).toEqual({});
    expect(result.payload?.params).toMatchObject({
      workflow: "fast",
      steps: fast?.steps,
      cfg: fast?.cfg,
      sampler: fast?.sampler,
      scheduler: fast?.scheduler,
    });
  });

  it("rejects what a fixed workflow declares it does not take", () => {
    const krea = backendFor(KREA2_MODEL);
    const explore = krea.composer?.workflows.find((item) => item.id === "explore");
    const styledExplore = validateGenerationForm({
      ...COMPLETE_FORM,
      model: KREA2_MODEL,
      decodeVae: "",
      workflow: "explore",
      steps: String(explore?.steps),
      loras: [{ name: "style.safetensors", strength: 0.5, triggers: [] }],
    }, "en-US", { backend: krea });
    const wrongCfg = validateGenerationForm({
      ...COMPLETE_FORM,
      model: KREA2_MODEL,
      decodeVae: "",
      workflow: "explore",
      steps: String(explore?.steps),
      cfg: "2",
      loras: [],
    }, "en-US", { backend: krea });

    expect(explore?.creative_adapters).toBe(false);
    expect(styledExplore.errors.loras).toMatch(/base model without LoRAs/i);
    expect(wrongCfg.errors.cfg).toMatch(/fixed CFG/i);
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
    const limit = COMPOSER_LIMITS.max_visual_relay_prefix_length;
    const result = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A relay scene",
      visualRelayMode: "fast",
      visualRelayTargetPreset: "custom",
      visualRelayTargetPrefix: "x".repeat(limit + 1),
    }, "en-US", { limits: COMPOSER_LIMITS });

    expect(result.payload).toBeNull();
    expect(result.errors.visualRelayTargetPrefix).toBe(
      `Visual Relay target instructions must be at most ${limit.toLocaleString("en-US")} characters.`,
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

    const krea = backendFor(KREA2_MODEL);
    const { multiple, max_dimension: maxDimension } = krea.resolution;
    const unaligned = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      width: String(1024 + 1),
      height: "1024",
    }, "en-US", { backend: krea });
    expect(unaligned.errors.dimensions).toBe(
      `${krea.display_name} dimensions must be multiples of ${multiple}.`,
    );

    const oversized = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      width: String(maxDimension),
      height: String(maxDimension + multiple),
      steps: String(krea.composer.steps_max + 1),
    }, "en-US", { backend: krea });
    expect(oversized.errors.dimensions).toBe(
      `${krea.display_name} dimensions cannot exceed ${maxDimension.toLocaleString("en-US")} px.`,
    );
    // Krea 2's published composer range.
    expect(oversized.errors.steps).toBe(
      `Steps must be between ${krea.composer.steps_min} and ${krea.composer.steps_max}.`,
    );
  });

  it("holds each model to its own published canvas", () => {
    const ideogram = backendFor(IDEOGRAM_MODEL);
    const krea = backendFor(KREA2_MODEL);
    const { max_dimension: longest, max_pixels: pixels, max_aspect: aspect } = ideogram.resolution;
    // Ideogram renders past the other models' longest side.
    expect(longest).toBeGreaterThan(krea.resolution.max_dimension);
    const wide = { ...COMPLETE_FORM, prompt: "test", width: String(longest), height: String(pixels / longest) };
    expect(validateGenerationForm({ ...wide, model: IDEOGRAM_MODEL }, "en-US", { backend: ideogram }).errors.dimensions)
      .toBeUndefined();
    expect(validateGenerationForm({ ...wide, model: KREA2_MODEL }, "en-US", { backend: krea }).errors.dimensions)
      .toBe(`${krea.display_name} dimensions cannot exceed ${krea.resolution.max_dimension.toLocaleString("en-US")} px.`);

    const small = ideogram.resolution.min_dimension - ideogram.resolution.multiple;
    expect(validateGenerationForm(
      { ...COMPLETE_FORM, prompt: "test", model: IDEOGRAM_MODEL, width: String(small), height: String(small) },
      "en-US", { backend: ideogram },
    ).errors.dimensions).toBe(
      `${ideogram.display_name} dimensions must be at least ${ideogram.resolution.min_dimension} px.`,
    );
    const narrow = ideogram.resolution.min_dimension;
    const tall = Math.ceil((narrow * aspect! + 1) / ideogram.resolution.multiple) * ideogram.resolution.multiple;
    expect(validateGenerationForm(
      { ...COMPLETE_FORM, prompt: "test", model: IDEOGRAM_MODEL, width: String(narrow), height: String(tall) },
      "en-US", { backend: ideogram },
    ).errors.dimensions).toBe(`${ideogram.display_name} aspect ratio must be at most ${aspect}:1.`);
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
    }, "en-US", WITH_LIMITS);

    expect(result.errors.negativePrompt).toMatch(/negative prompt/i);
    expect(result.errors.cfg).toBe(
      `CFG must be ${COMPOSER_LIMITS.negative_guidance_cfg} when negative guidance is enabled.`,
    );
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
      ...DEFAULT_FORM,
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
        model: KREA2_MODEL,
        decodeVae: "",
        prompt: "A new composition in this visual language",
        steps: "8",
        loras: [],
      },
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
        styleReferenceAvailable: true,
        styleReferenceEnabled: true,
        styleReferences: references,
      },
    );

    expect(result.errors).toEqual({});
    expect(result.payload?.references).toEqual({
      mode: "style",
      images: { style: references.map((reference) => reference.id) },
    });
    expect(result.payload?.params).toMatchObject({
      model: KREA2_MODEL,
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
        model: KREA2_MODEL,
        decodeVae: "",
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
        backend: backendFor(KREA2_MODEL),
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
        model: KREA2_MODEL,
        decodeVae: "",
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
        backend: backendFor(KREA2_MODEL),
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
        model: KREA2_MODEL,
        decodeVae: "",
        prompt: "A candid styled portrait",
        steps: "8",
        loras,
      },
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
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
        model: KREA2_MODEL,
        decodeVae: "",
        prompt: "Styled portrait",
        steps: "9",
        loras: [{ name: "creative.safetensors", strength: 1, triggers: [] }],
      },
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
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
        model: KREA2_MODEL,
        decodeVae: "",
        prompt: "Styled portrait",
        steps: "8",
        loras: [],
      },
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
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
        model: KREA2_MODEL,
        decodeVae: "",
        prompt: "Styled portrait",
        steps: "8",
        cfg: "1",
        loras: [],
      },
      "en-US",
      {
        backend: backendFor(KREA2_MODEL),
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
      visualRelayMode: "turbo",
    }, "en-US", { backend: backendFor(KREA2_MODEL) });

    expect(result.payload).toBeNull();
    expect(result.errors.visualRelayMode).toBe("Choose a Visual Relay mode.");
  });
});

describe("serializeExactJson", () => {
  it("preserves the full uint64 seed as an unquoted JSON integer", () => {
    const serialized = serializeExactJson({
      prompt: "exact seed",
      params: { seed: BigInt(COMPOSER_LIMITS.max_seed) },
    });

    expect(serialized).toBe(
      '{"prompt":"exact seed","params":{"seed":18446744073709551615}}',
    );
  });
});

describe("reference job reuse", () => {
  const identityJob: Job = {
    id: "abc12345",
    state: "failed",
    request: {
      prompt: "Restage this person",
      references: {
        mode: "identity",
        images: {
          subject: ["0123456789abcdef0123456789abcdef"],
          scene: ["fedcba9876543210fedcba9876543210"],
        },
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
    expect(jobResubmission(identityJob)?.references).toEqual(
      identityJob.request.references,
    );
  });

  it.each(["before-upscale", "final"])("preserves DLSS order %s in Retry and Remix", (position) => {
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

  it("reopens an edit-task mode in the edit panel by its declared roles", () => {
    const mode = backendFor(KREA2_MODEL).reference_modes!.find((item) => item.id === "identity")!;
    const remix = generationRemixFromJob({
      ...identityJob,
      effective: { params: {}, output: { subdir: "" }, references: mode } as unknown as Job["effective"],
    });

    // The panel shows the mode's required subject first, then the scene.
    expect(remix?.values).toMatchObject({
      editMode: "identity",
      editSource: "0123456789abcdef0123456789abcdef",
      editReferences: ["fedcba9876543210fedcba9876543210"],
    });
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
      { prompt: { positive: "A quiet street", user: "A quiet street" }, models: { loras } },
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
      { prompt: { positive: "A quiet street", user: "A quiet street" }, models: { loras } },
      "source.jpg",
    );
    expect(remix?.values.loras).toBeUndefined();
  });

  it("restores reproducible settings while keeping submission explicit", () => {
    const remix = generationRemixFromMetadata(
      {
        prompt: {
          positive: "  a quiet observatory at dusk  ", user: "  a quiet observatory at dusk  ",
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
            strength: 0,
            steps: 5,
          },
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
        workflow: "standard",
        modelUpscaleEnabled: false,
        dlss5Enabled: false,
        negativePrompt: "text, watermark",
        width: "1344",
        height: "768",
        // 18 is outside the composer's slider band, so it is clamped rather
        // than dropped or left unrepresentable.
        // Recorded steps stay verbatim; the composer clamps to the model's range.
        steps: "18",
        seed: "18446744073709551615",
        cfg: "1",
        sampler: "er_sde",
        scheduler: "simple",
        model: "moodyKrea2Mix_v50BF16.safetensors",
        negativeGuidanceStrength: "0",
        negativeGuidanceSteps: "5",
        finalCleanup: true,
        finalCleanupStrength: "0.55",
        restorationMode: "off",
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
        ...DEFAULT_FORM,
        ...remix?.values,
      }).errors,
    ).toEqual({});
  });

  it("omits malformed metadata values instead of creating an invalid form", () => {
    const remix = generationRemixFromMetadata(
      {
        prompt: { positive: "safe prompt", user: "safe prompt" },
        models: { diffusion: "../private/model.safetensors" },
        base: {
          width: 1024.5,
          height: 0,
          steps: -1,
          seed: "not-a-seed",
          cfg: 0,
          sampler: "../escape",
          scheduler: 7,
          negative_guidance: { strength: "strong", steps: 0 },
        },
      },
      "unsupported.jpg",
    );

    expect(remix?.values).toEqual({
      prompt: "safe prompt",
      workflow: "standard",
      modelUpscaleEnabled: false,
      dlss5Enabled: false,
      finalCleanup: false,
      restorationMode: "off",
      tonalBalance: false,
      promptStyle: "off",
      promptPrefix: "",
      visualRelayMode: "off",
    });
  });

  it("restores out-of-range metadata for the selected model's validation to report", () => {
    const krea = backendFor(KREA2_MODEL);
    const steps = krea.composer.steps_max + 1;
    const remix = generationRemixFromMetadata(
      {
        prompt: { positive: "safe prompt", user: "safe prompt" },
        base: { width: 1025, height: 1024, steps },
      },
      "other-model.jpg",
    );
    expect(remix?.values).toMatchObject({ width: "1025", height: "1024", steps: String(steps) });

    const result = validateGenerationForm(
      { ...COMPLETE_FORM, ...remix!.values, model: KREA2_MODEL }, "en-US", { backend: krea },
    );
    expect(result.errors.dimensions).toBe(`${krea.display_name} dimensions must be multiples of ${krea.resolution.multiple}.`);
    expect(result.errors.steps).toBe(`Steps must be between ${krea.composer.steps_min} and ${krea.composer.steps_max}.`);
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
        prompt: { positive: "A new composition", user: "A new composition" },
        base: {
          references: {
            mode: "style",
            task: "style_reference",
            label: "Style Reference",
            images: Object.fromEntries(
              ids.map((id, index) => [`style-${index + 1}`, { id, sha256: `${id}-sha` }]),
            ),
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
        cfg: 1, sampler: "euler", scheduler: "simple",
        final_cleanup: false, final_cleanup_strength: 0.4,
        restoration_mode: "off", restoration_strength: 1,
        tonal_balance: false,
        visual_relay_mode: "off",
        loras: [],
      },
      enhancement: EXPECTED_ENHANCEMENT,
      output: {
        subdir: "",
        format: "jpg",
        width: 2048,
        height: 2048,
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
        width: 2048,
        height: 2048,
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
        references: {
          mode: "structure",
          images: { structure: [id] },
          variant: "fidelity",
          strength: 0.7,
        },
      },
      effective: {
        params: {},
        output: { subdir: "" },
        references: backendFor(KREA2_MODEL).reference_modes!.find((item) => item.id === "structure")!,
      } as unknown as Job["effective"],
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
      structureControlMode: "fidelity",
      structureControlStrength: "0.7",
    });
    expect(remix?.structureControl?.reference).toEqual({
      id,
      url: `/v1/identity-references/${id}`,
      thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
    });
    expect(jobResubmission(job)?.references).toEqual(
      job.request.references,
    );
  });

  it("restores and retries Style Reference IDs in order", () => {
    const ids = ["a".repeat(32), "b".repeat(32)];
    const job: Job = {
      id: "style-reference",
      state: "failed",
      request: {
        prompt: "A new composition",
        references: { mode: "style", images: { style: ids } },
      },
      effective: {
        params: {},
        output: { subdir: "" },
        references: backendFor(KREA2_MODEL).reference_modes!.find((item) => item.id === "style")!,
      } as unknown as Job["effective"],
      attempts: 1,
      created_at: "2026-01-01T00:00:00Z",
      started_at: null,
      finished_at: null,
      result: null,
      error: "worker restarted",
      url: "/v1/jobs/style-reference",
    };

    expect(jobResubmission(job)?.references).toEqual({
      mode: "style", images: { style: ids },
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
      ...DEFAULT_FORM,
      width: "2048",
      height: "2048",
      model: "base.safetensors",
      decodeVae: "",
      steps: "8",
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
        acceleration_mode: "standard",
        width: 2048,
        height: 2048,
        steps: 8,
        model: "base.safetensors",
        vae_degrid: true,
        negative_prompt: "",
        negative_guidance_strength: 0,
        negative_guidance_steps: 5,
        prompt_adherence_strength: 0.4,
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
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

  it("submits vae_degrid only for models whose VAE declares it", () => {
    const kreaResult = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "A quiet studio portrait",
      vaeDegrid: false,
    });
    expect(kreaResult.errors).toEqual({});
    expect(kreaResult.payload?.params?.vae_degrid).toBe(false);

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
    }, "en-US", { backend: backendFor(MOSS_MODEL) });
    expect(mossResult.errors).toEqual({});
    // The FLUX.2 VAE leaves no lattice, so MOSS does not declare the toggle.
    expect(mossResult.payload?.params?.vae_degrid).toBeUndefined();
  });

  it("ignores positive prompt length because recipes do not store prompts", () => {
    const result = validateGenerationSettings({
      ...COMPLETE_FORM,
      prompt: "x".repeat(MAX_PROMPT_LENGTH + 1),
    }, "en-US", undefined, COMPOSER_LIMITS);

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
      tiledRedrawModel: "z_image/z-image-turbo__bf16.safetensors",
      tiledRedrawSteps: "9",
      tiledRedrawDenoise: "0.35",
    });

    expect(result.errors).toEqual({});
    expect(result.payload?.enhancement?.tiled_redraw.model).toBe(
      "z_image/z-image-turbo__bf16.safetensors",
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
      decodeVae: backendFor(MOSS_MODEL).decode_vaes[0],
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
    }, "en-US", backendFor(MOSS_MODEL));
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
    }, "en-US", backendFor(MOSS_DMD_MODEL));
    expect(dmd.errors.loras).toContain("(8-step DMD) does not support");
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

  it("sends a prompt style the service no longer offers as off, as the menu shows it", () => {
    const styles = [{
      id: "genre-period-epic", label: "Period Epic", group: "Eastern & Epic",
      description: "", prefix: "", suffix: "", negative_append: "",
    }];
    const stale = { ...COMPLETE_FORM, prompt: "a harbour", promptStyle: "period-cinema" };
    expect(validateGenerationForm(stale, "en-US", { promptStyles: styles }).payload?.params?.prompt_style)
      .toBe("off");
    expect(validateGenerationSettings(stale, "en-US", undefined, undefined, undefined, styles).settings?.params?.prompt_style)
      .toBe("off");
    const offered = { ...stale, promptStyle: "genre-period-epic" };
    expect(validateGenerationForm(offered, "en-US", { promptStyles: styles }).payload?.params?.prompt_style)
      .toBe("genre-period-epic");
    // Before the options load the value is sent as it is; the service decides.
    expect(validateGenerationForm(stale, "en-US").payload?.params?.prompt_style).toBe("period-cinema");
  });

  it("validates prompt_adherence_strength on Krea 2, forces 0 on disabled modes, and omits on other backends", () => {
    const krea = backendFor(KREA2_MODEL);
    const moss = backendFor(MOSS_MODEL);
    const kreaBase = { ...COMPLETE_FORM, decodeVae: "", prompt: "Sunlit portrait" };

    const valid = validateGenerationForm(
      { ...kreaBase, promptAdherenceStrength: "0.4" },
      "en-US",
      { backend: krea, limits: COMPOSER_LIMITS },
    );
    expect(valid.errors).toEqual({});
    expect(valid.payload?.params?.prompt_adherence_strength).toBe(0.4);

    const outOfBounds = validateGenerationForm(
      { ...kreaBase, promptAdherenceStrength: "2.5" },
      "en-US",
      { backend: krea, limits: COMPOSER_LIMITS },
    );
    expect(outOfBounds.errors.promptAdherenceStrength).toBe("Prompt adherence must be between 0 and 2.");

    const fastWorkflow = validateGenerationForm(
      {
        ...kreaBase,
        workflow: "fast",
        steps: "4",
        sampler: "euler",
        scheduler: "simple",
        promptAdherenceStrength: "0.4",
      },
      "en-US",
      { backend: krea, limits: COMPOSER_LIMITS },
    );
    expect(fastWorkflow.errors).toEqual({});
    expect(fastWorkflow.payload?.params?.prompt_adherence_strength).toBe(0);

    const onMoss = validateGenerationForm(
      {
        ...kreaBase,
        model: MOSS_MODEL,
        steps: String(moss.default_steps),
        cfg: String(moss.default_cfg),
        sampler: moss.default_sampler,
        scheduler: moss.default_scheduler,
        width: "1440",
        height: "1440",
        loras: [],
        promptAdherenceStrength: "0.4",
      },
      "en-US",
      { backend: moss, limits: COMPOSER_LIMITS },
    );
    expect(onMoss.errors).toEqual({});
    expect(onMoss.payload?.params?.prompt_adherence_strength).toBeUndefined();
  });

  it("allows negative guidance with a blank negative prompt when a prompt style provides negative_append", () => {
    const krea = backendFor(KREA2_MODEL);
    const styles = [{
      id: "director-wong-kar-wai",
      label: "Wong Kar-wai",
      group: "Auteur Directors",
      description: "",
      prefix: "shot on 35mm",
      suffix: "neon haze",
      negative_append: "illustration, anime, 3D render",
    }];

    const withStyle = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        decodeVae: "",
        prompt: "Rainy midnight diner",
        negativePrompt: "",
        promptStyle: "director-wong-kar-wai",
        negativeGuidanceStrength: "0.15",
        negativeGuidanceSteps: "5",
      },
      "en-US",
      { backend: krea, limits: COMPOSER_LIMITS, promptStyles: styles },
    );
    expect(withStyle.errors).toEqual({});
    expect(withStyle.payload?.params?.negative_guidance_strength).toBe(0.15);

    const withoutStyle = validateGenerationForm(
      {
        ...COMPLETE_FORM,
        decodeVae: "",
        prompt: "Rainy midnight diner",
        negativePrompt: "",
        promptStyle: "off",
        negativeGuidanceStrength: "0.15",
        negativeGuidanceSteps: "5",
      },
      "en-US",
      { backend: krea, limits: COMPOSER_LIMITS, promptStyles: styles },
    );
    expect(withoutStyle.errors.negativePrompt).toBe(
      "Add a negative prompt when negative guidance is enabled.",
    );
  });
});

describe("defaultRedrawFields", () => {
  const refine = {
    steps: 4, denoise: 0.3, sampler: "euler", scheduler: "simple", upscale_by: 1.5,
    large_canvas_upscale_by: 1, large_canvas_threshold: 1536, color_match: true, cfg: 1,
  };
  const native = { capabilities: ["finish.tiled-redraw"], refine_defaults: refine } as unknown as ModelBackend;
  const refiner = { capabilities: ["finish.tiled-redraw"], refine_defaults: { ...refine, steps: 6 } } as unknown as ModelBackend;
  const external = { capabilities: [], refine_defaults: null } as unknown as ModelBackend;
  const options = {
    enhancement: { refinement_models: ["refiner.safetensors"] },
    model_backends: { "refiner.safetensors": refiner },
  } as unknown as ComposerOptions;

  it("uses the model's own refine settings when it redraws itself", () => {
    const fields = defaultRedrawFields(native, options, "1024", "1024");
    expect(fields.tiledRedrawModel).toBeUndefined();
    expect(fields.tiledRedrawSteps).toBe("4");
  });

  it("picks the first refinement model, with its settings, otherwise", () => {
    const fields = defaultRedrawFields(external, options, "1024", "1024");
    expect(fields.tiledRedrawModel).toBe("refiner.safetensors");
    expect(fields.tiledRedrawSteps).toBe("6");
    expect(defaultRedrawFields(external, { ...options, enhancement: { refinement_models: [] } } as unknown as ComposerOptions, "1024", "1024")).toEqual({});
  });
});
