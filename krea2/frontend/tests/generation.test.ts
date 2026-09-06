import { describe, expect, it } from "vitest";

import { serializeJobSubmission } from "../src/lib/api";
import {
  generationRemixFromMetadata,
  INITIAL_GENERATION_FORM,
  MAX_UINT64,
  validateGenerationForm,
  validateGenerationSettings,
} from "../src/lib/generation";

describe("validateGenerationForm", () => {
  it("omits blank optional overrides so service defaults are inherited", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "  soft editorial portrait  ",
      seed: "",
    });

    expect(result.errors).toEqual({});
    // The step slider always holds a value, so steps are always explicit.
    expect(result.payload).toEqual({
      prompt: "soft editorial portrait",
      params: { anatomy_review: false, steps: 8 },
    });

  });

  it("always sends the anatomy review switch so it can turn a default off", () => {
    const off = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "test",
      seed: "",
      anatomyReview: false,
    });
    const on = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "test",
      seed: "",
      anatomyReview: true,
    });

    expect(off.payload?.params?.anatomy_review).toBe(false);
    expect(on.payload?.params?.anatomy_review).toBe(true);
  });

  it("builds the complete supported job payload", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "A quiet mountain observatory at dusk",
      width: "1344",
      height: "768",
      steps: "12",
      seed: "18446744073709551615",
      model: "moodyKrea2Mix_v50BF16.safetensors",
      negativePrompt: "text, watermark",
      cfg: "1",
      sampler: "er_sde",
      scheduler: "simple",
      negativeGuidanceStrength: "0.35",
      negativeGuidanceSteps: "5",
      anatomyReview: true,
      outputSubdir: "editorial/dusk",
      loras: [{ name: "grain.safetensors", strength: 0.65 }],
    });

    expect(result.errors).toEqual({});
    expect(result.payload).toEqual({
      prompt: "A quiet mountain observatory at dusk",
      params: {
        width: 1344,
        height: 768,
        steps: 12,
        seed: MAX_UINT64,
        model: "moodyKrea2Mix_v50BF16.safetensors",
        negative_prompt: "text, watermark",
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        negative_guidance_strength: 0.35,
        negative_guidance_steps: 5,
        anatomy_review: true,
        loras: [{ name: "grain.safetensors", strength: 0.65 }],
      },
      output: { subdir: "editorial/dusk" },
    });
  });

  it("rejects unpaired, unaligned, oversized dimensions and invalid steps", () => {
    const unpaired = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "test",
      width: "1024",
      height: "",
    });
    expect(unpaired.errors.dimensions).toMatch(/together/i);

    const unaligned = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "test",
      width: "1025",
      height: "1024",
    });
    expect(unaligned.errors.dimensions).toMatch(/multiples of 8/i);

    const oversized = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "test",
      width: "4096",
      height: "4104",
      steps: "101",
    });
    expect(oversized.errors.dimensions).toMatch(/cannot exceed 4,096 px/i);
    expect(oversized.errors.steps).toMatch(/between 6 and 12/i);
  });

  it("validates negative guidance and safe relative output paths", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "test",
      cfg: "2",
      negativeGuidanceStrength: "0.4",
      outputSubdir: "../private",
    });

    expect(result.errors.negativePrompt).toBeUndefined();
    expect(result.errors.cfg).toMatch(/must be 1/i);
    expect(result.errors.outputSubdir).toMatch(/cannot contain/i);
  });

  it("allows negative guidance to use the inherited negative prompt", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "test",
      seed: "",
      negativeGuidanceStrength: "0.4",
    });

    expect(result.errors).toEqual({});
    expect(result.payload).toEqual({
      prompt: "test",
      params: {
        negative_guidance_strength: 0.4,
        anatomy_review: false,
        steps: 8,
      },
    });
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

describe("generationRemixFromMetadata", () => {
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
        },
      },
      "editorial/result.jpg",
    );

    expect(remix).toEqual({
      source: "editorial/result.jpg",
      values: {
        prompt: "a quiet observatory at dusk",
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
        negativeGuidanceStrength: "0.35",
        negativeGuidanceSteps: "5",
        anatomyReview: false,
      },
    });
    expect(
      validateGenerationForm({
        ...INITIAL_GENERATION_FORM,
        ...remix?.values,
      }).errors,
    ).toEqual({});
  });

  it("omits incompatible legacy values instead of creating an invalid form", () => {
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
      "legacy.jpg",
    );

    expect(remix?.values).toEqual({
      prompt: "safe prompt",
      anatomyReview: false,
    });
  });

  it("does not offer remixing when no usable positive prompt exists", () => {
    expect(
      generationRemixFromMetadata({ prompt: { negative: "blur" } }, "x.jpg"),
    ).toBeNull();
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
        width: 2048,
        height: 2048,
        steps: 8,
        model: "base.safetensors",
        negative_prompt: "",
        negative_guidance_strength: 0,
        negative_guidance_steps: 5,
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        anatomy_review: false,
        loras: [],
      },
      output: { subdir: "" },
    });
  });

  it("requires concrete inherited fields before settings can be persisted", () => {
    const result = validateGenerationSettings(INITIAL_GENERATION_FORM);

    expect(result.settings).toBeNull();
    expect(result.errors).toMatchObject({
      dimensions: expect.any(String),
      model: expect.any(String),
      sampler: expect.any(String),
      scheduler: expect.any(String),
    });
  });
});
