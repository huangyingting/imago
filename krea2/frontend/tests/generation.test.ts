import { describe, expect, it } from "vitest";

import { serializeJobSubmission } from "../src/lib/api";
import type { Job } from "../src/types/api";
import {
  generationRemixFromJob,
  generationRemixFromMetadata,
  INITIAL_GENERATION_FORM,
  MAX_LORA_STRENGTH,
  MAX_UINT64,
  validateGenerationForm,
  validateGenerationSettings,
} from "../src/lib/generation";

const COMPLETE_FORM = {
  ...INITIAL_GENERATION_FORM,
  width: "2048",
  height: "2048",
  seed: "random",
  model: "base.safetensors",
  cfg: "1",
  sampler: "er_sde" as const,
  scheduler: "simple" as const,
  negativeGuidanceStrength: "0",
  negativeGuidanceSteps: "5",
};

describe("validateGenerationForm", () => {
  it.each([-MAX_LORA_STRENGTH, -0.65, 0, MAX_LORA_STRENGTH])(
    "accepts a signed LoRA strength of %s",
    (strength) => {
      const loras = [{ name: "grain.safetensors", strength }];
      const result = validateGenerationForm({
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        loras,
      });
      expect(result.errors).toEqual({});
      expect(result.payload?.params?.loras).toEqual(loras);
    },
  );

  it.each([-4.01, 4.01, NaN, Infinity, -Infinity])(
    "rejects an invalid LoRA strength of %s",
    (strength) => {
      const result = validateGenerationForm({
        ...COMPLETE_FORM,
        prompt: "A quiet street",
        loras: [{ name: "grain.safetensors", strength }],
      });
      expect(result.errors.loras).toContain("between -4 and 4");
      expect(result.payload).toBeNull();
    },
  );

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

  it("always sends the anatomy review switch so it can turn a default off", () => {
    const off = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
      anatomyReview: false,
    });
    const on = validateGenerationForm({
      ...COMPLETE_FORM,
      prompt: "test",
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
  it.each([
    { loras: [] },
    { loras: [{ name: "grain.safetensors", strength: -0.75 }] },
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
    [{ name: "grain.safetensors", strength: -4.01 }],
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
      anatomyReview: false,
    });
  });

  it("does not offer remixing when no usable positive prompt exists", () => {
    expect(
      generationRemixFromMetadata({ prompt: { negative: "blur" } }, "x.jpg"),
    ).toBeNull();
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
    { loras: [{ name: "grain.safetensors", strength: -0.75 }] },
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
        loras: [],
      },
      output: { subdir: "" },
    };
    expect(generationRemixFromJob({ ...job, effective })?.values).toMatchObject({
      negativePrompt: "Effective negative text",
      negativeGuidanceStrength: "0.2",
      negativeGuidanceSteps: "5",
      cfg: "1",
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
});
