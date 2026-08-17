import { describe, expect, it } from "vitest";

import { serializeJobSubmission } from "../src/lib/api";
import {
  INITIAL_GENERATION_FORM,
  MAX_UINT64,
  validateGenerationForm,
} from "../src/lib/generation";

describe("validateGenerationForm", () => {
  it("omits blank optional overrides so service defaults are inherited", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "  soft editorial portrait  ",
      seed: "",
    });

    expect(result.errors).toEqual({});
    expect(result.payload).toEqual({
      prompt: "soft editorial portrait",
      params: { anatomy_review: false },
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
      steps: "18",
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
    });

    expect(result.errors).toEqual({});
    expect(result.payload).toEqual({
      prompt: "A quiet mountain observatory at dusk",
      params: {
        width: 1344,
        height: 768,
        steps: 18,
        seed: MAX_UINT64,
        model: "moodyKrea2Mix_v50BF16.safetensors",
        negative_prompt: "text, watermark",
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        negative_guidance_strength: 0.35,
        negative_guidance_steps: 5,
        anatomy_review: true,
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
    expect(oversized.errors.steps).toMatch(/between 1 and 100/i);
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
      params: { negative_guidance_strength: 0.4, anatomy_review: false },
    });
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
