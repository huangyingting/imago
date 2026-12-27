import { describe, expect, it } from "vitest";

import {
  INITIAL_GENERATION_FORM,
  validateGenerationForm,
} from "../../src/lib/generation";
import { STORAGE_KEYS } from "../../src/lib/storageKeys";
import { DEFAULT_FORM } from "../backendFixtures";

describe("persistence contracts", () => {
  it("keeps the Studio draft key and stored envelope", () => {
    expect(STORAGE_KEYS.studioDraft).toBe("imago-studio-draft-v16");
    expect(Object.keys(INITIAL_GENERATION_FORM)).toHaveLength(76);
    expect(INITIAL_GENERATION_FORM.promptAdherenceStrength).toBe("0");
    expect(INITIAL_GENERATION_FORM.magicPrompt).toBe(false);
    expect(INITIAL_GENERATION_FORM.snapback).toBe(false);
    expect(INITIAL_GENERATION_FORM.accelerationMode).toBe("standard");
    expect(INITIAL_GENERATION_FORM.promptStyle).toBe("off");
    expect(INITIAL_GENERATION_FORM.workflow).toBe("standard");
    expect(INITIAL_GENERATION_FORM.modelUpscaleEnabled).toBe(false);
    expect(INITIAL_GENERATION_FORM.dlss5Enabled).toBe(false);
    expect(INITIAL_GENERATION_FORM.restorationMode).toBe("off");
    // Values the service's defaults supply stay empty until they load.
    expect(INITIAL_GENERATION_FORM.seedvr2Enabled).toBe(false);
    expect(INITIAL_GENERATION_FORM.vaeDegrid).toBe(false);
    expect(INITIAL_GENERATION_FORM.dlss5Position).toBe("");
    expect(INITIAL_GENERATION_FORM.restorationStrength).toBe("");
    expect(INITIAL_GENERATION_FORM.outputFormat).toBe("");
    expect(INITIAL_GENERATION_FORM).not.toHaveProperty("version");
    const draft = {
      recipeId: "portrait",
      values: { prompt: "A portrait", cfg: "1" },
    };

    expect(JSON.parse(JSON.stringify(draft))).toEqual(draft);
    expect(Object.keys(draft).sort()).toEqual([
      "recipeId",
      "values",
    ]);
  });

  it("keeps the existing job request JSON envelope and field names", () => {
    const result = validateGenerationForm({
      ...DEFAULT_FORM,
      prompt: "A portrait",
      width: "2048",
      height: "2048",
      model: "base.safetensors",
      steps: "8",
      cfg: "1",
      sampler: "er_sde",
      scheduler: "simple",
      negativeGuidanceStrength: "0",
      negativeGuidanceSteps: "5",
    });

    expect(result.errors).toEqual({});
    expect(Object.keys(result.payload!).sort()).toEqual([
      "enhancement",
      "output",
      "params",
      "prompt",
    ]);
    expect(result.payload).not.toHaveProperty("version");
    expect(result.payload?.params).toHaveProperty("negative_prompt");
    expect(result.payload?.params).toHaveProperty("visual_relay_mode");
    expect(result.payload?.enhancement).toHaveProperty("tiled_redraw");
    expect(result.payload?.output).toEqual({ subdir: "", format: "jpg" });
  });
});
