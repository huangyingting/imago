import { describe, expect, it } from "vitest";

import {
  INITIAL_GENERATION_FORM,
  DLSS5_BRIGHT_NATURAL_FORM,
  restoreLegacyDlss5Draft,
  validateGenerationForm,
} from "../src/lib/generation";
import { STUDIO_DRAFT_KEY } from "../src/hooks/useStudioDraft";

describe("persistence contracts", () => {
  it("keeps the Studio draft key and legacy stored envelope", () => {
    expect(STUDIO_DRAFT_KEY).toBe("imago-studio-draft-v7");
    expect(Object.keys(INITIAL_GENERATION_FORM)).toHaveLength(77);
    expect(INITIAL_GENERATION_FORM.vaeDegrid).toBe(true);
    expect(INITIAL_GENERATION_FORM.seedvr2Degrid).toBe(true);
    expect(INITIAL_GENERATION_FORM.accelerationMode).toBe("standard");
    expect(INITIAL_GENERATION_FORM.promptStyle).toBe("off");
    expect(INITIAL_GENERATION_FORM.mossWorkflow).toBe("standard");
    expect(INITIAL_GENERATION_FORM.modelUpscaleEnabled).toBe(false);
    expect(INITIAL_GENERATION_FORM.dlss5Enabled).toBe(false);
    expect(INITIAL_GENERATION_FORM.dlss5Position).toBe("final");
    expect(INITIAL_GENERATION_FORM.restorationMode).toBe("off");
    expect(INITIAL_GENERATION_FORM.restorationStrength).toBe("1");
    expect(INITIAL_GENERATION_FORM).not.toHaveProperty("version");
    const draft = {
      recipeId: "portrait",
      values: { prompt: "A portrait", cfg: "1" },
      identityEnabled: false,
      identity: { subject: null, scene: null },
    };

    expect(JSON.parse(JSON.stringify(draft))).toEqual(draft);
    expect(Object.keys(draft).sort()).toEqual([
      "identity",
      "identityEnabled",
      "recipeId",
      "values",
    ]);
  });

  it("preserves old DLSS draft controls without migrating new bright-natural drafts", () => {
    expect(restoreLegacyDlss5Draft({
      dlss5Enabled: true, dlss5Intensity: "0.8",
    })).toEqual({
      ...DLSS5_BRIGHT_NATURAL_FORM,
      dlss5Enabled: true, dlss5Intensity: "0.8",
      dlss5Position: "final",
      dlss5Tone: "1", dlss5Seed: "generation",
    });
    expect(restoreLegacyDlss5Draft({
      dlss5Enabled: true, ...DLSS5_BRIGHT_NATURAL_FORM,
    })).toEqual({ dlss5Enabled: true, dlss5Position: "final", ...DLSS5_BRIGHT_NATURAL_FORM });
    expect(restoreLegacyDlss5Draft({
      dlss5Enabled: true, dlss5Position: "before-upscale", ...DLSS5_BRIGHT_NATURAL_FORM,
    })).toEqual({
      dlss5Enabled: true, dlss5Position: "before-upscale", ...DLSS5_BRIGHT_NATURAL_FORM,
    });
    expect(restoreLegacyDlss5Draft({ prompt: "portrait" })).toEqual({ prompt: "portrait" });
  });

  it("keeps the existing job request JSON envelope and field names", () => {
    const result = validateGenerationForm({
      ...INITIAL_GENERATION_FORM,
      prompt: "A portrait",
      width: "2048",
      height: "2048",
      model: "base.safetensors",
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
