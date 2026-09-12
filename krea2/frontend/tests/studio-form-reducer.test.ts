import { describe, expect, it } from "vitest";

import {
  initialStudioFormState,
  studioFormReducer,
} from "../src/features/studio/state/studioFormReducer";
import {
  INITIAL_GENERATION_FORM,
  type GenerationFormValues,
} from "../src/lib/generation";

describe("studioFormReducer", () => {
  it("hydrates defaults without losing rapid draft edits", () => {
    const initial = initialStudioFormState({
      prompt: "latest edit",
      negativePrompt: "",
    });
    const defaults: GenerationFormValues = {
      ...INITIAL_GENERATION_FORM,
      prompt: "service prompt",
      model: "base.safetensors",
      visualRelaySourcePrefix: "known source",
    };

    const state = studioFormReducer(initial, {
      type: "hydrate-defaults",
      values: defaults,
      visualRelayPresets: {
        source: [{
          id: "known",
          label: "Known",
          description: "",
          prefix: "known source",
        }],
        target: [],
      },
    });

    expect(state.values.prompt).toBe("latest edit");
    expect(state.values.model).toBe("base.safetensors");
    expect(state.overrides).toEqual({
      prompt: "latest edit",
      negativePrompt: "",
    });
  });

  it("patches fields and overrides atomically", () => {
    const state = studioFormReducer(initialStudioFormState(), {
      type: "patch-fields",
      values: { cfg: "1.2", anatomyReview: true },
    });

    expect(state.values.cfg).toBe("1.2");
    expect(state.overrides).toEqual({
      cfg: "1.2",
      anatomyReview: true,
    });
  });

  it("applies recipes, updates LoRAs, and synchronizes complete overrides", () => {
    const recipe = {
      ...INITIAL_GENERATION_FORM,
      model: "portrait.safetensors",
    };
    const applied = studioFormReducer(initialStudioFormState(), {
      type: "apply-recipe",
      values: recipe,
    });
    const updated = studioFormReducer(applied, {
      type: "update-loras",
      update: () => [{
        name: "styles/editorial.safetensors",
        strength: 0.7,
        triggers: [],
      }],
    });
    const synced = studioFormReducer(updated, { type: "sync-overrides" });

    expect(updated.values.loras).toEqual(updated.overrides.loras);
    expect(synced.overrides).toEqual(synced.values);
  });
});
