import { describe, expect, it } from "vitest";

import {
  initialStudioFormState,
  studioFormReducer,
} from "../../src/features/studio/state/studioFormReducer";
import {
  INITIAL_GENERATION_FORM,
  type GenerationFormValues,
} from "../../src/lib/generation";
import { KREA2_MODEL, MOSS_MODEL, QWEN_MODEL, backendFor } from "../backendFixtures";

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
      modelBackends: {},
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
      values: { cfg: "1.2" },
    });

    expect(state.values.cfg).toBe("1.2");
    expect(state.overrides).toEqual({
      cfg: "1.2",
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

describe("hydration applies the service's per-model presets", () => {
  it("starts a remixed model from its published presets and range", () => {
    const krea = backendFor(KREA2_MODEL);
    const qwen = backendFor(QWEN_MODEL);
    const moss = backendFor(MOSS_MODEL);
    const defaults = { ...INITIAL_GENERATION_FORM, model: KREA2_MODEL, steps: "8", cfg: "1" };
    const modelBackends = { [KREA2_MODEL]: krea, [QWEN_MODEL]: qwen, [MOSS_MODEL]: moss };

    // A remix that only names Qwen gets Qwen's published sampling presets.
    const qwenState = studioFormReducer(
      initialStudioFormState({ model: QWEN_MODEL }),
      { type: "hydrate-defaults", values: defaults, modelBackends, visualRelayPresets: { source: [], target: [] } },
    );
    expect(qwenState.values).toMatchObject({
      model: QWEN_MODEL,
      steps: String(qwen.default_steps),
      cfg: String(qwen.default_cfg),
      sampler: qwen.default_sampler,
      scheduler: qwen.default_scheduler,
    });

    // Recorded steps are clamped to the model's range; incompatible decoders drop.
    const kreaState = studioFormReducer(
      initialStudioFormState({ model: KREA2_MODEL, steps: "50", decodeVae: backendFor(MOSS_MODEL).decode_vaes[0] }),
      { type: "hydrate-defaults", values: defaults, modelBackends, visualRelayPresets: { source: [], target: [] } },
    );
    expect(kreaState.values.steps).toBe("12");
    expect(kreaState.values.decodeVae).toBe("");

    // Explicit remixed values win over presets.
    const mossState = studioFormReducer(
      initialStudioFormState({ model: MOSS_MODEL, steps: "50", sampler: "euler" }),
      { type: "hydrate-defaults", values: defaults, modelBackends, visualRelayPresets: { source: [], target: [] } },
    );
    expect(mossState.values).toMatchObject({ steps: "50", sampler: "euler", scheduler: moss.default_scheduler });

    // Recorded sampling names the model does not declare fall back to its defaults.
    const staleState = studioFormReducer(
      initialStudioFormState({ model: QWEN_MODEL, sampler: "removed_sampler", scheduler: "removed_scheduler" }),
      { type: "hydrate-defaults", values: defaults, modelBackends, visualRelayPresets: { source: [], target: [] } },
    );
    expect(staleState.values).toMatchObject({ sampler: qwen.default_sampler, scheduler: qwen.default_scheduler });
  });
});
