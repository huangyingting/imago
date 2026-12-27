import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { api } from "../../src/lib/api";
import { useStudioDraft } from "../../src/features/studio/hooks/useStudioDraft";
import { STORAGE_KEYS } from "../../src/lib/storageKeys";
import { INITIAL_GENERATION_FORM, type PendingGenerationRemix } from "../../src/lib/generation";
import type { ComposerOptions, GenerationDefaults, Recipe } from "../../src/types/api";
import { formFromDefaults, formFromRecipe } from "../../src/features/studio/domain/hydration";
import { CreateView } from "../../src/views/CreateView";
import {
  COMPOSER_LIMITS,
  DEFAULT_ENHANCEMENT,
  DEFAULT_FINISHING_PARAMS,
  DEFAULT_TOGGLES,
  KREA2_MODEL,
  MOSS_MODEL,
  backendFor,
  composerOptions,
  withPublishedWorkflows,
} from "../backendFixtures";
import { render } from "../harness";

const OPTIONS: ComposerOptions = composerOptions({
  limits: COMPOSER_LIMITS,
  sizes: [
    {
      ratio: "1:1",
      label: "Square",
      width: 2048,
      height: 2048,
      orientation: "square",
    },
    {
      ratio: "2:3",
      label: "Portrait Photo",
      width: 1376,
      height: 2048,
      orientation: "portrait",
    },
    {
      ratio: "16:9",
      label: "Widescreen",
      width: 2048,
      height: 1152,
      orientation: "landscape",
    },
  ],
  models: ["krea2-flux.safetensors", "turbo.safetensors"],
  // The service describes every model it lists, with that model's presets.
  model_backends: {
    "krea2-flux": backendFor(KREA2_MODEL),
    "krea2-flux.safetensors": backendFor(KREA2_MODEL),
    "turbo.safetensors": backendFor(KREA2_MODEL),
    "custom_checkpoint.safetensors": backendFor(MOSS_MODEL),
    "pornmasterMoss_v1.safetensors": backendFor(MOSS_MODEL),
  },
  lora_collections: [],
  visual_relay_modes: [
    {
      id: "off",
      label: "Off",
      description: "Generate the requested image directly.",
    },
    {
      id: "fast",
      label: "Fast",
      description: "Faster, using grounded reference + Depth.",
    },
    {
      id: "fidelity",
      label: "Fidelity",
      description: "Slower, adding Identity + 1024 clean-latent.",
    },
  ],
});

const DEFAULTS: GenerationDefaults = {
  default_recipe_id: "default",
  original_recipe_id: "default",
  prompt: "",
  toggles: DEFAULT_TOGGLES,
  params: {
    seed: 12_345,
    ...DEFAULT_FINISHING_PARAMS,
    width: 2048,
    height: 2048,
    steps: 28,
    model: "krea2-flux",
    negative_prompt: "blurry",
    negative_guidance_strength: 0,
    negative_guidance_steps: 5,
    cfg: 1,
    sampler: "euler",
    scheduler: "simple",
    tonal_balance: false,
    visual_relay_mode: "fast",
    loras: [{ name: "grain.safetensors", strength: 0.5, triggers: [] }],
  },
  output: {
    subdir: "",
    format: "jpg",
    root: "/data/imago/jobs",
  },
  enhancement: DEFAULT_ENHANCEMENT,
  options: OPTIONS,
};

it("hydrates separate MOSS two-pass defaults and recipes without clamping custom checkpoints to Krea steps", () => {
  const params = {
    ...DEFAULTS.params, model: "pornmasterMoss_v1.safetensors",
    workflow: "two-pass" as const, steps: 25, cfg: 3,
    sampler: "er_sde" as const, scheduler: "beta" as const,
  };
  expect(formFromDefaults(INITIAL_GENERATION_FORM, { ...DEFAULTS, params })).toMatchObject({
    workflow: "two-pass", steps: "25", decodeVae: "",
  });
  const recipe: Recipe = {
    id: "two-pass", name: "Two-pass", description: "", params, enhancement: DEFAULT_ENHANCEMENT,
    output: { subdir: "" }, created_at: "", updated_at: "",
  };
  expect(formFromRecipe(INITIAL_GENERATION_FORM, recipe)).toMatchObject({
    workflow: "two-pass", steps: "25", decodeVae: "",
  });
});

it("restores any relay mode a model publishes and turns a missing one off", () => {
  const params = { ...DEFAULTS.params, visual_relay_mode: "balanced" };
  expect(formFromDefaults(INITIAL_GENERATION_FORM, { ...DEFAULTS, params }))
    .toMatchObject({ visualRelayMode: "balanced" });
  const recipe: Recipe = {
    id: "no-relay", name: "No relay", description: "",
    params: { ...DEFAULTS.params, visual_relay_mode: "" },
    enhancement: DEFAULT_ENHANCEMENT,
    output: { subdir: "" }, created_at: "", updated_at: "",
  };
  expect(formFromRecipe(INITIAL_GENERATION_FORM, recipe))
    .toMatchObject({ visualRelayMode: "off" });
});

function view(
  remix: PendingGenerationRemix | null = null,
  onRemixHandled: (token: number) => void = () => {},
) {
  return (
    <CreateView
      status={null}
      remix={remix}
      onRemixHandled={onRemixHandled}
      onAccepted={() => {}}
      onNotify={() => {}}
    />
  );
}

function field<T extends HTMLElement>(container: HTMLElement, id: string) {
  const node = container.querySelector<T>(`#${id}`);
  if (!node) {
    throw new Error(`missing control ${id}`);
  }
  return node;
}

async function mount(
  resolve: () => Promise<GenerationDefaults>,
  remix: PendingGenerationRemix | null = null,
  onRemixHandled: (token: number) => void = () => {},
) {
  vi.spyOn(api, "defaults").mockImplementation(async () => withPublishedWorkflows(await resolve()));
  const harness = render(view(remix, onRemixHandled));
  await harness.act(async () => {
    await Promise.resolve();
  });
  return harness;
}

async function openSection(
  harness: ReturnType<typeof render>,
  id: string,
) {
  const toggle = harness.container.querySelector<HTMLButtonElement>(
    `#${id}-heading button`,
  );
  if (toggle?.getAttribute("aria-expanded") === "false") {
    await harness.act(() => toggle.click());
  }
  if (id === "settings-generation") {
    const advanced = harness.container.querySelector<HTMLButtonElement>("#generation-advanced-toggle");
    if (advanced?.getAttribute("aria-expanded") === "false") {
      await harness.act(() => advanced.click());
    }
  }
}

describe("CreateView defaults", () => {
  it("hydrates local MOSS defaults and recipes without Krea step limits or decoder overrides", () => {
    const params: GenerationDefaults["params"] = {
      ...DEFAULTS.params, model: "custom_checkpoint.safetensors", steps: 50,
      cfg: 3, sampler: "euler", scheduler: "moss", loras: [],
    };
    const defaults = formFromDefaults(
      { ...INITIAL_GENERATION_FORM, decodeVae: "Wan2.1_VAE.pth" },
      { ...DEFAULTS, params },
    );
    expect(defaults).toMatchObject({
      model: params.model, steps: "50", cfg: "3", scheduler: "moss", decodeVae: "",
    });
    const recipe: Recipe = {
      id: "moss", name: "MOSS", description: "", params, enhancement: DEFAULT_ENHANCEMENT,
      output: { subdir: "" }, created_at: "", updated_at: "",
    };
    expect(formFromRecipe(
      INITIAL_GENERATION_FORM, recipe, undefined, "Wan2.1_VAE.pth", backendFor(MOSS_MODEL),
    )).toMatchObject({ model: params.model, steps: "50", cfg: "3", decodeVae: "" });
  });

  it("keeps rapid edits local and flushes the pending draft/recipe before navigation", async () => {
    vi.useFakeTimers();
    window.sessionStorage.setItem(STORAGE_KEYS.studioDraft, JSON.stringify({
      recipeId: "saved-recipe", values: { negativePrompt: "", cfg: "" },
    }));
    let resolveDefaults!: (value: GenerationDefaults) => void;
    const defaults = vi.spyOn(api, "defaults")
      .mockImplementationOnce(() => new Promise((resolve) => { resolveDefaults = resolve; }))
      .mockResolvedValue(DEFAULTS);
    const recipes =     vi.spyOn(api, "recipes").mockResolvedValue({
      recipes: [],
      total: 0,
      default_recipe_id: "default",
      original_recipe_id: "default",
    });
    const notify = vi.fn();
    const accepted = vi.fn();
    const rendered = vi.fn();
    const write = vi.spyOn(Storage.prototype, "setItem");
    let navigate!: (show: boolean) => void;
    function Studio() {
      rendered();
      const [show, setShow] = useState(true);
      const { draft, saveDraft, flushDraft } = useStudioDraft(notify);
      navigate = (next) => { flushDraft(); setShow(next); };
      return show ? <CreateView draft={draft} onDraftChange={saveDraft} onDraftFlush={flushDraft}
        status={null} onAccepted={accepted} onNotify={notify} /> : null;
    }
    const harness = render(<Studio />);
    await harness.act(async () => { await Promise.resolve(); });
    rendered.mockClear();
    for (let index = 0; index < 20; index++) {
      await harness.act(async () => {
        const prompt = field<HTMLTextAreaElement>(harness.container, "prompt");
        Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(prompt, `edit ${index}`);
        prompt.dispatchEvent(new Event("input", { bubbles: true }));
      });
      expect(field<HTMLTextAreaElement>(harness.container, "prompt").value).toBe(`edit ${index}`);
    }
    expect(rendered).not.toHaveBeenCalled();
    expect(write).not.toHaveBeenCalled();
    await harness.act(async () => resolveDefaults(DEFAULTS));
    expect(field<HTMLTextAreaElement>(harness.container, "prompt").value).toBe("edit 19");
    await harness.act(async () => navigate(false));
    expect(write).toHaveBeenCalledTimes(1);
    expect(JSON.parse(window.sessionStorage.getItem(STORAGE_KEYS.studioDraft)!)).toEqual({
      recipeId: "saved-recipe",
      values: { negativePrompt: "", cfg: "", prompt: "edit 19" },
      structureControl: { reference: null },
      styleReference: { enabled: false, references: [] },
      visualGuidance: {
        source: "generated",
        lastSource: "generated",
        lastRelayMode: "fast",
      },
    });
    await harness.act(async () => navigate(true));
    expect(field<HTMLTextAreaElement>(harness.container, "prompt").value).toBe("edit 19");
    harness.unmount();
    window.sessionStorage.removeItem(STORAGE_KEYS.studioDraft);
    defaults.mockRestore();
    recipes.mockRestore();
    write.mockRestore();
    vi.useRealTimers();
  });

  it.each(["", "blurry"])(
    "waits for defaults before prefilling an already focused field (%j)",
    async (negativePrompt) => {
      let resolveDefaults: ((defaults: GenerationDefaults) => void) | undefined;
      const harness = await mount(() => new Promise((resolve) => {
        resolveDefaults = resolve;
      }));
      await harness.act(() => {
        harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
      });
      const input = field<HTMLInputElement>(harness.container, "negative-prompt");
      await harness.act(() => input.focus());
      expect(input.value).toBe("");
      await harness.act(() => {
        resolveDefaults?.({
          ...DEFAULTS,
          params: { ...DEFAULTS.params, negative_prompt: negativePrompt },
        });
      });
      expect(input.value).toBe(negativePrompt || "Artifacts, text, blur");
      harness.unmount();
    },
  );

  it("still loads negative-prompt defaults when the user starts typing first", async () => {
    let resolveDefaults: ((defaults: GenerationDefaults) => void) | undefined;
    const harness = await mount(() => new Promise((resolve) => {
      resolveDefaults = resolve;
    }));
    await harness.act(() => {
      const prompt = field<HTMLTextAreaElement>(harness.container, "prompt");
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set?.call(prompt, "Already typing");
      prompt.dispatchEvent(new Event("input", { bubbles: true }));
      resolveDefaults?.(DEFAULTS);
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    expect(field<HTMLTextAreaElement>(harness.container, "prompt").value).toBe("Already typing");
    expect(field<HTMLInputElement>(harness.container, "negative-prompt").value).toBe("blurry");
    harness.unmount();
  });

  it("fills the form with the values the service would have used", async () => {
    const harness = await mount(async () => DEFAULTS);
    await openSection(harness, "settings-generation");
    await openSection(harness, "settings-upscale");

    // 28 steps cannot be shown on a 6-12 slider, so the form clamps it.
    expect(field<HTMLInputElement>(harness.container, "steps").value).toBe(
      "12",
    );
    expect(field(harness.container, "size-preset").textContent).toContain(
      "1:1",
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });
    expect(field(harness.container, "sampler").textContent).toContain("euler");
    expect(field(harness.container, "scheduler").textContent).toContain(
      "simple",
    );
    expect(field(harness.container, "visual-relay-mode").textContent)
      .toContain("Fast");
    harness.unmount();
  });

  it("prefills values the validator accepts", async () => {
    const harness = await mount(async () => DEFAULTS);

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });

    expect(harness.container.querySelectorAll(".field--error")).toHaveLength(0);
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        'button[type="submit"]',
      )?.disabled,
    ).toBe(false);
    harness.unmount();
  });

  it("offers no seed or manual size entry at all", async () => {
    const harness = await mount(async () => DEFAULTS);

    expect(harness.container.querySelector("#seed")).toBeNull();
    expect(harness.container.querySelector("#width")).toBeNull();
    expect(harness.container.querySelector("#height")).toBeNull();
    expect(harness.container.querySelector(".dimension-fields")).toBeNull();
    harness.unmount();
  });

  it("offers every framing as a ratio without exposing base pixels", async () => {
    const harness = await mount(async () => DEFAULTS);
    await openSection(harness, "settings-upscale");

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#size-preset")
        ?.click();
    });
    const options = [
      ...document.querySelectorAll<HTMLElement>(".select__option"),
    ];
    const framings = options.map((node) => node.textContent);

    expect(framings).toEqual(["1:1", "2:3", "16:9"]);
    expect(
      [...document.querySelectorAll(".select__menu .ratio-glyph")].map(
        (node) => node.getAttribute("data-ratio"),
      ),
    ).toEqual(["1:1", "2:3", "16:9"]);
    for (const preset of OPTIONS.sizes) {
      expect(Math.max(preset.width, preset.height)).toBe(2_048);
    }
    harness.unmount();
  });

  it("picks a framing without ever touching a pixel field", async () => {
    const harness = await mount(async () => DEFAULTS);
    await openSection(harness, "settings-upscale");

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#size-preset")
        ?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>(".select__option")]
        .find((option) => option.textContent?.includes("16:9"))
        ?.click();
    });

    expect(
      harness.container.querySelector("#size-preset")?.textContent,
    ).toContain("16:9");
    expect(harness.container.textContent).not.toContain("2048 × 1152");
    expect(harness.container.querySelector("#settings-upscale-heading")?.textContent).toContain("4096 × 2304");
    expect(harness.container.querySelector(".pipeline-summary")).toBeNull();
    harness.unmount();
  });

  it("moves steps with a slider bounded to the tuned band", async () => {
    const harness = await mount(async () => DEFAULTS);
    await openSection(harness, "settings-generation");

    const steps = field<HTMLInputElement>(harness.container, "steps");

    expect(steps.type).toBe("range");
    expect(steps.min).toBe("6");
    expect(steps.max).toBe("12");
    harness.unmount();
  });

  it("leaves the step range open without the service's description", async () => {
    const harness = await mount(async () => {
      throw new Error("404 not found");
    });
    await openSection(harness, "settings-generation");
    await openSection(harness, "settings-upscale");

    // Step presets are per model and come from the service.
    const steps = field<HTMLInputElement>(harness.container, "steps");
    expect([steps.min, steps.max, steps.value]).toEqual(["1", "", "1"]);
    expect(harness.container.querySelector("#size-preset")).toBeNull();
    expect(harness.container.textContent).toContain(
      "No framing choices are available",
    );
    harness.unmount();
  });

  it("does not render a native select anywhere in the composer", async () => {
    const harness = await mount(async () => DEFAULTS);
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });

    expect(harness.container.querySelectorAll("select")).toHaveLength(0);
    expect(
      harness.container.querySelectorAll('[role="combobox"]').length,
    ).toBeGreaterThan(0);
    harness.unmount();
  });

  it("layers a Gallery remix over defaults without submitting it", async () => {
    const handled = vi.fn();
    const submit = vi.spyOn(api, "submitJob");
    const harness = await mount(
      async () => DEFAULTS,
      {
        token: 7,
        source: "editorial/remix-me.jpg",
        values: {
          prompt: "remixed editorial portrait",
          width: "1344",
          height: "768",
          seed: "18446744073709551615",
          negativePrompt: "",
          sampler: "er_sde",
          loras: [{ name: "skin.safetensors", strength: -0.75, triggers: [] }],
        },
      },
      handled,
    );

    expect(field<HTMLTextAreaElement>(harness.container, "prompt").value).toBe(
      "remixed editorial portrait",
    );
    // 1344 x 768 is not one of the offered framings, so it gets its own entry
    // instead of leaving the control looking unset.
    expect(field(harness.container, "size-preset").textContent).toContain(
      "Custom",
    );
    expect(harness.container.textContent).not.toContain("1344 × 768");
    expect(harness.container.querySelector("#settings-upscale-heading")?.textContent).toContain("4096 × 2336");
    // The seed survives for reproducibility even though it has no input.
    expect(harness.container.textContent).toContain(
      "Seed 18446744073709551615 restored",
    );
    expect(
      field<HTMLInputElement>(harness.container, "negative-prompt").value,
    ).toBe("");
    await harness.act(() => {
      field<HTMLInputElement>(harness.container, "negative-prompt").focus();
    });
    expect(
      field<HTMLInputElement>(harness.container, "negative-prompt").value,
    ).toBe("");
    expect(harness.container.textContent).toContain("Remixing remix-me.jpg");
    expect(
      harness.container.querySelector<HTMLInputElement>(".lora-row .slider")?.value,
    ).toBe("-0.75");
    expect(harness.container.querySelector(".lora-row__name")?.textContent)
      .toBe("skin");
    expect(harness.container.querySelector("#advanced-controls")).not.toBeNull();
    expect(handled).toHaveBeenCalledWith(7);
    expect(submit).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("restores Visual Relay source and target medium presets after options load", async () => {
    const sourcePrefix = "A newspaper caricature with flat ink shapes.";
    const targetPrefix = "A cinematic photograph preserving the composition.";
    const harness = await mount(
      async () => ({
        ...DEFAULTS,
        options: {
          ...OPTIONS,
          visual_relay_presets: {
            source: [{
              id: "newspaper-caricature",
              label: "Newspaper caricature",
              description: "Flat editorial ink.",
              prefix: sourcePrefix,
            }],
            target: [{
              id: "cinematic-photo",
              label: "Cinematic photo",
              description: "Realistic cinematic photography.",
              prefix: targetPrefix,
            }],
          },
        },
      }),
      {
        token: 8,
        source: "editorial/relay.jpg",
        values: {
          prompt: "remixed relay scene",
          visualRelayMode: "fast",
          visualRelaySourcePreset: "custom",
          visualRelaySourcePrefix: sourcePrefix,
          visualRelayTargetPreset: "custom",
          visualRelayTargetPrefix: targetPrefix,
        },
      },
    );

    expect(
      field(harness.container, "visual-relay-source-preset").textContent,
    ).toContain("Newspaper caricature");
    expect(
      field(harness.container, "visual-relay-target-preset").textContent,
    ).toContain("Cinematic photo");
    expect(
      field<HTMLTextAreaElement>(
        harness.container,
        "visual-relay-source-prefix",
      ).value,
    ).toBe(sourcePrefix);
    expect(
      field<HTMLTextAreaElement>(
        harness.container,
        "visual-relay-target-prefix",
      ).value,
    ).toBe(targetPrefix);
    harness.unmount();
  });
});
