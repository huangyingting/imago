import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../../src/lib/api";
import type { GenerationDraft } from "../../src/lib/generation";
import type {
  AppliedGenerationDefaults,
  GenerationDefaults,
  Recipe,
} from "../../src/types/api";
import { CreateView } from "../../src/views/CreateView";
import {
  COMPOSER_LIMITS,
  DEFAULT_ENHANCEMENT,
  DEFAULT_FINISHING_PARAMS,
  DEFAULT_TOGGLES,
  KREA2_MODEL,
  backendLike,
  composerOptions,
  withPublishedWorkflows,
} from "../backendFixtures";
import { overlay, render, type RenderHarness } from "../harness";

const DEFAULTS: GenerationDefaults = {
  default_recipe_id: "default",
  original_recipe_id: "default",
  prompt: "",
  toggles: DEFAULT_TOGGLES,
  params: {
    seed: "random",
    ...DEFAULT_FINISHING_PARAMS,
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
    tonal_balance: false,
    visual_relay_mode: "off",
    loras: [],
  },
  output: {
    subdir: "",
    format: "jpg",
    root: "/data/imago/jobs",
  },
  options: composerOptions({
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
        label: "Portrait",
        width: 1376,
        height: 2048,
        orientation: "portrait",
      },
    ],
    models: ["base.safetensors", "portrait.safetensors"],
    // The service describes every model it lists.
    model_backends: {
      "base.safetensors": { ...backendLike(KREA2_MODEL), model_label: "Base", model_badge: "" },
      "portrait.safetensors": { ...backendLike(KREA2_MODEL), model_label: "Portrait", model_badge: "" },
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
  }),
  enhancement: DEFAULT_ENHANCEMENT,
};

const RECIPE: Recipe = {
  id: "portrait",
  name: "Editorial portrait",
  description: "Warm portrait setup",
  workflow: "text-to-image",
  params: {
    ...DEFAULT_FINISHING_PARAMS,
    seed: "random",
    width: 1376,
    height: 2048,
    steps: 10,
    model: "portrait.safetensors",
    negative_prompt: "text",
    negative_guidance_strength: 0,
    negative_guidance_steps: 5,
    cfg: 1,
    sampler: "euler",
    scheduler: "simple",
    tonal_balance: false,
    visual_relay_mode: "off",
    loras: [{ name: "grain.safetensors", strength: -0.4, triggers: [] }],
  },
  enhancement: DEFAULT_ENHANCEMENT,
  output: { subdir: "campaign/portraits" },
  created_at: "2026-09-01T00:00:00Z",
  updated_at: "2026-09-01T00:00:00Z",
};

const GUIDANCE_RECIPE: Recipe = {
  ...RECIPE,
  id: "editorial-guidance",
  name: "Guidance portrait",
  description: "Fidelity visual relay setup",
  workflow: "visual-guidance",
  params: {
    ...RECIPE.params,
    visual_relay_mode: "fidelity",
  },
};

const DEFAULT_RECIPE: Recipe = {
  id: "default",
  name: "Default",
  description: "",
  workflow: "text-to-image",
  params: {
    ...DEFAULTS.params,
    seed: DEFAULTS.params.seed,
  },
  enhancement: DEFAULTS.enhancement,
  output: {
    subdir: DEFAULTS.output.subdir,
    format: DEFAULTS.output.format,
  },
  created_at: "2026-09-01T00:00:00Z",
  updated_at: "2026-09-01T00:00:00Z",
};

const VOYESPY_PATH = "styles/krea2-voyespy__v1.0.0.safetensors";
const DOWNBLOUSE_TRIGGER =
  "downblouse, long hair, cleavage, breasts, ultra high angle, distracted";
const WINDOWSPY_TRIGGER =
  "windowspy, spy shot, a woman undressing, window frame, at night/day";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

function multiTriggerDefaults(): GenerationDefaults {
  return {
    ...DEFAULTS,
    params: { ...DEFAULTS.params, loras: [] },
    options: {
      ...DEFAULTS.options,
      lora_collections: [{
        schema: 1,
        id: "styles",
        label: "Styles",
        kind: "style",
        selection: "multiple",
        description: "Visual styles",
        items: [{
          id: "voyespy",
          label: "Voyespy",
          path: VOYESPY_PATH,
          version: "1.0.0",
          description: "Concept adapter",
          category: "Photography",
          default_strength: 1,
          min_strength: 0,
          max_strength: 1.5,
          step: 0.05,
          sensitive: false,
          compatibility: { base_models: ["krea2"] }, families: ["krea2"],
          trigger_policy: "required_one",
          trigger_words: [DOWNBLOUSE_TRIGGER, WINDOWSPY_TRIGGER],
        }],
      }],
    },
  };
}

function setNativeValue(
  node: HTMLInputElement | HTMLTextAreaElement,
  value: string,
) {
  const prototype =
    node instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(prototype, "value")?.set?.call(node, value);
  node.dispatchEvent(new Event("input", { bubbles: true }));
}

function button(root: ParentNode, text: string) {
  const match = [...root.querySelectorAll<HTMLButtonElement>("button")].find(
    (item) => item.textContent?.includes(text),
  );
  if (!match) {
    throw new Error(`button not found: ${text}`);
  }
  return match;
}

async function mount(
  recipes: Recipe[] = [DEFAULT_RECIPE, RECIPE],
  onNotify = vi.fn(),
  defaults: GenerationDefaults = DEFAULTS,
  draft: GenerationDraft | null = null,
) {
  const storedRecipes = recipes.some(
    (recipe) => recipe.id === defaults.original_recipe_id,
  )
    ? recipes
    : [DEFAULT_RECIPE, ...recipes];
  vi.spyOn(api, "defaults").mockResolvedValue(withPublishedWorkflows(defaults));
  if (!vi.isMockFunction(api.identityReferences)) {
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
  }
  vi.spyOn(api, "recipes").mockResolvedValue({
    recipes: storedRecipes,
    total: storedRecipes.length,
    default_recipe_id: defaults.default_recipe_id,
    original_recipe_id: defaults.original_recipe_id,
  });
  const harness = render(
    <CreateView
      status={null}
      draft={draft}
      onAccepted={() => {}}
      onNotify={onNotify}
    />,
  );
  await harness.act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
  await openSection(harness, "settings-upscale");
  return { harness, onNotify };
}

async function openRecipePopover(harness: RenderHarness) {
  const trigger = harness.container.querySelector<HTMLButtonElement>(
    "#generation-recipe",
  );
  if (trigger?.getAttribute("aria-expanded") !== "true") {
    await harness.act(async () => {
      trigger?.click();
    });
  }
}

async function chooseRecipe(harness: RenderHarness, name = RECIPE.name) {
  await openRecipePopover(harness);
  await harness.act(async () => {
    [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        "#recipe-picker-popover .recipe-picker__item",
      ),
    ]
      .find((item) => item.textContent?.includes(name))
      ?.click();
  });
}

async function resetToBuiltinDefaults(harness: RenderHarness) {
  await openRecipePopover(harness);
  await harness.act(async () => {
    button(
      harness.container.querySelector("#recipe-picker-popover")!,
      "Reset to built-in defaults",
    ).click();
  });
}

async function selectMode(harness: RenderHarness, label: string) {
  await harness.act(async () => {
    [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        '#studio-workflow [role="radio"]',
      ),
    ]
      .find((item) => item.textContent?.includes(label))
      ?.click();
  });
}

function quickSaveButton(harness: RenderHarness) {
  const btn = harness.container.querySelector<HTMLButtonElement>(
    ".recipe-bar__save-btn",
  );
  if (!btn) {
    throw new Error("quick-save button not found");
  }
  return btn;
}

async function openSection(harness: RenderHarness, id: string) {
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

async function chooseSelectOption(
  harness: RenderHarness,
  id: string,
  text: string,
) {
  await harness.act(() => {
    harness.container.querySelector<HTMLButtonElement>(`#${id}`)?.click();
  });
  await harness.act(() => {
    [...overlay().querySelectorAll<HTMLButtonElement>(".select__option")]
      .find((item) => item.textContent?.includes(text))
      ?.click();
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Studio recipes", () => {
  it("starts on the immutable Original recipe when it is the default", async () => {
    const { harness } = await mount();

    const trigger = harness.container.querySelector<HTMLButtonElement>(
      "#generation-recipe",
    )!;
    expect(trigger.textContent).toContain("Original");
    expect(trigger.textContent).not.toContain("Default");
    expect(trigger.querySelector(".recipe-picker__default-star")).not.toBeNull();
    expect(trigger.querySelector(".recipe-picker__dirty-dot")).toBeNull();

    const saveBtn = quickSaveButton(harness);
    expect(saveBtn.classList.contains("is-dirty")).toBe(false);
    expect(saveBtn.getAttribute("aria-label")).toBe("Save as new recipe");

    await openRecipePopover(harness);
    const popover = harness.container.querySelector("#recipe-picker-popover")!;
    expect(popover.textContent).toContain("Reset to built-in defaults");
    expect(
      popover.querySelector('[aria-label="Original is default"]'),
    ).not.toBeNull();
    expect(popover.querySelector('[aria-label="Delete Original"]')).toBeNull();
    harness.unmount();
  });

  it("filters recipes by active creation mode and auto-loads a guidance recipe on mode switch", async () => {
    const { harness } = await mount([DEFAULT_RECIPE, RECIPE, GUIDANCE_RECIPE]);

    expect(harness.container.querySelector(".guidance-canvas")).toBeNull();
    expect(harness.container.querySelector("#visual-relay-mode")).toBeNull();

    await openRecipePopover(harness);
    let popover = harness.container.querySelector("#recipe-picker-popover")!;
    expect(popover.textContent).toContain(RECIPE.name);
    expect(popover.textContent).not.toContain(GUIDANCE_RECIPE.name);

    await selectMode(harness, "Visual guidance");

    expect(document.querySelector(".recipe-switch-modal")).toBeNull();
    expect(harness.container.querySelector(".guidance-canvas")).not.toBeNull();
    expect(
      harness.container.querySelector("#visual-relay-mode")?.textContent,
    ).toContain("Fidelity");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(GUIDANCE_RECIPE.name);

    await openRecipePopover(harness);
    popover = harness.container.querySelector("#recipe-picker-popover")!;
    expect(popover.textContent).toContain(GUIDANCE_RECIPE.name);
    expect(popover.textContent).not.toContain(RECIPE.name);
    harness.unmount();
  });

  it("shows an empty state when the active mode has no saved user recipes", async () => {
    const { harness } = await mount([DEFAULT_RECIPE]);

    await openRecipePopover(harness);
    expect(
      harness.container.querySelector("#recipe-picker-popover")?.textContent,
    ).toContain("No saved recipes for this mode yet.");

    await selectMode(harness, "Visual guidance");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("No recipe");
    await openRecipePopover(harness);
    expect(
      harness.container.querySelector("#recipe-picker-popover")?.textContent,
    ).toContain("No saved recipes for this mode yet.");
    harness.unmount();
  });

  it("preserves per-mode working drafts and prompt when switching creation modes", async () => {
    const { harness } = await mount([DEFAULT_RECIPE, RECIPE, GUIDANCE_RECIPE]);
    await openSection(harness, "settings-generation");

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Keep my prompt across modes",
      );
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#steps")!,
        "11",
      );
    });
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).not.toBeNull();

    await selectMode(harness, "Visual guidance");
    expect(document.querySelector(".recipe-switch-modal")).toBeNull();
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("Keep my prompt across modes");
    expect(
      harness.container.querySelector<HTMLInputElement>("#steps")?.value,
    ).toBe(String(GUIDANCE_RECIPE.params.steps));

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#steps")!,
        "12",
      );
    });

    await selectMode(harness, "Text to image");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("Keep my prompt across modes");
    expect(
      harness.container.querySelector<HTMLInputElement>("#steps")?.value,
    ).toBe("11");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");

    await selectMode(harness, "Visual guidance");
    expect(
      harness.container.querySelector<HTMLInputElement>("#steps")?.value,
    ).toBe("12");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(GUIDANCE_RECIPE.name);
    harness.unmount();
  });

  it("keeps a fixed default seed when the recipe catalog fails to load", async () => {
    const fixedDefaults: GenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: RECIPE.id,
      prompt: "An independent working prompt",
      params: { ...RECIPE.params, seed: 777 },
      output: {
        ...DEFAULTS.output,
        ...RECIPE.output,
        format: RECIPE.output.format ?? DEFAULTS.output.format,
      },
    };
    const onNotify = vi.fn();
    vi.spyOn(api, "defaults").mockResolvedValue(fixedDefaults);
    vi.spyOn(api, "recipes").mockRejectedValue(
      new Error("Recipe catalog unavailable"),
    );
    const harness = render(
      <CreateView
        status={null}
        onAccepted={() => {}}
        onNotify={onNotify}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    await harness.act(() => {
      button(harness.container, "Expand all").click();
    });

    expect(harness.container.querySelector(".seed-note")?.textContent)
      .toContain("777");
    expect(onNotify).toHaveBeenCalledWith(
      expect.objectContaining({
        key: "studio:recipes",
        description: "Recipe catalog unavailable",
      }),
    );
    harness.unmount();
  });

  it("waits for complete initialization before enabling recipe mutations", async () => {
    const pendingDefaults = deferred<GenerationDefaults>();
    const defaults = vi.spyOn(api, "defaults").mockReturnValue(
      pendingDefaults.promise,
    );
    const recipes = vi.spyOn(api, "recipes").mockResolvedValue({
      recipes: [DEFAULT_RECIPE, RECIPE],
      total: 2,
      default_recipe_id: DEFAULTS.default_recipe_id,
      original_recipe_id: DEFAULTS.original_recipe_id,
    });
    const harness = render(
      <CreateView
        status={null}
        onAccepted={() => {}}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector<HTMLButtonElement>("#generation-recipe")
        ?.disabled,
    ).toBe(true);
    expect(quickSaveButton(harness).disabled).toBe(true);

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>('button.language-switch[lang="zh-CN"]')
        ?.click();
    });
    expect(defaults).toHaveBeenCalledTimes(1);
    expect(recipes).toHaveBeenCalledTimes(1);

    pendingDefaults.resolve(DEFAULTS);
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector<HTMLButtonElement>("#generation-recipe")
        ?.disabled,
    ).toBe(false);
    expect(quickSaveButton(harness).disabled).toBe(false);
    await chooseRecipe(harness);
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(RECIPE.name);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(DEFAULTS.prompt);
    harness.unmount();
  });

  it("keeps prompt edits independent from recipe state and switching", async () => {
    const { harness } = await mount();
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      "#generation-recipe",
    )!;

    await openRecipePopover(harness);
    const popoverText =
      harness.container.querySelector("#recipe-picker-popover")?.textContent ??
      "";
    expect(popoverText).toContain(RECIPE.name);
    expect(popoverText).toContain("Reset to built-in defaults");
    expect(popoverText).not.toContain("Custom settings");
    expect(popoverText).not.toContain("Temporary");
    await harness.act(() => trigger.click());

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "A modified working copy",
      );
    });

    expect(trigger.textContent).toContain("Original");
    expect(harness.container.querySelector(".recipe-picker__dirty-dot"))
      .toBeNull();
    expect(quickSaveButton(harness).classList.contains("is-dirty")).toBe(false);
    await chooseRecipe(harness);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("A modified working copy");
    expect(trigger.textContent).toContain(RECIPE.name);
    harness.unmount();
  });

  it("does not treat a restored prompt as unmatched recipe settings", async () => {
    const { harness } = await mount(
      undefined,
      vi.fn(),
      DEFAULTS,
      {
        values: { prompt: "An unmatched restored composition" },
        recipeId: "",
      },
    );
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      "#generation-recipe",
    )!;

    expect(trigger.textContent).toContain("Original");
    expect(trigger.querySelector(".recipe-picker__default-star")).not.toBeNull();
    expect(trigger.querySelector(".recipe-picker__dirty-dot")).toBeNull();
    harness.unmount();
  });

  it("shows No recipe for unmatched restored settings and resets to built-in defaults without losing the prompt", async () => {
    const { harness } = await mount(
      undefined,
      vi.fn(),
      DEFAULTS,
      {
        values: {
          prompt: "Keep this composition",
          cfg: "2",
        },
        recipeId: "",
      },
    );

    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("No recipe");
    expect(quickSaveButton(harness).getAttribute("aria-label")).toBe(
      "Save as new recipe",
    );

    await resetToBuiltinDefaults(harness);

    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("Keep this composition");
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    harness.unmount();
  });

  it("edits recipe metadata in a dialog and cancels with Escape", async () => {
    const create = vi.spyOn(api, "createRecipe");
    const { harness } = await mount([]);
    await openRecipePopover(harness);
    await harness.act(() => {
      button(
        harness.container.querySelector("#recipe-picker-popover")!,
        "Duplicate recipe",
      ).click();
    });
    const editor = document.querySelector<HTMLElement>(".recipe-editor-dialog")!;
    const name = editor.querySelector<HTMLInputElement>("#recipe-name")!;
    expect(name.value).toBe("Original copy");
    expect(document.activeElement).toBe(name);
    expect(harness.container.querySelector("#generation-recipe")).not.toBeNull();
    await harness.act(() => {
      setNativeValue(
        editor.querySelector<HTMLInputElement>("#recipe-description")!,
        "Film grain setup",
      );
    });
    expect(
      editor.querySelector<HTMLInputElement>("#recipe-description")?.value,
    ).toBe("Film grain setup");
    await harness.act(() => {
      name.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Escape",
          isComposing: true,
          bubbles: true,
        }),
      );
    });
    expect(document.querySelector(".recipe-editor-dialog")).toBe(editor);
    await harness.act(() => {
      name.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.querySelector(".recipe-editor-dialog")).toBeNull();
    expect(document.activeElement).toBe(
      harness.container.querySelector("#generation-recipe"),
    );
    expect(create).not.toHaveBeenCalled();

    // Opening from the quick-save button returns focus there on Escape.
    await harness.act(() => {
      quickSaveButton(harness).click();
    });
    const secondName = document.querySelector<HTMLInputElement>("#recipe-name")!;
    await harness.act(() => {
      secondName.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.activeElement).toBe(quickSaveButton(harness));
    harness.unmount();
  });

  it("opens the recipe popover from the keyboard and focuses its first action", async () => {
    const { harness } = await mount([]);
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      "#generation-recipe",
    )!;
    await harness.act(async () => {
      trigger.focus();
      trigger.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
      );
      await new Promise((resolve) => window.requestAnimationFrame(resolve));
    });

    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    expect(
      harness.container.querySelector('#recipe-picker-popover[role="menu"]'),
    ).not.toBeNull();
    expect(document.activeElement?.getAttribute("role")).toBe("menuitem");
    expect(document.activeElement?.textContent).toContain("Duplicate recipe");
    harness.unmount();
  });

  it("reveals invalid settings before opening the recipe editor", async () => {
    const { harness } = await mount();
    await openSection(harness, "settings-generation");
    const cfg = harness.container.querySelector<HTMLInputElement>("#cfg")!;
    await harness.act(() => {
      setNativeValue(cfg, "invalid");
    });
    await harness.act(async () => {
      quickSaveButton(harness).click();
      await new Promise((resolve) => window.requestAnimationFrame(resolve));
    });

    expect(document.querySelector(".recipe-editor-dialog")).toBeNull();
    expect(cfg.getAttribute("aria-invalid")).toBe("true");
    expect(
      harness.container.querySelector("#prompt")?.getAttribute("aria-invalid"),
    ).toBe("false");
    expect(document.activeElement).toBe(cfg);
    harness.unmount();
  });

  it("keeps the name and description after a failed save so it can be retried", async () => {
    vi.spyOn(api, "createRecipe").mockRejectedValue(
      new Error("Name already exists"),
    );
    const { harness } = await mount();
    await chooseRecipe(harness);
    await openRecipePopover(harness);
    await harness.act(() => {
      button(
        harness.container.querySelector("#recipe-picker-popover")!,
        "Duplicate recipe",
      ).click();
    });
    expect(
      document.querySelector<HTMLInputElement>("#recipe-description")?.value,
    ).toBe(RECIPE.description);
    await harness.act(() => {
      button(document, "Save recipe").click();
    });
    expect(document.querySelector("#recipe-save-error")?.textContent).toBe(
      "Name already exists",
    );
    expect(document.querySelector<HTMLInputElement>("#recipe-name")?.value).toBe(
      `${RECIPE.name} copy`,
    );
    expect(
      document.querySelector<HTMLInputElement>("#recipe-description")?.value,
    ).toBe(RECIPE.description);
    harness.unmount();
  });

  it("restores every recipe setting without replacing the prompt", async () => {
    const { harness } = await mount();

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "A current composition",
      );
    });
    await chooseRecipe(harness);
    await harness.act(async () => {
      button(harness.container, "Expand all").click();
    });

    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("A current composition");
    expect(harness.container.querySelector("#size-preset")?.textContent).toContain(
      "2:3",
    );
    expect(
      harness.container.querySelector<HTMLInputElement>("#steps")?.value,
    ).toBe("10");
    expect(harness.container.querySelector("#model")?.textContent).toContain(
      "Portrait",
    );
    expect(harness.container.querySelector("#output-subdir")).toBeNull();
    expect(harness.container.textContent).not.toContain("campaign/portraits");
    expect(harness.container.textContent).toContain("grain");
    expect(
      harness.container.querySelector<HTMLInputElement>(".lora-row .slider")
        ?.value,
    ).toBe("-0.4");
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    harness.unmount();
  });

  it("restores Original after starting from another default recipe", async () => {
    const pinnedRecipe: Recipe = {
      ...RECIPE,
      params: { ...RECIPE.params, seed: 777 },
    };
    const activeDefaults: GenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: pinnedRecipe.id,
      prompt: "A current composition",
      params: pinnedRecipe.params,
      output: {
        ...DEFAULTS.output,
        ...pinnedRecipe.output,
        format: pinnedRecipe.output.format ?? DEFAULTS.output.format,
      },
    };
    const { harness } = await mount(
      [DEFAULT_RECIPE, pinnedRecipe],
      vi.fn(),
      activeDefaults,
    );

    await harness.act(() => {
      button(harness.container, "Expand all").click();
    });
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(pinnedRecipe.name);
    expect(harness.container.querySelector(".seed-note")?.textContent)
      .toContain("777");

    await resetToBuiltinDefaults(harness);

    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("A current composition");
    expect(harness.container.querySelector("#model")?.textContent)
      .toContain("Base");
    expect(harness.container.querySelector(".seed-note")).toBeNull();
    harness.unmount();
  });

  it("keeps a restored seed across recipes until the user clears it", async () => {
    const { harness } = await mount(
      undefined,
      vi.fn(),
      DEFAULTS,
      {
        values: { seed: "987654321" },
        recipeId: DEFAULTS.default_recipe_id,
      },
    );

    await chooseRecipe(harness);
    await resetToBuiltinDefaults(harness);
    await harness.act(() => {
      button(harness.container, "Expand all").click();
    });
    expect(harness.container.querySelector(".seed-note")?.textContent)
      .toContain("987654321");

    await harness.act(() => {
      button(harness.container, "Randomize").click();
    });
    await chooseRecipe(harness);
    await resetToBuiltinDefaults(harness);

    expect(harness.container.querySelector(".seed-note")).toBeNull();
    harness.unmount();
  });

  it("switches recipes immediately without a confirmation dialog while preserving the prompt", async () => {
    const { harness } = await mount();

    await chooseRecipe(harness);
    await openSection(harness, "settings-generation");
    expect(harness.container.querySelector("#size-preset")?.textContent)
      .toContain("2:3");

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#steps")!,
        "11",
      );
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "An unsaved portrait change",
      );
    });
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).not.toBeNull();
    expect(quickSaveButton(harness).classList.contains("is-dirty")).toBe(true);

    await resetToBuiltinDefaults(harness);
    expect(document.querySelector(".recipe-switch-modal")).toBeNull();
    expect(harness.container.querySelector("#size-preset")?.textContent)
      .toContain("1:1");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("An unsaved portrait change");
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    harness.unmount();
  });

  it("reverts modified recipe changes from the popover without changing the prompt", async () => {
    const { harness } = await mount();

    await chooseRecipe(harness);
    await openSection(harness, "settings-generation");
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#steps")!,
        "12",
      );
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Preserve prompt on revert",
      );
    });
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).not.toBeNull();

    await openRecipePopover(harness);
    await harness.act(() => {
      button(
        harness.container.querySelector("#recipe-picker-popover")!,
        "Revert changes",
      ).click();
    });

    expect(
      harness.container.querySelector<HTMLInputElement>("#steps")?.value,
    ).toBe(String(RECIPE.params.steps));
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("Preserve prompt on revert");
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    harness.unmount();
  });

  it("saves the effective recipe settings in one click via the quick-save button", async () => {
    const update = vi.spyOn(api, "updateRecipe").mockResolvedValue({
      recipe: {
        ...RECIPE,
        output: { ...RECIPE.output, format: "webp" },
      },
    });
    const { harness } = await mount();
    await chooseRecipe(harness);
    await openSection(harness, "settings-delivery");
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#output-format")
        ?.click();
    });
    await harness.act(() => {
      [...overlay().querySelectorAll<HTMLElement>(".select__option")]
        .find((item) => item.textContent === "WEBP")
        ?.click();
    });
    expect(quickSaveButton(harness).classList.contains("is-dirty")).toBe(true);
    await harness.act(async () => {
      quickSaveButton(harness).click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledWith(
      RECIPE.id,
      expect.objectContaining({
        params: expect.objectContaining({
          width: 1376,
          height: 2048,
          sampler: "euler",
          scheduler: "simple",
          loras: RECIPE.params.loras,
        }),
        output: {
          subdir: RECIPE.output.subdir,
          format: "webp",
        },
      }),
    );
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    expect(quickSaveButton(harness).classList.contains("is-dirty")).toBe(false);
    harness.unmount();
  });

  it("saves the current canvas as a complete recipe", async () => {
    const create = vi.spyOn(api, "createRecipe").mockResolvedValue({
      recipe: { ...RECIPE, id: "new-recipe", name: "Campaign hero" },
    });
    const { harness } = await mount([]);

    await harness.act(async () => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Campaign hero image",
      );
    });
    await harness.act(() => {
      quickSaveButton(harness).click();
    });
    const editor =
      document.querySelector<HTMLElement>(".recipe-editor-dialog");
    expect(editor).not.toBeNull();
    await harness.act(async () => {
      setNativeValue(
        editor!.querySelector<HTMLInputElement>("input")!,
        "Campaign hero",
      );
      editor!
        .querySelector<HTMLInputElement>("input")!
        .dispatchEvent(
          new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
        );
      await Promise.resolve();
    });

    expect(create).toHaveBeenCalledTimes(1);
    const draft = create.mock.calls[0]?.[0];
    expect(draft).not.toHaveProperty("prompt");
    expect(draft?.params).toMatchObject({
      seed: "random",
      width: 2048,
      height: 2048,
      model: "base.safetensors",
      negative_prompt: "",
      sampler: "er_sde",
      scheduler: "simple",
      loras: [],
    });
    expect(document.querySelector(".recipe-editor-dialog")).toBeNull();
    harness.unmount();
  });

  it("persists the selected trigger bucket without saving the raw prompt", async () => {
    const create = vi.spyOn(api, "createRecipe").mockResolvedValue({
      recipe: { ...RECIPE, id: "voyespy-window", name: "Window scene" },
    });
    const { harness } = await mount([], vi.fn(), multiTriggerDefaults());

    await harness.act(() => {
      button(harness.container, "Expand all").click();
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Editorial portrait",
      );
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>("#style-add")?.click();
    });
    await harness.act(() => {
      [...overlay().querySelectorAll<HTMLButtonElement>(".select__option")]
        .find((item) => item.textContent?.includes("Voyespy"))
        ?.click();
    });
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#prompt-trigger-voyespy")
        ?.click();
    });
    await harness.act(() => {
      [...overlay().querySelectorAll<HTMLButtonElement>(".select__option")]
        .find((item) => item.textContent?.includes("windowspy"))
        ?.click();
    });
    await harness.act(() => {
      quickSaveButton(harness).click();
    });
    const name = document.querySelector<HTMLInputElement>("#recipe-name")!;
    await harness.act(async () => {
      setNativeValue(name, "Window scene");
      name.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
      );
      await Promise.resolve();
    });

    const draft = create.mock.calls[0]?.[0];
    expect(draft).not.toHaveProperty("prompt");
    expect(draft?.params.loras).toEqual([
      { name: VOYESPY_PATH, strength: 1, triggers: [WINDOWSPY_TRIGGER] },
    ]);
    expect(draft?.params.loras[0]).not.toHaveProperty("trigger");
    harness.unmount();
  });

  it("restores a recipe trigger bucket while preserving the prompt", async () => {
    const persisted: Recipe = {
      ...RECIPE,
      id: "voyespy-window",
      name: "Window scene",
      params: {
        ...DEFAULTS.params,
        seed: "random",
        loras: [
          {
            name: VOYESPY_PATH,
            strength: 1,
            triggers: [WINDOWSPY_TRIGGER],
          },
        ],
      },
    };
    const { harness } = await mount(
      [persisted],
      vi.fn(),
      multiTriggerDefaults(),
    );

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Editorial portrait",
      );
    });
    await chooseRecipe(harness, persisted.name);
    await harness.act(() => {
      button(harness.container, "Expand all").click();
    });

    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("Editorial portrait");
    expect(
      harness.container.querySelector("#prompt-trigger-voyespy")?.textContent,
    ).toContain("windowspy");
    harness.unmount();
  });

  it("updates a modified recipe from the popover without asking for its name again", async () => {
    const update = vi.spyOn(api, "updateRecipe").mockResolvedValue({
      recipe: {
        ...RECIPE,
        output: { ...RECIPE.output, format: "webp" },
      },
    });
    const { harness } = await mount();
    await chooseRecipe(harness);
    await openSection(harness, "settings-delivery");

    await chooseSelectOption(harness, "output-format", "WEBP");
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).not.toBeNull();
    await openRecipePopover(harness);
    await harness.act(async () => {
      button(
        harness.container.querySelector("#recipe-picker-popover")!,
        `Update ${RECIPE.name}`,
      ).click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledWith(
      RECIPE.id,
      expect.objectContaining({
        name: RECIPE.name,
        params: expect.objectContaining({ loras: RECIPE.params.loras }),
        output: expect.objectContaining({
          subdir: RECIPE.output.subdir,
          format: "webp",
        }),
      }),
    );
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    harness.unmount();
  });

  it("updates an editable default recipe while preserving its default star", async () => {
    const activeDefaults: GenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: RECIPE.id,
      prompt: "An independent default prompt",
      params: RECIPE.params,
      output: {
        ...DEFAULTS.output,
        ...RECIPE.output,
        format: RECIPE.output.format ?? DEFAULTS.output.format,
      },
    };
    const update = vi.spyOn(api, "updateRecipe").mockResolvedValue({
      recipe: {
        ...RECIPE,
        output: { ...RECIPE.output, format: "webp" },
      },
    });
    const { harness } = await mount(
      [DEFAULT_RECIPE, RECIPE],
      vi.fn(),
      activeDefaults,
    );
    await openSection(harness, "settings-delivery");

    await chooseSelectOption(harness, "output-format", "WEBP");
    expect(
      harness.container.querySelector(".recipe-picker__default-star"),
    ).not.toBeNull();
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).not.toBeNull();
    await harness.act(async () => {
      quickSaveButton(harness).click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledWith(
      RECIPE.id,
      expect.objectContaining({
        output: expect.objectContaining({ format: "webp" }),
      }),
    );
    expect(
      harness.container.querySelector(".recipe-picker__default-star"),
    ).not.toBeNull();
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    harness.unmount();
  });

  it("stars any recipe as default in one click without changing the active recipe or showing a modal", async () => {
    const appliedDefaults: AppliedGenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: RECIPE.id,
      prompt: DEFAULTS.prompt,
      params: RECIPE.params,
      output: {
        ...DEFAULTS.output,
        ...RECIPE.output,
        format: RECIPE.output.format ?? DEFAULTS.output.format,
      },
    };
    const setDefault = vi
      .spyOn(api, "setDefaultRecipe")
      .mockResolvedValueOnce(appliedDefaults)
      .mockResolvedValueOnce(DEFAULTS);
    const { harness } = await mount();

    // Active recipe is Original; starring RECIPE does not switch away from Original.
    await openRecipePopover(harness);
    const starRecipeBtn = harness.container.querySelector<HTMLButtonElement>(
      `[aria-label="Set ${RECIPE.name} as default"]`,
    )!;
    expect(starRecipeBtn).not.toBeNull();
    await harness.act(async () => {
      starRecipeBtn.click();
      await Promise.resolve();
    });

    expect(setDefault).toHaveBeenCalledWith(RECIPE.id);
    expect(document.querySelector(".recipe-confirm-modal")).toBeNull();
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(
      harness.container.querySelector(".recipe-picker__default-star"),
    ).toBeNull();
    expect(
      harness.container.querySelector("#recipe-picker-popover"),
    ).not.toBeNull();
    expect(
      harness.container.querySelector(
        `[aria-label="${RECIPE.name} is default"]`,
      ),
    ).not.toBeNull();
    expect(
      harness.container.querySelector(`[aria-label="Delete ${RECIPE.name}"]`),
    ).toBeNull();

    // Star built-in Original back as default in one click.
    const starOriginalBtn = harness.container.querySelector<HTMLButtonElement>(
      '[aria-label="Set Original as default"]',
    )!;
    await harness.act(async () => {
      starOriginalBtn.click();
      await Promise.resolve();
    });

    expect(setDefault).toHaveBeenLastCalledWith(DEFAULT_RECIPE.id);
    expect(
      harness.container.querySelector(".recipe-picker__default-star"),
    ).not.toBeNull();
    expect(
      harness.container.querySelector('[aria-label="Delete Original"]'),
    ).toBeNull();
    harness.unmount();
  });

  it("renames a non-selected recipe inline while preserving its stored settings and 64-bit seed", async () => {
    const bigSeedRecipe: Recipe = {
      ...RECIPE,
      params: {
        ...RECIPE.params,
        seed: "1844674407370955161",
      },
    };
    const update = vi.spyOn(api, "updateRecipe").mockResolvedValue({
      recipe: {
        ...bigSeedRecipe,
        name: "Renamed portrait",
        description: "Updated notes",
      },
    });
    const { harness } = await mount([DEFAULT_RECIPE, bigSeedRecipe]);
    await openSection(harness, "settings-generation");
    // Modify the active Original canvas — renaming bigSeedRecipe must NOT overwrite it with steps 12.
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#steps")!,
        "12",
      );
    });

    await openRecipePopover(harness);
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>(
          `[aria-label="Rename ${bigSeedRecipe.name}"]`,
        )
        ?.click();
    });

    const modal = document.querySelector<HTMLElement>(".recipe-switch-modal")!;
    const editor = modal.querySelector<HTMLElement>(".recipe-editor-dialog")!;
    expect(editor).not.toBeNull();
    expect(modal.textContent).toContain("Rename recipe");
    const nameInput = editor.querySelector<HTMLInputElement>("#recipe-name")!;
    const descInput = editor.querySelector<HTMLInputElement>(
      "#recipe-description",
    )!;
    expect(nameInput.value).toBe(bigSeedRecipe.name);
    expect(descInput.value).toBe(bigSeedRecipe.description);

    await harness.act(async () => {
      setNativeValue(nameInput, "Renamed portrait");
      setNativeValue(descInput, "Updated notes");
      button(editor, "Save changes").click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledWith(
      bigSeedRecipe.id,
      expect.objectContaining({
        name: "Renamed portrait",
        description: "Updated notes",
        workflow: "text-to-image",
        params: expect.objectContaining({
          steps: bigSeedRecipe.params.steps,
          seed: BigInt("1844674407370955161"),
        }),
      }),
    );
    expect(document.querySelector(".recipe-editor-dialog")).toBeNull();
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    harness.unmount();
  });

  it("deletes a selected recipe only after confirmation and keeps current parameters and prompt", async () => {
    const remove = vi.spyOn(api, "deleteRecipe").mockResolvedValue();
    const { harness } = await mount();
    await chooseRecipe(harness);
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Keep this composition",
      );
    });
    await openRecipePopover(harness);

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(`[aria-label="Delete ${RECIPE.name}"]`)
        ?.click();
    });
    expect(remove).not.toHaveBeenCalled();
    expect(overlay().textContent).toContain(`Delete ${RECIPE.name}?`);
    expect(document.activeElement?.textContent).toContain("Cancel");
    await harness.act(async () => {
      button(overlay(), "Delete").click();
      await Promise.resolve();
    });

    expect(remove).toHaveBeenCalledWith(RECIPE.id);
    expect(
      harness.container.querySelector(".composer__topbar")?.textContent,
    ).not.toContain(RECIPE.name);
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("No recipe");
    await openSection(harness, "settings-generation");
    expect(
      harness.container.querySelector<HTMLInputElement>("#steps")?.value,
    ).toBe(String(RECIPE.params.steps));
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("Keep this composition");
    harness.unmount();
  });

  it("deletes a non-selected recipe after confirmation without changing the active recipe", async () => {
    const remove = vi.spyOn(api, "deleteRecipe").mockResolvedValue();
    const { harness } = await mount();
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");

    await openRecipePopover(harness);
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>(`[aria-label="Delete ${RECIPE.name}"]`)
        ?.click();
    });
    await harness.act(async () => {
      button(overlay(), "Delete").click();
      await Promise.resolve();
    });

    expect(remove).toHaveBeenCalledWith(RECIPE.id);
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    await openRecipePopover(harness);
    expect(
      harness.container.querySelector("#recipe-picker-popover")?.textContent,
    ).toContain("No saved recipes for this mode yet.");
    harness.unmount();
  });

  it("clears modified state after saving when the server normalizes fields", async () => {
    const update = vi.spyOn(api, "updateRecipe").mockResolvedValue({
      recipe: {
        ...RECIPE,
        params: {
          ...RECIPE.params,
          steps: 9,
          cfg: 1,
          negative_prompt: "text",
        },
      },
    });
    const { harness } = await mount();
    await chooseRecipe(harness);
    await openSection(harness, "settings-generation");
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Keep my prompt intact",
      );
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#steps")!,
        "9",
      );
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#cfg")!,
        "1.0",
      );
    });
    await openSection(harness, "settings-negative");
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>(
          "#negative-prompt",
        )!,
        "text   ",
      );
    });
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).not.toBeNull();

    await harness.act(async () => {
      quickSaveButton(harness).click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledTimes(1);
    expect(
      harness.container.querySelector(".recipe-picker__dirty-dot"),
    ).toBeNull();
    expect(quickSaveButton(harness).classList.contains("is-dirty")).toBe(false);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("Keep my prompt intact");
    expect(
      harness.container.querySelector<HTMLInputElement>("#cfg")?.value,
    ).toBe("1");
    harness.unmount();
  });

  it("expands a collapsed pipeline disclosure and focuses the invalid field on quick-save", async () => {
    const update = vi.spyOn(api, "updateRecipe").mockResolvedValue({
      recipe: RECIPE,
    });
    const { harness } = await mount();
    await chooseRecipe(harness);
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#seedvr2-settings-toggle")
        ?.click();
    });
    const seedvr2Seed =
      harness.container.querySelector<HTMLInputElement>("#seedvr2-seed")!;
    await harness.act(() => {
      setNativeValue(seedvr2Seed, "not-a-seed");
    });
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#seedvr2-settings-toggle")
        ?.click();
    });
    expect(
      harness.container
        .querySelector("#seedvr2-settings")
        ?.hasAttribute("hidden"),
    ).toBe(true);

    await harness.act(async () => {
      quickSaveButton(harness).click();
      await new Promise((resolve) => window.requestAnimationFrame(resolve));
    });

    expect(update).not.toHaveBeenCalled();
    expect(
      harness.container
        .querySelector("#seedvr2-settings")
        ?.hasAttribute("hidden"),
    ).toBe(false);
    const reopenedSeed =
      harness.container.querySelector<HTMLInputElement>("#seedvr2-seed");
    expect(reopenedSeed?.getAttribute("aria-invalid")).toBe("true");
    expect(document.activeElement).toBe(reopenedSeed);
    harness.unmount();
  });
});
