import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import type { GenerationDraft } from "../src/lib/generation";
import type {
  AppliedGenerationDefaults,
  GenerationDefaults,
  GenerationTemplate,
} from "../src/types/api";
import { CreateView } from "../src/views/CreateView";
import { overlay, render, type RenderHarness } from "./harness";

const DEFAULTS: GenerationDefaults = {
  default_recipe_id: "default",
  original_recipe_id: "default",
  prompt: "",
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
  output: {
    subdir: "",
    format: "jpg",
    root: "/data/krea2/jobs",
  },
  options: {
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
    loras: ["grain.safetensors"],
    identity_edit: {
      available: true,
      sizes: [
        {
          ratio: "1:1",
          label: "Square",
          width: 1408,
          height: 1408,
          orientation: "square",
        },
        {
          ratio: "2:3",
          label: "Portrait",
          width: 928,
          height: 1408,
          orientation: "portrait",
        },
      ],
      max_upload_bytes: 20 * 1024 * 1024,
    },
  },
};

const RECIPE: GenerationTemplate = {
  id: "portrait",
  name: "Editorial portrait",
  description: "Warm portrait setup",
  prompt: "A warm editorial portrait",
  params: {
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
    anatomy_review: true,
    loras: [{ name: "grain.safetensors", strength: -0.4, triggers: [] }],
  },
  output: { subdir: "campaign/portraits" },
  created_at: "2026-09-01T00:00:00Z",
  updated_at: "2026-09-01T00:00:00Z",
};

const DEFAULT_RECIPE: GenerationTemplate = {
  id: "default",
  name: "Default",
  description: "",
  prompt: DEFAULTS.prompt,
  params: {
    ...DEFAULTS.params,
    seed: DEFAULTS.params.seed,
  },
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
      loras: [VOYESPY_PATH],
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
          compatibility: { base_models: ["krea2"] },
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
  templates: GenerationTemplate[] = [DEFAULT_RECIPE, RECIPE],
  onNotify = vi.fn(),
  defaults: GenerationDefaults = DEFAULTS,
  draft: GenerationDraft | null = null,
) {
  const storedTemplates = templates.some(
    (template) => template.id === defaults.original_recipe_id,
  )
    ? templates
    : [DEFAULT_RECIPE, ...templates];
  vi.spyOn(api, "defaults").mockResolvedValue(defaults);
  if (!vi.isMockFunction(api.identityReferences)) {
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
  }
  vi.spyOn(api, "templates").mockResolvedValue({
    templates: storedTemplates,
    total: storedTemplates.length,
    default_recipe_id: defaults.default_recipe_id,
    original_recipe_id: defaults.original_recipe_id,
  });
  const harness = render(
    <CreateView
      status={null}
      statusError={null}
      draft={draft}
      onAccepted={() => {}}
      onNotify={onNotify}
    />,
  );
  await harness.act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
  return { harness, onNotify };
}

async function chooseRecipe(harness: RenderHarness) {
  await harness.act(async () => {
    harness.container
      .querySelector<HTMLButtonElement>("#generation-recipe")
      ?.click();
  });
  await harness.act(async () => {
    [...overlay().querySelectorAll<HTMLButtonElement>(".select__option")]
      .find((item) => item.textContent?.includes(RECIPE.name))
      ?.click();
  });
}

async function chooseOriginalRecipe(harness: RenderHarness) {
  await harness.act(async () => {
    harness.container
      .querySelector<HTMLButtonElement>("#generation-recipe")
      ?.click();
  });
  await harness.act(async () => {
    [...overlay().querySelectorAll<HTMLButtonElement>(".select__option")]
      .find((item) => item.textContent?.includes("Original"))
      ?.click();
  });
}

async function openSection(harness: RenderHarness, id: string) {
  const toggle = harness.container.querySelector<HTMLButtonElement>(
    `#${id}-heading button`,
  );
  if (toggle?.getAttribute("aria-expanded") === "false") {
    await harness.act(() => toggle.click());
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

describe("Studio generation recipes", () => {
  it("starts on the immutable Original recipe when it is the default", async () => {
    const { harness } = await mount();

    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).not.toContain("Default");
    expect(harness.container.querySelector(".recipe-bar__state")?.textContent)
      .toContain("Default");
    expect(button(harness.container, "Save as")).not.toBeNull();
    expect(
      [...harness.container.querySelectorAll("button")].some(
        (candidate) => candidate.textContent?.trim() === "Set as default",
      ),
    ).toBe(false);
    expect(
      harness.container.querySelector('[aria-label="Delete Original"]'),
    ).toBeNull();
    harness.unmount();
  });

  it("keeps a fixed default seed when the recipe catalog fails to load", async () => {
    const fixedDefaults: GenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: RECIPE.id,
      prompt: RECIPE.prompt,
      params: { ...RECIPE.params, seed: 777 },
      output: {
        ...DEFAULTS.output,
        ...RECIPE.output,
        format: RECIPE.output.format ?? DEFAULTS.output.format,
      },
    };
    const onNotify = vi.fn();
    vi.spyOn(api, "defaults").mockResolvedValue(fixedDefaults);
    vi.spyOn(api, "templates").mockRejectedValue(
      new Error("Recipe catalog unavailable"),
    );
    const harness = render(
      <CreateView
        status={null}
        statusError={null}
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
        key: "studio:templates",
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
    const templates = vi.spyOn(api, "templates").mockResolvedValue({
      templates: [DEFAULT_RECIPE, RECIPE],
      total: 2,
      default_recipe_id: DEFAULTS.default_recipe_id,
      original_recipe_id: DEFAULTS.original_recipe_id,
    });
    const harness = render(
      <CreateView
        status={null}
        statusError={null}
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
    expect(button(harness.container, "Save as").disabled).toBe(true);

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>('.language-switch [lang="zh"]')
        ?.click();
    });
    expect(defaults).toHaveBeenCalledTimes(1);
    expect(templates).toHaveBeenCalledTimes(1);

    pendingDefaults.resolve(DEFAULTS);
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector<HTMLButtonElement>("#generation-recipe")
        ?.disabled,
    ).toBe(false);
    await chooseRecipe(harness);
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(RECIPE.name);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(RECIPE.prompt);
    harness.unmount();
  });

  it("keeps working-copy state outside the saved recipe menu", async () => {
    const { harness } = await mount();
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      "#generation-recipe",
    )!;

    await harness.act(() => trigger.click());
    const menuText = [
      ...overlay().querySelectorAll<HTMLButtonElement>(".select__option"),
    ].map((option) => option.textContent);
    expect(menuText.some((text) => text?.includes("Original"))).toBe(true);
    expect(menuText.some((text) => text?.includes("Default"))).toBe(false);
    expect(menuText.some((text) => text?.includes(RECIPE.name))).toBe(true);
    expect(menuText.some((text) => text?.includes("Custom settings"))).toBe(
      false,
    );
    expect(menuText.some((text) => text?.includes("Temporary"))).toBe(false);
    await harness.act(() => trigger.click());

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "A modified working copy",
      );
    });

    expect(trigger.textContent).toContain("Original");
    expect(harness.container.querySelector(".recipe-bar__state.is-dirty")?.textContent)
      .toContain("Modified");
    await harness.act(() =>
      button(harness.container, "Discard changes").click(),
    );
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(DEFAULTS.prompt);
    expect(trigger.textContent).toContain("Original");
    expect(harness.container.querySelector(".recipe-bar__state")?.textContent)
      .toContain("Default");
    harness.unmount();
  });

  it("shows restored settings as temporary without adding a pseudo-recipe", async () => {
    const { harness } = await mount(
      undefined,
      vi.fn(),
      DEFAULTS,
      {
        values: { prompt: "An unmatched restored composition" },
        templateId: "",
      },
    );
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      "#generation-recipe",
    )!;

    expect(trigger.textContent).toContain("Choose recipe");
    expect(harness.container.querySelector(".recipe-bar__state")?.textContent)
      .toContain("Temporary");
    await harness.act(() => trigger.click());
    const menuText = [
      ...overlay().querySelectorAll<HTMLButtonElement>(".select__option"),
    ].map((option) => option.textContent);
    expect(menuText.some((text) => text?.includes("Custom settings"))).toBe(
      false,
    );
    expect(menuText.some((text) => text?.includes("Temporary"))).toBe(false);
    expect(menuText.some((text) => text?.includes("Original"))).toBe(true);
    harness.unmount();
  });

  it("edits the name in the toolbar, reveals description on demand, and cancels with Escape", async () => {
    const create = vi.spyOn(api, "createTemplate");
    const { harness } = await mount([]);
    await harness.act(() => { button(harness.container, "Save as").click(); });
    const editor = harness.container.querySelector<HTMLElement>(".recipe-bar__editor")!;
    const name = editor.querySelector<HTMLInputElement>("#recipe-name")!;
    expect(name.value).toBe("Original copy");
    expect(document.activeElement).toBe(name);
    expect(harness.container.querySelector("#generation-recipe")).toBeNull();
    expect(harness.container.querySelector(".recipe-bar__actions")).toBeNull();
    expect(editor.querySelector("#recipe-description")).toBeNull();
    await harness.act(() => { button(editor, "Description").click(); });
    await harness.act(() => {
      setNativeValue(editor.querySelector<HTMLInputElement>("#recipe-description")!, "Film grain setup");
      button(editor, "Description").click();
    });
    await harness.act(() => { button(editor, "Description").click(); });
    expect(editor.querySelector<HTMLInputElement>("#recipe-description")?.value).toBe("Film grain setup");
    await harness.act(() => {
      name.dispatchEvent(new KeyboardEvent("keydown", {
        key: "Escape", isComposing: true, bubbles: true,
      }));
    });
    expect(harness.container.querySelector(".recipe-bar__editor")).toBe(editor);
    await harness.act(() => {
      name.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(harness.container.querySelector(".recipe-bar__editor")).toBeNull();
    expect(document.activeElement).toBe(button(harness.container, "Save as"));
    expect(create).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("keeps the name and description after a failed save so it can be retried", async () => {
    vi.spyOn(api, "createTemplate").mockRejectedValue(new Error("Name already exists"));
    const { harness } = await mount();
    await chooseRecipe(harness);
    await harness.act(() => { button(harness.container, "Save as").click(); });
    expect(harness.container.querySelector<HTMLInputElement>("#recipe-description")?.value)
      .toBe(RECIPE.description);
    await harness.act(() => { button(harness.container, "Save recipe").click(); });
    expect(harness.container.querySelector("#recipe-save-error")?.textContent).toBe("Name already exists");
    expect(harness.container.querySelector<HTMLInputElement>("#recipe-name")?.value)
      .toBe(`${RECIPE.name} copy`);
    expect(harness.container.querySelector<HTMLInputElement>("#recipe-description")?.value)
      .toBe(RECIPE.description);
    harness.unmount();
  });

  it("restores the prompt and every setting from one compact selector", async () => {
    const { harness } = await mount();

    await chooseRecipe(harness);
    await harness.act(async () => {
      button(harness.container, "Expand all").click();
    });

    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(RECIPE.prompt);
    expect(harness.container.querySelector("#size-preset")?.textContent).toContain(
      "2:3",
    );
    expect(
      harness.container.querySelector<HTMLInputElement>("#steps")?.value,
    ).toBe("10");
    expect(harness.container.querySelector("#model")?.textContent).toContain(
      "portrait",
    );
    expect(harness.container.querySelector("#output-subdir")).toBeNull();
    expect(harness.container.textContent).not.toContain("campaign/portraits");
    expect(harness.container.textContent).toContain("grain");
    expect(
      harness.container.querySelector<HTMLInputElement>(".lora-row .slider")?.value,
    ).toBe("-0.4");
    expect(harness.container.querySelector(".recipe-bar__state")).toBeNull();
    harness.unmount();
  });

  it("restores Original after starting from another default recipe", async () => {
    const pinnedRecipe: GenerationTemplate = {
      ...RECIPE,
      params: { ...RECIPE.params, seed: 777 },
    };
    const activeDefaults: GenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: pinnedRecipe.id,
      prompt: pinnedRecipe.prompt,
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

    await chooseOriginalRecipe(harness);

    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(DEFAULTS.prompt);
    expect(harness.container.querySelector("#model")?.textContent)
      .toContain("base");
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
        templateId: DEFAULTS.default_recipe_id,
      },
    );

    await chooseRecipe(harness);
    await chooseOriginalRecipe(harness);
    await harness.act(() => {
      button(harness.container, "Expand all").click();
    });
    expect(harness.container.querySelector(".seed-note")?.textContent)
      .toContain("987654321");

    await harness.act(() => {
      button(harness.container, "Randomize").click();
    });
    await chooseRecipe(harness);
    await chooseOriginalRecipe(harness);

    expect(harness.container.querySelector(".seed-note")).toBeNull();
    harness.unmount();
  });

  it("asks before discarding a modified recipe during a switch", async () => {
    const { harness } = await mount();

    await chooseRecipe(harness);
    await openSection(harness, "settings-upscale");
    expect(harness.container.querySelector("#size-preset")?.textContent)
      .toContain("2:3");

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "An unsaved portrait change",
      );
    });
    await chooseOriginalRecipe(harness);
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(RECIPE.name);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("An unsaved portrait change");
    expect(harness.container.textContent).toContain(
      `Save changes to ${RECIPE.name} before switching to Original?`,
    );

    await harness.act(() => button(harness.container, "Cancel").click());
    await harness.act(() => new Promise<void>((resolve) =>
      window.requestAnimationFrame(() => resolve()),
    ));
    expect(document.activeElement?.id).toBe("generation-recipe");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("An unsaved portrait change");

    await chooseOriginalRecipe(harness);
    await harness.act(() =>
      button(harness.container, "Discard & switch").click(),
    );
    expect(harness.container.querySelector("#size-preset")?.textContent)
      .toContain("1:1");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(harness.container.textContent).not.toContain("Reset settings");
    harness.unmount();
  });

  it("keeps newer edits instead of switching after an older save completes", async () => {
    const pendingUpdate = deferred<{
      template: GenerationTemplate;
    }>();
    vi.spyOn(api, "updateTemplate").mockReturnValue(pendingUpdate.promise);
    const { harness } = await mount();
    await chooseRecipe(harness);
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "The submitted change",
      );
    });
    await chooseOriginalRecipe(harness);
    await harness.act(() =>
      button(harness.container, "Save & switch").click(),
    );
    expect(button(harness.container, "Cancel").disabled).toBe(true);

    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "A newer unsaved change",
      );
    });
    await harness.act(async () => {
      pendingUpdate.resolve({
        template: { ...RECIPE, prompt: "The submitted change" },
      });
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(RECIPE.name);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("A newer unsaved change");
    expect(
      harness.container.querySelector(".recipe-bar__state.is-dirty")
        ?.textContent,
    ).toContain("Modified");
    expect(harness.container.textContent).toContain(
      `Save changes to ${RECIPE.name} before switching to Original?`,
    );
    harness.unmount();
  });

  it("saves an editable recipe before switching when requested", async () => {
    const update = vi.spyOn(api, "updateTemplate").mockResolvedValue({
      template: {
        ...RECIPE,
        prompt: "A saved portrait change",
      },
    });
    const { harness } = await mount();
    await chooseRecipe(harness);
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "A saved portrait change",
      );
    });

    await chooseOriginalRecipe(harness);
    await harness.act(async () => {
      button(harness.container, "Save & switch").click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledWith(
      RECIPE.id,
      expect.objectContaining({ prompt: "A saved portrait change" }),
    );
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(DEFAULTS.prompt);
    harness.unmount();
  });

  it("keeps newer Original edits on the saved copy before switching", async () => {
    const pendingCreate = deferred<{
      template: GenerationTemplate;
    }>();
    vi.spyOn(api, "createTemplate").mockReturnValue(pendingCreate.promise);
    const copy: GenerationTemplate = {
      ...DEFAULT_RECIPE,
      id: "original-copy",
      name: "Original copy",
      prompt: "The submitted Original change",
    };
    const { harness } = await mount();
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        copy.prompt,
      );
    });
    await chooseRecipe(harness);
    await harness.act(() =>
      button(harness.container, "Save copy & switch").click(),
    );
    await harness.act(() => button(harness.container, "Save recipe").click());
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "A newer Original change",
      );
    });
    await harness.act(async () => {
      pendingCreate.resolve({ template: copy });
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(copy.name);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("A newer Original change");
    expect(harness.container.textContent).toContain(
      `Save changes to ${copy.name} before switching to ${RECIPE.name}?`,
    );
    harness.unmount();
  });

  it("restores recipe focus after cancelling Save copy & switch", async () => {
    const { harness } = await mount();
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "An unsaved Original change",
      );
    });
    await chooseRecipe(harness);
    await harness.act(() =>
      button(harness.container, "Save copy & switch").click(),
    );
    await harness.act(() => button(harness.container, "Cancel").click());
    await harness.act(() => new Promise<void>((resolve) =>
      window.requestAnimationFrame(() => resolve()),
    ));

    expect(document.activeElement?.id).toBe("generation-recipe");
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(harness.container.querySelector("#recipe-name")).toBeNull();
    harness.unmount();
  });

  it("saves a copy of Original before switching when requested", async () => {
    const copy: GenerationTemplate = {
      ...DEFAULT_RECIPE,
      id: "original-copy",
      name: "Original copy",
      prompt: "A preserved Original change",
    };
    const create = vi.spyOn(api, "createTemplate").mockResolvedValue({
      template: copy,
    });
    const { harness } = await mount();
    await harness.act(() => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        copy.prompt,
      );
    });

    await chooseRecipe(harness);
    await harness.act(() =>
      button(harness.container, "Save copy & switch").click(),
    );
    expect(
      harness.container.querySelector<HTMLInputElement>("#recipe-name")?.value,
    ).toBe("Original copy");
    await harness.act(async () => {
      button(harness.container, "Save recipe").click();
      await Promise.resolve();
    });

    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "Original copy",
        prompt: copy.prompt,
      }),
    );
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(RECIPE.name);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(RECIPE.prompt);
    harness.unmount();
  });

  it("saves the effective recipe settings", async () => {
    const update = vi.spyOn(api, "updateTemplate").mockResolvedValue({
      template: {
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
    await harness.act(async () => {
      button(harness.container, "Save changes").click();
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
    expect(harness.container.querySelector(".recipe-bar__state")).toBeNull();
    expect(harness.container.textContent).not.toContain("Modified");
    harness.unmount();
  });

  it("saves the current canvas as a complete recipe", async () => {
    const create = vi.spyOn(api, "createTemplate").mockResolvedValue({
      template: { ...RECIPE, id: "new-recipe", name: "Campaign hero" },
    });
    const { harness } = await mount([]);

    await harness.act(async () => {
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "Campaign hero image",
      );
      button(harness.container, "Save as").click();
    });
    const editor =
      harness.container.querySelector<HTMLElement>(".recipe-bar__editor");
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
    expect(draft?.prompt).toBe("Campaign hero image");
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
    expect(harness.container.querySelector(".recipe-bar__editor")).toBeNull();
    harness.unmount();
  });

  it("persists the raw prompt and selected trigger bucket independently", async () => {
    const create = vi.spyOn(api, "createTemplate").mockResolvedValue({
      template: { ...RECIPE, id: "voyespy-window", name: "Window scene" },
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
      button(harness.container, "Save as").click();
    });
    const name = harness.container.querySelector<HTMLInputElement>(
      "#recipe-name",
    )!;
    await harness.act(async () => {
      setNativeValue(name, "Window scene");
      name.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
      );
      await Promise.resolve();
    });

    const draft = create.mock.calls[0]?.[0];
    expect(draft?.prompt).toBe("Editorial portrait");
    expect(draft?.params.loras).toEqual([
      { name: VOYESPY_PATH, strength: 1, triggers: [WINDOWSPY_TRIGGER] },
    ]);
    expect(draft?.params.loras[0]).not.toHaveProperty("trigger");
    harness.unmount();
  });

  it("restores a recipe's prompt and alternative trigger bucket separately", async () => {
    const persisted: GenerationTemplate = {
      ...RECIPE,
      id: "voyespy-window",
      name: "Window scene",
      prompt: "Editorial portrait",
      params: {
        ...DEFAULTS.params,
        seed: "random",
        loras: [{
          name: VOYESPY_PATH,
          strength: 1,
          triggers: [WINDOWSPY_TRIGGER],
        }],
      },
    };
    const { harness } = await mount(
      [persisted],
      vi.fn(),
      multiTriggerDefaults(),
    );

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#generation-recipe")
        ?.click();
    });
    await harness.act(() => {
      [...overlay().querySelectorAll<HTMLButtonElement>(".select__option")]
        .find((item) => item.textContent?.includes(persisted.name))
        ?.click();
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

  it("updates a modified recipe without asking for its name again", async () => {
    const update = vi.spyOn(api, "updateTemplate").mockResolvedValue({
      template: {
        ...RECIPE,
        output: { ...RECIPE.output, format: "webp" },
      },
    });
    const { harness } = await mount();
    await chooseRecipe(harness);
    await openSection(harness, "settings-delivery");

    await chooseSelectOption(harness, "output-format", "WEBP");
    expect(harness.container.textContent).toContain("Modified");
    await harness.act(async () => {
      button(harness.container, "Save changes").click();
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
    harness.unmount();
  });

  it("updates an editable default recipe while preserving its default role", async () => {
    const activeDefaults: GenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: RECIPE.id,
      prompt: RECIPE.prompt,
      params: RECIPE.params,
      output: {
        ...DEFAULTS.output,
        ...RECIPE.output,
        format: RECIPE.output.format ?? DEFAULTS.output.format,
      },
    };
    const update = vi.spyOn(api, "updateTemplate").mockResolvedValue({
      template: {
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
    expect(harness.container.querySelector(".recipe-bar__state")?.textContent)
      .toContain("Default");
    expect(harness.container.querySelector(".recipe-bar__state.is-dirty")?.textContent)
      .toContain("Modified");
    await harness.act(async () => {
      button(harness.container, "Save changes").click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledWith(
      RECIPE.id,
      expect.objectContaining({
        output: expect.objectContaining({ format: "webp" }),
      }),
    );
    expect(harness.container.querySelector(".recipe-bar__state")?.textContent)
      .toContain("Default");
    expect(harness.container.querySelector(".recipe-bar__state.is-dirty"))
      .toBeNull();
    harness.unmount();
  });

  it("selects a saved recipe as default only after confirmation", async () => {
    const setDefault = vi.spyOn(api, "setDefaultRecipe").mockResolvedValue({
      ...DEFAULTS,
      default_recipe_id: RECIPE.id,
      prompt: RECIPE.prompt,
      params: RECIPE.params,
      output: {
        ...DEFAULTS.output,
        ...RECIPE.output,
        format: RECIPE.output.format ?? DEFAULTS.output.format,
      },
    });
    const { harness } = await mount();

    await chooseRecipe(harness);
    await harness.act(async () => {
      button(harness.container, "Set as default").click();
    });
    expect(setDefault).not.toHaveBeenCalled();
    expect(harness.container.textContent).toContain(
      `Use ${RECIPE.name} for new renders?`,
    );
    await harness.act(async () => {
      button(harness.container, "Set default").click();
      await Promise.resolve();
    });

    expect(setDefault).toHaveBeenCalledWith(RECIPE.id);
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain(RECIPE.name);
    expect(harness.container.querySelector(".recipe-bar__state")?.textContent)
      .toContain("Default");
    harness.unmount();
  });

  it("keeps Original unchanged after another recipe becomes default", async () => {
    const appliedDefaults: AppliedGenerationDefaults = {
      ...DEFAULTS,
      default_recipe_id: RECIPE.id,
      params: {
        ...RECIPE.params,
      },
      output: {
        ...DEFAULTS.output,
        ...RECIPE.output,
        format: RECIPE.output.format ?? DEFAULTS.output.format,
      },
      prompt: RECIPE.prompt,
    };
    const setDefault = vi.spyOn(api, "setDefaultRecipe").mockResolvedValue(
      appliedDefaults,
    );
    const { harness } = await mount();
    await chooseRecipe(harness);
    await harness.act(() => {
      button(harness.container, "Set as default").click();
    });
    await harness.act(async () => {
      button(harness.container, "Set default").click();
      await Promise.resolve();
    });

    await chooseOriginalRecipe(harness);
    expect(setDefault).toHaveBeenCalledWith(RECIPE.id);
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe(DEFAULTS.prompt);
    expect(
      harness.container.querySelector("#generation-recipe")?.textContent,
    ).toContain("Original");
    expect(
      [...harness.container.querySelectorAll("button")].some(
        (candidate) => candidate.textContent?.trim() === "Save changes",
      ),
    ).toBe(false);
    expect(
      [...harness.container.querySelectorAll("button")].some(
        (candidate) => candidate.textContent?.trim() === "Set as default",
      ),
    ).toBe(true);
    expect(
      harness.container.querySelector('[aria-label="Delete Original"]'),
    ).toBeNull();
    expect(
      harness.container.querySelector(".recipe-bar__state"),
    ).toBeNull();
    await harness.act(() =>
      setNativeValue(
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!,
        "A temporary change",
      ),
    );
    expect(button(harness.container, "Discard changes")).not.toBeNull();
    expect(
      [...harness.container.querySelectorAll("button")].some(
        (candidate) => candidate.textContent?.trim() === "Save changes",
      ),
    ).toBe(false);
    harness.unmount();
  });

  it("deletes a selected recipe only after confirmation", async () => {
    const remove = vi.spyOn(api, "deleteTemplate").mockResolvedValue();
    const { harness } = await mount();
    await chooseRecipe(harness);

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(
          `[aria-label="Delete ${RECIPE.name}"]`,
        )
        ?.click();
    });
    expect(remove).not.toHaveBeenCalled();
    await harness.act(async () => {
      button(harness.container, "Delete").click();
      await Promise.resolve();
    });

    expect(remove).toHaveBeenCalledWith(RECIPE.id);
    expect(harness.container.textContent).not.toContain(RECIPE.name);
    harness.unmount();
  });
});
