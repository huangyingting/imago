import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import type {
  GenerationDefaults,
  GenerationTemplate,
} from "../src/types/api";
import { CreateView } from "../src/views/CreateView";
import { overlay, render, type RenderHarness } from "./harness";

const DEFAULTS: GenerationDefaults = {
  params: {
    seed: 1,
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
    loras: [{ name: "grain.safetensors", strength: -0.4 }],
  },
  output: { subdir: "campaign/portraits" },
  created_at: "2026-09-01T00:00:00Z",
  updated_at: "2026-09-01T00:00:00Z",
};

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
  templates: GenerationTemplate[] = [RECIPE],
  onNotify = vi.fn(),
) {
  vi.spyOn(api, "defaults").mockResolvedValue(DEFAULTS);
  vi.spyOn(api, "templates").mockResolvedValue({
    templates,
    total: templates.length,
  });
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

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Studio generation recipes", () => {
  it("edits the name in the toolbar, reveals description on demand, and cancels with Escape", async () => {
    const create = vi.spyOn(api, "createTemplate");
    const { harness } = await mount([]);
    await harness.act(() => { button(harness.container, "Save as").click(); });
    const editor = harness.container.querySelector<HTMLElement>(".recipe-bar__editor")!;
    const name = editor.querySelector<HTMLInputElement>("#recipe-name")!;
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
    expect(
      harness.container.querySelector<HTMLInputElement>("#output-subdir")
        ?.value,
    ).toBe("campaign/portraits");
    expect(harness.container.textContent).toContain("grain");
    expect(
      harness.container.querySelector<HTMLInputElement>(".lora-row .slider")?.value,
    ).toBe("-0.4");
    expect(harness.container.textContent).toContain("Saved");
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

  it("updates a modified recipe without asking for its name again", async () => {
    const update = vi.spyOn(api, "updateTemplate").mockResolvedValue({
      template: { ...RECIPE, params: { ...RECIPE.params, steps: 11 } },
    });
    const { harness } = await mount();
    await chooseRecipe(harness);

    await harness.act(async () => {
      setNativeValue(
        harness.container.querySelector<HTMLInputElement>("#steps")!,
        "11",
      );
    });
    expect(harness.container.textContent).toContain("Modified");
    await harness.act(async () => {
      button(harness.container, "Update").click();
      await Promise.resolve();
    });

    expect(update).toHaveBeenCalledWith(
      RECIPE.id,
      expect.objectContaining({
        name: RECIPE.name,
        params: expect.objectContaining({ steps: 11, loras: RECIPE.params.loras }),
      }),
    );
    harness.unmount();
  });

  it("makes the current settings durable only after confirmation", async () => {
    const apply = vi.spyOn(api, "applyDefaults").mockResolvedValue({
      ...DEFAULTS,
      backup: "/data/krea2/krea2pipe.toml.bak.test",
    });
    const { harness } = await mount();

    await chooseRecipe(harness);
    await harness.act(async () => {
      button(harness.container, "Make default").click();
    });
    expect(apply).not.toHaveBeenCalled();
    expect(harness.container.textContent).toContain(
      "every future render",
    );
    await harness.act(async () => {
      button(harness.container, "Apply").click();
      await Promise.resolve();
    });

    expect(apply).toHaveBeenCalledWith(
      expect.objectContaining({
        params: expect.objectContaining({
          width: 1376,
          model: "portrait.safetensors",
          loras: RECIPE.params.loras,
        }),
      }),
    );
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
