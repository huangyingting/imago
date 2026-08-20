import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import type { ComposerOptions, GenerationDefaults } from "../src/types/api";
import { CreateView } from "../src/views/CreateView";
import { render, type RenderHarness } from "./harness";

const OPTIONS: ComposerOptions = {
  sizes: [
    {
      ratio: "1:1",
      label: "Square",
      width: 2048,
      height: 2048,
      orientation: "square",
    },
  ],
  models: ["krea2-flux.safetensors", "turbo.safetensors"],
  loras: ["grain.safetensors", "skin.safetensors"],
};

const DEFAULTS: GenerationDefaults = {
  params: {
    seed: 12_345,
    width: 2048,
    height: 2048,
    steps: 8,
    model: "krea2-flux.safetensors",
    negative_prompt: "blurry",
    negative_guidance_strength: 0,
    negative_guidance_steps: 5,
    cfg: 1,
    sampler: "euler",
    scheduler: "simple",
    anatomy_review: false,
    loras: [{ name: "grain.safetensors", strength: 0.5 }],
  },
  output: { subdir: "" },
  options: OPTIONS,
};

async function mount(defaults: GenerationDefaults = DEFAULTS) {
  vi.spyOn(api, "defaults").mockResolvedValue(defaults);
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
  });
  await harness.act(async () => {
    harness.container
      .querySelector<HTMLButtonElement>(".advanced__toggle")
      ?.click();
  });
  return harness;
}

function menuOptions() {
  return [...document.querySelectorAll(".select__option")].map(
    (node) => node.textContent ?? "",
  );
}

async function openMenu(harness: RenderHarness, id: string) {
  await harness.act(async () => {
    harness.container.querySelector<HTMLButtonElement>(`#${id}`)?.click();
  });
}

async function chooseOption(harness: RenderHarness, text: string) {
  await harness.act(async () => {
    [...document.querySelectorAll<HTMLElement>(".select__option")]
      .find((node) => node.textContent?.includes(text))
      ?.click();
  });
}

function setNativeValue(
  node: HTMLInputElement | HTMLTextAreaElement,
  value: string,
) {
  const setter = Object.getOwnPropertyDescriptor(
    node instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype,
    "value",
  )?.set;
  setter?.call(node, value);
  node.dispatchEvent(new Event("input", { bubbles: true }));
}

async function promptAndSubmit(harness: RenderHarness) {
  const prompt = harness.container.querySelector<HTMLTextAreaElement>(
    "textarea#prompt",
  );
  await harness.act(async () => {
    if (prompt) setNativeValue(prompt, "a quiet street");
  });
  await harness.act(async () => {
    harness.container
      .querySelector<HTMLButtonElement>(".button--generate")
      ?.click();
    await Promise.resolve();
  });
}

function rows(harness: RenderHarness) {
  return [...harness.container.querySelectorAll(".lora-row")];
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Composer model selection", () => {
  it("offers the checkpoints the service actually has", async () => {
    const harness = await mount();

    await openMenu(harness, "model");

    expect(menuOptions()).toEqual([
      "Inherit active checkpoint",
      "krea2-flux.safetensors",
      "turbo.safetensors",
    ]);
    harness.unmount();
  });

  it("keeps a checkpoint the library no longer lists selectable", async () => {
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, model: "retired.safetensors" },
    });

    await openMenu(harness, "model");

    expect(menuOptions().join("|")).toContain("retired.safetensors");
    harness.unmount();
  });
});

describe("Composer LoRA stack", () => {
  it("opens on the stack the service is configured with", async () => {
    const harness = await mount();

    expect(rows(harness)).toHaveLength(1);
    expect(rows(harness)[0]?.textContent).toContain("grain");
    expect(rows(harness)[0]?.textContent).toContain("0.50");
    harness.unmount();
  });

  it("blends several adapters with independent strengths", async () => {
    const harness = await mount();

    await openMenu(harness, "lora-add");
    await chooseOption(harness, "skin");

    expect(rows(harness)).toHaveLength(2);

    const slider = rows(harness)[1]?.querySelector<HTMLInputElement>(
      'input[type="range"]',
    );
    expect(slider).not.toBeNull();
    await harness.act(async () => {
      if (slider) setNativeValue(slider, "1.2");
    });

    expect(rows(harness)[1]?.textContent).toContain("1.20");
    expect(rows(harness)[0]?.textContent).toContain("0.50");
    harness.unmount();
  });

  it("submits the stack it is showing", async () => {
    const submit = vi
      .spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    await promptAndSubmit(harness);

    expect(submit).toHaveBeenCalledTimes(1);
    const payload = submit.mock.calls[0]?.[0];
    expect(payload?.params?.loras).toEqual([
      { name: "grain.safetensors", strength: 0.5 },
    ]);
    // The seed is never offered, so every job explicitly draws a fresh one.
    expect(payload?.params?.seed).toBe("random");
    expect(payload?.params?.steps).toBe(8);
    harness.unmount();
  });

  it("removes an adapter and submits the emptied stack", async () => {
    const submit = vi
      .spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(
          '[aria-label="Remove grain.safetensors"]',
        )
        ?.click();
    });

    expect(rows(harness)).toHaveLength(0);

    await promptAndSubmit(harness);

    // An explicit empty stack turns every adapter off rather than inheriting.
    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([]);
    harness.unmount();
  });

  it("inherits the stack when the service does not report one", async () => {
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, loras: undefined },
    });

    expect(rows(harness)).toHaveLength(0);
    expect(harness.container.textContent).toContain("Inheriting the adapters");
    harness.unmount();
  });
});

describe("Composer rail density", () => {
  it("keeps guidance out of the rail until it is asked for", async () => {
    const harness = await mount();

    // A standing line of prose under every control costs more rail than the
    // guidance is worth, so hints move to the label affordance.
    expect(harness.container.querySelectorAll("p.field__hint")).toHaveLength(0);
    expect(
      harness.container.querySelectorAll(".field__info").length,
    ).toBeGreaterThan(0);
    harness.unmount();
  });

  it("still describes every hinted control to assistive technology", async () => {
    const harness = await mount();

    const steps = harness.container.querySelector<HTMLInputElement>("#steps");
    const describedBy = steps?.getAttribute("aria-describedby");

    expect(describedBy).toBe("steps-hint");
    const hint = harness.container.querySelector(`#${describedBy}`);
    expect(hint?.className).toContain("sr-only");
    expect(hint?.textContent).toContain("tuned default");
    harness.unmount();
  });

  it("lays short controls out as aligned inspector rows", async () => {
    const harness = await mount();

    const inline = [...harness.container.querySelectorAll(".field--inline")].map(
      (node) => node.querySelector("label")?.textContent,
    );

    // Stacking a label above every control cost twice the rail and left the
    // controls on ragged edges whenever a label wrapped.
    expect(inline).toEqual([
      "Framing",
      "Model",
      "CFG",
      "Strength",
      "Lead steps",
      "Sampler",
      "Scheduler",
      "Anatomy review",
      "Output folder",
    ]);
    // The slider and the free-text areas keep the full rail width.
    for (const id of ["steps", "negative-prompt"]) {
      expect(
        harness.container
          .querySelector(`#${id}`)
          ?.closest(".field")
          ?.classList.contains("field--inline"),
        id,
      ).toBe(false);
    }
    harness.unmount();
  });

  it("names the guidance fields without repeating their legend", async () => {
    const harness = await mount();

    const group = harness.container.querySelector("fieldset.control-group");
    const labels = [...(group?.querySelectorAll("label") ?? [])].map(
      (node) => node.textContent,
    );

    expect(labels).toEqual(["Prompt", "CFG", "Strength", "Lead steps"]);
    harness.unmount();
  });
});

describe("Composer negative prompt group", () => {
  it("keeps the negative prompt and its guidance in one group", async () => {
    const harness = await mount();

    const group = harness.container.querySelector("fieldset.control-group");

    expect(group?.querySelector("legend")?.textContent).toBe(
      "Negative prompt",
    );
    for (const id of [
      "negative-prompt",
      "cfg",
      "negative-guidance-strength",
      "negative-guidance-steps",
    ]) {
      expect(group?.querySelector(`#${id}`), id).not.toBeNull();
    }
    harness.unmount();
  });
});
