import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import { MAX_LORA_STRENGTH } from "../src/lib/generation";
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

async function mount(defaults: GenerationDefaults = DEFAULTS, expand = true) {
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
  if (expand) {
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });
  }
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
      "krea2-flux.safetensors",
      "turbo.safetensors",
    ]);
    expect(harness.container.textContent).not.toContain("Inherit");
    harness.unmount();
  });

});

describe("Composer LoRA stack", () => {
  it.each([-MAX_LORA_STRENGTH, -0.75, 0, MAX_LORA_STRENGTH])(
    "displays and submits a restored strength of %s without slider clamping",
    async (strength) => {
      const submit = vi.spyOn(api, "submitJob")
        .mockResolvedValue({ job: {} } as never);
      const loras = [{ name: "grain.safetensors", strength }];
      const harness = await mount({
        ...DEFAULTS,
        params: { ...DEFAULTS.params, loras },
      });
      const slider = rows(harness)[0]?.querySelector<HTMLInputElement>(
        'input[type="range"]',
      );

      expect(slider?.min).toBe(String(-MAX_LORA_STRENGTH));
      expect(slider?.max).toBe(String(MAX_LORA_STRENGTH));
      expect(slider?.value).toBe(String(strength));
      expect(rows(harness)[0]?.querySelector(".lora-row__strength")?.textContent)
        .toBe(strength.toFixed(2));
      await promptAndSubmit(harness);
      expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual(loras);
      harness.unmount();
    },
  );

  it("moves a positive adapter strength through zero into negative values", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    const slider = rows(harness)[0]?.querySelector<HTMLInputElement>(
      'input[type="range"]',
    );
    expect(slider).not.toBeNull();
    for (const strength of [0, -0.65]) {
      await harness.act(() => {
        if (slider) setNativeValue(slider, String(strength));
      });
      expect(rows(harness)[0]?.querySelector(".lora-row__strength")?.textContent)
        .toBe(strength.toFixed(2));
    }
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([
      { name: "grain.safetensors", strength: -0.65 },
    ]);
    harness.unmount();
  });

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

  it("uses guidance as the picker placeholder, not an empty adapter", async () => {
    const harness = await mount();
    const picker =
      harness.container.querySelector<HTMLButtonElement>("#lora-add");

    expect(picker?.textContent).toContain("Add a LoRA");
    await openMenu(harness, "lora-add");

    expect(menuOptions()).not.toContain("Add a LoRA…");
    expect(menuOptions()).toEqual(["skin.safetensors"]);
    expect(rows(harness)).toHaveLength(1);
    harness.unmount();
  });

  it("adds the first real adapter with the keyboard, never an empty row", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    await openMenu(harness, "lora-add");
    await harness.act(() => {
      harness.container.querySelector("#lora-add")?.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
      );
    });
    expect(rows(harness)).toHaveLength(2);
    expect(harness.container.querySelector("#lora-add")).toBeNull();
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([
      { name: "grain.safetensors", strength: 0.5 },
      { name: "skin.safetensors", strength: 0.5 },
    ]);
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

    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([]);
    harness.unmount();
  });
});

describe("Configuration sections", () => {
  it("starts with a model inspector and readable summaries for secondary controls", async () => {
    const harness = await mount(DEFAULTS, false);
    expect(harness.container.querySelector("#model")).not.toBeNull();
    expect(harness.container.querySelector("#negative-prompt")).toBeNull();
    expect(harness.container.querySelector("#settings-guidance-content")?.hasAttribute("hidden")).toBe(true);
    expect(harness.container.querySelector("#settings-guidance-heading")?.textContent)
      .toContain("CFG 1");
    expect(harness.container.querySelector("#settings-output-heading")?.textContent)
      .toContain("euler / simple");
    expect(harness.container.querySelector("#size-preset")?.textContent)
      .toContain("1:1");
    harness.unmount();
  });

  it("retains edits and submits them while every configuration section is collapsed", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    await harness.act(() => {
      const cfg = harness.container.querySelector<HTMLInputElement>("#cfg");
      const folder = harness.container.querySelector<HTMLInputElement>("#output-subdir");
      if (cfg) setNativeValue(cfg, "2");
      if (folder) setNativeValue(folder, "editorial");
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    expect(harness.container.querySelector("#cfg")).toBeNull();
    expect(harness.container.querySelector("#settings-guidance-heading")?.textContent)
      .toContain("CFG 2");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.cfg).toBe(2);
    expect(submit.mock.calls[0]?.[0]?.output?.subdir).toBe("editorial");
    expect(harness.container.querySelectorAll('.settings-section__toggle[aria-expanded="true"]'))
      .toHaveLength(0);
    harness.unmount();
  });

  it("reopens only the invalid section and focuses its field when submitting", async () => {
    const submit = vi.spyOn(api, "submitJob");
    const harness = await mount();
    await harness.act(() => {
      const cfg = harness.container.querySelector<HTMLInputElement>("#cfg");
      if (cfg) setNativeValue(cfg, "0");
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    await promptAndSubmit(harness);
    await harness.act(() => new Promise<void>((resolve) =>
      window.requestAnimationFrame(() => resolve()),
    ));
    expect(submit).not.toHaveBeenCalled();
    expect(harness.container.querySelector("#settings-guidance-content")?.hasAttribute("hidden"))
      .toBe(false);
    expect(harness.container.querySelectorAll('.settings-section__toggle[aria-expanded="true"]'))
      .toHaveLength(1);
    expect(document.activeElement?.id).toBe("cfg");
    harness.unmount();
  });

  it("restores defaults even when the affected controls are collapsed", async () => {
    const harness = await mount();
    await harness.act(() => {
      const cfg = harness.container.querySelector<HTMLInputElement>("#cfg");
      if (cfg) setNativeValue(cfg, "2");
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".composer__submit .text-button")?.click();
    });
    expect(harness.container.querySelector("#settings-guidance-heading")?.textContent)
      .toContain("CFG 1");
    expect(harness.container.querySelector("#cfg")).toBeNull();
    harness.unmount();
  });
});

describe("Composer layout", () => {
  it("keeps Generate directly after the prompt inside the editor column", async () => {
    const harness = await mount(DEFAULTS, false);
    const composer = harness.container.querySelector(".composer");
    const canvas = harness.container.querySelector(".composer__canvas");
    const prompt = harness.container.querySelector("#prompt");
    const action = harness.container.querySelector(".composer__footer");
    const generate = harness.container.querySelector(".button--generate");

    expect([...(composer?.children ?? [])].map((node) => node.className)).toEqual([
      "recipe-bar",
      "composer__canvas",
      "composer__rail",
    ]);
    expect(action?.parentElement).toBe(canvas);
    expect(action?.previousElementSibling).toBe(prompt?.closest(".field"));
    expect(action?.contains(generate)).toBe(true);
    expect(generate?.getAttribute("type")).toBe("submit");
    expect(harness.container.querySelector(".run-summary")).toBeNull();
    expect(harness.container.querySelector(".composer__defaults-note")).toBeNull();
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
  it("shows the complete suggestion without submitting it before editing", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    expect(input.placeholder).toBe("Artifacts, text, blur");
    expect(input.value).toBe("");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt).toBe("");
    harness.unmount();
  });

  it("prefills the suggestion on first focus and submits the editable value", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    await harness.act(() => input.focus());
    expect(input.value).toBe("Artifacts, text, blur");
    await harness.act(() => setNativeValue(input, `${input.value}, watermark`));
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt)
      .toBe("Artifacts, text, blur, watermark");
    harness.unmount();
  });

  it("does not refill a suggestion that the user deliberately clears", async () => {
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    await harness.act(() => input.focus());
    expect(input.value).toBe("Artifacts, text, blur");
    await harness.act(() => setNativeValue(input, ""));
    await harness.act(() => input.blur());
    await harness.act(() => input.focus());
    expect(input.value).toBe("");
    harness.unmount();
  });

  it("uses a single-line textbox without losing multiline negative concepts", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const negativePrompt = "text\n(watermark:1.2)\r\nblur";
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: negativePrompt },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt");
    await harness.act(() => input?.focus());
    expect(input?.tagName).toBe("INPUT");
    expect(input?.type).toBe("text");
    expect(input?.value).toBe("text, (watermark:1.2), blur");
    expect(harness.container.querySelector("textarea#negative-prompt")).toBeNull();
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt).toBe(negativePrompt);
    harness.unmount();
  });

  it("pastes multiline concepts with separators and keeps surrounding text", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "text, blur" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    const paste = new Event("paste", { bubbles: true, cancelable: true });
    Object.defineProperty(paste, "clipboardData", {
      value: { getData: () => "watermark\n(extra limbs:1.2)" },
    });
    await harness.act(() => {
      input.setSelectionRange(0, 4);
      input.dispatchEvent(paste);
    });
    expect(paste.defaultPrevented).toBe(true);
    expect(input.value).toBe("watermark, (extra limbs:1.2), blur");
    expect(input.selectionStart).toBe("watermark, (extra limbs:1.2)".length);
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt)
      .toBe("watermark, (extra limbs:1.2), blur");
    harness.unmount();
  });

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
