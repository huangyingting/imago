import { describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import type { GenerationDefaults } from "../src/types/api";
import { CreateView } from "../src/views/CreateView";
import { render } from "./harness";

const DEFAULTS: GenerationDefaults = {
  params: {
    seed: 12_345,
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
    anatomy_review: false,
  },
  output: { subdir: "" },
};

function view() {
  return (
    <CreateView
      status={null}
      statusError={null}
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

async function mount(resolve: () => Promise<GenerationDefaults>) {
  vi.spyOn(api, "defaults").mockImplementation(resolve);
  const harness = render(view());
  await harness.act(async () => {
    await Promise.resolve();
  });
  return harness;
}

describe("CreateView defaults", () => {
  it("fills the form with the values the service would have used", async () => {
    const harness = await mount(async () => DEFAULTS);

    expect(field<HTMLInputElement>(harness.container, "width").value).toBe(
      "2048",
    );
    expect(field<HTMLInputElement>(harness.container, "height").value).toBe(
      "2048",
    );
    expect(field<HTMLInputElement>(harness.container, "steps").value).toBe("28");

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });
    expect(field(harness.container, "sampler").textContent).toContain("euler");
    expect(field(harness.container, "scheduler").textContent).toContain(
      "simple",
    );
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

  it("keeps the seed on random so every job draws a fresh one", async () => {
    const harness = await mount(async () => DEFAULTS);

    expect(field<HTMLInputElement>(harness.container, "seed").value).toBe(
      "random",
    );
    harness.unmount();
  });

  it("shows the service dimensions as the default size preset", async () => {
    const harness = await mount(async () => DEFAULTS);

    const preset = field(harness.container, "size-preset");
    expect(preset.textContent).toContain("Service default");
    await harness.act(async () => {
      (preset as HTMLButtonElement).click();
    });
    // The menu is portalled to the body so no panel can clip it.
    const options = [...document.querySelectorAll(".select__option")].map(
      (node) => node.textContent,
    );
    expect(options[0]).toBe("Service default2048 × 2048");
    harness.unmount();
  });

  it("leaves the form blank when the service predates the endpoint", async () => {
    const harness = await mount(async () => {
      throw new Error("404 not found");
    });

    expect(field<HTMLInputElement>(harness.container, "width").value).toBe("");
    expect(field(harness.container, "size-preset").textContent).toContain(
      "Custom",
    );
    harness.unmount();
  });

  it("mirrors the service anatomy review switch", async () => {
    const harness = await mount(async () => ({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, anatomy_review: true },
    }));

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });

    const toggle = field<HTMLInputElement>(harness.container, "anatomy-review");
    expect(toggle.type).toBe("checkbox");
    expect(toggle.checked).toBe(true);
    harness.unmount();
  });

  it("leaves the anatomy review switch off when the service has it off", async () => {
    const harness = await mount(async () => DEFAULTS);

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });

    expect(
      field<HTMLInputElement>(harness.container, "anatomy-review").checked,
    ).toBe(false);
    harness.unmount();
  });

  it("does not render a native select anywhere in the composer", async () => {
    const harness = await mount(async () => DEFAULTS);

    expect(harness.container.querySelectorAll("select")).toHaveLength(0);
    expect(
      harness.container.querySelectorAll('[role="combobox"]').length,
    ).toBeGreaterThan(0);
    harness.unmount();
  });
});
