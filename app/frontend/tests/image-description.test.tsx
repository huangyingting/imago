import { imageTypeNames } from "../src/lib/imageDescription";
import { COMPOSER_LIMITS } from "./backendFixtures";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import type { PendingGenerationRemix } from "../src/lib/generation";
import { CreateView } from "../src/views/CreateView";
import { GENERATION_DEFAULTS, composerOptions } from "./backendFixtures";
import { render } from "./harness";

function view(remix: PendingGenerationRemix | null = null) {
  return (
    <CreateView
      status={null}
      statusError={null}
      remix={remix}
      onAccepted={() => {}}
      onNotify={() => {}}
    />
  );
}

function clipboardEvent(file?: File) {
  const event = new Event("paste", {
    bubbles: true,
    cancelable: true,
  });
  Object.defineProperty(event, "clipboardData", {
    value: {
      items: file
        ? {
            0: {
              type: file.type,
              getAsFile: () => file,
            },
            length: 1,
          }
        : { length: 0 },
      files: { length: 0 },
    },
  });
  return event;
}

beforeEach(() => {
  vi.spyOn(api, "defaults").mockRejectedValue(new Error("not available"));
  Object.defineProperty(URL, "createObjectURL", {
    configurable: true,
    value: vi.fn(() => "blob:preview"),
  });
  Object.defineProperty(URL, "revokeObjectURL", {
    configurable: true,
    value: vi.fn(),
  });
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("image description", () => {
  it("closes the dialog on Escape and restores focus without intercepting paste elsewhere", async () => {
    const describeImage = vi.spyOn(api, "describeImage");
    const harness = render(view());
    await harness.act(async () => { await Promise.resolve(); });
    const trigger = harness.container.querySelector<HTMLButtonElement>(".button--describe");
    await harness.act(() => { trigger?.click(); });
    expect(document.querySelector("#image-description")).not.toBeNull();
    expect(document.querySelector('[role="dialog"]')).not.toBeNull();
    expect(document.activeElement?.getAttribute("type")).toBe("file");
    const outsidePaste = clipboardEvent(new File(["pixels"], "outside.png", { type: "image/png" }));
    await harness.act(() => { document.dispatchEvent(outsidePaste); });
    expect(outsidePaste.defaultPrevented).toBe(false);
    expect(describeImage).not.toHaveBeenCalled();
    expect(document.body.classList.contains("modal-open")).toBe(true);
    await harness.act(() => {
      document.querySelector("#image-description")?.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    await harness.act(() => new Promise<void>((resolve) =>
      window.requestAnimationFrame(() => resolve()),
    ));
    expect(document.querySelector("#image-description")).toBeNull();
    expect(document.body.classList.contains("modal-open")).toBe(false);
    expect(document.activeElement).toBe(trigger);
    harness.unmount();
  });

  it("uploads a chosen image and uses the editable Qwen result as the prompt", async () => {
    const describeImage = vi.spyOn(api, "describeImage").mockResolvedValue({
      description:
        "A cobalt ceramic vessel on a weathered oak table, soft window light.",
      image: { width: 1024, height: 768 },
      model: "qwen3vl_4b_bf16.safetensors",
    });
    const harness = render(view());
    await harness.act(async () => {
      await Promise.resolve();
    });

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--describe")
        ?.click();
    });
    expect(
      document.querySelector("#image-description")?.textContent,
    ).toContain("Paste an image here");
    expect(document.querySelector('[role="dialog"]')).not.toBeNull();
    expect(document.body.classList.contains("modal-open")).toBe(true);

    const file = new File(["pixels"], "reference.png", {
      type: "image/png",
    });
    const picker = document.querySelector<HTMLInputElement>(
      '.image-description input[type="file"]',
    );
    if (!picker) {
      throw new Error("missing image picker");
    }
    Object.defineProperty(picker, "files", {
      configurable: true,
      value: [file],
    });
    await harness.act(async () => {
      picker.dispatchEvent(new Event("change", { bubbles: true }));
      await Promise.resolve();
    });

    expect(describeImage).toHaveBeenCalledWith(file, expect.any(AbortSignal));
    const result = document.querySelector<HTMLTextAreaElement>(
      "#image-description-result",
    );
    expect(result?.value).toContain("cobalt ceramic vessel");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("");

    await harness.act(async () => {
      [
        ...document.querySelectorAll<HTMLButtonElement>(
          ".image-description__footer button",
        ),
      ]
        .find((button) => button.textContent?.includes("Use as prompt"))
        ?.click();
    });

    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toContain("cobalt ceramic vessel");
    expect(document.querySelector("#image-description")).toBeNull();
    harness.unmount();
  });

  it("accepts an image pasted into the prompt without overwriting existing text", async () => {
    let resolveDescription:
      | ((value: Awaited<ReturnType<typeof api.describeImage>>) => void)
      | null = null;
    vi.spyOn(api, "describeImage").mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveDescription = resolve;
        }),
    );
    const harness = render(
      view({
        token: 1,
        source: "existing.png",
        values: { prompt: "Keep this prompt until I approve a replacement." },
      }),
    );
    await harness.act(async () => {
      await Promise.resolve();
    });
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "#prompt",
    );
    if (!prompt) {
      throw new Error("missing prompt");
    }
    const image = new File(["clipboard"], "clipboard.png", {
      type: "image/png",
    });
    const paste = clipboardEvent(image);

    await harness.act(async () => {
      prompt.dispatchEvent(paste);
    });

    expect(paste.defaultPrevented).toBe(true);
    expect(prompt.value).toBe(
      "Keep this prompt until I approve a replacement.",
    );
    expect(document.body.textContent).toContain(
      "Describing image",
    );
    expect(
      document.querySelector("#image-description")?.getAttribute("data-state"),
    ).toBe("loading");
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      ".button--describe",
    );
    expect(trigger?.textContent).toContain("Describe image");
    expect(trigger?.textContent).not.toContain("Describing");
    expect(trigger?.getAttribute("aria-busy")).toBe("true");

    await harness.act(async () => {
      resolveDescription?.({
        description: "A replacement prompt from the visible reference.",
        image: { width: 800, height: 600 },
        model: "qwen3vl_4b_bf16.safetensors",
      });
      await Promise.resolve();
    });

    expect(prompt.value).toBe(
      "Keep this prompt until I approve a replacement.",
    );
    expect(
      document.querySelector("#image-description")?.getAttribute("data-state"),
    ).toBe("result");
    expect(document.body.textContent).toContain("Replace prompt");
    harness.unmount();
  });

  it("leaves ordinary text paste alone and rejects unsupported image files", async () => {
    // The service publishes the image types it accepts with its defaults.
    vi.spyOn(api, "defaults").mockResolvedValue({
      ...GENERATION_DEFAULTS,
      options: composerOptions(),
    });
    const describeImage = vi.spyOn(api, "describeImage");
    const harness = render(view());
    await harness.act(async () => {
      await Promise.resolve();
    });
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "#prompt",
    );
    const textPaste = clipboardEvent();
    prompt?.dispatchEvent(textPaste);
    expect(textPaste.defaultPrevented).toBe(false);

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--describe")
        ?.click();
    });
    const picker = document.querySelector<HTMLInputElement>(
      '.image-description input[type="file"]',
    );
    const gif = new File(["gif"], "animated.gif", { type: "image/gif" });
    if (!picker) {
      throw new Error("missing image picker");
    }
    Object.defineProperty(picker, "files", {
      configurable: true,
      value: [gif],
    });
    await harness.act(async () => {
      picker.dispatchEvent(new Event("change", { bubbles: true }));
    });

    expect(document.body.textContent).toContain(
      `Choose an image in one of these formats: ${imageTypeNames(COMPOSER_LIMITS.image_upload_types)}.`,
    );
    expect(describeImage).not.toHaveBeenCalled();
    harness.unmount();
  });
});
