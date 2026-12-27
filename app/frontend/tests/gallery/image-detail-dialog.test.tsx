import { GENERATION_DEFAULTS, composerOptions } from "../backendFixtures";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ImageDetailDrawer } from "../../src/components/ImageDetailDrawer";
import { api } from "../../src/lib/api";
import type { NotificationInput } from "../../src/hooks/useNotifications";
import type { GenerationData, ImageRecord, StudioWorkflowDefinition } from "../../src/types/api";
import { overlay, render, type RenderHarness } from "../harness";

const record: ImageRecord = {
  id: "abc123",
  revision: "rev-1",
  origin: "create",
  path: "/data/out/job/abc123.png",
  width: 2048,
  height: 2048,
  format: "png",
  size: 4_000_000,
  modified_at: "2026-08-19T12:00:00Z",
  urls: {
    image: "/v1/images/abc123",
    thumbnail: "/v1/images/abc123/thumbnail",
    generation_data: "/v1/images/abc123/generation-data",
  },
};

const metadata: GenerationData = {
  prompt: { positive: "A quiet harbour.", user: "A quiet harbour.", negative: "blurry" },
  base: { seed: 42, steps: 30, cfg: 1 },
  image: { width: 2048, height: 2048, stage: "seedvr2" },
};

function drawer(onNotify: (input: NotificationInput) => void = () => {}) {
  return (
    <ImageDetailDrawer
      image={record}
      onClose={() => {}}
      onDeleted={() => {}}
      onNotify={onNotify}
    />
  );
}

function panelText(_harness: RenderHarness) {
  return overlay().querySelector(".prompt-panel")?.textContent ?? "";
}

function buttonWithText(_harness: RenderHarness, text: string) {
  return [...overlay().querySelectorAll<HTMLButtonElement>("button")].find(
    (button) => button.textContent?.trim() === text,
  );
}

beforeEach(() => {
  vi.stubGlobal("scrollTo", () => {});
  Element.prototype.scrollTo ??= () => {};
  vi.spyOn(api, "generationData").mockResolvedValue(metadata);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("Image detail dialog", () => {
  it("copies the full path from the image information section", async () => {
    const written: string[] = [];
    const notices: NotificationInput[] = [];
    vi.stubGlobal("navigator", {
      clipboard: {
        writeText: (value: string) => {
          written.push(value);
          return Promise.resolve();
        },
      },
    });
    const harness = render(drawer((input) => notices.push(input)));
    await harness.act(async () => {
      await Promise.resolve();
    });

    const informationPanel = overlay().querySelector(".image-detail__drawer");
    const compactHeader = overlay().querySelector(".image-detail__head");
    const imageInformation = overlay().querySelector(
      ".image-information",
    );
    expect(overlay().querySelector(".image-detail__bar")).toBeNull();
    expect(imageInformation?.closest(".image-detail__stage")).toBeNull();
    expect(imageInformation?.closest(".image-detail__drawer")).toBe(
      informationPanel,
    );
    expect(compactHeader?.closest(".image-detail__drawer")).toBe(informationPanel);
    expect(
      imageInformation?.querySelector(".image-detail__path")?.textContent,
    ).toBe("abc123.png");
    expect(
      compactHeader?.querySelector(".image-detail__path"),
    ).toBeNull();
    expect(
      compactHeader?.querySelector('[aria-label="Hide details"]'),
    ).not.toBeNull();
    expect(
      overlay().querySelector(".image-detail__stage-hud")
        ?.querySelector('[aria-label="Close image detail"]'),
    ).not.toBeNull();
    expect(overlay().querySelector(".image-detail__controls")).toBeNull();
    const facts = [...imageInformation!.querySelectorAll("dt")].map(
      (term) => term.textContent,
    );
    expect(facts).toContain("File size");
    expect(facts).toContain("Modified");
    expect(facts).not.toContain("Stage");
    await harness.act(async () => {
      overlay()
        .querySelector<HTMLButtonElement>(".image-detail__info-toggle")
        ?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      overlay()
        .querySelector<HTMLButtonElement>(".image-detail__path")
        ?.click();
      await Promise.resolve();
    });

    expect(written).toEqual([record.path]);
    expect(notices[0]?.title).toBe("Path copied");
    harness.unmount();
  });

  it("shows Style Reference provenance and remixes only durable references", async () => {
    const ids = ["a".repeat(32), "b".repeat(32)];
    vi.mocked(api.generationData).mockResolvedValue({
      ...metadata,
      base: {
        ...metadata.base as Record<string, unknown>,
        references: {
          mode: "style",
          task: "style_reference",
          label: "Style Reference",
          images: Object.fromEntries(
            ids.map((id, index) => [`style-${index + 1}`, { id, sha256: `${id}-sha` }]),
          ),
        },
      },
    });
    const remix = vi.fn();
    let harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={() => {}}
        onDeleted={() => {}}
        onRemix={remix}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(overlay().textContent).toContain(
      "ConditioningStyle Reference · 2 references",
    );
    await harness.act(() => {
      overlay()
        .querySelector<HTMLButtonElement>('[aria-label="Remix in Studio"]')
        ?.click();
    });
    expect(remix).toHaveBeenCalledWith(
      expect.objectContaining({
        styleReference: {
          enabled: true,
          references: ids.map((id) => ({
            id,
            url: `/v1/identity-references/${id}`,
            thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
          })),
        },
      }),
    );
    harness.unmount();

    remix.mockClear();
    vi.mocked(api.generationData).mockResolvedValue({
      ...metadata,
      base: {
        ...metadata.base as Record<string, unknown>,
        references: {
          mode: "style",
          task: "style_reference",
          label: "Style Reference",
          images: { "style-1": { name: "reference.png", sha256: "sha" } },
        },
      },
    });
    harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={() => {}}
        onDeleted={() => {}}
        onRemix={remix}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(overlay().textContent).toContain(
      "ConditioningStyle Reference · 1 reference",
    );
    await harness.act(() => {
      overlay()
        .querySelector<HTMLButtonElement>('[aria-label="Remix in Studio"]')
        ?.click();
    });
    expect(remix).toHaveBeenCalledWith(
      expect.not.objectContaining({ styleReference: expect.anything() }),
    );
    harness.unmount();
  });

  it("keeps one prompt surface and switches between the two sources", async () => {
    vi.spyOn(api, "describeCatalogImage").mockResolvedValue({
      description: "A calm harbour at dawn.",
    } as Awaited<ReturnType<typeof api.describeCatalogImage>>);
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(overlay().querySelectorAll(".prompt-panel")).toHaveLength(1);
    expect(panelText(harness)).toContain("A quiet harbour.");
    expect(
      overlay().querySelector('[aria-label="Prompt source"]'),
    ).toBeNull();
    const promptPanel = overlay().querySelector<HTMLElement>(
      ".prompt-panel",
    );
    const informationPanel = overlay().querySelector<HTMLElement>(
      ".image-information",
    );
    const generationInfo = overlay().querySelector<HTMLElement>(
      ".image-information__group",
    );
    const rawPanel = overlay().querySelector<HTMLElement>(
      ".raw-metadata",
    );
    expect(generationInfo).not.toBeNull();
    expect(informationPanel).not.toBeNull();
    expect(promptPanel).not.toBeNull();
    expect(rawPanel).not.toBeNull();
    expect(
      overlay().querySelectorAll(".image-detail__section"),
    ).toHaveLength(3);
    expect(
      overlay().querySelectorAll(".image-detail__section-content"),
    ).toHaveLength(3);
    expect(generationInfo?.closest(".image-information")).toBe(informationPanel);
    expect(informationPanel?.classList).toContain("is-open");
    expect(promptPanel?.classList).toContain("is-open");
    expect(rawPanel?.classList).not.toContain("is-open");
    expect(
      promptPanel!.compareDocumentPosition(rawPanel!) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    const copyButton = promptPanel?.querySelector<HTMLButtonElement>(
      'button[aria-label="Copy"]',
    );
    expect(copyButton?.textContent?.trim()).toBe("");
    expect(copyButton?.closest(".prompt-panel__bar")).not.toBeNull();
    expect(
      promptPanel?.querySelectorAll('button[aria-label="Copy"]'),
    ).toHaveLength(1);
    await harness.act(async () => {
      rawPanel
        ?.querySelector<HTMLButtonElement>(".image-detail__section-head")
        ?.click();
      await Promise.resolve();
    });
    expect(rawPanel?.classList).toContain("is-open");
    expect(informationPanel?.classList).toContain("is-open");
    expect(promptPanel?.classList).toContain("is-open");

    await harness.act(async () => {
      copyButton?.click();
      await Promise.resolve();
    });
    expect(promptPanel?.classList).toContain("is-open");

    await harness.act(async () => {
      promptPanel
        ?.querySelector<HTMLButtonElement>(".prompt-panel__head")
        ?.click();
    });
    expect(promptPanel?.classList).not.toContain("is-open");

    await harness.act(async () => {
      overlay()
        .querySelector<HTMLButtonElement>('[aria-label="More actions"]')
        ?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      [...overlay().querySelectorAll<HTMLButtonElement>(".image-detail__more-item")]
        .find((button) => button.textContent?.includes("Describe this image"))
        ?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(
      overlay().querySelector<HTMLElement>(".image-detail")?.dataset.infoOpen,
    ).toBe("true");
    expect(promptPanel?.classList).toContain("is-open");
    expect(
      overlay().querySelector<HTMLTextAreaElement>(
        '[aria-label="Described prompt"]',
      )?.value,
    ).toBe("A calm harbour at dawn.");
    expect(panelText(harness)).not.toContain("A quiet harbour.");

    await harness.act(async () => {
      buttonWithText(harness, "Recorded")?.click();
      await Promise.resolve();
    });

    expect(panelText(harness)).toContain("A quiet harbour.");
    expect(
      overlay().querySelector('[aria-label="Described prompt"]'),
    ).toBeNull();
    harness.unmount();
  });

  it("keeps arrow keys inside editable prompt text", async () => {
    vi.spyOn(api, "describeCatalogImage").mockResolvedValue({
      description: "A calm harbour at dawn.",
    } as Awaited<ReturnType<typeof api.describeCatalogImage>>);
    const previous = vi.fn();
    const next = vi.fn();
    const harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
        onPrevious={previous}
        onNext={next}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
      overlay()
        .querySelector<HTMLButtonElement>('[aria-label="More actions"]')
        ?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      [...overlay().querySelectorAll<HTMLButtonElement>(".image-detail__more-item")]
        .find((button) => button.textContent?.includes("Describe this image"))
        ?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    const textarea = overlay().querySelector<HTMLTextAreaElement>(
      '[aria-label="Described prompt"]',
    )!;

    await harness.act(async () => {
      textarea.focus();
      textarea.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "ArrowRight",
          bubbles: true,
          cancelable: true,
        }),
      );
      textarea.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "PageDown",
          bubbles: true,
          cancelable: true,
        }),
      );
      textarea.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Delete",
          bubbles: true,
          cancelable: true,
        }),
      );
    });
    expect(next).not.toHaveBeenCalled();
    expect(overlay().querySelector(".image-delete-modal")).toBeNull();

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "ArrowRight",
          bubbles: true,
          cancelable: true,
        }),
      );
    });
    expect(next).toHaveBeenCalledOnce();
    harness.unmount();
  });

  it("supports page navigation and guarded keyboard deletion", async () => {
    const previous = vi.fn();
    const next = vi.fn();
    const harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
        onPrevious={previous}
        onNext={next}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "PageDown",
          bubbles: true,
          cancelable: true,
        }),
      );
      document.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "PageUp",
          bubbles: true,
          cancelable: true,
        }),
      );
    });
    expect(next).toHaveBeenCalledOnce();
    expect(previous).toHaveBeenCalledOnce();

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Delete",
          bubbles: true,
          cancelable: true,
        }),
      );
    });
    expect(overlay().querySelector(".image-delete-modal")).not.toBeNull();
    expect(document.activeElement?.textContent?.trim()).toBe("Cancel");
    harness.unmount();
  });

  it("allows retrying a failed full-resolution image load", async () => {
    const notify = vi.fn();
    const harness = render(drawer(notify));
    await harness.act(async () => {
      await Promise.resolve();
    });
    const loadButton = () => overlay().querySelector<HTMLButtonElement>(
      'button[aria-label^="Load full resolution"]',
    );

    await harness.act(async () => {
      loadButton()?.click();
    });
    expect(loadButton()?.disabled).toBe(true);
    expect(
      overlay().querySelector(".viewer__layer--full"),
    ).not.toBeNull();

    await harness.act(async () => {
      overlay().querySelector<HTMLImageElement>(".viewer__layer--full")
        ?.dispatchEvent(new Event("error", { bubbles: true }));
    });
    expect(loadButton()?.disabled).toBe(false);
    expect(loadButton()?.getAttribute("aria-busy")).toBe("false");
    expect(overlay().querySelector(".viewer__layer--full")).toBeNull();
    expect(notify).toHaveBeenCalledWith({
      tone: "error",
      title: "Could not load the full-resolution image",
    });

    await harness.act(async () => {
      loadButton()?.click();
    });
    expect(
      overlay().querySelector(".viewer__layer--full"),
    ).not.toBeNull();
    harness.unmount();
  });

  it("surfaces preview failures and can fall back to the original image", async () => {
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
    });

    await harness.act(async () => {
      overlay().querySelector<HTMLImageElement>(".viewer__layer--preview")
        ?.dispatchEvent(new Event("error", { bubbles: true }));
    });

    const alert = overlay().querySelector<HTMLElement>(".viewer__error");
    expect(alert?.getAttribute("role")).toBe("alert");
    expect(alert?.textContent).toContain("Could not load image preview");
    expect(overlay().querySelector(".viewer")?.getAttribute("aria-busy"))
      .toBe("false");

    await harness.act(async () => {
      alert?.querySelector<HTMLButtonElement>("button")?.click();
    });
    expect(overlay().querySelector(".viewer__layer--full")).not.toBeNull();

    await harness.act(async () => {
      overlay().querySelector<HTMLImageElement>(".viewer__layer--full")
        ?.dispatchEvent(new Event("load", { bubbles: true }));
    });
    expect(overlay().querySelector(".viewer__error")).toBeNull();
    harness.unmount();
  });

  it("opens deletion in a focused confirmation dialog", async () => {
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
    });

    await harness.act(async () => {
      overlay()
        .querySelector<HTMLButtonElement>('[aria-label="Delete image"]')
        ?.click();
      await Promise.resolve();
    });

    const confirmation =
      overlay().querySelector(".image-delete-modal");
    expect(confirmation).not.toBeNull();
    expect(confirmation?.closest(".image-detail__drawer")).toBeNull();
    expect(confirmation?.getAttribute("role")).toBe("dialog");
    expect(confirmation?.getAttribute("aria-modal")).toBe("true");
    expect(document.activeElement?.textContent?.trim()).toBe("Cancel");
    expect(overlay().querySelector(".image-detail__controls")).toBeNull();
    expect(
      overlay().querySelector(".image-delete-dialog .button--danger"),
    ).not.toBeNull();
    harness.unmount();
  });

  it("cancels deletion on Escape without closing the full-screen viewer", async () => {
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
      const deleteButton = overlay().querySelector<HTMLButtonElement>(
        '[aria-label="Delete image"]',
      );
      deleteButton?.focus();
      deleteButton?.click();
    });

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });

    expect(overlay().querySelector(".image-delete-modal")).toBeNull();
    expect(overlay().querySelector(".image-detail")).not.toBeNull();
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Delete image",
    );
    harness.unmount();
  });

  it("separates image facts from generation settings", async () => {
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
    });

    const labels = [
      ...overlay().querySelectorAll(
        ".image-information__facts--generation dt",
      ),
    ].map((node) => node.textContent);
    expect(labels).not.toContain("Dimensions");
    expect(labels).not.toContain("Rendered at");
    expect(overlay().querySelector(".file-facts")).toBeNull();
    const settings = overlay().querySelector<HTMLElement>(
      ".image-information__group",
    );
    expect(settings).not.toBeNull();
    expect(settings?.closest(".image-information")).not.toBeNull();
    expect(settings?.closest(".image-detail__section")?.classList).toContain(
      "is-open",
    );
    expect(
      overlay().querySelector(".image-detail__generation"),
    ).toBeNull();
    expect(labels).toContain("Seed");
    expect(labels).toContain("Steps");
    expect(
      [...(settings?.querySelectorAll("dd") ?? [])].map(
        (node) => node.textContent,
      ),
    ).toEqual(expect.arrayContaining(["42", "30"]));
    expect(settings?.querySelector(".raw-metadata")).toBeNull();
    const raw = overlay().querySelector<HTMLElement>(".raw-metadata");
    expect(raw).not.toBeNull();
    expect(raw?.classList).not.toContain("is-open");
    expect(raw?.parentElement?.classList).toContain("image-detail__scroll");
    harness.unmount();
  });

  it("merges a distinct render size into the file summary", async () => {
    vi.mocked(api.generationData).mockResolvedValue({
      ...metadata,
      image: { width: 1024, height: 1536 },
    });
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
    });

    const renderedFact = [
      ...overlay().querySelectorAll(
        ".image-information__facts:not(.image-information__facts--generation) .image-information__fact",
      ),
    ].find((node) => node.querySelector("dt")?.textContent === "Rendered at");
    expect(renderedFact?.querySelector("dd")?.textContent).toBe("1024 × 1536");
    expect(
      [
        ...overlay().querySelectorAll(
          ".image-information__facts--generation dt",
        ),
      ].map((node) => node.textContent),
    ).not.toContain("Rendered at");
    harness.unmount();
  });

  it("sends edits to the installed model for that edit mode", async () => {
    vi.spyOn(api, "cachedDefaults").mockReturnValue({
      ...GENERATION_DEFAULTS,
      options: composerOptions({
        workflows: [
          { id: "image-edit", label: "Image edit", canvas: "multi-reference-prompt", edit_mode: "instruction", models: ["edit/model-a.safetensors"], supports_finishing: true },
          { id: "remove-background", label: "Remove background", canvas: "single-source-cutout", edit_mode: "remove_background", models: ["cutout/model-b.safetensors"], supports_finishing: false },
        ] as unknown as StudioWorkflowDefinition[],
      }),
    });
    vi.spyOn(api, "uploadEditReference").mockResolvedValue({
      reference: { id: "source-ref" },
    } as unknown as Awaited<ReturnType<typeof api.uploadEditReference>>);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(new Blob(["png"]))));
    const remix = vi.fn();
    const harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={() => {}}
        onDeleted={() => {}}
        onRemix={remix}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    await harness.act(async () => {
      overlay()
        .querySelector<HTMLButtonElement>('[aria-label="More actions"]')
        ?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      [...overlay().querySelectorAll<HTMLButtonElement>(".image-detail__more-item")]
        .find((button) => button.textContent?.includes("Remove background"))
        ?.click();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });

    expect(remix).toHaveBeenCalledWith(
      expect.objectContaining({
        values: expect.objectContaining({
          model: "cutout/model-b.safetensors",
          editMode: "remove_background",
          editSource: "source-ref",
        }),
      }),
    );
    harness.unmount();
  });

  it("starts full-bleed by default, toggles the glass info drawer via I, and closes the drawer before the viewer on Escape", async () => {
    const onClose = vi.fn();
    const previous = vi.fn();
    const next = vi.fn();
    const toggleFavorite = vi.fn();
    const harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={onClose}
        onDeleted={() => {}}
        onToggleFavorite={toggleFavorite}
        onNotify={() => {}}
        onPrevious={previous}
        onNext={next}
        position={2}
        total={5}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    const dialog = overlay().querySelector<HTMLElement>(".image-detail");
    const aside = overlay().querySelector<HTMLElement>(".image-detail__drawer");
    expect(dialog?.dataset.infoOpen).toBe("false");
    expect(aside?.getAttribute("aria-hidden")).toBe("true");
    expect(overlay().querySelector(".image-detail__stage-nav--prev")).not.toBeNull();
    expect(overlay().querySelector(".image-detail__stage-counter")?.textContent).toBe("2 / 5");
    const downloadLink = overlay().querySelector<HTMLAnchorElement>(
      'a[aria-label="Download original"]',
    );
    expect(downloadLink?.getAttribute("href")).toBe(record.urls.image);
    expect(downloadLink?.getAttribute("download")).toBe("abc123.png");

    // Pressing 'i' opens the floating glass info drawer without squeezing the photo
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "i", bubbles: true }),
      );
    });
    expect(dialog?.dataset.infoOpen).toBe("true");
    expect(aside?.getAttribute("aria-hidden")).toBeNull();

    // First Escape closes the info drawer while keeping the viewer open
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(dialog?.dataset.infoOpen).toBe("false");
    expect(onClose).not.toHaveBeenCalled();

    const prevBtn = overlay().querySelector<HTMLButtonElement>(
      ".image-detail__stage-nav--prev",
    );
    const nextBtn = overlay().querySelector<HTMLButtonElement>(
      ".image-detail__stage-nav--next",
    );
    await harness.act(() => {
      prevBtn?.click();
      nextBtn?.click();
    });
    expect(previous).toHaveBeenCalledOnce();
    expect(next).toHaveBeenCalledOnce();

    // Pressing 'f' toggles favorite from keyboard
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "f", bubbles: true }),
      );
    });
    expect(toggleFavorite).toHaveBeenCalledWith(record);

    // Clicking the stage HUD toggle button opens and closes the info overlay
    await harness.act(() => {
      overlay()
        .querySelector<HTMLButtonElement>(".image-detail__info-toggle")
        ?.click();
    });
    expect(dialog?.dataset.infoOpen).toBe("true");

    await harness.act(() => {
      overlay()
        .querySelector<HTMLButtonElement>(".image-detail__info-toggle")
        ?.click();
    });
    expect(dialog?.dataset.infoOpen).toBe("false");

    // Escape closes the viewer once the info overlay is closed
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(onClose).toHaveBeenCalledOnce();
    harness.unmount();
  });

  it("supports zoom controls without auto-loading the original image, and loads it on demand or via O", async () => {
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
    });

    const stage = overlay().querySelector<HTMLElement>(".image-detail__stage")!;
    const readout = () =>
      overlay().querySelector<HTMLButtonElement>(".lightbox-zoom-bar__readout");

    expect(document.documentElement.classList.contains("modal-open")).toBe(true);
    expect(document.body.classList.contains("modal-open")).toBe(true);
    expect(stage.dataset.zoomed).toBe("false");
    expect(readout()?.textContent).toBe("Fit");
    expect(overlay().querySelector(".viewer__layer--full")).toBeNull();

    // Zoom in via '+' shortcut stays on the preview to save bandwidth
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "+", bubbles: true }),
      );
    });
    expect(stage.dataset.zoomed).toBe("true");
    expect(readout()?.textContent).not.toBe("Fit");
    expect(overlay().querySelector(".viewer__layer--full")).toBeNull();

    // Clicking 1:1 button toggles actual-pixel zoom without auto-fetching full res
    await harness.act(() => {
      overlay()
        .querySelector<HTMLButtonElement>('button[aria-label="Actual size (1:1)"]')
        ?.click();
    });
    expect(stage.dataset.zoomed).toBe("true");
    expect(overlay().querySelector(".viewer__layer--full")).toBeNull();

    // Pressing '0' resets back to Fit
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "0", bubbles: true }),
      );
    });
    expect(stage.dataset.zoomed).toBe("false");
    expect(readout()?.textContent).toBe("Fit");

    // Pressing 'o' explicitly loads the original full-resolution image
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "o", bubbles: true }),
      );
    });
    expect(overlay().querySelector(".viewer__layer--full")).not.toBeNull();

    harness.unmount();
    expect(document.documentElement.classList.contains("modal-open")).toBe(false);
    expect(document.body.classList.contains("modal-open")).toBe(false);
  });

  it("auto-hides controls on idle, toggles them via H, and keeps arrow browsing quiet", async () => {
    vi.useFakeTimers();
    const next = vi.fn();
    const harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
        onNext={next}
        position={1}
        total={3}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    const stage = overlay().querySelector<HTMLElement>(".image-detail__stage")!;
    expect(stage.dataset.hudIdle).toBe("false");

    // Auto-hide works immediately on open because initial focus stays on the dialog, not a HUD button
    await harness.act(() => {
      vi.advanceTimersByTime(1900);
    });
    expect(stage.dataset.hudIdle).toBe("true");

    // Arrow browsing keeps hidden HUD out of the way
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
      );
    });
    expect(next).toHaveBeenCalledOnce();
    expect(stage.dataset.hudIdle).toBe("true");

    // Pressing 'h' reveals controls immediately, and pressing 'h' again hides them
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "h", bubbles: true }),
      );
    });
    expect(stage.dataset.hudIdle).toBe("false");

    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "h", bubbles: true }),
      );
    });
    expect(stage.dataset.hudIdle).toBe("true");

    harness.unmount();
    vi.useRealTimers();
  });

  it("keeps the filmstrip collapsed by default and toggles it via G/T", async () => {
    const second: ImageRecord = {
      ...record,
      id: "def456",
      path: "/data/out/job/def456.png",
      urls: {
        image: "/v1/images/def456",
        thumbnail: "/v1/images/def456/thumbnail",
        generation_data: "/v1/images/def456/generation-data",
      },
    };
    const selectImage = vi.fn();
    const harness = render(
      <ImageDetailDrawer
        image={record}
        items={[record, second]}
        onSelectImage={selectImage}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
        position={1}
        total={2}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(overlay().querySelector(".lightbox-filmstrip")).toBeNull();

    // Pressing 'g' opens the filmstrip
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "g", bubbles: true }),
      );
    });
    const filmstrip = overlay().querySelector<HTMLElement>(".lightbox-filmstrip");
    expect(filmstrip?.parentElement?.classList.contains("image-detail__stage-bottom")).toBe(true);
    const options = overlay().querySelectorAll<HTMLButtonElement>(
      ".lightbox-filmstrip__item",
    );
    expect(options).toHaveLength(2);
    expect(options[0].getAttribute("aria-current")).toBe("true");
    expect(options[1].hasAttribute("aria-current")).toBe(false);
    expect(overlay().querySelector('.lightbox-filmstrip [role="listbox"], .lightbox-filmstrip [role="option"]')).toBeNull();
    expect(
      overlay().querySelector(".lightbox-zoom-bar")?.getAttribute("aria-label"),
    ).toBe("Zoom controls");

    await harness.act(() => {
      options[1].click();
    });
    expect(selectImage).toHaveBeenCalledWith(second);

    // Pressing 't' hides the filmstrip again
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "t", bubbles: true }),
      );
    });
    expect(overlay().querySelector(".lightbox-filmstrip")).toBeNull();
    harness.unmount();
  });

  it("opens full-screen on mobile viewports and dismisses the bottom sheet before closing on Escape", async () => {
    const onClose = vi.fn();
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("820px"),
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
    }));
    const harness = render(
      <ImageDetailDrawer
        image={record}
        onClose={onClose}
        onDeleted={() => {}}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    const dialog = overlay().querySelector<HTMLElement>(".image-detail");
    expect(dialog?.dataset.mobile).toBe("true");
    expect(dialog?.dataset.infoOpen).toBe("false");
    expect(overlay().querySelector(".image-detail__sheet-scrim")).toBeNull();

    // Tapping Info opens the mobile bottom sheet + scrim
    await harness.act(() => {
      overlay()
        .querySelector<HTMLButtonElement>(".image-detail__info-toggle")
        ?.click();
    });
    expect(dialog?.dataset.infoOpen).toBe("true");
    expect(overlay().querySelector(".image-detail__sheet-scrim")).not.toBeNull();

    // First Escape collapses the mobile sheet without closing the Lightbox
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(dialog?.dataset.infoOpen).toBe("false");
    expect(onClose).not.toHaveBeenCalled();

    // Second Escape closes the Lightbox
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(onClose).toHaveBeenCalledOnce();
    harness.unmount();
  });
});
