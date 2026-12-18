import type { ReactElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import { LabelView } from "../src/views/LabelView";
import type { LabelBatchResponse, LabelCandidate } from "../src/types/api";
import { overlay, render, type RenderHarness } from "./harness";

function makeCandidate(
  index: number,
  overrides: Partial<LabelCandidate> = {},
): LabelCandidate {
  return {
    id: `image-${index}`,
    revision: `rev-${index}`,
    origin: "source",
    path: `AIID/${index}.jpg`,
    width: 1024,
    height: 1024,
    format: "jpeg",
    size: 1_000_000,
    modified_at: "2026-08-17T10:44:40Z",
    urls: {
      image: `/v1/images/image-${index}`,
      thumbnail: `/v1/images/image-${index}/thumbnail`,
      generation_data: `/v1/images/image-${index}/generation-data`,
    },
    verdict: null,
    ...overrides,
  };
}

function makeBatch(
  images: LabelCandidate[],
  overrides: Partial<LabelBatchResponse> = {},
): LabelBatchResponse {
  return {
    images,
    remaining: 100,
    total: 164,
    summary: { defect: 0, clean: 0, skip: 0, total: 0 },
    ...overrides,
  };
}

let mounted: RenderHarness | null = null;

/** Settles the batch request the view issues while mounting. */
async function mount(element: ReactElement): Promise<RenderHarness> {
  const harness = render(element);
  mounted = harness;
  await harness.act(async () => {
    await Promise.resolve();
  });
  return harness;
}

function tiles(harness: RenderHarness): HTMLButtonElement[] {
  return Array.from(
    harness.container.querySelectorAll<HTMLButtonElement>(".labelling__tile"),
  );
}

function flagButtons(harness: RenderHarness): HTMLButtonElement[] {
  return Array.from(
    harness.container.querySelectorAll<HTMLButtonElement>(".labelling__flag"),
  );
}

function saveButton(harness: RenderHarness): HTMLButtonElement | null {
  return harness.container.querySelector<HTMLButtonElement>(".button--primary");
}

afterEach(() => {
  // The preview dialog portals to the body, so the tree has to be unmounted
  // rather than wiped: clearing innerHTML leaves React holding a node it can
  // no longer remove.
  mounted?.unmount();
  mounted = null;
  vi.restoreAllMocks();
  document.body.innerHTML = "";
});

describe("LabelView", () => {
  it("keeps the review rule visible beside batch counts and actions", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([makeCandidate(0)]));
    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    expect(harness.container.querySelector(".labelling__head h1")?.textContent)
      .toBe("Anatomy defect review");
    expect(harness.container.querySelector(".labelling__intro p")?.textContent)
      .toContain("Mark visible anatomy defects");
    expect(harness.container.querySelector(".labelling__stats")?.textContent)
      .toContain("0 with defects · 1 clear");
    expect(saveButton(harness)?.getAttribute("aria-describedby")).toBe("labelling-save-hint");
  });

  it("asks inline before replacing a batch with unsaved flag changes", async () => {
    const load = vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([makeCandidate(0)]));
    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    const button = (text: string) => [...harness.container.querySelectorAll<HTMLButtonElement>("button")]
      .find((node) => node.textContent?.includes(text))!;
    await harness.act(() => { flagButtons(harness)[0]?.click(); });
    await harness.act(() => { button("Load another batch").click(); });
    expect(load).toHaveBeenCalledTimes(1);
    expect(harness.container.querySelector('[aria-label="Discard unsaved review results"]')).not.toBeNull();
    expect(overlay().querySelector('[role="dialog"]')).toBeNull();
    expect(document.activeElement?.textContent).toBe("Cancel");
    await harness.act(() => {
      button("Cancel").dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.activeElement?.textContent).toContain("Load another batch");
    expect(flagButtons(harness)[0]?.getAttribute("aria-pressed")).toBe("true");
    await harness.act(() => { button("Load another batch").click(); });
    await harness.act(() => { button("Discard").click(); });
    expect(load).toHaveBeenCalledTimes(2);
    expect(flagButtons(harness)[0]?.getAttribute("aria-pressed")).toBe("false");
  });

  it("saves every tile, recording the unflagged ones as clean", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(
      makeBatch([makeCandidate(0), makeCandidate(1)]),
    );
    const save = vi.spyOn(api, "saveLabels").mockResolvedValue({
      saved: 2,
      captured: 2,
      summary: { defect: 1, clean: 1, skip: 0, total: 2 },
    });

    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    await harness.act(async () => {
      flagButtons(harness)[0]?.click();
    });
    await harness.act(async () => {
      saveButton(harness)?.click();
    });

    // The negatives are the half that makes a false-flag rate measurable, so
    // an unflagged tile must be saved rather than left absent.
    expect(save).toHaveBeenCalledWith([
      { path: "AIID/0.jpg", verdict: "defect" },
      { path: "AIID/1.jpg", verdict: "clean" },
    ]);
  });

  it("toggles a flag off again", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([makeCandidate(0)]));
    const save = vi.spyOn(api, "saveLabels").mockResolvedValue({
      saved: 1,
      captured: 1,
      summary: { defect: 0, clean: 1, skip: 0, total: 1 },
    });

    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    await harness.act(async () => {
      flagButtons(harness)[0]?.click();
    });
    expect(flagButtons(harness)[0]?.getAttribute("aria-pressed")).toBe("true");

    await harness.act(async () => {
      flagButtons(harness)[0]?.click();
    });
    await harness.act(async () => {
      saveButton(harness)?.click();
    });

    expect(save).toHaveBeenCalledWith([{ path: "AIID/0.jpg", verdict: "clean" }]);
  });

  it("prevents flag changes while the batch is being saved", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([makeCandidate(0)]));
    let finish: ((value: Awaited<ReturnType<typeof api.saveLabels>>) => void) | undefined;
    vi.spyOn(api, "saveLabels").mockImplementation(() => new Promise((resolve) => {
      finish = resolve;
    }));
    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    await harness.act(() => { saveButton(harness)?.click(); });
    expect(flagButtons(harness)[0]?.disabled).toBe(true);
    expect(saveButton(harness)?.textContent).toContain("Save 1 results");
    expect(saveButton(harness)?.textContent).not.toContain("Saving");
    expect(saveButton(harness)?.getAttribute("aria-busy")).toBe("true");
    await harness.act(() => { flagButtons(harness)[0]?.click(); });
    expect(flagButtons(harness)[0]?.getAttribute("aria-pressed")).toBe("false");
    await harness.act(() => {
      finish?.({ saved: 1, captured: 1, summary: { defect: 0, clean: 1, skip: 0, total: 1 } });
    });
    expect(flagButtons(harness)[0]?.disabled).toBe(false);
  });

  it("keeps a defect verdict when an image is revisited", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(
      makeBatch([makeCandidate(0, { verdict: "defect" })]),
    );

    const harness = await mount(<LabelView onNotify={vi.fn()} />);

    // Pre-selected, so saving the batch cannot silently downgrade it to clean.
    expect(flagButtons(harness)[0]?.getAttribute("aria-pressed")).toBe("true");
  });

  it("opens a preview dialog without changing the flag", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([makeCandidate(0)]));

    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    await harness.act(async () => {
      tiles(harness)[0]?.click();
    });

    const dialog =
      overlay().querySelector<HTMLElement>('[role="dialog"]');
    const image =
      overlay().querySelector<HTMLImageElement>(
        ".labelling-preview__image",
      );
    expect(dialog?.getAttribute("aria-modal")).toBe("true");
    expect(dialog?.textContent).toContain("AIID/0.jpg");
    expect(image?.getAttribute("src")).toContain("max_side=1024");
    expect(flagButtons(harness)[0]?.getAttribute("aria-pressed")).toBe("false");
  });

  it("navigates and flags the preview without leaving the keyboard", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(
      makeBatch([makeCandidate(0), makeCandidate(1)]),
    );
    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    const origin = tiles(harness)[0]!;
    await harness.act(() => {
      origin.focus();
      origin.click();
    });
    const flag = overlay().querySelector<HTMLButtonElement>(
      ".labelling-preview__tools .button",
    )!;
    expect(document.activeElement).toBe(flag);

    await harness.act(() => {
      flag.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
      );
    });
    expect(overlay().querySelector("h2")?.textContent).toBe("AIID/1.jpg");
    expect(document.activeElement).toBe(flag);

    await harness.act(() => {
      flag.click();
    });
    expect(flagButtons(harness)[1]?.getAttribute("aria-pressed")).toBe("true");

    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.activeElement).toBe(origin);
  });

  it("loads the original image from the preview dialog", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(
      makeBatch([makeCandidate(0, { width: 4096, height: 4096 })]),
    );

    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    await harness.act(async () => {
      tiles(harness)[0]?.click();
    });
    await harness.act(async () => {
      overlay()
        .querySelector<HTMLButtonElement>(
          'button[aria-label="Load full resolution"]',
        )
        ?.click();
    });

    expect(
      overlay().querySelector<HTMLImageElement>(".labelling-preview__image")
        ?.getAttribute("src"),
    ).toBe("/v1/images/image-0");
  });

  it("can flag from the dialog and closes it with Escape", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([makeCandidate(0)]));

    const harness = await mount(<LabelView onNotify={vi.fn()} />);
    await harness.act(async () => {
      tiles(harness)[0]?.click();
    });
    await harness.act(async () => {
      overlay().querySelector<HTMLButtonElement>(".labelling-preview__tools .button")
        ?.click();
    });

    expect(flagButtons(harness)[0]?.getAttribute("aria-pressed")).toBe("true");

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });

    expect(overlay().querySelector('[role="dialog"]')).toBeNull();
    expect(document.body.classList.contains("modal-open")).toBe(false);
  });

  it("reports a load failure instead of showing an empty grid", async () => {
    vi.spyOn(api, "labelBatch").mockRejectedValue(new Error("service down"));

    const harness = await mount(<LabelView onNotify={vi.fn()} />);

    expect(
      overlay().querySelector('[role="alert"]')?.textContent,
    ).toContain("service down");
  });

  it("says so when nothing is left to label", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([], { remaining: 0 }));

    const harness = await mount(<LabelView onNotify={vi.fn()} />);

    expect(harness.container.textContent).toContain(
      "Every image has been reviewed",
    );
  });

  it("notifies when saving fails", async () => {
    vi.spyOn(api, "labelBatch").mockResolvedValue(makeBatch([makeCandidate(0)]));
    vi.spyOn(api, "saveLabels").mockRejectedValue(new Error("disk full"));
    const notify = vi.fn();

    const harness = await mount(<LabelView onNotify={notify} />);
    await harness.act(async () => {
      saveButton(harness)?.click();
    });

    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ tone: "error", description: "disk full" }),
    );
  });
});
