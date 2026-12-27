import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useState } from "react";

import { ImageDetailDrawer } from "../../src/components/ImageDetailDrawer";
import { ApiError, api } from "../../src/lib/api";
import type { GenerationRemix } from "../../src/lib/generation";
import type { ImageRecord } from "../../src/types/api";
import { overlay, render, type RenderHarness } from "../harness";

const record: ImageRecord = {
  id: "abc123",
  revision: "rev-1",
  origin: "create",
  path: "job/abc123.jpg",
  width: 1024,
  height: 1024,
  format: "jpeg",
  size: 1_000,
  modified_at: "2026-08-19T12:00:00Z",
  urls: {
    image: "/v1/images/abc123",
    thumbnail: "/v1/images/abc123/thumbnail",
    generation_data: "/v1/images/abc123/generation-data",
  },
};

function drawer(onRemix?: (remix: GenerationRemix) => void) {
  return (
    <ImageDetailDrawer
      image={record}
      onClose={() => {}}
      onDeleted={() => {}}
      onRemix={onRemix}
      onNotify={() => {}}
    />
  );
}

function openMoreMenu() {
  const trigger = overlay().querySelector<HTMLButtonElement>(
    '[aria-label="More actions"]',
  );
  if (trigger?.getAttribute("aria-expanded") !== "true") {
    trigger?.click();
  }
}

function describeMenuItem() {
  return [...overlay().querySelectorAll<HTMLButtonElement>(".image-detail__more-item")].find(
    (button) => button.textContent?.includes("Describe this image"),
  );
}

async function triggerDescribe(harness: RenderHarness) {
  await harness.act(async () => {
    openMoreMenu();
    await Promise.resolve();
  });
  await harness.act(async () => {
    describeMenuItem()?.click();
    await Promise.resolve();
  });
}

beforeEach(() => {
  vi.stubGlobal("scrollTo", () => {});
  Element.prototype.scrollTo ??= () => {};
  vi.spyOn(api, "generationData").mockRejectedValue(
    new ApiError("Missing.", {
      status: 404,
      code: "generation_data_not_found",
    }),
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("Describing a catalog image", () => {
  it("describes by identifier instead of re-uploading the bytes", async () => {
    let resolve: ((value: { description: string }) => void) | null = null;
    const describeCall = vi
      .spyOn(api, "describeCatalogImage")
      .mockReturnValue(
        new Promise((done) => {
          resolve = done as typeof resolve;
        }) as ReturnType<typeof api.describeCatalogImage>,
      );
    const remixes: GenerationRemix[] = [];
    const harness = render(drawer((remix) => remixes.push(remix)));
    await harness.act(async () => {
      await Promise.resolve();
    });

    await triggerDescribe(harness);

    expect(describeCall).toHaveBeenCalledWith(
      "abc123",
      expect.any(AbortSignal),
    );
    expect(
      overlay().querySelector<HTMLElement>(".image-detail")?.dataset.infoOpen,
    ).toBe("true");
    expect(overlay().textContent).toContain("Reading this image");
    await harness.act(async () => {
      openMoreMenu();
      await Promise.resolve();
    });
    expect(describeMenuItem()?.disabled).toBe(true);

    await harness.act(async () => {
      resolve?.({ description: "A calm harbour at dawn." });
      await Promise.resolve();
    });

    const text = overlay().querySelector<HTMLTextAreaElement>(
      '[aria-label="Described prompt"]',
    );
    expect(text?.value).toBe("A calm harbour at dawn.");

    await harness.act(async () => {
      [
        ...overlay().querySelectorAll<HTMLButtonElement>(
          ".prompt-panel__actions button",
        ),
      ]
        .find((button) => button.textContent?.includes("Use as prompt"))
        ?.click();
      await Promise.resolve();
    });

    expect(remixes[0]?.values.prompt).toBe("A calm harbour at dawn.");
    harness.unmount();
  });

  it("surfaces a busy describer and allows a retry", async () => {
    const describeCall = vi
      .spyOn(api, "describeCatalogImage")
      .mockRejectedValueOnce(
        new ApiError("The describer is busy.", {
          status: 409,
          code: "description_busy",
        }),
      )
      .mockResolvedValueOnce({
        description: "Second time lucky.",
      } as Awaited<ReturnType<typeof api.describeCatalogImage>>);
    const harness = render(drawer());
    await harness.act(async () => {
      await Promise.resolve();
    });

    await triggerDescribe(harness);

    expect(overlay().textContent).toContain("The describer is busy.");

    await harness.act(async () => {
      [
        ...overlay().querySelectorAll<HTMLButtonElement>(
          ".prompt-panel button",
        ),
      ]
        .find((button) => button.textContent === "Try again")
        ?.click();
      await Promise.resolve();
    });

    expect(describeCall).toHaveBeenCalledTimes(2);
    expect(
      overlay().querySelector<HTMLTextAreaElement>(
        '[aria-label="Described prompt"]',
      )?.value,
    ).toBe("Second time lucky.");
    harness.unmount();
  });

  it("discards a description that resolves after navigation", async () => {
    let resolve:
      | ((value: { description: string }) => void)
      | null = null;
    const describeCall = vi.spyOn(api, "describeCatalogImage")
      .mockReturnValue(
        new Promise((done) => {
          resolve = done as typeof resolve;
        }) as ReturnType<typeof api.describeCatalogImage>,
      );
    let showNext: (() => void) | null = null;
    function SwitchingDrawer() {
      const [current, setCurrent] = useState(record);
      showNext = () => setCurrent({
        ...record,
        id: "next-image",
        revision: "rev-2",
        path: "job/next-image.jpg",
      });
      return (
        <ImageDetailDrawer
          image={current}
          onClose={() => {}}
          onDeleted={() => {}}
          onNotify={() => {}}
        />
      );
    }
    const harness = render(<SwitchingDrawer />);
    await harness.act(async () => {
      await Promise.resolve();
    });
    await triggerDescribe(harness);
    const signal = describeCall.mock.calls[0]?.[1];

    await harness.act(async () => {
      showNext?.();
      await Promise.resolve();
    });
    expect(signal?.aborted).toBe(true);

    await harness.act(async () => {
      resolve?.({ description: "Description for the previous image." });
      await Promise.resolve();
    });

    expect(overlay().textContent).not.toContain(
      "Description for the previous image.",
    );
    await harness.act(async () => {
      openMoreMenu();
      await Promise.resolve();
    });
    expect(describeMenuItem()?.disabled).toBe(false);
    harness.unmount();
  });
});
