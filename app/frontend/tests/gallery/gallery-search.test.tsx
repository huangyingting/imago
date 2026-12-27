import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../../src/lib/api";
import type { ImageRecord } from "../../src/types/api";
import { GalleryView } from "../../src/views/GalleryView";
import { render } from "../harness";

function image(id: string, origin: ImageRecord["origin"]): ImageRecord {
  return {
    id,
    revision: `rev-${id}`,
    origin,
    path: `${origin}/${id}.jpg`,
    width: 1024,
    height: 1024,
    format: "jpeg",
    size: 1_000,
    modified_at: "2026-08-19T12:00:00Z",
    urls: {
      image: `/v1/images/${id}`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
  };
}

function view() {
  return (
    <GalleryView
      update={{
        token: 0,
        pending: false,
        preserveTail: true,
        deletedIds: [],
      }}
      onNotify={() => {}}
    />
  );
}

function setSearch(input: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(
    HTMLInputElement.prototype,
    "value",
  )?.set;
  setter?.call(input, value);
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("Gallery search", () => {
  it("keeps density in a compact picker beside search without a decorative heading", async () => {
    vi.spyOn(api, "images").mockResolvedValue({ images: [image("density", "create")], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 });
    const harness = render(view());
    await harness.act(() => Promise.resolve());
    expect(harness.container.querySelector(".gallery-header h1")).toBeNull();
    expect(harness.container.querySelector(".eyebrow")).toBeNull();
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>("#gallery-density")?.click();
    });
    await harness.act(() => {
      [...document.querySelectorAll<HTMLElement>(".select__option")]
        .find((option) => option.textContent === "Dense")?.click();
    });
    expect(harness.container.querySelector(".gallery-grid")?.getAttribute("data-density"))
      .toBe("compact");
    harness.unmount();
  });

  it("searches the whole server catalog and combines an origin filter", async () => {
    const unfiltered = image("newest", "batch");
    const matched = image("matched", "create");
    const images = vi.spyOn(api, "images")
      .mockResolvedValueOnce({
        images: [unfiltered],
        next_cursor: "newest",
        total: 973,
        favorites: 0, max_bulk_ids: 500,
      })
      .mockResolvedValueOnce({
        images: [matched],
        next_cursor: null,
        total: 1,
        favorites: 0, max_bulk_ids: 500,
      })
      .mockResolvedValueOnce({
        images: [matched],
        next_cursor: null,
        total: 1,
        favorites: 0, max_bulk_ids: 500,
      });
    const harness = render(view());
    await harness.act(async () => {
      await Promise.resolve();
    });

    const input = harness.container.querySelector<HTMLInputElement>(
      '[aria-label="Search gallery"]',
    );
    expect(input).not.toBeNull();
    expect(
      input
        ?.closest(".gallery-discovery")
        ?.querySelector('[aria-label="Gallery tile size"]'),
    ).not.toBeNull();
    expect(input?.closest(".gallery-header")).not.toBeNull();
    await harness.act(async () => {
      if (input) {
        setSearch(input, "silver aurora");
      }
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });

    expect(images).toHaveBeenLastCalledWith(
      50,
      null,
      expect.any(AbortSignal),
      { query: "silver aurora", origin: undefined },
    );
    expect(harness.container.textContent).toContain("matched.jpg");
    expect(harness.container.querySelector(".count-chip")?.textContent).toBe(
      "1",
    );
    const originFilter = harness.container.querySelector<HTMLButtonElement>("#gallery-origin");
    expect(originFilter?.getAttribute("aria-label")).toBe("Filter gallery by origin");
    expect(originFilter?.textContent).toContain("All origins");
    // The origin filter sits in the same row as the search box.
    expect(originFilter?.closest(".gallery-discovery")).toBe(input?.closest(".gallery-discovery"));
    await harness.act(() => {
      originFilter?.click();
    });
    expect(
      [...document.querySelectorAll<HTMLElement>(".select__option")].map((option) => option.textContent),
    ).toEqual(expect.arrayContaining(["Create", "Prompt files", "Idle"]));

    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>(".select__option")]
        .find((option) => option.textContent === "Create")
        ?.click();
      await Promise.resolve();
    });

    expect(images).toHaveBeenLastCalledWith(
      50,
      null,
      expect.any(AbortSignal),
      { query: "silver aurora", origin: "create" },
    );
    harness.unmount();
  });

  it("explains empty filtered results and restores the library", async () => {
    const restored = image("restored", "batch");
    vi.spyOn(api, "images")
      .mockResolvedValueOnce({
        images: [restored],
        next_cursor: null,
        total: 1,
        favorites: 0, max_bulk_ids: 500,
      })
      .mockResolvedValueOnce({
        images: [],
        next_cursor: null,
        total: 0,
        favorites: 0, max_bulk_ids: 500,
      })
      .mockResolvedValueOnce({
        images: [restored],
        next_cursor: null,
        total: 1,
        favorites: 0, max_bulk_ids: 500,
      });
    const harness = render(view());
    await harness.act(async () => {
      await Promise.resolve();
    });

    const input = harness.container.querySelector<HTMLInputElement>(
      '[aria-label="Search gallery"]',
    );
    await harness.act(async () => {
      if (input) {
        setSearch(input, "nothing like this");
      }
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });

    expect(harness.container.textContent).toContain("No images match");
    await harness.act(async () => {
      [
        ...harness.container.querySelectorAll<HTMLButtonElement>("button"),
      ]
        .find((button) => button.textContent?.includes("Clear filters"))
        ?.click();
      await Promise.resolve();
    });

    expect(harness.container.textContent).toContain("restored.jpg");
    expect(input?.value).toBe("");
    harness.unmount();
  });
});
