import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../../src/lib/api";
import { computeJustifiedLayout } from "../../src/features/gallery/justifiedLayout";
import { STORAGE_KEYS } from "../../src/lib/storageKeys";
import type { NotificationInput } from "../../src/hooks/useNotifications";
import type { ImageRecord } from "../../src/types/api";
import { GalleryView, type GalleryUpdate } from "../../src/views/GalleryView";
import { overlay, render, type RenderHarness } from "../harness";

const GRID_TOP = 240;
let scroll = 0;
let width = 1000;
let minimum = 196;
let gap = 12;
let clampScroll = false;
const scrollAttempts: Array<{ requested: number; maximum: number }> = [];
const clean: GalleryUpdate = { token: 0, pending: false, preserveTail: true, deletedIds: [] };
const harnesses: RenderHarness[] = [];

function image(index: number): ImageRecord {
  const id = String(index);
  return {
    id, revision: `rev-${id}`, path: `image-${id}.jpg`, origin: "create",
    width: 1024, height: 1024, format: "jpeg", size: 1000,
    modified_at: new Date(Date.UTC(2026, 8, 1) - index * 1000).toISOString(),
    urls: {
      image: `/v1/images/${id}`, thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
  };
}

function geometry() {
  const columns = Math.floor((width + gap) / (minimum + gap));
  const tile = (width - gap * (columns - 1)) / columns;
  return { columns, tile, stride: tile + gap };
}

/** Lay out the actual mounted grid children, including full-width spacer rows. */
function gridHeight(grid: Element) {
  const { columns, tile } = geometry();
  let height = 0;
  let cells = 0;
  for (const child of grid.children) {
    if (child.classList.contains("gallery-grid__space")) {
      if (cells % columns) height += tile + gap;
      cells = 0;
      height += parseFloat((child as HTMLElement).style.getPropertyValue("--gallery-space")) + gap;
    } else {
      cells++;
      if (cells % columns === 0) height += tile + gap;
    }
  }
  if (cells % columns) height += tile + gap;
  return Math.max(0, height - gap);
}

beforeEach(() => {
  scroll = 0;
  width = 1000;
  minimum = 196;
  gap = 12;
  clampScroll = false;
  scrollAttempts.length = 0;
  window.localStorage.clear();
  window.localStorage.setItem(STORAGE_KEYS.galleryAspect, "square");
  vi.useFakeTimers();
  vi.spyOn(window, "scrollY", "get").mockImplementation(() => scroll);
  vi.stubGlobal("innerHeight", 720);
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) =>
    window.setTimeout(() => callback(0), 16));
  vi.stubGlobal("cancelAnimationFrame", (id: number) => window.clearTimeout(id));
  vi.stubGlobal("scrollTo", (options: ScrollToOptions) => {
    const requested = options.top ?? scroll;
    const grid = document.querySelector(".gallery-grid--windowed");
    const maximum = clampScroll && grid
      ? Math.max(0, GRID_TOP + gridHeight(grid) + 40 - window.innerHeight)
      : Number.POSITIVE_INFINITY;
    scrollAttempts.push({ requested, maximum });
    scroll = Math.max(0, Math.min(requested, maximum));
    window.dispatchEvent(new Event("scroll"));
  });
  Element.prototype.scrollTo ??= () => {};
  const computed = window.getComputedStyle;
  vi.spyOn(window, "getComputedStyle").mockImplementation((node) => {
    const style = computed(node);
    if (node.classList.contains("gallery-grid")) {
      return new Proxy(style, {
        get(target, property) {
          if (property === "columnGap") return `${gap}px`;
          if (property === "getPropertyValue") return (key: string) =>
            key === "--tile" ? `${minimum}px` :
              key === "--tile-gap" ? `${gap}px` : target.getPropertyValue(key);
          return Reflect.get(target, property, target);
        },
      });
    }
    return style;
  });
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    if (this.classList.contains("gallery-grid")) {
      return new DOMRect(0, GRID_TOP - scroll, width, gridHeight(this));
    }
    if (this.classList.contains("gallery-sentinel")) {
      const grid = this.previousElementSibling!;
      return new DOMRect(0, GRID_TOP + gridHeight(grid) - scroll, width, 40);
    }
    return new DOMRect();
  });
  vi.spyOn(api, "generationData").mockRejectedValue(new Error("No metadata"));
});

afterEach(() => {
  harnesses.splice(0).forEach((harness) => harness.unmount());
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function mount(
  count = 1000,
  onNotify: (input: NotificationInput) => void = () => {},
) {
  vi.spyOn(api, "images").mockResolvedValue({
    images: Array.from({ length: count }, (_, index) => image(index)),
    next_cursor: null, total: count,
    favorites: 0, max_bulk_ids: 500,
  });
  const harness = render(<GalleryView update={clean} onNotify={onNotify} />);
  harnesses.push(harness);
  await harness.act(async () => { await Promise.resolve(); });
  return harness;
}

function cards(harness: RenderHarness) {
  return [...harness.container.querySelectorAll<HTMLElement>("[data-gallery-id]")];
}

async function scrollTo(harness: RenderHarness, top: number) {
  await harness.act(async () => {
    window.scrollTo({ top });
    await vi.advanceTimersByTimeAsync(16);
  });
}

describe("gallery row window", () => {
  it("sets spacer geometry through CSP-compatible CSSOM custom properties", async () => {
    const write = vi.spyOn(CSSStyleDeclaration.prototype, "setProperty");
    const harness = await mount();
    const spacer = harness.container.querySelector<HTMLElement>(".gallery-grid__space")!;
    expect(spacer.style.height).toBe("");
    expect(parseFloat(spacer.style.getPropertyValue("--gallery-space"))).toBeGreaterThan(0);
    expect(write).toHaveBeenCalledWith("--gallery-space", expect.stringMatching(/px$/));
    await scrollTo(harness, 30000);
    for (const node of harness.container.querySelectorAll<HTMLElement>(".gallery-grid__space")) {
      expect(node.style.height).toBe("");
      expect(parseFloat(node.style.getPropertyValue("--gallery-space"))).toBeGreaterThan(0);
    }
  });

  it("bounds 1,000 images to viewport rows and preserves exact document/sentinel geometry", async () => {
    const harness = await mount();
    const { columns, stride } = geometry();
    const expectedHeight = Math.ceil(1000 / columns) * stride - gap;
    const grid = harness.container.querySelector(".gallery-grid")!;
    expect(cards(harness).length).toBeLessThan(50);
    expect(harness.container.querySelectorAll("*").length).toBeLessThan(700);
    expect(gridHeight(grid)).toBeCloseTo(expectedHeight);
    await scrollTo(harness, GRID_TOP + 100 * stride + 25);
    expect(cards(harness)[0].dataset.galleryId).toBe(String(97 * columns));
    expect(cards(harness).length).toBeLessThan(50);
    expect(gridHeight(grid)).toBeCloseTo(expectedHeight);
    expect(harness.container.querySelector(".gallery-sentinel")!.getBoundingClientRect().top)
      .toBeCloseTo(GRID_TOP + expectedHeight - scroll);
    const item = cards(harness)[0];
    expect(item.getAttribute("aria-posinset")).toBe(String(97 * columns + 1));
    expect(item.getAttribute("aria-setsize")).toBe("1000");
  });

  it("measures changed CSS density/responsive tracks without changing the anchor image", async () => {
    const harness = await mount();
    await scrollTo(harness, GRID_TOP + 100 * geometry().stride + 25);
    for (const [nextWidth, nextMinimum, nextGap] of [
      [420, 128, 10], [920, 262, 16], [1280, 128, 8],
    ]) {
      width = nextWidth; minimum = nextMinimum; gap = nextGap;
      await harness.act(async () => { window.dispatchEvent(new Event("resize")); });
      const { columns, stride } = geometry();
      expect(scroll).toBeCloseTo(GRID_TOP + Math.floor(400 / columns) * stride + 25);
      expect(cards(harness).some((card) => card.dataset.galleryId === "400")).toBe(true);
      expect(gridHeight(harness.container.querySelector(".gallery-grid")!))
        .toBeCloseTo(Math.ceil(1000 / columns) * stride - gap);
    }
  });

  it("commits resized spacers before restoring an anchor beyond the old document height", async () => {
    clampScroll = true;
    width = 1280; minimum = 128; gap = 8;
    const harness = await mount();
    const originalScroll = GRID_TOP + 90 * geometry().stride + 25;
    await scrollTo(harness, originalScroll);
    const previousMaximum = GRID_TOP +
      gridHeight(harness.container.querySelector(".gallery-grid")!) + 40 - window.innerHeight;
    width = 1100; minimum = 292; gap = 16;
    const expected = GRID_TOP + Math.floor(810 / geometry().columns) * geometry().stride + 25;
    expect(expected).toBeGreaterThan(previousMaximum * 3);
    scrollAttempts.length = 0;
    await harness.act(async () => {
      window.dispatchEvent(new Event("resize"));
      window.dispatchEvent(new Event("resize"));
    });
    expect(scroll).toBeCloseTo(expected);
    expect(scrollAttempts.length).toBeGreaterThan(0);
    expect(scrollAttempts.every(({ requested, maximum }) => requested <= maximum)).toBe(true);
    await harness.act(async () => { await vi.advanceTimersByTimeAsync(32); });
    expect(scroll).toBeCloseTo(expected);
    expect(harness.container.querySelector('[data-gallery-id="810"]')).not.toBeNull();
    width = 1280; minimum = 128; gap = 8;
    await harness.act(async () => { window.dispatchEvent(new Event("resize")); });
    expect(scroll).toBeCloseTo(originalScroll);
  });

  it("caps selection at the bulk API limit across retired rows", async () => {
    const notify = vi.fn();
    const harness = await mount(1000, notify);
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>('[aria-label="Select images"]')!.click();
    });
    await harness.act(async () => cards(harness)[0].querySelector<HTMLButtonElement>("button")!.click());
    await scrollTo(harness, GRID_TOP + 100 * geometry().stride);
    expect(harness.container.querySelector('[data-gallery-id="0"]')).toBeNull();
    const target = harness.container.querySelector<HTMLButtonElement>('[data-gallery-id="400"] button')!;
    await harness.act(async () => {
      target.dispatchEvent(new MouseEvent("click", { bubbles: true, shiftKey: true }));
    });
    expect(harness.container.querySelector(".gallery-selection__count")!.textContent).toBe("401 selected");
    await harness.act(async () => {
      [...harness.container.querySelectorAll<HTMLButtonElement>(".gallery-selection button")]
        .find((button) => button.textContent === "Select first 500")!.click();
    });
    expect(harness.container.querySelector(".gallery-selection__count")!.textContent).toBe("500 selected");
    expect(cards(harness).every((card) => card.querySelector("button")!.getAttribute("aria-pressed") === "true")).toBe(true);
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({
      title: "You can select up to 500 images at a time.",
    }));

    await scrollTo(harness, GRID_TOP + 150 * geometry().stride);
    const beyondLimit = harness.container.querySelector<HTMLElement>(
      '[data-gallery-id="600"]',
    )!;
    expect(beyondLimit.querySelector("button")?.getAttribute("aria-pressed"))
      .toBe("false");
    await harness.act(async () => {
      beyondLimit.querySelector<HTMLButtonElement>("button")?.click();
    });
    expect(harness.container.querySelector(".gallery-selection__count")!.textContent)
      .toBe("500 selected");
    expect(beyondLimit.querySelector("button")?.getAttribute("aria-pressed"))
      .toBe("false");
  });

  it("keeps keyboard navigation and drawer focus working across unmounted rows", async () => {
    const harness = await mount();
    const first = cards(harness)[0].querySelector<HTMLButtonElement>("button")!;
    await harness.act(async () => {
      first.focus();
      first.dispatchEvent(new KeyboardEvent("keydown", { key: "End", bubbles: true }));
    });
    expect(document.activeElement?.closest<HTMLElement>("[data-gallery-id]")?.dataset.galleryId).toBe("999");
    expect(scroll).toBeGreaterThan(60000);
    await harness.act(async () => {
      document.activeElement!.dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true }));
    });
    const opener = document.activeElement as HTMLButtonElement;
    expect(opener.closest<HTMLElement>("[data-gallery-id]")!.dataset.galleryId).toBe("0");
    await harness.act(async () => opener.click());
    for (let index = 0; index < 35; index++) {
      await harness.act(async () => overlay().querySelector<HTMLButtonElement>('[aria-label="Next image"]')!.click());
    }
    expect(overlay().querySelector(".image-detail")!.textContent).toContain("image-35.jpg");
    await scrollTo(harness, 30000);
    expect(opener.isConnected).toBe(true);
    expect(cards(harness).length).toBeLessThan(60);
    await harness.act(async () => overlay().querySelector<HTMLButtonElement>('[aria-label="Close image detail"]')!.click());
    expect(document.activeElement).toBe(opener);
  });

  it("moves keyboard focus by one visible page with Page Up and Page Down", async () => {
    const harness = await mount();
    const first = cards(harness)[0].querySelector<HTMLButtonElement>("button")!;
    const pageSize =
      geometry().columns * Math.max(
        1,
        Math.floor(window.innerHeight / geometry().stride),
      );

    await harness.act(async () => {
      first.focus();
      first.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "PageDown",
          bubbles: true,
          cancelable: true,
        }),
      );
    });
    expect(
      document.activeElement
        ?.closest<HTMLElement>("[data-gallery-id]")
        ?.dataset.galleryId,
    ).toBe(String(pageSize));

    await harness.act(async () => {
      document.activeElement?.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "PageUp",
          bubbles: true,
          cancelable: true,
        }),
      );
    });
    expect(
      document.activeElement
        ?.closest<HTMLElement>("[data-gallery-id]")
        ?.dataset.galleryId,
    ).toBe("0");
  });

  it("tabs across window edges in logical order without losing focus", async () => {
    const harness = await mount();
    const last = cards(harness).at(-1)!;
    const nextId = String(Number(last.dataset.galleryId) + 1);
    expect(harness.container.querySelector(`[data-gallery-id="${nextId}"]`)).toBeNull();
    const favorite = last.querySelector<HTMLButtonElement>(".gallery-card__favorite")!;
    await harness.act(async () => {
      favorite.focus();
      favorite.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
    });
    expect(document.activeElement?.closest<HTMLElement>("[data-gallery-id]")?.dataset.galleryId).toBe(nextId);
    expect(document.activeElement?.classList.contains("gallery-card__button")).toBe(true);
    await harness.act(async () => {
      document.activeElement!.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", shiftKey: true, bubbles: true }));
    });
    expect(document.activeElement).toBe(favorite);
  });

  it("restores focus to a surviving image when the drawer opener was deleted", async () => {
    const harness = await mount();
    vi.spyOn(api, "deleteImage").mockResolvedValue();
    const opener = cards(harness)[0].querySelector<HTMLButtonElement>("button")!;
    await harness.act(async () => { opener.focus(); opener.click(); });
    await harness.act(async () => overlay().querySelector<HTMLButtonElement>('[aria-label="Delete image"]')!.click());
    await harness.act(async () => overlay().querySelector<HTMLButtonElement>(".image-delete-dialog .button--danger")!.click());
    expect(opener.isConnected).toBe(false);
    await scrollTo(harness, 30000);
    expect(harness.container.querySelector('[data-gallery-id="1"]')).toBeNull();
    await harness.act(async () => overlay().querySelector<HTMLButtonElement>('[aria-label="Close image detail"]')!.click());
    expect(document.activeElement?.closest<HTMLElement>("[data-gallery-id]")?.dataset.galleryId).toBe("1");
  });

  it("keeps the viewport on a neighboring row when the drawer deletes its anchor image", async () => {
    clampScroll = true;
    const harness = await mount();
    vi.spyOn(api, "deleteImage").mockResolvedValue();
    const position = GRID_TOP + 100 * geometry().stride + 25;
    await scrollTo(harness, position);
    const opener = harness.container.querySelector<HTMLButtonElement>('[data-gallery-id="400"] .gallery-card__button')!;
    await harness.act(async () => { opener.focus(); opener.click(); });
    await harness.act(async () => overlay().querySelector<HTMLButtonElement>('[aria-label="Delete image"]')!.click());
    await harness.act(async () => overlay().querySelector<HTMLButtonElement>(".image-delete-dialog .button--danger")!.click());
    expect(opener.isConnected).toBe(false);
    expect(scroll).toBeCloseTo(position);
    expect(overlay().querySelector(".image-detail")!.textContent).toContain("image-401.jpg");
    expect(harness.container.querySelector('[data-gallery-id="401"]')).not.toBeNull();
    await harness.act(async () => overlay().querySelector<HTMLButtonElement>('[aria-label="Close image detail"]')!.click());
    expect(document.activeElement?.closest<HTMLElement>("[data-gallery-id]")?.dataset.galleryId).toBe("401");
    expect(Math.abs(scroll - position)).toBeLessThan(geometry().stride);
  });

  it("keeps the nearest surviving neighbor when several adjacent anchor records are deleted", async () => {
    clampScroll = true;
    const harness = await mount();
    const position = GRID_TOP + 100 * geometry().stride + 25;
    await scrollTo(harness, position);
    await harness.act(async () =>
      harness.container.querySelector<HTMLButtonElement>('[aria-label="Select images"]')!.click());
    await harness.act(async () =>
      harness.container.querySelector<HTMLButtonElement>('[data-gallery-id="399"] .gallery-card__button')!.click());
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>('[data-gallery-id="405"] .gallery-card__button')!
        .dispatchEvent(new MouseEvent("click", { bubbles: true, shiftKey: true }));
    });
    const deleted = Array.from({ length: 7 }, (_, index) => String(399 + index));
    const remove = vi.spyOn(api, "deleteImages").mockResolvedValue({ deleted, missing: [], failed: [] });
    const deleteButton = () =>
      [...harness.container.querySelectorAll<HTMLButtonElement>(".gallery-selection button")]
        .find((button) => button.textContent?.trim() === "Delete")!;
    await harness.act(async () => deleteButton().click());
    await harness.act(async () => deleteButton().click());
    expect(remove).toHaveBeenCalledWith(deleted);
    expect(scroll).toBeCloseTo(position - geometry().stride);
    expect(harness.container.querySelector('[data-gallery-id="398"]')).not.toBeNull();
    expect(harness.container.querySelector('[data-gallery-id="406"]')).not.toBeNull();
    expect(harness.container.querySelector('[data-gallery-id="400"]')).toBeNull();
  });

  it.each([false, true])("keeps local continuity when unsaving the viewport anchor (drawer: %s)", async (drawer) => {
    clampScroll = true;
    const harness = await mount();
    vi.mocked(api.images).mockResolvedValue({
      images: Array.from({ length: 1000 }, (_, index) => ({ ...image(index), favorite: true })),
      next_cursor: null, total: 1000, favorites: 1000, max_bulk_ids: 500,
    });
    await harness.act(async () =>
      harness.container.querySelector<HTMLButtonElement>('[aria-label="Show saved images only"]')!.click());
    const position = GRID_TOP + 100 * geometry().stride + 25;
    await scrollTo(harness, position);
    vi.spyOn(api, "setFavorite").mockResolvedValue({ image: image(400), favorites: 999 });
    if (drawer) {
      const opener = harness.container.querySelector<HTMLButtonElement>('[data-gallery-id="400"] .gallery-card__button')!;
      await harness.act(async () => { opener.focus(); opener.click(); });
    }
    await harness.act(async () => {
      const button = drawer
        ? overlay().querySelector<HTMLButtonElement>('[aria-label="Remove from saved"]')
        : harness.container.querySelector<HTMLButtonElement>('[data-gallery-id="400"] .gallery-card__favorite');
      button!.click();
    });
    expect(harness.container.querySelector('[data-gallery-id="400"]')).toBeNull();
    expect(harness.container.querySelector('[data-gallery-id="401"]')).not.toBeNull();
    expect(scroll).toBeCloseTo(position);
    await harness.act(async () => { await vi.advanceTimersByTimeAsync(32); });
    expect(scroll).toBeCloseTo(position);
  });

  it("loads sentinel pages only near their real offsets, then retires previous rows", async () => {
    const first = Array.from({ length: 50 }, (_, index) => image(index));
    const load = vi.spyOn(api, "images")
      .mockResolvedValueOnce({ images: first, next_cursor: "49", total: 0, favorites: 0, max_bulk_ids: 500 })
      .mockResolvedValueOnce({
        images: Array.from({ length: 50 }, (_, index) => image(index + 50)), next_cursor: null,
        total: 0, favorites: 0, max_bulk_ids: 500,
      });
    let intersect!: IntersectionObserverCallback;
    const observe = vi.fn();
    vi.stubGlobal("IntersectionObserver", class {
      constructor(callback: IntersectionObserverCallback) { intersect = callback; }
      observe = observe;
      disconnect = vi.fn();
    });
    const harness = render(<GalleryView update={clean} onNotify={() => {}} />);
    harnesses.push(harness);
    await harness.act(async () => { await Promise.resolve(); });
    expect(load).toHaveBeenCalledTimes(1);
    const sentinel = harness.container.querySelector(".gallery-sentinel")!;
    expect(sentinel.getBoundingClientRect().top).toBeGreaterThan(window.innerHeight + 900);
    await scrollTo(harness, 2600);
    await harness.act(async () => {
      intersect([{ isIntersecting: true, target: sentinel } as IntersectionObserverEntry], {} as IntersectionObserver);
      await Promise.resolve();
    });
    expect(load).toHaveBeenCalledTimes(2);
    expect(load.mock.calls[1][1]).toBe("49");
    expect(cards(harness).length).toBeLessThan(50);
    expect(harness.container.querySelector('[data-gallery-id="0"]')).toBeNull();
    expect(gridHeight(harness.container.querySelector(".gallery-grid")!))
      .toBeCloseTo(25 * geometry().stride - gap);
  });

  it("inserts new head images automatically without shifting visible cards", async () => {
    clampScroll = true;
    const listed = Array.from({ length: 1000 }, (_, index) => image(index));
    const load = vi.spyOn(api, "images").mockResolvedValue({ images: listed, next_cursor: "999", total: 0, favorites: 0, max_bulk_ids: 500 });
    let update!: (value: GalleryUpdate) => void;
    function Probe() {
      const [value, setValue] = useState(clean);
      update = setValue;
      return <GalleryView update={value} onNotify={() => {}} />;
    }
    const harness = render(<Probe />);
    harnesses.push(harness);
    await harness.act(async () => { await Promise.resolve(); });
    const anchoredScroll = GRID_TOP + 100 * geometry().stride + 25;
    await scrollTo(harness, anchoredScroll);
    const revised = { ...listed[400], revision: "changed" };
    load.mockResolvedValue({
      images: [
        image(-1),
        ...listed.slice(0, 450).map(
          (entry) => entry.id === "400" ? revised : entry,
        ),
      ],
      next_cursor: "449",
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    await harness.act(async () => update({ ...clean, token: 1, pending: true }));
    expect(scroll).toBeCloseTo(anchoredScroll + geometry().stride);
    expect(harness.container.querySelector<HTMLImageElement>('[data-gallery-id="400"] img')!.src).toContain("changed");
    expect(harness.container.querySelector(".gallery-head-update")).toBeNull();
    expect(harness.container.querySelector('[data-gallery-id="-1"]')).toBeNull();
    expect(cards(harness)[0].getAttribute("aria-setsize")).toBe("1001");
    await scrollTo(harness, GRID_TOP);
    expect(harness.container.querySelector('[data-gallery-id="-1"]')).not.toBeNull();
    load.mockResolvedValue({ images: listed.slice(0, 20), next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 });
    await harness.act(async () => update({ ...clean, token: 2, pending: true, preserveTail: false }));
    expect(scroll).toBe(GRID_TOP);
    expect(cards(harness)).toHaveLength(20);
    expect(harness.container.querySelector('[data-gallery-id="400"]')).toBeNull();
  });
});

describe("natural (justified) gallery window", () => {
  // The default "cozy" density targets 236px rows with 6px gaps.
  const rows = (count: number, first = 0) => computeJustifiedLayout(
    Array.from({ length: count }, (_, index) => image(index + first)),
    width,
    236,
    6,
  ).rows;
  const rowOf = (layout: ReturnType<typeof rows>, id: string) =>
    layout.find((row) => row.items.some((tile) => tile.item.id === id))!;
  const focusedId = () =>
    document.activeElement?.closest<HTMLElement>("[data-gallery-id]")?.dataset.galleryId;
  const press = async (harness: RenderHarness, key: string) => {
    await harness.act(async () => {
      document.activeElement!.dispatchEvent(
        new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }),
      );
    });
  };

  beforeEach(() => {
    window.localStorage.setItem(STORAGE_KEYS.galleryAspect, "natural");
  });

  it("scrolls the focused row into view when the keyboard moves focus", async () => {
    const harness = await mount();
    const layout = rows(1000);
    const first = cards(harness)[0].querySelector<HTMLButtonElement>(".gallery-card__button")!;
    await harness.act(async () => first.focus());
    await press(harness, "End");
    expect(focusedId()).toBe("999");
    const last = rowOf(layout, "999");
    expect(scroll).toBeCloseTo(GRID_TOP + last.top + last.height - window.innerHeight);
    await press(harness, "Home");
    expect(focusedId()).toBe("0");
    expect(scroll).toBeCloseTo(GRID_TOP);
  });

  it("moves keyboard focus by one screen with Page Up and Page Down", async () => {
    const harness = await mount();
    const layout = rows(1000);
    const perRow = layout[0].items.length;
    const screenRows = layout.filter((row) => row.top <= window.innerHeight).length - 1;
    const first = cards(harness)[0].querySelector<HTMLButtonElement>(".gallery-card__button")!;
    await harness.act(async () => first.focus());
    await press(harness, "PageDown");
    expect(focusedId()).toBe(String(screenRows * perRow));
    await press(harness, "PageUp");
    expect(focusedId()).toBe("0");
  });

  it("keeps the reader's card in place when new images arrive at the head", async () => {
    const listed = Array.from({ length: 1000 }, (_, index) => image(index));
    const load = vi.spyOn(api, "images").mockResolvedValue({
      images: listed, next_cursor: "999", total: 0, favorites: 0, max_bulk_ids: 500,
    });
    let update!: (value: GalleryUpdate) => void;
    function Probe() {
      const [value, setValue] = useState(clean);
      update = setValue;
      return <GalleryView update={value} onNotify={() => {}} />;
    }
    const harness = render(<Probe />);
    harnesses.push(harness);
    await harness.act(async () => { await Promise.resolve(); });
    const before = rowOf(rows(1000), "400");
    const anchoredScroll = GRID_TOP + before.top + 25;
    await scrollTo(harness, anchoredScroll);
    expect(harness.container.querySelector('[data-gallery-id="400"]')).not.toBeNull();

    // One row's worth of new images moves every later card down a row.
    const fresh = rows(1000)[0].items.length;
    load.mockResolvedValue({
      images: [
        ...Array.from({ length: fresh }, (_, index) => image(index - fresh)),
        ...listed.slice(0, 450),
      ],
      next_cursor: "449", total: 0, favorites: 0, max_bulk_ids: 500,
    });
    await harness.act(async () => update({ ...clean, token: 1, pending: true }));
    const after = rowOf(rows(1000 + fresh, -fresh), "400");
    expect(after.top).toBeGreaterThan(before.top);
    expect(scroll).toBeCloseTo(GRID_TOP + after.top + 25);
    expect(harness.container.querySelector('[data-gallery-id="400"]')).not.toBeNull();
  });
});
