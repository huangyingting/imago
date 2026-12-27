import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../../src/lib/api";
import type { NotificationInput } from "../../src/hooks/useNotifications";
import type { ImageRecord } from "../../src/types/api";
import { GalleryView } from "../../src/views/GalleryView";
import { overlay, render, type RenderHarness } from "../harness";

function image(id: string): ImageRecord {
  return {
    id,
    revision: `rev-${id}`,
    origin: "create",
    path: `job/${id}.jpg`,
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

function view(onNotify: (input: NotificationInput) => void = () => {}) {
  return (
    <GalleryView
      update={{
        token: 0,
        pending: false,
        preserveTail: true,
        deletedIds: [],
      }}
      onNotify={onNotify}
    />
  );
}

function cards(harness: RenderHarness) {
  return [
    ...harness.container.querySelectorAll<HTMLButtonElement>(
      ".gallery-card__button",
    ),
  ];
}

function selectionButton(harness: RenderHarness, label: string) {
  return [
    ...harness.container.querySelectorAll<HTMLButtonElement>(
      ".gallery-selection button",
    ),
  ].find((button) => button.textContent?.trim() === label);
}

async function enterSelection(harness: RenderHarness) {
  await harness.act(async () => {
    harness.container.querySelector<HTMLButtonElement>('[aria-label="Select images"]')
      ?.click();
    await Promise.resolve();
  });
}

async function mount(
  catalog: ImageRecord[],
  onNotify?: (input: NotificationInput) => void,
) {
  vi.spyOn(api, "images").mockResolvedValue({
    images: catalog,
    next_cursor: null,
    total: catalog.length,
    favorites: 0, max_bulk_ids: 500,
  });
  const harness = render(view(onNotify));
  await harness.act(async () => {
    await Promise.resolve();
  });
  return harness;
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Gallery selection", () => {
  it("selects a contiguous run with shift and deletes it in one request", async () => {
    const notes: NotificationInput[] = [];
    const harness = await mount(
      ["one", "two", "three", "four"].map(image),
      (input) => notes.push(input),
    );
    const remove = vi.spyOn(api, "deleteImages").mockResolvedValue({
      deleted: ["one", "two", "three"],
      missing: [],
      failed: [],
    });

    await enterSelection(harness);
    expect(cards(harness)[0]?.getAttribute("aria-pressed")).toBe("false");

    await harness.act(async () => {
      cards(harness)[0]?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      cards(harness)[2]?.dispatchEvent(
        new MouseEvent("click", { bubbles: true, shiftKey: true }),
      );
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector(".gallery-selection__count")?.textContent,
    ).toBe("3 selected");
    expect(cards(harness)[1]?.getAttribute("aria-pressed")).toBe("true");
    expect(cards(harness)[3]?.getAttribute("aria-pressed")).toBe("false");
    // Selecting must never open the detail drawer.
    expect(overlay().querySelector(".image-detail")).toBeNull();

    await harness.act(async () => {
      selectionButton(harness, "Delete")?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      selectionButton(harness, "Delete")?.click();
      await Promise.resolve();
    });

    expect(remove).toHaveBeenCalledWith(["one", "two", "three"]);
    expect(cards(harness)).toHaveLength(1);
    expect(harness.container.textContent).toContain("four.jpg");
    expect(harness.container.querySelector(".gallery-selection")).toBeNull();
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Select images",
    );
    expect(notes[0]?.title).toBe("Moved 3 images to the trash");
    harness.unmount();
  });

  it("requires a confirmation before deleting", async () => {
    const harness = await mount([image("one")]);
    const remove = vi.spyOn(api, "deleteImages");

    await enterSelection(harness);
    await harness.act(async () => {
      cards(harness)[0]?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      selectionButton(harness, "Delete")?.click();
      await Promise.resolve();
    });

    expect(harness.container.textContent).toContain("Move 1 to the trash?");
    const question = harness.container.querySelector<HTMLElement>(
      ".gallery-selection__confirm",
    )!;
    const keep = selectionButton(harness, "Keep")!;
    expect(document.activeElement).toBe(keep);
    expect(keep.getAttribute("aria-describedby")).toBe(question.id);
    await harness.act(async () => {
      keep.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
      await Promise.resolve();
    });

    expect(remove).not.toHaveBeenCalled();
    expect(document.activeElement?.textContent?.trim()).toBe("Delete");
    expect(
      harness.container.querySelector(".gallery-selection__count")?.textContent,
    ).toBe("1 selected");

    const selectedCard = cards(harness)[0]!;
    await harness.act(async () => {
      selectedCard.focus();
      selectedCard.dispatchEvent(new KeyboardEvent("keydown", {
        key: "Delete",
        bubbles: true,
        cancelable: true,
      }));
    });
    expect(document.activeElement?.textContent?.trim()).toBe("Keep");
    await harness.act(async () => {
      selectionButton(harness, "Keep")?.click();
    });
    expect(document.activeElement).toBe(selectedCard);
    harness.unmount();
  });

  it("keeps a failed bulk deletion actionable and focused", async () => {
    const harness = await mount([image("one")]);
    const remove = vi
      .spyOn(api, "deleteImages")
      .mockRejectedValue(new Error("disk is busy"));

    await enterSelection(harness);
    await harness.act(async () => {
      cards(harness)[0]?.click();
    });
    await harness.act(async () => {
      selectionButton(harness, "Delete")?.click();
    });
    const confirmDelete = selectionButton(harness, "Delete")!;
    await harness.act(async () => {
      confirmDelete.focus();
      confirmDelete.click();
      await Promise.resolve();
    });

    expect(remove).toHaveBeenCalledWith(["one"]);
    expect(harness.container.textContent).toContain("Move 1 to the trash?");
    expect(document.activeElement).toBe(confirmDelete);
    expect(confirmDelete.disabled).toBe(false);
    harness.unmount();
  });

  it("keeps only partial bulk-delete failures selected for retry", async () => {
    const harness = await mount([
      image("one"),
      image("two"),
      image("three"),
    ]);
    vi.spyOn(api, "deleteImages").mockResolvedValue({
      deleted: ["one"],
      missing: [],
      failed: ["two", "three"],
    });

    await enterSelection(harness);
    await harness.act(async () => {
      selectionButton(harness, "Select loaded")?.click();
    });
    await harness.act(async () => {
      selectionButton(harness, "Delete")?.click();
    });
    const confirmDelete = selectionButton(harness, "Delete")!;
    await harness.act(async () => {
      confirmDelete.focus();
      confirmDelete.click();
      await Promise.resolve();
    });

    expect(cards(harness)).toHaveLength(2);
    expect(harness.container.textContent).toContain("2 selected");
    expect(harness.container.textContent).toContain("Move 2 to the trash?");
    expect(document.activeElement).toBe(confirmDelete);
    harness.unmount();
  });

  it("downloads the selection as an archive", async () => {
    const harness = await mount([image("one"), image("two")]);
    const archive = vi
      .spyOn(api, "archiveImages")
      .mockResolvedValue(new Blob(["zip"], { type: "application/zip" }));
    const createObjectURL = vi.fn(() => "blob:archive");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL,
      revokeObjectURL,
    });

    await enterSelection(harness);
    await harness.act(async () => {
      selectionButton(harness, "Select loaded")?.click();
      await Promise.resolve();
    });
    expect(
      harness.container.querySelector(".gallery-selection__count")?.textContent,
    ).toBe("2 selected");

    await harness.act(async () => {
      selectionButton(harness, "Download")?.click();
      await Promise.resolve();
    });

    expect(archive).toHaveBeenCalledWith(["one", "two"]);
    expect(createObjectURL).toHaveBeenCalledOnce();
    vi.unstubAllGlobals();
    harness.unmount();
  });

  it("opens the detail drawer when selection mode is off", async () => {
    vi.stubGlobal("scrollTo", () => {});
    Element.prototype.scrollTo ??= () => {};
    const harness = await mount([image("one")]);
    await harness.act(async () => {
      cards(harness)[0]?.click();
      await Promise.resolve();
    });
    expect(overlay().querySelector(".image-detail")).not.toBeNull();
    harness.unmount();
  });
});

describe("Gallery favourites", () => {
  it("marks a tile optimistically and filters the grid to saved images", async () => {
    const listing = vi.spyOn(api, "images").mockResolvedValue({
      images: [image("one"), image("two")],
      next_cursor: null,
      total: 2,
      favorites: 0, max_bulk_ids: 500,
    });
    const harness = render(view());
    await harness.act(async () => {
      await Promise.resolve();
    });

    let settle: ((value: { image: ImageRecord; favorites: number }) => void) | null =
      null;
    const setFavorite = vi.spyOn(api, "setFavorite").mockReturnValue(
      new Promise((done) => {
        settle = done as typeof settle;
      }) as ReturnType<typeof api.setFavorite>,
    );

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".gallery-card__favorite")
        ?.click();
      await Promise.resolve();
    });

    expect(setFavorite).toHaveBeenCalledWith("one", true);
    // The tile flips before the service answers.
    expect(
      harness.container.querySelector(".gallery-card__favorite")
        ?.getAttribute("aria-pressed"),
    ).toBe("true");
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        ".gallery-card__favorite",
      )?.disabled,
    ).toBe(true);

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        ".gallery-card__favorite",
      )?.click();
      await Promise.resolve();
    });
    expect(setFavorite).toHaveBeenCalledTimes(1);

    await harness.act(async () => {
      settle?.({ image: image("one"), favorites: 1 });
      await Promise.resolve();
    });
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        ".gallery-card__favorite",
      )?.disabled,
    ).toBe(false);

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>('[aria-label="Show saved images only"]')
        ?.click();
      await Promise.resolve();
    });

    expect(listing).toHaveBeenLastCalledWith(
      50,
      null,
      expect.any(AbortSignal),
      { query: undefined, origin: undefined, favorite: true },
    );
    harness.unmount();
  });

  it("retires a tile that is unsaved inside the saved-only view", async () => {
    vi.spyOn(api, "images").mockResolvedValue({
      images: [{ ...image("one"), favorite: true }],
      next_cursor: null,
      total: 1,
      favorites: 1, max_bulk_ids: 500,
    });
    const harness = render(view());
    await harness.act(async () => {
      await Promise.resolve();
    });

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
          '[aria-label="Show saved images only"]',
        )
        ?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      await Promise.resolve();
    });
    expect(harness.container.querySelectorAll(".gallery-card").length).toBe(1);

    vi.spyOn(api, "setFavorite").mockResolvedValue({
      image: image("one"),
      favorites: 0,
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".gallery-card__favorite")
        ?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(harness.container.querySelectorAll(".gallery-card").length).toBe(0);
    expect(harness.container.textContent).toContain("Nothing saved yet");
    harness.unmount();
  });

  it("rolls the tile back when the service rejects the mark", async () => {
    const notes: NotificationInput[] = [];
    vi.spyOn(api, "images").mockResolvedValue({
      images: [image("one")],
      next_cursor: null,
      total: 1,
      favorites: 0, max_bulk_ids: 500,
    });
    const harness = render(view((input) => notes.push(input)));
    await harness.act(async () => {
      await Promise.resolve();
    });
    vi.spyOn(api, "setFavorite").mockRejectedValue(new Error("disk is full"));

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".gallery-card__favorite")
        ?.click();
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector(".gallery-card__favorite")
        ?.getAttribute("aria-pressed"),
    ).toBe("false");
    expect(notes[0]?.title).toBe("Could not save the image");
    harness.unmount();
  });
});
