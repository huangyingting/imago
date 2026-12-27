import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { NotificationCenter } from "../../src/components/NotificationCenter";
import { StatusBar } from "../../src/components/StatusBar";
import { api } from "../../src/lib/api";
import { adjacentImageAfterDelete, cursorAfterDelete } from "../../src/lib/gallery";
import { GalleryView } from "../../src/views/GalleryView";
import type { ImageRecord, ServiceStatus } from "../../src/types/api";
import type { HeaderAlert, NotificationRecord } from "../../src/hooks/useNotifications";
import { overlay, render } from "../harness";

function makeImage(overrides: Partial<ImageRecord> = {}): ImageRecord {
  const id = overrides.id ?? "abc123";
  return {
    id,
    revision: `rev-${id}`,
    origin: "create",
    path: "2026-08-17-104440.jpg",
    width: 1024,
    height: 1024,
    format: "jpeg",
    size: 1_000_000,
    modified_at: "2026-08-17T10:44:40Z",
    urls: {
      image: `/v1/images/${id}`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
    ...overrides,
  };
}

describe("adjacentImageAfterDelete", () => {
  const first = makeImage({ id: "first", path: "first.jpg" });
  const second = makeImage({ id: "second", path: "second.jpg" });
  const third = makeImage({ id: "third", path: "third.jpg" });

  it("prefers the next image and falls back to the previous image", () => {
    expect(adjacentImageAfterDelete([first, second, third], "second")?.id).toBe(
      "third",
    );
    expect(adjacentImageAfterDelete([first, second, third], "third")?.id).toBe(
      "second",
    );
    expect(adjacentImageAfterDelete([first], "first")).toBeNull();
  });

  it("moves a deleted pagination cursor to the preceding image", () => {
    expect(cursorAfterDelete([first, second, third], "third", "third")).toBe(
      "second",
    );
    expect(cursorAfterDelete([first, second, third], "second", "third")).toBe(
      "third",
    );
  });
});

function notice(action: NotificationRecord["action"]): NotificationRecord {
  return {
    id: 1,
    key: "job:1",
    title: "Image ready",
    description: "a quiet harbour at dawn",
    tone: "success",
    duration: 5_000,
    action,
    priority: 0,
    revision: 0,
    closing: false,
  };
}

describe("NotificationCenter", () => {
  it("does not reserve space without a notification", () => {
    const harness = render(
      <NotificationCenter notifications={[]} onDismiss={() => {}} />,
    );

    expect(harness.container.querySelector(".notification-stack")).toBeNull();
    harness.unmount();
  });

  it("keeps the title and description in one message line", () => {
    const harness = render(
      <NotificationCenter
        notifications={[notice(null)]}
        onDismiss={() => {}}
      />,
    );

    const message = harness.container.querySelector(".notification__message");
    expect(message?.querySelectorAll("p")).toHaveLength(0);
    expect(message?.textContent).toContain("Image ready");
    expect(message?.textContent).toContain("a quiet harbour at dawn");
    expect(message?.querySelector(".notification__title")).not.toBeNull();
    expect(message?.querySelector(".notification__description")).not.toBeNull();
    harness.unmount();
  });

  it("acts on a click anywhere on an actionable message", async () => {
    const onSelect = vi.fn();
    const onDismiss = vi.fn();
    const harness = render(
      <NotificationCenter
        notifications={[notice({ label: "View image", onSelect })]}
        onDismiss={onDismiss}
      />,
    );

    const card = harness.container.querySelector<HTMLElement>(".notification");
    expect(card?.className).toContain("is-actionable");
    await harness.act(async () => {
      card?.click();
    });

    expect(onSelect).toHaveBeenCalledTimes(1);
    expect(onDismiss).toHaveBeenCalledWith(1);
    harness.unmount();
  });

  it("keeps dismissal from triggering the action", async () => {
    const onSelect = vi.fn();
    const onDismiss = vi.fn();
    const harness = render(
      <NotificationCenter
        notifications={[notice({ label: "View image", onSelect })]}
        onDismiss={onDismiss}
      />,
    );

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".notification__close")
        ?.click();
    });

    expect(onSelect).not.toHaveBeenCalled();
    expect(onDismiss).toHaveBeenCalledWith(1);
    harness.unmount();
  });

  it("leaves a message with nothing to act on inert", async () => {
    const onDismiss = vi.fn();
    const harness = render(
      <NotificationCenter
        notifications={[notice(null)]}
        onDismiss={onDismiss}
      />,
    );

    const card = harness.container.querySelector<HTMLElement>(".notification");
    expect(card?.className).not.toContain("is-actionable");
    await harness.act(async () => {
      card?.click();
    });

    expect(onDismiss).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("shows persistent system alerts, orders by severity, and expands overflow in a tray", async () => {
    const onPause = vi.fn();
    const onResume = vi.fn();
    const alerts: HeaderAlert[] = [
      { id: "sys:disk", tone: "warning", title: "Disk nearly full", description: "1.2 GB free" },
      { id: "sys:degraded", tone: "error", title: "Degraded", description: "CUDA OOM" },
    ];
    const harness = render(
      <NotificationCenter
        notifications={[
          { ...notice(null), id: 10, tone: "info", title: "Copied" },
        ]}
        alerts={alerts}
        onDismiss={() => {}}
        onPause={onPause}
        onResume={onResume}
      />,
    );

    // Timed notification takes the primary slot so action feedback stays visible,
    // while the +2 toggle inherits the highest hidden alert severity (error).
    expect(harness.container.querySelector(".notification__title")?.textContent).toBe("Copied");
    const more = harness.container.querySelector<HTMLButtonElement>(".notification-stack__more");
    expect(more?.textContent).toContain("+2");
    expect(more?.className).toContain("is-error");
    expect(harness.container.querySelector(".notification-stack__tray")).toBeNull();

    await harness.act(async () => {
      more?.click();
    });
    expect(onPause).toHaveBeenCalledWith(10);
    const trayTitles = Array.from(
      harness.container.querySelectorAll(".notification-stack__tray .notification__title"),
    ).map((el) => el.textContent);
    expect(trayTitles).toEqual(["Copied", "Degraded", "Disk nearly full"]);

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(harness.container.querySelector(".notification-stack__tray")).toBeNull();
    expect(onResume).toHaveBeenCalledWith(10);
    harness.unmount();
  });

  it("shows the newest timed notification first while flagging an older error in +N", () => {
    const harness = render(
      <NotificationCenter
        notifications={[
          { ...notice(null), id: 1, tone: "error", title: "Recipe load failed" },
          { ...notice(null), id: 2, tone: "success", title: "Image ready" },
        ]}
        onDismiss={() => {}}
      />,
    );

    expect(harness.container.querySelector(".notification__title")?.textContent).toBe("Image ready");
    const more = harness.container.querySelector(".notification-stack__more");
    expect(more?.textContent).toContain("+1");
    expect(more?.className).toContain("is-error");
    harness.unmount();
  });

  it("surfaces persistent alerts directly when no timed notifications are active", () => {
    const alerts: HeaderAlert[] = [
      { id: "sys:disk", tone: "warning", title: "Disk nearly full", description: "2 GB left" },
      { id: "sys:degraded", tone: "error", title: "Degraded", description: "Worker offline" },
    ];
    const harness = render(
      <NotificationCenter
        notifications={[]}
        alerts={alerts}
        onDismiss={() => {}}
      />,
    );

    // Error outranks warning in the primary slot.
    expect(harness.container.querySelector(".notification--error")).not.toBeNull();
    expect(harness.container.querySelector(".notification__title")?.textContent).toBe("Degraded");
    expect(harness.container.querySelector(".notification__close")).toBeNull();
    const more = harness.container.querySelector(".notification-stack__more");
    expect(more?.textContent).toContain("+1");
    expect(more?.className).toContain("is-warning");
    harness.unmount();
  });

  it("marks the capsule for its closing animation", () => {
    const harness = render(
      <NotificationCenter
        notifications={[{ ...notice(null), closing: true }]}
        onDismiss={() => {}}
      />,
    );

    expect(
      harness.container.querySelector(".notification")?.className,
    ).toContain("is-collapsing");
    harness.unmount();
  });
});

describe("StatusBar", () => {
  it("compresses stage progress, ETA, lane meter, and active queue count into two capsules", () => {
    const status = {
      ready: true,
      state: "running",
      stage: "[2/4] Sampling",
      eta_seconds: 18,
      uptime_seconds: 3600,
      last_error: null,
      current: { source: "submitted" },
      queue: {
        completed: 15,
        total: 20,
        pending: 5,
      },
    } as unknown as ServiceStatus;

    const harness = render(
      <StatusBar
        status={status}
        streamState="live"
        counts={{ queued: 2, running: 1, succeeded: 4, failed: 0 }}
        queueOpen={false}
        onToggleQueue={() => {}}
      />,
    );

    const runtime = harness.container.querySelector(".status__runtime");
    expect(runtime?.textContent).toContain("2/4");
    expect(runtime?.textContent).toContain("Sampling");
    expect(runtime?.textContent).toContain("18s");
    const progressFill = runtime?.querySelector<HTMLElement>(".status__runtime-progress > span");
    expect(progressFill?.style.width).toBe("50%");

    const queue = harness.container.querySelector(".status__queue");
    expect(queue?.querySelector(".status__lane-chip")?.textContent).toContain("75%");
    expect(queue?.querySelector<HTMLElement>(".status__lane-fill")?.style.width).toBe("75%");
    expect(queue?.querySelector(".status__badge")?.textContent).toContain("3");
    harness.unmount();
  });
});

describe("GalleryView focus", () => {
  beforeEach(() => {
    // jsdom ships no element scrolling; the drawer resets its own scroll.
    vi.stubGlobal("scrollTo", () => {});
    Element.prototype.scrollTo ??= () => {};
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("resolves and opens a queued render outside the loaded gallery page", async () => {
    const job = makeImage({
      id: "job-1",
      path: "client-a/2026-08-17-104440.jpg",
    });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [
        makeImage({
          id: "wrong-root",
          origin: "batch",
          path: "2026-08-17-104440.jpg",
        }),
      ],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    const resolve = vi.spyOn(api, "resolveImage").mockResolvedValue({
      image: job,
    });
    const handled = vi.fn();
    vi.spyOn(api, "generationData").mockRejectedValue(new Error("offline"));

    const harness = render(
      <GalleryView
        update={{
          token: 0,
          pending: false,
          preserveTail: true,
          deletedIds: [],
        }}
        focus={{
          path: "/data/imago/job-output/2026-08-17-104440.jpg",
          token: 1,
        }}
        onFocusHandled={handled}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    const dialog = document.querySelector('[role="dialog"]');
    expect(dialog).not.toBeNull();
    expect(dialog?.textContent).toContain("2026-08-17-104440.jpg");
    expect(
      dialog
        ?.querySelector<HTMLImageElement>(".viewer__layer--preview")
        ?.src,
    ).toContain("/v1/images/job-1/thumbnail");
    expect(resolve).toHaveBeenCalledWith(
      "/data/imago/job-output/2026-08-17-104440.jpg",
      expect.any(AbortSignal),
    );
    expect(handled).toHaveBeenCalledWith(1);

    await harness.act(async () => {
      overlay().querySelector<HTMLButtonElement>('[aria-label="Close image detail"]')
        ?.click();
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>('[aria-label="Refresh gallery"]')
        ?.click();
      await Promise.resolve();
    });

    expect(overlay().querySelector('[role="dialog"]')).toBeNull();
    expect(resolve).toHaveBeenCalledTimes(1);
    harness.unmount();
  });

  it("moves to the next image after deleting the open image", async () => {
    const first = makeImage({ id: "first", path: "first.jpg" });
    const second = makeImage({ id: "second", path: "second.jpg" });
    const third = makeImage({ id: "third", path: "third.jpg" });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [first, second, third],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    vi.spyOn(api, "generationData").mockResolvedValue({});
    const remove = vi.spyOn(api, "deleteImage").mockResolvedValue();

    const harness = render(
      <GalleryView
        update={{
          token: 0,
          pending: false,
          preserveTail: true,
          deletedIds: [],
        }}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });
    await harness.act(async () => {
      harness.container.querySelectorAll<HTMLButtonElement>(".gallery-card__button")[1]
        ?.click();
    });
    await harness.act(async () => {
      overlay().querySelector<HTMLButtonElement>('[aria-label="Delete image"]')
        ?.click();
    });
    await harness.act(async () => {
      overlay().querySelector<HTMLButtonElement>(
          ".image-delete-dialog .button--danger",
        )
        ?.click();
      await Promise.resolve();
    });

    const dialog = overlay().querySelector('[role="dialog"]');
    expect(remove).toHaveBeenCalledWith("second");
    expect(dialog).not.toBeNull();
    expect(dialog?.textContent).toContain("third.jpg");
    expect(dialog?.textContent).not.toContain("second.jpg");
    const preview = overlay().querySelector<HTMLImageElement>(
      ".viewer__layer--preview",
    );
    expect(preview?.src).toContain("/v1/images/third/thumbnail");
    expect(
      overlay().querySelector(".viewer")?.classList,
    ).not.toContain("is-preview-ready");
    await harness.act(async () => {
      preview?.dispatchEvent(new Event("load"));
    });
    expect(
      overlay().querySelector(".viewer")?.classList,
    ).toContain("is-preview-ready");
    expect(
      harness.container.querySelectorAll(".gallery-card__button"),
    ).toHaveLength(2);
    harness.unmount();
  });

  it("opens the existing delete confirmation from a focused library tile", async () => {
    const first = makeImage({ id: "first", path: "first.jpg" });
    const second = makeImage({ id: "second", path: "second.jpg" });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [first, second],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    vi.spyOn(api, "generationData").mockResolvedValue({});
    const remove = vi.spyOn(api, "deleteImage").mockResolvedValue();

    const harness = render(
      <GalleryView
        update={{
          token: 0,
          pending: false,
          preserveTail: true,
          deletedIds: [],
        }}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });
    const opener = harness.container.querySelector<HTMLButtonElement>(
      '[data-gallery-id="first"] .gallery-card__button',
    )!;

    await harness.act(async () => {
      opener.focus();
      opener.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Delete",
          bubbles: true,
          cancelable: true,
        }),
      );
    });

    expect(overlay().querySelector(".image-delete-modal")).not.toBeNull();
    expect(overlay().textContent).toContain("first.jpg");
    expect(remove).not.toHaveBeenCalled();
    expect(document.activeElement?.textContent?.trim()).toBe("Cancel");
    harness.unmount();
  });

  it("resets loaded layers when the same image id gets a new revision", async () => {
    const original = makeImage({
      id: "same-path",
      revision: "rev-original",
    });
    const replacement = makeImage({
      id: "same-path",
      revision: "rev-replacement",
    });
    vi.spyOn(api, "images")
      .mockResolvedValueOnce({ images: [original], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 })
      .mockResolvedValueOnce({ images: [replacement], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 });
    const metadata = vi.spyOn(api, "generationData").mockResolvedValue({});

    const harness = render(
      <GalleryView
        update={{
          token: 0,
          pending: false,
          preserveTail: true,
          deletedIds: [],
        }}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".gallery-card__button")
        ?.click();
    });
    const firstPreview = overlay().querySelector<HTMLImageElement>(
      ".viewer__layer--preview",
    );
    await harness.act(async () => {
      firstPreview?.dispatchEvent(new Event("load"));
    });
    expect(firstPreview?.classList).toContain("is-loaded");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>('[aria-label="Refresh gallery"]')
        ?.click();
      await Promise.resolve();
    });

    const nextPreview = overlay().querySelector<HTMLImageElement>(
      ".viewer__layer--preview",
    );
    expect(nextPreview).not.toBe(firstPreview);
    expect(nextPreview?.src).not.toBe(firstPreview?.src);
    expect(nextPreview?.classList).not.toContain("is-loaded");
    expect(metadata).toHaveBeenCalledTimes(2);
    harness.unmount();
  });

  it("leaves the grid alone when nothing was asked for", async () => {
    vi.spyOn(api, "images").mockResolvedValue({
      images: [makeImage()],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });

    const harness = render(
      <GalleryView
        update={{
          token: 0,
          pending: false,
          preserveTail: true,
          deletedIds: [],
        }}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(document.querySelector('[role="dialog"]')).toBeNull();
    harness.unmount();
  });
});
