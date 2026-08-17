import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { NotificationCenter } from "../src/components/NotificationCenter";
import { api } from "../src/lib/api";
import { GalleryView, findFocused } from "../src/views/GalleryView";
import { matchesOutputPath } from "../src/lib/images";
import type { ImageRecord } from "../src/types/api";
import type { NotificationRecord } from "../src/hooks/useNotifications";
import { render } from "./harness";

function makeImage(overrides: Partial<ImageRecord> = {}): ImageRecord {
  return {
    id: "abc123",
    origin: "job",
    path: "2026-08-17-104440.jpg",
    width: 1024,
    height: 1024,
    format: "jpeg",
    size: 1_000_000,
    modified_at: "2026-08-17T10:44:40Z",
    urls: {
      image: "/v1/images/abc123/file",
      thumbnail: "/v1/images/abc123/thumbnail",
      generation_data: "/v1/images/abc123/generation-data",
    },
    ...overrides,
  };
}

describe("matchesOutputPath", () => {
  it("matches a record against the absolute path a job reports", () => {
    const image = makeImage();

    expect(
      matchesOutputPath(image, "/data/krea2/job-output/2026-08-17-104440.jpg"),
    ).toBe(true);
    expect(matchesOutputPath(image, "2026-08-17-104440.jpg")).toBe(true);
  });

  it("does not match on a partial file name", () => {
    const image = makeImage({ path: "440.jpg" });

    // Without the separator this would match the tail of the real output.
    expect(
      matchesOutputPath(image, "/data/krea2/job-output/2026-08-17-104440.jpg"),
    ).toBe(false);
  });

  it("ignores records with no path", () => {
    expect(matchesOutputPath(makeImage({ path: "" }), "/out/a.jpg")).toBe(false);
    expect(matchesOutputPath(makeImage(), "")).toBe(false);
  });
});

describe("findFocused", () => {
  it("prefers the job output over a source image of the same name", () => {
    const source = makeImage({
      id: "source-1",
      origin: "source",
      path: "VM01/2026-08-17-104440.jpg",
    });
    const job = makeImage({ id: "job-1" });

    expect(
      findFocused([source, job], "/data/krea2/job-output/2026-08-17-104440.jpg")
        ?.id,
    ).toBe("job-1");
  });

  it("returns null while the catalog has not listed the render yet", () => {
    expect(findFocused([makeImage()], "/data/krea2/job-output/other.jpg")).toBe(
      null,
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
    createdAt: 0,
  };
}

describe("NotificationCenter", () => {
  it("acts on a click anywhere on an actionable message", async () => {
    const onSelect = vi.fn();
    const onDismiss = vi.fn();
    const harness = render(
      <NotificationCenter
        notifications={[notice({ label: "View image", onSelect })]}
        onDismiss={onDismiss}
        onPause={() => {}}
        onResume={() => {}}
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
        onPause={() => {}}
        onResume={() => {}}
      />,
    );

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".notification__close")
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
        onPause={() => {}}
        onResume={() => {}}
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

  it("opens the render a finished job points at", async () => {
    const job = makeImage({ id: "job-1" });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [makeImage({ id: "other", path: "2026-08-17-100000.jpg" }), job],
      next_cursor: null,
    });
    vi.spyOn(api, "generationData").mockRejectedValue(new Error("offline"));

    const harness = render(
      <GalleryView
        revision={0}
        focus={{
          path: "/data/krea2/job-output/2026-08-17-104440.jpg",
          token: 1,
        }}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
    });

    const dialog = document.querySelector('[role="dialog"]');
    expect(dialog).not.toBeNull();
    expect(dialog?.textContent).toContain("2026-08-17-104440.jpg");
    harness.unmount();
  });

  it("leaves the grid alone when nothing was asked for", async () => {
    vi.spyOn(api, "images").mockResolvedValue({
      images: [makeImage()],
      next_cursor: null,
    });

    const harness = render(<GalleryView revision={0} onNotify={() => {}} />);
    await harness.act(async () => {
      await Promise.resolve();
    });

    expect(document.querySelector('[role="dialog"]')).toBeNull();
    harness.unmount();
  });
});
