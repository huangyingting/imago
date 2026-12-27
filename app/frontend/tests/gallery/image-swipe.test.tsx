import { beforeEach, describe, expect, it, vi } from "vitest";

import { ImageDetailDrawer } from "../../src/components/ImageDetailDrawer";
import { api } from "../../src/lib/api";
import type { ImageRecord } from "../../src/types/api";
import { overlay, render } from "../harness";

const image: ImageRecord = {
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

interface Point {
  x: number;
  y: number;
  type?: string;
  id?: number;
}

function swipe(from: Point, to: Point) {
  const stage = overlay().querySelector(".image-detail__stage");
  if (!stage) {
    throw new Error("stage missing");
  }
  const pointerType = from.type ?? "touch";
  const pointerId = from.id ?? 1;
  const make = (type: string, at: Point) =>
    new PointerEvent(type, {
      bubbles: true,
      clientX: at.x,
      clientY: at.y,
      pointerId,
      pointerType,
    });
  stage.dispatchEvent(make("pointerdown", from));
  stage.dispatchEvent(make("pointerup", to));
}

async function mount(
  props: Partial<Parameters<typeof ImageDetailDrawer>[0]> = {},
) {
  const harness = render(
    <ImageDetailDrawer
      image={image}
      onClose={() => {}}
      onDeleted={() => {}}
      onNotify={() => {}}
      {...props}
    />,
  );
  await harness.act(async () => {
    await Promise.resolve();
  });
  return harness;
}

beforeEach(() => {
  vi.stubGlobal("scrollTo", () => {});
  Element.prototype.scrollTo ??= () => {};
  vi.spyOn(api, "generationData").mockResolvedValue({
    prompt: { positive: "A quiet harbour.", user: "A quiet harbour.", negative: "" },
  } as Awaited<ReturnType<typeof api.generationData>>);
  if (typeof PointerEvent === "undefined") {
    // jsdom ships MouseEvent but not PointerEvent.
    class Stub extends MouseEvent {
      pointerId: number;
      pointerType: string;
      constructor(type: string, init: PointerEventInit = {}) {
        super(type, init);
        this.pointerId = init.pointerId ?? 0;
        this.pointerType = init.pointerType ?? "";
      }
    }
    vi.stubGlobal("PointerEvent", Stub);
  }
});

describe("Swiping the image detail dialog", () => {
  it("pages forward when the image is dragged to the left", async () => {
    const onNext = vi.fn();
    const onPrevious = vi.fn();
    const harness = await mount({ onNext, onPrevious });

    await harness.act(async () => {
      swipe({ x: 300, y: 200 }, { x: 100, y: 210 });
    });

    expect(onNext).toHaveBeenCalledTimes(1);
    expect(onPrevious).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("pages back when the image is dragged to the right", async () => {
    const onNext = vi.fn();
    const onPrevious = vi.fn();
    const harness = await mount({ onNext, onPrevious });

    await harness.act(async () => {
      swipe({ x: 100, y: 200 }, { x: 300, y: 190 });
    });

    expect(onPrevious).toHaveBeenCalledTimes(1);
    expect(onNext).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("ignores a tap, so opening a control never pages the set", async () => {
    const onNext = vi.fn();
    const harness = await mount({ onNext, onPrevious: () => {} });

    await harness.act(async () => {
      swipe({ x: 200, y: 200 }, { x: 188, y: 203 });
    });

    expect(onNext).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("leaves a mostly vertical drag to the scroller underneath", async () => {
    const onNext = vi.fn();
    const harness = await mount({ onNext, onPrevious: () => {} });

    await harness.act(async () => {
      swipe({ x: 300, y: 100 }, { x: 220, y: 400 });
    });

    expect(onNext).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("ignores mouse drags, which belong to text selection", async () => {
    const onNext = vi.fn();
    const harness = await mount({ onNext, onPrevious: () => {} });

    await harness.act(async () => {
      swipe({ x: 300, y: 200, type: "mouse" }, { x: 100, y: 200, type: "mouse" });
    });

    expect(onNext).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("does nothing when there is no neighbour in that direction", async () => {
    const onPrevious = vi.fn();
    const harness = await mount({ onNext: null, onPrevious });

    await harness.act(async () => {
      swipe({ x: 300, y: 200 }, { x: 100, y: 200 });
    });

    expect(onPrevious).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("ignores a release that belongs to a different finger", async () => {
    const onNext = vi.fn();
    const harness = await mount({ onNext });

    const stage = overlay().querySelector(".image-detail__stage");
    const make = (type: string, x: number, id: number) =>
      new PointerEvent(type, {
        bubbles: true,
        clientX: x,
        clientY: 200,
        pointerId: id,
        pointerType: "touch",
      });

    await harness.act(async () => {
      stage?.dispatchEvent(make("pointerdown", 300, 1));
      stage?.dispatchEvent(make("pointerup", 100, 2));
    });

    expect(onNext).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("renders the dialog on the body so a transformed ancestor cannot trap it", async () => {
    const harness = await mount();

    // A `position: fixed` overlay nested inside the animated view wrapper
    // would resolve against that wrapper instead of the viewport.
    expect(harness.container.querySelector(".lightbox")).toBeNull();
    expect(document.body.querySelector(".lightbox")).not.toBeNull();
    harness.unmount();
  });
});
