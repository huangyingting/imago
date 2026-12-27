import { createRef } from "react";
import { describe, expect, it, vi } from "vitest";

import { Tooltip } from "../../src/components/ui/Tooltip";
import { render } from "../harness";

function bubbles() {
  return [...document.querySelectorAll<HTMLElement>(".tooltip")];
}

describe("Tooltip", () => {
  it("stays hidden until the anchor is focused", async () => {
    const view = render(
      <Tooltip label="Refresh queue">
        <button type="button">Refresh</button>
      </Tooltip>,
    );
    expect(bubbles()).toHaveLength(0);

    const button = view.container.querySelector("button")!;
    await view.act(() => {
      button.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });

    expect(bubbles().map((node) => node.textContent)).toEqual([
      "Refresh queue",
    ]);
    expect(bubbles()[0].getAttribute("role")).toBe("tooltip");
    // Anchors keep their own accessible name, so the bubble is decorative.
    expect(bubbles()[0].getAttribute("aria-hidden")).toBe("true");
    view.unmount();
  });

  it("hides again on blur and on escape", async () => {
    const view = render(
      <Tooltip label="Panel details">
        <button type="button">Details</button>
      </Tooltip>,
    );
    const button = view.container.querySelector("button")!;

    await view.act(() => {
      button.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(bubbles()).toHaveLength(1);

    await view.act(() => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    expect(bubbles()).toHaveLength(0);

    await view.act(() => {
      button.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    await view.act(() => {
      button.dispatchEvent(new FocusEvent("focusout", { bubbles: true }));
    });
    expect(bubbles()).toHaveLength(0);
    view.unmount();
  });

  it("does not reopen from pointer-induced focus and hides on click", async () => {
    const view = render(
      <Tooltip label="Run action" delay={0}>
        <button type="button">Run</button>
      </Tooltip>,
    );
    const button = view.container.querySelector("button")!;

    await view.act(() => {
      button.dispatchEvent(new Event("pointerover", { bubbles: true }));
    });
    expect(bubbles()).toHaveLength(1);

    await view.act(() => {
      button.dispatchEvent(new Event("pointerdown", { bubbles: true }));
      button.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
      button.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });

    expect(bubbles()).toHaveLength(0);
    view.unmount();
  });

  it("clears a stale tooltip when the pointer moves outside its anchor", async () => {
    const view = render(
      <Tooltip label="Refresh queue" delay={0}>
        <button type="button">Refresh</button>
      </Tooltip>,
    );
    const button = view.container.querySelector("button")!;

    await view.act(() => {
      button.dispatchEvent(new Event("pointerover", { bubbles: true }));
    });
    expect(bubbles()).toHaveLength(1);

    await view.act(() => {
      document.body.dispatchEvent(new Event("pointermove", { bubbles: true }));
    });
    expect(bubbles()).toHaveLength(0);
    view.unmount();
  });

  it("can opt into tap-to-open for informational anchors", async () => {
    const view = render(
      <Tooltip label="Queued, started, and finished" openOnClick>
        <button type="button">Timeline</button>
      </Tooltip>,
    );
    const button = view.container.querySelector("button")!;

    await view.act(() => {
      button.dispatchEvent(new Event("pointerdown", { bubbles: true }));
      button.dispatchEvent(new Event("pointerup", { bubbles: true }));
      button.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
    expect(bubbles().map((node) => node.textContent)).toEqual([
      "Queued, started, and finished",
    ]);

    await view.act(() => {
      document.body.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    });
    expect(bubbles()).toHaveLength(0);
    view.unmount();
  });

  it("renders no wrapper element and keeps the anchor ref", () => {
    const ref = createRef<HTMLButtonElement>();
    const view = render(
      <Tooltip label="Delete image">
        <button type="button" ref={ref}>
          Delete
        </button>
      </Tooltip>,
    );

    expect(view.container.firstElementChild?.tagName).toBe("BUTTON");
    expect(ref.current).toBe(view.container.querySelector("button"));
    view.unmount();
  });

  it("falls back to a visible perpendicular side in a narrow viewport", async () => {
    const rect = (
      left: number,
      top: number,
      width: number,
      height: number,
    ) =>
      ({
        left,
        top,
        width,
        height,
        right: left + width,
        bottom: top + height,
        x: left,
        y: top,
        toJSON: () => ({}),
      }) as DOMRect;
    const bounds = vi
      .spyOn(HTMLElement.prototype, "getBoundingClientRect")
      .mockImplementation(function (this: HTMLElement) {
        return this.classList.contains("tooltip")
          ? rect(0, 0, 280, 90)
          : rect(0, 120, 320, 44);
      });
    const viewport = vi.spyOn(window, "innerWidth", "get").mockReturnValue(320);
    const view = render(
      <Tooltip label="Full queue details" placement="left">
        <button type="button">Job</button>
      </Tooltip>,
    );

    await view.act(() => {
      view.container
        .querySelector("button")
        ?.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });

    expect(bubbles()[0]?.dataset.placement).toBe("top");
    expect(bubbles()[0]?.style.getPropertyValue("--tip-y")).toBe("21px");
    view.unmount();
    bounds.mockRestore();
    viewport.mockRestore();
  });

  it("never renders an empty tooltip bubble when label is blank", async () => {
    const view = render(
      <Tooltip label="   " delay={0}>
        <button type="button">Silent</button>
      </Tooltip>,
    );
    const button = view.container.querySelector("button")!;

    await view.act(() => {
      button.dispatchEvent(new Event("pointerover", { bubbles: true }));
      button.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(bubbles()).toHaveLength(0);
    view.unmount();
  });
});
