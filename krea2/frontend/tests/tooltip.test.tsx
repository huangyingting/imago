import { createRef } from "react";
import { describe, expect, it } from "vitest";

import { Tooltip } from "../src/components/Tooltip";
import { render } from "./harness";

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
      <Tooltip label="Close panel">
        <button type="button">Close</button>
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
});
