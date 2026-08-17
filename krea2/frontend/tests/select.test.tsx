import { useState } from "react";
import { describe, expect, it } from "vitest";

import { Select } from "../src/components/Select";
import { render } from "./harness";

const OPTIONS = [
  { value: "", label: "Inherit" },
  { value: "euler", label: "euler", hint: "default" },
  { value: "dpmpp_2m", label: "dpmpp_2m" },
];

function Harness({ initial = "" }: { initial?: string }) {
  const [value, setValue] = useState(initial);
  return (
    <Select id="sampler" value={value} onChange={setValue} options={OPTIONS} />
  );
}

function trigger(container: HTMLElement) {
  const node = container.querySelector<HTMLButtonElement>(".select__trigger");
  if (!node) {
    throw new Error("select trigger missing");
  }
  return node;
}

/** The menu is portalled to the body, so it never lives inside the container. */
function options(_container?: HTMLElement) {
  return [...document.querySelectorAll<HTMLElement>(".select__option")];
}

function key(node: HTMLElement, value: string) {
  node.dispatchEvent(
    new KeyboardEvent("keydown", { key: value, bubbles: true }),
  );
}

describe("Select", () => {
  it("stays collapsed until it is opened", async () => {
    const view = render(<Harness />);
    expect(options(view.container)).toHaveLength(0);
    expect(trigger(view.container).getAttribute("aria-expanded")).toBe("false");

    await view.act(() => {
      trigger(view.container).click();
    });

    expect(trigger(view.container).getAttribute("aria-expanded")).toBe("true");
    expect(options(view.container).map((node) => node.textContent)).toEqual([
      "Inherit",
      "eulerdefault",
      "dpmpp_2m",
    ]);
    view.unmount();
  });

  it("commits the option chosen with the keyboard", async () => {
    const view = render(<Harness />);
    await view.act(() => {
      key(trigger(view.container), "ArrowDown");
    });
    await view.act(() => {
      key(trigger(view.container), "ArrowDown");
    });
    await view.act(() => {
      key(trigger(view.container), "Enter");
    });

    expect(trigger(view.container).textContent).toContain("euler");
    expect(options(view.container)).toHaveLength(0);
    view.unmount();
  });

  it("marks the current value as the selected option", async () => {
    const view = render(<Harness initial="dpmpp_2m" />);
    await view.act(() => {
      trigger(view.container).click();
    });

    const selected = options(view.container).filter(
      (node) => node.getAttribute("aria-selected") === "true",
    );
    expect(selected.map((node) => node.textContent)).toEqual(["dpmpp_2m"]);
    view.unmount();
  });

  it("points the combobox at the active option for screen readers", async () => {
    const view = render(<Harness />);
    await view.act(() => {
      trigger(view.container).click();
    });

    const control = trigger(view.container);
    const listId = control.getAttribute("aria-controls");
    expect(control.getAttribute("aria-activedescendant")).toBe(`${listId}-0`);

    await view.act(() => {
      key(control, "End");
    });
    expect(trigger(view.container).getAttribute("aria-activedescendant")).toBe(
      `${listId}-2`,
    );
    view.unmount();
  });

  it("abandons the pending highlight when escape is pressed", async () => {
    const view = render(<Harness />);
    await view.act(() => {
      trigger(view.container).click();
    });
    await view.act(() => {
      key(trigger(view.container), "ArrowDown");
    });
    await view.act(() => {
      key(trigger(view.container), "Escape");
    });

    expect(options(view.container)).toHaveLength(0);
    expect(trigger(view.container).textContent).toContain("Inherit");
    view.unmount();
  });

  it("stays open while the menu scrolls the selected option into view", async () => {
    const view = render(<Harness initial="dpmpp_2m" />);
    await view.act(() => {
      trigger(view.container).click();
    });
    await view.act(() => {
      document
        .querySelector(".select__menu")
        ?.dispatchEvent(new Event("scroll", { bubbles: true }));
      window.dispatchEvent(new Event("resize"));
    });

    expect(options(view.container)).toHaveLength(3);
    view.unmount();
  });

  it("flips above the trigger when the viewport has no room below", async () => {
    const view = render(<Harness />);
    const control = trigger(view.container);
    control.getBoundingClientRect = () =>
      ({ top: 700, bottom: 740 }) as DOMRect;
    Object.defineProperty(window, "innerHeight", {
      configurable: true,
      value: 800,
    });

    await view.act(() => {
      control.click();
    });

    expect(
      document
        .querySelector<HTMLElement>(".select__menu")
        ?.dataset.placement,
    ).toBe("up");
    view.unmount();
  });

  it("closes when a click lands outside the widget", async () => {
    const view = render(<Harness />);
    await view.act(() => {
      trigger(view.container).click();
    });
    await view.act(() => {
      document.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true }));
    });

    expect(options(view.container)).toHaveLength(0);
    view.unmount();
  });
});
