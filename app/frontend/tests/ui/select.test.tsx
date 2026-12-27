import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { Select } from "../../src/components/ui/Select";
import { render } from "../harness";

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
  it("does not open a disabled picker", async () => {
    const change = vi.fn();
    const view = render(
      <Select id="busy" disabled value="" options={OPTIONS} onChange={change} />,
    );
    expect(trigger(view.container).disabled).toBe(true);
    await view.act(() => { trigger(view.container).click(); });
    expect(options()).toHaveLength(0);
    expect(change).not.toHaveBeenCalled();
    view.unmount();
  });

  it("keeps compact styling and an accessible name on its portalled menu", async () => {
    const view = render(
      <Select
        id="lora"
        compact
        ariaLabel="Add a LoRA"
        placeholder="Add a LoRA…"
        value=""
        options={[{ value: "grain", label: "Grain" }]}
        onChange={vi.fn()}
      />,
    );
    expect(trigger(view.container).getAttribute("aria-label")).toBe("Add a LoRA");
    expect(view.container.querySelector(".select")?.hasAttribute("data-compact")).toBe(true);
    await view.act(() => { trigger(view.container).click(); });
    const menu = document.querySelector(".select__menu");
    expect(menu?.hasAttribute("data-compact")).toBe(true);
    expect(menu?.getAttribute("aria-labelledby")).toBe("lora");
    expect(options().map((node) => node.textContent)).toEqual(["Grain"]);
    view.unmount();
  });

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

  it("carries trigger density to the portal and updates it after resizing", async () => {
    const view = render(
      <Select id="compact" compact value="" options={OPTIONS} onChange={vi.fn()} />,
    );
    const control = trigger(view.container);
    control.style.minHeight = "28px";
    control.style.fontSize = "11px";
    control.style.paddingBlock = "4px";
    await view.act(() => control.click());
    const menu = document.querySelector<HTMLElement>(".select__menu")!;
    expect(menu.parentElement).toBe(document.body);
    expect(menu.style.getPropertyValue("--menu-control-height")).toBe("28px");
    expect(menu.style.getPropertyValue("--menu-control-font-size")).toBe("11px");
    expect(menu.style.getPropertyValue("--menu-control-padding-block")).toBe("4px");
    control.style.minHeight = "44px";
    await view.act(() => { window.dispatchEvent(new Event("resize")); });
    expect(menu.style.getPropertyValue("--menu-control-height")).toBe("44px");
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

  it("finds an option by typing its label", async () => {
    const view = render(<Harness />);
    const control = trigger(view.container);
    await view.act(() => {
      key(control, "d");
    });

    const listId = control.getAttribute("aria-controls");
    expect(control.getAttribute("aria-expanded")).toBe("true");
    expect(control.getAttribute("aria-activedescendant")).toBe(`${listId}-2`);

    await view.act(() => {
      key(control, "Enter");
    });
    expect(control.textContent).toContain("dpmpp_2m");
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

  it("keeps keyboard navigation visible by scrolling only the menu", async () => {
    const view = render(<Harness />);
    await view.act(() => { trigger(view.container).click(); });
    const menu = document.querySelector<HTMLElement>(".select__menu");
    if (!menu) throw new Error("missing menu");
    const last = options().at(-1);
    if (!last) throw new Error("missing option");
    Object.defineProperty(menu, "clientHeight", { value: 100 });
    Object.defineProperty(last, "offsetTop", { value: 160 });
    Object.defineProperty(last, "offsetHeight", { value: 34 });
    await view.act(() => { key(trigger(view.container), "End"); });
    expect(menu.scrollTop).toBe(94);
    await view.act(() => { key(trigger(view.container), "Home"); });
    expect(menu.scrollTop).toBe(0);
    expect(trigger(view.container).getAttribute("aria-expanded")).toBe("true");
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

  it("keeps the portalled menu within the trigger width", async () => {
    const view = render(<Harness />);
    const control = trigger(view.container);
    control.getBoundingClientRect = () =>
      ({
        left: 24,
        right: 244,
        top: 100,
        bottom: 134,
        width: 220,
        height: 34,
      }) as DOMRect;
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: 800,
    });

    await view.act(() => {
      control.click();
    });

    const menu = document.querySelector<HTMLElement>(".select__menu");
    expect(menu?.style.getPropertyValue("--menu-w")).toBe("220px");
    expect(menu?.style.getPropertyValue("--menu-x")).toBe("24px");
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
