import { useRef, useState } from "react";
import { describe, expect, it } from "vitest";

import { useDismissiblePopover } from "../../src/hooks/useDismissiblePopover";
import { render } from "../harness";

function MenuProbe() {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popover = useDismissiblePopover({
    open,
    containerRef,
    triggerRef,
    onOpen: () => setOpen(true),
    onClose: () => setOpen(false),
    initialFocusSelector: '[role="menuitem"]',
    keyboardNavigation: true,
  });
  return (
    <>
      <div ref={containerRef} onBlur={popover.onBlur}>
        <button
          ref={triggerRef}
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((current) => !current)}
          onKeyDown={popover.onTriggerKeyDown}
        >
          Open
        </button>
        {open && (
          <div role="menu">
            <button type="button" role="menuitem">First</button>
            <button type="button" role="menuitem">Second</button>
            <button type="button" role="menuitem">Third</button>
          </div>
        )}
      </div>
      <button type="button">Outside</button>
    </>
  );
}

describe("dismissible popover", () => {
  it("opens at the requested edge from the menu button", async () => {
    const harness = render(<MenuProbe />);
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      '[aria-expanded="false"]',
    )!;
    await harness.act(async () => {
      trigger.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }),
      );
      await new Promise((resolve) => window.requestAnimationFrame(resolve));
    });

    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    expect(document.activeElement?.textContent).toBe("Third");
    harness.unmount();
  });

  it("cycles menu focus and restores the trigger on Escape", async () => {
    const harness = render(<MenuProbe />);
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      '[aria-expanded="false"]',
    )!;
    await harness.act(async () => {
      trigger.click();
      await new Promise((resolve) => window.requestAnimationFrame(resolve));
    });
    expect(document.activeElement?.textContent).toBe("First");

    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }),
      );
    });
    expect(document.activeElement?.textContent).toBe("Third");

    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Home", bubbles: true }),
      );
    });
    expect(document.activeElement?.textContent).toBe("First");

    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
    expect(document.activeElement).toBe(trigger);
    harness.unmount();
  });

  it("closes when focus or a pointer moves outside", async () => {
    const harness = render(<MenuProbe />);
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      '[aria-expanded="false"]',
    )!;
    const outside = [...harness.container.querySelectorAll("button")].find(
      (button) => button.textContent === "Outside",
    )!;
    await harness.act(async () => {
      trigger.click();
      await new Promise((resolve) => window.requestAnimationFrame(resolve));
    });

    await harness.act(() => {
      outside.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    });
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
    harness.unmount();
  });
});
