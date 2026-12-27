import { useState } from "react";
import { describe, expect, it } from "vitest";

import { SegmentedControl } from "../../src/components/ui/SegmentedControl";
import { render } from "../harness";

function SizeProbe({ initial = "m" }: { initial?: string }) {
  const [size, setSize] = useState(initial);
  return (
    <SegmentedControl
      ariaLabel="Size"
      options={[
        { id: "s", label: "Small" },
        { id: "m", label: "Medium" },
        { id: "x", label: "Unavailable", disabled: true },
        { id: "l", label: "Large" },
      ]}
      value={size}
      onChange={setSize}
    />
  );
}

function radios(container: HTMLElement) {
  return [...container.querySelectorAll<HTMLButtonElement>('[role="radio"]')];
}

function checked(container: HTMLElement) {
  return container.querySelector<HTMLButtonElement>('[aria-checked="true"]');
}

async function press(harness: ReturnType<typeof render>, key: string) {
  await harness.act(() => {
    (document.activeElement as HTMLElement).dispatchEvent(
      new KeyboardEvent("keydown", { key, bubbles: true }),
    );
  });
}

describe("SegmentedControl", () => {
  it("is a named radio group whose chosen option is the only tab stop", () => {
    const harness = render(<SizeProbe />);
    const group = harness.container.querySelector('[role="radiogroup"]');
    expect(group?.getAttribute("aria-label")).toBe("Size");
    expect(radios(harness.container).map((radio) => radio.tabIndex)).toEqual([-1, 0, -1, -1]);
    harness.unmount();
  });

  it("chooses with the arrow keys, Home and End, skipping disabled options", async () => {
    const harness = render(<SizeProbe />);
    checked(harness.container)!.focus();

    await press(harness, "ArrowRight");
    expect(checked(harness.container)?.textContent).toBe("Large");
    expect(document.activeElement).toBe(checked(harness.container));

    await press(harness, "ArrowRight");
    expect(checked(harness.container)?.textContent).toBe("Small");

    await press(harness, "End");
    expect(checked(harness.container)?.textContent).toBe("Large");

    await press(harness, "ArrowLeft");
    expect(checked(harness.container)?.textContent).toBe("Medium");

    await press(harness, "Home");
    expect(checked(harness.container)?.textContent).toBe("Small");
    expect(radios(harness.container).map((radio) => radio.tabIndex)).toEqual([0, -1, -1, -1]);
    harness.unmount();
  });

  it("keeps a tab stop when the value is not an enabled option", () => {
    const harness = render(<SizeProbe initial="x" />);
    expect(radios(harness.container).map((radio) => radio.tabIndex)).toEqual([0, -1, -1, -1]);
    harness.unmount();
  });
});
