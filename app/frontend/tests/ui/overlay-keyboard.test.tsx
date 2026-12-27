import { useState } from "react";
import { describe, expect, it } from "vitest";

import { Modal } from "../../src/components/ui/Modal";
import { Select } from "../../src/components/ui/Select";
import { render } from "../harness";

function NestedDialogs() {
  const [outerOpen, setOuterOpen] = useState(false);
  const [innerOpen, setInnerOpen] = useState(false);
  return (
    <>
      <button type="button" onClick={() => setOuterOpen(true)}>
        Open outer
      </button>
      {outerOpen && (
        <Modal
          title="Outer"
          closeLabel="Close outer"
          onClose={() => setOuterOpen(false)}
        >
          <button type="button" onClick={() => setInnerOpen(true)}>
            Open inner
          </button>
          {innerOpen && (
            <Modal
              title="Inner"
              closeLabel="Close inner"
              onClose={() => setInnerOpen(false)}
            >
              <button type="button">Inner action</button>
            </Modal>
          )}
        </Modal>
      )}
    </>
  );
}

function DialogSelect() {
  const [open, setOpen] = useState(true);
  const [value, setValue] = useState("a");
  return open ? (
    <Modal title="Picker" closeLabel="Close picker" onClose={() => setOpen(false)}>
      <Select
        id="dialog-select"
        value={value}
        onChange={setValue}
        options={[
          { value: "a", label: "Alpha" },
          { value: "b", label: "Beta" },
        ]}
      />
    </Modal>
  ) : null;
}

describe("overlay keyboard handling", () => {
  it("lets only the topmost dialog handle Escape", async () => {
    const harness = render(<NestedDialogs />);
    const button = (label: string) => [
      ...document.querySelectorAll<HTMLButtonElement>("button"),
    ].find((candidate) => candidate.textContent === label)!;

    await harness.act(() => {
      button("Open outer").focus();
      button("Open outer").click();
    });
    const innerTrigger = button("Open inner");
    await harness.act(() => {
      innerTrigger.focus();
      innerTrigger.click();
    });
    expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(2);

    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(1);
    expect(document.querySelector('[role="dialog"]')?.textContent).toContain(
      "Outer",
    );
    expect(document.activeElement).toBe(innerTrigger);

    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(document.activeElement?.textContent).toBe("Open outer");
    harness.unmount();
  });

  it("does not close a dialog when Escape dismisses its select", async () => {
    const harness = render(<DialogSelect />);
    const select = document.querySelector<HTMLButtonElement>("#dialog-select")!;
    await harness.act(() => {
      select.click();
    });
    expect(select.getAttribute("aria-expanded")).toBe("true");

    await harness.act(() => {
      select.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(select.getAttribute("aria-expanded")).toBe("false");
    expect(document.querySelector('[role="dialog"]')).not.toBeNull();
    harness.unmount();
  });
});
