import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ConfirmDialog,
  Field,
  HelpTip,
  IconButton,
  SearchInput,
  Switch,
  ZoomHud,
  fieldControlDescription,
} from "../src/components/ui";
import { overlay, render, type RenderHarness } from "./harness";

let harness: RenderHarness | null = null;

afterEach(() => {
  harness?.unmount();
  harness = null;
});

describe("shared UI primitives", () => {
  it("IconButton renders variant/danger/active classes and accessible label", async () => {
    const onClick = vi.fn();
    harness = render(
      <IconButton
        label="Delete item"
        tooltip={false}
        variant="quiet"
        danger
        size="sm"
        active
        onClick={onClick}
      >
        <span>×</span>
      </IconButton>,
    );

    const btn = harness.container.querySelector("button")!;
    expect(btn.getAttribute("aria-label")).toBe("Delete item");
    expect(btn.className).toContain("icon-button--quiet");
    expect(btn.className).toContain("icon-button--danger");
    expect(btn.className).toContain("icon-button--sm");
    expect(btn.className).toContain("is-active");

    await harness.act(() => {
      btn.click();
    });
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("Switch renders accessible checkbox switch and toggles on click", async () => {
    const onChange = vi.fn();
    harness = render(
      <Switch
        id="demo-switch"
        checked={false}
        onChange={onChange}
        label="Enable demo"
      />,
    );

    const input = harness.container.querySelector('input[type="checkbox"]') as HTMLInputElement;
    expect(input.id).toBe("demo-switch");
    expect(input.checked).toBe(false);
    expect(harness.container.querySelector("label.field__switch")?.textContent).toBe(
      "Enable demo",
    );

    await harness.act(() => {
      input.click();
    });
    expect(onChange).toHaveBeenCalledWith(true);
  });

  it("SearchInput renders clear action only when non-empty and clears value", async () => {
    const onChange = vi.fn();
    harness = render(
      <SearchInput
        value="portrait"
        onChange={onChange}
        placeholder="Search"
        ariaLabel="Search gallery"
        clearLabel="Clear search"
      />,
    );

    const input = harness.container.querySelector('input[type="search"]') as HTMLInputElement;
    expect(input.value).toBe("portrait");
    const clearBtn = harness.container.querySelector(
      'button[aria-label="Clear search"]',
    ) as HTMLButtonElement;
    expect(clearBtn).not.toBeNull();

    await harness.act(() => {
      clearBtn.click();
    });
    expect(onChange).toHaveBeenCalledWith("");
  });

  it("Field wires label, HelpTip, error message, and aria-describedby ids", () => {
    expect(fieldControlDescription("steps", "Must be positive", "Higher means more detail")).toBe(
      "steps-error",
    );
    expect(fieldControlDescription("steps", undefined, "Higher means more detail")).toBe(
      "steps-hint",
    );

    const describedBy = fieldControlDescription(
      "steps",
      "Must be positive",
      "Higher means more detail",
    );

    harness = render(
      <Field
        id="steps"
        label="Steps"
        hint="Higher means more detail"
        error="Must be positive"
      >
        <input id="steps" aria-describedby={describedBy} />
      </Field>,
    );

    const label = harness.container.querySelector('label[for="steps"]');
    expect(label?.textContent).toBe("Steps");
    expect(harness.container.querySelector("#steps-error")?.textContent).toContain(
      "Must be positive",
    );
    const helpBtn = harness.container.querySelector(
      'button.field__info[aria-label="Higher means more detail"]',
    );
    expect(helpBtn).not.toBeNull();
  });

  it("HelpTip renders accessible info button", () => {
    harness = render(
      <HelpTip label="Diffusion steps" ariaLabel="Steps: Diffusion steps" />,
    );
    const btn = harness.container.querySelector("button.field__info");
    expect(btn?.getAttribute("aria-label")).toBe("Steps: Diffusion steps");
  });

  it("ZoomHud supports live mode (conditional reset) and toggle mode (Fit/percent + slots)", async () => {
    const onZoomOut = vi.fn();
    const onZoomIn = vi.fn();
    const onActualSize = vi.fn();
    const onResetZoom = vi.fn();

    harness = render(
      <ZoomHud
        zoomPercent="150%"
        isZoomed
        canZoomOut
        onZoomOut={onZoomOut}
        onZoomIn={onZoomIn}
        onActualSize={onActualSize}
        onResetZoom={onResetZoom}
        ariaLabel="Zoom controls"
        zoomOutLabel="Zoom out"
        zoomInLabel="Zoom in"
        actualSizeLabel="Actual size"
        resetLabel="Reset zoom"
      />,
    );

    expect(harness.container.querySelector(".media-hud__readout")?.textContent).toBe("150%");
    const resetBtn = harness.container.querySelector('button[aria-label="Reset zoom"]') as HTMLButtonElement;
    expect(resetBtn).not.toBeNull();
    await harness.act(() => {
      resetBtn.click();
    });
    expect(onResetZoom).toHaveBeenCalledTimes(1);

    harness.unmount();

    harness = render(
      <ZoomHud
        readoutMode="toggle"
        role="toolbar"
        dataZoomHud={false}
        zoomPercent="100%"
        isZoomed={false}
        onZoomOut={onZoomOut}
        onZoomIn={onZoomIn}
        onActualSize={onActualSize}
        onResetZoom={onResetZoom}
        ariaLabel="Zoom controls"
        zoomOutLabel="Zoom out"
        zoomInLabel="Zoom in"
        actualSizeLabel="Actual size"
        resetLabel="Reset zoom"
        fitLabel="Fit"
        leading={<span data-slot="lead">L</span>}
        trailing={<span data-slot="trail">T</span>}
      />,
    );

    const readoutBtn = harness.container.querySelector(
      "button.media-hud__readout",
    ) as HTMLButtonElement;
    expect(readoutBtn.textContent).toBe("Fit");
    expect(harness.container.querySelector('[data-slot="lead"]')).not.toBeNull();
    expect(harness.container.querySelector('[data-slot="trail"]')).not.toBeNull();

    await harness.act(() => {
      readoutBtn.click();
    });
    expect(onActualSize).toHaveBeenCalledTimes(1);
  });

  it("ConfirmDialog portals modal, handles confirm/cancel, and displays error", async () => {
    const onClose = vi.fn();
    const onConfirm = vi.fn();

    harness = render(
      <ConfirmDialog
        title="Delete item?"
        onClose={onClose}
        onConfirm={onConfirm}
        cancelLabel="Keep"
        confirmLabel="Delete"
        error="Failed to delete"
      >
        <p>Cannot be undone.</p>
      </ConfirmDialog>,
    );

    const dialog = overlay().querySelector('[role="dialog"]')!;
    expect(dialog).not.toBeNull();
    expect(dialog.querySelector(".field__error")?.textContent).toBe("Failed to delete");

    const buttons = [...dialog.querySelectorAll("footer button")] as HTMLButtonElement[];
    expect(buttons.map((b) => b.textContent?.trim())).toEqual(["Keep", "Delete"]);

    await harness.act(() => {
      buttons[1].click();
    });
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });
});
