import { afterEach, describe, expect, it, vi } from "vitest";

import {
  Button,
  Chip,
  ConfirmDialog,
  Disclosure,
  EmptyState,
  Field,
  HelpTip,
  IconButton,
  KeyValueGrid,
  MenuDivider,
  MenuItem,
  PopoverMenu,
  RangeField,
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

  it("Button supports text variant, compact size, and active/busy modifiers", async () => {
    const onClick = vi.fn();
    harness = render(
      <>
        <Button variant="text" active onClick={onClick}>
          Clear all
        </Button>
        <Button size="compact" active>
          Active filter
        </Button>
        <Button variant="danger" busy>
          Deleting
        </Button>
      </>,
    );

    const [textBtn, compactBtn, busyBtn] = [...harness.container.querySelectorAll("button")];
    expect(textBtn.className).toContain("text-button");
    expect(textBtn.className).toContain("is-active");
    expect(textBtn.className).not.toContain("button--");
    expect(compactBtn.className).toContain("button--compact");
    expect(compactBtn.className).toContain("is-active");
    expect(busyBtn.disabled).toBe(true);
    expect(busyBtn.getAttribute("aria-busy")).toBe("true");

    await harness.act(() => {
      textBtn.click();
    });
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("Chip renders polymorphic button, span, and label elements with modifiers", async () => {
    const onClick = vi.fn();
    harness = render(
      <>
        <Chip active accent onClick={onClick}>
          Portrait
        </Chip>
        <Chip as="span" variant="surface" size="sm" mono>
          1024×1024
        </Chip>
        <Chip as="label" htmlFor="demo-input">
          Toggle
        </Chip>
      </>,
    );

    const buttonChip = harness.container.querySelector("button.chip") as HTMLButtonElement;
    const spanChip = harness.container.querySelector("span.chip") as HTMLSpanElement;
    const labelChip = harness.container.querySelector("label.chip") as HTMLLabelElement;
    expect(buttonChip.className).toContain("is-active");
    expect(buttonChip.className).toContain("chip--accent");
    expect(spanChip.className).toContain("chip--surface");
    expect(spanChip.className).toContain("chip--sm");
    expect(spanChip.className).toContain("chip--mono");
    expect(labelChip.getAttribute("for")).toBe("demo-input");

    await harness.act(() => {
      buttonChip.click();
    });
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("PopoverMenu renders MenuItem and MenuDivider with active/danger/media states", async () => {
    const onSelect = vi.fn();
    harness = render(
      <PopoverMenu media aria-label="Row actions">
        <MenuItem active onClick={onSelect}>
          Edit
        </MenuItem>
        <MenuDivider />
        <MenuItem danger>Delete</MenuItem>
      </PopoverMenu>,
    );

    const menu = harness.container.querySelector('[role="menu"]')!;
    expect(menu.getAttribute("aria-label")).toBe("Row actions");
    expect(menu.className).toContain("popover-menu--media");
    const items = [...menu.querySelectorAll('[role="menuitem"]')] as HTMLButtonElement[];
    expect(items).toHaveLength(2);
    expect(items[0].className).toContain("is-active");
    expect(items[1].className).toContain("popover-menu__item--danger");
    expect(menu.querySelector('[role="separator"].popover-menu__sep')).not.toBeNull();

    await harness.act(() => {
      items[0].click();
    });
    expect(onSelect).toHaveBeenCalledTimes(1);
  });

  it("Disclosure supports uncontrolled div and controlled section with actions", async () => {
    const onToggle = vi.fn();
    harness = render(
      <>
        <Disclosure title="Advanced">
          <p className="adv-body">Details</p>
        </Disclosure>
        <Disclosure
          as="section"
          open
          onToggle={onToggle}
          ariaLabel="Prompt"
          title="Prompt"
          action={<button type="button" className="copy-btn">Copy</button>}
          headerClassName="custom-head"
        >
          <p className="prompt-body">A landscape</p>
        </Disclosure>
      </>,
    );

    const [uncontrolledTrigger, controlledTrigger] = [
      ...harness.container.querySelectorAll("button[aria-expanded]"),
    ] as HTMLButtonElement[];
    const uncontrolledContent = harness.container.querySelector(
      `#${CSS.escape(uncontrolledTrigger.getAttribute("aria-controls")!)}`,
    ) as HTMLElement;
    expect(uncontrolledTrigger.getAttribute("aria-expanded")).toBe("false");
    expect(uncontrolledContent.hidden).toBe(true);

    await harness.act(() => {
      uncontrolledTrigger.click();
    });
    expect(uncontrolledTrigger.getAttribute("aria-expanded")).toBe("true");
    expect(uncontrolledContent.hidden).toBe(false);

    const section = harness.container.querySelector('section[aria-label="Prompt"]');
    expect(section).not.toBeNull();
    expect(section?.querySelector(".custom-head .copy-btn")).not.toBeNull();
    expect(controlledTrigger.getAttribute("aria-expanded")).toBe("true");

    await harness.act(() => {
      controlledTrigger.click();
    });
    expect(onToggle).toHaveBeenCalledWith(false);
  });

  it("RangeField renders stacked, inline, and bare slider layouts", () => {
    const onChange = vi.fn();
    harness = render(
      <>
        <RangeField
          id="cfg"
          label="Guidance"
          value={4.5}
          min={1}
          max={10}
          step={0.5}
          displayValue="4.5"
          onChange={onChange}
        />
        <RangeField
          id="denoise"
          label="Denoise"
          inline
          value={0.5}
          min={0}
          max={1}
          step={0.05}
          displayValue="0.50"
          onChange={onChange}
        />
        <RangeField
          bare
          ariaLabel="Weight"
          value={0.8}
          min={0}
          max={2}
          step={0.1}
          displayValue="0.80"
          onChange={onChange}
        />
      </>,
    );

    const sliders = [
      ...harness.container.querySelectorAll('input[type="range"].slider'),
    ] as HTMLInputElement[];
    expect(sliders).toHaveLength(3);
    expect(harness.container.querySelector('label[for="cfg"]')?.textContent).toBe("Guidance");
    expect(harness.container.querySelector('label[for="denoise"]')?.textContent).toContain("0.50");
    expect(sliders[2].getAttribute("aria-label")).toBe("Weight");
    expect(harness.container.querySelector("output")?.textContent).toBe("0.80");
  });

  it("KeyValueGrid renders definition pairs and mono modifier, and EmptyState applies tone", () => {
    harness = render(
      <>
        <KeyValueGrid
          columns="two"
          items={[
            { label: "Seed", value: "42", mono: true },
            { label: "Model", value: "Flux", wide: true },
          ]}
        />
        <EmptyState tone="error" description="Failed to load" />
      </>,
    );

    const dts = [...harness.container.querySelectorAll("dt")].map((el) => el.textContent);
    const dds = [...harness.container.querySelectorAll("dd")];
    expect(dts).toEqual(["Seed", "Model"]);
    expect(dds[0].className).toContain("font-mono");
    expect(dds[1].parentElement?.className).toContain("col-span-full");
    expect(harness.container.querySelector(".empty-state.empty-state--error")?.textContent).toBe(
      "Failed to load",
    );
  });
});
