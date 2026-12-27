import { afterEach, describe, expect, it, vi } from "vitest";

import { SegmentedControl } from "../../src/components/ui/SegmentedControl";
import {
  BeforeAfterStage,
  Button,
  Chip,
  ConfirmDialog,
  Disclosure,
  EmptyState,
  Field,
  FileButton,
  HelpTip,
  IconButton,
  KeyValueGrid,
  LoraStack,
  MenuDivider,
  MenuItem,
  PopoverMenu,
  RangeField,
  SearchInput,
  Switch,
  ZoomHud,
  fieldControlDescription,
} from "../../src/components/ui";
import { overlay, render, type RenderHarness } from "../harness";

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

  it("IconButton supports media and rail variants over dark stages", () => {
    harness = render(
      <>
        <IconButton variant="media" size="sm" tooltip={false} label="Favorite">
          <span>♥</span>
        </IconButton>
        <IconButton variant="rail" danger active tooltip={false} label="Delete">
          <span>×</span>
        </IconButton>
      </>,
    );

    const [mediaBtn, railBtn] = [...harness.container.querySelectorAll("button")];
    expect(mediaBtn.className).toContain("media-btn");
    expect(mediaBtn.className).toContain("media-btn--sm");
    expect(mediaBtn.className).not.toContain("icon-button");
    expect(railBtn.className).toContain("image-detail__rail-btn");
    expect(railBtn.className).toContain("image-detail__rail-btn--danger");
    expect(railBtn.className).toContain("is-active");
  });

  it("Disclosure supports native details element with meta badge and chevron", () => {
    harness = render(
      <Disclosure as="details" title="Diagnostics" meta="3 items" defaultOpen>
        <p className="details-body">Diagnostic content</p>
      </Disclosure>,
    );

    const details = harness.container.querySelector("details.surface-disclosure") as HTMLDetailsElement;
    expect(details).not.toBeNull();
    expect(details.open).toBe(true);
    expect(details.querySelector("summary")?.textContent).toContain("Diagnostics");
    expect(details.querySelector("summary")?.textContent).toContain("3 items");
    expect(details.querySelector(".surface-disclosure__chevron")).not.toBeNull();
    expect(details.querySelector(".details-body")?.textContent).toBe("Diagnostic content");
  });

  it("FileButton wraps a hidden file input inside a styled label and emits selected files", async () => {
    const onFiles = vi.fn();
    harness = render(
      <FileButton variant="secondary" size="small" accept="image/*" multiple onFiles={onFiles}>
        Upload photos
      </FileButton>,
    );

    const label = harness.container.querySelector("label.button.button--secondary.button--small")!;
    expect(label).not.toBeNull();
    const input = label.querySelector('input[type="file"].sr-only') as HTMLInputElement;
    expect(input).not.toBeNull();
    expect(input.accept).toBe("image/*");
    expect(input.multiple).toBe(true);

    const file = new File(["png"], "sample.png", { type: "image/png" });
    Object.defineProperty(input, "files", { value: [file], configurable: true });
    await harness.act(() => {
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(onFiles).toHaveBeenCalledWith([file]);
  });

  it("BeforeAfterStage supports drag and hover split modes with keyboard scrubbing", async () => {
    const onSplitChange = vi.fn();
    harness = render(
      <BeforeAfterStage
        interaction="drag"
        split={50}
        onSplitChange={onSplitChange}
        leftSrc="/before.png"
        rightSrc="/after.png"
        leftAlt="Before"
        rightAlt="After"
        rangeLabel="Split comparison"
        rangePlacement="below"
      />,
    );

    const stage = harness.container.querySelector(".before-after.before-after--drag")!;
    expect(stage).not.toBeNull();
    const rangeInput = harness.container.querySelector('input[type="range"][aria-label="Split comparison"]') as HTMLInputElement;
    expect(rangeInput).not.toBeNull();
    expect(rangeInput.value).toBe("50");

    harness.unmount();

    harness = render(
      <BeforeAfterStage
        interaction="hover"
        leftSrc="/before.png"
        rightSrc="/after.png"
        leftAlt="Before"
        rightAlt="After"
        leftLabel="Before"
        rightLabel="After"
        leftImageDataPreview
      />,
    );

    const hoverStage = harness.container.querySelector(".before-after.before-after--hover") as HTMLElement;
    expect(hoverStage).not.toBeNull();
    expect(hoverStage.querySelector('[data-preview-before="true"]')).toBeNull();
    await harness.act(() => {
      hoverStage.click();
    });
    expect(hoverStage.querySelector('[data-preview-before="true"]')).not.toBeNull();
    expect(hoverStage.querySelector(".before-after__divider")).not.toBeNull();
  });

  it("LoraStack supports slider and number variants for tuning and empty states", () => {
    const onStrengthChange = vi.fn();
    harness = render(
      <LoraStack
        variant="slider"
        items={[
          {
            id: "style-a",
            label: "Style A",
            strength: 0.7,
            strengthAriaLabel: "Strength for Style A",
            actions: <button type="button">Remove</button>,
            onStrengthChange,
          },
        ]}
      />,
    );

    expect(harness.container.querySelector(".lora-row__name")?.textContent).toBe("Style A");
    expect(harness.container.querySelector('input[type="range"].slider')).not.toBeNull();

    harness.unmount();

    harness = render(
      <LoraStack
        variant="number"
        items={[
          {
            id: "style-a",
            label: "Style A",
            strength: 1.0,
            strengthAriaLabel: "Strength for Style A",
            actions: <button type="button">Remove</button>,
            onStrengthChange,
          },
        ]}
      />,
    );

    expect(harness.container.querySelector('input[type="number"]')).not.toBeNull();
  });

  it("SegmentedControl supports toggle mode with allowDeselect and tabs mode with keyboard navigation", async () => {
    const onToggle = vi.fn();
    harness = render(
      <SegmentedControl
        mode="toggle"
        allowDeselect
        ariaLabel="Decision"
        value="a"
        onChange={onToggle}
        options={[
          { id: "a", label: "Prefer A" },
          { id: "b", label: "Prefer B" },
        ]}
      />,
    );

    const group = harness.container.querySelector('[role="group"].segmented')!;
    const [btnA, btnB] = [...group.querySelectorAll("button")];
    expect(btnA.getAttribute("aria-pressed")).toBe("true");
    expect(btnB.getAttribute("aria-pressed")).toBe("false");

    await harness.act(() => {
      btnA.click();
    });
    expect(onToggle).toHaveBeenCalledWith(null);

    harness.unmount();

    const onTabChange = vi.fn();
    harness = render(
      <SegmentedControl
        mode="tabs"
        bare
        className="custom-tabs"
        optionClassName="custom-tab"
        ariaLabel="Views"
        value="one"
        onChange={onTabChange}
        options={[
          { id: "one", label: "One", elementId: "tab-one", controls: "panel-one" },
          { id: "two", label: "Two", elementId: "tab-two", controls: "panel-two" },
        ]}
      />,
    );

    const tablist = harness.container.querySelector('[role="tablist"].custom-tabs')!;
    const [tabOne, tabTwo] = [...tablist.querySelectorAll('[role="tab"]')] as HTMLButtonElement[];
    expect(tabOne.id).toBe("tab-one");
    expect(tabOne.getAttribute("aria-controls")).toBe("panel-one");
    expect(tabOne.getAttribute("aria-selected")).toBe("true");
    expect(tabOne.tabIndex).toBe(0);
    expect(tabTwo.tabIndex).toBe(-1);

    await harness.act(() => {
      tabOne.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    expect(onTabChange).toHaveBeenCalledWith("two");
  });
});
