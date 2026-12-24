import { describe, expect, it } from "vitest";

import { ImageQualityNotice } from "../src/components/ImageQualityNotice";
import { TemplatePreviewMedia } from "../src/features/workflows/components/TemplatePreviewMedia";
import type { ImageQualityReport, TemplatePreview } from "../src/types/api";
import { render } from "./harness";

describe("TemplatePreviewMedia", () => {
  it("lazy-loads the before image only when hovered/focused in before_after mode", async () => {
    const preview: TemplatePreview = {
      kind: "before_after",
      transparent: true,
      before: {
        file: "before.webp",
        label: "Before",
        url: "/v1/workflow-templates/batch-remove-background/previews/before.webp",
      },
      after: {
        file: "after.webp",
        label: "RGBA Cutout",
        url: "/v1/workflow-templates/batch-remove-background/previews/after.webp",
      },
    };

    const view = render(
      <TemplatePreviewMedia preview={preview} title="Batch Cutout" />,
      { locale: "en-US" },
    );

    const stage = view.container.querySelector(".workflow-preview") as HTMLDivElement;
    expect(stage).not.toBeNull();
    expect(stage.classList.contains("workflow-preview--checkerboard")).toBe(true);

    // At rest: only the after image is mounted; before is NOT fetched yet.
    expect(view.container.querySelectorAll("img").length).toBe(1);
    expect(
      view.container.querySelector(".workflow-preview__img--before"),
    ).toBeNull();

    // Hover/focus mounts the before image and renders the wipe divider.
    await view.act(() => {
      stage.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(
      view.container.querySelector(".workflow-preview__img--before"),
    ).not.toBeNull();
    expect(
      view.container.querySelector(".workflow-preview__divider"),
    ).not.toBeNull();

    view.unmount();
  });

  it("lazy-loads secondary shots on hover and scrubs frames via keyboard in multi_shot mode", async () => {
    const preview: TemplatePreview = {
      kind: "multi_shot",
      input: {
        file: "input.webp",
        label: "Input",
        url: "/v1/workflow-templates/wedding-portrait-set/previews/input.webp",
      },
      frames: [
        {
          file: "shot1.webp",
          label: "Window light",
          url: "/v1/workflow-templates/wedding-portrait-set/previews/shot1.webp",
        },
        {
          file: "shot2.webp",
          label: "Garden walkway",
          url: "/v1/workflow-templates/wedding-portrait-set/previews/shot2.webp",
        },
        {
          file: "shot3.webp",
          label: "Evening editorial",
          url: "/v1/workflow-templates/wedding-portrait-set/previews/shot3.webp",
        },
      ],
    };

    const view = render(
      <TemplatePreviewMedia preview={preview} title="Wedding Portraits" />,
      { locale: "en-US" },
    );

    // Initially only shot1 + small input PiP are rendered (shots 2 & 3 stay lazy).
    expect(view.container.querySelectorAll(".workflow-preview__frame").length).toBe(1);
    expect(view.container.querySelector(".workflow-preview__input-pip img")).not.toBeNull();

    const stage = view.container.querySelector(".workflow-preview") as HTMLDivElement;
    await view.act(() => {
      stage.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(view.container.querySelectorAll(".workflow-preview__frame").length).toBe(3);

    await view.act(() => {
      stage.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
      );
    });
    const frames = Array.from(
      view.container.querySelectorAll(".workflow-preview__frame"),
    );
    expect(frames[1].classList.contains("is-active")).toBe(true);
    expect(view.container.textContent).toContain("Garden walkway");

    view.unmount();
  });
});

describe("ImageQualityNotice", () => {
  it("renders nothing when there are no warnings and shows localized guidance when present", () => {
    const clean: ImageQualityReport = {
      grade: "good",
      warnings: [],
      metrics: {
        width: 1536,
        height: 1536,
        aspect_ratio: 1,
        brightness: 120,
        contrast: 45,
        sharpness: 260,
        has_alpha: false,
      },
    };
    const emptyView = render(
      <ImageQualityNotice quality={clean} />,
      { locale: "en-US" },
    );
    expect(emptyView.container.innerHTML).toBe("");
    emptyView.unmount();

    const blurryTiny: ImageQualityReport = {
      grade: "poor",
      warnings: [
        {
          code: "very_low_resolution",
          severity: "warn",
          message: "Low res",
        },
        {
          code: "blurry_image",
          severity: "warn",
          message: "Blurry",
        },
      ],
      metrics: {
        width: 300,
        height: 300,
        aspect_ratio: 1,
        brightness: 120,
        contrast: 30,
        sharpness: 12,
        has_alpha: false,
      },
    };
    const warnView = render(
      <ImageQualityNotice quality={blurryTiny} />,
      { locale: "zh-CN" },
    );
    expect(warnView.container.querySelector(".quality-notice--poor")).not.toBeNull();
    expect(warnView.container.textContent).toContain("图片分辨率过低");
    expect(warnView.container.textContent).toContain("图片偏模糊或失焦");
    warnView.unmount();
  });
});
