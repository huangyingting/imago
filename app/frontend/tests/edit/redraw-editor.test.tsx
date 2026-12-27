import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ImageDetailDrawer } from "../../src/components/ImageDetailDrawer";
import { RedrawEditorModal } from "../../src/features/redraw/RedrawEditorModal";
import type { NotificationInput } from "../../src/hooks/useNotifications";
import { api } from "../../src/lib/api";
import type {
  GenerationData,
  ImageRecord,
  RegionCapabilitiesResponse,
} from "../../src/types/api";
import { overlay, render } from "../harness";

const sampleImage: ImageRecord = {
  id: "img-redraw-1",
  revision: "rev-1",
  origin: "create",
  path: "/data/out/job/portrait.png",
  width: 1536,
  height: 1536,
  format: "png",
  size: 2_400_000,
  modified_at: "2026-09-01T12:00:00Z",
  urls: {
    image: "/v1/images/img-redraw-1",
    thumbnail: "/v1/images/img-redraw-1/thumbnail",
    generation_data: "/v1/images/img-redraw-1/generation-data",
  },
};

const sampleCapabilities: RegionCapabilitiesResponse = {
  detector_available: true,
  segmenter_available: true,
  detector_name: "D-FINE Nano",
  segmenter_name: "SAM 2.1 Base+",
  supported_labels: ["face", "hand", "person"],
  modes: ["refine", "edit", "identity"],
  models: [
    {
      model: "z_image/z-image-turbo__bf16.safetensors",
      backend: "z_image",
      family_label: "Z-Image",
      display_name: "z-image-turbo__bf16",
      modes: ["refine"],
      default_steps: 9,
      refine_steps: 9,
      refine_denoise: 0.45,
      multiple: 16,
    },
    {
      model: "qwen_image/qwen-image-2.1.safetensors",
      backend: "qwen_image",
      family_label: "Qwen-Image",
      display_name: "qwen-image-2.1",
      modes: ["refine", "edit"],
      default_steps: 20,
      refine_steps: 20,
      refine_denoise: 0.45,
      multiple: 16,
    },
    {
      model: "flux2/flux2-dev.safetensors",
      backend: "flux2",
      family_label: "FLUX.2",
      display_name: "flux2-dev",
      modes: ["refine", "identity"],
      default_steps: 28,
      refine_steps: 18,
      refine_denoise: 0.4,
      multiple: 16,
    },
  ],
  recommended: {
    refine: "z_image/z-image-turbo__bf16.safetensors",
    edit: "qwen_image/qwen-image-2.1.safetensors",
    identity: "flux2/flux2-dev.safetensors",
  },
  defaults: {
    guide_size: 768,
    context_scale: 1.5,
    dilate_px: 10,
    feather_px: 18,
    color_match: true,
    color_match_strength: 0.85,
  },
  max_regions: 16,
};

const metadata: GenerationData = {
  prompt: { positive: "studio portrait in soft light", user: "studio portrait in soft light" },
  base: { seed: 42, steps: 9, cfg: 1 },
  image: { width: 1536, height: 1536, stage: "base" },
};

function findButton(label: string): HTMLButtonElement | undefined {
  return [...document.querySelectorAll<HTMLButtonElement>("button")].find(
    (btn) => btn.textContent?.trim() === label || btn.getAttribute("aria-label") === label,
  );
}

beforeEach(() => {
  vi.stubGlobal("scrollTo", () => {});
  Element.prototype.scrollTo ??= () => {};
  vi.spyOn(api, "generationData").mockResolvedValue(metadata);
  vi.spyOn(api, "regionCapabilities").mockResolvedValue(sampleCapabilities);
  vi.spyOn(api, "identityReferences").mockResolvedValue({
    references: [
      {
        id: "ref-face-1",
        url: "/v1/identity-references/ref-face-1",
        width: 512,
        height: 512,
      },
    ],
  });
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("RedrawEditorModal", () => {
  it("opens from ImageDetailDrawer and closes on Escape without closing the drawer", async () => {
    const onDrawerClose = vi.fn();
    const harness = render(
      <ImageDetailDrawer
        image={sampleImage}
        onClose={onDrawerClose}
        onDeleted={() => {}}
        onNotify={() => {}}
      />,
      { locale: "en-US" },
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const openBtn = findButton("Region redraw");
    expect(openBtn).toBeTruthy();

    await harness.act(async () => {
      openBtn!.focus();
      openBtn!.click();
      await Promise.resolve();
    });

    const dialog = document.querySelector<HTMLElement>(".redraw-editor");
    expect(dialog).toBeTruthy();
    const promptInput = dialog!.querySelector<HTMLTextAreaElement>("#redraw-prompt-input");
    expect(promptInput?.value).toBe("studio portrait in soft light");
    // The editor is a real modal: focus moves in and Tab stays inside.
    expect(dialog!.contains(document.activeElement)).toBe(true);
    const focusable = [...dialog!.querySelectorAll<HTMLElement>(
      'button:not([disabled]), textarea:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])',
    )];
    focusable.at(-1)?.focus();
    await harness.act(async () => {
      document.activeElement?.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }),
      );
    });
    expect(dialog!.contains(document.activeElement)).toBe(true);
    expect(dialog!.querySelector('[role="tablist"], [role="tab"]')).toBeNull();

    await harness.act(async () => {
      document.activeElement?.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
      );
      await Promise.resolve();
    });

    expect(document.querySelector(".redraw-editor")).toBeNull();
    expect(onDrawerClose).not.toHaveBeenCalled();
    expect(overlay().querySelector(".image-detail__drawer")).toBeTruthy();
    // Focus returns to the control that opened the editor.
    expect(document.activeElement).toBe(openBtn);
    harness.unmount();
  });

  it("auto-detects faces and hands, redraws selected regions, enters Compare mode, and saves to Gallery", async () => {
    const notices: NotificationInput[] = [];
    const onSaved = vi.fn();
    const detectSpy = vi.spyOn(api, "detectRegions").mockResolvedValue({
      image: { width: 1536, height: 1536 },
      elapsed_ms: 238,
      regions: [
        {
          id: "face-1",
          label: "face",
          score: 0.91,
          bbox: [400, 180, 680, 500],
          area_ratio: 0.038,
          mask_png: "data:image/png;base64,AAA",
        },
        {
          id: "hand-1",
          label: "hand",
          score: 0.77,
          bbox: [820, 720, 1020, 960],
          area_ratio: 0.02,
          mask_png: "data:image/png;base64,BBB",
        },
      ],
    });
    const redrawSpy = vi.spyOn(api, "redrawRegions").mockResolvedValue({
      preview_id: "prev-1",
      preview_url: "/v1/regions/previews/prev-1",
      width: 1536,
      height: 1536,
      total_ms: 1320,
      regions_applied: [
        {
          index: 0,
          label: "face",
          mode: "refine",
          model: "z_image/z-image-turbo__bf16.safetensors",
          crop: { x0: 300, y0: 80, x1: 780, y1: 600, target_w: 768, target_h: 768 },
          mask_coverage: 0.038,
          seed: 1001,
          elapsed_ms: 1300,
        },
      ],
    });
    const saveSpy = vi.spyOn(api, "saveRedraw").mockResolvedValue({
      image: { ...sampleImage, id: "img-saved-1" },
    });

    const harness = render(
      <RedrawEditorModal
        image={sampleImage}
        initialPrompt="crisp portrait"
        onClose={() => {}}
        onSaved={onSaved}
        onNotify={(n) => notices.push(n)}
      />,
      { locale: "en-US" },
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    // Run Faces & hands auto-detection
    const detectBtn = findButton("Faces & hands");
    expect(detectBtn).toBeTruthy();
    await harness.act(async () => {
      detectBtn!.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(detectSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        image_id: "img-redraw-1",
        labels: ["face", "hand"],
        refine_masks: true,
      }),
    );

    // Both chips appear and are selected by default
    const chips = [...document.querySelectorAll<HTMLButtonElement>(".redraw-editor__chip")];
    expect(chips.length).toBeGreaterThanOrEqual(2);
    expect(chips[0].textContent).toContain("face-1");
    expect(chips[1].textContent).toContain("hand-1");

    // Deselect hand-1 so only face-1 is redrawn
    await harness.act(async () => {
      chips[1].click();
      await Promise.resolve();
    });

    const runBtn = document.querySelector<HTMLButtonElement>(".redraw-editor__run-btn");
    expect(runBtn).toBeTruthy();
    expect(runBtn!.disabled).toBe(false);

    await harness.act(async () => {
      runBtn!.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(redrawSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        image_id: "img-redraw-1",
        regions: [
          expect.objectContaining({
            label: "face",
            mode: "refine",
            model: "z_image/z-image-turbo__bf16.safetensors",
            mask_png: "data:image/png;base64,AAA",
            bbox: [400, 180, 680, 500],
          }),
        ],
      }),
    );

    // Compare view & Step 1 history pill should now be active
    expect(document.querySelector(".redraw-editor__compare")).toBeTruthy();
    // Compare/Edit is a radio group with arrow keys, not tabs without panels.
    expect(
      document.querySelector('.redraw-editor [role="radiogroup"][aria-label="Viewer mode"]'),
    ).toBeTruthy();
    const steps = [...document.querySelectorAll<HTMLButtonElement>(".redraw-editor__step")];
    expect(steps).toHaveLength(2);
    expect(steps[1].textContent).toContain("Step 1");

    // Save to Gallery
    const saveBtn = findButton("Save to Gallery");
    expect(saveBtn).toBeTruthy();
    expect(saveBtn!.disabled).toBe(false);
    await harness.act(async () => {
      saveBtn!.click();
      await Promise.resolve();
    });

    expect(saveSpy).toHaveBeenCalledWith({
      preview_id: "prev-1",
      source_image_id: "img-redraw-1",
    });
    expect(onSaved).toHaveBeenCalledWith(expect.objectContaining({ id: "img-saved-1" }));
    expect(notices.some((n) => n.tone === "success")).toBe(true);
    expect(findButton("Saved")?.disabled).toBe(true);
    harness.unmount();
  });

  it("requires an identity reference photo in Identity Rescue mode", async () => {
    vi.spyOn(api, "detectRegions").mockResolvedValue({
      image: { width: 1536, height: 1536 },
      elapsed_ms: 190,
      regions: [
        {
          id: "face-1",
          label: "face",
          score: 0.89,
          bbox: [400, 200, 680, 520],
          area_ratio: 0.04,
          mask_png: "data:image/png;base64,FACE",
        },
      ],
    });
    const redrawSpy = vi.spyOn(api, "redrawRegions").mockResolvedValue({
      preview_id: "prev-id-1",
      preview_url: "/v1/regions/previews/prev-id-1",
      width: 1536,
      height: 1536,
      total_ms: 2100,
      regions_applied: [],
    });

    const harness = render(
      <RedrawEditorModal
        image={sampleImage}
        onClose={() => {}}
        onNotify={() => {}}
      />,
      { locale: "en-US" },
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    // Detect face
    await harness.act(async () => {
      findButton("Faces")!.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    // Switch to Identity rescue mode
    const identityModeBtn = findButton("Identity rescue");
    expect(identityModeBtn).toBeTruthy();
    await harness.act(async () => {
      identityModeBtn!.click();
      await Promise.resolve();
    });

    // Redraw button disabled until a reference face thumbnail is chosen
    const runBtn = document.querySelector<HTMLButtonElement>(".redraw-editor__run-btn")!;
    expect(runBtn.disabled).toBe(true);

    const refThumb = document.querySelector<HTMLButtonElement>(".redraw-editor__ref-thumb");
    expect(refThumb).toBeTruthy();
    await harness.act(async () => {
      refThumb!.click();
      await Promise.resolve();
    });

    expect(runBtn.disabled).toBe(false);
    await harness.act(async () => {
      runBtn.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(redrawSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        regions: [
          expect.objectContaining({
            mode: "identity",
            model: "flux2/flux2-dev.safetensors",
            reference_id: "ref-face-1",
          }),
        ],
      }),
    );
    harness.unmount();
  });

  it("uses Studio Select, disclosure switch, and lets Escape dismiss open dropdowns before closing modal", async () => {
    const onClose = vi.fn();
    const harness = render(
      <RedrawEditorModal
        image={sampleImage}
        onClose={onClose}
        onNotify={() => {}}
      />,
      { locale: "en-US" },
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    // Open the Studio portalled Select menu for Model
    const modelTrigger = document.querySelector<HTMLButtonElement>("#redraw-model-select");
    expect(modelTrigger).toBeTruthy();
    await harness.act(async () => {
      modelTrigger!.click();
      await Promise.resolve();
    });
    expect(document.querySelector(".select__menu")).toBeTruthy();

    // First Escape closes only the listbox menu, keeping the modal open
    await harness.act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
      await Promise.resolve();
    });
    expect(onClose).not.toHaveBeenCalled();

    // Open advanced disclosure and verify Studio Crop size Select + field__switch toggle
    const disclosure = document.querySelector<HTMLButtonElement>(".redraw-editor__accordion");
    expect(disclosure?.getAttribute("aria-expanded")).toBe("false");
    await harness.act(async () => {
      disclosure!.click();
      await Promise.resolve();
    });
    expect(disclosure?.getAttribute("aria-expanded")).toBe("true");
    expect(document.querySelector("#redraw-crop-size")).toBeTruthy();
    expect(document.querySelector(".redraw-editor__switch input[type='checkbox']")).toBeTruthy();

    harness.unmount();
  });

  it("organizes ImageDetailDrawer actions on the floating stage top bar with an overflow menu", async () => {
    const harness = render(
      <ImageDetailDrawer
        image={sampleImage}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
        onRemix={() => {}}
        onToggleFavorite={() => {}}
        onSendToWorkflow={() => {}}
      />,
      { locale: "en-US" },
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const stageHud = overlay().querySelector(".image-detail__stage-hud");
    expect(stageHud).toBeTruthy();
    expect(stageHud!.querySelector('[aria-label="Region redraw"]')).toBeTruthy();
    expect(stageHud!.querySelector('[aria-label="Delete image"]')).toBeTruthy();
    expect(stageHud!.querySelector('[aria-label="Details"]')).toBeTruthy();
    expect(stageHud!.querySelector('[aria-label="Close image detail"]')).toBeTruthy();

    // Secondary actions live in the More actions popover instead of cluttering the top bar
    const moreBtn = stageHud!.querySelector<HTMLButtonElement>('[aria-label="More actions"]');
    expect(moreBtn).toBeTruthy();
    await harness.act(async () => {
      moreBtn!.click();
      await Promise.resolve();
    });
    const menu = overlay().querySelector(".image-detail__more-menu");
    expect(menu).toBeTruthy();
    expect(menu!.textContent).toContain("Run in Workflows");
    expect(menu!.textContent).toContain("Describe this image");
    harness.unmount();
  });
});
