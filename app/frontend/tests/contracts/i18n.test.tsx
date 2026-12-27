import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { AppShell } from "../../src/components/AppShell";
import { composerText } from "../../src/features/studio/text";
import { defaultSlotsForMode } from "../../src/features/workflows/components/templateEditorDraft";
import { LOCALE_STORAGE_KEY, translate } from "../../src/i18n";
import { ApiError, errorMessage } from "../../src/lib/apiErrors";
import { localizeGenerationErrors } from "../../src/lib/generation/errors";
import { render } from "../harness";

function shell() {
  return (
    <AppShell view="studio" onNavigate={() => {}}>
      <p>workspace</p>
    </AppShell>
  );
}

beforeEach(() => {
  window.localStorage.clear();
  document.documentElement.lang = "";
});

afterEach(() => {
  window.localStorage.clear();
});

describe("shared-screen language selection", () => {
  it("uses Simplified Chinese when no preference exists", () => {
    const harness = render(shell(), { locale: null, persist: true });

    expect(document.documentElement.lang).toBe("zh-CN");
    expect(harness.container.querySelector(".topnav")?.textContent).toContain(
      "生成图像",
    );
    const toggle = harness.container.querySelector<HTMLButtonElement>(
      "button.language-switch",
    );
    expect(toggle?.getAttribute("aria-label")).toBe("切换语言: English");
    expect(toggle?.textContent).toBe("EN");
    expect(window.localStorage.getItem(LOCALE_STORAGE_KEY)).toBeNull();
    harness.unmount();
  });

  it("selects and persists English in-page", async () => {
    let harness = render(shell(), { locale: null, persist: true });

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>('button.language-switch[lang="en"]')
        ?.click();
    });

    expect(document.documentElement.lang).toBe("en-US");
    expect(window.localStorage.getItem(LOCALE_STORAGE_KEY)).toBe("en-US");
    expect(harness.container.querySelector(".topnav")?.textContent).toContain(
      "Gallery",
    );
    expect(
      harness.container.querySelector<HTMLButtonElement>("button.language-switch")
        ?.textContent,
    ).toBe("中");
    harness.unmount();

    harness = render(shell(), { locale: null, persist: true });
    expect(document.documentElement.lang).toBe("en-US");
    expect(harness.container.querySelector(".topnav")?.textContent).toContain(
      "Create",
    );
    harness.unmount();
  });

  it("localizes generation validation, API, workflow, and template-draft defaults into zh-CN", () => {
    const localized = localizeGenerationErrors(
      {
        workflow: "Choose a workflow the selected model offers.",
        restorationMode: "Choose a supported restoration mode.",
        structureControl: "This model does not offer structure control.",
        styleReference: "This model does not offer Style Reference.",
        editMode: "This model does not support this edit mode.",
        editSource: "Upload a source image before editing.",
        editMask: "This edit mode requires a mask.",
        editReferences: "This model supports at most 3 edit reference image(s).",
        editStrength: "Edit strength must be between 0.1 and 1.",
        decodeVae: "FLUX.2 [klein] 9B does not support a separate decode VAE.",
        sampler: "Qwen Image 2.1 does not support this feature.",
        cfg: "Ideogram 4.6 requires CFG 1.",
        tiledRedrawCfg: "Tiled redraw CFG must be at least 1.",
        modelUpscaleModel: "Direct upscaler is required.",
        modelUpscaleResolution: "Model upscale target must be a whole number.",
        finalCleanupStrength: "Final cleanup strength must be between 0 and 1.",
      },
      "zh-CN",
    );
    for (const value of Object.values(localized)) {
      expect(value).toMatch(/[\u4e00-\u9fff]/);
    }

    expect(
      errorMessage(
        new ApiError("The service returned an invalid JSON response.", {
          status: 502,
          code: "invalid_response",
        }),
        "zh-CN",
      ),
    ).toBe("服务返回了无效的 JSON 响应。");
    expect(
      errorMessage(
        new ApiError("Request failed with status 503", {
          status: 503,
          code: "http_error",
        }),
        "zh-CN",
      ),
    ).toBe("请求失败（状态码 503）");

    for (const description of [
      "Generate from a prompt with any installed model family, optional cross-family refinement, and 4K finishing.",
      "Edit or combine reference images (<image1>, <image2>, ...) with natural language instructions.",
      "One-click subject extraction with native 4-channel RGBA transparent PNG output.",
      "Guide composition or aesthetics using depth structure control, Visual Relay, or Style Reference.",
    ]) {
      expect(composerText("zh-CN", description)).toMatch(/[\u4e00-\u9fff]/);
    }

    const slots = defaultSlotsForMode(
      "fanout",
      [{ role: "source", min: 1, max: 1, mask: false }],
      8,
      (key, params) => translate("zh-CN", key, params),
    );
    expect(slots[0].label).toBe("人物主参考");
    expect(slots[0].description).toMatch(/[\u4e00-\u9fff]/);
  });
});
