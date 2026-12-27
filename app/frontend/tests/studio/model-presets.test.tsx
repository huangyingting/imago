import { afterEach, describe, expect, it, vi } from "vitest";

import { registerServiceTranslations, type Locale } from "../../src/i18n";
import { api } from "../../src/lib/api";
import {
  applyModelPreset,
  carriedModelPresetSizes,
  matchingModelPreset,
} from "../../src/features/studio/domain/modelPresets";
import { formFromDefaults } from "../../src/features/studio/domain/hydration";
import { INITIAL_GENERATION_FORM } from "../../src/lib/generation";
import type { ComposerOptions, GenerationDefaults } from "../../src/types/api";
import { CreateView } from "../../src/views/CreateView";
import {
  GENERATION_DEFAULTS,
  IDEOGRAM_MODEL,
  KREA2_MODEL,
  MOSS_MODEL,
  QWEN_MODEL,
  Z_IMAGE_MODEL,
  backendFor,
  backendLike,
  checkpointBackends,
  composerOptions,
  withPublishedWorkflows,
} from "../backendFixtures";
import { render, type RenderHarness } from "../harness";

const OPTIONAL_STYLE_LORA =
  "moss_image/styles/moss-atmospheric-photography__v1.0.0.safetensors";

function studioOptions(installedLora = false): ComposerOptions {
  return composerOptions({
    models: [KREA2_MODEL, MOSS_MODEL, IDEOGRAM_MODEL, QWEN_MODEL, Z_IMAGE_MODEL],
    model_backends: checkpointBackends({
      [KREA2_MODEL]: backendLike(KREA2_MODEL),
      [MOSS_MODEL]: backendLike(MOSS_MODEL),
      [IDEOGRAM_MODEL]: backendLike(IDEOGRAM_MODEL),
      [QWEN_MODEL]: backendLike(QWEN_MODEL),
      [Z_IMAGE_MODEL]: backendLike(Z_IMAGE_MODEL),
    }),
    lora_collections: installedLora
      ? [
          {
            schema: 1,
            id: "styles",
            label: "Styles",
            description: "Style adapters",
            kind: "style",
            selection: "multiple",
            items: [
              {
                id: "atmospheric-photography",
                label: "Atmospheric Photography",
                path: OPTIONAL_STYLE_LORA,
                version: "1.0.0",
                description: "Film atmosphere",
                default_strength: 0.25,
                min_strength: 0,
                max_strength: 1,
                step: 0.05,
                trigger_words: ["atmospheric film"],
                trigger_policy: "required_one",
                sensitive: false,
                families: ["moss_image"],
                compatibility: { style_reference: false },
              },
            ],
          },
        ]
      : [],
  });
}

async function mountView(options: ComposerOptions, locale: Locale = "en-US") {
  const defaults: GenerationDefaults = withPublishedWorkflows({
    ...GENERATION_DEFAULTS,
    options,
  });
  for (const backend of Object.values(options.model_backends)) {
    registerServiceTranslations(backend.translations);
  }
  vi.spyOn(api, "defaults").mockResolvedValue(defaults);
  vi.spyOn(api, "recipes").mockResolvedValue({
    default_recipe_id: defaults.default_recipe_id,
    original_recipe_id: defaults.original_recipe_id,
    recipes: [],
    total: 0,
  });
  vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
  const harness = render(
    <CreateView
      status={null}
      onAccepted={() => {}}
      onNotify={() => {}}
    />,
    { locale, persist: false },
  );
  await harness.act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
  return harness;
}

async function openSelect(harness: RenderHarness, id: string) {
  await harness.act(() => {
    harness.container.querySelector<HTMLButtonElement>(`#${id}`)?.click();
  });
}

async function pickOption(harness: RenderHarness, text: string) {
  const options = [...document.querySelectorAll<HTMLElement>(".select__option")];
  const option =
    options.find((node) => node.querySelector(".select__label")?.textContent?.includes(text)) ??
    options.find((node) => node.textContent?.includes(text));
  expect(option, `expected option containing "${text}"`).toBeInstanceOf(HTMLElement);
  await harness.act(() => {
    option!.click();
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("model presets domain", () => {
  it("applies MOSS Fine Cinema purely via parameters (no bundled LoRA) and preserves framing/style/DLSS 5", () => {
    const options = studioOptions(true);
    const moss = options.model_backends[MOSS_MODEL];
    const fineBase = moss.model_presets!.find((p) => p.id === "fine-cinema-base")!;
    const balanced = moss.model_presets!.find((p) => p.id === "balanced")!;

    const baseForm = {
      ...formFromDefaults(INITIAL_GENERATION_FORM, {
        ...GENERATION_DEFAULTS,
        options,
      }),
      model: MOSS_MODEL,
      prompt: "A lantern-lit alleyway in the rain",
      promptStyle: "director-zhang-yimou",
      seed: "42",
      width: "1920",
      height: "1088",
      dlss5Enabled: true,
    };

    const applied = applyModelPreset(
      baseForm,
      fineBase,
      moss,
      options,
      moss.sizes!,
    );

    expect(applied.width).toBe("2368");
    expect(applied.height).toBe("1344");
    expect(applied.steps).toBe("30");
    expect(applied.cfg).toBe("2.8");
    expect(applied.sampler).toBe("er_sde");
    expect(applied.scheduler).toBe("beta");
    expect(applied.negativePrompt).toContain("Amputee");
    expect(applied.negativePrompt).toContain("merged bodies");
    expect(applied.negativePrompt).toContain("plastic airbrushed skin");
    expect(applied.loras).toEqual([]);
    // Unrelated user settings remain untouched.
    expect(applied.prompt).toBe(baseForm.prompt);
    expect(applied.promptStyle).toBe("director-zhang-yimou");
    expect(applied.seed).toBe("42");
    expect(applied.dlss5Enabled).toBe(true);
    expect(applied.seedvr2Enabled).toBe(false);
    expect(matchingModelPreset(moss, applied, options)?.id).toBe("fine-cinema-base");

    // Tweaking steps turns preset display to Custom while keeping the 3 MP framing table.
    const tweaked = { ...applied, steps: "28" };
    expect(matchingModelPreset(moss, tweaked, options)).toBeNull();
    expect(carriedModelPresetSizes(moss, tweaked)).toEqual(fineBase.sizes);

    // MOSS optimal 2 MP 4K and 12-step Fast DMD 4K presets toggle SeedVR2 + Blend cleanly.
    const fine2mp4k = moss.model_presets!.find((p) => p.id === "fine-cinema-2mp-4k")!;
    const fast4k = moss.model_presets!.find((p) => p.id === "fast-4k")!;
    const withFine2mp4k = applyModelPreset(baseForm, fine2mp4k, moss, options, moss.sizes!);
    expect(withFine2mp4k.steps).toBe("25");
    expect(withFine2mp4k.cfg).toBe("2.8");
    expect(withFine2mp4k.width).toBe("1920");
    expect(withFine2mp4k.height).toBe("1088");
    expect(withFine2mp4k.loras).toEqual([]);
    expect(withFine2mp4k.seedvr2Enabled).toBe(true);
    expect(matchingModelPreset(moss, withFine2mp4k, options)?.id).toBe("fine-cinema-2mp-4k");

    const withFast4k = applyModelPreset(withFine2mp4k, fast4k, moss, options, moss.sizes!);
    expect(withFast4k.workflow).toBe("fast");
    expect(withFast4k.steps).toBe("12");
    expect(withFast4k.loras).toEqual([]);
    expect(withFast4k.seedvr2Enabled).toBe(true);
    expect(matchingModelPreset(moss, withFast4k, options)?.id).toBe("fast-4k");

    // Switching back to Balanced remaps 16:9 back to the default 2 MP grid.
    const backToBalanced = applyModelPreset(
      applied,
      balanced,
      moss,
      options,
      fineBase.sizes!,
    );
    expect(backToBalanced.width).toBe("1920");
    expect(backToBalanced.height).toBe("1088");
    expect(matchingModelPreset(moss, backToBalanced, options)?.id).toBe("balanced");

    // Synthetic preset with an optional LoRA attaches it when installed and skips it when missing.
    const syntheticWithLora = {
      ...fineBase,
      id: "synthetic-lora-preset",
      loras: [{ name: OPTIONAL_STYLE_LORA, strength: 0.15 }],
    };
    const appliedWithLora = applyModelPreset(
      baseForm,
      syntheticWithLora,
      moss,
      options,
      moss.sizes!,
    );
    expect(appliedWithLora.loras).toEqual([
      { name: OPTIONAL_STYLE_LORA, strength: 0.15, triggers: ["atmospheric film"] },
    ]);
    const missingOptions = studioOptions(false);
    const appliedWithoutLora = applyModelPreset(
      baseForm,
      syntheticWithLora,
      moss,
      missingOptions,
      moss.sizes!,
    );
    expect(appliedWithoutLora.loras).toEqual([]);
  });

  it("applies Ideogram 4.6 Fine Cinema 2K/4K, toggles, and native 4K resolution tiers", () => {
    const options = studioOptions(false);
    const ideogram = backendFor(IDEOGRAM_MODEL);
    const fine2k = ideogram.model_presets!.find((p) => p.id === "fine-cinema-2k")!;
    const fine4k = ideogram.model_presets!.find((p) => p.id === "fine-cinema-4k")!;
    const fine4kDirect = ideogram.model_presets!.find((p) => p.id === "fine-cinema-4k-direct")!;
    const magic = ideogram.model_presets!.find((p) => p.id === "magic-2k")!;
    const native4k = ideogram.model_presets!.find((p) => p.id === "native-4k")!;

    const baseForm = {
      ...formFromDefaults(INITIAL_GENERATION_FORM, {
        ...GENERATION_DEFAULTS,
        options,
      }),
      model: IDEOGRAM_MODEL,
      width: "2048",
      height: "1152",
      magicPrompt: false,
    };

    const withFine2k = applyModelPreset(baseForm, fine2k, ideogram, options, options.sizes);
    expect(withFine2k.steps).toBe("16");
    expect(withFine2k.cfg).toBe("1.35");
    expect(withFine2k.sampler).toBe("er_sde");
    expect(withFine2k.scheduler).toBe("logit_normal_detail");
    expect(withFine2k.negativePrompt).toContain("plastic airbrushed skin");
    expect(withFine2k.negativePrompt).toContain("text overlay");
    expect(withFine2k.magicPrompt).toBe(false);
    expect(withFine2k.seedvr2Enabled).toBe(false);
    expect(withFine2k.width).toBe("2048");
    expect(withFine2k.height).toBe("1152");
    expect(matchingModelPreset(ideogram, withFine2k, options)?.id).toBe("fine-cinema-2k");

    // Optimal Fine Cinema 4K keeps the 2K base canvas and turns on SeedVR2 + Blend.
    const withFine4k = applyModelPreset(withFine2k, fine4k, ideogram, options, options.sizes);
    expect(withFine4k.cfg).toBe("1.35");
    expect(withFine4k.scheduler).toBe("logit_normal_detail");
    expect(withFine4k.width).toBe("2048");
    expect(withFine4k.height).toBe("1152");
    expect(withFine4k.seedvr2Enabled).toBe(true);
    expect(matchingModelPreset(ideogram, withFine4k, options)?.id).toBe("fine-cinema-4k");

    // Opt-in direct 4K renders 4096px natively without post-upscaling.
    const withFine4kDirect = applyModelPreset(withFine4k, fine4kDirect, ideogram, options, options.sizes);
    expect(withFine4kDirect.width).toBe("4096");
    expect(withFine4kDirect.height).toBe("2304");
    expect(withFine4kDirect.seedvr2Enabled).toBe(false);
    expect(matchingModelPreset(ideogram, withFine4kDirect, options)?.id).toBe("fine-cinema-4k-direct");

    const withMagic = applyModelPreset(baseForm, magic, ideogram, options, options.sizes);
    expect(withMagic.magicPrompt).toBe(true);
    expect(withMagic.width).toBe("2048");
    expect(withMagic.height).toBe("1152");
    expect(matchingModelPreset(ideogram, withMagic, options)?.id).toBe("magic-2k");

    const with4k = applyModelPreset(withMagic, native4k, ideogram, options, options.sizes);
    expect(with4k.magicPrompt).toBe(false);
    expect(with4k.steps).toBe("16");
    expect(with4k.width).toBe("4096");
    expect(with4k.height).toBe("2304");
    expect(matchingModelPreset(ideogram, with4k, options)?.id).toBe("native-4k");
  });

  it("applies Qwen-Image 2.1 Fine Cinema presets with tapered CFG 1.6, 4K SeedVR2, and 32-aligned sizes", () => {
    const options = composerOptions({
      models: [QWEN_MODEL],
      model_backends: checkpointBackends({
        [QWEN_MODEL]: backendLike(QWEN_MODEL),
      }),
    });
    const qwen = options.model_backends[QWEN_MODEL];
    const fine4k = qwen.model_presets!.find((p) => p.id === "fine-cinema-4k")!;
    const fine2mp4k = qwen.model_presets!.find((p) => p.id === "fine-cinema-2mp-4k")!;
    const fine2k = qwen.model_presets!.find((p) => p.id === "fine-cinema-2k")!;
    const fine2kHq = qwen.model_presets!.find((p) => p.id === "fine-cinema-2k-hq")!;
    const fine15mp = qwen.model_presets!.find((p) => p.id === "fine-cinema-1.5mp")!;
    const native2k = qwen.model_presets!.find((p) => p.id === "native-2k")!;

    const baseForm = {
      ...formFromDefaults(INITIAL_GENERATION_FORM, {
        ...GENERATION_DEFAULTS,
        options,
      }),
      model: QWEN_MODEL,
      width: "2048",
      height: "1152",
    };

    const withFine4k = applyModelPreset(baseForm, fine4k, qwen, options, options.sizes);
    expect(withFine4k.steps).toBe("25");
    expect(withFine4k.cfg).toBe("1.6");
    expect(withFine4k.seedvr2Enabled).toBe(true);
    expect(fine4k.sizes).toBeNull();
    expect(Number(withFine4k.width) * Number(withFine4k.height)).toBeLessThan(2_000_000);
    expect(matchingModelPreset(qwen, withFine4k, options)?.id).toBe("fine-cinema-4k");

    const withFine2mp4k = applyModelPreset(withFine4k, fine2mp4k, qwen, options, qwen.sizes!);
    expect(withFine2mp4k.seedvr2Enabled).toBe(true);
    expect(matchingModelPreset(qwen, withFine2mp4k, options)?.id).toBe("fine-cinema-2mp-4k");

    const withFine2k = applyModelPreset(baseForm, fine2k, qwen, options, options.sizes);
    expect(withFine2k.steps).toBe("25");
    expect(withFine2k.cfg).toBe("1.6");
    expect(withFine2k.sampler).toBe("er_sde");
    expect(withFine2k.scheduler).toBe("beta");
    expect(withFine2k.negativePrompt).toContain("merged bodies");
    expect(withFine2k.negativePrompt).toContain("plastic airbrushed skin");
    expect(Number(withFine2k.width) % 32).toBe(0);
    expect(Number(withFine2k.height) % 32).toBe(0);
    expect(matchingModelPreset(qwen, withFine2k, options)?.id).toBe("fine-cinema-2k");

    const withFineHq = applyModelPreset(withFine2k, fine2kHq, qwen, options, fine2k.sizes!);
    expect(withFineHq.steps).toBe("30");
    expect(withFineHq.cfg).toBe("1.6");
    expect(matchingModelPreset(qwen, withFineHq, options)?.id).toBe("fine-cinema-2k-hq");

    const withFine15 = applyModelPreset(withFineHq, fine15mp, qwen, options, fine2kHq.sizes!);
    expect(withFine15.steps).toBe("25");
    expect(withFine15.cfg).toBe("1.6");
    expect(fine15mp.sizes).toBeNull();
    expect(Number(withFine15.width) * Number(withFine15.height)).toBeLessThan(2_000_000);
    expect(matchingModelPreset(qwen, withFine15, options)?.id).toBe("fine-cinema-1.5mp");

    const withNative2k = applyModelPreset(withFine15, native2k, qwen, options, qwen.sizes!);
    expect(withNative2k.cfg).toBe("1");
    expect(withNative2k.sampler).toBe("euler");
    expect(withNative2k.scheduler).toBe("simple");
    expect(matchingModelPreset(qwen, withNative2k, options)?.id).toBe("native-2k");
  });

  it("applies Krea 2 Detail 4K, Fast 4K (1664px), and fixed draft presets with prompt adherence", () => {
    const options = studioOptions(false);
    const krea = options.model_backends[KREA2_MODEL];
    const detail4k = krea.model_presets!.find((p) => p.id === "detail-4k")!;
    const fast4k = krea.model_presets!.find((p) => p.id === "fast-4k")!;
    const fastDraft = krea.model_presets!.find((p) => p.id === "fast-4step")!;

    const baseForm = {
      ...formFromDefaults(INITIAL_GENERATION_FORM, {
        ...GENERATION_DEFAULTS,
        options,
      }),
      width: "2048",
      height: "1152",
    };

    expect(baseForm.scheduler).toBe("beta");
    expect(baseForm.promptAdherenceStrength).toBe("0.4");
    expect(matchingModelPreset(krea, baseForm, options)?.id).toBe("detail-4k");

    const withFast4k = applyModelPreset(baseForm, fast4k, krea, options, options.sizes);
    expect(withFast4k.width).toBe("1664");
    expect(withFast4k.height).toBe("928");
    expect(withFast4k.sampler).toBe("er_sde");
    expect(withFast4k.scheduler).toBe("beta");
    expect(withFast4k.promptAdherenceStrength).toBe("0.4");
    expect(withFast4k.seedvr2Enabled).toBe(true);
    expect(withFast4k.blendEnabled).toBe(true);
    expect(matchingModelPreset(krea, withFast4k, options)?.id).toBe("fast-4k");

    const withDraft = applyModelPreset(withFast4k, fastDraft, krea, options, fast4k.sizes!);
    expect(withDraft.workflow).toBe("fast");
    expect(withDraft.steps).toBe("4");
    expect(withDraft.promptAdherenceStrength).toBe("0");
    expect(withDraft.seedvr2Enabled).toBe(false);
    expect(matchingModelPreset(krea, withDraft, options)?.id).toBe("fast-4step");

    const restoredDetail = applyModelPreset(withDraft, detail4k, krea, options, options.sizes);
    expect(restoredDetail.workflow).toBe("standard");
    expect(restoredDetail.width).toBe("2048");
    expect(restoredDetail.height).toBe("1152");
    expect(restoredDetail.promptAdherenceStrength).toBe("0.4");
    expect(matchingModelPreset(krea, restoredDetail, options)?.id).toBe("detail-4k");
  });
});

describe("CreateView model preset control", () => {
  it("auto-selects optimal 4K defaults across all model families and renders dropdown capability explanations", async () => {
    const harness = await mountView(studioOptions(false), "en-US");
    try {
      // Default Krea 2 model lands on Detail 4K and surfaces its capability description.
      expect(harness.container.querySelector("#model-preset")?.textContent).toContain("Detail · 4K");
      expect(harness.container.querySelector("#model-hint")?.textContent).toContain(
        "photorealistic specialist",
      );

      // Switching to MOSS SFT auto-selects Fine Cinema 4K (2 MP + SeedVR2) with cinema negative prompt and no LoRAs.
      await openSelect(harness, "model");
      await pickOption(harness, MOSS_MODEL);
      expect(harness.container.querySelector("#model-preset")?.textContent).toContain(
        "Fine Cinema · 4K (2 MP + SeedVR2)",
      );
      expect(harness.container.querySelector("#model-hint")?.textContent).toContain(
        "multi-object spatial/counting",
      );
      await harness.act(() => {
        harness.container
          .querySelector<HTMLButtonElement>("#settings-negative .settings-section__toggle")
          ?.click();
      });
      expect(harness.container.querySelector<HTMLTextAreaElement>("#negative-prompt")?.value).toContain(
        "plastic airbrushed skin",
      );

      // Opening the preset dropdown renders capability explanations inside each option.
      await openSelect(harness, "model-preset");
      const menuHints = [...document.querySelectorAll(".select__option small")].map(
        (node) => node.textContent ?? "",
      );
      expect(menuHints.length).toBeGreaterThanOrEqual(6);
      expect(menuHints.some((hint) => hint.includes("Recommended default for 4K"))).toBe(true);
      await harness.act(() => {
        harness.container.querySelector<HTMLButtonElement>("#model-preset")?.click();
      });

      // Switching to Ideogram 4.6 swaps negative prompt cleanly and lands on Fine Cinema 4K.
      await openSelect(harness, "model");
      await pickOption(harness, IDEOGRAM_MODEL);
      expect(harness.container.querySelector("#model-preset")?.textContent).toContain(
        "Fine Cinema · 4K",
      );
      expect(harness.container.querySelector("#model-hint")?.textContent).toContain(
        "structured JSON captions",
      );
      expect(harness.container.querySelector<HTMLTextAreaElement>("#negative-prompt")?.value).toContain(
        "text overlay",
      );

      // Switching to Qwen 2.1 swaps negative prompt cleanly and lands on Fine Cinema 4K Fast.
      await openSelect(harness, "model");
      await pickOption(harness, QWEN_MODEL);
      expect(harness.container.querySelector("#model-preset")?.textContent).toContain(
        "Fine Cinema · 4K Fast",
      );
      expect(harness.container.querySelector("#model-hint")?.textContent).toContain(
        "Chinese/bilingual typography",
      );
      expect(harness.container.querySelector<HTMLTextAreaElement>("#negative-prompt")?.value).toContain(
        "merged bodies",
      );

      // Switching to Z-Image Turbo lands on Fine Cinema 4K (1536 tier, 12 steps ER-SDE/beta).
      await openSelect(harness, "model");
      await pickOption(harness, Z_IMAGE_MODEL);
      expect(harness.container.querySelector("#model-preset")?.textContent).toContain(
        "Fine Cinema · 4K",
      );
      await harness.act(() => {
        harness.container
          .querySelector<HTMLButtonElement>("#settings-sampling .settings-section__toggle")
          ?.click();
      });
      expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("12");
    } finally {
      harness.unmount();
    }
  });

  it("renders inline below Model, applies MOSS Fine Cinema + Director cinema style, and submits exact params", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const harness = await mountView(studioOptions(true), "en-US");

    await openSelect(harness, "model");
    await pickOption(harness, MOSS_MODEL);

    const modelField = harness.container.querySelector("#model")?.closest(".field");
    const presetField = harness.container.querySelector("#model-preset")?.closest(".field");
    expect(presetField).toBeInstanceOf(HTMLElement);
    expect(modelField?.nextElementSibling).toBe(presetField);

    await openSelect(harness, "size-preset");
    await pickOption(harness, "16:9");

    await openSelect(harness, "prompt-style");
    await pickOption(harness, "Zhang Yimou · Sculptural Color");

    await openSelect(harness, "model-preset");
    await pickOption(harness, "Fine Cinema · 3 MP base");

    expect(harness.container.querySelector("#model-preset")?.textContent).toContain(
      "Fine Cinema · 3 MP base",
    );
    expect(
      harness.container.querySelector("#size-preset")?.textContent,
    ).toContain("16:9");

    const textarea = harness.container.querySelector<HTMLTextAreaElement>("#prompt")!;
    await harness.act(() => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(
        textarea,
        "A neon wet street in Hong Kong",
      );
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>('button[type="submit"]')
        ?.click();
    });

    expect(submit).toHaveBeenCalledTimes(1);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model: MOSS_MODEL,
      width: 2368,
      height: 1344,
      steps: 30,
      cfg: 2.8,
      sampler: "er_sde",
      scheduler: "beta",
      prompt_style: "director-zhang-yimou",
      loras: [],
    });
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt).toContain(
      "plastic airbrushed skin",
    );
    harness.unmount();
  });

  it("localizes Model preset, capability explanations, and all 16 photorealistic styles in zh-CN", async () => {
    const harness = await mountView(studioOptions(false), "zh-CN");

    await openSelect(harness, "model");
    await pickOption(harness, MOSS_MODEL);

    expect(
      harness.container.querySelector('label[for="model-preset"]')?.textContent,
    ).toContain("模型预设");

    await openSelect(harness, "model-preset");
    const presetLabels = [...document.querySelectorAll(".select__option .select__label")].map(
      (node) => node.textContent,
    );
    const presetHints = [...document.querySelectorAll(".select__option small")].map(
      (node) => node.textContent,
    );
    expect(presetLabels.some((label) => label?.includes("电影精微 · 3 MP 底图"))).toBe(true);
    expect(presetHints.some((hint) => hint?.includes("推荐默认 4K"))).toBe(true);
    await pickOption(harness, "电影精微 · 3 MP 底图");

    expect(harness.container.querySelector("#model-preset-hint")?.textContent).toContain(
      "3 MP 原生电影直出",
    );

    await openSelect(harness, "prompt-style");
    const styleLabels = [...document.querySelectorAll(".select__option")].map(
      (node) => node.textContent,
    );
    // Off + 16 photorealistic presets + Custom prefix = 18 options.
    expect(styleLabels).toHaveLength(18);
    expect(styleLabels.some((label) => label?.includes("古装历史史诗"))).toBe(true);
    expect(styleLabels.some((label) => label?.includes("张艺谋 · 东方浓烈美学"))).toBe(true);
    expect(styleLabels.some((label) => label?.includes("韦斯·安德森 · 对称粉彩"))).toBe(true);
    harness.unmount();
  });
});
