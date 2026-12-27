import { afterEach, describe, expect, it, vi } from "vitest";

import { AppShell } from "../../src/components/AppShell";
import { registerServiceTranslations, type Locale } from "../../src/i18n";
import { formatBytes } from "../../src/lib/format";
import { api } from "../../src/lib/api";
import type { GenerationDraft } from "../../src/lib/generation";
import type {
  ComposerOptions,
  EnhancementSettings,
  GenerationDefaults,
  Recipe,
} from "../../src/types/api";
import { CreateView } from "../../src/views/CreateView";
import {
  COMPOSER_LIMITS,
  DEFAULT_ENHANCEMENT,
  DEFAULT_FINISHING_PARAMS,
  DEFAULT_TOGGLES,
  DLSS5_BRIGHT_NATURAL,
  KREA2_MODEL,
  MOSS_DMD_MODEL,
  MOSS_MODEL,
  QWEN_MODEL,
  MOSS_FINETUNE_MODEL,
  Z_IMAGE_MODEL,
  backendFor,
  backendLike,
  checkpointBackends,
  composerOptions,
  withPublishedWorkflows,
} from "../backendFixtures";
import { render, type RenderHarness } from "../harness";

// The relay instructions a service publishes as its first presets and defaults.
const SOURCE_PREFIX = "Flat editorial caricature with bold contours.";
const TARGET_PREFIX = "A realistic cinematic photograph of the same scene.";
const { max_lora_strength: MAX_LORA_STRENGTH, max_prompt_length: MAX_PROMPT_LENGTH } = COMPOSER_LIMITS;

const ENHANCEMENT: EnhancementSettings = {
  model_upscale: DEFAULT_ENHANCEMENT.model_upscale,
  dlss5: DEFAULT_ENHANCEMENT.dlss5,
  preset: "seedvr2-blend",
  revision: 1,
  tiled_redraw: {
    enabled: false,
    model: null,
    upscale_model: "4xNomosWebPhoto_RealPLKSR.pth",
    upscale_by: 2,
    steps: 2,
    sampler: "euler",
    scheduler: "simple",
    denoise: 0.1, cfg: 1,
    traversal: "checkerboard",
    seed: "82616517812345",
  },
  color_match: { enabled: false, method: "hm-mkl-hm", strength: 0.22 },
  seedvr2: {
    enabled: true,
    model: "seedvr2_ema_7b_fp16.safetensors",
    resolution: 4096,
    max_resolution: 4096,
    color_correction: "lab",
    seed: 1234567892,
  },
  blend: {
    enabled: true,
    upscale_model: "4xNomosWebPhoto_RealPLKSR.pth",
    refiner_model: "1xSkinContrast-SuperUltraCompact.pth",
    factor: 0.4,
    mode: "normal",
  },
};

/** This deployment's decode VAEs as the service lists and labels them. */
const DECODE_VAES = ["qwen_image_vae.safetensors", "Wan2.1_VAE.pth"];
const DECODE_VAE_LABELS = {
  "qwen_image_vae.safetensors": "qwen_image_vae",
  "Wan2.1_VAE.pth": "Wan2.1_VAE",
};

/** Krea 2 as the service publishes it, with this deployment's decode VAEs. */
const KREA_BACKEND = {
  ...backendLike(KREA2_MODEL),
  decode_vaes: DECODE_VAES,
  decode_vae_labels: DECODE_VAE_LABELS,
};

const OPTIONS: ComposerOptions = composerOptions({
  limits: COMPOSER_LIMITS,
  sizes: [
    {
      ratio: "1:1",
      label: "Square",
      width: 2048,
      height: 2048,
      orientation: "square",
    },
  ],
  models: ["krea2-flux.safetensors", "turbo.safetensors"],
  // The service describes every model it lists.
  model_backends: checkpointBackends({
    "krea2-flux.safetensors": KREA_BACKEND,
    "turbo.safetensors": KREA_BACKEND,
  }),
  decode_vaes: DECODE_VAES,
  lora_collections: [{
    schema: 1,
    id: "styles",
    label: "Styles",
    kind: "style",
    selection: "multiple",
    description: "Visual styles",
    items: ["grain", "skin"].map((id) => ({
      id,
      label: id,
      path: `${id}.safetensors`,
      version: "",
      description: `${id} style`,
      default_strength: 0.5,
      min_strength: -MAX_LORA_STRENGTH,
      max_strength: MAX_LORA_STRENGTH,
      recommended_min_strength: -MAX_LORA_STRENGTH,
      recommended_max_strength: MAX_LORA_STRENGTH,
      step: 0.05,
      default_visible: true,
      sensitive: false,
      compatibility: {}, families: ["krea2"],
    })),
  }],
  visual_relay_modes: [
    {
      id: "off",
      label: "Off",
      description: "Generate the requested image directly.",
    },
    {
      id: "fast",
      label: "Fast",
      description: "Faster. Preserves composition with a reference image and depth guidance.",
      compatible_models: ["krea2-flux.safetensors"],
    },
    {
      id: "fidelity",
      label: "Fidelity",
      description: "Slower. Adds identity guidance to preserve the subject more closely.",
      compatible_models: ["krea2-flux.safetensors"],
    },
  ],
  visual_relay_presets: {
    source: [
      {
        id: "editorial-caricature",
        label: "Editorial caricature",
        description: "Bold flat source.",
        prefix: SOURCE_PREFIX,
      },
    ],
    target: [
      {
        id: "cinematic-photo",
        label: "Cinematic photograph",
        description: "Realistic photo.",
        prefix: TARGET_PREFIX,
      },
      {
        id: "cinematic-3d",
        label: "Cinematic 3D",
        description: "Dimensional character render.",
        prefix: "A polished cinematic 3D character render.",
      },
    ],
  },
  enhancement: {
    presets: [
      {
        id: "seedvr2-blend",
        revision: 1,
        label: "SeedVR2 + Blend",
        description: "Balanced enhancement",
        settings: ENHANCEMENT,
      },
      {
        id: "tiled-redraw",
        revision: 2,
        label: "Tiled redraw",
        description: "Original flow through tiled redraw and ColorMatch",
        sizes: [{
          ratio: "1:1",
          label: "Square",
          width: 1248,
          height: 1248,
          orientation: "square",
        }, {
          ratio: "9:16",
          label: "Portrait Widescreen",
          width: 928,
          height: 1664,
          orientation: "portrait",
        }],
        settings: {
          ...ENHANCEMENT,
          preset: "tiled-redraw",
          revision: 2,
          tiled_redraw: { ...ENHANCEMENT.tiled_redraw, enabled: true },
          color_match: { ...ENHANCEMENT.color_match, enabled: true },
          seedvr2: { ...ENHANCEMENT.seedvr2, enabled: false },
          blend: { ...ENHANCEMENT.blend, enabled: false },
        },
      },
      {
        id: "tiled-redraw-seedvr2-blend",
        revision: 2,
        label: "Maximum detail",
        description: "Original complete enhancement flow",
        sizes: [{
          ratio: "1:1",
          label: "Square",
          width: 1248,
          height: 1248,
          orientation: "square",
        }, {
          ratio: "9:16",
          label: "Portrait Widescreen",
          width: 928,
          height: 1664,
          orientation: "portrait",
        }],
        settings: {
          ...ENHANCEMENT,
          preset: "tiled-redraw-seedvr2-blend",
          revision: 2,
          tiled_redraw: { ...ENHANCEMENT.tiled_redraw, enabled: true },
          color_match: { ...ENHANCEMENT.color_match, enabled: true },
          blend: { ...ENHANCEMENT.blend, refiner_model: null },
        },
      },
    ],
    upscale_models: [
      "4x-UltraSharpV2_Lite.pth",
      "4xFaceUpDAT.pth",
      "4xNomosWebPhoto_RealPLKSR.pth",
      "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
      "1xSkinContrast-SuperUltraCompact.pth",
    ],
    refiner_models: ["1xSkinContrast-SuperUltraCompact.pth"],
    // The listed models that redraw.
    refinement_models: ["krea2-flux.safetensors", "turbo.safetensors"],
    blend_presets: [
      {
        id: "fast-natural-skin",
        label: "Fast natural skin",
        description: "Fastest (~1–2s), natural skin pores, no stripes or color shift.",
        upscale_model: "4x-UltraSharpV2_Lite.pth",
        refiner_model: null,
        mode: DEFAULT_ENHANCEMENT.blend.mode,
      },
      {
        id: "portrait-filmic",
        label: "Portrait filmic skin",
        description: "Dedicated portrait model for soft, filmic human skin (~20s).",
        upscale_model: "4xFaceUpDAT.pth",
        refiner_model: null,
        mode: DEFAULT_ENHANCEMENT.blend.mode,
      },
      {
        id: "archival-fidelity",
        label: "Archival fidelity (SwinIR)",
        description: "Non-GAN reconstruction for maximum source fidelity (~22s).",
        upscale_model: "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        refiner_model: null,
        mode: DEFAULT_ENHANCEMENT.blend.mode,
      },
    ],
    upscale_model_options: [
      {
        id: "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        label: "SwinIR classical x4 · Fidelity",
        description:
          "Highest-fidelity reconstruction for faces, text, diagrams, and source-preserving work.",
      },
      {
        id: "4xNomosWebPhoto_RealPLKSR.pth",
        label: "NomosWebPhoto · Fast photo",
        description:
          "Fast photographic enhancement with stronger texture changes.",
      },
      {
        id: "1xSkinContrast-SuperUltraCompact.pth",
        label: "1xSkinContrast-SuperUltraCompact.pth",
        description: "",
      },
    ],
    seedvr2_models: ["seedvr2_ema_7b_fp16.safetensors"],
    samplers: ["er_sde", "euler"],
    schedulers: ["simple"],
    color_match_methods: ["hm-mkl-hm"],
    color_corrections: ["lab"],
    blend_modes: ["normal"],
    dlss5_bright_natural: DLSS5_BRIGHT_NATURAL,
  },
});

const DEFAULTS: GenerationDefaults = {
  default_recipe_id: "default",
  original_recipe_id: "default",
  prompt: "",
  toggles: DEFAULT_TOGGLES,
  params: {
    seed: 12_345,
    ...DEFAULT_FINISHING_PARAMS,
    width: 2048,
    height: 2048,
    steps: 8,
    model: "krea2-flux.safetensors",
    decode_vae: "qwen_image_vae.safetensors",
    negative_prompt: "blurry",
    negative_guidance_strength: 0,
    negative_guidance_steps: 5,
    cfg: 1,
    sampler: "euler",
    scheduler: "simple",
    tonal_balance: false,
    visual_relay_mode: "off",
    visual_relay_source_prefix: SOURCE_PREFIX,
    visual_relay_target_prefix: TARGET_PREFIX,
    loras: [{ name: "grain.safetensors", strength: 0.5, triggers: [] }],
  },
  enhancement: ENHANCEMENT,
  output: {
    subdir: "",
    format: "jpg",
    root: "/data/imago/jobs",
  },
  options: OPTIONS,
};

/** The defaults with the model described as the service publishes Krea 2. */
const KREA_DEFAULTS: GenerationDefaults = {
  ...DEFAULTS,
  options: OPTIONS,
};

function mockDefaultRecipeCatalog() {
  const recipe: Recipe = {
    id: DEFAULTS.original_recipe_id,
    name: "Default",
    description: "",
    params: DEFAULTS.params,
    enhancement: DEFAULTS.enhancement,
    output: {
      subdir: DEFAULTS.output.subdir,
      format: DEFAULTS.output.format,
    },
    created_at: "2026-09-01T00:00:00Z",
    updated_at: "2026-09-01T00:00:00Z",
  };
  vi.spyOn(api, "recipes").mockResolvedValue({
    recipes: [recipe],
    total: 1,
    default_recipe_id: recipe.id,
    original_recipe_id: recipe.id,
  });
}

async function mount(
  defaults: GenerationDefaults = DEFAULTS,
  expand = true,
  locale: Locale | null = "en-US",
  withShell = false,
  draftProps: {
    draft?: GenerationDraft;
    onDraftChange?: (draft: GenerationDraft) => void;
  } = {},
) {
  vi.spyOn(api, "defaults").mockResolvedValue(withPublishedWorkflows(defaults));
  // The mocked client skips the translations a real load registers.
  for (const backend of Object.values(defaults.options.model_backends ?? {})) {
    registerServiceTranslations(backend.translations);
  }
  if (!vi.isMockFunction(api.identityReferences)) {
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
  }
  const view = (
    <CreateView
      status={null}
      onAccepted={() => {}}
      onNotify={() => {}}
      {...draftProps}
    />
  );
  const harness = render(
    withShell ? (
      <AppShell view="studio" onNavigate={() => {}}>
        {view}
      </AppShell>
    ) : view,
    { locale, persist: false },
  );
  await harness.act(async () => {
    await Promise.resolve();
  });
  if (expand) {
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".advanced__toggle")
        ?.click();
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>("#generation-advanced-toggle")?.click();
    });
  }
  return harness;
}

function menuOptions() {
  return [...document.querySelectorAll(".select__option")].map(
    (node) => node.textContent ?? "",
  );
}

async function openMenu(harness: RenderHarness, id: string) {
  await harness.act(async () => {
    harness.container.querySelector<HTMLButtonElement>(`#${id}`)?.click();
  });
}

async function selectMode(harness: RenderHarness, label: string) {
  await harness.act(async () => {
    [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        '#studio-workflow [role="radio"]',
      ),
    ]
      .find((option) => option.textContent?.includes(label))
      ?.click();
  });
}

async function revertRecipeChanges(harness: RenderHarness) {
  await openMenu(harness, "generation-recipe");
  await harness.act(async () => {
    [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        '#recipe-picker-popover [role="menuitem"]',
      ),
    ]
      .find((item) => item.textContent?.includes("Revert changes"))
      ?.click();
  });
}

async function chooseOption(harness: RenderHarness, text: string) {
  await harness.act(async () => {
    [...document.querySelectorAll<HTMLElement>(".select__option")]
      .find((node) => node.textContent?.includes(text))
      ?.click();
  });
}

function setNativeValue(
  node: HTMLInputElement | HTMLTextAreaElement,
  value: string,
) {
  const setter = Object.getOwnPropertyDescriptor(
    node instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype,
    "value",
  )?.set;
  setter?.call(node, value);
  node.dispatchEvent(new Event("input", { bubbles: true }));
}

async function promptAndSubmit(harness: RenderHarness) {
  const prompt = harness.container.querySelector<HTMLTextAreaElement>(
    "textarea#prompt",
  );
  await harness.act(async () => {
    if (prompt) setNativeValue(prompt, "a quiet street");
  });
  await harness.act(async () => {
    harness.container
      .querySelector<HTMLButtonElement>(".button--generate")
      ?.click();
    await Promise.resolve();
  });
}

function rows(harness: RenderHarness) {
  return [...harness.container.querySelectorAll(".lora-row")];
}

afterEach(() => {
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("Composer model selection", () => {
  it("submits a lossless draft without enhancement", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({job:{id:"draft"}} as never);
    const harness = await mount();
    await harness.act(async () => { harness.container.querySelector<HTMLInputElement>("#prompt-draft-only")?.click(); });
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0][0].draft).toBe(true);
    expect(submit.mock.calls[0][0].enhancement).toBeUndefined();
    harness.unmount();
  });
  it("keeps the workbench focused without a processing-flow panel or automatic preview", async () => {
    const harness = await mount();
    await harness.act(async () => { await new Promise((resolve) => setTimeout(resolve, 400)); });
    expect(harness.container.querySelector(".program-panel")).toBeNull();
    expect(harness.container.querySelector(".pipeline-graph")).toBeNull();
    harness.unmount();
  });

  it("keeps model selection in the inspector without a duplicate library entry", async () => {
    const harness = await mount();
    expect(harness.container.querySelector("#model")).not.toBeNull();
    expect(harness.container.querySelector("#program-model-catalog")).toBeNull();
    expect([...harness.container.querySelectorAll("button")].some((button) => button.textContent === "Model library")).toBe(false);
    harness.unmount();
  });

  it("exposes Workflow selector, WorkflowCanvas for multi-image editing and cutout, and transparent PNG helper", async () => {
    const model = "qwen_image/qwen-image-2.1__bf16.safetensors";
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS,
        models: [...OPTIONS.models, model],
        workflows: [
          {
            id: "text-to-image",
            label: "Text to image",
            description: "T2I",
            canvas: "prompt",
            allowed_families: ["krea2", "qwen_image"],
            models: [...OPTIONS.models, model],
            sections: ["generation", "upscale", "finishing", "delivery"],
            edit_mode: null,
            prompt_optional: false,
            supports_alpha: true,
            forces_png: false,
            supports_refine: true,
            supports_finishing: true,
          },
          {
            id: "image-edit",
            label: "Image edit",
            description: "Multi-image editing",
            canvas: "multi-reference-prompt",
            allowed_families: ["qwen_image"],
            models: [model],
            sections: ["generation", "upscale", "finishing", "delivery"],
            edit_mode: "instruction",
            prompt_optional: false,
            supports_alpha: true,
            forces_png: false,
            supports_refine: true,
            supports_finishing: true,
          },
          {
            id: "remove-background",
            label: "Remove background",
            description: "One-click RGBA PNG",
            canvas: "single-source-cutout",
            allowed_families: ["qwen_image"],
            models: [model],
            sections: ["generation", "delivery"],
            edit_mode: "remove_background",
            prompt_optional: true,
            supports_alpha: true,
            forces_png: true,
            supports_refine: false,
            supports_finishing: false,
          },
        ],
        model_backends: {
          ...OPTIONS.model_backends,
          [model]: backendLike(QWEN_MODEL),
        },
      },
    });
    expect(harness.container.querySelector("#studio-workflow")).not.toBeNull();
    await selectMode(harness, "Image edit");
    expect(harness.container.querySelector(".workflow-canvas")).not.toBeNull();
    expect(harness.container.querySelector<HTMLInputElement>("#edit-source")?.multiple).toBe(true);
    expect(harness.container.querySelector("#edit-resolution")).not.toBeNull();
    expect(harness.container.querySelector("#edit-canvas-size")).not.toBeNull();
    expect(harness.container.querySelector("#edit-transparent-png")).not.toBeNull();
    // Non-cutout image edit keeps the default JPEG output format rather than forcing PNG.
    expect(harness.container.querySelector("#settings-delivery .settings-section__title small")?.textContent).toBe("JPEG");

    // Switching to Remove background hides incompatible finishing sections, switches to single-source cutout, and forces PNG.
    await selectMode(harness, "Remove background");
    expect(harness.container.querySelector<HTMLInputElement>("#edit-source")?.multiple).toBe(false);
    expect(harness.container.querySelector("#settings-upscale")).toBeNull();
    expect(harness.container.querySelector("#settings-finishing")).toBeNull();
    expect(harness.container.querySelector("#settings-delivery .settings-section__title small")?.textContent).toBe("PNG");

    // Switching back to Text to image removes WorkflowCanvas, restores finishing sections, and keeps JPEG.
    await selectMode(harness, "Text to image");
    expect(harness.container.querySelector(".workflow-canvas")).toBeNull();
    expect(harness.container.querySelector("#settings-upscale")).not.toBeNull();
    expect(harness.container.querySelector("#settings-delivery .settings-section__title small")?.textContent).toBe("JPEG");
    harness.unmount();
  });

  it("uses backend metadata for shared-library IDs rather than filename rules", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const model = "shared_poster_model";
    // A model without LoRAs, decode VAEs or prompt checks, under an ID
    // whose name says nothing about its family.
    const backend = backendLike(QWEN_MODEL);
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS, models: [...OPTIONS.models, model],
        model_backends: { ...OPTIONS.model_backends, [model]: backend },
      },
    });
    await openMenu(harness, "model");
    await chooseOption(harness, backend.model_label);
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe(String(backend.default_steps));
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.max).toBe(String(backend.composer.steps_max));
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe(String(backend.default_cfg));
    expect(harness.container.querySelector("#style-stack")).toBeNull();
    expect(harness.container.querySelector("#decode-vae")).toBeNull();
    expect(harness.container.querySelector("#settings-checks")).toBeNull();
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model,
      steps: backend.default_steps,
      cfg: backend.default_cfg,
      sampler: backend.default_sampler,
      scheduler: backend.default_scheduler,
      loras: [],
    });
    harness.unmount();
  });

  it("applies a checkpoint's published sampling profile and framing", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const model = MOSS_FINETUNE_MODEL;
    const backend = backendFor(model);
    // The service frames the checkpoint with its profile's own sizes.
    const square = backend.sizes!.find((size) => size.ratio === "1:1")!;
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS,
        models: [...OPTIONS.models, model],
        model_backends: { ...OPTIONS.model_backends, [model]: backend },
      },
    });
    await openMenu(harness, "model");
    await chooseOption(harness, backend.model_label);
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe(String(backend.default_steps));
    expect(harness.container.querySelector("#size-preset")?.textContent).toContain("1:1");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model,
      width: square.width,
      height: square.height,
      steps: backend.default_steps,
      cfg: backend.default_cfg,
      sampler: backend.default_sampler,
      scheduler: backend.default_scheduler,
      workflow: "standard",
    });
    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Standard");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe(String(backend.default_steps));
    harness.unmount();
  });

  it("submits defaults and recipes without inheriting a hidden Krea decoder", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    // A model that takes no separate decode VAE.
    const model = QWEN_MODEL;
    const backend = backendFor(model);
    const params: GenerationDefaults["params"] = {
      ...DEFAULTS.params, model,
      steps: backend.default_steps, cfg: backend.default_cfg,
      width: 1440, height: 2176,
      sampler: backend.default_sampler, scheduler: backend.default_scheduler,
      workflow: "standard",
      decode_vae: "qwen_image_vae.safetensors", loras: [],
    };
    const recipe: Recipe = {
      id: "qwen", name: "Qwen", description: "", params, enhancement: ENHANCEMENT,
      output: { subdir: "", format: "jpg" }, created_at: "", updated_at: "",
    };
    vi.spyOn(api, "recipes").mockResolvedValue({
      recipes: [recipe], total: 1, default_recipe_id: recipe.id,
      original_recipe_id: "default",
    });
    const harness = await mount({
      ...DEFAULTS, params, default_recipe_id: recipe.id,
      options: {
        ...OPTIONS, models: [...OPTIONS.models, model],
        model_backends: { ...OPTIONS.model_backends, [model]: backend },
      },
    });
    expect(harness.container.querySelector("#decode-vae")).toBeNull();
    await promptAndSubmit(harness);
    expect(submit).toHaveBeenCalledTimes(1);
    expect(submit.mock.calls[0]?.[0]?.params).not.toHaveProperty("decode_vae");
    await openMenu(harness, "model");
    await chooseOption(harness, "krea2-flux");
    await revertRecipeChanges(harness);
    await promptAndSubmit(harness);
    expect(submit).toHaveBeenCalledTimes(2);
    expect(submit.mock.calls[1]?.[0]?.params).toMatchObject({
      model,
      steps: backend.default_steps,
      cfg: backend.default_cfg,
      sampler: backend.default_sampler,
      scheduler: backend.default_scheduler,
    });
    expect(submit.mock.calls[1]?.[0]?.params).not.toHaveProperty("decode_vae");
    harness.unmount();
  });

  it("applies a MOSS checkpoint's own sampling and 1 MP framing profile", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const model = "MOSS_Finetune_V1_int8_convrot.safetensors";
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS,
        models: [...OPTIONS.models, model],
        model_backends: checkpointBackends({
          ...OPTIONS.model_backends,
          [model]: {
            ...backendLike(MOSS_MODEL),
            composer: { ...backendLike(MOSS_MODEL).composer!, fixed_steps: 25 },
            default_steps: 25,
            default_cfg: 2.5,
            default_sampler: "er_sde",
            default_scheduler: "simple",
            samplers: ["er_sde"],
            schedulers: ["simple"],
            sizes: [
              {
                ratio: "2:3",
                label: "Portrait Photo",
                width: 832,
                height: 1248,
                orientation: "portrait",
              },
            ],
          },
        }),
      },
    });
    await openMenu(harness, "model");
    await chooseOption(harness, model.replace(/\.safetensors$/, ""));
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("25");
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe("2.5");
    expect(harness.container.querySelector("#size-preset")?.textContent).toContain("2:3");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model,
      width: 832,
      height: 1248,
      steps: 25,
      cfg: 2.5,
      sampler: "er_sde",
      scheduler: "simple",
      workflow: "standard",
    });
    harness.unmount();
  });

  it("switches between standard MOSS and managed eight-step DMD", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS, models: [...OPTIONS.models, "moss_image_sft", "moss_image_sft_dmd"],
        model_backends: checkpointBackends({
          ...OPTIONS.model_backends,
          "krea2-flux": backendLike(KREA2_MODEL),
          "krea2-flux.safetensors": backendLike(KREA2_MODEL),
          moss_image_sft: backendLike(MOSS_MODEL),
          moss_image_sft_dmd: backendLike(MOSS_DMD_MODEL),
        }),
      },
    });
    await openMenu(harness, "model");
    await chooseOption(harness, "moss_image_sft");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("25");
    await openMenu(harness, "model");
    await chooseOption(harness, "moss_image_sft_dmd");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("8");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.disabled).toBe(true);
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe("1");
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.disabled).toBe(true);
    expect(harness.container.querySelector("#settings-negative")).toBeNull();
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model: "moss_image_sft_dmd", steps: 8, cfg: 1,
      sampler: "euler", scheduler: "moss", negative_prompt: "", loras: [],
    });

    await openMenu(harness, "model");
    await chooseOption(harness, "moss_image_sft");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("25");
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe("2.8");
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.disabled).toBe(false);
    expect(harness.container.querySelector("#settings-negative")).not.toBeNull();
    expect(harness.container.querySelector<HTMLInputElement>("#negative-prompt")?.value).toContain("severed hands");
    harness.unmount();
  });

  it("switches between Standard (25 steps) and Fast 12-step DMD MOSS workflows", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS, models: [...OPTIONS.models, "moss_image_sft", "moss_image_sft_dmd"],
        model_backends: checkpointBackends({
          ...OPTIONS.model_backends,
          "krea2-flux": backendLike(KREA2_MODEL),
          "krea2-flux.safetensors": backendLike(KREA2_MODEL),
          moss_image_sft: backendLike(MOSS_MODEL),
          moss_image_sft_dmd: backendLike(MOSS_DMD_MODEL),
        }),
      },
    });
    await openMenu(harness, "model");
    await chooseOption(harness, "moss_image_sft");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("25");
    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Fast · 12-step DMD");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("12");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.disabled).toBe(false);
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.disabled).toBe(false);
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      workflow: "fast", steps: 12, sampler: "er_sde", scheduler: "simple",
    });
    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Standard (25 steps)");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("25");
    await openMenu(harness, "model");
    await chooseOption(harness, "moss_image_sft_dmd");
    expect(harness.container.querySelector("#model-workflow")).toBeNull();
    harness.unmount();
  });

  it.each(["en-US", "zh-CN"] as const)("keeps the custom MOSS workflow below its model and visible in collapsed summaries (%s)", async (locale) => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const model = "moodyMossMixFreeDownload_v1025STEPSCFG3_fp8.safetensors";
    const workflowLabel = locale === "zh-CN" ? "MOSS 工作流" : "MOSS workflow";
    const fastLabel = locale === "zh-CN" ? "快速 · 12 步 DMD" : "Fast · 12-step DMD";
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS, models: [...OPTIONS.models, model],
        model_backends: checkpointBackends({
          ...OPTIONS.model_backends,
          [model]: backendLike(MOSS_MODEL),
        }),
      },
    }, false, locale);
    // The default Krea checkpoint offers its own workflows, not MOSS's.
    expect(harness.container.querySelector('label[for="model-workflow"]')?.textContent).not.toContain(workflowLabel);
    await openMenu(harness, "model");
    await chooseOption(harness, model.replace(/\.safetensors$/, ""));
    const modelField = harness.container.querySelector("#model")?.closest(".field");
    const presetField = harness.container.querySelector("#model-preset")?.closest(".field");
    const workflowField = harness.container.querySelector("#model-workflow")?.closest(".field");
    const framingField = harness.container.querySelector("#size-preset")?.closest(".field");
    expect(presetField).toBeInstanceOf(HTMLElement);
    expect(workflowField).toBeInstanceOf(HTMLElement);
    expect(modelField?.nextElementSibling).toBe(presetField);
    expect(presetField?.nextElementSibling).toBe(framingField);
    // The workflow follows the framing (after the style look the service offers).
    expect(
      framingField!.compareDocumentPosition(workflowField!) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(harness.container.querySelector('label[for="model-workflow"]')?.textContent).toContain(workflowLabel);
    await openMenu(harness, "model-workflow");
    await chooseOption(harness, fastLabel);
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>("#settings-generation .settings-section__toggle")?.click();
    });
    expect(harness.container.querySelector("#model-workflow")).toBeNull();
    expect(harness.container.querySelector("#settings-generation-heading")?.textContent).toContain(fastLabel);
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model, workflow: "fast", steps: 12, cfg: 3, sampler: "er_sde", scheduler: "simple",
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>("#settings-generation .settings-section__toggle")?.click();
    });
    expect(harness.container.querySelector("#model-workflow")?.textContent).toContain(fastLabel);
    await openMenu(harness, "model-workflow");
    await chooseOption(harness, locale === "zh-CN" ? "标准（25 步推荐）" : "Standard (25 steps)");
    expect(harness.container.querySelector("#settings-generation-heading")?.textContent).not.toContain(fastLabel);
    harness.unmount();
  });

  it("selects MOSS defaults, gates Krea controls, and submits the MOSS program", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      options: {
        ...OPTIONS, models: [...OPTIONS.models, "moss_image_sft"],
        model_backends: checkpointBackends({
          ...OPTIONS.model_backends,
          "krea2-flux": backendLike(KREA2_MODEL),
          "krea2-flux.safetensors": backendLike(KREA2_MODEL),
          moss_image_sft: backendLike(MOSS_MODEL),
        }),
      },
    });
    await openMenu(harness, "model");
    await chooseOption(harness, "moss_image_sft");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("25");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.max).toBe("100");
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe("2.8");
    expect(harness.container.querySelector<HTMLButtonElement>("#scheduler")?.textContent).toContain("beta");
    // The decoder list is the service's compatible set for this model.
    expect(harness.container.querySelector("#decode-vae")?.textContent).toContain(
      backendFor(MOSS_MODEL).decode_vae_labels[backendFor(MOSS_MODEL).decode_vaes[0]],
    );
    // MOSS-Image SFT publishes LoRA formats, so its own adapters are offered.
    expect(harness.container.querySelector("#style-stack")).not.toBeNull();
    expect(harness.container.querySelector<HTMLButtonElement>("#sampler")?.disabled).toBe(false);
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model: "moss_image_sft", steps: 25, cfg: 2.8, sampler: "er_sde", scheduler: "beta",
      loras: [], decode_vae: backendFor(MOSS_MODEL).decode_vaes[0],
    });
    await openMenu(harness, "model");
    await chooseOption(harness, "krea2-flux");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("8");
    expect(harness.container.querySelector("#decode-vae")).not.toBeNull();
    expect(harness.container.querySelector("#style-stack")).not.toBeNull();
    harness.unmount();
  });

  it("offers the checkpoints the service actually has", async () => {
    const harness = await mount();

    await openMenu(harness, "model");

    expect(menuOptions()).toEqual([
      "krea2-flux.safetensors",
      "turbo.safetensors",
    ]);
    expect(harness.container.textContent).not.toContain("Inherit");
    harness.unmount();
  });

});

describe("Composer feature exposure", () => {
  it("applies a model's fixed workflows and restores the sampling they replace", async () => {
    const harness = await mount(KREA_DEFAULTS);
    const steps = () => harness.container.querySelector<HTMLInputElement>("#steps")?.value;
    const standardSteps = steps();

    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Fast");
    expect(harness.container.querySelector<HTMLButtonElement>("#sampler")?.disabled).toBe(true);
    expect(steps()).toBe("4");
    expect(harness.container.querySelector('.generation-settings__steps output')?.textContent).toBe("4");
    expect(harness.container.querySelector(".generation-settings__mode-note")?.textContent)
      .toContain("4 steps, euler / simple. Set by the workflow.");
    expect(harness.container.querySelector<HTMLButtonElement>("#decode-vae")?.disabled).toBe(false);

    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Explore");
    expect(steps()).toBe("8");
    expect(harness.container.querySelector(".generation-settings__mode-note")?.textContent)
      .toContain("8 steps");

    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Standard");
    expect(steps()).toBe(standardSteps);
    expect(harness.container.querySelector<HTMLButtonElement>("#sampler")?.disabled).toBe(false);
    harness.unmount();
  });

  it("leaves a hydrated fixed workflow for the model's standard preset", async () => {
    const harness = await mount({
      ...KREA_DEFAULTS,
      params: {
        ...KREA_DEFAULTS.params,
        workflow: "fast",
        steps: 4,
        cfg: 1,
        sampler: "euler",
        scheduler: "simple",
      },
    });
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("4");

    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Standard");

    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).not.toBe("4");
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe("1");
    harness.unmount();
  });

  it("places Image pipeline and enhancements after base generation", async () => {
    const harness = await mount();
    const sections = [
      ...harness.container.querySelectorAll(
        "#advanced-controls .settings-section",
      ),
    ]
      .sort(
        (left, right) =>
          Number(getComputedStyle(left).order) -
          Number(getComputedStyle(right).order),
      )
      .map((section) => section.getAttribute("aria-labelledby"));

    expect(sections.slice(0, 3)).toEqual([
      "settings-generation-heading",
      "settings-style-heading",
      "settings-negative-heading",
    ]);
    expect(
      harness.container.querySelector("#settings-guidance"),
    ).toBeNull();
    harness.unmount();
  });

  it("shows Visual guidance only on the left canvas when the Visual guidance workflow is selected", async () => {
    const harness = await mount();

    expect(
      harness.container.querySelector(".guidance-canvas"),
    ).toBeNull();
    await selectMode(harness, "Visual guidance");
    expect(
      harness.container.querySelector(".guidance-canvas"),
    ).not.toBeNull();
    expect(
      harness.container.querySelector("#settings-guidance"),
    ).toBeNull();
    await selectMode(harness, "Text to image");
    expect(
      harness.container.querySelector(".guidance-canvas"),
    ).toBeNull();
    harness.unmount();
  });

  it("falls back to an available relay mode from an older draft", async () => {
    const defaults: GenerationDefaults = {
      ...DEFAULTS,
      params: {
        ...DEFAULTS.params,
        visual_relay_mode: "fidelity",
      },
      options: {
        ...DEFAULTS.options,
        visual_relay_modes: DEFAULTS.options.visual_relay_modes.map((mode) =>
          mode.id === "fidelity"
            ? { ...mode, compatible_models: [] }
            : mode
        ),
      },
    };
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount(defaults);

    expect(
      harness.container.querySelector("#visual-relay-mode")?.textContent,
    ).toContain("Fast");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.visual_relay_mode).toBe("fast");
    harness.unmount();
  });

  it("keeps Identity Edit hidden while normal controls remain available", async () => {
    const references = vi.spyOn(api, "identityReferences");
    const harness = await mount();

    expect(harness.container.querySelector("#settings-identity-heading")).toBeNull();
    expect(harness.container.querySelector("#identity-edit")).toBeNull();
    expect(harness.container.textContent).not.toContain("Identity Edit");
    expect(harness.container.querySelector("#style-add")).not.toBeNull();
    expect(harness.container.querySelector("#sampler")).not.toBeNull();
    expect(references).not.toHaveBeenCalled();
    harness.unmount();
  });

});

describe("Composer LoRA stack", () => {
  it("defaults to Chinese, localizes LoRA metadata, and switches to English fallbacks in-page", async () => {
    window.localStorage.clear();
    const path = "controls/loraholic-hair-length__v1.0.0.safetensors";
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, loras: [] },
      options: {
        ...DEFAULTS.options,
        lora_collections: [{
          schema: 1,
          id: "human-controls",
          label: "Human controls",
          category: "Human controls",
          kind: "control",
          selection: "sliders",
          description: "Human controls collection",
          translations: {
            "zh-CN": {
              label: "人物控制",
              category: "人物控制",
              description: "人物控制集合",
              guidance: "人物控制集合指南。",
            },
          },
          items: [{
            id: "hair-length",
            label: "Hair length",
            path,
            version: "1.0.0",
            description: "Adjust the character's hair length.",
            category: "Face & hair",
            default_strength: 0,
            min_strength: -2.5,
            max_strength: 2.5,
            recommended_min_strength: -1.5,
            recommended_max_strength: 1.5,
            step: 0.1,
            default_visible: true,
            low_label: "Shorter",
            high_label: "Longer",
            guidance:
              "Negative values: Shorter; positive values: Longer; 0: off.",
            translations: {
              "zh-CN": {
                label: "头发长度",
                category: "面部与发型",
                description: "调整角色的头发长度。",
                guidance: "负值：更短；正值：更长；0：关闭。",
                low_label: "更短",
                high_label: "更长",
              },
            },
            sensitive: false,
            compatibility: { base_models: ["krea2"] }, families: ["krea2"],
          }],
        }],
      },
    }, true, null, true);

    expect(document.documentElement.lang).toBe("zh-CN");
    expect(harness.container.querySelector(".button--generate")?.textContent)
      .toContain("生成");
    expect(harness.container.querySelector("#settings-human")).toBeNull();
    expect(harness.container.querySelector("#settings-image")).toBeNull();
    await openMenu(harness, "style-add");
    expect(menuOptions()).toContain("头发长度面部与发型");
    await chooseOption(harness, "头发长度");
    const chineseRow = rows(harness)[0];
    expect(chineseRow?.textContent).toContain("头发长度");
    expect(chineseRow?.textContent).toContain("更短");
    expect(chineseRow?.textContent).toContain("更长");
    const chineseInfo = chineseRow?.querySelector<HTMLElement>(
      '[aria-label="关于头发长度"]',
    );
    await harness.act(() => {
      chineseInfo?.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(document.querySelector(".tooltip")?.textContent).toBe(
      "负值：更短；正值：更长；0：关闭。",
    );

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>('button.language-switch[lang="en"]')
        ?.click();
    });

    expect(document.documentElement.lang).toBe("en-US");
    const englishRow = rows(harness)[0];
    expect(englishRow?.textContent).toContain("Hair length");
    expect(englishRow?.textContent).toContain("Shorter");
    expect(englishRow?.textContent).toContain("Longer");
    const englishInfo = englishRow?.querySelector<HTMLElement>(
      '[aria-label="About Hair length"]',
    );
    await harness.act(() => {
      englishInfo?.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(document.querySelector(".tooltip")?.textContent).toBe(
      "Negative values: Shorter; positive values: Longer; 0: off.",
    );
    harness.unmount();
  });

  it("orders Character, Human, Image, and Style adapters", async () => {
    const character = "characters/girlslike-iu__v1.0.0.safetensors";
    const control = "controls/loraholic-hair-length__v1.0.0.safetensors";
    const imageControl =
      "image-controls/loraholic-brightness__v1.0.0.safetensors";
    const style =
      "styles/krea2-atmospheric-photography__v1.0.0.safetensors";
    const item = (
      id: string,
      label: string,
      path: string,
      defaultStrength: number,
    ) => ({
      id,
      label,
      path,
      version: "1.0.0",
      description: `${label} adapter`,
      default_strength: defaultStrength,
      min_strength: -1,
      max_strength: 1,
      recommended_min_strength: -1,
      recommended_max_strength: 1,
      step: 0.1,
      default_visible: true,
      sensitive: false,
      compatibility: {
        base_models: ["krea2"],
        style_reference: true,
      }, families: ["krea2"],
    });
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, loras: [] },
      options: {
        ...DEFAULTS.options,
        style_reference: {
          available: true,
          min_images: 1,
          max_images: 2,
          max_upload_bytes: 20 * 1024 * 1024,
        },
        lora_collections: [
          {
            schema: 1,
            id: "girlslike",
            label: "Characters",
            kind: "character",
            selection: "single",
            description: "Named characters",
            items: [
              {
                ...item("iu", "IU", character, 1),
                native_label: "아이유",
                trigger_policy: "required_one",
                trigger_words: ["Leejieun"],
                guidance: "Include the character name in the prompt.",
              },
            ],
          },
          {
            schema: 1,
            id: "controls",
            label: "Character controls",
            category: "Human controls",
            kind: "control",
            selection: "sliders",
            description: "Character controls",
            items: [
              {
                ...item("hair-length", "Hair length", control, 0),
                min_strength: -2.5,
                max_strength: 2.5,
                low_label: "Shorter",
                high_label: "Longer",
                guidance:
                  "Negative values: Shorter; positive values: Longer; 0: off.",
              },
            ],
          },
          {
            schema: 1,
            id: "image-controls",
            label: "Image controls",
            category: "Image controls",
            kind: "control",
            selection: "sliders",
            description: "Image-level controls",
            items: [
              {
                ...item("brightness", "Brightness", imageControl, 0),
                min_strength: -5,
                max_strength: 5,
                low_label: "Brighter",
                high_label: "Darker",
                category: "Lighting & color",
              },
            ],
          },
          {
            schema: 1,
            id: "styles",
            label: "Styles",
            kind: "style",
            selection: "multiple",
            description: "Visual styles",
            items: [
              item("atmospheric", "Atmospheric photography", style, 0.5),
              {
                ...item(
                  "unapproved",
                  "Unapproved style",
                  "styles/unapproved__v1.0.0.safetensors",
                  0.5,
                ),
                compatibility: { base_models: ["krea2"] }, families: ["krea2"],
              },
            ],
          },
        ],
      },
    });

    expect(
      [...harness.container.querySelectorAll(".settings-section")]
        .sort(
          (left, right) =>
            Number(getComputedStyle(left).order) -
            Number(getComputedStyle(right).order),
        )
        .map((section) => section.getAttribute("aria-labelledby"))
        .slice(0, 4),
    ).toEqual([
      "settings-generation-heading",
      "settings-style-heading",
      "settings-character-heading",
      "settings-negative-heading",
    ]);
    expect(harness.container.querySelector("#settings-human")).toBeNull();
    expect(harness.container.querySelector("#settings-image")).toBeNull();
    await openMenu(harness, "character");
    expect(menuOptions()).toContain("IULeejieun");
    await chooseOption(harness, "IU");
    const characterWeight = harness.container.querySelector<HTMLInputElement>(
      "#character-weight",
    )!;
    expect(characterWeight.classList.contains("slider")).toBe(true);
    expect(characterWeight.min).toBe("-1");
    expect(characterWeight.max).toBe("1");
    expect(characterWeight.step).toBe("0.1");
    expect(characterWeight.value).toBe("1");
    await harness.act(() => setNativeValue(characterWeight, "0.7"));
    expect(
      harness.container.querySelector('output[for="character-weight"]')?.textContent,
    ).toBe("0.7");

    await openMenu(harness, "style-add");
    await chooseOption(harness, "Hair length");
    await openMenu(harness, "style-add");
    await chooseOption(harness, "Brightness");
    await openMenu(harness, "style-add");
    await chooseOption(harness, "Atmospheric photography");

    const hairSlider = harness.container.querySelector<HTMLInputElement>(
      'input[aria-label="Hair length strength"]',
    );
    expect(hairSlider?.min).toBe("-2.5");
    expect(hairSlider?.max).toBe("2.5");
    expect(hairSlider?.step).toBe("0.1");
    expect(hairSlider?.value).toBe("0");
    const brightnessSlider = harness.container.querySelector<HTMLInputElement>(
      'input[aria-label="Brightness strength"]',
    );
    expect(brightnessSlider?.value).toBe("0");
    await harness.act(() => {
      if (brightnessSlider) setNativeValue(brightnessSlider, "1");
    });
    const hairRow = hairSlider?.closest(".lora-row");
    expect(hairRow?.textContent).toContain("Shorter");
    expect(hairRow?.textContent).toContain("Longer");
    const controlInfo = hairRow?.querySelector<HTMLElement>(
      '[aria-label="About Hair length"]',
    );
    expect(controlInfo).not.toBeNull();
    await harness.act(() => {
      controlInfo?.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(document.querySelector(".tooltip")?.textContent).toBe(
      "Negative values: Shorter; positive values: Longer; 0: off.",
    );
    await harness.act(() => {
      if (hairSlider) setNativeValue(hairSlider, "0.6");
    });
    await promptAndSubmit(harness);

    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([
      { name: character, strength: 0.7, triggers: ["Leejieun"] },
      { name: control, strength: 0.6, triggers: [] },
      { name: imageControl, strength: 1, triggers: [] },
      { name: style, strength: 0.5, triggers: [] },
    ]);
    expect(submit.mock.calls[0]?.[0]?.prompt).toBe("a quiet street");
    expect(harness.container.textContent).not.toContain(
      "girlslike-iu__v1.0.0",
    );
    await harness.act(() => {
      hairRow
        ?.querySelector<HTMLButtonElement>('[aria-label="Remove Hair length"]')
        ?.click();
    });
    await promptAndSubmit(harness);
    expect(submit.mock.calls[1]?.[0]?.params?.loras).toEqual([
      { name: character, strength: 0.7, triggers: ["Leejieun"] },
      { name: imageControl, strength: 1, triggers: [] },
      { name: style, strength: 0.5, triggers: [] },
    ]);
    await openMenu(harness, "style-add");
    await chooseOption(harness, "Unapproved style");
    expect(harness.container.textContent).toContain("Unapproved style");
    await selectMode(harness, "Visual guidance");
    expect(
      harness.container.querySelector(
        "#settings-character-heading",
      )?.textContent,
    ).toContain("IU");
    expect(harness.container.querySelector("#style-stack")).not.toBeNull();
    expect(harness.container.querySelector<HTMLInputElement>("#character-weight")?.value)
      .toBe("0.7");
    await harness.act(() => setNativeValue(characterWeight, "0"));
    expect(harness.container.querySelector("#character")).not.toBeNull();
    expect(harness.container.querySelector<HTMLInputElement>("#character-weight")?.value)
      .toBe("0");
    await harness.act(() => setNativeValue(characterWeight, "0.4"));
    expect(harness.container.textContent).not.toContain("Unapproved style");
    expect(harness.container.textContent).toContain(
      "compatible Style, Human, or Image adapters can remain active",
    );

    await selectMode(harness, "Text to image");
    expect(harness.container.querySelector("#style-stack")).not.toBeNull();
    expect(harness.container.textContent).toContain("Unapproved style");
    harness.unmount();
  });

  it("unifies styles, human controls, and image controls into one grouped stackable picker", async () => {
    const control = (
      id: string,
      label: string,
      category: string,
      sensitive: boolean,
      defaultVisible = false,
    ) => ({
      id,
      label,
      path: `human-controls/loraholic-${id}__v1.0.0.safetensors`,
      version: "1.0.0",
      description: `${label} control`,
      category,
      default_strength: 0,
      min_strength: -2,
      max_strength: 2,
      recommended_min_strength: -1,
      recommended_max_strength: 1,
      step: 0.1,
      default_visible: defaultVisible,
      low_label: "Less",
      high_label: "More",
      guidance:
        "Negative values: Less; positive values: More; 0: off.",
      sensitive,
      compatibility: { base_models: ["krea2"] }, families: ["krea2"],
    });
    const style = (
      id: string,
      label: string,
      sensitive: boolean,
    ) => ({
      id,
      label,
      path: `styles/loraholic-${id}__v1.0.0.safetensors`,
      version: "1.0.0",
      description: `${label} style`,
      category: sensitive ? "Adult concepts" : "Photography",
      default_strength: 1,
      min_strength: 0,
      max_strength: 2,
      step: 0.05,
      guidance: "Use strength 1.0.",
      sensitive,
      compatibility: { base_models: ["krea2"] }, families: ["krea2"],
    });
    const defaults: GenerationDefaults = {
      ...DEFAULTS,
      params: {
        ...DEFAULTS.params,
        loras: [{
          name:
            "image-controls/loraholic-nsfw-helper-slider__v1.0.0.safetensors",
          strength: 1,
          triggers: [],
        }, {
          name:
            "image-controls/loraholic-brightness__v1.0.0.safetensors",
          strength: 0.5,
          triggers: [],
        }],
      },
      options: {
        ...DEFAULTS.options,
        lora_collections: [
          {
            schema: 1,
            id: "human-controls",
            label: "Human controls",
            category: "Human controls",
            kind: "control",
            selection: "sliders",
            description: "Human controls",
            items: [
              control("head-size", "Head size", "Global", false, true),
              control("anatomy", "Anatomy", "Women", true),
              control("penis-size", "Penis size", "Men", true),
            ],
          },
          {
            schema: 1,
            id: "image-controls",
            label: "Image controls",
            category: "Image controls",
            kind: "control",
            selection: "sliders",
            description: "Image controls",
            items: [
              {
                ...control("detail", "Detail", "Detail", false, true),
                path:
                  "image-controls/loraholic-detail__v1.0.0.safetensors",
              },
              {
                ...control("adult-detail", "Adult detail", "Global", true, true),
                path:
                  "image-controls/loraholic-nsfw-helper-slider__v1.0.0.safetensors",
              },
              {
                ...control(
                  "brightness",
                  "Brightness",
                  "Lighting & color",
                  false,
                ),
                path:
                  "image-controls/loraholic-brightness__v1.0.0.safetensors",
              },
              {
                ...control("light", "Light", "Lighting & color", false),
                path:
                  "image-controls/loraholic-light__v1.0.0.safetensors",
              },
            ],
          },
          {
            schema: 1,
            id: "styles",
            label: "Styles",
            kind: "style",
            selection: "multiple",
            description: "Visual styles",
            items: [
              style("photoreal-detail", "Photoreal detail", false),
              style("adult-helper", "Adult helper", true),
            ],
          },
        ],
      },
    };
    const harness = await mount(defaults);

    expect(harness.container.querySelector("#settings-human")).toBeNull();
    expect(harness.container.querySelector("#settings-image")).toBeNull();
    expect(
      harness.container.querySelector<HTMLInputElement>(
        'input[aria-label="Adult detail strength"]',
      )?.value,
    ).toBe("1");
    expect(
      harness.container.querySelector<HTMLInputElement>(
        'input[aria-label="Brightness strength"]',
      )?.value,
    ).toBe("0.5");

    await openMenu(harness, "style-add");
    const opts = menuOptions();
    expect(opts).toContain("Photoreal detailPhotography");
    expect(opts).toContain("Adult helperAdult concepts");
    expect(opts).toContain("Head sizeGlobal");
    expect(opts).toContain("AnatomyWomen");
    expect(opts).toContain("Penis sizeMen");
    expect(opts).toContain("LightLighting & color");
    expect(opts).toContain("DetailDetail");
    await chooseOption(harness, "Photoreal detail");
    const styleInfo = harness.container.querySelector<HTMLElement>(
      '[aria-label="About Photoreal detail"]',
    );
    await harness.act(() => {
      styleInfo?.dispatchEvent(new FocusEvent("focusin", { bubbles: true }));
    });
    expect(document.querySelector(".tooltip")?.textContent).toBe(
      "Use strength 1.0.",
    );
    await openMenu(harness, "style-add");
    await chooseOption(harness, "Head size");
    const headSlider = harness.container.querySelector<HTMLInputElement>(
      'input[aria-label="Head size strength"]',
    );
    expect(headSlider?.min).toBe("-2");
    expect(headSlider?.max).toBe("2");
    expect(headSlider?.value).toBe("0");
    expect(harness.container.querySelector("#sensitive-style-add")).toBeNull();
    harness.unmount();
  });

  it("keeps the selected required concept in its LoRA trigger bucket", async () => {
    const path = "styles/krea2-voyespy__v1.0.0.safetensors";
    const downblouse =
      "downblouse, long hair, cleavage, breasts, ultra high angle, distracted";
    const windowspy =
      "windowspy, spy shot, a woman undressing, window frame, at night/day";
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, loras: [] },
      options: {
        ...DEFAULTS.options,
        lora_collections: [
          {
            schema: 1,
            id: "styles",
            label: "Styles",
            category: "Styles",
            kind: "style",
            selection: "multiple",
            description: "Visual styles",
            items: [
              {
                id: "voyespy",
                label: "Voyespy",
                path,
                version: "1.0.0",
                description: "Concept adapter",
                category: "Adult concepts",
                translations: {
                  "zh-CN": {
                    label: "窥视风格",
                    category: "成人概念",
                    description: "概念适配器",
                  },
                },
                default_strength: 1,
                min_strength: 0,
                max_strength: 1.5,
                step: 0.05,
                sensitive: true,
                compatibility: { base_models: ["krea2"] }, families: ["krea2"],
                trigger_policy: "required_one",
                trigger_words: [downblouse, windowspy],
              },
            ],
          },
        ],
      },
    }, true, "zh-CN");

    await openMenu(harness, "style-add");
    await chooseOption(harness, "窥视风格");
    const triggerTags = harness.container.querySelector(
      ".prompt-trigger-buckets",
    );
    expect(triggerTags?.querySelector(".prompt-trigger-buckets__intro"))
      .toBeNull();
    expect(triggerTags?.querySelector(".prompt-trigger-bucket__label"))
      .toBeNull();
    expect(triggerTags?.parentElement?.classList.contains("field__label-row"))
      .toBe(true);
    expect(
      triggerTags?.parentElement?.querySelector('label[for="prompt"]')
        ?.textContent,
    ).toBe("提示词");
    expect(triggerTags?.textContent).toContain("downblouse");
    expect(triggerTags?.textContent).not.toContain("窥视风格");
    await openMenu(harness, "prompt-trigger-voyespy");
    await chooseOption(harness, "windowspy");
    expect(triggerTags?.textContent).toContain("windowspy");
    expect(triggerTags?.textContent).not.toContain("downblouse");
    await harness.act(() => {
      triggerTags
        ?.querySelector<HTMLButtonElement>(".prompt-trigger-remove")
        ?.click();
    });
    expect(triggerTags?.textContent).toContain("添加触发词");
    expect(triggerTags?.textContent).not.toContain("windowspy");
    await harness.act(() => {
      triggerTags
        ?.querySelector<HTMLButtonElement>(".prompt-trigger-restore")
        ?.click();
    });
    expect(triggerTags?.textContent).toContain("downblouse");
    await openMenu(harness, "prompt-trigger-voyespy");
    await chooseOption(harness, "windowspy");
    await promptAndSubmit(harness);

    expect(submit.mock.calls[0]?.[0]?.prompt).toBe("a quiet street");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("a quiet street");
    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([
      { name: path, strength: 1, triggers: [windowspy] },
    ]);
    harness.unmount();
  });

  it("removes and restores a required trigger without changing the LoRA or prompt", async () => {
    const path = "characters/girlslike-iu__v1.0.0.safetensors";
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: {
        ...DEFAULTS.params,
        loras: [{ name: path, strength: 1, triggers: ["Leejieun"] }],
      },
      options: {
        ...DEFAULTS.options,
        lora_collections: [
          {
            schema: 1,
            id: "girlslike",
            label: "Characters",
            kind: "character",
            selection: "single",
            description: "Named characters",
            items: [
              {
                id: "iu",
                label: "IU",
                path,
                version: "1.0.0",
                description: "IU adapter",
                default_strength: 1,
                min_strength: 0,
                max_strength: 1.5,
                step: 0.05,
                sensitive: false,
                compatibility: { base_models: ["krea2"] }, families: ["krea2"],
                trigger_policy: "required_one",
                trigger_words: ["Leejieun"],
              },
            ],
          },
        ],
      },
    });
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "textarea#prompt",
    );
    await harness.act(async () => {
      if (prompt) {
        setNativeValue(prompt, "fooLeejieunbar, leejieun, a quiet street");
      }
      harness.container
        .querySelector<HTMLButtonElement>(
          '[aria-label="Remove trigger Leejieun"]',
        )
        ?.click();
      await Promise.resolve();
      harness.container
        .querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
      await Promise.resolve();
    });

    expect(submit.mock.calls[0]?.[0]?.prompt).toBe(
      "fooLeejieunbar, leejieun, a quiet street",
    );
    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([
      {
        name: path,
        strength: 1,
        triggers: [],
        trigger_disabled: true,
      },
    ]);
    expect(
      harness.container.querySelector(".prompt-trigger-tag"),
    ).toBeNull();
    const restore = harness.container.querySelector<HTMLButtonElement>(
      '[aria-label="Add trigger for IU"]',
    );
    expect(restore?.textContent).toBe("Add trigger");
    await harness.act(() => restore?.click());
    expect(
      harness.container.querySelector(".prompt-trigger-tag")?.textContent,
    ).toBe("Leejieun");
    harness.unmount();
  });

  it("toggles optional triggers inside the owning LoRA bucket", async () => {
    const path = "styles/grain-concept.safetensors";
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, loras: [] },
      options: {
        ...DEFAULTS.options,
        lora_collections: [{
          schema: 1,
          id: "styles",
          label: "Styles",
          kind: "style",
          selection: "multiple",
          description: "Visual styles",
          items: [{
            id: "grain",
            label: "Grain texture",
            path,
            version: "1.0.0",
            description: "Optional grain concept",
            default_strength: 1,
            min_strength: 0,
            max_strength: 1.5,
            step: 0.05,
            sensitive: false,
            compatibility: { base_models: ["krea2"] }, families: ["krea2"],
            trigger_policy: "optional",
            trigger_words: ["filmgrain"],
          }],
        }],
      },
    });

    await openMenu(harness, "style-add");
    await chooseOption(harness, "Grain texture");
    const trigger = harness.container.querySelector<HTMLButtonElement>(
      '[aria-label="Enable filmgrain"]',
    );
    expect(trigger?.getAttribute("aria-pressed")).toBe("false");
    await harness.act(() => trigger?.click());
    expect(trigger?.getAttribute("aria-pressed")).toBe("true");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]).toMatchObject({
      prompt: "a quiet street",
      params: {
        loras: [{ name: path, strength: 1, triggers: ["filmgrain"] }],
      },
    });

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>('[aria-label="Remove Grain texture"]')
        ?.click();
    });
    expect(harness.container.querySelector(".prompt-trigger-buckets")).toBeNull();
    harness.unmount();
  });

  it.each([-MAX_LORA_STRENGTH, -0.75, 0, MAX_LORA_STRENGTH])(
    "displays and submits a restored strength of %s without slider clamping",
    async (strength) => {
      const submit = vi.spyOn(api, "submitJob")
        .mockResolvedValue({ job: {} } as never);
      const loras = [{ name: "grain.safetensors", strength, triggers: [] }];
      const harness = await mount({
        ...DEFAULTS,
        params: { ...DEFAULTS.params, loras },
      });
      const slider = rows(harness)[0]?.querySelector<HTMLInputElement>(
        'input[type="range"]',
      );

      expect(slider?.min).toBe(String(-MAX_LORA_STRENGTH));
      expect(slider?.max).toBe(String(MAX_LORA_STRENGTH));
      expect(slider?.value).toBe(String(strength));
      expect(rows(harness)[0]?.querySelector(".lora-row__strength")?.textContent)
        .toBe(strength.toFixed(2));
      await promptAndSubmit(harness);
      expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual(loras);
      harness.unmount();
    },
  );

  it("moves a positive adapter strength through zero into negative values", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    const slider = rows(harness)[0]?.querySelector<HTMLInputElement>(
      'input[type="range"]',
    );
    expect(slider).not.toBeNull();
    for (const strength of [0, -0.65]) {
      await harness.act(() => {
        if (slider) setNativeValue(slider, String(strength));
      });
      expect(rows(harness)[0]?.querySelector(".lora-row__strength")?.textContent)
        .toBe(strength.toFixed(2));
    }
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([
      { name: "grain.safetensors", strength: -0.65, triggers: [] },
    ]);
    harness.unmount();
  });

  it("opens on the stack the service is configured with", async () => {
    const harness = await mount();

    expect(rows(harness)).toHaveLength(1);
    expect(rows(harness)[0]?.textContent).toContain("grain");
    expect(rows(harness)[0]?.textContent).toContain("0.50");
    harness.unmount();
  });

  it("blends several adapters with independent strengths", async () => {
    const harness = await mount();

    await openMenu(harness, "style-add");
    await chooseOption(harness, "skin");

    expect(rows(harness)).toHaveLength(2);

    const slider = rows(harness)[1]?.querySelector<HTMLInputElement>(
      'input[type="range"]',
    );
    expect(slider).not.toBeNull();
    await harness.act(async () => {
      if (slider) setNativeValue(slider, "1.2");
    });

    expect(rows(harness)[1]?.textContent).toContain("1.20");
    expect(rows(harness)[0]?.textContent).toContain("0.50");
    harness.unmount();
  });

  it("uses guidance as the picker placeholder, not an empty adapter", async () => {
    const harness = await mount();
    const picker =
      harness.container.querySelector<HTMLButtonElement>("#style-add");

    expect(picker?.textContent).toContain("Add a style");
    await openMenu(harness, "style-add");

    expect(menuOptions()).not.toContain("Add a style…");
    expect(menuOptions()).toEqual(["skin"]);
    expect(rows(harness)).toHaveLength(1);
    harness.unmount();
  });

  it("adds the first real adapter with the keyboard, never an empty row", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    await openMenu(harness, "style-add");
    await harness.act(() => {
      harness.container.querySelector("#style-add")?.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
      );
    });
    expect(rows(harness)).toHaveLength(2);
    expect(harness.container.querySelector("#style-add")).toBeNull();
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([
      { name: "grain.safetensors", strength: 0.5, triggers: [] },
      { name: "skin.safetensors", strength: 0.5, triggers: [] },
    ]);
    harness.unmount();
  });

  it("submits the stack it is showing", async () => {
    const submit = vi
      .spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    await promptAndSubmit(harness);

    expect(submit).toHaveBeenCalledTimes(1);
    const payload = submit.mock.calls[0]?.[0];
    expect(payload?.params?.loras).toEqual([
      { name: "grain.safetensors", strength: 0.5, triggers: [] },
    ]);
    // The compact composer preserves the active recipe's fixed seed.
    expect(payload?.params?.seed).toBe(12_345n);
    expect(payload?.params?.steps).toBe(8);
    harness.unmount();
  });

  it("removes an adapter and submits the emptied stack", async () => {
    const submit = vi
      .spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(
          '[aria-label="Remove grain"]',
        )
        ?.click();
    });

    expect(rows(harness)).toHaveLength(0);

    await promptAndSubmit(harness);

    expect(submit.mock.calls[0]?.[0]?.params?.loras).toEqual([]);
    harness.unmount();
  });
});

describe("Composer multiline prompt queue", () => {
  it("keeps multiline text as one prompt while the mode is disabled", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: { id: "single" } } as never);
    const harness = await mount();
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "textarea#prompt",
    )!;

    await harness.act(() => {
      setNativeValue(prompt, "first scene\nsecond scene");
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
      await Promise.resolve();
    });

    expect(submit).toHaveBeenCalledTimes(1);
    expect(submit.mock.calls[0]?.[0].prompt).toBe(
      "first scene\nsecond scene",
    );
    harness.unmount();
  });

  it("queues each non-empty trimmed line with the same settings", async () => {
    const submitBatch = vi.spyOn(api, "submitJobsBatch")
      .mockImplementation(async (request) => {
        const items = "items" in request ? request.items : [request.job];
        return {
          jobs: items.map((_, index) => ({ id: `job-${index + 1}` })) as never,
          errors: [],
        };
      });
    const harness = await mount();
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "textarea#prompt",
    )!;
    const toggle = harness.container.querySelector<HTMLInputElement>(
      "#prompt-queue-each-line",
    )!;

    await harness.act(() => {
      setNativeValue(
        prompt,
        "  first scene  \n\nsecond scene\r\n  third scene",
      );
      toggle.click();
    });
    expect(harness.container.textContent).toContain("3 prompts ready");
    expect(
      harness.container.querySelector("#prompt-queue-each-line-hint")
        ?.textContent,
    ).toContain(`up to ${formatBytes(COMPOSER_LIMITS.max_multiline_prompt_bytes)} total`);

    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(submitBatch).toHaveBeenCalledTimes(1);
    const batchArg = submitBatch.mock.calls[0]?.[0];
    expect(batchArg && "items" in batchArg).toBe(true);
    const items = batchArg && "items" in batchArg ? batchArg.items : [];
    expect(items.map((payload) => payload.prompt)).toEqual([
      "first scene",
      "second scene",
      "third scene",
    ]);
    const settings = items.map((payload) => payload.params);
    expect(settings[1]).toEqual(settings[0]);
    expect(settings[2]).toEqual(settings[0]);
    harness.unmount();
  });

  it("reports partial queue failures after attempting every line", async () => {
    const submitBatch = vi.spyOn(api, "submitJobsBatch")
      .mockResolvedValueOnce({
        jobs: [{ id: "first" }, { id: "third" }] as never,
        errors: [
          { index: 1, code: "invalid_job", message: "queue unavailable" },
        ],
      });
    const harness = await mount();
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "textarea#prompt",
    )!;

    await harness.act(() => {
      setNativeValue(prompt, "first\n\nsecond\nthird");
      harness.container
        .querySelector<HTMLInputElement>("#prompt-queue-each-line")
        ?.click();
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(submitBatch).toHaveBeenCalledTimes(1);
    expect(
      harness.container.querySelector(".composer__error-summary")?.textContent,
    ).toContain("Queued 2 of 3 prompts");
    expect(harness.container.textContent).toContain("Failed line 3");
    expect(harness.container.textContent).toContain("queue unavailable");
    harness.unmount();
  });

  it("labels the style stack as a composite control", async () => {
    const harness = await mount();
    const stack = harness.container.querySelector<HTMLElement>("#style-stack")!;
    const label = harness.container.querySelector<HTMLElement>(
      "#style-stack-label",
    )!;

    expect(stack.getAttribute("role")).toBe("group");
    expect(stack.getAttribute("aria-labelledby")).toBe(label.id);
    expect(label.textContent).toBe("Style stack");
    expect(stack.getAttribute("aria-describedby")).toBe("style-stack-hint");
    harness.unmount();
  });

  it("does not force focus into the prompt when Studio opens", async () => {
    const harness = await mount(DEFAULTS, false);
    expect(document.activeElement).not.toBe(
      harness.container.querySelector("#prompt"),
    );
    harness.unmount();
  });

  it("validates every line before queueing any prompt", async () => {
    const submit = vi.spyOn(api, "submitJob");
    const harness = await mount();
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "textarea#prompt",
    )!;

    await harness.act(() => {
      setNativeValue(
        prompt,
        `valid first prompt\n${"x".repeat(MAX_PROMPT_LENGTH + 1)}`,
      );
      harness.container
        .querySelector<HTMLInputElement>("#prompt-queue-each-line")
        ?.click();
    });
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
      await Promise.resolve();
    });

    expect(submit).not.toHaveBeenCalled();
    expect(harness.container.querySelector(".composer__error-summary")?.textContent)
      .toContain(`Prompt must be at most ${MAX_PROMPT_LENGTH.toLocaleString("en-US")} characters.`);
    expect(harness.container.querySelector("#prompt-error")?.textContent)
      .toContain("Line 2");
    harness.unmount();
  });
});

describe("Configuration sections", () => {
  it("separates image enhancements and saving", async () => {
    const harness = await mount();
    for (const [control, section] of [
      ["final-cleanup", "finishing"],
      ["restoration-mode", "finishing"],
      ["tonal-balance", "finishing"],
      ["dlss5-enabled", "finishing"],
      ["output-format", "delivery"],
    ]) {
      expect(harness.container.querySelector(`#settings-${section} #${control}`))
        .not.toBeNull();
    }
    harness.unmount();
  });

  it("names restoration modes and DLSS positions as the service publishes them", async () => {
    const limits = {
      ...COMPOSER_LIMITS,
      restoration_mode_labels: { ...COMPOSER_LIMITS.restoration_mode_labels, off: "Published off" },
      enhancement: {
        ...COMPOSER_LIMITS.enhancement,
        dlss5: {
          ...COMPOSER_LIMITS.enhancement.dlss5,
          position_labels: { final: "Published final", "before-upscale": "Published early" },
        },
      },
    };
    const harness = await mount({ ...DEFAULTS, options: { ...DEFAULTS.options, limits } });
    expect(harness.container.querySelector("#restoration-mode")?.textContent).toContain("Published off");
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#dlss5-enabled")?.click());
    expect(harness.container.querySelector("#dlss5-position")?.textContent).toContain("Published final");
    harness.unmount();
  });

  it("reveals advanced DLSS errors instead of hiding invalid controls", async () => {
    const submit = vi.spyOn(api, "submitJob");
    const harness = await mount(DEFAULTS, false, "en-US", false, {
      draft: {
        recipeId: "",
        values: { dlss5Enabled: true, dlss5Tone: "3" },
      },
    });
    expect(harness.container.querySelector<HTMLElement>("#settings-finishing-content")?.hidden).toBe(true);
    await promptAndSubmit(harness);
    expect(submit).not.toHaveBeenCalled();
    expect(harness.container.querySelector<HTMLElement>("#settings-finishing-content")?.hidden).toBe(false);
    expect(harness.container.querySelector<HTMLElement>("#dlss5-advanced")?.hidden).toBe(false);
    expect(harness.container.querySelector("#dlss5-tone")?.getAttribute("aria-invalid")).toBe("true");
    harness.unmount();
  });

  it("exposes and submits DLSS placement and every conditioning control", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    const toggle = harness.container.querySelector<HTMLInputElement>("#dlss5-enabled");
    expect(toggle?.checked).toBe(false);
    expect(harness.container.querySelector("#dlss5-intensity")).toBeNull();
    await harness.act(() => toggle?.click());
    expect(harness.container.querySelector("#dlss5-position")?.textContent).toContain("Final step");
    expect(harness.container.querySelector("#dlss5-position")?.getAttribute("aria-describedby")).toContain("dlss5-position-hint");
    await openMenu(harness, "dlss5-position");
    await chooseOption(harness, "Before upscaling");
    const intensity = harness.container.querySelector<HTMLInputElement>("#dlss5-intensity");
    expect(intensity).not.toBeNull();
    expect(intensity?.value).toBe("0.5");
    expect(harness.container.querySelector<HTMLElement>("#dlss5-advanced")?.hidden).toBe(true);
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#dlss5-advanced-toggle")?.click());
    expect(harness.container.querySelector<HTMLElement>("#dlss5-advanced")?.hidden).toBe(false);
    expect(harness.container.querySelector<HTMLInputElement>("#dlss5-tone")?.value).toBe("1.5");
    expect(harness.container.querySelector<HTMLInputElement>("#dlss5-seed")?.value).toBe("0");
    // The hints quote the published bright natural preset and bounds.
    const tone = COMPOSER_LIMITS.enhancement.dlss5.tone;
    expect(harness.container.querySelector("#dlss5-tone-hint")?.textContent).toBe(
      `Tone conditioning from ${tone.min} to ${tone.max}. Bright natural uses ${DLSS5_BRIGHT_NATURAL.tone}; this is not an exposure adjustment.`,
    );
    expect(harness.container.querySelector("#dlss5-intensity-hint")?.textContent).toContain(
      `${DLSS5_BRIGHT_NATURAL.intensity} is the bright-natural default.`,
    );
    expect(harness.container.querySelector("#dlss5-style")?.textContent).toBe(
      `Style ${DLSS5_BRIGHT_NATURAL.style} (recommended)`,
    );
    await openMenu(harness, "dlss5-style");
    await chooseOption(harness, "Style 2");
    await harness.act(() => {
      for (const [id, value] of [
        ["dlss5-intensity", "0.7"], ["dlss5-tone", "0.8"],
        ["dlss5-structure", "1.3"], ["dlss5-skin", "0.2"],
        ["dlss5-seed", "42"],
      ]) {
        const input = harness.container.querySelector<HTMLInputElement>(`#${id}`);
        expect(input?.getAttribute("aria-describedby")).toContain(`${id}-hint`);
        setNativeValue(input!, value);
      }
      harness.container.querySelector<HTMLInputElement>("#dlss5-auto-mask")?.click();
    });
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.enhancement).toMatchObject({
      preset: "seedvr2-blend",
      seedvr2: { enabled: true },
      blend: { enabled: true },
      dlss5: {
        position: "before-upscale",
        enabled: true, intensity: 0.7, style: 2, tone: 0.8,
        structure: 1.3, skin: 0.2, auto_mask: false, seed: 42,
      },
    });
    harness.unmount();
  });

  it("localizes the compact DLSS placement selector", async () => {
    const defaults = structuredClone(DEFAULTS);
    defaults.enhancement!.dlss5 = {
      ...DEFAULT_ENHANCEMENT.dlss5, enabled: true, position: "before-upscale",
    };
    const harness = await mount(defaults, true, "zh-CN");
    expect(harness.container.querySelector("#dlss5-position")?.textContent).toContain("放大前");
    expect(harness.container.querySelector('label[for="dlss5-position"]')?.textContent).toContain("处理顺序");
    await openMenu(harness, "dlss5-position");
    await chooseOption(harness, "最后处理");
    expect(harness.container.querySelector("#dlss5-position")?.textContent).toContain("最后处理");
    harness.unmount();
  });

  it("snapshots DLSS drafts and restores them", async () => {
    const onDraftChange = vi.fn();
    const harness = await mount(DEFAULTS, true, "en-US", false, { onDraftChange });
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#dlss5-enabled")?.click());
    await openMenu(harness, "dlss5-position");
    await chooseOption(harness, "Before upscaling");
    const saved: GenerationDraft = onDraftChange.mock.calls.at(-1)![0];
    expect(saved.values).toMatchObject({
      dlss5Enabled: true, dlss5Intensity: "0.5", dlss5Style: "0",
      dlss5Tone: "1.5", dlss5Structure: "1", dlss5Skin: "-1",
      dlss5AutoMask: true, dlss5Seed: "0",
      dlss5Position: "before-upscale",
    });
    harness.unmount();
    const restored = await mount(DEFAULTS, true, "en-US", false, { draft: saved });
    expect(restored.container.querySelector<HTMLInputElement>("#dlss5-seed")?.value).toBe("0");
    expect(restored.container.querySelector<HTMLInputElement>("#dlss5-tone")?.value).toBe("1.5");
    expect(restored.container.querySelector("#dlss5-position")?.textContent).toContain("Before upscaling");
    restored.unmount();
  });

  it("selects model upscaling without enabling DLSS or losing independently selected settings", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const defaults = structuredClone(DEFAULTS);
    defaults.options.enhancement!.presets.push({
      id: "model-upscale",
      label: "Model upscale",
      description: "Upscale with a dedicated model, without diffusion redraw",
      revision: 1,
      settings: {
        ...ENHANCEMENT,
        preset: "model-upscale",
        seedvr2: { ...ENHANCEMENT.seedvr2, enabled: false },
        blend: { ...ENHANCEMENT.blend, enabled: false },
        model_upscale: {
          enabled: true, model: "4xNomosWebPhoto_RealPLKSR.pth", resolution: 4096,
        },
        dlss5: { ...DEFAULT_ENHANCEMENT.dlss5 },
      },
    });
    const harness = await mount(defaults);
    await openMenu(harness, "pipeline-preset");
    expect(menuOptions().some((label) => label.includes("DLSS"))).toBe(false);
    await chooseOption(harness, "Model upscale");
    expect(harness.container.querySelector<HTMLInputElement>("#dlss5-enabled")?.checked).toBe(false);
    expect(harness.container.querySelector("#model-upscale-model")).not.toBeNull();
    await openMenu(harness, "model-upscale-model");
    expect(menuOptions()).toEqual(expect.arrayContaining([
      expect.stringContaining("SwinIR classical x4"),
      expect.stringContaining("NomosWebPhoto"),
    ]));
    await chooseOption(harness, "SwinIR classical x4 · Fidelity");
    expect(harness.container.querySelector("#model-upscale-model")?.textContent)
      .toContain("SwinIR classical x4");
    expect(harness.container.querySelector("#pipeline-blend-controls")).toBeNull();
    const target = harness.container.querySelector<HTMLInputElement>("#model-upscale-resolution");
    await harness.act(() => setNativeValue(target!, "3072"));
    expect(harness.container.querySelector("#settings-upscale-heading")?.textContent).toContain("3072 × 3072");
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("Model upscale");
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#dlss5-enabled")?.click());
    await harness.act(() => setNativeValue(harness.container.querySelector<HTMLInputElement>("#dlss5-intensity")!, "0.7"));
    await openMenu(harness, "dlss5-position");
    await chooseOption(harness, "Before upscaling");
    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "Maximum detail");
    expect(harness.container.querySelector<HTMLInputElement>("#dlss5-enabled")?.checked).toBe(true);
    expect(harness.container.querySelector<HTMLInputElement>("#dlss5-intensity")?.value).toBe("0.7");
    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "Model upscale");
    expect(harness.container.querySelector<HTMLInputElement>("#dlss5-intensity")?.value).toBe("0.7");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.enhancement).toMatchObject({
      seedvr2: { enabled: false },
      blend: { enabled: false },
      tiled_redraw: { enabled: false },
      model_upscale: { enabled: true, resolution: 4096 },
      dlss5: { enabled: true, position: "before-upscale", intensity: 0.7 },
    });
    harness.unmount();
  });

  it("applies and submits a versioned enhancement preset", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount(KREA_DEFAULTS);

    expect(harness.container.querySelector("#color-match-enabled")).toBeNull();
    await selectMode(harness, "Visual guidance");
    expect(harness.container.querySelector(".guidance-canvas")).not.toBeNull();
    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "Maximum detail");
    expect(harness.container.querySelector(".guidance-canvas")).toBeNull();
    expect(harness.container.querySelector("#tiled-redraw-enabled")).toBeNull();
    expect(
      harness.container.querySelector<HTMLInputElement>(
        "#color-match-enabled",
      )?.checked,
    ).toBe(true);
    expect(harness.container.querySelector("#seedvr2-enabled")).toBeNull();
    expect(harness.container.querySelector("#settings-blend")).toBeNull();

    await promptAndSubmit(harness);

    expect(submit.mock.calls[0]?.[0]?.enhancement).toMatchObject({
      preset: "tiled-redraw-seedvr2-blend",
      revision: 2,
      tiled_redraw: { enabled: true, upscale_by: 2 },
      color_match: { enabled: true },
      seedvr2: {
        enabled: true,
        resolution: 4096,
        max_resolution: 4096,
      },
      blend: {
        enabled: true,
        refiner_model: null,
        factor: 0.4,
      },
    });
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      width: 1248,
      height: 1248,
      visual_relay_mode: "off",
    });
    expect(harness.container.querySelector("#settings-upscale-heading")?.textContent).toContain("4096 × 4096");
    expect(harness.container.querySelector("#pipeline-blend-controls output")?.textContent).toBe("40%");
    expect(harness.container.querySelector(".pipeline-summary")).toBeNull();
    expect(harness.container.querySelector("#pipeline-blend-summary")).toBeNull();
    harness.unmount();
  });

  it("exposes blend controls and keeps dependent stages consistent", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    expect(harness.container.querySelector(".program-panel")).toBeNull();
    const factor = harness.container.querySelector<HTMLInputElement>("#blend-factor");
    expect(factor?.value).toBe("0.4");
    await harness.act(() => { if (factor) setNativeValue(factor, "0.65"); });
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("SeedVR2 + Blend");
    await harness.act(() => { if (factor) setNativeValue(factor, "0.4"); });
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("SeedVR2 + Blend");
    await harness.act(() => { if (factor) setNativeValue(factor, "0.65"); });
    expect(harness.container.querySelector("#blend-mode")).toBeNull();
    await openMenu(harness, "blend-preset");
    expect(menuOptions().some((item) => item.includes("Fast natural skin"))).toBe(true);
    expect(menuOptions().some((item) => item.includes("Portrait filmic skin"))).toBe(true);
    await chooseOption(harness, "Portrait filmic skin");
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#blend-models-toggle")?.click());
    await openMenu(harness, "blend-refiner-model");
    expect(menuOptions()).toContain("1xSkinContrast-SuperUltraCompact.pth");
    expect(menuOptions().some((option) => option.includes("4xNomosWebPhoto"))).toBe(false);
    await chooseOption(harness, "1xSkinContrast-SuperUltraCompact.pth");
    expect(harness.container.querySelector("#blend-preset")?.textContent).toContain("Custom");
    await openMenu(harness, "blend-refiner-model");
    await chooseOption(harness, "None");
    expect(harness.container.querySelector("#blend-preset")?.textContent).toContain("Portrait filmic skin");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.enhancement).toMatchObject({
      preset: "seedvr2-blend",
      revision: 1,
      blend: {
        enabled: true,
        upscale_model: "4xFaceUpDAT.pth",
        refiner_model: null,
        factor: 0.65,
        mode: DEFAULT_ENHANCEMENT.blend.mode,
      },
    });
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#pipeline-seedvr2")?.click());
    expect(harness.container.querySelector<HTMLInputElement>("#pipeline-blend")?.checked).toBe(false);
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#pipeline-blend")?.click());
    expect(harness.container.querySelector<HTMLInputElement>("#pipeline-seedvr2")?.checked).toBe(true);
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#pipeline-model-upscale")?.click());
    expect(harness.container.querySelector<HTMLInputElement>("#pipeline-seedvr2")?.checked).toBe(false);
    expect(harness.container.querySelector<HTMLInputElement>("#pipeline-blend")?.checked).toBe(false);
    harness.unmount();
  });

  it("keeps a 25% service default under its named type and loads 40% on selection", async () => {
    const defaults = structuredClone(DEFAULTS);
    defaults.enhancement = {
      ...ENHANCEMENT, preset: "custom", revision: undefined,
      blend: { ...ENHANCEMENT.blend, factor: 0.25 },
    };
    const harness = await mount(defaults);
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("SeedVR2 + Blend");
    expect(harness.container.querySelector<HTMLInputElement>("#blend-factor")?.value).toBe("0.25");
    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "SeedVR2 + Blend");
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("SeedVR2 + Blend");
    expect(harness.container.querySelector<HTMLInputElement>("#blend-factor")?.value).toBe("0.4");
    harness.unmount();
  });

  it("keeps expanded stage controls across section toggles and remounts", async () => {
    const harness = await mount();
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#seedvr2-settings-toggle")?.click());
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#settings-upscale-heading button")?.click());
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#settings-upscale-heading button")?.click());
    expect(harness.container.querySelector("#seedvr2-settings-toggle")?.getAttribute("aria-expanded")).toBe("true");
    harness.unmount();
    const next = await mount();
    expect(next.container.querySelector("#seedvr2-settings-toggle")?.getAttribute("aria-expanded")).toBe("true");
    next.unmount();
  });

  it("keeps DLSS advanced settings expanded when finishing is reopened", async () => {
    const harness = await mount();
    if (harness.container.querySelector("#settings-finishing-heading button")?.getAttribute("aria-expanded") === "false") {
      await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#settings-finishing-heading button")?.click());
    }
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#dlss5-enabled")?.click());
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#dlss5-advanced-toggle")?.click());
    expect(harness.container.querySelector("#settings-finishing-heading button")?.getAttribute("aria-expanded")).toBe("true");
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#settings-finishing-heading button")?.click());
    expect(harness.container.querySelector("#settings-finishing-heading button")?.getAttribute("aria-expanded")).toBe("false");
    expect(harness.container.querySelector("#dlss5-advanced-toggle")).toBeNull();
    await harness.act(() => harness.container.querySelector<HTMLButtonElement>("#settings-finishing-heading button")?.click());
    expect(harness.container.querySelector("#dlss5-advanced-toggle")?.getAttribute("aria-expanded")).toBe("true");
    harness.unmount();
  });

  it("shows ColorMatch only for tiled-redraw flows and keeps that processing type when disabled", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    expect(harness.container.querySelector("#color-match-enabled")).toBeNull();
    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "Tiled redraw");

    const colorMatch = harness.container.querySelector<HTMLInputElement>(
      "#color-match-enabled",
    );
    expect(colorMatch?.checked).toBe(true);
    await harness.act(async () => colorMatch?.click());
    expect(
      harness.container.querySelector("#pipeline-preset")?.textContent,
    ).toContain("Tiled redraw");

    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.enhancement).toMatchObject({
      preset: "tiled-redraw",
      revision: 2,
      tiled_redraw: { enabled: true },
      color_match: { enabled: false },
    });

    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "SeedVR2 + Blend");
    expect(harness.container.querySelector("#color-match-enabled")).toBeNull();
    harness.unmount();
  });

  it("uses Custom only when manually combined primary stages have no named type", async () => {
    const harness = await mount();
    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "Maximum detail");
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("Maximum detail");
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#pipeline-blend")?.click());
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("Custom");
    await harness.act(() => harness.container.querySelector<HTMLInputElement>("#pipeline-blend")?.click());
    expect(harness.container.querySelector("#pipeline-preset")?.textContent).toContain("Maximum detail");
    harness.unmount();
  });

  it("uses the same 1.5 MP tiled-redraw front half without SeedVR2", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount(KREA_DEFAULTS);

    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "Tiled redraw");
    await promptAndSubmit(harness);

    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      width: 1248,
      height: 1248,
    });
    expect(submit.mock.calls[0]?.[0]?.enhancement).toMatchObject({
      preset: "tiled-redraw",
      revision: 2,
      tiled_redraw: { enabled: true, upscale_by: 2 },
      color_match: { enabled: true },
      seedvr2: { enabled: false },
      blend: { enabled: false },
    });
    expect(harness.container.querySelector("#settings-upscale-heading")?.textContent).toContain("2496 × 2496");
    expect(
      harness.container.querySelector("#pipeline-blend-controls"),
    ).toBeNull();
    harness.unmount();
  });

  it("shows the cropped 4096-class final size for a portrait framing", async () => {
    const harness = await mount(KREA_DEFAULTS);

    await openMenu(harness, "pipeline-preset");
    await chooseOption(harness, "Maximum detail");
    await openMenu(harness, "size-preset");
    await chooseOption(harness, "9:16");

    expect(harness.container.querySelector("#settings-upscale-heading")?.textContent).toContain("2272 × 4096");
    harness.unmount();
  });

  it("starts with generation essentials and framing while advanced controls stay collapsed", async () => {
    const harness = await mount(KREA_DEFAULTS, false);
    expect(harness.container.querySelector("#size-preset")).not.toBeNull();
    expect(harness.container.querySelector("#model")).not.toBeNull();
    expect(harness.container.querySelector("#steps")).not.toBeNull();
    expect(harness.container.querySelector("#negative-prompt")).toBeNull();
    expect(harness.container.querySelector("#generation-advanced")?.hasAttribute("hidden")).toBe(true);
    expect(harness.container.querySelector("#settings-negative-content")?.hasAttribute("hidden")).toBe(true);
    expect(harness.container.querySelector("#settings-generation-heading")?.textContent)
      .toContain("8 steps");
    expect(harness.container.querySelector("#settings-generation-heading")?.textContent)
      .toContain("CFG 1");
    expect(harness.container.querySelector("#settings-steps")).toBeNull();
    expect(harness.container.querySelector("#settings-model")).toBeNull();
    expect(harness.container.querySelector("#settings-sampling")).toBeNull();
    expect(harness.container.querySelector("#settings-intent")).toBeNull();
    expect(harness.container.querySelector(".composer__core-bar #model")).not.toBeNull();
    expect(harness.container.querySelector(".composer__core-bar #size-preset")).not.toBeNull();
    for (const id of ["model-workflow", "steps"]) {
      expect(harness.container.querySelector(`#settings-generation #${id}`)).not.toBeNull();
    }
    for (const id of ["sampler", "scheduler", "cfg", "decode-vae"]) {
      expect(harness.container.querySelector(`#generation-advanced #${id}`)).not.toBeNull();
    }
    expect(harness.container.querySelector("#settings-upscale-heading")?.textContent)
      .toContain("1:1 · SeedVR2 + Blend · 4096 × 4096");
    harness.unmount();
  });

  it("selects a decode-only VAE and submits it with the job", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    await openMenu(harness, "decode-vae");
    await chooseOption(harness, "Wan2.1_VAE");
    await promptAndSubmit(harness);

    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      model: "krea2-flux.safetensors",
      decode_vae: "Wan2.1_VAE.pth",
    });
    harness.unmount();
  });

  it("keeps advanced edits while collapsing the disclosure and switching fixed workflows", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const harness = await mount(KREA_DEFAULTS, false);
    const advanced = harness.container.querySelector<HTMLButtonElement>("#generation-advanced-toggle")!;
    expect(advanced.getAttribute("aria-expanded")).toBe("false");
    await harness.act(() => advanced.click());
    expect(harness.container.querySelector<HTMLElement>("#generation-advanced")?.hidden).toBe(false);
    await harness.act(() => {
      setNativeValue(harness.container.querySelector<HTMLInputElement>("#cfg")!, "2");
      setNativeValue(harness.container.querySelector<HTMLInputElement>("#steps")!, "10");
    });
    await openMenu(harness, "decode-vae");
    await chooseOption(harness, "Wan2.1_VAE");
    await harness.act(() => advanced.click());
    expect(harness.container.querySelector<HTMLElement>("#generation-advanced")?.hidden).toBe(true);
    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Fast");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.disabled).toBe(true);
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe("1");
    expect(harness.container.querySelector("#decode-vae")?.textContent).toContain("Wan2.1_VAE");
    await openMenu(harness, "model-workflow");
    await chooseOption(harness, "Standard");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.value).toBe("10");
    expect(harness.container.querySelector<HTMLInputElement>("#steps")?.disabled).toBe(false);
    expect(harness.container.querySelector<HTMLInputElement>("#cfg")?.value).toBe("2");
    expect(advanced.getAttribute("aria-expanded")).toBe("false");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params).toMatchObject({
      steps: 10, cfg: 2, decode_vae: "Wan2.1_VAE.pth", workflow: "standard",
    });
    harness.unmount();
  });

  it("retains edits and submits them while every configuration section is collapsed", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    await harness.act(() => {
      const cfg = harness.container.querySelector<HTMLInputElement>("#cfg");
      if (cfg) setNativeValue(cfg, "2");
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    expect(harness.container.querySelector("#cfg")).toBeNull();
    expect(harness.container.querySelector("#settings-generation-heading")?.textContent)
      .toContain("CFG 2");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.cfg).toBe(2);
    expect(submit.mock.calls[0]?.[0]?.output?.subdir).toBe("");
    expect(harness.container.querySelectorAll('.settings-section__toggle[aria-expanded="true"]'))
      .toHaveLength(0);
    harness.unmount();
  });

  it("keeps prompt-only edits outside the selected recipe", async () => {
    mockDefaultRecipeCatalog();
    const harness = await mount();
    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "#prompt",
    );

    await harness.act(() => {
      if (prompt) setNativeValue(prompt, "A changed prompt");
    });

    expect(harness.container.querySelector(".recipe-picker__dirty-dot"))
      .toBeNull();
    expect(harness.container.querySelector(".recipe-bar__save-btn.is-dirty"))
      .toBeNull();
    expect(harness.container.textContent).not.toContain("Reset settings");
    harness.unmount();
  });

  it("hides save paths and submits the selected format", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    expect(harness.container.querySelector("#output-path")).toBeNull();
    expect(harness.container.querySelector("#output-subdir")).toBeNull();
    await openMenu(harness, "output-format");
    await chooseOption(harness, "WEBP");

    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.output).toEqual({
      subdir: "",
      format: "webp",
    });
    harness.unmount();
  });

  it("offers visual relay modes and submits the selected mode", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    await selectMode(harness, "Visual guidance");
    await openMenu(harness, "visual-relay-mode");
    expect(menuOptions()).toEqual([
      "FastFaster. Preserves composition with a reference image and depth guidance.",
      "FidelitySlower. Adds identity guidance to preserve the subject more closely.",
    ]);
    await chooseOption(harness, "Fidelity");
    await openMenu(harness, "visual-relay-target-preset");
    expect(menuOptions()).toEqual([
      "Cinematic photographRealistic photo.",
      "Cinematic 3DDimensional character render.",
      "Custom",
    ]);
    await chooseOption(harness, "Cinematic 3D");

    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.visual_relay_mode).toBe(
      "fidelity",
    );
    expect(
      submit.mock.calls[0]?.[0]?.params?.visual_relay_source_prefix,
    ).toBe(SOURCE_PREFIX);
    expect(
      submit.mock.calls[0]?.[0]?.params?.visual_relay_target_prefix,
    ).toBe("A polished cinematic 3D character render.");
    harness.unmount();
  });

  it("turns an edited relay preset into exact custom instructions", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount();

    await selectMode(harness, "Visual guidance");
    await openMenu(harness, "visual-relay-mode");
    await chooseOption(harness, "Fast");
    await openMenu(harness, "visual-relay-target-preset");
    await chooseOption(harness, "Cinematic 3D");

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>("#guidance-relay-prefixes-toggle")
        ?.click();
    });
    const target = harness.container.querySelector<HTMLTextAreaElement>(
      "#visual-relay-target-prefix",
    );
    expect(target?.value).toBe("A polished cinematic 3D character render.");
    await harness.act(() => {
      if (target) {
        setNativeValue(target, "A handcrafted stop-motion scene.");
      }
    });
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        "#visual-relay-target-preset",
      )?.textContent,
    ).toContain("Custom");

    await promptAndSubmit(harness);
    expect(
      submit.mock.calls[0]?.[0]?.params?.visual_relay_target_prefix,
    ).toBe("A handcrafted stop-motion scene.");
    harness.unmount();
  });

  it("reopens only the invalid section and focuses its field when submitting", async () => {
    const submit = vi.spyOn(api, "submitJob");
    const harness = await mount();
    await harness.act(() => {
      const cfg = harness.container.querySelector<HTMLInputElement>("#cfg");
      if (cfg) setNativeValue(cfg, "0");
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    await promptAndSubmit(harness);
    await harness.act(() => new Promise<void>((resolve) =>
      window.requestAnimationFrame(() => resolve()),
    ));
    expect(submit).not.toHaveBeenCalled();
    expect(harness.container.querySelector("#settings-generation-content")?.hasAttribute("hidden"))
      .toBe(false);
    expect(harness.container.querySelector("#generation-advanced")?.hasAttribute("hidden"))
      .toBe(false);
    expect(harness.container.querySelector(".composer__error-summary")?.textContent)
      .toContain("CFG must be greater than zero.");
    expect(harness.container.querySelectorAll('.settings-section__toggle[aria-expanded="true"]'))
      .toHaveLength(1);
    expect(document.activeElement?.id).toBe("cfg");
    await harness.act(() => {
      setNativeValue(harness.container.querySelector<HTMLInputElement>("#cfg")!, "1");
    });
    expect(harness.container.querySelector<HTMLElement>("#generation-advanced")?.hidden).toBe(false);
    expect(document.activeElement?.id).toBe("cfg");
    harness.unmount();
  });

  it("discards recipe edits even when the affected controls are collapsed", async () => {
    mockDefaultRecipeCatalog();
    const harness = await mount();
    await harness.act(() => {
      const cfg = harness.container.querySelector<HTMLInputElement>("#cfg");
      if (cfg) setNativeValue(cfg, "2");
    });
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    await revertRecipeChanges(harness);
    expect(harness.container.querySelector("#settings-generation-heading")?.textContent)
      .toContain("CFG 1");
    expect(harness.container.querySelector("#cfg")).toBeNull();
    harness.unmount();
  });

  it("exposes top-level refine model and strength controls driven by backend refine_defaults", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const refiner = backendLike(Z_IMAGE_MODEL);
    const refineDefaults = refiner.refine_defaults!;
    const customDefaults = {
      ...DEFAULTS,
      options: {
        ...DEFAULTS.options,
        models: [
          ...DEFAULTS.options.models,
          "alt_refiner_v1.safetensors",
        ],
        model_backends: {
          ...DEFAULTS.options.model_backends,
          // A refinement model of another family, as the service publishes it.
          "alt_refiner_v1.safetensors": refiner,
        },
        enhancement: {
          ...DEFAULTS.options.enhancement,
          refinement_models: [
            ...DEFAULTS.options.enhancement.refinement_models,
            "alt_refiner_v1.safetensors",
          ],
        },
      },
    };
    const harness = await mount(customDefaults);

    await harness.act(() => {
      harness.container.querySelector<HTMLInputElement>("#pipeline-tiled-redraw")?.click();
    });
    expect(harness.container.querySelector("#pipeline-redraw-controls")).not.toBeNull();
    expect(harness.container.querySelector("#tiled-redraw-refine-model")).not.toBeNull();
    expect(harness.container.querySelector("#tiled-redraw-denoise")).not.toBeNull();
    expect(
      harness.container.querySelector<HTMLElement>("#tiled-redraw-settings")?.hidden,
    ).toBe(true);

    await openMenu(harness, "tiled-redraw-refine-model");
    await chooseOption(harness, refiner.model_label);
    await promptAndSubmit(harness);

    expect(submit.mock.calls[0]?.[0]?.enhancement?.tiled_redraw).toMatchObject({
      enabled: true,
      model: "alt_refiner_v1.safetensors",
      steps: refineDefaults.steps,
      denoise: refineDefaults.denoise,
      upscale_by: 1,
    });
    expect(submit.mock.calls[0]?.[0]?.enhancement?.color_match.enabled).toBe(true);
    const phases = [...harness.container.querySelectorAll<HTMLElement>(".settings-phase-card")]
      .map((node) => node.dataset.phase);
    expect(phases).toEqual(["phase-base", "phase-style", "phase-pipeline", "phase-finishing"]);
    const flowText = harness.container.querySelector("#pipeline-flow-summary")?.textContent ?? "";
    expect(flowText).toContain("Base");
    expect(flowText).toContain("Refine");
    expect(flowText).toContain(refiner.display_name);
    expect(flowText).toContain(`${Math.round(refineDefaults.denoise * 100)}%`);
    expect(flowText).toContain("ColorMatch");
    expect(flowText).toContain("SeedVR2");
    expect(flowText).toContain("Blend");

    // Batch repeat ×4 submits a single repeat batch with random seed
    const submitBatch = vi.spyOn(api, "submitJobsBatch")
      .mockResolvedValue({
        jobs: [{ id: "r1" }, { id: "r2" }, { id: "r3" }, { id: "r4" }] as never,
        errors: [],
      });
    submit.mockClear();
    const repeat4 = [...harness.container.querySelectorAll<HTMLButtonElement>("#generation-repeat button")]
      .find((btn) => btn.textContent === "×4");
    await harness.act(() => repeat4?.click());
    await promptAndSubmit(harness);
    expect(submit).not.toHaveBeenCalled();
    expect(submitBatch).toHaveBeenCalledTimes(1);
    const repeatBatch = submitBatch.mock.calls[0]?.[0];
    expect(repeatBatch && "repeat" in repeatBatch).toBe(true);
    if (repeatBatch && "repeat" in repeatBatch) {
      expect(repeatBatch.repeat).toBe(4);
      expect(repeatBatch.job.params?.seed).toBe("random");
    }
    harness.unmount();
  });
});

describe("Composer layout", () => {
  it("keeps recipes in the topbar, core controls in the prompt workbench, and tabbed parameters in the inspector", async () => {
    mockDefaultRecipeCatalog();
    const harness = await mount(DEFAULTS, false);
    const composer = harness.container.querySelector(".composer");
    const topbar = harness.container.querySelector(".composer__topbar");
    const canvas = harness.container.querySelector(".composer__canvas");
    const dock = harness.container.querySelector(".composer__dock");
    const rail = harness.container.querySelector(".composer__rail");
    const coreBar = harness.container.querySelector(".composer__core-bar");
    const inspectorHeading = harness.container.querySelector(".inspector-heading");
    const inspectorTabsBar = harness.container.querySelector(".inspector-tabs-bar");
    const summaryStrip = harness.container.querySelector<HTMLButtonElement>(
      ".composer__summary-strip",
    );
    const recipe = harness.container.querySelector(".recipe-bar");
    const recipeControls = harness.container.querySelector(".recipe-bar__controls");
    const recipePicker = harness.container.querySelector(".recipe-picker");
    const recipeSelect = harness.container.querySelector("#generation-recipe");
    const recipeSaveBtn = harness.container.querySelector(".recipe-bar__save-btn");
    const prompt = harness.container.querySelector("#prompt");
    const action = harness.container.querySelector(".composer__footer");
    const quickPills = harness.container.querySelector(".composer__quick-pills");
    const primaryActions = harness.container.querySelector(
      ".composer__primary-actions",
    );
    const describe = harness.container.querySelector(".button--describe");
    const inspectorToggle = harness.container.querySelector<HTMLButtonElement>(
      "#inspector-toggle",
    );
    const generate = harness.container.querySelector(".button--generate");

    expect([...(composer?.children ?? [])].map((node) => node.className)).toEqual([
      "composer__topbar",
      "composer__canvas",
      "composer__rail",
      "composer__feed",
    ]);
    expect(composer?.getAttribute("data-inspector-open")).toBe("false");
    expect(recipe?.parentElement).toBe(topbar);
    expect(recipePicker?.contains(recipeSelect)).toBe(true);
    expect(recipePicker?.parentElement).toBe(recipeControls);
    expect(recipeSaveBtn?.parentElement).toBe(recipeControls);
    expect(dock?.parentElement).toBe(canvas);
    expect(dock?.contains(prompt)).toBe(true);
    expect(coreBar?.parentElement).toBe(rail);
    expect(coreBar?.previousElementSibling).toBe(inspectorHeading);
    expect(inspectorTabsBar?.previousElementSibling).toBe(coreBar);
    expect(summaryStrip?.parentElement).toBe(dock);
    expect(action?.parentElement).toBe(dock);
    expect(action?.previousElementSibling).toBe(summaryStrip);
    expect(primaryActions?.parentElement).toBe(
      harness.container.querySelector(".composer__submit"),
    );
    expect(quickPills?.contains(describe)).toBe(true);
    expect(describe?.getAttribute("type")).toBe("button");
    expect(primaryActions?.contains(inspectorToggle)).toBe(true);
    expect(inspectorToggle?.getAttribute("aria-expanded")).toBe("false");
    expect(action?.contains(generate)).toBe(true);
    expect(generate?.getAttribute("type")).toBe("submit");

    // Toggling Parameters expands the right-side inspector and hides the collapsed summary chip.
    await harness.act(() => inspectorToggle?.click());
    expect(composer?.getAttribute("data-inspector-open")).toBe("true");
    expect(inspectorToggle?.getAttribute("aria-expanded")).toBe("true");
    expect(harness.container.querySelector(".composer__summary-strip")).toBeNull();

    // Icon parameter tabs switch cleanly across dedicated single-purpose groups.
    const tabs = [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        '.inspector-tabs [role="tab"]',
      ),
    ];
    expect(tabs.length).toBeGreaterThanOrEqual(4);
    expect(tabs[0]?.getAttribute("aria-selected")).toBe("true");
    expect(tabs[0]?.getAttribute("aria-label")).toBe("Base generation");
    const upscaleTab = tabs.find(
      (tab) => tab.getAttribute("data-param-tab-id") === "upscale",
    );
    expect(upscaleTab?.getAttribute("aria-label")).toBe("Refine & upscale");
    await harness.act(() => upscaleTab?.click());
    expect(upscaleTab?.getAttribute("aria-selected")).toBe("true");
    expect(
      harness.container
        .querySelector('[data-section="settings-upscale"]')
        ?.hasAttribute("hidden"),
    ).toBe(false);
    expect(
      harness.container
        .querySelector('[data-section="settings-generation"]')
        ?.hasAttribute("hidden"),
    ).toBe(true);

    // Expanding the prompt editor sets data-prompt-expanded and Escape restores it.
    const expandPrompt = harness.container.querySelector<HTMLButtonElement>(
      ".prompt-expand-toggle",
    );
    expect(expandPrompt).not.toBeNull();
    await harness.act(() => expandPrompt?.click());
    expect(composer?.getAttribute("data-prompt-expanded")).toBe("true");
    await harness.act(() => {
      prompt?.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(composer?.getAttribute("data-prompt-expanded")).toBe("false");

    // Enabling multiline queue renders synchronized line numbers in the prompt gutter.
    await harness.act(() => {
      harness.container
        .querySelector<HTMLInputElement>("#prompt-queue-each-line")
        ?.click();
    });
    expect(
      harness.container.querySelector(".prompt-input--multiline"),
    ).not.toBeNull();
    expect(
      harness.container.querySelectorAll(".prompt-input__line-num").length,
    ).toBeGreaterThanOrEqual(5);

    await harness.act(() =>
      harness.container
        .querySelector<HTMLButtonElement>(".inspector-heading__close")
        ?.click(),
    );
    expect(composer?.getAttribute("data-inspector-open")).toBe("false");

    expect(harness.container.querySelector(".run-summary")).toBeNull();
    expect(harness.container.querySelector(".composer__defaults-note")).toBeNull();
    expect(harness.container.querySelector(".studio-heading")).toBeNull();
    expect(harness.container.querySelector("h1.sr-only")?.textContent).toBe("Studio");
    harness.unmount();
  });
});

describe("Composer rail density", () => {
  it("reuses shared sliders while keeping exact finishing inputs synchronized", async () => {
    const submit = vi.spyOn(api, "submitJob").mockResolvedValue({ job: {} } as never);
    const harness = await mount();
    await harness.act(() => {
      harness.container.querySelector<HTMLInputElement>("#final-cleanup")?.click();
      harness.container.querySelector<HTMLInputElement>("#dlss5-enabled")?.click();
    });
    const sliders = [...harness.container.querySelectorAll<HTMLInputElement>('input[type="range"]')];
    expect(sliders.length).toBeGreaterThanOrEqual(3);
    for (const slider of sliders) expect(slider.classList.contains("slider"), slider.id).toBe(true);
    const intensity = harness.container.querySelector<HTMLInputElement>("#dlss5-intensity")!;
    const slider = harness.container.querySelector<HTMLInputElement>("#dlss5-intensity-slider")!;
    await harness.act(() => setNativeValue(slider, "0.75"));
    expect(intensity.value).toBe("0.75");
    await harness.act(() => setNativeValue(intensity, "0.65"));
    expect(slider.value).toBe("0.65");
    expect(slider.getAttribute("aria-describedby")).toBe("dlss5-intensity-hint");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.enhancement?.dlss5?.intensity).toBe(0.65);
    harness.unmount();
  });

  it("keeps guidance out of the rail until it is asked for", async () => {
    const harness = await mount();

    // A standing line of prose under every control costs more rail than the
    // guidance is worth, so hints move to the label affordance.
    expect(harness.container.querySelectorAll("p.field__hint")).toHaveLength(0);
    expect(
      harness.container.querySelectorAll(".field__info").length,
    ).toBeGreaterThan(0);
    harness.unmount();
  });

  it("still describes every hinted control to assistive technology", async () => {
    const harness = await mount(KREA_DEFAULTS);

    const steps = harness.container.querySelector<HTMLInputElement>("#steps");
    const describedBy = steps?.getAttribute("aria-describedby");

    expect(describedBy).toBe("steps-hint");
    const hint = harness.container.querySelector(`#${describedBy}`);
    expect(hint?.className).toContain("sr-only");
    expect(hint?.textContent).toContain("tuned default");
    harness.unmount();
  });

  it("lays short controls out as aligned inspector rows", async () => {
    const harness = await mount();

    const inline = [...harness.container.querySelectorAll(".field--inline")].map(
      (node) => node.querySelector("label, .field__group-label")?.textContent,
    );

    expect(inline).toEqual(expect.arrayContaining([
      "Framing",
      "Model",
      "Sampler",
      "Scheduler",
      "CFG",
      "Automatic tonal correction",
      "Storage format",
      "Processing type",
    ]));
    const sections = [
      ...harness.container.querySelectorAll(".settings-section"),
    ]
      .sort(
        (left, right) =>
          Number(getComputedStyle(left).order) -
          Number(getComputedStyle(right).order),
      )
      .map(
        (section) =>
          section.querySelector(".settings-section__title > span")?.textContent,
      );
    expect(sections).toEqual([
      "Base generation",
      "Style",
      "Negative prompt",
      "Image pipeline",
      "Image enhancements",
      "Saving",
    ]);
    expect(
      harness.container
        .querySelector("#size-preset")
        ?.closest(".composer__core-bar"),
    ).not.toBeNull();
    expect(harness.container.querySelector("#steps")?.closest(".field--inline")).not.toBeNull();
    expect(harness.container.querySelector("#negative-prompt")?.closest(".field--inline")).toBeNull();
    harness.unmount();
  });


  it("names the guidance fields without repeating their legend", async () => {
    const harness = await mount();

    const negative = harness.container.querySelector(
      "#settings-negative-content",
    );
    const labels = [...(negative?.querySelectorAll("label") ?? [])].map(
      (node) => node.textContent,
    );

    expect(labels).toEqual([
      "Content to avoid",
      "Negative guidance strength",
      "Steps using negative guidance",
    ]);
    expect(
      harness.container.querySelector("#generation-advanced #cfg"),
    ).not.toBeNull();
    harness.unmount();
  });
});

describe("Composer negative prompt group", () => {
  it("shows the complete suggestion without submitting it before editing", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    expect(input.placeholder).toBe("Artifacts, text, blur");
    expect(input.value).toBe("");
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt).toBe("");
    harness.unmount();
  });

  it("prefills the suggestion on first focus and submits the editable value", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    await harness.act(() => input.focus());
    expect(input.value).toBe("Artifacts, text, blur");
    await harness.act(() => setNativeValue(input, `${input.value}, watermark`));
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt)
      .toBe("Artifacts, text, blur, watermark");
    harness.unmount();
  });

  it("does not refill a suggestion that the user deliberately clears", async () => {
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    await harness.act(() => input.focus());
    expect(input.value).toBe("Artifacts, text, blur");
    await harness.act(() => setNativeValue(input, ""));
    await harness.act(() => input.blur());
    await harness.act(() => input.focus());
    expect(input.value).toBe("");
    harness.unmount();
  });

  it("uses a single-line textbox without losing multiline negative concepts", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const negativePrompt = "text\n(watermark:1.2)\r\nblur";
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: negativePrompt },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt");
    await harness.act(() => input?.focus());
    expect(input?.tagName).toBe("INPUT");
    expect(input?.type).toBe("text");
    expect(input?.value).toBe("text, (watermark:1.2), blur");
    expect(harness.container.querySelector("textarea#negative-prompt")).toBeNull();
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt).toBe(negativePrompt);
    harness.unmount();
  });

  it("pastes multiline concepts with separators and keeps surrounding text", async () => {
    const submit = vi.spyOn(api, "submitJob")
      .mockResolvedValue({ job: {} } as never);
    const harness = await mount({
      ...DEFAULTS,
      params: { ...DEFAULTS.params, negative_prompt: "text, blur" },
    });
    const input = harness.container.querySelector<HTMLInputElement>("#negative-prompt")!;
    const paste = new Event("paste", { bubbles: true, cancelable: true });
    Object.defineProperty(paste, "clipboardData", {
      value: { getData: () => "watermark\n(extra limbs:1.2)" },
    });
    await harness.act(() => {
      input.setSelectionRange(0, 4);
      input.dispatchEvent(paste);
    });
    expect(paste.defaultPrevented).toBe(true);
    expect(input.value).toBe("watermark, (extra limbs:1.2), blur");
    expect(input.selectionStart).toBe("watermark, (extra limbs:1.2)".length);
    await promptAndSubmit(harness);
    expect(submit.mock.calls[0]?.[0]?.params?.negative_prompt)
      .toBe("watermark, (extra limbs:1.2), blur");
    harness.unmount();
  });

  it("keeps the negative prompt and guidance in their own section", async () => {
    const harness = await mount();

    const group = harness.container.querySelector(
      "#settings-negative-content",
    );

    for (const id of [
      "negative-prompt",
      "negative-guidance-strength",
      "negative-guidance-steps",
    ]) {
      expect(group?.querySelector(`#${id}`), id).not.toBeNull();
    }
    expect(group?.querySelector("#cfg")).toBeNull();
    expect(
      harness.container.querySelector("#generation-advanced #cfg"),
    ).not.toBeNull();
    harness.unmount();
  });
});
