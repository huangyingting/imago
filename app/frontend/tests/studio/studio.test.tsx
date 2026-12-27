import { renderToString } from "react-dom/server";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import App from "../../src/App";
import { STORAGE_KEYS } from "../../src/lib/storageKeys";
import { api } from "../../src/lib/api";
import type {
  GenerationDefaults,
  ImageRecord,
  Job,
  JobCounts,
  Recipe,
  ServiceStatus,
} from "../../src/types/api";
import {
  COMPOSER_LIMITS,
  DEFAULT_ENHANCEMENT,
  DEFAULT_FINISHING_PARAMS,
  DEFAULT_TOGGLES,
  KREA2_MODEL,
  backendFor,
  backendLike,
  composerOptions,
  studioWorkflows,
} from "../backendFixtures";
import { overlay, render } from "../harness";

const STATUS: ServiceStatus = {
  instance_id: "test",
  mode: "queue",
  state: "running",
  ready: true,
  uptime_seconds: 7_200,
  stage: "sampling 12/28",
  current: null,
  queue: { total: 400, completed: 120, pending: 280 },
  last_error: null,
  last_outputs: [],
};

const COUNTS: JobCounts = {
  queued: 2,
  running: 1,
  succeeded: 9,
  failed: 0,
};

const STRUCTURE_CONTROL = {
  available: true,
  compatible_models: ["base.safetensors"],
  modes: [
    {
      id: "fast" as const,
      label: "Fast",
      description: "Preserve spatial structure.",
      available: true,
      compatible_models: ["base.safetensors"],
    },
    {
      id: "fidelity" as const,
      label: "High fidelity",
      description: "Also preserve identity and source details.",
      available: true,
      compatible_models: ["base.safetensors"],
    },
  ],
  default_mode: "fast" as const,
  default_strength: 1,
  min_strength: 0.01,
  max_strength: 2,
  max_upload_bytes: 20 * 1024 * 1024,
};

const DEFAULTS: GenerationDefaults = {
  default_recipe_id: "default",
  original_recipe_id: "default",
  prompt: "",
  toggles: DEFAULT_TOGGLES,
  params: {
    seed: 1,
    ...DEFAULT_FINISHING_PARAMS,
    width: 2048,
    height: 2048,
    steps: 8,
    model: "base.safetensors",
    negative_prompt: "",
    negative_guidance_strength: 0,
    negative_guidance_steps: 5,
    cfg: 1,
    sampler: "er_sde",
    scheduler: "simple",
    tonal_balance: false,
    visual_relay_mode: "off",
    loras: [],
  },
  output: {
    subdir: "",
    format: "jpg",
    root: "/data/imago/jobs",
  },
  options: composerOptions({
    limits: COMPOSER_LIMITS,
    sizes: [{
      ratio: "1:1",
      label: "Square",
      width: 2048,
      height: 2048,
      orientation: "square",
    }],
    models: ["base.safetensors"],
    // The service describes every model it lists.
    model_backends: { "base.safetensors": backendLike(KREA2_MODEL) },
    workflows: studioWorkflows(["base.safetensors"], ["base.safetensors"]),
    lora_collections: [],
    visual_relay_modes: [
      {
        id: "off",
        label: "Off",
        description: "Generate the requested image directly.",
      },
      {
        id: "fast",
        label: "Fast",
        description: "Faster, using grounded reference + Depth.",
      },
      {
        id: "fidelity",
        label: "Fidelity",
        description: "Slower, adding Identity + 1024 clean-latent.",
      },
    ],
    structure_control: STRUCTURE_CONTROL,
  }),
  enhancement: DEFAULT_ENHANCEMENT,
};

function galleryImage(id: string, path: string): ImageRecord {
  return {
    id,
    revision: `rev-${id}`,
    origin: "create",
    path,
    width: 1024,
    height: 1024,
    format: "jpeg",
    size: 1_000,
    modified_at: `2026-01-01T00:00:${id === "new" ? "02" : "01"}Z`,
    urls: {
      image: `/v1/images/${id}?rev=rev-${id}`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
  };
}

class SilentEventSource {
  static instances: SilentEventSource[] = [];
  private listeners = new Map<
    string,
    Array<(event: MessageEvent<string>) => void>
  >();
  onerror: (() => void) | null = null;
  addEventListener(
    type: string,
    listener: (event: MessageEvent<string>) => void,
  ) {
    const listeners = this.listeners.get(type) ?? [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }
  removeEventListener() {}
  close() {}
  constructor() {
    SilentEventSource.instances.push(this);
  }

  emit(type: string, payload: unknown) {
    const event = {
      data: JSON.stringify(payload),
      lastEventId: "1",
    } as MessageEvent<string>;
    this.listeners.get(type)?.forEach((listener) => listener(event));
  }
}

// The App loads these views on demand; load them up front so a test that
// opens one does not depend on an earlier test having loaded it.
beforeAll(async () => {
  await Promise.all([
    import("../../src/views/WorkflowsView"),
    import("../../src/views/GalleryView"),
    import("../../src/views/CompareView"),
  ]);
});

beforeEach(() => {
  window.sessionStorage.removeItem(STORAGE_KEYS.studioDraft);
  SilentEventSource.instances = [];
  Element.prototype.scrollTo ??= () => {};
  vi.stubGlobal("EventSource", SilentEventSource);
  vi.spyOn(api, "status").mockResolvedValue(STATUS);
  vi.spyOn(api, "defaults").mockResolvedValue(DEFAULTS);
  vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
  vi.spyOn(api, "jobs").mockResolvedValue({
    jobs: [],
    counts: COUNTS,
    next_cursor: null,
  });
});

afterEach(() => {
  window.sessionStorage.removeItem(STORAGE_KEYS.studioDraft);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "#studio");
});

async function mount() {
  const harness = render(<App />);
  await harness.act(async () => {
    await Promise.resolve();
  });
  return harness;
}

describe("studio shell", () => {
  it("supports visual guidance and one or two Style References", async () => {
    const selectWorkflow = async (
      h: Awaited<ReturnType<typeof mount>>,
      label: string,
    ) => {
      const tab = [
        ...h.container.querySelectorAll<HTMLButtonElement>(
          '#studio-workflow [role="radio"]',
        ),
      ].find((el) => el.textContent?.includes(label));
      await h.act(() => tab?.click());
    };

    let harness = await mount();
    expect(harness.container.querySelector("#settings-structure")).toBeNull();
    expect(harness.container.querySelector("#settings-guidance")).toBeNull();
    expect(harness.container.querySelector(".guidance-canvas")).toBeNull();
    await selectWorkflow(harness, "Visual guidance");
    expect(harness.container.querySelector(".guidance-canvas")).not.toBeNull();
    expect(
      harness.container.querySelector("input#structure-reference"),
    ).toBeNull();
    harness.unmount();
    window.sessionStorage.clear();

    {
      vi.mocked(api.defaults).mockResolvedValue({
        ...DEFAULTS,
        options: {
          ...DEFAULTS.options,
          models: [
            ...DEFAULTS.options.models,
            "krea2_turbo_bf16.safetensors",
          ],
          // The base model declares Krea 2's reference modes.
          model_backends: {
            "base.safetensors": {
              ...backendLike(KREA2_MODEL),
              decode_vaes: DEFAULTS.options.decode_vaes,
              composer: { ...backendLike(KREA2_MODEL).composer!, workflows: [] },
            },
          },
          style_reference: {
            available: true,
            min_images: 1,
            max_images: 2,
            max_upload_bytes: 20 * 1024 * 1024,
          },
        },
      });
      const ids = ["a".repeat(32), "b".repeat(32)];
      const upload = vi.spyOn(api, "uploadReferenceImage")
        .mockResolvedValueOnce({
          reference: {
            id: ids[0],
            url: `/v1/identity-references/${ids[0]}`,
            thumbnail_url:
              `/v1/identity-references/${ids[0]}/thumbnail`,
            width: 1200,
            height: 800,
          },
        })
        .mockResolvedValueOnce({
          reference: {
            id: ids[1],
            url: `/v1/identity-references/${ids[1]}`,
            thumbnail_url:
              `/v1/identity-references/${ids[1]}/thumbnail`,
            width: 900,
            height: 1200,
          },
        })
        .mockResolvedValueOnce({
          reference: {
            id: ids[1],
            url: `/v1/identity-references/${ids[1]}`,
            thumbnail_url:
              `/v1/identity-references/${ids[1]}/thumbnail`,
            width: 900,
            height: 1200,
          },
        });
      const submit = vi.spyOn(api, "submitJob").mockResolvedValue({
        job: {
          id: "style-job",
          state: "queued",
          request: { prompt: "Styled scene" },
          attempts: 0,
          created_at: "",
          started_at: null,
          finished_at: null,
          result: null,
          error: null,
          url: "/v1/jobs/style-job",
        },
      });
      let harness = await mount();
      await selectWorkflow(harness, "Visual guidance");
      expect(harness.container.querySelector("#style-reference-enabled")).toBeNull();
      expect(harness.container.querySelector("#style-stack")).toBeNull();
      // The model publishes no workflows, so none can be chosen.
      expect(harness.container.querySelector("#model-workflow")).toBeNull();

      const uploadFile = async (name: string) => {
        const input = harness.container.querySelector<HTMLInputElement>(
          "#style-reference-add",
        )!;
        const file = new File(["pixels"], name, { type: "image/png" });
        Object.defineProperty(input, "files", {
          configurable: true,
          value: [file],
        });
        await harness.act(async () => {
          input.dispatchEvent(new Event("change", { bubbles: true }));
          await Promise.resolve();
        });
        return file;
      };

      const first = await uploadFile("first.png");
      expect(upload).toHaveBeenNthCalledWith(1, first);
      expect(harness.container.textContent).toContain("1200 × 800");
      const second = await uploadFile("second.png");
      expect(upload).toHaveBeenNthCalledWith(2, second);
      expect(
        harness.container.querySelectorAll(
          ".guidance-canvas .workflow-canvas__card img",
        ),
      ).toHaveLength(2);
      const firstPreview =
        harness.container.querySelector<HTMLImageElement>(
          ".guidance-canvas .workflow-canvas__card img",
        )!;
      await harness.act(() => {
        firstPreview.dispatchEvent(new Event("error"));
      });
      expect(firstPreview.src.endsWith(
        `/v1/identity-references/${ids[0]}`,
      )).toBe(true);
      expect(harness.container.textContent).not.toContain(
        "Reference unavailable · replace or remove",
      );
      await harness.act(() => {
        firstPreview.dispatchEvent(new Event("error"));
      });
      expect(harness.container.textContent).toContain(
        "Reference unavailable · replace or remove",
      );
      const unavailablePrompt =
        harness.container.querySelector<HTMLTextAreaElement>("#prompt")!;
      await harness.act(() => {
        Object.getOwnPropertyDescriptor(
          HTMLTextAreaElement.prototype,
          "value",
        )?.set?.call(unavailablePrompt, "Styled scene");
        unavailablePrompt.dispatchEvent(
          new Event("input", { bubbles: true }),
        );
      });
      await harness.act(async () => {
        harness.container
          .querySelector<HTMLButtonElement>(".button--generate")
          ?.click();
        await Promise.resolve();
      });
      expect(submit).not.toHaveBeenCalled();
      await harness.act(() => {
        firstPreview.dispatchEvent(new Event("load"));
      });
      expect(harness.container.textContent).not.toContain(
        "Reference unavailable · replace or remove",
      );
      const replacement = harness.container.querySelector<HTMLInputElement>(
        ".guidance-canvas .workflow-canvas__card input[type=file]",
      )!;
      const duplicate = new File(["duplicate"], "duplicate.png", {
        type: "image/png",
      });
      Object.defineProperty(replacement, "files", {
        configurable: true,
        value: [duplicate],
      });
      await harness.act(async () => {
        replacement.dispatchEvent(new Event("change", { bubbles: true }));
        await Promise.resolve();
      });
      expect(upload).toHaveBeenNthCalledWith(3, duplicate);
      expect(harness.container.textContent).toContain(
        "Choose a different second reference image.",
      );
      expect(
        [...harness.container.querySelectorAll<HTMLImageElement>(
          ".guidance-canvas .workflow-canvas__card img",
        )].map((image) => image.src),
      ).toEqual([
        expect.stringContaining(ids[0]),
        expect.stringContaining(ids[1]),
      ]);

      const swap = [...harness.container.querySelectorAll<HTMLButtonElement>(
        ".guidance-canvas button",
      )].find((button) => button.textContent?.includes("Swap order"))!;
      await harness.act(() => swap.click());
      const prompt = harness.container.querySelector<HTMLTextAreaElement>(
        "#prompt",
      )!;
      await harness.act(() => {
        Object.getOwnPropertyDescriptor(
          HTMLTextAreaElement.prototype,
          "value",
        )?.set?.call(prompt, "Styled scene");
        prompt.dispatchEvent(new Event("input", { bubbles: true }));
      });
      await harness.act(async () => {
        harness.container
          .querySelector<HTMLButtonElement>(".button--generate")
          ?.click();
        await Promise.resolve();
      });

      expect(submit.mock.calls[0]?.[0]).toMatchObject({
        prompt: "Styled scene",
        references: { mode: "style", images: { style: [ids[1], ids[0]] } },
        params: {
          model: "base.safetensors",
          steps: 8,
          cfg: 1,
          sampler: "er_sde",
          scheduler: "simple",
          loras: [],
        },
      });

      window.dispatchEvent(new Event("pagehide"));
      harness.unmount();
      harness = await mount();
      expect(
        harness.container.querySelector(".guidance-canvas"),
      ).not.toBeNull();
      expect(
        harness.container.querySelectorAll(
          ".guidance-canvas .workflow-canvas__card img",
        ),
      ).toHaveLength(2);
      harness.unmount();
      vi.mocked(api.defaults).mockResolvedValue({
        ...DEFAULTS,
        options: {
          ...DEFAULTS.options,
          style_reference: {
            available: false,
            min_images: 1,
            max_images: 2,
            max_upload_bytes: 20 * 1024 * 1024,
          },
        },
      });
      harness = await mount();
      expect(harness.container.querySelector(".guidance-canvas")).not.toBeNull();
      await selectWorkflow(harness, "Text to image");
      expect(harness.container.querySelector(".guidance-canvas")).toBeNull();
      harness.unmount();
      window.sessionStorage.removeItem(STORAGE_KEYS.studioDraft);
    }
    vi.mocked(api.defaults).mockResolvedValue({
      ...DEFAULTS,
      options: {
        ...DEFAULTS.options,
        structure_control: STRUCTURE_CONTROL,
      },
    });
    const id = "a".repeat(32);
    let finishUpload:
      | ((value: Awaited<ReturnType<typeof api.uploadReferenceImage>>) => void)
      | undefined;
    const upload = vi.spyOn(api, "uploadReferenceImage").mockImplementation(
      () =>
        new Promise((resolve) => {
          finishUpload = resolve;
        }),
    );
    const uploaded = {
      reference: {
        id,
        url: `/v1/identity-references/${id}`,
        thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
        width: 1200,
        height: 800,
      },
    };
    harness = await mount();
    expect(harness.container.querySelector(".guidance-canvas")).toBeNull();
    await selectWorkflow(harness, "Visual guidance");
    expect(
      harness.container.querySelector("#visual-relay-mode"),
    ).not.toBeNull();
    expect(
      harness.container.querySelector("input#structure-reference"),
    ).toBeNull();
    await harness.act(() => {
      const modeButtons = [...harness.container.querySelectorAll<HTMLButtonElement>(
        "#guidance-canvas-mode button",
      )];
      const depthBtn = modeButtons.find((btn) => btn.textContent?.includes("Depth"));
      depthBtn?.click();
    });
    expect(
      harness.container.querySelector("#visual-relay-mode"),
    ).toBeNull();
    const input = harness.container.querySelector<HTMLInputElement>(
      "input#structure-reference",
    )!;
    expect(input.multiple).toBe(false);
    await harness.act(async () => {
      harness.container
        .querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
      await new Promise((resolve) => window.requestAnimationFrame(resolve));
    });
    expect(harness.container.textContent).toContain(
      "Upload a reference image before generating.",
    );
    expect(document.activeElement).toBe(input);
    const file = new File(["pixels"], "layout.png", {
      type: "image/png",
    });
    Object.defineProperty(input, "files", {
      configurable: true,
      value: [file],
    });
    await harness.act(async () => {
      input.dispatchEvent(new Event("change", { bubbles: true }));
      await Promise.resolve();
    });

    expect(upload).toHaveBeenCalledWith(file);
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        ".button--generate",
      )?.disabled,
    ).toBe(true);
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        "#generation-recipe",
      )?.disabled,
    ).toBe(true);
    await harness.act(async () => {
      finishUpload?.(uploaded);
      await Promise.resolve();
    });
    expect(
      harness.container.querySelector<HTMLImageElement>(
        ".guidance-canvas .workflow-canvas__card img",
      )?.src,
    ).toContain(`/v1/identity-references/${id}/thumbnail`);
    expect(
      harness.container.querySelector("input#structure-reference"),
    ).toBeNull();
    expect(harness.container.textContent).toContain("1200 × 800");
    const fidelity = harness.container.querySelector<HTMLButtonElement>(
      "#structure-control-mode",
    )!;
    expect(fidelity.textContent).toContain("Fast");
    await harness.act(() => fidelity.click());
    const fidelityOption = [...document.body.querySelectorAll<HTMLElement>(
      '[role="option"]',
    )].find((option) => option.textContent?.includes("High fidelity"));
    await harness.act(() => fidelityOption?.click());
    expect(fidelity.textContent).toContain("High fidelity");

    await selectWorkflow(harness, "Text to image");
    expect(harness.container.querySelector(".guidance-canvas")).toBeNull();
    await selectWorkflow(harness, "Visual guidance");
    expect(
      harness.container.querySelector<HTMLImageElement>(
        ".guidance-canvas .workflow-canvas__card img",
      )?.src,
    ).toContain(`/v1/identity-references/${id}/thumbnail`);

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>(
          '[aria-label="Remove structure reference"]',
        )
        ?.click();
    });
    expect(
      harness.container.querySelector(".structure-control__card"),
    ).toBeNull();
    expect(
      harness.container.querySelector("input#structure-reference"),
    ).not.toBeNull();
    expect(harness.container.querySelector(".guidance-canvas")).not.toBeNull();
    harness.unmount();
  });

  it("restores uploaded visual guidance after Style Reference is disabled", async () => {
    const referenceId = "d".repeat(32);
    window.sessionStorage.setItem(STORAGE_KEYS.studioDraft, JSON.stringify({
      recipeId: "default",
      values: {
        model: "base.safetensors",
        visualRelayMode: "off",
        structureControlMode: "fast",
        structureControlStrength: "1",
      },
      structureControl: {
        reference: {
          id: referenceId,
          url: `/v1/identity-references/${referenceId}`,
          thumbnail_url:
            `/v1/identity-references/${referenceId}/thumbnail`,
          width: 1200,
          height: 800,
        },
      },
      styleReference: { enabled: false, references: [] },
      visualGuidance: {
        source: "reference",
        lastSource: "reference",
        lastRelayMode: "fast",
      },
    }));
    vi.mocked(api.defaults).mockResolvedValue({
      ...DEFAULTS,
      options: {
        ...DEFAULTS.options,
        models: [
          ...DEFAULTS.options.models,
          "krea2_turbo_bf16.safetensors",
        ],
        style_reference: {
          available: true,
          min_images: 1,
          max_images: 2,
          max_upload_bytes: 20 * 1024 * 1024,
        },
      },
    });

    const harness = await mount();
    expect(
      harness.container.querySelector<HTMLImageElement>(
        ".guidance-canvas .workflow-canvas__card img",
      )?.src,
    ).toContain(referenceId);

    const clickGuidanceTab = async (label: string) => {
      const btn = [...harness.container.querySelectorAll<HTMLButtonElement>(
        "#guidance-canvas-mode button",
      )].find((el) => el.textContent?.includes(label));
      await harness.act(() => btn?.click());
    };
    await clickGuidanceTab("Style Reference");
    expect(
      harness.container.querySelector("#style-reference-add"),
    ).not.toBeNull();

    await clickGuidanceTab("Depth");
    expect(
      harness.container.querySelector<HTMLImageElement>(
        ".guidance-canvas .workflow-canvas__card img",
      )?.src,
    ).toContain(referenceId);
    harness.unmount();
  });

  it("restores an automatically parked reference from the Studio draft", async () => {
    const id = "c".repeat(32);
    window.sessionStorage.setItem(STORAGE_KEYS.studioDraft, JSON.stringify({
      recipeId: "default",
      values: {
        visualRelayMode: "off",
        structureControlMode: "fidelity",
        structureControlStrength: "0.9",
      },
      structureControl: {
        reference: {
          id,
          url: `/v1/identity-references/${id}`,
          thumbnail_url: `/v1/identity-references/${id}/thumbnail`,
          width: 1200,
          height: 800,
        },
      },
      visualGuidance: {
        source: "off",
        lastSource: "reference",
        lastRelayMode: "fidelity",
      },
    }));

    const harness = await mount();
    expect(harness.container.querySelector(".guidance-canvas")).toBeNull();
    const guidanceTab = [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        '#studio-workflow [role="radio"]',
      ),
    ].find((el) => el.textContent?.includes("Visual guidance"));
    await harness.act(() => guidanceTab?.click());
    expect(
      harness.container.querySelector<HTMLImageElement>(
        ".guidance-canvas .workflow-canvas__card img",
      )?.src,
    ).toContain(`/v1/identity-references/${id}/thumbnail`);
    expect(
      harness.container.querySelector("#structure-control-mode")?.textContent,
    ).toContain("High fidelity");
    harness.unmount();
  });

  it("keeps Visual guidance selected when its recipe has Visual Relay off", async () => {
    const recipe = (id: string, workflow: string): Recipe => ({
      id,
      name: id,
      description: "",
      workflow,
      params: { ...DEFAULTS.params, visual_relay_mode: "off" },
      enhancement: DEFAULT_ENHANCEMENT,
      output: { subdir: DEFAULTS.output.subdir, format: DEFAULTS.output.format },
      created_at: "2026-09-01T00:00:00Z",
      updated_at: "2026-09-01T00:00:00Z",
    } as Recipe);
    const recipes = [recipe("default", "text-to-image"), recipe("guided", "visual-guidance")];
    vi.spyOn(api, "recipes").mockResolvedValue({
      recipes,
      total: recipes.length,
      default_recipe_id: "default",
      original_recipe_id: "default",
    });

    const harness = await mount();
    const guidanceTab = [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        '#studio-workflow [role="radio"]',
      ),
    ].find((el) => el.textContent?.includes("Visual guidance"));
    await harness.act(() => guidanceTab?.click());

    expect(harness.container.querySelector(".guidance-canvas")).not.toBeNull();
    expect(
      harness.container.querySelector(
        '#studio-workflow [role="radio"][aria-checked="true"]',
      )?.textContent,
    ).toContain("Visual guidance");
    harness.unmount();
  });

  it("applies a queue remix even when Studio is already open", async () => {
    const structureId = "b".repeat(32);
    const job: Job = {
      id: "0123456789abcdef",
      state: "succeeded",
      request: {
        prompt: "The previous job prompt",
        params: {
          negative_prompt: "The previous negative prompt",
          negative_guidance_strength: 0.3,
          negative_guidance_steps: 4,
          cfg: 1,
        },
        references: {
          mode: "structure",
          images: { structure: [structureId] },
          variant: "fidelity",
          strength: 0.75,
        },
      },
      effective: {
        params: {},
        output: { subdir: "" },
        references: backendFor(KREA2_MODEL).reference_modes!.find((item) => item.id === "structure")!,
      } as unknown as Job["effective"],
      attempts: 1,
      created_at: "2026-09-01T00:00:00Z",
      started_at: null,
      finished_at: null,
      result: { paths: [] },
      error: null,
      url: "/v1/jobs/0123456789abcdef",
    };
    vi.mocked(api.defaults).mockResolvedValue({
      ...DEFAULTS,
      options: {
        ...DEFAULTS.options,
        structure_control: {
          available: true,
          compatible_models: ["base.safetensors"],
          modes: [
            {
              id: "fast",
              label: "Fast",
              description: "Preserve spatial structure.",
              available: true,
              compatible_models: ["base.safetensors"],
            },
            {
              id: "fidelity",
              label: "High fidelity",
              description: "Also preserve identity and source details.",
              available: true,
              compatible_models: ["base.safetensors"],
            },
          ],
          default_mode: "fast",
          default_strength: 1,
          min_strength: 0.01,
          max_strength: 2,
          max_upload_bytes: 20 * 1024 * 1024,
        },
      },
    });
    vi.mocked(api.jobs).mockResolvedValue({ jobs: [job], counts: COUNTS, next_cursor: null });
    const harness = await mount();
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".status__queue")?.click();
    });
    await harness.act(() => {
      overlay().querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    await harness.act(() => {
      overlay().querySelector<HTMLButtonElement>('[aria-label="Reuse prompt"]')?.click();
    });
    expect(harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value)
      .toBe("The previous job prompt");
    expect(harness.container.querySelector<HTMLInputElement>("#negative-prompt")?.value)
      .toBe("The previous negative prompt");
    expect(harness.container.querySelector<HTMLInputElement>("#negative-guidance-strength")?.value)
      .toBe("0.3");
    expect(
      harness.container.querySelector<HTMLImageElement>(
        ".guidance-canvas .workflow-canvas__card img",
      )?.src,
    ).toContain(`/v1/identity-references/${structureId}/thumbnail`);
    expect(
      harness.container.querySelector<HTMLInputElement>(
        "#structure-control-strength",
      )?.value,
    ).toBe("0.75");
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        "#structure-control-mode",
      )?.textContent,
    ).toContain("High fidelity");
    expect(overlay().querySelector('[role="dialog"]')).toBeNull();
    harness.unmount();
  });

  it("routes a reference job remix to Studio without unmapped references", async () => {
    const referenceId = "0123456789abcdef0123456789abcdef";
    const job: Job = {
      id: "fedcba9876543210",
      state: "succeeded",
      request: {
        prompt: "A portrait in soft light",
        references: { mode: "identity", images: { subject: [referenceId] } },
      },
      attempts: 1,
      created_at: "2026-09-01T00:00:00Z",
      started_at: null,
      finished_at: null,
      result: { paths: [] },
      error: null,
      url: "/v1/jobs/fedcba9876543210",
    };
    vi.mocked(api.jobs).mockResolvedValue({
      jobs: [job],
      counts: COUNTS,
      next_cursor: null,
    });
    const harness = await mount();

    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".status__queue")?.click();
    });
    await harness.act(() => {
      overlay().querySelector<HTMLButtonElement>(".job-row__summary")?.click();
    });
    await harness.act(() => {
      overlay().querySelector<HTMLButtonElement>('[aria-label="Reuse prompt"]')?.click();
    });

    expect(window.location.hash).toBe("#studio");
    expect(
      harness.container.querySelector('[aria-label="Face transfer settings"]'),
    ).toBeNull();
    expect(harness.container.querySelector(".identity-reference__preview"))
      .toBeNull();
    expect(harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value)
      .toBe("A portrait in soft light");
    harness.unmount();
  });

  it("preserves prompt edits through Gallery navigation and a page remount", async () => {
    vi.spyOn(api, "images").mockResolvedValue({ images: [], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 });
    let harness = await mount();
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    await harness.act(() => {
      for (const [id, value] of [
        ["prompt", "A quiet observatory"],
        ["negative-prompt", "text, watermark, blurry"],
      ]) {
        const node = harness.container.querySelector<HTMLInputElement | HTMLTextAreaElement>(`#${id}`);
        const prototype = node instanceof HTMLInputElement
          ? HTMLInputElement.prototype
          : HTMLTextAreaElement.prototype;
        Object.getOwnPropertyDescriptor(prototype, "value")?.set?.call(node, value);
        node?.dispatchEvent(new Event("input", { bubbles: true }));
      }
    });
    for (const view of ["Gallery", "Create"]) {
      await harness.act(() => {
        [...harness.container.querySelectorAll<HTMLButtonElement>(".topnav__item")]
          .find((button) => button.textContent === view)?.click();
      });
    }
    expect(harness.container.querySelector("#settings-negative-heading")?.textContent)
      .toContain("Prompt set");
    harness.unmount();
    harness = await mount();
    await harness.act(() => {
      harness.container.querySelector<HTMLButtonElement>(".advanced__toggle")?.click();
    });
    expect(harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value)
      .toBe("A quiet observatory");
    expect(harness.container.querySelector<HTMLInputElement>("#negative-prompt")?.value)
      .toBe("text, watermark, blurry");
    harness.unmount();
  });

  it("keeps multiline queue mode when navigating between workspaces", async () => {
    vi.spyOn(api, "images").mockResolvedValue({
      images: [],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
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
      "#prompt",
    )!;

    await harness.act(async () => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")
        ?.set?.call(prompt, "first scene\nsecond scene");
      prompt.dispatchEvent(new Event("input", { bubbles: true }));
      harness.container.querySelector<HTMLInputElement>(
        "#prompt-queue-each-line",
      )?.click();
    });
    for (const label of ["Gallery", "Create"]) {
      await harness.act(async () => {
        [...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        )].find((button) => button.textContent === label)?.click();
        await Promise.resolve();
      });
    }

    expect(harness.container.querySelector<HTMLInputElement>(
      "#prompt-queue-each-line",
    )?.checked).toBe(true);
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(submitBatch).toHaveBeenCalledTimes(1);
    const batchArg = submitBatch.mock.calls[0]?.[0];
    expect(batchArg && "items" in batchArg ? batchArg.items.map((item) => item.prompt) : []).toEqual([
      "first scene",
      "second scene",
    ]);
    harness.unmount();
  });

  it("keeps a single workspace with the queue off the primary nav", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    expect(html).toContain(">Studio<");
    expect(html).not.toContain(">Face transfer<");
    expect(html).toContain(">Gallery<");
    expect(html).toContain(">Compare settings<");
    expect(html).not.toContain(">Label<");
    expect(html).not.toContain('aria-current="page">Queue');
  });

  it("places primary navigation in the left rail and keeps health and queue in the top bar", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    const rail = html.slice(
      html.indexOf('class="app-rail"'),
      html.indexOf("</aside>"),
    );
    const bar = html.slice(
      html.indexOf('class="topbar"'),
      html.indexOf("</header>"),
    );
    expect(rail).toContain('class="topnav"');
    expect(bar).toContain('aria-label="Service status"');
    expect(bar).toContain("Show the job queue");
  });

  it("does not reopen a consumed queue image after normal navigation", async () => {
    const output = "/data/imago/job-output/result.jpg";
    const image = {
      id: "image-1",
      revision: "rev-image-1",
      origin: "create" as const,
      path: "result.jpg",
      width: 1024,
      height: 1024,
      format: "jpeg",
      size: 1_000,
      modified_at: "2026-01-01T00:00:31Z",
      urls: {
        image: "/v1/images/image-1",
        thumbnail: "/v1/images/image-1/thumbnail",
        generation_data: "/v1/images/image-1/generation-data",
      },
    };
    vi.spyOn(api, "images").mockResolvedValue({
      images: [],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    const resolve = vi.spyOn(api, "resolveImage").mockResolvedValue({ image });
    vi.spyOn(api, "generationData").mockResolvedValue({});
    const harness = await mount();

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("jobs", {
        event: "succeeded",
        job: {
          id: "0123456789abcdef0123456789abcdef",
          state: "succeeded",
          request: { prompt: "a quiet harbour" },
          attempts: 1,
          created_at: "2026-01-01T00:00:00Z",
          started_at: "2026-01-01T00:00:01Z",
          finished_at: "2026-01-01T00:00:31Z",
          result: { paths: [output] },
          error: null,
          url: "/v1/jobs/0123456789abcdef0123456789abcdef",
        },
        counts: COUNTS,
      });
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".notification__action")
        ?.click();
      await Promise.resolve();
    });
    expect(overlay().querySelector('[role="dialog"]')).not.toBeNull();

    await harness.act(async () => {
      overlay().querySelector<HTMLButtonElement>('[aria-label="Close image detail"]')
        ?.click();
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Create"))?.click();
    });
    await harness.act(async () => {
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Gallery"))?.click();
      await Promise.resolve();
    });

    expect(overlay().querySelector('[role="dialog"]')).toBeNull();
    expect(resolve).toHaveBeenCalledTimes(1);
    harness.unmount();
  });

  it("rebuilds the gallery after an incomplete reconnect replay", async () => {
    window.history.replaceState(null, "", "#gallery");
    const stale = galleryImage("stale", "stale.jpg");
    const current = galleryImage("new", "new.jpg");
    const images = vi.spyOn(api, "images")
      .mockResolvedValueOnce({ images: [stale], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 })
      .mockResolvedValueOnce({ images: [current], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 });
    const harness = await mount();

    expect(harness.container.textContent).toContain("stale.jpg");
    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("hello", {
        status: STATUS,
        resumed: true,
        replay_complete: false,
        last_event_id: 0,
        counts: COUNTS,
      });
      await Promise.resolve();
    });

    expect(images).toHaveBeenCalledTimes(2);
    expect(harness.container.textContent).toContain("new.jpg");
    expect(harness.container.textContent).not.toContain("stale.jpg");
    expect(
      harness.container.querySelector(".status__queue")?.textContent,
    ).toContain("3");
    harness.unmount();
  });

  it("moves an open dialog when another tab deletes its image", async () => {
    window.history.replaceState(null, "", "#gallery");
    const first = galleryImage("first", "first.jpg");
    const second = galleryImage("second", "second.jpg");
    vi.spyOn(api, "images")
      .mockResolvedValueOnce({ images: [first, second], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 })
      .mockResolvedValueOnce({ images: [second], next_cursor: null, total: 0, favorites: 0, max_bulk_ids: 500 });
    vi.spyOn(api, "generationData").mockResolvedValue({});
    const harness = await mount();
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".gallery-card__button")
        ?.click();
    });

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("images", {
        outputs: [],
        count: 0,
        deleted: ["first"],
      });
      await Promise.resolve();
    });

    const dialog = overlay().querySelector('[role="dialog"]');
    expect(dialog).not.toBeNull();
    expect(dialog?.textContent).toContain("second.jpg");
    expect(dialog?.textContent).not.toContain("first.jpg");
    harness.unmount();
  });

  it("fetches one page when remounting after a handled image event", async () => {
    window.history.replaceState(null, "", "#gallery");
    const image = galleryImage("stable", "stable.jpg");
    const images = vi.spyOn(api, "images").mockResolvedValue({
      images: [image],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    const harness = await mount();
    expect(images).toHaveBeenCalledTimes(1);

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("images", {
        outputs: ["/data/imago/job-output/stable.jpg"],
        count: 1,
      });
      await Promise.resolve();
    });
    expect(images).toHaveBeenCalledTimes(2);

    await harness.act(async () => {
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Create"))?.click();
    });
    await harness.act(async () => {
      const navigation = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          ".topnav__item",
        ),
      ];
      navigation.find((item) => item.textContent?.includes("Gallery"))?.click();
      await Promise.resolve();
    });

    const galleryCalls = images.mock.calls.filter(
      (call) => call[3]?.origin !== "create",
    );
    expect(galleryCalls).toHaveLength(2);
    harness.unmount();
  });

  it("shows live rendering cards and starter prompts inside the Studio creation feed", async () => {
    window.history.replaceState(null, "", "#studio");
    vi.spyOn(api, "images").mockResolvedValue({
      images: [],
      next_cursor: null,
      total: 0,
      favorites: 0,
      max_bulk_ids: 500,
    });
    const harness = await mount();

    // Empty workspace collapses the bottom recent strip and offers subtle inline starter chips inside the prompt dock.
    const composer = harness.container.querySelector<HTMLElement>(".composer");
    expect(composer?.dataset.feedEmpty).toBe("true");
    const starter = harness.container.querySelector<HTMLButtonElement>(
      ".prompt-starter",
    );
    expect(starter).not.toBeNull();
    await harness.act(() => starter?.click());
    const prompt = harness.container.querySelector<HTMLTextAreaElement>("#prompt");
    expect(prompt?.value.trim().length).toBeGreaterThan(10);
    // Starter chips disappear as soon as the prompt has content.
    expect(harness.container.querySelector(".prompt-starters")).toBeNull();

    // Active jobs emitted over SSE reveal the bottom recent strip with a live card.
    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("jobs", {
        event: "running",
        job: {
          id: "live-1",
          state: "running",
          attempts: 1,
          created_at: "2026-01-01T00:00:00Z",
          started_at: "2026-01-01T00:00:01Z",
          finished_at: null,
          request: { prompt: "Neon rain alley" },
          result: null,
          error: null,
          url: "/v1/jobs/live-1",
        },
        counts: { ...COUNTS, running: 1 },
      });
      await Promise.resolve();
    });
    expect(composer?.dataset.feedEmpty).toBe("false");
    const liveCard = harness.container.querySelector(".creation-feed__live-card");
    expect(liveCard?.textContent).toContain("Neon rain alley");
    harness.unmount();
  });

  it("does not revisit gallery cards for unrelated status updates", async () => {
    window.history.replaceState(null, "", "#gallery");
    const image = galleryImage("stable", "stable.jpg");
    let pathReads = 0;
    Object.defineProperty(image, "path", {
      configurable: true,
      get() {
        pathReads += 1;
        return "stable.jpg";
      },
    });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [image],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    const harness = await mount();
    const initialReads = pathReads;

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("status", {
        ...STATUS,
        stage: "sampling 13/28",
      });
    });

    expect(pathReads).toBe(initialReads);
    harness.unmount();
  });

  it("loads generation data via urls.generation_data on CreationFeed quick remix", async () => {
    window.history.replaceState(null, "", "#studio");
    const image = galleryImage("feed-remix", "editorial/feed-remix.jpg");
    vi.spyOn(api, "images").mockResolvedValue({
      images: [image],
      next_cursor: null,
      total: 1, favorites: 0, max_bulk_ids: 500,
    });
    const generationData = vi.spyOn(api, "generationData").mockResolvedValue({
      prompt: { positive: "portrait from feed remix", user: "portrait from feed remix" },
      models: { diffusion: "krea2-flux.safetensors" },
      base: { width: 1024, height: 1024, steps: 20, seed: "42", cfg: 1, sampler: "euler", scheduler: "simple" },
    });
    const harness = await mount();

    const quickRemix = harness.container.querySelector<HTMLButtonElement>(
      '.creation-feed__card [aria-label="Remix"]',
    );
    expect(quickRemix).not.toBeNull();

    await harness.act(async () => {
      quickRemix?.click();
      await Promise.resolve();
    });

    expect(generationData).toHaveBeenCalledWith(image.urls.generation_data);
    harness.unmount();
  });

  it("sends embedded image settings back to Studio for remixing", async () => {
    window.history.replaceState(null, "", "#gallery");
    const image = galleryImage("remix", "editorial/remix-me.jpg");
    vi.spyOn(api, "images").mockResolvedValue({
      images: [image],
      next_cursor: null,
      total: 0, favorites: 0, max_bulk_ids: 500,
    });
    vi.spyOn(api, "generationData").mockResolvedValue({
      prompt: {
        positive: "cinematic portrait in a quiet library", user: "cinematic portrait in a quiet library",
        negative: "text, watermark",
      },
      models: { diffusion: "krea2-flux.safetensors" },
      base: {
        width: 1344,
        height: 768,
        steps: 24,
        seed: "18446744073709551615",
        cfg: 1,
        sampler: "er_sde",
        scheduler: "simple",
        negative_guidance: { strength: 0.25, steps: 5 },
      },
    });
    const submit = vi.spyOn(api, "submitJob");
    const harness = await mount();

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".gallery-card__button")
        ?.click();
      await Promise.resolve();
    });
    const remix = overlay().querySelector<HTMLButtonElement>(
      '[aria-label="Remix in Studio"]',
    );
    expect(remix).not.toBeNull();

    await harness.act(async () => {
      remix?.click();
      await Promise.resolve();
    });

    expect(overlay().querySelector('[role="dialog"]')).toBeNull();
    expect(
      harness.container.querySelector<HTMLTextAreaElement>("#prompt")?.value,
    ).toBe("cinematic portrait in a quiet library");
    // The composer has no seed input; a remixed seed is reported instead.
    expect(harness.container.textContent).toContain(
      "Seed 18446744073709551615 restored",
    );
    expect(harness.container.textContent).toContain("Remixing remix-me.jpg");
    expect(
      harness.container.querySelector('[aria-current="page"]')?.textContent,
    ).toContain("Create");
    expect(submit).not.toHaveBeenCalled();
    harness.unmount();
  });
});

describe("queue popover", () => {
  it("opens from the top bar as a non-modal popover, dismisses on outside pointerdown or Escape, and keeps the desktop inspector open", async () => {
    window.history.replaceState(null, "", "#studio");
    const originalMatchMedia = window.matchMedia;
    vi.stubGlobal(
      "matchMedia",
      vi.fn((query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addListener: () => {},
        removeListener: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
        dispatchEvent: () => false,
      })),
    );
    try {
      const harness = await mount();

      expect(harness.container.querySelector(".header-popover")).toBeNull();
      const workbench = () =>
        harness.container.querySelector<HTMLElement>(".composer");
      expect(workbench()?.dataset.inspectorOpen).toBe("true");

      const toggle = harness.container.querySelector<HTMLButtonElement>(
        ".status__queue",
      );
      expect(toggle).not.toBeNull();
      await harness.act(async () => {
        toggle?.click();
      });

      const popover = document.querySelector<HTMLElement>('[role="dialog"]');
      expect(popover).not.toBeNull();
      expect(popover?.classList.contains("header-popover")).toBe(true);
      expect(popover?.getAttribute("aria-modal")).toBe("false");
      expect(popover?.getAttribute("aria-label")).toBe("Jobs");
      expect(popover?.querySelector(".queue-panel")).not.toBeNull();
      expect(toggle?.getAttribute("aria-controls")).toBe(popover?.id);
      expect(document.body.classList.contains("modal-open")).toBe(false);
      expect(workbench()?.dataset.inspectorOpen).toBe("true");

      // Clicking outside closes the popover without dragging focus back to the trigger
      const prompt = harness.container.querySelector<HTMLTextAreaElement>(
        "textarea#prompt",
      );
      await harness.act(async () => {
        prompt?.dispatchEvent(new Event("pointerdown", { bubbles: true }));
      });
      expect(document.querySelector('[role="dialog"]')).toBeNull();

      // Re-open and verify Escape closes and returns focus to the top-bar button
      await harness.act(async () => {
        toggle?.click();
      });
      expect(document.querySelector('[role="dialog"]')).not.toBeNull();

      await harness.act(async () => {
        document.dispatchEvent(
          new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
        );
      });

      expect(document.querySelector('[role="dialog"]')).toBeNull();
      expect(document.activeElement).toBe(toggle);
      harness.unmount();
    } finally {
      window.matchMedia = originalMatchMedia;
    }
  });

  it("stays closed when a prompt is submitted", async () => {
    window.history.replaceState(null, "", "#studio");
    const job: Job = {
      id: "job-1",
      state: "queued",
      request: { prompt: "a quiet harbour at dawn" },
      attempts: 0,
      created_at: "2026-01-01T00:00:00Z",
      started_at: null,
      finished_at: null,
      result: null,
      error: null,
      url: "/v1/jobs/job-1",
    };
    let finishSubmission:
      | ((value: Awaited<ReturnType<typeof api.submitJob>>) => void)
      | undefined;
    const submit = vi.spyOn(api, "submitJob").mockImplementation(
      () => new Promise((resolve) => {
        finishSubmission = resolve;
      }),
    );
    vi.spyOn(api, "recipes").mockResolvedValue({
      recipes: [],
      total: 0,
      default_recipe_id: "default",
      original_recipe_id: "default",
    });
    const harness = await mount();
    const generationNotifications = () => [
      ...harness.container.querySelectorAll(".notification__title"),
    ].map((node) => node.textContent);

    const prompt = harness.container.querySelector<HTMLTextAreaElement>(
      "textarea#prompt",
    );
    expect(prompt).not.toBeNull();
    await harness.act(async () => {
      const setter = Object.getOwnPropertyDescriptor(
        HTMLTextAreaElement.prototype,
        "value",
      )?.set;
      setter?.call(prompt, "a quiet harbour at dawn");
      prompt?.dispatchEvent(new Event("input", { bubbles: true }));
    });

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(".button--generate")
        ?.click();
    });

    expect(submit).toHaveBeenCalledTimes(1);
    const generate = harness.container.querySelector<HTMLButtonElement>(
      ".button--generate",
    );
    expect(generate?.textContent).toContain("Generate");
    expect(generate?.textContent).not.toContain("Submitting");
    expect(generate?.getAttribute("aria-busy")).toBe("true");
    await harness.act(async () => {
      finishSubmission?.({ job });
      await Promise.resolve();
    });
    // The submission already raises a notification, so the drawer must not
    // slide over the composer the reader is still using.
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(document.body.classList.contains("modal-open")).toBe(false);
    expect(document.body.textContent).toContain("Queued for generation");
    expect(generationNotifications()).toEqual(["Queued for generation"]);

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("jobs", {
        event: "running",
        job: {
          ...job,
          state: "running",
          started_at: "2026-01-01T00:00:01Z",
        },
        counts: COUNTS,
      });
    });
    expect(generationNotifications()).toEqual(["Generating"]);
    expect(document.body.textContent).toContain("Generating");
    expect(document.body.textContent).not.toContain("Queued for generation");

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("jobs", {
        event: "succeeded",
        job: {
          ...job,
          state: "succeeded",
          started_at: "2026-01-01T00:00:01Z",
          finished_at: "2026-01-01T00:00:31Z",
          result: { paths: ["/data/imago/job-output/job-1/result.jpg"] },
        },
        counts: COUNTS,
      });
    });
    expect(generationNotifications()).toEqual(["Image ready"]);
    expect(document.body.textContent).toContain("Image ready");
    harness.unmount();
  });

  it("coalesces every image in one comparison into one notification", async () => {
    vi.spyOn(api, "recipes").mockResolvedValue({
      recipes: [],
      total: 0,
      default_recipe_id: "default",
      original_recipe_id: "default",
    });
    const aggregateProgress = [
      { state: "running", completed: 0, total: 2, succeeded: 0, failed: 0 },
      { state: "queued", completed: 1, total: 2, succeeded: 1, failed: 0 },
      { state: "running", completed: 1, total: 2, succeeded: 1, failed: 0 },
      { state: "succeeded", completed: 2, total: 2, succeeded: 2, failed: 0 },
    ] as const;
    let refresh = 0;
    vi.spyOn(api, "comparison").mockImplementation(async () => ({
      run: {
        progress: aggregateProgress[
          Math.min(refresh++, aggregateProgress.length - 1)
        ],
      },
    } as never));
    const harness = await mount();
    const comparisonNotifications = () => [
      ...harness.container.querySelectorAll(".notification__title"),
    ].map((node) => node.textContent);
    const runId = "0123456789abcdef0123456789abcdef";
    const comparisonJob = (id: string, state: Job["state"]): Job => ({
      id,
      state,
      request: {
        prompt: `comparison ${id}`,
        output: {
          subdir: `comparisons/${runId}/case/${id}`,
          format: "webp",
        },
      },
      attempts: 1,
      created_at: "2026-01-01T00:00:00Z",
      started_at: state === "queued" ? null : "2026-01-01T00:00:01Z",
      finished_at: state === "succeeded" ? "2026-01-01T00:00:31Z" : null,
      result: state === "succeeded"
        ? { paths: [`/data/imago/job-output/comparisons/${runId}/${id}.webp`] }
        : null,
      error: null,
      url: `/v1/jobs/${id}`,
    });

    for (const [id, state] of [
      ["comparison-job-1", "running"],
      ["comparison-job-1", "succeeded"],
      ["comparison-job-2", "running"],
      ["comparison-job-2", "succeeded"],
    ] as const) {
      await harness.act(async () => {
        SilentEventSource.instances[0]?.emit("jobs", {
          event: state,
          job: comparisonJob(id, state),
          scope: { kind: "comparison", id: runId },
          counts: COUNTS,
        });
      });
      expect(comparisonNotifications()).toHaveLength(1);
    }

    expect(document.body.textContent).toContain("Comparison ready");
    expect(
      harness.container.querySelector<HTMLButtonElement>(".notification__action")
        ?.textContent,
    ).toContain("Compare");
    harness.unmount();
  });

  it("coalesces burst comparison events into one request plus one refresh", async () => {
    vi.spyOn(api, "recipes").mockResolvedValue({
      recipes: [],
      total: 0,
      default_recipe_id: "default",
      original_recipe_id: "default",
    });
    let resolveFirst!: (value: never) => void;
    const refresh = vi.spyOn(api, "comparison")
      .mockImplementationOnce(
        () => new Promise((resolve) => {
          resolveFirst = resolve;
        }),
      )
      .mockResolvedValue({
        run: {
          progress: {
            state: "running",
            completed: 1,
            total: 20,
            succeeded: 1,
            failed: 0,
          },
        },
      } as never);
    const harness = await mount();
    const runId = "0123456789abcdef0123456789abcdef";
    const job: Job = {
      id: "comparison-job",
      state: "queued",
      request: {
        prompt: "comparison",
        output: {
          subdir: `comparisons/${runId}/case/result`,
          format: "webp",
        },
      },
      attempts: 0,
      created_at: "2026-01-01T00:00:00Z",
      started_at: null,
      finished_at: null,
      result: null,
      error: null,
      url: "/v1/jobs/comparison-job",
    };

    await harness.act(() => {
      for (let index = 0; index < 20; index += 1) {
        SilentEventSource.instances[0]?.emit("jobs", {
          event: "queued",
          job: { ...job, id: `comparison-job-${index}` },
          scope: { kind: "comparison", id: runId },
          counts: COUNTS,
        });
      }
    });
    expect(refresh).toHaveBeenCalledTimes(1);

    await harness.act(async () => {
      resolveFirst({
        run: {
          progress: {
            state: "queued",
            completed: 0,
            total: 20,
            succeeded: 0,
            failed: 0,
          },
        },
      } as never);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(refresh).toHaveBeenCalledTimes(2);
    harness.unmount();
  });

  it("refreshes affected comparison notifications after clearing the queue", async () => {
    vi.spyOn(api, "recipes").mockResolvedValue({
      recipes: [],
      total: 0,
      default_recipe_id: "default",
      original_recipe_id: "default",
    });
    const runId = "0123456789abcdef0123456789abcdef";
    const refresh = vi.spyOn(api, "comparison").mockResolvedValue({
      run: {
        progress: {
          state: "failed",
          completed: 4,
          total: 4,
          succeeded: 0,
          failed: 4,
        },
      },
    } as never);
    const harness = await mount();

    await harness.act(async () => {
      SilentEventSource.instances[0]?.emit("jobs", {
        event: "cleared",
        cleared: 4,
        comparison_ids: [runId],
        counts: { ...COUNTS, queued: 0 },
      });
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(refresh).toHaveBeenCalledWith(runId);
    expect(document.body.textContent).toContain("Comparison incomplete");
    harness.unmount();
  });

  it("locks page scrolling for mobile sheet and modal overlays, but not the desktop queue popover", async () => {
    window.history.replaceState(null, "", "#studio");
    const harness = await mount();

    expect(document.body.classList.contains("modal-open")).toBe(false);

    const toggle = harness.container.querySelector<HTMLButtonElement>(
      ".status__queue",
    );
    await harness.act(async () => {
      toggle?.click();
    });
    expect(document.body.classList.contains("modal-open")).toBe(false);

    await harness.act(async () => {
      toggle?.click();
    });
    expect(document.querySelector(".header-popover-layer")).toBeNull();

    const shortcuts = harness.container.querySelector<HTMLButtonElement>(
      ".rail-shortcuts-btn",
    );
    await harness.act(async () => {
      shortcuts?.click();
    });
    expect(document.body.classList.contains("modal-open")).toBe(true);
    const shortcutsDialog = document.querySelector(".modal--shortcuts");
    expect(shortcutsDialog?.querySelectorAll(".shortcuts-top-grid .shortcuts-group")).toHaveLength(2);
    expect(shortcutsDialog?.querySelectorAll(".shortcuts-subgrid .shortcuts-list")).toHaveLength(2);
    expect(shortcutsDialog?.querySelectorAll(".shortcuts-plus")).toHaveLength(2);

    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.body.classList.contains("modal-open")).toBe(false);
    harness.unmount();

    const originalMatchMedia = window.matchMedia;
    vi.stubGlobal(
      "matchMedia",
      vi.fn((query: string) => ({
        matches: query === "(max-width: 640px)",
        media: query,
        onchange: null,
        addListener: () => {},
        removeListener: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
        dispatchEvent: () => false,
      })),
    );
    try {
      const mobileHarness = await mount();
      const mobileToggle = mobileHarness.container.querySelector<HTMLButtonElement>(
        ".status__queue",
      );
      await mobileHarness.act(async () => {
        mobileToggle?.click();
      });
      expect(document.body.classList.contains("modal-open")).toBe(true);
      expect(
        document.querySelector('[role="dialog"]')?.getAttribute("aria-modal"),
      ).toBe("true");
      await mobileHarness.act(async () => {
        mobileToggle?.click();
      });
      expect(document.body.classList.contains("modal-open")).toBe(false);
      mobileHarness.unmount();
    } finally {
      window.matchMedia = originalMatchMedia;
    }
  });

  it("activates Empty Studio Hero on prompt workflows, enforces Queue/Inspector mutual exclusion, and closes narrow overlay Inspector on Escape", async () => {
    window.history.replaceState(null, "", "#studio");
    vi.spyOn(api, "images").mockResolvedValue({
      images: [],
      next_cursor: null,
      total: 0,
      favorites: 0,
      max_bulk_ids: 500,
    });
    const originalMatchMedia = window.matchMedia;
    vi.stubGlobal(
      "matchMedia",
      vi.fn((query: string) => ({
        matches: query === "(max-width: 1180px)",
        media: query,
        onchange: null,
        addListener: () => {},
        removeListener: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
        dispatchEvent: () => false,
      })),
    );
    try {
      const harness = await mount();

      const workbench = () =>
        harness.container.querySelector<HTMLElement>(".composer");

      // Empty recent strip stays completely hidden (including its topbar toggle).
      expect(workbench()?.dataset.feedEmpty).toBe("true");
      expect(workbench()?.dataset.feedOpen).toBe("true");
      expect(
        harness.container.querySelector<HTMLButtonElement>(
          ".recipe-bar__feed-toggle",
        ),
      ).toBeNull();

      // Once an active job arrives, the strip and its topbar toggle appear and collapse cleanly.
      await harness.act(async () => {
        SilentEventSource.instances[0]?.emit("jobs", {
          event: "running",
          job: {
            id: "toggle-live-1",
            state: "running",
            attempts: 1,
            created_at: "2026-01-01T00:00:00Z",
            started_at: "2026-01-01T00:00:01Z",
            finished_at: null,
            request: { prompt: "Glass atrium" },
            result: null,
            error: null,
            url: "/v1/jobs/toggle-live-1",
          },
          counts: { ...COUNTS, running: 1 },
        });
        await Promise.resolve();
      });
      expect(workbench()?.dataset.feedEmpty).toBe("false");
      const feedToggle = harness.container.querySelector<HTMLButtonElement>(
        ".recipe-bar__feed-toggle",
      );
      expect(feedToggle).not.toBeNull();
      await harness.act(() => feedToggle?.click());
      expect(workbench()?.dataset.feedOpen).toBe("false");
      await harness.act(() => feedToggle?.click());
      expect(workbench()?.dataset.feedOpen).toBe("true");

      // Open Studio Inspector drawer
      const settingsToggle = harness.container.querySelector<HTMLButtonElement>(
        "#inspector-toggle",
      );
      expect(settingsToggle).not.toBeNull();

      await harness.act(() => settingsToggle?.click());
      expect(workbench()?.dataset.inspectorOpen).toBe("true");

      // Rule C: Opening Queue closes narrow overlay Studio Inspector
      const queueToggle = harness.container.querySelector<HTMLButtonElement>(
        ".status__queue",
      );
      await harness.act(() => queueToggle?.click());
      expect(document.querySelector(".header-popover-layer")).not.toBeNull();
      expect(workbench()?.dataset.inspectorOpen).toBe("false");

      // Rule C reverse: Opening Studio Inspector closes Queue
      await harness.act(() => settingsToggle?.click());
      expect(document.querySelector(".header-popover-layer")).toBeNull();
      expect(workbench()?.dataset.inspectorOpen).toBe("true");

      // On narrow viewports (<= 1180px), Escape dismisses the overlay Inspector
      await harness.act(() => {
        window.dispatchEvent(
          new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
        );
      });
      expect(workbench()?.dataset.inspectorOpen).toBe("false");

      // Re-open Inspector and verify backdrop click also dismisses it
      await harness.act(() => settingsToggle?.click());
      expect(workbench()?.dataset.inspectorOpen).toBe("true");
      await harness.act(() => {
        harness.container
          .querySelector<HTMLDivElement>(".composer__rail-backdrop")
          ?.click();
      });
      expect(workbench()?.dataset.inspectorOpen).toBe("false");

      harness.unmount();
    } finally {
      window.matchMedia = originalMatchMedia;
    }
  });
});
