import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../src/lib/api";
import type {
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonRun,
} from "../src/types/api";
import { CompareView } from "../src/views/CompareView";
import { render, type RenderHarness } from "./harness";

const target: ComparisonLoraTarget = {
  id: "characters/girlslike-iu__v1.0.0.safetensors",
  item_id: "iu",
  label: "IU",
  native_label: "李知恩",
  collection_id: "girlslike",
  collection_label: "Characters",
  category: "character",
  description: "Named character adapter.",
  default_strength: 1,
  min_strength: 0,
  max_strength: 1.5,
  recommended_min_strength: 0.8,
  recommended_max_strength: 1.2,
  trigger_words: ["Leejieun"],
  trigger_policy: "required_one",
  sensitive: false,
};

const options: ComparisonOptions = {
  models: ["base.safetensors", "target.safetensors"],
  default_model: "base.safetensors",
  loras: [target],
  prompts: [
    {
      id: "en-contemporary-headshot",
      label: "Contemporary headshot",
      native_label: "现代头像",
      prompt: "A portrait of one adult woman.",
      language: "en",
      people: "one",
      shot: "close",
      framing: "headshot",
      era: "contemporary",
      wardrobe: "clothed",
      sensitive: false,
    },
  ],
  suites: [
    { id: "quick", label: "Quick", description: "Four paired cases." },
    { id: "standard", label: "Standard", description: "Eight paired cases." },
  ],
  sampling_profiles: [
    { id: "fixed", label: "Fixed", description: "One pair." },
    { id: "varied", label: "Varied", description: "Four pairs." },
  ],
};

const run: ComparisonRun = {
  schema: 1,
  id: "0123456789abcdef0123456789abcdef",
  name: "IU · Quick",
  kind: "lora",
  category: "character",
  suite: "quick",
  base_model: "base.safetensors",
  target_model: null,
  target_lora: target,
  include_sensitive: false,
  sampling_profile: "fixed",
  width: 1024,
  height: 1024,
  steps: 8,
  created_at: "2026-01-01T00:00:00Z",
  progress: {
    state: "queued",
    completed: 0,
    total: 2,
    succeeded: 0,
    failed: 0,
  },
  cases: [
    {
      id: "01-en-contemporary-headshot",
      prompt: options.prompts[0],
      seed: "9123456789012345678",
      sampler: "euler",
      scheduler: "beta",
      variants: [
        {
          id: "baseline",
          label: "Baseline",
          model: "base.safetensors",
          loras: [],
          job_id: "11111111111111111111111111111111",
          state: "queued",
          job: null,
          image: null,
        },
        {
          id: "strength-1",
          label: "IU · 1",
          model: "base.safetensors",
          loras: [
            {
              name: target.id,
              strength: 1,
              triggers: ["Leejieun"],
            },
          ],
          job_id: "22222222222222222222222222222222",
          state: "queued",
          job: null,
          image: null,
        },
      ],
    },
  ],
};

async function mount(locale: "en-US" | "zh-CN" = "en-US") {
  const harness = render(
    <CompareView onNotify={vi.fn()} />,
    { locale },
  );
  await harness.act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
  return harness;
}

function button(harness: RenderHarness, text: string) {
  return [...harness.container.querySelectorAll<HTMLButtonElement>("button")]
    .find((item) => item.textContent?.includes(text));
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("CompareView", () => {
  it("starts with a turnkey LoRA workflow and keeps advanced controls collapsed", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
      runs: [],
    });

    const harness = await mount();

    expect(harness.container.querySelector("#comparison-base-model")?.textContent)
      .toContain("base.safetensors");
    expect(harness.container.querySelector("#comparison-target-lora")?.textContent)
      .toContain("IU");
    expect(button(harness, "Queue comparison")?.disabled).toBe(false);
    expect(
      harness.container.querySelector<HTMLDetailsElement>(".comparison-advanced")
        ?.open,
    ).toBe(false);
    expect(harness.container.textContent).toContain(
      "A controlled comparison starts here",
    );
    harness.unmount();
  });

  it("queues the automatic paired WebP evaluation contract", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
      runs: [],
    });
    const create = vi.spyOn(api, "createComparison").mockResolvedValue({ run });
    vi.spyOn(api, "comparison").mockResolvedValue({ run });
    const harness = await mount();

    await harness.act(async () => {
      button(harness, "Queue comparison")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(create).toHaveBeenCalledWith({
      kind: "lora",
      base_model: "base.safetensors",
      target_lora: target.id,
      suite: "quick",
      sampling_profile: "fixed",
      sampler: "euler",
      scheduler: "beta",
      width: 1024,
      height: 1024,
      steps: 8,
      include_sensitive: false,
    });
    expect(harness.container.textContent).toContain("IU · Quick");
    expect(harness.container.textContent).toContain("0/2");
    expect(harness.container.textContent).toContain("Waiting for a slot");
    harness.unmount();
  });

  it("localizes the primary workflow in Chinese", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
      runs: [],
    });

    const harness = await mount("zh-CN");

    expect(harness.container.textContent).toContain("新建对比");
    expect(harness.container.textContent).toContain("李知恩");
    expect(harness.container.textContent).toContain("开始对比");
    harness.unmount();
  });

  it("renders completed catalog results as labelled image links", async () => {
    const completedRun: ComparisonRun = {
      ...run,
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
      cases: [
        {
          ...run.cases[0],
          variants: run.cases[0].variants.map((variant, index) => ({
            ...variant,
            state: "succeeded",
            image: {
              id: `image-${index}`,
              revision: `revision-${index}`,
              origin: "job",
              path: `comparisons/${run.id}/${variant.id}/result.webp`,
              width: 1024,
              height: 1024,
              format: "webp",
              size: 4096,
              modified_at: "2026-01-01T00:01:00Z",
              urls: {
                image: `/v1/images/image-${index}/file`,
                thumbnail: `/v1/images/image-${index}/thumbnail`,
                generation_data: `/v1/images/image-${index}/generation-data`,
              },
            },
          })),
        },
      ],
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
      runs: [
        {
          ...completedRun,
          case_count: 1,
          job_count: 2,
        },
      ],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: completedRun });

    const harness = await mount();
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const result = harness.container.querySelector<HTMLAnchorElement>(
      ".comparison-variant__image",
    );
    expect(result?.getAttribute("href")).toBe("/v1/images/image-0/file");
    expect(result?.querySelector("img")?.getAttribute("alt")).toBe("Baseline");
    harness.unmount();
  });
});
