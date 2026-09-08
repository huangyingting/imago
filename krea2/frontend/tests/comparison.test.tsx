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
  evaluation: {
    status: "profiled",
    profile: {
      id: "character.identity@1",
      label: "Character identity",
      native_label: "角色身份一致性",
      category: "character",
      effect_mode: "identity-triggered",
      protocols: ["quick", "standard", "deep"],
      supports_sensitive: false,
      target_metrics: ["identity_consistency"],
      invariants: ["composition"],
      artifact_checks: ["anatomy"],
      canonical_sampling: {
        sampler: "euler",
        scheduler: "beta",
        steps: 8,
      },
    },
    effect_mode: "identity-triggered",
    trigger_strategy: "selected-one",
    strength_protocol: "recommended-endpoints",
  },
};

const scenario = {
  id: "portrait.contemporary-headshot@1",
  label: "Contemporary headshot",
  native_label: "现代头像",
  prompt: "A portrait of one adult woman.",
  language: "en" as const,
  people: "one" as const,
  shot: "close" as const,
  framing: "headshot" as const,
  era: "contemporary" as const,
  wardrobe: "clothed" as const,
  sensitive: false,
  blueprint: "portrait.person@1",
  components: {
    subject: "subject.adult-woman@1",
    composition: "composition.headshot@1",
  },
  attributes: {
    people: "one",
    framing: "headshot",
  },
  purpose: "Identity detail and facial stability.",
  purpose_zh: "评估身份细节和面部稳定性。",
  checks: ["identity_consistency", "face_integrity"],
};

const options: ComparisonOptions = {
  models: ["base.safetensors", "target.safetensors"],
  default_model: "base.safetensors",
  loras: [target],
  catalog_version: "evaluation-catalog@1",
  scenarios: [scenario],
  profiles: [target.evaluation.profile!],
  protocols: [
    { id: "quick", label: "Quick", native_label: "快速", description: "Four paired cases.", budget: 4 },
    { id: "standard", label: "Standard", native_label: "标准", description: "Eight paired cases.", budget: 8 },
    { id: "deep", label: "Deep", native_label: "深度", description: "Full coverage.", budget: 12 },
  ],
  sampling_profiles: [
    { id: "canonical", label: "Canonical", native_label: "标准", description: "One pair." },
    { id: "robustness", label: "Robustness", native_label: "稳健性", description: "Four pairs." },
  ],
};

const run: ComparisonRun = {
  schema: 1,
  id: "0123456789abcdef0123456789abcdef",
  name: "IU · Quick",
  kind: "lora",
  category: "character",
  suite: "quick",
  protocol: "quick",
  catalog_version: "evaluation-catalog@1",
  profile: target.evaluation.profile,
  effect_mode: "identity-triggered",
  fingerprint: "preview-fingerprint",
  base_model: "base.safetensors",
  target_model: null,
  target_lora: target,
  include_sensitive: false,
  sampling_profile: "canonical",
  width: 1024,
  height: 1024,
  steps: 8,
  render_count: 2,
  pixel_count: 2 * 1024 * 1024,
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
      prompt: scenario,
      purpose: scenario.purpose,
      purpose_zh: scenario.purpose_zh,
      checks: scenario.checks,
      coverage_reason: ["people=one"],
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
const preview = {
  ...run,
  fingerprint: "preview-fingerprint",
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
  await harness.act(async () => {
    await new Promise((resolve) => window.setTimeout(resolve, 120));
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
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });

    const harness = await mount();

    expect(harness.container.querySelector("#comparison-base-model")?.textContent)
      .toContain("base.safetensors");
    expect(harness.container.querySelector("#comparison-target-lora")?.textContent)
      .toContain("IU");
    expect(previewComparison).toHaveBeenCalled();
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
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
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
      protocol: "quick",
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: false,
      preview_fingerprint: "preview-fingerprint",
    });
    expect(harness.container.textContent).toContain("IU · Quick");
    expect(harness.container.textContent).toContain("0/2");
    expect(harness.container.textContent).toContain("Waiting for a slot");
    harness.unmount();
  });

  it("cannot submit a changed draft with an earlier preview", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
      runs: [],
    });
    vi.spyOn(api, "previewComparison").mockImplementation(
      async (payload) => ({
        preview: {
          ...preview,
          width: payload.width ?? 1024,
          height: payload.height ?? 1024,
          fingerprint: `preview-${payload.width ?? 1024}`,
        },
      }),
    );
    const create = vi.spyOn(api, "createComparison")
      .mockResolvedValue({ run });
    const harness = await mount();

    await harness.act(async () => {
      button(harness, "2048")?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      button(harness, "Queue comparison")?.click();
      await Promise.resolve();
    });
    expect(create).not.toHaveBeenCalled();

    await harness.act(async () => {
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    await harness.act(async () => {
      button(harness, "Queue comparison")?.click();
      await Promise.resolve();
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        width: 2048,
        height: 2048,
        preview_fingerprint: "preview-2048",
      }),
    );
    harness.unmount();
  });

  it("localizes the primary workflow in Chinese", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
      runs: [],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });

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
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: completedRun });

    const harness = await mount();
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const result = harness.container.querySelector<HTMLAnchorElement>(
      ".comparison-grid__image",
    );
    expect(result?.getAttribute("href")).toBe("/v1/images/image-0/file");
    expect(result?.querySelector("img")?.getAttribute("alt")).toBe("Baseline");
    expect(harness.container.querySelectorAll(".comparison-grid__cell")).toHaveLength(2);
    expect(harness.container.textContent).toContain(
      "Only the target changes",
    );
    harness.unmount();
  });
});
