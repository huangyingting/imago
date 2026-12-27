import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useState } from "react";

import { ApiError, api, invalidateStudioConfiguration } from "../../src/lib/api";
import type {
  ComparisonEvaluationProfile,
  ComparisonLoraTarget,
  ComparisonModelSampling,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonRun,
  ComparisonTemplate,
} from "../../src/types/api";
import {
  CompareView,
  type ComparisonFocus,
} from "../../src/views/CompareView";
import { COMPOSER_LIMITS } from "../backendFixtures";
import { render, type RenderHarness } from "../harness";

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
  strength_step: 0.05,
  trigger_words: ["Leejieun"],
  trigger_policy: "required_one",
  sensitive: false,
  evaluation: {
    status: "profiled",
    profile: {
      id: "character.identity@1",
      label: "Character identity",
      native_label: "角色身份一致性",
      description: "",
      native_description: "",
      category: "character",
      effect_mode: "identity-triggered",
      protocols: ["quick", "standard", "deep"],
      supports_sensitive: false,
      requires_sensitive: false,
      target_metrics: ["identity_consistency"],
      invariants: ["composition"],
      artifact_checks: ["anatomy"],
      scenario_ids: [
        "portrait.contemporary-headshot@1",
        "material.fabric-detail@1",
      ],
      recommended_scenario_ids: ["portrait.contemporary-headshot@1"],
    },
    effect_mode: "identity-triggered",
    trigger_strategy: "selected-one",
    strength_protocol: "recommended-endpoints",
    prompt_contract: {
      required_concepts: [{ en: "recognizable face", zh: "可辨识面部" }],
    },
  },
};

const detailTarget: ComparisonLoraTarget = {
  ...target,
  id: "controls/detail__v1.0.0.safetensors",
  item_id: "detail",
  label: "Detail",
  native_label: "细节",
  collection_id: "controls",
  collection_label: "Controls",
  category: "image-control",
  description: "Image detail control.",
  default_strength: 0.8,
  min_strength: -1,
  trigger_words: ["detail-control"],
  evaluation: {
    ...target.evaluation,
    prompt_contract: {
      required_concepts: [{ en: "visible texture", zh: "清晰纹理" }],
    },
    profile: {
      ...target.evaluation.profile!,
      id: "image.material-texture@1",
      label: "Material detail",
      native_label: "材质细节",
      category: "image-control",
      recommended_scenario_ids: ["material.fabric-detail@1"],
    },
  },
};

const sensitiveTarget: ComparisonLoraTarget = {
  ...target,
  id: "adult/detail__v1.0.0.safetensors",
  item_id: "adult-detail",
  label: "Adult detail",
  native_label: "成人细节",
  collection_id: "adult",
  collection_label: "Adult",
  category: "human-control",
  sensitive: true,
  evaluation: {
    ...target.evaluation,
    profile: {
      ...target.evaluation.profile!,
      id: "adult.detail@1",
      label: "Adult detail",
      native_label: "成人细节",
      category: "human-control",
      supports_sensitive: true,
      requires_sensitive: true,
    },
  },
};

const noTriggerTarget: ComparisonLoraTarget = {
  ...detailTarget,
  id: "controls/no-trigger__v1.0.0.safetensors",
  item_id: "no-trigger",
  label: "No trigger",
  native_label: "无触发词",
  trigger_words: [],
  trigger_policy: "optional",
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
  time: "day" as const,
  scene: "studio",
  occasion: "portrait",
  viewpoint: "eye-level",
  intensity: "neutral" as const,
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
  evaluation_concepts: ["face identity", "natural skin"],
};

const textureScenario = {
  ...scenario,
  id: "material.fabric-detail@1",
  label: "Fabric detail",
  native_label: "织物细节",
  prompt: "A close view of layered fabric and metal.",
  people: "none" as const,
  attributes: {
    ...scenario.attributes,
    people: "none",
  },
  purpose: "Material texture and edge detail.",
  purpose_zh: "评估材质纹理和边缘细节。",
  checks: ["texture", "edges"],
  evaluation_concepts: ["woven fabric"],
};

function comparisonImage(id: string) {
  return {
    id,
    revision: `${id}-revision`,
    origin: "create" as const,
    path: `comparisons/${run.id}/${id}/result.webp`,
    width: 1024,
    height: 1024,
    format: "webp",
    size: 4096,
    modified_at: "2026-09-16T00:00:00Z",
    urls: {
      image: `/v1/images/${id}/file`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
  };
}

const modelSampling: ComparisonModelSampling = {
  default: { sampler: "euler", scheduler: "beta", steps: 8 },
  samplers: ["euler", "heunpp2"],
  schedulers: ["beta", "simple"],
  robustness: true,
  presets: [
    {
      id: "best-1mp",
      label: "Best at 1 MP",
      native_label: "1 MP 最佳",
      description: "Natural skin and stable geometry.",
      native_description: "皮肤自然，结构稳定。",
      sampler: "heunpp2",
      scheduler: "simple",
      size: 1024,
    },
    {
      id: "best-with-loras",
      label: "Best with LoRAs",
      native_label: "叠加 LoRA 最佳",
      description: "Strong natural detail.",
      native_description: "细节自然。",
      sampler: "exp_heun_2_x0",
      scheduler: "sgm_uniform",
      size: 2048,
    },
  ],
};

const options: ComparisonOptions = {
  models: ["base.safetensors", "target.safetensors"],
  default_model: "base.safetensors",
  loras: [target],
  catalog_version: "evaluation-catalog@1",
  scenarios: [scenario, textureScenario],
  profiles: [target.evaluation.profile!],
  templates: [
    {
      ...target.evaluation.profile!,
      id: "template.visual-content@1",
      description: "People, clothing, mechanical objects, motion, and complex-scene retention.",
      native_description: "用人物、服装、机械物体、动作和复杂场景，检查画面效果以及原内容是否被改坏。",
      label: "Visual effect and content retention",
      native_label: "画面效果与内容保持",
      category: "suite",
      effect_mode: "configuration-comparison",
      scenario_count: 1,
      budgets: { quick: 1, standard: 1, deep: 1 },
    },
  ],
  limits: {
    max_lora_stack: 4,
    max_configurations: 8,
    max_renders: 64,
    max_pixels: 128 * 1024 * 1024,
    max_sweep_strengths: 12,
    max_sweep_batches: 4,
    max_suite_seed_batches: 4,
    max_steps: COMPOSER_LIMITS.max_steps,
    sizes: [1024, 2048],
    trigger_isolation_variants: 3,
  },
  protocols: [
    { id: "quick", label: "Quick", native_label: "快速", description: "Four paired cases.", budget: 4 },
    { id: "standard", label: "Standard", native_label: "标准", description: "Eight paired cases.", budget: 8 },
    { id: "deep", label: "Deep", native_label: "深度", description: "Full coverage.", budget: 12 },
  ],
  sampling_profiles: [
    { id: "canonical", label: "Canonical", native_label: "标准", description: "One pair." },
    { id: "robustness", label: "Robustness", native_label: "稳健性", description: "Four pairs." },
  ],
  model_sampling: {
    "base.safetensors": modelSampling,
    "target.safetensors": modelSampling,
  },
  review: {
    schema: 1,
    decisions: ["a", "b", "same"],
    overall: ["candidate", "hold", "reject"],
    defect_tags: [
      "anatomy",
      "artifacts",
      "composition",
      "content-loss",
      "identity",
      "lighting",
      "other",
      "prompt-adherence",
      "style",
      "texture",
      "trigger-leakage",
      "wardrobe",
    ],
    hard_failure_defect_tags: [
      "anatomy",
      "artifacts",
      "content-loss",
      "identity",
      "prompt-adherence",
      "trigger-leakage",
    ],
    max_case_note: 2_000,
    max_note: 4_000,
  },
};

const run: ComparisonRun = {
  schema: 3,
  id: "0123456789abcdef0123456789abcdef",
  name: "IU · Quick",
  kind: "suite",
  protocol: "quick",
  catalog_version: "evaluation-catalog@1",
  profile: target.evaluation.profile,
  effect_mode: "identity-triggered",
  fingerprint: "preview-fingerprint",
  base_model: "base.safetensors",
  base_loras: [],
  target_model: "base.safetensors",
  target_loras: [{ ...target, strengths: [0.8, 1.2] }],
  template_id: "template.visual-content@1",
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
  // The service sends every run with its review, empty until one is saved.
  review: {
    schema: 1,
    run_id: "0123456789abcdef0123456789abcdef",
    revision: 0,
    updated_at: "",
    blind: false,
    cases: {},
    overall: null,
    notes: "",
  },
  review_summary: {
    reviewed_cases: 0,
    unreviewed_cases: 1,
    completed_cases: 0,
    remaining_cases: 1,
    total_cases: 1,
    decision_counts: { a: 0, b: 0, same: 0 },
    defect_count: 0,
    defect_case_count: 0,
    defect_counts: {},
    hard_failure_count: 0,
    hard_failure_case_count: 0,
    hard_failure_defect_tags: options.review.hard_failure_defect_tags,
    overall: null,
    updated_at: "",
    revision: 0,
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
const poseTemplateProfile: ComparisonEvaluationProfile = {
  ...target.evaluation.profile!,
  id: "template.chinese-woman-poses@1",
  description: "One adult Chinese woman across 32 intimate poses, including body and contact accuracy.",
  native_description: "用同一名成年中国女性测试 32 种成人姿势中的人数、肢体和接触位置。",
  label: "Adult Chinese woman · 32 intimate poses",
  native_label: "成年中国女性 · 32 种成人姿势",
  category: "template",
  effect_mode: "configuration-comparison",
  protocols: ["quick", "standard", "deep"],
  supports_sensitive: true,
  requires_sensitive: true,
  target_metrics: [
    "pose-adherence",
    "adult-anatomy",
    "identity-consistency",
  ],
};
const poseTemplatePreview = {
  ...preview,
  name: "Adult Chinese woman · 32 intimate poses",
  kind: "suite",
  protocol: "deep",
  profile: poseTemplateProfile,
  base_loras: [],
  target_model: "target.safetensors",
  target_loras: [],
  template_id: "template.chinese-woman-poses@1",
  include_sensitive: true,
  render_count: 32,
  pixel_count: 32 * 1024 * 1024,
  cases: Array.from({ length: 32 }, (_, index) => ({
    ...preview.cases[0],
    id: `pose-${String(index + 1).padStart(2, "0")}`,
    prompt: {
      ...preview.cases[0]!.prompt,
      id: `pose-${String(index + 1).padStart(2, "0")}`,
      label: `Pose ${index + 1}`,
      native_label: `姿势 ${index + 1}`,
      prompt: "The same 35-year-old adult Chinese woman.",
      sensitive: true,
    },
    seed: index + 1,
    variants: [{
      ...preview.cases[0]!.variants[0],
      id: "baseline",
      label: "Baseline",
      loras: [],
    }],
  })),
} as ComparisonPlan;

const expressionTemplateProfile: ComparisonEvaluationProfile = {
  ...target.evaluation.profile!,
  id: "template.human-expressions@1",
  description: "The same face across 32 observable expressions, from subtle social cues to intense emotion.",
  native_description: "用同一张脸测试 32 种可观察表情，覆盖细微社交信号到强烈情绪，并检查身份与面部结构是否稳定。",
  label: "Human facial expressions · 32",
  native_label: "人类面部表情 · 32 种",
  category: "template",
  effect_mode: "configuration-comparison",
  protocols: ["quick", "standard", "deep"],
  supports_sensitive: false,
  requires_sensitive: false,
  target_metrics: [
    "expression-adherence",
    "expression-separation",
    "facial-anatomy",
    "identity-consistency",
  ],
};

const intimateExpressionTemplateProfile: ComparisonEvaluationProfile = {
  ...expressionTemplateProfile,
  id: "template.adult-intimate-expressions@1",
  description: "One clearly adult face across 32 stages of flirtation, desire, arousal, pleasure, climax, and afterglow.",
  native_description: "用同一张明确成年人的脸测试 32 种亲密表情，覆盖调情、欲望、性兴奋、快感、高潮和余韵。",
  label: "Adult intimate expressions · 32",
  native_label: "成年亲密表情 · 32 种",
  supports_sensitive: true,
  requires_sensitive: true,
  target_metrics: [
    "expression-adherence",
    "arousal-progression",
    "climax-legibility",
    "facial-anatomy",
    "identity-consistency",
  ],
};

async function mount(
  locale: "en-US" | "zh-CN" = "en-US",
  focus?: ComparisonFocus,
  onNotify = vi.fn(),
) {
  const harness = render(
    <CompareView onNotify={onNotify} focus={focus} />,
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
  return [
    ...harness.container.querySelectorAll<HTMLButtonElement>("button"),
  ].find((item) => item.textContent?.includes(text))
    ?? [...document.querySelectorAll<HTMLButtonElement>("button")]
      .find((item) => item.textContent?.includes(text));
}

async function openReview(harness: RenderHarness) {
  const reviewSwitch = harness.container.querySelector<HTMLButtonElement>(
    ".comparison-review-switch",
  );
  expect(reviewSwitch).not.toBeNull();
  if (reviewSwitch?.getAttribute("aria-checked") !== "true") {
    await harness.act(async () => reviewSwitch?.click());
  }
  expect(reviewSwitch?.getAttribute("aria-checked")).toBe("true");
  const panel = harness.container.querySelector<HTMLElement>(
    ".comparison-review",
  );
  expect(panel).not.toBeNull();
  return panel!;
}

function setNativeValue(node: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(
    HTMLInputElement.prototype,
    "value",
  )?.set;
  setter?.call(node, value);
  node.dispatchEvent(new Event("input", { bubbles: true }));
}

function setNativeTextAreaValue(node: HTMLTextAreaElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(
    HTMLTextAreaElement.prototype,
    "value",
  )?.set;
  setter?.call(node, value);
  node.dispatchEvent(new Event("input", { bubbles: true }));
}

async function openControls(harness: RenderHarness, text = "New") {
  await harness.act(async () => {
    harness.container.querySelector<HTMLButtonElement>(
      'button[aria-label="Open comparison sidebar"]',
    )?.click();
  });
  await harness.act(async () => {
    [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        '[role="tab"]',
      ),
    ].find((item) => item.textContent?.includes(text))?.click();
  });
}

beforeEach(() => {
  window.localStorage.removeItem("imago-studio:selected-comparison");
  vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({ options });
});

afterEach(() => {
  window.localStorage.removeItem("imago-studio:selected-comparison");
  invalidateStudioConfiguration();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("CompareView", () => {
  it("retries the index after its initial request fails", async () => {
    window.localStorage.setItem(
      "imago-studio:selected-comparison",
      run.id,
    );
    const completedRun: ComparisonRun = {
      ...run,
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
    };
    const index = vi.spyOn(api, "comparisons")
      .mockRejectedValueOnce(new Error("temporary network failure"))
      .mockResolvedValue({
        runs: [{ ...completedRun, case_count: 1, job_count: 2 }],
      });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: completedRun });

    const harness = await mount();
    expect(harness.container.textContent).toContain(
      "Comparisons are unavailable",
    );

    await harness.act(async () => {
      button(harness, "Try again")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(index).toHaveBeenCalledTimes(2);
    expect(harness.container.textContent).toContain(completedRun.name);
    harness.unmount();
  });

  it("retries a selected comparison after a transient detail failure", async () => {
    const completedRun: ComparisonRun = {
      ...run,
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...completedRun, case_count: 1, job_count: 2 }],
    });
    const detail = vi.spyOn(api, "comparison")
      .mockRejectedValueOnce(new Error("temporary network failure"))
      .mockResolvedValue({ run: completedRun });

    const harness = await mount();
    expect(harness.container.textContent).toContain(
      "Comparisons are unavailable",
    );

    await harness.act(async () => {
      button(harness, "Try again")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(detail).toHaveBeenCalledTimes(2);
    expect(harness.container.textContent).toContain(completedRun.name);
    expect(harness.container.textContent).not.toContain(
      "Comparisons are unavailable",
    );
    harness.unmount();
  });

  it("starts in a compact template workflow with independent panes", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });

    const harness = await mount();
    expect(
      harness.container.querySelector("#comparison-panel-new h2"),
    ).toBeNull();

    expect(harness.container.querySelector(".comparison-sidebar")).not.toBeNull();
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(harness.container.querySelector("#comparison-baseline-model")?.textContent)
      .toContain("base.safetensors");
    expect(harness.container.querySelector("#comparison-candidate-model")?.textContent)
      .toContain("target.safetensors");
    expect(
      harness.container.querySelector(".comparison-workflow-picker")
        ?.textContent,
    ).toContain("Template matrix");
    expect(
      harness.container.querySelector(
        '.comparison-workflow-picker [aria-pressed="true"]',
      )?.textContent,
    ).toContain("Template matrix");
    expect(button(harness, "Run")?.disabled).toBe(false);
    expect(previewComparison).toHaveBeenCalledWith(
      {
        kind: "suite",
        configurations: [{ model: "base.safetensors", loras: [] }, { model: "target.safetensors", loras: [] }],
        template_id: "template.visual-content@1",
        protocol: "quick",
        seed_batches: 1,
        sampling_profile: "canonical",
        width: 1024,
        height: 1024,
        include_sensitive: false,
      },
      expect.any(AbortSignal),
    );
    expect(
      harness.container.querySelectorAll(
        'button[aria-label="Add LoRA"]',
      ),
    ).toHaveLength(2);
    expect(
      harness.container.querySelector(".comparison-sidebar")
        ?.getAttribute("data-scroll-region"),
    ).toBe("sidebar");
    expect(
      harness.container.querySelector(".comparison__results-body")
        ?.getAttribute("data-scroll-region"),
    ).toBe("results");
    expect(
      harness.container.querySelector(".comparison__toolbar")?.parentElement,
    ).toBe(harness.container.querySelector(".comparison__results"));
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        '.comparison__toolbar-actions button[aria-label="Close comparison sidebar"]',
      ),
    ).not.toBeNull();
    expect(
      harness.container.querySelector<HTMLDetailsElement>(".comparison-advanced")
        ?.open,
    ).toBe(false);
    expect(
      harness.container.querySelector<HTMLInputElement>(
        "#comparison-suite-seed-batches",
      )?.max,
    ).toBe("4");
    const planDetails = harness.container.querySelector<HTMLDetailsElement>(
      ".comparison-profile__details",
    );
    expect(planDetails?.textContent).toContain("Plan details");
    expect(planDetails?.textContent).toContain("IU 0.8 / 1.2");
    expect(
      harness.container.querySelectorAll(".comparison-planner .field__info")
        .length,
    ).toBeGreaterThan(3);
    expect(harness.container.querySelector("[title]")).toBeNull();
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Close comparison sidebar"]',
      )?.click();
    });
    expect(harness.container.querySelector(".comparison-sidebar")).toBeNull();
    await openControls(harness);
    expect(harness.container.querySelector(".comparison-sidebar")).not.toBeNull();
    expect(harness.container.textContent).toContain(
      "Start a comparison",
    );
    const selectedTab = harness.container.querySelector<HTMLButtonElement>(
      '[role="tab"][aria-selected="true"]',
    )!;
    await harness.act(() => {
      selectedTab.focus();
      selectedTab.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(harness.container.querySelector(".comparison-sidebar")).toBeNull();
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Open comparison sidebar",
    );
    harness.unmount();
  });

  it("builds one-to-N configuration matrices", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });

    const harness = await mount();
    expect(
      harness.container.querySelector(
        ".comparison-configuration-count output",
      )?.textContent,
    ).toBe("2");
    expect(harness.container.textContent).toContain("Configuration comparison");
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Add configuration"]',
      )?.click();
    });

    expect(harness.container.textContent).toContain("Configuration C");
    expect(harness.container.textContent).toContain(
      "Every configuration must use a unique model and LoRA stack.",
    );
    expect(button(harness, "Run")?.disabled).toBe(true);

    const addLoraButtons = [
      ...harness.container.querySelectorAll<HTMLButtonElement>(
        'button[aria-label="Add LoRA"]',
      ),
    ];
    await harness.act(async () => {
      addLoraButtons.at(-1)?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(previewComparison.mock.calls.at(-1)?.[0]).toEqual({
      kind: "suite",
      configurations: [
        { model: "base.safetensors", loras: [] },
        { model: "target.safetensors", loras: [] },
        {
          model: "base.safetensors",
          loras: [{ id: target.id, strength: 1 }],
        },
      ],
      template_id: "template.visual-content@1",
      protocol: "quick",
      seed_batches: 1,
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: false,
    });
    expect(harness.container.textContent).toContain("3 / 64 renders");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Remove configuration C"]',
      )?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    expect(previewComparison.mock.calls.at(-1)?.[0]).toEqual(
      expect.objectContaining({
        configurations: [
          { model: "base.safetensors", loras: [] },
          { model: "target.safetensors", loras: [] },
        ],
      }),
    );

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Remove last configuration"]',
      )?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    expect(
      harness.container.querySelector(
        ".comparison-configuration-count output",
      )?.textContent,
    ).toBe("1");
    expect(harness.container.textContent).toContain("Capability configuration");
    expect(harness.container.textContent).toContain("Capability evaluation");
    expect(harness.container.textContent).not.toContain(
      "Require one meaningful change",
    );
    expect(previewComparison.mock.calls.at(-1)?.[0]).toEqual({
      kind: "suite",
      configurations: [{ model: "base.safetensors", loras: [] }],
      template_id: "template.visual-content@1",
      protocol: "quick",
      seed_batches: 1,
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: false,
    });
    expect(harness.container.textContent).toContain("1 / 64 renders");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Add configuration"]',
      )?.click();
    });
    expect(
      harness.container.querySelector(
        'button[aria-label="Remove configuration B"]',
      ),
    ).not.toBeNull();
    harness.unmount();
  });

  it("applies tested sampling presets to preview sampling and size", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });
    const harness = await mount();

    await harness.act(async () => {
      harness.container.querySelector<HTMLElement>(
        ".comparison-advanced > summary",
      )?.click();
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLInputElement>(
        ".comparison-advanced input[type='checkbox']",
      )?.click();
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-sampling-preset",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("Best with LoRAs"))
        ?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(previewComparison).toHaveBeenLastCalledWith(
      expect.objectContaining({
        sampler: "exp_heun_2_x0",
        scheduler: "sgm_uniform",
        width: 2048,
        height: 2048,
      }),
      expect.any(AbortSignal),
    );

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-sampling-preset",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("Best at 1 MP"))
        ?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(previewComparison).toHaveBeenLastCalledWith(
      expect.objectContaining({
        sampler: "heunpp2",
        scheduler: "simple",
        width: 1024,
        height: 1024,
      }),
      expect.any(AbortSignal),
    );
    harness.unmount();
  });

  it("requests strict single-variable attribution and explains rejection", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockImplementation(async (payload) => {
        if (payload.kind === "suite" && payload.strict_attribution) {
          throw new ApiError(
            "Exactly one meaningful configuration change is required.",
            { status: 400, code: "strict_attribution_failed" },
          );
        }
        return { preview };
      });
    const harness = await mount();
    const toggle = harness.container.querySelector<HTMLInputElement>(
      ".comparison-strict-attribution input",
    )!;

    expect(toggle.checked).toBe(false);
    await harness.act(async () => {
      toggle.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(toggle.checked).toBe(true);
    expect(harness.container.textContent).toContain("Strict attribution is on");
    expect(harness.container.textContent).toContain(
      "Preview must find exactly one meaningful change.",
    );
    expect(previewComparison).toHaveBeenLastCalledWith(
      expect.objectContaining({
        kind: "suite",
        strict_attribution: true,
      }),
      expect.any(AbortSignal),
    );
    expect(harness.container.textContent).toContain(
      "Exactly one meaningful configuration change is required.",
    );
    expect(button(harness, "Run")?.disabled).toBe(true);
    harness.unmount();
  });

  it("queues a template matrix with matched render settings", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    let finishCreation:
      | ((value: Awaited<ReturnType<typeof api.createComparison>>) => void)
      | undefined;
    const create = vi.spyOn(api, "createComparison").mockImplementation(
      () => new Promise((resolve) => {
        finishCreation = resolve;
      }),
    );
    vi.spyOn(api, "comparison").mockResolvedValue({ run });
    const harness = await mount();
    await openControls(harness);

    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
    });
    const queue = button(harness, "Run");
    expect(queue?.textContent).not.toContain("Queuing");
    expect(queue?.getAttribute("aria-busy")).toBe("true");
    await harness.act(async () => {
      finishCreation?.({ run });
      await Promise.resolve();
      await new Promise((resolve) => window.setTimeout(resolve, 0));
    });

    expect(create).toHaveBeenCalledWith({
      kind: "suite",
      configurations: [{ model: "base.safetensors", loras: [] }, { model: "target.safetensors", loras: [] }],
      template_id: "template.visual-content@1",
      protocol: "quick",
      seed_batches: 1,
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: false,
      preview_fingerprint: "preview-fingerprint",
    });
    expect(harness.container.textContent).toContain("IU · Quick");
    expect(harness.container.textContent).toContain("0/2");
    expect(harness.container.textContent).toContain("Waiting for a slot");
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    harness.unmount();
  });

  it("queues model-only configurations without LoRA targets", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });
    const modelRun: ComparisonRun = {
      ...run,
      kind: "suite",
      base_loras: [],
      target_model: "target.safetensors",
      target_loras: [],
      template_id: "template.visual-content@1",
    };
    const create = vi.spyOn(api, "createComparison").mockResolvedValue({
      run: modelRun,
    });
    vi.spyOn(api, "comparison").mockResolvedValue({
      run: modelRun,
    });
    const harness = await mount();

    expect(harness.container.querySelector("#comparison-candidate-model")?.textContent)
      .toContain("target.safetensors");
    expect(previewComparison.mock.calls.at(-1)?.[0]).toEqual({
      kind: "suite",
      configurations: [{ model: "base.safetensors", loras: [] }, { model: "target.safetensors", loras: [] }],
      template_id: "template.visual-content@1",
      protocol: "quick",
      seed_batches: 1,
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: false,
    });

    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(create).toHaveBeenCalledWith({
      kind: "suite",
      configurations: [{ model: "base.safetensors", loras: [] }, { model: "target.safetensors", loras: [] }],
      template_id: "template.visual-content@1",
      protocol: "quick",
      seed_batches: 1,
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: false,
      preview_fingerprint: "preview-fingerprint",
    });
    harness.unmount();
  });

  it("queues the 32-pose template for two arbitrary configurations", async () => {
    const poseTemplate: ComparisonTemplate = {
      ...poseTemplateProfile,
      id: "template.chinese-woman-poses@1",
      category: "suite",
      effect_mode: "configuration-comparison",
      protocols: ["quick", "standard", "deep"],
      scenario_count: 32,
      budgets: { quick: 8, standard: 16, deep: 32 },
    };
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        profiles: [...options.profiles, poseTemplateProfile],
        templates: [...options.templates, poseTemplate],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({
        preview: {
          ...poseTemplatePreview,
          kind: "suite",
          target_model: "target.safetensors",
          template_id: poseTemplate.id,
          render_count: 64,
          pixel_count: 64 * 1024 * 1024,
        },
      });
    const poseRun: ComparisonRun = {
      ...run,
      name: poseTemplatePreview.name,
      kind: "suite",
      protocol: "deep",
      profile: poseTemplateProfile,
      base_loras: [],
      target_model: "target.safetensors",
      target_loras: [],
      template_id: poseTemplate.id,
      include_sensitive: true,
      render_count: 64,
      pixel_count: 64 * 1024 * 1024,
    };
    const create = vi.spyOn(api, "createComparison").mockResolvedValue({
      run: poseRun,
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: poseRun });
    const harness = await mount();

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-template",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("Chinese woman"))
        ?.click();
      button(harness, "Deep")?.click();
    });

    expect(harness.container.textContent).toContain(
      "adult Chinese woman across 32 intimate poses",
    );
    expect(harness.container.querySelector("#comparison-candidate-model"))
      .not.toBeNull();
    const adultToggle = [...harness.container.querySelectorAll("label")]
      .find((item) => item.textContent?.includes(
        "Adult-content confirmation required",
      ))
      ?.querySelector<HTMLInputElement>('input[type="checkbox"]');
    expect(adultToggle?.checked).toBe(false);
    expect(button(harness, "Run")?.disabled).toBe(true);

    await harness.act(async () => {
      adultToggle?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(previewComparison).toHaveBeenLastCalledWith(
      {
        kind: "suite",
        configurations: [{ model: "base.safetensors", loras: [] }, { model: "target.safetensors", loras: [] }],
        template_id: poseTemplate.id,
        protocol: "deep",
        seed_batches: 1,
        sampling_profile: "canonical",
        width: 1024,
        height: 1024,
        include_sensitive: true,
      },
      expect.any(AbortSignal),
    );
    expect(harness.container.textContent).toContain("64 renders");
    expect(adultToggle?.checked).toBe(true);
    expect(button(harness, "Run")?.disabled).toBe(false);

    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(create).toHaveBeenCalledWith({
      kind: "suite",
      configurations: [{ model: "base.safetensors", loras: [] }, { model: "target.safetensors", loras: [] }],
      template_id: poseTemplate.id,
      protocol: "deep",
      seed_batches: 1,
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: true,
      preview_fingerprint: "preview-fingerprint",
    });
    harness.unmount();
  });

  it("localizes the 32-pose template in Chinese", async () => {
    const poseTemplate: ComparisonTemplate = {
      ...poseTemplateProfile,
      id: "template.chinese-woman-poses@1",
      category: "suite",
      effect_mode: "configuration-comparison",
      protocols: ["quick", "standard", "deep"],
      scenario_count: 32,
      budgets: { quick: 8, standard: 16, deep: 32 },
    };
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        profiles: [...options.profiles, poseTemplateProfile],
        templates: [...options.templates, poseTemplate],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    const harness = await mount("zh-CN");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-template",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("32 种成人姿势"))
        ?.click();
    });
    expect(harness.container.textContent).toContain(
      "同一名成年中国女性测试 32 种成人姿势",
    );
    harness.unmount();
  });

  it("explains the 32-expression template in Chinese", async () => {
    const expressionTemplate: ComparisonTemplate = {
      ...expressionTemplateProfile,
      category: "suite",
      scenario_count: 32,
      budgets: { quick: 8, standard: 16, deep: 32 },
    };
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        profiles: [...options.profiles, expressionTemplateProfile],
        templates: [...options.templates, expressionTemplate],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    const harness = await mount("zh-CN");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-template",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("人类面部表情"))
        ?.click();
    });
    expect(harness.container.textContent).toContain(
      "用同一张脸测试 32 种可观察表情",
    );
    expect(harness.container.textContent).toContain("全面32");
    harness.unmount();
  });

  it("marks the 32 intimate-expression template as adult-only", async () => {
    const intimateExpressionTemplate: ComparisonTemplate = {
      ...intimateExpressionTemplateProfile,
      category: "suite",
      scenario_count: 32,
      budgets: { quick: 8, standard: 16, deep: 32 },
    };
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        profiles: [...options.profiles, intimateExpressionTemplateProfile],
        templates: [...options.templates, intimateExpressionTemplate],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    const harness = await mount("zh-CN");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-template",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("成年亲密表情"))
        ?.click();
    });
    expect(harness.container.textContent).toContain(
      "覆盖调情、欲望、性兴奋、快感、高潮和余韵",
    );
    const adultToggle = [...harness.container.querySelectorAll("label")]
      .find((item) => item.textContent?.includes("成人内容确认"))
      ?.querySelector<HTMLInputElement>('input[type="checkbox"]');
    expect(adultToggle?.checked).toBe(false);
    expect(button(harness, "开始生成")?.disabled).toBe(true);
    harness.unmount();
  });

  it("explains the people and character template in plain Chinese", async () => {
    const peopleTemplate: ComparisonTemplate = {
      ...target.evaluation.profile!,
      id: "template.people-consistency@1",
      description: "Faces, age, hair, full bodies, and multi-person consistency.",
      native_description: "检查面部、年龄、发型、全身、双人和多人场景中的人物是否稳定。",
      label: "People and character consistency",
      native_label: "人物与角色稳定性",
      category: "suite",
      effect_mode: "configuration-comparison",
      protocols: ["quick", "standard", "deep"],
      scenario_count: 12,
      budgets: { quick: 4, standard: 8, deep: 12 },
    };
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        templates: [...options.templates, peopleTemplate],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    const harness = await mount("zh-CN");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-template",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("人物与角色稳定性"))
        ?.click();
    });

    expect(harness.container.textContent).toContain(
      "检查面部、年龄、发型、全身、双人和多人场景中的人物是否稳定",
    );
    harness.unmount();
  });

  it("queues an ordered LoRA stack with per-member strengths", async () => {
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        loras: [target, detailTarget],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const create = vi.spyOn(api, "createComparison").mockResolvedValue({ run });
    vi.spyOn(api, "comparison").mockResolvedValue({ run });
    const harness = await mount();
    await openControls(harness);

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        '#comparison-candidate [aria-label="Add LoRA"]',
      )?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        '#comparison-candidate [aria-label="Add LoRA"]',
      )?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(document.querySelectorAll(".comparison-stack__member")).toHaveLength(2);
    const firstMemberLabel = document.querySelector<HTMLElement>(
      ".comparison-stack__member strong",
    );
    expect(firstMemberLabel?.textContent).toBe("IU");
    expect(firstMemberLabel?.getAttribute("title")).toBeNull();
    await harness.act(async () => {
      firstMemberLabel?.dispatchEvent(
        new Event("pointerover", { bubbles: true }),
      );
      await new Promise((resolve) => window.setTimeout(resolve, 180));
    });
    expect(document.querySelector(".tooltip")?.textContent).toBe("IU");
    await harness.act(() => {
      document.body.dispatchEvent(new Event("pointermove", { bubbles: true }));
    });
    expect(
      document.querySelector<HTMLInputElement>(
        'input[aria-label="Strength for Detail"]',
      )?.value,
    ).toBe("0.8");

    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(create).toHaveBeenCalledWith({
      kind: "suite",
      configurations: [
        { model: "base.safetensors", loras: [] },
        {
          model: "target.safetensors",
          loras: [
            { id: target.id, strength: 1 },
            { id: detailTarget.id, strength: 0.8 },
          ],
        },
      ],
      template_id: "template.visual-content@1",
      protocol: "quick",
      seed_batches: 1,
      sampling_profile: "canonical",
      width: 1024,
      height: 1024,
      include_sensitive: false,
      preview_fingerprint: "preview-fingerprint",
    });
    harness.unmount();
  });

  it("queues a matched-seed LoRA strength sweep", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({
      preview: {
        ...preview,
        kind: "sweep",
        target_model: "base.safetensors",
        sweep: {
          lora_id: target.id,
          strengths: [0, 0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2],
          strength_start: 0.8,
          strength_end: 1.2,
          strength_step: 0.05,
          seed_batches: 1,
          prompt_source: "scenario",
          scenario_id: scenario.id,
          prompt: null,
        },
        fingerprint: "sweep-fingerprint",
      },
    });
    const create = vi.spyOn(api, "createComparison").mockResolvedValue({
      run,
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run });
    const harness = await mount();

    await harness.act(async () => {
      button(harness, "Strength sweep")?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(button(harness, "Strength sweep")?.getAttribute("aria-pressed"))
      .toBe("true");
    expect(harness.container.textContent).toContain("Off · 0");
    expect(harness.container.textContent).toContain("10 / 64 renders");
    expect(api.previewComparison).toHaveBeenLastCalledWith(
      {
        kind: "sweep",
        base_model: "base.safetensors",
        base_loras: [],
        sweep_lora: target.id,
        sweep_mode: "strength",
        scenario_ids: [scenario.id],
        strength_start: 0.8,
        strength_end: 1.2,
        strength_step: 0.05,
        seed_batches: 1,
        sampling_profile: "canonical",
        width: 1024,
        height: 1024,
        include_sensitive: false,
      },
      expect.any(AbortSignal),
    );

    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: "sweep",
        sweep_lora: target.id,
        strength_start: 0.8,
        strength_end: 1.2,
        strength_step: 0.05,
        seed_batches: 1,
        preview_fingerprint: "sweep-fingerprint",
      }),
    );
    harness.unmount();
  });

  it("recommends compatible prompts and queues trigger isolation", async () => {
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        loras: [target, detailTarget],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    vi.spyOn(api, "previewComparison").mockResolvedValue({
      preview: {
        ...preview,
        kind: "sweep",
        fingerprint: "trigger-fingerprint",
      },
    });
    const create = vi.spyOn(api, "createComparison").mockResolvedValue({ run });
    vi.spyOn(api, "comparison").mockResolvedValue({ run });
    const harness = await mount();

    await harness.act(async () => {
      button(harness, "Strength sweep")?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    expect(harness.container.textContent).toContain("recognizable face");
    expect(harness.container.textContent).toContain("face identity");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-sweep-lora",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("Detail"))
        ?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(
      harness.container.querySelector("#comparison-sweep-scenario")?.textContent,
    ).toContain("Fabric detail");
    expect(harness.container.textContent).toContain("visible texture");
    expect(harness.container.textContent).toContain("woven fabric");
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-sweep-scenario",
      )?.click();
    });
    const objectOption = [...document.querySelectorAll<HTMLElement>(
      '[role="option"]',
    )].find((item) => item.textContent?.includes("Fabric detail"));
    expect(objectOption?.textContent).toContain("no people");
    await harness.act(async () => objectOption?.click());

    await harness.act(async () => {
      button(harness, "Trigger isolation")?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    const triggerSelect = harness.container.querySelector<HTMLButtonElement>(
      "#comparison-trigger-word",
    );
    expect(triggerSelect?.getAttribute("role")).toBe("combobox");
    expect(triggerSelect?.textContent).toContain("detail-control");
    expect(
      harness.container.querySelector('input[list="comparison-trigger-words"]'),
    ).toBeNull();
    expect(harness.container.textContent).toContain(
      "LoRA on without its trigger",
    );
    expect(api.previewComparison).toHaveBeenLastCalledWith(
      expect.objectContaining({
        kind: "sweep",
        sweep_lora: detailTarget.id,
        sweep_mode: "trigger-isolation",
        trigger_strength: detailTarget.default_strength,
        trigger_word: "detail-control",
        scenario_ids: [textureScenario.id],
        seed_batches: 1,
      }),
      expect.any(AbortSignal),
    );

    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        sweep_mode: "trigger-isolation",
        trigger_strength: detailTarget.default_strength,
        trigger_word: "detail-control",
        preview_fingerprint: "trigger-fingerprint",
      }),
    );
    harness.unmount();
  });

  it("only allows published trigger words and disables trigger isolation without them", async () => {
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        loras: [target, noTriggerTarget],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const harness = await mount();

    await harness.act(async () => {
      button(harness, "Strength sweep")?.click();
    });
    await harness.act(async () => {
      button(harness, "Trigger isolation")?.click();
    });
    const triggerSelect = harness.container.querySelector<HTMLButtonElement>(
      "#comparison-trigger-word",
    )!;
    expect(triggerSelect.getAttribute("role")).toBe("combobox");
    expect(triggerSelect.textContent).toContain("Leejieun");
    await harness.act(async () => triggerSelect.click());
    const triggerOptions = [
      ...document.querySelectorAll<HTMLElement>('[role="option"]'),
    ];
    expect(triggerOptions.map((item) => item.textContent)).toEqual([
      expect.stringContaining("Leejieun"),
    ]);
    await harness.act(async () => triggerOptions[0]?.click());

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-sweep-lora",
      )?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("No trigger"))
        ?.click();
      await Promise.resolve();
    });

    const triggerMode = button(harness, "Trigger isolation");
    expect(triggerMode?.disabled).toBe(true);
    expect(triggerMode?.getAttribute("aria-checked")).toBe("false");
    expect(harness.container.textContent).toContain(
      "Trigger isolation needs a published trigger word.",
    );
    expect(
      harness.container.querySelector<HTMLButtonElement>(
        "#comparison-trigger-word",
      ),
    ).toBeNull();
    harness.unmount();
  });

  it("adds suite seed batches and blocks plans over the render budget", async () => {
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        limits: {
          ...options.limits,
          max_renders: 3,
          max_suite_seed_batches: 2,
        },
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const create = vi.spyOn(api, "createComparison").mockResolvedValue({ run });
    const harness = await mount();
    const batches = harness.container.querySelector<HTMLInputElement>(
      "#comparison-suite-seed-batches",
    )!;
    expect(batches.max).toBe("2");

    await harness.act(async () => {
      setNativeValue(batches, "3");
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(batches.value).toBe("2");
    expect(harness.container.textContent).toContain("4 / 3 renders");
    expect(harness.container.textContent).toContain(
      "exceeds the 3-render budget",
    );
    expect(button(harness, "Run")?.disabled).toBe(true);
    expect(api.previewComparison).toHaveBeenLastCalledWith(
      expect.objectContaining({ kind: "suite", seed_batches: 2 }),
      expect.any(AbortSignal),
    );

    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
    });
    expect(create).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("shows attribution warnings and the actual planned case checklist", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    vi.spyOn(api, "previewComparison").mockResolvedValue({
      preview: {
        ...preview,
        difference: {
          status: "multiple",
          count: 2,
          variables: [
            { kind: "model", label: "Model" },
            { kind: "lora", label: "IU strength" },
          ],
        },
        warnings: [{
          code: "mixed-attribution",
          message: "Treat this result as directional.",
        }],
        cases: [{
          ...preview.cases[0]!,
          scenario_id: scenario.id,
          seed_batch: 2,
          variants: preview.cases[0]!.variants.map((variant, index) => ({
            ...variant,
            effective_prompt: index
              ? `${scenario.prompt} recognizable face`
              : scenario.prompt,
          })),
        }],
      },
    });
    const harness = await mount();

    expect(harness.container.textContent).toContain("Multiple variables changed");
    expect(harness.container.textContent).toContain(
      "Treat this result as directional.",
    );
    await harness.act(async () => {
      harness.container.querySelector<HTMLElement>(
        ".comparison-profile__details > summary",
      )?.click();
    });
    const caseDetails = harness.container.querySelector(
      ".comparison-plan-cases details",
    );
    await harness.act(async () => {
      caseDetails?.querySelector<HTMLElement>("summary")?.click();
    });
    expect(caseDetails?.textContent).toContain(scenario.purpose);
    expect(caseDetails?.textContent).toContain("identity_consistency");
    expect(caseDetails?.textContent).toContain("seed 9123456789012345678");
    expect(caseDetails?.textContent).toContain("batch 2");
    expect(caseDetails?.textContent).toContain("recognizable face");
    harness.unmount();
  });

  it("localizes known attribution metadata without duplicate warnings", async () => {
    const difference = {
      status: "multiple" as const,
      count: 6,
      variables: [
        { kind: "model", label: "Checkpoint" },
        { kind: "lora-added", label: "Added example LoRA" },
        { kind: "lora-removed", label: "Removed example LoRA" },
        { kind: "lora-order", label: "LoRA order changed" },
        { kind: "lora-strength", label: "Example LoRA strength" },
        { kind: "lora-stack", label: "LoRA stack" },
      ],
    };
    const warnings = [{
      code: "multiple_pixel_variables",
      message:
        "baseline and candidate change more than one pixel-affecting configuration variable",
    }];
    const warningRun: ComparisonRun = {
      ...run,
      difference,
      warnings,
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...warningRun, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: warningRun });
    vi.spyOn(api, "previewComparison").mockResolvedValue({
      preview: { ...preview, difference, warnings },
    });
    const harness = await mount("zh-CN");

    expect(
      harness.container.querySelectorAll(".comparison-attribution-warning"),
    ).toHaveLength(1);
    expect(
      harness.container.querySelectorAll(".comparison-plan-warning"),
    ).toHaveLength(0);
    expect(
      harness.container.querySelectorAll(".comparison-run-warnings p"),
    ).toHaveLength(1);
    expect(harness.container.textContent).toContain("模型检查点");
    expect(harness.container.textContent).toContain("新增 LoRA");
    expect(harness.container.textContent).toContain("移除 LoRA");
    expect(harness.container.textContent).toContain("LoRA 顺序");
    expect(harness.container.textContent).toContain("LoRA 强度");
    expect(harness.container.textContent).toContain("LoRA 列表");
    expect(harness.container.textContent).toContain("同时改变了多个变量");
    expect(harness.container.textContent).not.toContain(
      "baseline and candidate change more than one",
    );
    harness.unmount();
  });

  it("requires explicit adult consent for a sensitive LoRA", async () => {
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        loras: [target, sensitiveTarget],
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({ runs: [] });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });
    const harness = await mount();
    await openControls(harness);

    await harness.act(async () => {
      document.querySelector<HTMLButtonElement>(
        "#comparison-candidate-add-lora",
      )
        ?.click();
    });
    await harness.act(async () => {
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((item) => item.textContent?.includes("Adult detail"))
        ?.click();
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        '#comparison-candidate [aria-label="Add LoRA"]',
      )?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    const adultToggle = [
      ...document.querySelectorAll<HTMLLabelElement>("label"),
    ].find((item) =>
      item.textContent?.includes("Adult-content confirmation required")
    )?.querySelector<HTMLInputElement>('input[type="checkbox"]');
    expect(adultToggle?.checked).toBe(false);
    expect(button(harness, "Run")?.disabled).toBe(true);

    await harness.act(async () => {
      adultToggle?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    expect(previewComparison.mock.calls.at(-1)?.[0]).toMatchObject({
      kind: "suite",
      include_sensitive: true,
    });

    await harness.act(async () => {
      document.querySelector<HTMLButtonElement>(
        'button[aria-label="Remove Adult detail"]',
      )?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 220));
    });

    expect(
      previewComparison.mock.calls.at(-1)?.[0],
    ).toMatchObject({
      kind: "suite",
      include_sensitive: true,
    });
    expect(document.body.textContent).not.toContain(
      "Adult-content confirmation required",
    );
    expect(button(harness, "Run")?.disabled).toBe(false);
    harness.unmount();
  });

  it("cannot submit a changed draft with an earlier preview", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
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
    await openControls(harness);

    await harness.act(async () => {
      button(harness, "2048")?.click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      button(harness, "Run")?.click();
      await Promise.resolve();
    });
    expect(create).not.toHaveBeenCalled();

    await harness.act(async () => {
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    await harness.act(async () => {
      button(harness, "Run")?.click();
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

  it("clears preview loading when the draft becomes invalid", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    let previewSignal: AbortSignal | undefined;
    vi.spyOn(api, "previewComparison").mockImplementation(
      (_payload, signal) => {
        previewSignal = signal;
        return new Promise(() => {});
      },
    );
    const harness = await mount();
    await openControls(harness);

    expect(harness.container.textContent).toContain(
      "Building evaluation plan…",
    );

    await harness.act(async () => {
      button(harness, "Copy baseline")?.click();
      await Promise.resolve();
    });

    expect(previewSignal?.aborted).toBe(true);
    expect(harness.container.textContent).not.toContain(
      "Building evaluation plan…",
    );
    harness.unmount();
  });

  it("localizes the primary workflow in Chinese", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });

    const harness = await mount("zh-CN");
    await openControls(harness, "新建");

    expect(document.body.textContent).toContain("新建对比");
    expect(document.body.textContent).toContain("李知恩");
    expect(document.body.textContent).toContain("新建一个对比");
    expect(document.body.textContent).toContain("多套配置批量对比");
    expect(document.body.textContent).toContain("配置 A（对照）");
    expect(document.body.textContent).toContain("开始生成");
    harness.unmount();
  });

  it("clears stale run content while a different record loads", async () => {
    const nextRun: ComparisonRun = {
      ...run,
      id: "next-run",
      name: "Next comparison",
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [run, nextRun].map((item) => ({
        ...item,
        case_count: item.cases.length,
        job_count: item.cases.reduce(
          (count, comparisonCase) =>
            count + comparisonCase.variants.length,
          0,
        ),
      })),
    });
    let resolveNext:
      | ((value: Awaited<ReturnType<typeof api.comparison>>) => void)
      | undefined;
    vi.spyOn(api, "comparison").mockImplementation((id) =>
      id === nextRun.id
        ? new Promise((resolve) => {
            resolveNext = resolve;
          })
        : Promise.resolve({ run })
    );
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });

    const harness = await mount();
    expect(
      harness.container.querySelector(".comparison__current")?.textContent,
    ).toContain(run.name);
    await openControls(harness, "All");
    await harness.act(async () => {
      button(harness, nextRun.name)?.click();
      await Promise.resolve();
    });

    const results = harness.container.querySelector(".comparison__results");
    expect(results?.textContent).toContain("Loading comparisons…");
    expect(results?.textContent).not.toContain(
      "Start a comparison",
    );
    expect(results?.querySelector(".comparison-grid")).toBeNull();
    expect(results?.querySelector(".button--primary")).toBeNull();
    expect(
      harness.container.querySelector(".comparison__current")?.textContent,
    ).not.toContain(run.name);
    expect(
      harness.container.querySelector('[aria-label="Manage comparison"]'),
    ).toBeNull();
    expect(harness.container.querySelector(".comparison-sidebar")).toBeNull();

    await harness.act(async () => {
      resolveNext?.({ run: nextRun });
      await Promise.resolve();
    });
    expect(
      harness.container.querySelector(".comparison__current")?.textContent,
    ).toContain(nextRun.name);
    harness.unmount();
  });

  it("opens the exact run carried by a notification focus", async () => {
    const newerRun: ComparisonRun = {
      ...run,
      id: "newer-run",
      name: "Newer comparison",
    };
    const focusedRun: ComparisonRun = {
      ...run,
      id: "focused-run",
      name: "Focused comparison",
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [
        { ...newerRun, case_count: 1, job_count: 2 },
        { ...focusedRun, case_count: 1, job_count: 2 },
      ],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const loadRun = vi.spyOn(api, "comparison").mockImplementation(
      async (id) => ({ run: id === focusedRun.id ? focusedRun : newerRun }),
    );

    const harness = await mount("en-US", {
      runId: focusedRun.id,
      token: 1,
    });

    expect(loadRun).toHaveBeenCalledWith(
      focusedRun.id,
      expect.any(AbortSignal),
    );
    expect(harness.container.textContent).toContain("Focused comparison");
    expect(harness.container.querySelector(".comparison-sidebar")).toBeNull();
    harness.unmount();
  });

  it("closes an old image preview when external focus changes runs", async () => {
    const imageRun: ComparisonRun = {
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
              id: `focus-image-${index}`,
              revision: `focus-revision-${index}`,
              origin: "create",
              path: `comparisons/${run.id}/${variant.id}/result.webp`,
              width: 1024,
              height: 1024,
              format: "webp",
              size: 4096,
              modified_at: "2026-01-01T00:01:00Z",
              urls: {
                image: `/v1/images/focus-image-${index}/file`,
                thumbnail: `/v1/images/focus-image-${index}/thumbnail`,
                generation_data: `/v1/images/focus-image-${index}/generation-data`,
              },
            },
          })),
        },
      ],
    };
    const nextRun = {
      ...imageRun,
      id: "fedcba9876543210fedcba9876543210",
      name: "Next comparison",
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...imageRun, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    vi.spyOn(api, "comparison").mockImplementation(
      async (id) => ({ run: id === nextRun.id ? nextRun : imageRun }),
    );
    let updateFocus = (_focus: ComparisonFocus) => {};
    function FocusProbe() {
      const [focus, setFocus] = useState<ComparisonFocus | undefined>();
      updateFocus = setFocus;
      return <CompareView onNotify={vi.fn()} focus={focus} />;
    }
    const harness = render(<FocusProbe />);
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        ".comparison-grid__image",
      )?.click();
    });
    expect(document.querySelector(".comparison-image-viewer")).not.toBeNull();

    await harness.act(async () => {
      updateFocus({ runId: nextRun.id, token: 2 });
      await Promise.resolve();
    });

    expect(document.querySelector(".comparison-image-viewer")).toBeNull();
    expect(harness.container.textContent).toContain("Next comparison");
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Open comparison sidebar",
    );
    harness.unmount();
  });

  it("renders completed catalog results as labelled image links", async () => {
    const completedRun: ComparisonRun = {
      ...run,
      progress: {
        state: "succeeded",
        completed: 4,
        total: 4,
        succeeded: 4,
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
              origin: "create",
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
        {
          ...run.cases[0],
          id: "second-completed-case",
          prompt: {
            ...run.cases[0].prompt,
            prompt: "Second scenario prompt",
          },
          variants: run.cases[0].variants.map((variant, index) => ({
            ...variant,
            state: "succeeded",
            image: {
              id: `next-image-${index}`,
              revision: `next-revision-${index}`,
              origin: "create",
              path: `comparisons/${run.id}/second-${variant.id}/result.webp`,
              width: 1024,
              height: 1024,
              format: "webp",
              size: 4096,
              modified_at: "2026-01-01T00:02:00Z",
              urls: {
                image: `/v1/images/next-image-${index}/file`,
                thumbnail: `/v1/images/next-image-${index}/thumbnail`,
                generation_data:
                  `/v1/images/next-image-${index}/generation-data`,
              },
            },
          })),
        },
      ],
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [
        {
          ...completedRun,
          case_count: 2,
          job_count: 4,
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

    const result = harness.container.querySelector<HTMLButtonElement>(
      ".comparison-grid__image",
    );
    const thumbnail = result?.querySelector("img");
    expect(thumbnail?.getAttribute("alt")).toBe("Baseline");
    expect(thumbnail?.getAttribute("src")).toBe(
      "/v1/images/image-0/thumbnail?max_side=512&rev=revision-0",
    );
    expect(thumbnail?.getAttribute("srcset")).toContain("max_side=256");
    expect(thumbnail?.getAttribute("srcset")).toContain("max_side=512");
    expect(thumbnail?.getAttribute("decoding")).toBe("async");
    expect(
      harness.container.querySelector(".comparison-grid")?.getAttribute(
        "data-columns",
      ),
    ).toBe("4");
    expect(harness.container.querySelectorAll(".comparison-grid__cell")).toHaveLength(4);
    const cell = harness.container.querySelector(".comparison-grid__cell");
    expect(cell?.children[0]?.classList.contains("comparison-grid__media")).toBe(true);
    expect(cell?.children[1]?.classList.contains("comparison-grid__caption")).toBe(true);
    expect(
      harness.container.querySelector(".comparison__toolbar")?.textContent,
    ).toContain("Quick");
    expect(
      harness.container.querySelector(".comparison__toolbar")?.textContent,
    ).toContain("1024 × 1024");
    expect(
      harness.container.querySelector(".comparison__toolbar")?.textContent,
    ).toContain("8 steps");
    const caption = harness.container.querySelector(
      ".comparison-grid__caption",
    );
    expect(caption?.textContent?.trim()).toBe("Baseline");
    expect(caption?.textContent).not.toContain("euler/beta");
    expect(caption?.textContent).not.toContain("Only the target changes");
    expect(caption?.textContent).not.toContain(scenario.prompt);

    const detailsButton = cell?.querySelector<HTMLButtonElement>(
      ".comparison-grid__info-toggle",
    );
    expect(caption?.contains(detailsButton ?? null)).toBe(true);
    expect(
      cell?.querySelector(".comparison-grid__media")
        ?.contains(detailsButton ?? null),
    ).toBe(false);
    expect(detailsButton?.getAttribute("aria-expanded")).toBe("false");
    expect(detailsButton?.getAttribute("aria-pressed")).toBe("false");
    await harness.act(async () => {
      detailsButton?.click();
    });
    const compactDetails = cell?.querySelector(".comparison-grid__details");
    expect(
      cell?.querySelector(".comparison-grid__media")
        ?.contains(compactDetails ?? null),
    ).toBe(true);
    expect(detailsButton?.getAttribute("aria-expanded")).toBe("true");
    expect(detailsButton?.getAttribute("aria-pressed")).toBe("true");
    expect(compactDetails?.textContent).toContain("euler/beta");
    expect(compactDetails?.textContent).toContain("Baseline configuration");
    expect(compactDetails?.textContent).toContain(scenario.purpose);
    expect(compactDetails?.textContent).toContain("face_integrity");
    expect(compactDetails?.textContent).toContain(scenario.prompt);
    expect(document.querySelector(".comparison-image-viewer")).toBeNull();
    await harness.act(async () => {
      detailsButton?.click();
    });
    expect(cell?.querySelector(".comparison-grid__details")).toBeNull();

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Close comparison sidebar"]',
      )?.click();
    });
    const wheel = new WheelEvent("wheel", {
      bubbles: true,
      cancelable: true,
      deltaY: 120,
    });
    await harness.act(() => {
      result?.dispatchEvent(wheel);
    });
    expect(wheel.defaultPrevented).toBe(false);

    await harness.act(async () => {
      result?.click();
    });
    const imageDialog = document.querySelector(".comparison-image-viewer");
    expect(imageDialog).not.toBeNull();
    expect(
      imageDialog?.querySelector<HTMLImageElement>(
        "img",
      )?.getAttribute("src"),
    ).toBe("/v1/images/image-0/file");
    expect(
      imageDialog?.querySelector<HTMLImageElement>("img")?.getAttribute("width"),
    ).toBe("1024");
    expect(
      imageDialog?.querySelector<HTMLImageElement>("img")?.getAttribute("height"),
    ).toBe("1024");
    expect(
      imageDialog?.querySelectorAll(".comparison-image-viewer__tile"),
    ).toHaveLength(2);
    const modeSwitch = imageDialog?.querySelector<HTMLElement>(
      '[role="group"][aria-label="Viewer mode"]',
    );
    expect(modeSwitch).not.toBeNull();
    expect(modeSwitch?.classList.contains(
      "comparison-image-viewer__mode-switch",
    )).toBe(true);
    expect(
      [...(modeSwitch?.querySelectorAll("button") ?? [])].every(
        (item) =>
          item.classList.contains("button")
          && item.classList.contains("button--small"),
      ),
    ).toBe(true);
    expect(
      modeSwitch?.querySelector<HTMLButtonElement>(
        'button[aria-pressed="true"]',
      )?.textContent,
    ).toContain("Group");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__layout")
        ?.getAttribute("data-view-mode"),
    ).toBe("group");
    expect(
      imageDialog?.querySelector<HTMLElement>(
        ".comparison-image-viewer__layout",
      )?.style.getPropertyValue("--viewer-columns"),
    ).not.toBe("");
    expect(
      imageDialog?.querySelector<HTMLElement>(
        ".comparison-image-viewer__layout",
      )?.style.getPropertyValue("--viewer-stage-width"),
    ).not.toBe("");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__layout")
        ?.getAttribute("data-info-position"),
    ).toMatch(/^(right|bottom)$/);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__layout")
        ?.getAttribute("data-stage-fill-axis"),
    ).toMatch(/^(width|height|both)$/);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__layout")
        ?.getAttribute("data-uniform-aspect-ratio"),
    ).toBe("true");
    expect(imageDialog?.querySelector("h2")?.textContent).toBe("Baseline");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__prompt-overlay"),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__prompt"),
    ).toBeNull();
    const viewerPromptButton = imageDialog?.querySelector<HTMLButtonElement>(
      ".comparison-image-viewer__prompt-toggle",
    );
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__stage")
        ?.contains(viewerPromptButton ?? null),
    ).toBe(true);
    expect(viewerPromptButton?.getAttribute("aria-expanded")).toBe("false");
    expect(viewerPromptButton?.getAttribute("aria-pressed")).toBe("false");
    await harness.act(async () => {
      viewerPromptButton?.click();
    });
    expect(viewerPromptButton?.getAttribute("aria-expanded")).toBe("true");
    expect(viewerPromptButton?.getAttribute("aria-pressed")).toBe("true");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__meta")
        ?.textContent,
    ).toContain("euler/beta");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__prompt")
        ?.textContent,
    ).toContain(scenario.prompt);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__purpose")
        ?.textContent,
    ).toContain(scenario.purpose);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__checks")
        ?.textContent,
    ).toContain("face_integrity");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info img"),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__content")
        ?.parentElement?.classList.contains("comparison-image-viewer__info"),
    ).toBe(true);
    const viewerControls = imageDialog?.querySelector(
      ".comparison-image-viewer__controls",
    );
    expect(
      viewerControls
        ?.contains(imageDialog!.querySelector(".comparison-image-viewer__close")!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__close")
        ?.classList.contains("icon-button"),
    ).toBe(true);
    expect(
      imageDialog?.querySelector('[aria-label="Previous group"]')
        ?.classList.contains("icon-button"),
    ).toBe(true);
    expect(
      viewerControls
        ?.contains(
          imageDialog!.querySelector('[aria-label="Previous group"]')!,
        ),
    ).toBe(true);
    expect(
      viewerControls
        ?.contains(imageDialog!.querySelector('[aria-label="Next group"]')!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info")
        ?.contains(imageDialog.querySelector(".comparison-image-viewer__close")!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info")
        ?.contains(imageDialog.querySelector(".comparison-image-viewer__content")!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__prompt-overlay")
        ?.querySelector(".comparison-image-viewer__meta"),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__prompt-overlay")
        ?.querySelector(".comparison-image-viewer__checks"),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__state"),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__close")
        ?.getAttribute("aria-label"),
    ).toBe("Close image detail");
    expect(
      imageDialog?.querySelector('[aria-label="Previous group"]')
        ?.parentElement?.classList.contains("comparison-image-viewer__paging"),
    ).toBe(true);
    expect(imageDialog?.querySelectorAll("button")).toHaveLength(11);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__zoom-hud")?.textContent,
    ).toContain("100%");
    expect(
      imageDialog?.querySelector<HTMLButtonElement>(
        '[aria-label="Previous group"]',
      )?.disabled,
    ).toBe(true);
    await harness.act(async () => {
      imageDialog?.querySelector<HTMLButtonElement>(
        '[aria-label="Next group"]',
      )?.click();
    });
    expect(
      imageDialog?.querySelector<HTMLImageElement>(
        ".comparison-image-viewer__tile img",
      )?.getAttribute("src"),
    ).toBe("/v1/images/next-image-0/file");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__index")
        ?.textContent,
    ).toContain("2 / 2");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__prompt-overlay"),
    ).toBeNull();
    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }),
      );
    });
    expect(
      imageDialog?.querySelector<HTMLImageElement>(
        ".comparison-image-viewer__tile img",
      )?.getAttribute("src"),
    ).toBe("/v1/images/image-0/file");
    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "End", bubbles: true }),
      );
    });
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__index")
        ?.textContent,
    ).toContain("2 / 2");
    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Home", bubbles: true }),
      );
    });
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__index")
        ?.textContent,
    ).toContain("1 / 2");
    await harness.act(async () => {
      [...imageDialog!.querySelectorAll<HTMLButtonElement>("button")]
        .find((item) => item.textContent?.includes("Single"))
        ?.click();
    });
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__layout")
        ?.getAttribute("data-view-mode"),
    ).toBe("single");
    expect(
      modeSwitch?.querySelector<HTMLButtonElement>(
        'button[aria-pressed="true"]',
      )?.textContent,
    ).toContain("Single");
    expect(
      imageDialog?.querySelectorAll(".comparison-image-viewer__tile"),
    ).toHaveLength(1);
    const imageStage = imageDialog?.querySelector(
      ".comparison-image-viewer__stage",
    );
    expect(imageStage).not.toBeNull();
    expect(
      imageStage?.querySelector('[aria-label="Previous image"]'),
    ).toBeNull();
    expect(
      imageStage?.querySelector('[aria-label="Next image"]'),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__controls")
        ?.contains(imageDialog.querySelector('[aria-label="Previous image"]')!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__controls")
        ?.contains(imageDialog.querySelector('[aria-label="Next image"]')!),
    ).toBe(true);
    await harness.act(async () => {
      imageDialog?.querySelector<HTMLButtonElement>(
        '[aria-label="Next image"]',
      )?.click();
    });
    expect(
      imageDialog?.querySelector("h2")?.textContent,
    ).toBe(completedRun.cases[0]?.variants[1]?.label);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__index")
        ?.textContent,
    ).toContain("2 / 4");
    expect(
      imageDialog?.querySelectorAll<HTMLButtonElement>(
        ".comparison-image-viewer__tile",
      )[0]?.getAttribute("aria-pressed"),
    ).toBe("true");
    await harness.act(async () => {
      imageDialog?.querySelector<HTMLButtonElement>(
        '[aria-label="Next image"]',
      )?.click();
    });
    expect(
      imageDialog?.querySelector<HTMLImageElement>(
        ".comparison-image-viewer__tile img",
      )?.getAttribute("src"),
    ).toBe("/v1/images/next-image-0/file");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__index")
        ?.textContent,
    ).toContain("3 / 4");
    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }),
      );
    });
    expect(
      imageDialog?.querySelector("h2")?.textContent,
    ).toBe(completedRun.cases[0]?.variants[1]?.label);
    await harness.act(async () => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }),
      );
    });
    expect(
      imageDialog?.querySelector("h2")?.textContent,
    ).toBe("Baseline");
    await harness.act(async () => {
      document.querySelector<HTMLButtonElement>(
        'button[aria-label="Close image detail"]',
      )?.click();
    });

    await openControls(harness, "All");
    await harness.act(async () => {
      button(harness, completedRun.name)?.click();
      await Promise.resolve();
    });
    expect(harness.container.querySelectorAll(".comparison-grid__cell")).toHaveLength(4);
    expect(harness.container.querySelector(".comparison-sidebar")).toBeNull();
    expect(
      harness.container.querySelector(
        'button[aria-label="Open comparison sidebar"]',
      )?.getAttribute("aria-expanded"),
    ).toBe("false");
    harness.unmount();
  });

  it("labels mapped A/B decisions with their configurations when unblinded", async () => {
    const mappedRun: ComparisonRun = {
      ...run,
      review: {
        schema: 1,
        run_id: run.id,
        revision: 0,
        updated_at: "",
        blind: false,
        cases: {},
        overall: null,
        notes: "",
      },
      cases: [{
        ...run.cases[0]!,
        review_pair: {
          a_variant_id: "strength-1",
          b_variant_id: "baseline",
        },
      }],
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...mappedRun, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: mappedRun });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const harness = await mount();
    const reviewSwitch = harness.container.querySelector<HTMLButtonElement>(
      ".comparison-review-switch",
    );

    expect(reviewSwitch?.getAttribute("role")).toBe("switch");
    expect(reviewSwitch?.getAttribute("aria-label")).toBe("Review results");
    expect(reviewSwitch?.getAttribute("aria-checked")).toBe("false");
    expect(reviewSwitch?.classList.contains("icon-button")).toBe(true);
    expect(reviewSwitch?.classList.contains("is-active")).toBe(false);
    expect(reviewSwitch?.textContent).toBe("");
    expect(
      harness.container.querySelector(".comparison__results-body")
        ?.hasAttribute("data-review-open"),
    ).toBe(false);
    expect(harness.container.querySelector(".comparison-review")).toBeNull();
    const reviewPanel = await openReview(harness);
    expect(reviewSwitch?.classList.contains("is-active")).toBe(true);
    expect(
      harness.container.querySelector(".comparison__results-body")
        ?.getAttribute("data-review-open"),
    ).toBe("true");
    const reviewCase = reviewPanel.querySelector(
      ".comparison-review__case",
    )!;

    await harness.act(async () => {
      reviewCase.querySelector<HTMLElement>("summary")?.click();
    });
    const decisions = reviewCase.querySelectorAll<HTMLButtonElement>(
      ".comparison-review__decision button",
    );
    expect(decisions[0]?.textContent).toBe("A · Candidate configuration");
    expect(decisions[1]?.textContent).toBe("B · Baseline configuration");
    expect(decisions[2]?.textContent).toBe("Equivalent");

    await harness.act(async () => decisions[0]?.click());
    expect(
      reviewCase.querySelector("summary i")?.textContent,
    ).toBe("A · Candidate configuration");
    await harness.act(async () => reviewSwitch?.click());
    expect(reviewSwitch?.getAttribute("aria-checked")).toBe("false");
    expect(harness.container.querySelector(".comparison-review")).toBeNull();
    const reopenedReview = await openReview(harness);
    expect(
      reopenedReview.querySelector(
        ".comparison-review__case > summary i",
      )?.textContent,
    ).toBe("A · Candidate configuration");
    harness.unmount();
  });

  it("supports blind preferred-result review and full-screen groups for N configurations", async () => {
    const matrixRun: ComparisonRun = {
      ...run,
      configurations: [
        {
          id: "configuration-a",
          label: "Configuration A",
          model: "base.safetensors",
          loras: [],
        },
        {
          id: "configuration-b",
          label: "Configuration B",
          model: "target.safetensors",
          loras: [],
        },
        {
          id: "configuration-c",
          label: "Configuration C",
          model: "base.safetensors",
          loras: [{ ...target, strengths: [1] }],
        },
      ],
      target_model: "target.safetensors",
      target_loras: [],
      render_count: 3,
      pixel_count: 3 * 1024 * 1024,
      progress: {
        state: "succeeded",
        completed: 3,
        total: 3,
        succeeded: 3,
        failed: 0,
      },
      cases: [{
        ...run.cases[0]!,
        review_pair: undefined,
        review_order: ["configuration-c", "configuration-a", "configuration-b"],
        variants: [
          {
            ...run.cases[0]!.variants[0]!,
            id: "configuration-a",
            label: "Base model",
            state: "succeeded",
            image: comparisonImage("configuration-a"),
          },
          {
            ...run.cases[0]!.variants[1]!,
            id: "configuration-b",
            label: "Target model",
            state: "succeeded",
            image: comparisonImage("configuration-b"),
          },
          {
            ...run.cases[0]!.variants[1]!,
            id: "configuration-c",
            label: "Base + IU",
            state: "succeeded",
            image: comparisonImage("configuration-c"),
          },
        ],
      }],
      review: {
        schema: 1,
        run_id: run.id,
        revision: 0,
        updated_at: "",
        blind: false,
        cases: {},
        overall: null,
        notes: "",
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...matrixRun, case_count: 1, job_count: 3 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: matrixRun });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });

    const harness = await mount();
    const reviewPanel = await openReview(harness);
    await harness.act(async () => {
      reviewPanel.querySelector<HTMLInputElement>(
        ".comparison-review__blind input",
      )?.click();
    });

    expect(
      [...harness.container.querySelectorAll<HTMLButtonElement>(
        ".comparison-grid__image",
      )].map((item) => item.getAttribute("aria-label")),
    ).toEqual(["Open A result", "Open B result", "Open C result"]);
    expect(
      harness.container.querySelector('[aria-label="Overall decision"]'),
    ).toBeNull();

    await harness.act(async () => {
      reviewPanel.querySelector<HTMLElement>(
        ".comparison-review__case summary",
      )?.click();
    });
    const preferredTrigger = reviewPanel.querySelector<HTMLButtonElement>(
      ".comparison-review__preferred .select__trigger",
    );
    expect(preferredTrigger).not.toBeNull();
    await harness.act(() => {
      preferredTrigger!.click();
    });
    expect(
      [...document.querySelectorAll<HTMLElement>(
        ".select__menu .select__option",
      )].map((item) => item.textContent?.trim()),
    ).toEqual(["No clear winner", "A", "B", "C"]);
    await harness.act(() => {
      window.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        ".comparison-grid__image",
      )?.click();
    });
    expect(
      document.querySelectorAll(".comparison-image-viewer__tile"),
    ).toHaveLength(3);
    await harness.act(async () => {
      document.querySelector<HTMLButtonElement>(
        'button[aria-label="Close image detail"]',
      )?.click();
    });
    harness.unmount();
  });

  it("uses advertised review defect tags and note limits", async () => {
    const reviewRun: ComparisonRun = {
      ...run,
      review: {
        schema: 1,
        run_id: run.id,
        revision: 0,
        updated_at: "",
        blind: false,
        cases: {},
        overall: null,
        notes: "",
      },
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...reviewRun, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: reviewRun });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const harness = await mount("zh-CN");
    const reviewPanel = await openReview(harness);
    const reviewCase = reviewPanel.querySelector(
      ".comparison-review__case",
    )!;

    await harness.act(async () => {
      reviewCase.querySelector<HTMLElement>("summary")?.click();
    });
    const defectText = reviewCase.querySelector(
      ".comparison-review__defects",
    )?.textContent;
    expect(defectText).toContain("构图");
    expect(defectText).toContain("内容丢失");
    expect(defectText).toContain("光线");
    expect(defectText).toContain("纹理");
    expect(defectText).toContain("触发词泄漏");
    expect(defectText).toContain("服装");
    expect(defectText).toContain("其他");
    expect(
      reviewCase.querySelector(
        '.comparison-review__defects label[data-hard-failure] small',
      )?.textContent,
    ).toBe("结果不可用");
    expect(
      reviewCase.querySelector<HTMLTextAreaElement>(
        ".comparison-review__notes textarea",
      )?.maxLength,
    ).toBe(2_000);
    expect(
      reviewPanel.querySelector<HTMLTextAreaElement>(
        ".comparison-review__overall textarea",
      )?.maxLength,
    ).toBe(4_000);
    expect(
      reviewPanel.querySelector<HTMLButtonElement>(
        ".comparison-review__save",
      )?.classList.contains("button--small"),
    ).toBe(true);
    harness.unmount();
  });

  it("supports blind paired review, explicit save conflicts, and exports", async () => {
    const reviewedRun: ComparisonRun = {
      ...run,
      review_summary: {
        reviewed_cases: 1,
        unreviewed_cases: 0,
        completed_cases: 1,
        remaining_cases: 0,
        total_cases: 1,
        decision_counts: { a: 1, b: 0, same: 0 },
        defect_count: 2,
        defect_case_count: 1,
        defect_counts: { anatomy: 1, "hard-failure": 1 },
        hard_failure_count: 1,
        hard_failure_case_count: 1,
        hard_failure_defect_tags: ["hard-failure"],
        overall: "hold",
        updated_at: "2026-09-16T00:00:00Z",
        revision: 4,
      },
      review: {
        schema: 1,
        run_id: run.id,
        revision: 4,
        updated_at: "2026-09-16T00:00:00Z",
        blind: true,
        cases: {},
        overall: null,
        notes: "",
      },
      cases: [{
        ...run.cases[0]!,
        review_pair: {
          a_variant_id: "strength-1",
          b_variant_id: "baseline",
        },
      }],
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...reviewedRun, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: reviewedRun });
    const save = vi.spyOn(api, "saveComparisonReview").mockResolvedValue({
      review: {
        ...reviewedRun.review!,
        revision: 5,
        cases: {
          [reviewedRun.cases[0]!.id]: {
            decision: "a",
            preferred_variant_id: null,
            defects: { "strength-1": ["anatomy"] },
            notes: "Sharper face.",
          },
        },
        overall: "candidate",
      },
      review_summary: {
        reviewed_cases: 1,
        unreviewed_cases: 0,
        completed_cases: 1,
        remaining_cases: 0,
        total_cases: 1,
        decision_counts: { a: 1, b: 0, same: 0 },
        defect_count: 3,
        defect_case_count: 1,
        defect_counts: { anatomy: 1, "severe-face": 2 },
        hard_failure_count: 2,
        hard_failure_case_count: 1,
        hard_failure_defect_tags: ["severe-face"],
        overall: "candidate",
        updated_at: "2026-09-16T00:01:00Z",
        revision: 5,
      },
    });
    const exportComparison = vi.spyOn(api, "exportComparison")
      .mockResolvedValue(new Blob(["# Review"], { type: "text/markdown" }));
    const createObjectUrl = vi.fn(() => "blob:comparison");
    const revokeObjectUrl = vi.fn();
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: createObjectUrl,
      revokeObjectURL: revokeObjectUrl,
    });
    const anchorClick = vi.spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {});
    const harness = await mount();

    const resultSummary = harness.container.querySelector(
      ".comparison__toolbar .comparison-review-summary",
    );
    expect(resultSummary?.textContent).toContain("1/1 reviewed");
    expect(resultSummary?.textContent).toContain("A 1 · B 0 · = 0");
    expect(resultSummary?.textContent).toContain(
      "2 defects / 1 unusable results",
    );
    expect(resultSummary?.textContent).toContain("Needs more review");
    await openControls(harness, "All");
    expect(
      harness.container.querySelector(
        ".comparison-history__list .comparison-review-summary",
      )?.textContent,
    ).toContain("1/1 reviewed");
    await openControls(harness, "New");

    const captions = [
      ...harness.container.querySelectorAll(".comparison-grid__caption"),
    ];
    expect(captions[0]?.textContent).toContain("A");
    expect(captions[1]?.textContent).toContain("B");

    const reviewPanel = await openReview(harness);
    const reviewCase = reviewPanel.querySelector(
      ".comparison-review__case",
    )!;
    await harness.act(async () => {
      reviewCase.querySelector<HTMLElement>("summary")?.click();
    });
    const decisionA = reviewCase.querySelectorAll<HTMLButtonElement>(
      ".comparison-review__decision button",
    )[0]!;
    const anatomy = [...reviewCase.querySelectorAll<HTMLLabelElement>("label")]
      .find((label) => label.textContent?.includes("Anatomy"))
      ?.querySelector<HTMLInputElement>('input[type="checkbox"]');
    const caseNotes = reviewCase.querySelector<HTMLTextAreaElement>(
      ".comparison-review__notes textarea",
    )!;
    const overallCandidate = reviewPanel.querySelectorAll<HTMLButtonElement>(
      ".comparison-review__overall .segmented button",
    )[0]!;
    await harness.act(() => decisionA.click());
    await harness.act(() => anatomy?.click());
    await harness.act(() => setNativeTextAreaValue(caseNotes, "Sharper face."));
    await harness.act(() => overallCandidate.click());
    await harness.act(async () => {
      button(harness, "Save review")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(save).toHaveBeenCalledWith(
      reviewedRun.id,
      expect.objectContaining({
        expected_revision: 4,
        blind: true,
        overall: "candidate",
        cases: {
          [reviewedRun.cases[0]!.id]: expect.objectContaining({
            decision: "a",
            defects: { "strength-1": ["anatomy"] },
            notes: "Sharper face.",
          }),
        },
      }),
    );
    expect(
      harness.container.querySelector(
        ".comparison__toolbar .comparison-review-summary",
      )?.textContent,
    ).toContain("3 defects / 2 unusable results");

    save.mockRejectedValueOnce(
      new ApiError("Conflict", {
        status: 409,
        code: "review_conflict",
      }),
    );
    await harness.act(() => {
      setNativeTextAreaValue(caseNotes, "Changed again.");
    });
    await harness.act(async () => {
      button(harness, "Save review")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(harness.container.textContent).toContain(
      "This review changed elsewhere",
    );

    const revokeTimer = vi.spyOn(window, "setTimeout");
    expect(
      harness.container.querySelector(".comparison__toolbar-actions")
        ?.textContent,
    ).not.toContain("Download Markdown");
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Manage comparison"]',
      )?.click();
    });
    expect(
      harness.container.querySelector('[role="menu"]')?.textContent,
    ).toContain("Download JSON");
    expect(
      harness.container.querySelector('[role="menu"]')?.textContent,
    ).toContain("Download Markdown");
    await harness.act(async () => {
      button(harness, "Download Markdown")?.click();
      await Promise.resolve();
      await Promise.resolve();
      expect(revokeTimer).toHaveBeenCalledWith(expect.any(Function), 30_000);
    });
    expect(exportComparison).toHaveBeenCalledWith(reviewedRun.id, "markdown");
    expect(anchorClick).toHaveBeenCalled();
    expect(createObjectUrl).toHaveBeenCalled();
    expect(revokeObjectUrl).not.toHaveBeenCalled();
    harness.unmount();
  });

  it("preserves unsaved review drafts while switching runs", async () => {
    const firstRun: ComparisonRun = {
      ...run,
      name: "First draft",
      review: {
        schema: 1,
        run_id: run.id,
        revision: 0,
        updated_at: "",
        blind: false,
        cases: {},
        overall: null,
        notes: "",
      },
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
      cases: [{
        ...run.cases[0]!,
        review_pair: {
          a_variant_id: "baseline",
          b_variant_id: "strength-1",
        },
      }],
    };
    const secondRun: ComparisonRun = {
      ...firstRun,
      id: "fedcba9876543210fedcba9876543210",
      name: "Second draft",
      review: {
        ...firstRun.review!,
        run_id: "fedcba9876543210fedcba9876543210",
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [firstRun, secondRun].map((item) => ({
        ...item,
        case_count: item.cases.length,
        job_count: item.cases.reduce(
          (count, comparisonCase) =>
            count + comparisonCase.variants.length,
          0,
        ),
      })),
    });
    vi.spyOn(api, "comparison").mockImplementation(async (id) => ({
      run: id === secondRun.id ? secondRun : firstRun,
    }));
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const harness = await mount();
    const firstReviewPanel = await openReview(harness);
    const firstReviewCase = firstReviewPanel.querySelector(
      ".comparison-review__case",
    )!;

    await harness.act(async () => {
      firstReviewCase.querySelector<HTMLElement>("summary")?.click();
      firstReviewCase.querySelector<HTMLButtonElement>(
        ".comparison-review__decision button",
      )?.click();
    });
    await openControls(harness, "All");
    await harness.act(async () => {
      button(harness, secondRun.name)?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await openControls(harness, "All");
    await harness.act(async () => {
      button(harness, firstRun.name)?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await openControls(harness, "All");

    expect(
      harness.container.querySelectorAll(
        ".comparison-review__decision .is-active",
      ),
    ).toHaveLength(1);
    expect(
      harness.container.querySelector(
        ".comparison-review__case > summary i",
      )?.textContent,
    ).toContain("A");
    harness.unmount();
  });

  it("does not apply a late review save to a newly selected run", async () => {
    const firstRun: ComparisonRun = {
      ...run,
      name: "First review",
      review: {
        schema: 1,
        run_id: run.id,
        revision: 0,
        updated_at: "",
        blind: false,
        cases: {},
        overall: null,
        notes: "",
      },
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
      cases: [{
        ...run.cases[0]!,
        review_pair: {
          a_variant_id: "baseline",
          b_variant_id: "strength-1",
        },
      }],
    };
    const secondRun: ComparisonRun = {
      ...firstRun,
      id: "fedcba9876543210fedcba9876543210",
      name: "Second review",
      review: {
        ...firstRun.review!,
        run_id: "fedcba9876543210fedcba9876543210",
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [firstRun, secondRun].map((item) => ({
        ...item,
        case_count: item.cases.length,
        job_count: item.cases.reduce(
          (count, comparisonCase) =>
            count + comparisonCase.variants.length,
          0,
        ),
      })),
    });
    vi.spyOn(api, "comparison").mockImplementation(async (id) => ({
      run: id === secondRun.id ? secondRun : firstRun,
    }));
    let resolveSave:
      | ((value: Awaited<ReturnType<typeof api.saveComparisonReview>>) => void)
      | undefined;
    vi.spyOn(api, "saveComparisonReview").mockImplementation(
      () => new Promise((resolve) => {
        resolveSave = resolve;
      }),
    );
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const harness = await mount();
    const firstReviewPanel = await openReview(harness);
    const firstReviewCase = firstReviewPanel.querySelector(
      ".comparison-review__case",
    )!;

    await harness.act(async () => {
      firstReviewCase.querySelector<HTMLElement>("summary")?.click();
      firstReviewCase.querySelector<HTMLButtonElement>(
        ".comparison-review__decision button",
      )?.click();
    });
    await harness.act(async () => {
      button(harness, "Save review")?.click();
      await Promise.resolve();
    });
    await openControls(harness, "All");
    await harness.act(async () => {
      button(harness, secondRun.name)?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await harness.act(async () => {
      resolveSave?.({
        review: {
          ...firstRun.review!,
          revision: 1,
          cases: {
            [firstRun.cases[0]!.id]: {
              decision: "a",
              preferred_variant_id: null,
              defects: {},
              notes: "Saved first run.",
            },
          },
        },
        review_summary: {
          reviewed_cases: 1,
          unreviewed_cases: 0,
          completed_cases: 1,
          remaining_cases: 0,
          total_cases: 1,
          decision_counts: { a: 1, b: 0, same: 0 },
          defect_count: 0,
          defect_case_count: 0,
          defect_counts: {},
          hard_failure_count: 0,
          hard_failure_case_count: 0,
          hard_failure_defect_tags: [],
          overall: null,
          updated_at: "2026-09-16T00:01:00Z",
          revision: 1,
        },
      });
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector(".comparison__current")?.textContent,
    ).toContain(secondRun.name);
    expect(
      harness.container.querySelectorAll(
        ".comparison-review__decision .is-active",
      ),
    ).toHaveLength(0);
    expect(harness.container.textContent).not.toContain("Saved first run.");
    harness.unmount();
  });

  it("does not let a stale poll overwrite a saved review", async () => {
    let harness: RenderHarness | undefined;
    try {
      const activeRun: ComparisonRun = {
        ...run,
        review: {
          schema: 1,
          run_id: run.id,
          revision: 0,
          updated_at: "",
          blind: false,
          cases: {},
          overall: null,
          notes: "",
        },
        progress: {
          state: "running",
          completed: 0,
          total: 2,
          succeeded: 0,
          failed: 0,
        },
        cases: [{
          ...run.cases[0]!,
          review_pair: {
            a_variant_id: "baseline",
            b_variant_id: "strength-1",
          },
        }],
      };
      vi.spyOn(api, "comparisons").mockResolvedValue({
        runs: [{
          ...activeRun,
          case_count: 1,
          job_count: 2,
        }],
      });
      let resolveStalePoll:
        | ((value: Awaited<ReturnType<typeof api.comparison>>) => void)
        | undefined;
      const detail = vi.spyOn(api, "comparison")
        .mockResolvedValueOnce({ run: activeRun })
        .mockImplementationOnce(
          () => new Promise((resolve) => {
            resolveStalePoll = resolve;
          }),
        );
      const savedReview = {
        ...activeRun.review!,
        revision: 1,
        updated_at: "2026-09-16T00:01:00Z",
        cases: {
          [activeRun.cases[0]!.id]: {
            decision: "a" as const,
            preferred_variant_id: null,
            defects: {},
            notes: "",
          },
        },
      };
      vi.spyOn(api, "saveComparisonReview").mockResolvedValue({
        review: savedReview,
        review_summary: {
          reviewed_cases: 1,
          unreviewed_cases: 0,
          completed_cases: 1,
          remaining_cases: 0,
          total_cases: 1,
          decision_counts: { a: 1, b: 0, same: 0 },
          defect_count: 0,
          defect_case_count: 0,
          defect_counts: {},
          hard_failure_count: 0,
          hard_failure_case_count: 0,
          hard_failure_defect_tags: [],
          overall: null,
          updated_at: savedReview.updated_at,
          revision: 1,
        },
      });
      vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
      harness = await mount();
      await harness.act(async () => {
        await new Promise((resolve) => window.setTimeout(resolve, 2_600));
      });
      expect(detail).toHaveBeenCalledTimes(2);
      expect(resolveStalePoll).toBeTypeOf("function");

      const reviewPanel = await openReview(harness);
      const reviewCase = reviewPanel.querySelector(
        ".comparison-review__case",
      )!;
      await harness.act(async () => {
        reviewCase.querySelector<HTMLElement>("summary")?.click();
        reviewCase.querySelector<HTMLButtonElement>(
          ".comparison-review__decision button",
        )?.click();
      });
      await harness.act(async () => {
        button(harness!, "Save review")?.click();
        await Promise.resolve();
        await Promise.resolve();
      });
      await harness.act(async () => {
        resolveStalePoll?.({ run: activeRun });
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(
        harness.container.querySelectorAll(
          ".comparison-review__decision .is-active",
        ),
      ).toHaveLength(1);
      expect(
        harness.container.querySelector(
          ".comparison-review__case > summary i",
        )?.textContent,
      ).toContain("A");
    } finally {
      harness?.unmount();
    }
  }, 10_000);

  it("reloads the selected run on its job events", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...run, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const detail = vi.spyOn(api, "comparison").mockResolvedValue({ run });
    let bump = () => {};
    function EventsProbe() {
      const [version, setVersion] = useState(0);
      bump = () => setVersion((current) => current + 1);
      return <CompareView onNotify={vi.fn()} jobsVersion={version} />;
    }
    const harness = render(<EventsProbe />);
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    const loaded = detail.mock.calls.length;
    expect(loaded).toBeGreaterThan(0);

    await harness.act(async () => {
      bump();
      await Promise.resolve();
    });
    expect(detail).toHaveBeenCalledTimes(loaded + 1);
    expect(detail.mock.calls.at(-1)?.[0]).toBe(run.id);
    harness.unmount();
  });

  it("keeps blind A/B roles stable while navigating between cases", async () => {
    const blindRun: ComparisonRun = {
      ...run,
      review: {
        schema: 1,
        run_id: run.id,
        revision: 0,
        updated_at: "",
        blind: true,
        cases: {},
        overall: null,
        notes: "",
      },
      progress: {
        state: "succeeded",
        completed: 4,
        total: 4,
        succeeded: 4,
        failed: 0,
      },
      cases: [
        {
          ...run.cases[0]!,
          review_pair: {
            a_variant_id: "baseline",
            b_variant_id: "strength-1",
          },
          variants: run.cases[0]!.variants.map((variant) => ({
            ...variant,
            state: "succeeded",
            image: comparisonImage(`first-${variant.id}`),
          })),
        },
        {
          ...run.cases[0]!,
          id: "02-en-contemporary-headshot",
          review_pair: {
            a_variant_id: "strength-1",
            b_variant_id: "baseline",
          },
          variants: run.cases[0]!.variants.map((variant) => ({
            ...variant,
            state: "succeeded",
            image: comparisonImage(`second-${variant.id}`),
          })),
        },
      ],
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{
        ...blindRun,
        case_count: blindRun.cases.length,
        job_count: 4,
      }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: blindRun });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const harness = await mount();

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        ".comparison-grid__image",
      )?.click();
    });
    const viewer = document.querySelector(".comparison-image-viewer");
    expect(viewer?.querySelector("h2")?.textContent).toBe("A");
    await harness.act(async () => {
      viewer?.querySelector<HTMLButtonElement>(
        '[aria-label="Next group"]',
      )?.click();
    });

    expect(viewer?.querySelector("h2")?.textContent).toBe("A");
    expect(
      viewer?.querySelector<HTMLImageElement>(
        '.comparison-image-viewer__tile[aria-pressed="true"] img',
      )?.getAttribute("src"),
    ).toBe("/v1/images/second-strength-1/file");
    harness.unmount();
  });

  it("reviews trigger-isolation pairs with A/B/same decisions", async () => {
    const triggerRun: ComparisonRun = {
      ...run,
      name: "IU · trigger isolation",
      kind: "sweep",
      target_model: "base.safetensors",
      target_loras: [{ ...target, strengths: [1] }],
      sweep: {
        lora_id: target.id,
        mode: "trigger-isolation",
        trigger_strength: 1,
        trigger_word: "Leejieun",
        seed_batches: 1,
        prompt_source: "scenario",
        scenario_id: scenario.id,
        prompt: null,
      },
      review: {
        schema: 1,
        run_id: run.id,
        revision: 0,
        updated_at: "",
        blind: true,
        cases: {},
        overall: null,
        notes: "",
      },
      cases: [{
        ...run.cases[0]!,
        trigger: "Leejieun",
        review_pair: {
          a_variant_id: "lora-on-no-trigger",
          b_variant_id: "lora-on-with-trigger",
          reference_variant_id: "lora-off",
        },
        variants: [
          {
            ...run.cases[0]!.variants[0]!,
            id: "lora-off",
            label: "LoRA off",
            state: "succeeded",
            image: comparisonImage("trigger-off"),
          },
          {
            ...run.cases[0]!.variants[1]!,
            id: "lora-on-no-trigger",
            label: "LoRA on · no trigger",
            effective_prompt: `${scenario.prompt} no character trigger`,
            state: "succeeded",
            image: comparisonImage("trigger-no-word"),
          },
          {
            ...run.cases[0]!.variants[1]!,
            id: "lora-on-with-trigger",
            label: "LoRA on · with trigger",
            effective_prompt: `${scenario.prompt} Leejieun`,
            state: "succeeded",
            image: comparisonImage("trigger-with-word"),
          },
        ],
      }],
      progress: {
        state: "succeeded",
        completed: 3,
        total: 3,
        succeeded: 3,
        failed: 0,
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...triggerRun, case_count: 1, job_count: 3 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: triggerRun });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const save = vi.spyOn(api, "saveComparisonReview").mockResolvedValue({
      review: {
        ...triggerRun.review!,
        revision: 1,
        cases: {
          [triggerRun.cases[0]!.id]: {
            decision: "b",
            preferred_variant_id: null,
            defects: {},
            notes: "",
          },
        },
      },
      review_summary: {
        reviewed_cases: 1,
        unreviewed_cases: 0,
        completed_cases: 1,
        remaining_cases: 0,
        total_cases: 1,
        decision_counts: { a: 0, b: 1, same: 0 },
        defect_count: 0,
        defect_case_count: 0,
        defect_counts: {},
        hard_failure_count: 0,
        hard_failure_case_count: 0,
        hard_failure_defect_tags: [],
        overall: null,
        updated_at: "2026-09-16T00:01:00Z",
        revision: 1,
      },
    });
    const harness = await mount();
    const pairedCells = harness.container.querySelectorAll(
      ".comparison-grid__cell",
    );
    const blindBCell = pairedCells[1]!;
    await harness.act(async () => {
      blindBCell.querySelector<HTMLButtonElement>(
        ".comparison-grid__info-toggle",
      )?.click();
    });
    expect(
      blindBCell.querySelector(".comparison-grid__details")?.textContent,
    ).toContain(scenario.prompt);
    expect(
      blindBCell.querySelector(".comparison-grid__details")?.textContent,
    ).not.toContain("Leejieun");

    await harness.act(async () => {
      blindBCell.querySelector<HTMLButtonElement>(
        ".comparison-grid__image",
      )?.click();
    });
    const blindViewer = document.querySelector(".comparison-image-viewer");
    await harness.act(async () => {
      blindViewer?.querySelector<HTMLButtonElement>(
        ".comparison-image-viewer__prompt-toggle",
      )?.click();
    });
    expect(
      blindViewer?.querySelector(".comparison-image-viewer__prompt")
        ?.textContent,
    ).toContain(scenario.prompt);
    expect(blindViewer?.textContent).not.toContain("Leejieun");
    await harness.act(async () => {
      blindViewer?.querySelector<HTMLButtonElement>(
        'button[aria-label="Close image detail"]',
      )?.click();
    });
    const reviewPanel = await openReview(harness);
    const reviewCase = reviewPanel.querySelector(
      ".comparison-review__case",
    )!;

    await harness.act(async () => {
      reviewCase.querySelector<HTMLElement>("summary")?.click();
    });
    expect(
      reviewCase.querySelectorAll(".comparison-review__decision button"),
    ).toHaveLength(3);
    expect(
      reviewCase.querySelector(".comparison-review__preferred"),
    ).toBeNull();

    await harness.act(async () => {
      reviewCase.querySelectorAll<HTMLButtonElement>(
        ".comparison-review__decision button",
      )[1]?.click();
    });
    expect(
      reviewCase.querySelector(".comparison-review__case > summary i")
        ?.textContent,
    ).toBe("B");

    await harness.act(async () => {
      button(harness, "Save review")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(save).toHaveBeenCalledWith(
      triggerRun.id,
      expect.objectContaining({
        cases: {
          [triggerRun.cases[0]!.id]: expect.objectContaining({
            decision: "b",
            preferred_variant_id: null,
          }),
        },
      }),
    );
    harness.unmount();
  });

  it("renames a retained run and reuses its exact settings without crowding the grid", async () => {
    const completedRun: ComparisonRun = {
      ...run,
      strict_attribution: true,
      seed_batches: 4,
      steps: 27,
      cases: run.cases.map((item) => ({
        ...item,
        sampler: "heunpp2",
        scheduler: "sgm_uniform",
      })),
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
    };
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: {
        ...options,
        limits: {
          ...options.limits,
          max_suite_seed_batches: 2,
        },
      },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...completedRun, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: completedRun });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });
    const rename = vi.spyOn(api, "renameComparison").mockResolvedValue({
      run: { ...completedRun, name: "Identity reference" },
    });

    const harness = await mount();
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Manage comparison"]',
      )?.click();
    });
    await harness.act(async () => {
      button(harness, "Rename comparison")?.click();
    });
    const input = document.querySelector<HTMLInputElement>(
      "#comparison-run-name",
    )!;
    await harness.act(() => setNativeValue(input, "Identity reference"));
    await harness.act(async () => {
      button(harness, "Rename")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(rename).toHaveBeenCalledWith(completedRun.id, "Identity reference");
    expect(harness.container.textContent).toContain("Identity reference");
    expect(
      harness.container.querySelector(".comparison-grid")?.getAttribute(
        "data-columns",
      ),
    ).toBe("4");

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Manage comparison"]',
      )?.click();
    });
    await harness.act(async () => {
      button(harness, "Reuse settings")?.click();
    });
    expect(harness.container.querySelector(".comparison-sidebar")).not.toBeNull();
    expect(
      harness.container.querySelector('[role="tab"][aria-selected="true"]')
        ?.textContent,
    ).toContain("New");
    expect(
      harness.container.querySelector(
        '.comparison-workflow-picker [aria-pressed="true"]',
      )?.textContent,
    ).toContain("Template matrix");
    expect(harness.container.querySelector("#comparison-candidate-model")?.textContent)
      .toContain("base.safetensors");
    expect(harness.container.querySelector("#comparison-baseline-model")?.textContent)
      .toContain("base.safetensors");
    expect(harness.container.querySelector(".comparison-stack__member")?.textContent)
      .toContain("IU");
    await harness.act(async () => {
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });
    expect(
      harness.container.querySelector<HTMLInputElement>(
        ".comparison-strict-attribution input",
      )?.checked,
    ).toBe(true);
    expect(
      harness.container.querySelector<HTMLInputElement>(
        "#comparison-suite-seed-batches",
      )?.value,
    ).toBe("2");
    expect(
      harness.container.querySelector<HTMLInputElement>(
        ".comparison-advanced input[type='checkbox']",
      )?.checked,
    ).toBe(true);
    expect(previewComparison.mock.calls.at(-1)?.[0]).toMatchObject({
      sampling_profile: "canonical",
      strict_attribution: true,
      seed_batches: 2,
      sampler: "heunpp2",
      scheduler: "sgm_uniform",
      steps: 27,
    });
    harness.unmount();
  });

  it("restores every configuration from a retained N-way matrix", async () => {
    const matrixRun: ComparisonRun = {
      ...run,
      configurations: [
        {
          id: "configuration-a",
          label: "Configuration A",
          model: "base.safetensors",
          loras: [],
        },
        {
          id: "configuration-b",
          label: "Configuration B",
          model: "target.safetensors",
          loras: [],
        },
        {
          id: "configuration-c",
          label: "Configuration C",
          model: "base.safetensors",
          loras: [{ ...target, strengths: [0.8] }],
        },
      ],
      target_model: "target.safetensors",
      target_loras: [],
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...matrixRun, case_count: 1, job_count: 3 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: matrixRun });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });

    const harness = await mount();
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Manage comparison"]',
      )?.click();
    });
    await harness.act(async () => {
      button(harness, "Reuse settings")?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    const cards = harness.container.querySelectorAll(
      ".comparison-config-card",
    );
    expect(cards).toHaveLength(3);
    expect(
      harness.container.querySelector(
        "#comparison-configuration-3-model",
      )?.textContent,
    ).toContain("base.safetensors");
    expect(cards[2]?.querySelector(".comparison-stack__member")?.textContent)
      .toContain("IU");
    expect(previewComparison.mock.calls.at(-1)?.[0]).toEqual({
      kind: "suite",
      configurations: [
        { model: "base.safetensors", loras: [] },
        { model: "target.safetensors", loras: [] },
        {
          model: "base.safetensors",
          loras: [{ id: target.id, strength: 0.8 }],
        },
      ],
      template_id: "template.visual-content@1",
      protocol: "quick",
      seed_batches: 1,
      sampling_profile: "canonical",
      sampler: "euler",
      scheduler: "beta",
      steps: 8,
      width: 1024,
      height: 1024,
      include_sensitive: false,
    });
    harness.unmount();
  });

  it("reconstructs a retained custom strength sweep exactly", async () => {
    const sweepRun: ComparisonRun = {
      ...run,
      name: "IU · strength sweep",
      kind: "sweep",
      base_loras: [],
      target_model: "base.safetensors",
      target_loras: [{ ...target, strengths: [0.4, 0.7, 1] }],
      sweep: {
        lora_id: target.id,
        strengths: [0, 0.4, 0.7, 1],
        strength_start: 0.4,
        strength_end: 1,
        strength_step: 0.3,
        seed_batches: 3,
        prompt_source: "custom",
        scenario_id: null,
        prompt: "One fixed portrait prompt.",
      },
      progress: {
        state: "succeeded",
        completed: 12,
        total: 12,
        succeeded: 12,
        failed: 0,
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...sweepRun, case_count: 3, job_count: 12 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: sweepRun });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });
    const harness = await mount();

    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Manage comparison"]',
      )?.click();
    });
    await harness.act(async () => {
      button(harness, "Reuse settings")?.click();
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    });

    expect(
      harness.container.querySelector(
        '.comparison-workflow-picker [aria-pressed="true"]',
      )?.textContent,
    ).toContain("Strength sweep");
    expect(
      harness.container.querySelector<HTMLTextAreaElement>(
        "#comparison-sweep-prompt",
      )?.value,
    ).toBe("One fixed portrait prompt.");
    expect(previewComparison.mock.calls.at(-1)?.[0]).toMatchObject({
      kind: "sweep",
      sweep_lora: target.id,
      prompt: "One fixed portrait prompt.",
      strength_start: 0.4,
      strength_end: 1,
      strength_step: 0.3,
      seed_batches: 3,
    });
    harness.unmount();
  });

  it("guards deletion and selects the empty state after deleting the last run", async () => {
    const completedRun: ComparisonRun = {
      ...run,
      progress: {
        state: "succeeded",
        completed: 2,
        total: 2,
        succeeded: 2,
        failed: 0,
      },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: [{ ...completedRun, case_count: 1, job_count: 2 }],
    });
    vi.spyOn(api, "comparison").mockResolvedValue({ run: completedRun });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });
    const remove = vi.spyOn(api, "deleteComparison").mockResolvedValue();

    const harness = await mount();
    await harness.act(async () => {
      harness.container.querySelector<HTMLButtonElement>(
        'button[aria-label="Manage comparison"]',
      )?.click();
    });
    await harness.act(async () => {
      button(harness, "Delete comparison")?.click();
    });
    expect(document.querySelector(".comparison-run-dialog")?.textContent)
      .toContain("This cannot be undone.");
    await harness.act(async () => {
      button(harness, "Delete")?.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(remove).toHaveBeenCalledWith(completedRun.id);
    expect(harness.container.textContent).toContain(
      "Start a comparison",
    );
    expect(
      window.localStorage.getItem("imago-studio:selected-comparison"),
    ).toBeNull();
    expect(document.querySelector(".comparison-run-dialog")).toBeNull();
    harness.unmount();
  });

  it("searches the full history and restores its last selection", async () => {
    const materialRun: ComparisonRun = {
      ...run,
      id: "fedcba9876543210fedcba9876543210",
      name: "Material texture · Standard",
      protocol: "standard",
      profile: detailTarget.evaluation.profile,
      target_loras: [{ ...detailTarget, strengths: [0.8] }],
      created_at: "2025-12-01T00:00:00Z",
    };
    const summaries = [run, materialRun].map((item) => ({
      ...item,
      case_count: item.cases.length,
      job_count: item.cases.reduce(
        (count, comparisonCase) =>
          count + comparisonCase.variants.length,
        0,
      ),
    }));
    vi.spyOn(api, "currentComparisonOptions").mockResolvedValue({
      options: { ...options, loras: [target, detailTarget] },
    });
    vi.spyOn(api, "comparisons").mockResolvedValue({
      runs: summaries,
    });
    const loadRun = vi.spyOn(api, "comparison")
      .mockImplementation(async (id) => ({
        run: id === materialRun.id ? materialRun : run,
      }));
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });

    const harness = await mount();
    await openControls(harness, "All");
    expect(
      harness.container.querySelector(".comparison-history")
        ?.getAttribute("data-scroll-region"),
    ).toBeNull();
    expect(
      harness.container.querySelector(".comparison-history__list")
        ?.getAttribute("data-scroll-region"),
    ).toBe("comparison-list");
    const search = harness.container.querySelector<HTMLInputElement>(
      'input[placeholder="Search comparisons"]',
    );
    expect(search).not.toBeNull();
    await harness.act(async () => {
      if (search) setNativeValue(search, "细节 standard");
    });

    expect(harness.container.textContent).toContain(
      "1 of 2 comparisons",
    );
    expect(harness.container.textContent).toContain(
      "Material texture · Standard",
    );
    expect(
      harness.container.querySelector(".comparison-history__list")
        ?.textContent,
    ).not.toContain("IU · Quick");

    await harness.act(async () => {
      button(harness, "Material texture · Standard")?.click();
      await Promise.resolve();
    });
    expect(
      window.localStorage.getItem("imago-studio:selected-comparison"),
    ).toBe(materialRun.id);
    harness.unmount();

    const restored = await mount();
    expect(loadRun).toHaveBeenCalledWith(
      materialRun.id,
      expect.any(AbortSignal),
    );
    expect(
      restored.container.querySelector(".comparison__current")?.textContent,
    ).toContain("Material texture · Standard");
    restored.unmount();
  });
});
