import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useState } from "react";

import { api } from "../src/lib/api";
import type {
  ComparisonEvaluationProfile,
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonRun,
  ComparisonTemplate,
} from "../src/types/api";
import {
  CompareView,
  type ComparisonFocus,
} from "../src/views/CompareView";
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
      category: "character",
      effect_mode: "identity-triggered",
      protocols: ["quick", "standard", "deep"],
      supports_sensitive: false,
      requires_sensitive: false,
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
    profile: {
      ...target.evaluation.profile!,
      id: "image.material-texture@1",
      label: "Material detail",
      native_label: "材质细节",
      category: "image-control",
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
};

const options: ComparisonOptions = {
  models: ["base.safetensors", "target.safetensors"],
  default_model: "base.safetensors",
  loras: [target],
  catalog_version: "evaluation-catalog@1",
  scenarios: [scenario],
  profiles: [target.evaluation.profile!],
  templates: [
    {
      ...target.evaluation.profile!,
      id: "template.visual-content@1",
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
    max_renders: 64,
    max_pixels: 128 * 1024 * 1024,
    max_sweep_strengths: 12,
    max_sweep_batches: 4,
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
};

const run: ComparisonRun = {
  schema: 1,
  id: "0123456789abcdef0123456789abcdef",
  name: "IU · Quick",
  kind: "suite",
  category: "suite",
  suite: "quick",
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
  category: "suite",
  suite: "deep",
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

function setNativeValue(node: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(
    HTMLInputElement.prototype,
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
  window.localStorage.removeItem("krea2-studio:selected-comparison");
});

afterEach(() => {
  window.localStorage.removeItem("krea2-studio:selected-comparison");
  vi.restoreAllMocks();
});

describe("CompareView", () => {
  it("retries the index after its initial request fails", async () => {
    window.localStorage.setItem(
      "krea2-studio:selected-comparison",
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
        options,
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
      options,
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
      options,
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
        base_model: "base.safetensors",
        base_loras: [],
        target_model: "target.safetensors",
        target_loras: [],
        template_id: "template.visual-content@1",
        protocol: "quick",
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
    harness.unmount();
  });

  it("queues a template matrix with matched render settings", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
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
      base_model: "base.safetensors",
      base_loras: [],
      target_model: "target.safetensors",
      target_loras: [],
      template_id: "template.visual-content@1",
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
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    harness.unmount();
  });

  it("queues model-only configurations without LoRA targets", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
      runs: [],
    });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({ preview });
    const modelRun: ComparisonRun = {
      ...run,
      kind: "suite",
      category: "suite",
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
      base_model: "base.safetensors",
      base_loras: [],
      target_model: "target.safetensors",
      target_loras: [],
      template_id: "template.visual-content@1",
      protocol: "quick",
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
      base_model: "base.safetensors",
      base_loras: [],
      target_model: "target.safetensors",
      target_loras: [],
      template_id: "template.visual-content@1",
      protocol: "quick",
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
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options: {
        ...options,
        profiles: [...options.profiles, poseTemplateProfile],
        templates: [...options.templates, poseTemplate],
      },
      runs: [],
    });
    const previewComparison = vi.spyOn(api, "previewComparison")
      .mockResolvedValue({
        preview: {
          ...poseTemplatePreview,
          kind: "suite",
          category: "suite",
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
      category: "suite",
      suite: "deep",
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
        base_model: "base.safetensors",
        base_loras: [],
        target_model: "target.safetensors",
        target_loras: [],
        template_id: poseTemplate.id,
        protocol: "deep",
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
      base_model: "base.safetensors",
      base_loras: [],
      target_model: "target.safetensors",
      target_loras: [],
      template_id: poseTemplate.id,
      protocol: "deep",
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
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options: {
        ...options,
        profiles: [...options.profiles, poseTemplateProfile],
        templates: [...options.templates, poseTemplate],
      },
      runs: [],
    });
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

  it("explains the people and character template in plain Chinese", async () => {
    const peopleTemplate: ComparisonTemplate = {
      ...target.evaluation.profile!,
      id: "template.people-consistency@1",
      label: "People and character consistency",
      native_label: "人物与角色稳定性",
      category: "suite",
      effect_mode: "configuration-comparison",
      protocols: ["quick", "standard", "deep"],
      scenario_count: 12,
      budgets: { quick: 4, standard: 8, deep: 12 },
    };
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options: {
        ...options,
        templates: [...options.templates, peopleTemplate],
      },
      runs: [],
    });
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
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options: {
        ...options,
        loras: [target, detailTarget],
      },
      runs: [],
    });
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
      base_model: "base.safetensors",
      base_loras: [],
      target_model: "target.safetensors",
      target_loras: [
        { id: target.id, strength: 1 },
        { id: detailTarget.id, strength: 0.8 },
      ],
      template_id: "template.visual-content@1",
      protocol: "quick",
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
      options,
      runs: [],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({
      preview: {
        ...preview,
        kind: "sweep",
        category: "sweep",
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

  it("requires explicit adult consent for a sensitive LoRA", async () => {
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options: {
        ...options,
        loras: [target, sensitiveTarget],
      },
      runs: [],
    });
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
      options,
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
      options,
      runs: [],
    });
    vi.spyOn(api, "previewComparison").mockResolvedValue({ preview });

    const harness = await mount("zh-CN");
    await openControls(harness, "新建");

    expect(document.body.textContent).toContain("新建对比");
    expect(document.body.textContent).toContain("李知恩");
    expect(document.body.textContent).toContain("新建一个对比");
    expect(document.body.textContent).toContain("两套配置批量对比");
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
      options,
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
    expect(harness.container.querySelector(".comparison-sidebar")).not.toBeNull();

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
      options,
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
              origin: "job",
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
      options,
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
              origin: "job",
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
      options,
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
    const modeSwitch = imageDialog?.querySelector<HTMLButtonElement>(
      '[role="switch"][aria-label="Viewer mode"]',
    );
    expect(modeSwitch).not.toBeNull();
    expect(modeSwitch?.classList.contains(
      "comparison-image-viewer__mode-switch",
    )).toBe(true);
    expect(modeSwitch?.getAttribute("aria-checked")).toBe("true");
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
    expect(imageDialog?.querySelector("h2")?.textContent).toBe("Baseline");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__meta")
        ?.textContent,
    ).toContain("euler/beta");
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__prompt")
        ?.textContent,
    ).toContain(scenario.prompt);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info img"),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info")
        ?.contains(imageDialog.querySelector(".comparison-image-viewer__close")!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info")
        ?.contains(
          imageDialog.querySelector('[aria-label="Previous group"]')!,
        ),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info")
        ?.contains(imageDialog.querySelector('[aria-label="Next group"]')!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__content")?.parentElement,
    ).toBe(
      imageDialog?.querySelector(".comparison-image-viewer__info"),
    );
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__state"),
    ).toBeNull();
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__close")
        ?.textContent,
    ).toContain("Close");
    const viewerFooter = imageDialog?.querySelector(
      ".comparison-image-viewer__content footer",
    );
    expect(viewerFooter?.lastElementChild).toBe(
      imageDialog?.querySelector(".comparison-image-viewer__close"),
    );
    expect(
      imageDialog?.querySelector('[aria-label="Previous group"]')
        ?.parentElement?.classList.contains("comparison-image-viewer__paging"),
    ).toBe(true);
    expect(imageDialog?.querySelectorAll("button")).toHaveLength(6);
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
      [...imageDialog!.querySelectorAll<HTMLButtonElement>("button")]
        .find((item) => item.textContent?.includes("Single"))
        ?.click();
    });
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__layout")
        ?.getAttribute("data-view-mode"),
    ).toBe("single");
    expect(modeSwitch?.getAttribute("aria-checked")).toBe("false");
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
      imageDialog?.querySelector(".comparison-image-viewer__info")
        ?.contains(imageDialog.querySelector('[aria-label="Previous image"]')!),
    ).toBe(true);
    expect(
      imageDialog?.querySelector(".comparison-image-viewer__info")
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
    expect(harness.container.querySelector(".comparison-sidebar")).not.toBeNull();
    expect(
      harness.container.querySelector(
        'button[aria-label="Close comparison sidebar"]',
      )?.getAttribute("aria-expanded"),
    ).toBe("true");
    harness.unmount();
  });

  it("renames a retained run and reuses its exact settings without crowding the grid", async () => {
    const completedRun: ComparisonRun = {
      ...run,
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
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options,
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
        'input[type="checkbox"]',
      )?.checked,
    ).toBe(true);
    expect(previewComparison.mock.calls.at(-1)?.[0]).toMatchObject({
      sampling_profile: "canonical",
      sampler: "heunpp2",
      scheduler: "sgm_uniform",
      steps: 27,
    });
    harness.unmount();
  });

  it("reconstructs a retained custom strength sweep exactly", async () => {
    const sweepRun: ComparisonRun = {
      ...run,
      name: "IU · strength sweep",
      kind: "sweep",
      category: "sweep",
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
      options,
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
      options,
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
    expect(document.querySelector('[role="dialog"]')?.textContent)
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
      window.localStorage.getItem("krea2-studio:selected-comparison"),
    ).toBeNull();
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    harness.unmount();
  });

  it("searches the full history and restores its last selection", async () => {
    const materialRun: ComparisonRun = {
      ...run,
      id: "fedcba9876543210fedcba9876543210",
      name: "Material texture · Standard",
      category: "image-control",
      suite: "standard",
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
    vi.spyOn(api, "comparisons").mockResolvedValue({
      options: { ...options, loras: [target, detailTarget] },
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
      window.localStorage.getItem("krea2-studio:selected-comparison"),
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
