import { afterEach, describe, expect, it, vi } from "vitest";

import {
  parsePromptFileLines,
  slotValidationIssues,
  uploadKindForSlot,
} from "../src/features/workflows/domain";
import { api } from "../src/lib/api";
import {
  resolveBackendCapabilities,
  validateGenerationForm,
} from "../src/lib/generation";
import type {
  WorkflowRun,
  WorkflowRunPreview,
  WorkflowTemplate,
} from "../src/types/api";
import { WorkflowsView } from "../src/views/WorkflowsView";
import {
  backendFor,
  DEFAULT_FORM,
  IDEOGRAM_MODEL,
  MODEL_BACKENDS,
  QWEN_MODEL,
} from "./backendFixtures";
import { render } from "./harness";

const FANOUT_TEMPLATE: WorkflowTemplate = {
  id: "wedding-studio-set",
  name: "Wedding Studio Set",
  description: "Generate a bridal editorial series reusing one portrait.",
  category: "portrait-set",
  execution_mode: "fanout",
  required_reference_mode: "instruction",
  slots: [
    {
      key: "subject",
      label: "Subject portrait",
      role: "source",
      required: true,
      multiple: false,
      max_items: 1,
      mask: false,
      fallback_text: "the person",
      description: "Upload one clear portrait.",
    },
  ],
  shots: [
    {
      id: "chapel",
      label: "Chapel portrait",
      prompt: "Bridal portrait of {{subject}} in soft chapel light.",
      enabled: true,
    },
    {
      id: "garden",
      label: "Garden veil",
      prompt: "Golden hour garden portrait of {{subject}}.",
      enabled: true,
    },
  ],
  default_prompt: "",
  defaults: {
    width: 1024,
    height: 1536,
    use_source_size: false,
    seed_strategy: "incremental",
    toggles: { snapback: false },
  },
  builtin: true,
  created_at: "2026-05-01T00:00:00Z",
  updated_at: "2026-05-01T00:00:00Z",
  eligible_models: [IDEOGRAM_MODEL, QWEN_MODEL],
  recommended_model: IDEOGRAM_MODEL,
};

const PROMPT_FILE_TEMPLATE: WorkflowTemplate = {
  id: "prompt-file-batch",
  name: "Prompt File + References",
  description: "Run one job per prompt line with shared references.",
  category: "batch-edit",
  execution_mode: "prompt_file",
  required_reference_mode: "instruction",
  slots: [
    {
      key: "refs",
      label: "Reference images",
      role: "source",
      overflow_role: "reference",
      required: true,
      multiple: true,
      max_items: 4,
      mask: false,
      fallback_text: "the reference image",
      description: "Upload up to 4 shared references.",
    },
  ],
  shots: [],
  default_prompt: "",
  defaults: {
    width: 1024,
    height: 1024,
    use_source_size: false,
    seed_strategy: "incremental",
  },
  builtin: true,
  created_at: "2026-05-01T00:00:00Z",
  updated_at: "2026-05-01T00:00:00Z",
  eligible_models: [IDEOGRAM_MODEL, QWEN_MODEL],
  recommended_model: IDEOGRAM_MODEL,
};

const SAMPLE_RUN: WorkflowRun = {
  id: "11111111111111111111111111111111",
  name: "Wedding Studio Set",
  template_id: "wedding-studio-set",
  template_name: "Wedding Studio Set",
  category: "portrait-set",
  execution_mode: "fanout",
  required_reference_mode: "instruction",
  model: IDEOGRAM_MODEL,
  output_subdir: "workflows/11111111111111111111111111111111",
  created_at: "2026-05-01T10:00:00Z",
  slots: { subject: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
  reference_ids: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],
  settings: { width: 1024, height: 1536, toggles: { snapback: false } },
  status: "queued",
  counts: {
    total: 2,
    queued: 2,
    running: 0,
    succeeded: 0,
    failed: 0,
    cancelled: 0,
    missing: 0,
  },
  items: [
    {
      index: 0,
      shot_id: "chapel",
      label: "Chapel portrait",
      prompt: "Bridal portrait of image 1 in soft chapel light.",
      template_prompt: "Bridal portrait of {{subject}} in soft chapel light.",
      seed: 100,
      references: { source: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
      job_id: "job-0",
      attempts: 1,
      state: "queued",
      error: null,
      created_at: "2026-05-01T10:00:00Z",
      finished_at: null,
      outputs: [],
    },
    {
      index: 1,
      shot_id: "garden",
      label: "Garden veil",
      prompt: "Golden hour garden portrait of image 1.",
      template_prompt: "Golden hour garden portrait of {{subject}}.",
      seed: 101,
      references: { source: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
      job_id: "job-1",
      attempts: 1,
      state: "queued",
      error: null,
      created_at: "2026-05-01T10:00:00Z",
      finished_at: null,
      outputs: [],
    },
  ],
};

function findButton(container: HTMLElement, text: string): HTMLButtonElement {
  const buttons = [...container.querySelectorAll("button")];
  const match = buttons.find((btn) => btn.textContent?.includes(text));
  if (!match) {
    throw new Error(`Button containing "${text}" not found`);
  }
  return match;
}

function setInputValue(
  el: HTMLInputElement | HTMLTextAreaElement,
  value: string,
): void {
  const proto =
    el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

describe("workflows domain & snapback capability", () => {
  it("routes slot uploads to the right backend reference endpoint", () => {
    expect(uploadKindForSlot({ role: "mask", mask: true }, "inpaint")).toBe(
      "mask",
    );
    expect(uploadKindForSlot({ role: "source", mask: false }, "instruction")).toBe(
      "source",
    );
    expect(
      uploadKindForSlot({ role: "source", mask: false }, "remove_background"),
    ).toBe("source");
    expect(
      uploadKindForSlot({ role: "style", mask: false }, "style_reference"),
    ).toBe("identity");
  });

  it("parses prompt files ignoring blanks and # comments", () => {
    expect(
      parsePromptFileLines("# Header comment\n\n  Shot one {{ref1}} \n# Skip\nShot two"),
    ).toEqual(["Shot one {{ref1}}", "Shot two"]);
  });

  it("validates missing slots and prompt lines", () => {
    expect(slotValidationIssues(FANOUT_TEMPLATE, {}, "", "")).toEqual([
      "Subject portrait",
    ]);
    expect(
      slotValidationIssues(
        PROMPT_FILE_TEMPLATE,
        { refs: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
        "# comment only\n",
        "",
      ),
    ).toEqual(["Prompt lines"]);
  });

  it("emits params.snapback only for models that declare the snapback toggle", () => {
    const ideogramBackend = backendFor(IDEOGRAM_MODEL);
    const qwenBackend = backendFor(QWEN_MODEL);
    expect(resolveBackendCapabilities(ideogramBackend).supportsSnapback).toBe(true);
    expect(resolveBackendCapabilities(qwenBackend).supportsSnapback).toBe(false);

    const ideogramResult = validateGenerationForm(
      {
        ...DEFAULT_FORM,
        prompt: "Editorial portrait",
        model: IDEOGRAM_MODEL,
        width: "1024",
        height: "1024",
        steps: String(ideogramBackend.default_steps),
        cfg: String(ideogramBackend.default_cfg),
        sampler: ideogramBackend.default_sampler,
        scheduler: ideogramBackend.default_scheduler ?? "",
        decodeVae: "",
        snapback: false,
      },
      "en-US",
      { backend: ideogramBackend },
    );
    expect(ideogramResult.errors).toEqual({});
    expect(ideogramResult.payload?.params?.snapback).toBe(false);

    const qwenResult = validateGenerationForm(
      {
        ...DEFAULT_FORM,
        prompt: "Editorial portrait",
        model: QWEN_MODEL,
        width: "1024",
        height: "1024",
        steps: String(qwenBackend.default_steps),
        cfg: String(qwenBackend.default_cfg),
        sampler: qwenBackend.default_sampler,
        scheduler: qwenBackend.default_scheduler ?? "",
        decodeVae: "",
        snapback: false,
      },
      "en-US",
      { backend: qwenBackend },
    );
    expect(qwenResult.errors).toEqual({});
    expect(qwenResult.payload?.params).not.toHaveProperty("snapback");
  });
});

describe("WorkflowsView end-to-end UI flow", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("walks through template selection, upload, preview, launch, retry, and cancel", async () => {
    const preview: WorkflowRunPreview = {
      name: "Wedding Studio Set",
      template_id: "wedding-studio-set",
      template_name: "Wedding Studio Set",
      execution_mode: "fanout",
      model: IDEOGRAM_MODEL,
      settings: { width: 1024, height: 1536, toggles: { snapback: false } },
      item_count: 2,
      reference_count: 1,
      items: [
        {
          index: 0,
          shot_id: "chapel",
          label: "Chapel portrait",
          prompt: "Bridal portrait of image 1 in soft chapel light.",
          seed: 100,
          references: { source: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
        },
        {
          index: 1,
          shot_id: "garden",
          label: "Garden veil",
          prompt: "Golden hour garden portrait of image 1.",
          seed: 101,
          references: { source: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
        },
      ],
    };

    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      version: 1,
      templates: [FANOUT_TEMPLATE, PROMPT_FILE_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL, QWEN_MODEL],
      model_backends: {
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
        [QWEN_MODEL]: MODEL_BACKENDS[QWEN_MODEL],
      },
      sizes: [
        {
          ratio: "2:3",
          label: "Portrait",
          width: 1024,
          height: 1536,
          orientation: "portrait",
        },
      ],
      enhancement_presets: [],
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({ runs: [] });
    const uploadSpy = vi.spyOn(api, "uploadEditReference").mockResolvedValue({
      reference: {
        id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        url: "/v1/identity-references/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      },
    });
    const previewSpy = vi
      .spyOn(api, "previewWorkflowRun")
      .mockResolvedValue({ preview });
    const createRunSpy = vi
      .spyOn(api, "createWorkflowRun")
      .mockResolvedValue({ run: SAMPLE_RUN });
    vi.spyOn(api, "workflowRun").mockResolvedValue({ run: SAMPLE_RUN });
    const retrySpy = vi.spyOn(api, "retryWorkflowRunItem").mockResolvedValue({
      run: {
        ...SAMPLE_RUN,
        items: SAMPLE_RUN.items?.map((item) =>
          item.index === 0 ? { ...item, attempts: 2 } : item,
        ),
      },
    });
    const cancelSpy = vi.spyOn(api, "cancelWorkflowRun").mockResolvedValue({
      run: {
        ...SAMPLE_RUN,
        status: "cancelled",
        counts: { ...SAMPLE_RUN.counts, queued: 0, cancelled: 2 },
      },
      cancelled_job_ids: ["job-0", "job-1"],
    });

    const onNotify = vi.fn();
    const onOpenGallery = vi.fn();
    const harness = render(
      <WorkflowsView
        jobsVersion={0}
        focus={null}
        onFocusHandled={() => {}}
        onOpenGallery={onOpenGallery}
        onNotify={onNotify}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
    });

    // Step 1: Select Wedding Studio Set
    expect(harness.container.textContent).toContain("Wedding Studio Set");
    await harness.act(() => {
      findButton(harness.container, "Use template").click();
    });

    // Step 2: Upload a photo into the Subject portrait slot
    const fileInput = harness.container.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement;
    expect(fileInput).not.toBeNull();
    const file = new File(["fake-png"], "bride.png", { type: "image/png" });
    Object.defineProperty(fileInput, "files", {
      value: [file],
      configurable: true,
    });
    await harness.act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
      await Promise.resolve();
    });

    expect(uploadSpy).toHaveBeenCalledTimes(1);
    expect(uploadSpy.mock.calls[0][1]).toBe("source");

    // Advance to Step 3 (Review & configure)
    await harness.act(() => {
      findButton(harness.container, "Review & configure").click();
    });

    // Wait for debounced preview call
    await harness.act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 250));
    });
    expect(previewSpy).toHaveBeenCalled();
    expect(harness.container.textContent).toContain(
      "Bridal portrait of image 1 in soft chapel light.",
    );

    // Launch run
    await harness.act(async () => {
      findButton(harness.container, "Launch 2 jobs").click();
      await Promise.resolve();
    });
    expect(createRunSpy).toHaveBeenCalledTimes(1);
    expect(createRunSpy.mock.calls[0][0].template_id).toBe("wedding-studio-set");

    // Switched to Runs monitor automatically
    expect(harness.container.textContent).toContain("Chapel portrait");

    // Retry first item
    await harness.act(async () => {
      findButton(harness.container, "Retry").click();
      await Promise.resolve();
    });
    expect(retrySpy).toHaveBeenCalledWith(SAMPLE_RUN.id, 0, {});

    // Cancel queued items
    await harness.act(async () => {
      findButton(harness.container, "Cancel queued").click();
      await Promise.resolve();
    });
    expect(cancelSpy).toHaveBeenCalledWith(SAMPLE_RUN.id);

    harness.unmount();
  });

  it("supports prompt-file token chips and saving custom templates", async () => {
    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      version: 1,
      templates: [PROMPT_FILE_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL],
      model_backends: {
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
      },
      sizes: [],
      enhancement_presets: [],
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({
      references: [
        {
          id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
          url: "/v1/identity-references/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        },
      ],
    });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({ runs: [] });
    const createTemplateSpy = vi
      .spyOn(api, "createWorkflowTemplate")
      .mockResolvedValue({ template: FANOUT_TEMPLATE });

    const harness = render(
      <WorkflowsView
        jobsVersion={0}
        focus={null}
        onFocusHandled={() => {}}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
    });

    // Open New Template modal and save
    await harness.act(() => {
      findButton(harness.container, "New template").click();
    });
    const nameInput = harness.container.querySelector(
      '.workflow-editor-modal input[type="text"]',
    ) as HTMLInputElement;
    expect(nameInput).not.toBeNull();
    await harness.act(() => {
      setInputValue(nameInput, "My Custom Pack");
    });
    await harness.act(async () => {
      findButton(harness.container, "Save template").click();
      await Promise.resolve();
    });
    expect(createTemplateSpy).toHaveBeenCalledTimes(1);
    expect(createTemplateSpy.mock.calls[0][0].name).toBe("My Custom Pack");

    // Select Prompt File template, attach a recent ref, and click {{ref1}} chip
    await harness.act(() => {
      findButton(harness.container, "Use template").click();
    });
    await harness.act(() => {
      findButton(harness.container, "Pick recent").click();
    });
    await harness.act(() => {
      const recentBtn = harness.container.querySelector(
        ".workflow-recent-picker__item",
      ) as HTMLButtonElement;
      recentBtn.click();
    });
    await harness.act(() => {
      findButton(harness.container, "{{ref1}}").click();
    });
    const textarea = harness.container.querySelector(
      ".workflow-prompt-textarea",
    ) as HTMLTextAreaElement;
    expect(textarea.value).toContain("{{ref1}}");
    expect(harness.container.textContent).toContain("1 prompt lines ready");

    harness.unmount();
  });
});
