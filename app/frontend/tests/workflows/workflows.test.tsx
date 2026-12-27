import { afterEach, describe, expect, it, vi } from "vitest";

import {
  chainTargetTemplates,
  defaultVariableValues,
  parseImportedTemplateJson,
  parsePromptFileLines,
  shotLabel,
  slotValidationIssues,
  templateDescription,
  templateTitle,
  templateToExportJson,
  uploadKindForSlot,
  variableOptionLabel,
  primaryPhotoSlot,
} from "../../src/features/workflows/domain";
import { api, invalidateStudioConfiguration } from "../../src/lib/api";
import {
  resolveBackendCapabilities,
  validateGenerationForm,
} from "../../src/lib/generation";
import type {
  ComposerOptions,
  ModelBackend,
  SizePresetOption,
  WorkflowRun,
  WorkflowRunPreview,
  WorkflowTemplate,
} from "../../src/types/api";
import { GalleryPickerModal } from "../../src/features/workflows/components/GalleryPickerModal";
import { WorkflowsView } from "../../src/views/WorkflowsView";
import {
  backendFor,
  composerOptions,
  DEFAULT_FORM,
  GENERATION_DEFAULTS,
  IDEOGRAM_MODEL,
  KREA2_MODEL,
  MODEL_BACKENDS,
  QWEN_MODEL,
  WORKFLOW_CATALOG,
} from "../backendFixtures";
import { render } from "../harness";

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

/** The button containing ``text`` in ``container``, else in a dialog the
 * view opened (dialogs render in a portal on the document body). */
function findButton(container: HTMLElement, text: string): HTMLButtonElement {
  const buttons = [
    ...container.querySelectorAll("button"),
    ...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'),
  ];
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
    const sourceCanvas = { source_canvas: true };
    const conditioning = { source_canvas: false };
    expect(uploadKindForSlot({ role: "mask", mask: true }, sourceCanvas)).toBe(
      "mask",
    );
    expect(uploadKindForSlot({ role: "image", mask: false }, sourceCanvas)).toBe(
      "source",
    );
    expect(uploadKindForSlot({ role: "source", mask: false }, conditioning)).toBe(
      "source",
    );
    expect(
      uploadKindForSlot({ role: "style", mask: false }, conditioning),
    ).toBe("identity");
    expect(uploadKindForSlot({ role: "style", mask: false }, undefined)).toBe(
      "identity",
    );
  });

  it("parses prompt files ignoring blanks and # comments", () => {
    expect(
      parsePromptFileLines("# Header comment\n\n  Shot one {{ref1}} \n# Skip\nShot two"),
    ).toEqual(["Shot one {{ref1}}", "Shot two"]);
  });

  it("validates missing slots, required variables, and prompt lines", () => {
    expect(slotValidationIssues(FANOUT_TEMPLATE, {}, "", "")).toEqual([
      "Subject portrait",
    ]);
    const withRequiredVar: WorkflowTemplate = {
      ...FANOUT_TEMPLATE,
      variables: [
        {
          key: "target_language",
          label: "Target language",
          kind: "text",
          default: "",
          required: true,
          placeholder: "Japanese",
          description: "",
          options: [],
        },
        {
          key: "bg_color",
          label: "Backdrop",
          kind: "select",
          default: "White",
          required: false,
          placeholder: "",
          description: "",
          options: [
            {
              value: "pure white studio backdrop",
              label: "Studio white",
              i18n: { "zh-CN": { label: "纯白影棚" } },
            },
            {
              value: "deep navy backdrop",
              label: "Studio blue",
              i18n: { "zh-CN": { label: "深蓝影棚" } },
            },
          ],
        },
      ],
    };
    expect(defaultVariableValues(withRequiredVar)).toEqual({
      target_language: "",
      bg_color: "White",
    });
    expect(
      variableOptionLabel(withRequiredVar.variables![1].options![0], "zh-CN"),
    ).toBe("纯白影棚");
    expect(
      variableOptionLabel(withRequiredVar.variables![1].options![0], "en-US"),
    ).toBe("Studio white");
    expect(
      slotValidationIssues(
        withRequiredVar,
        { subject: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
        "",
        "",
        { target_language: "  ", bg_color: "White" },
      ),
    ).toEqual(["Target language"]);
    expect(
      slotValidationIssues(
        PROMPT_FILE_TEMPLATE,
        { refs: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
        "# comment only\n",
        "",
      ),
    ).toEqual(["Prompt lines"]);
  });

  it("ranks next-stage templates declaratively via produces/accepts tags", () => {
    const cutoutRun: WorkflowRun = {
      ...SAMPLE_RUN,
      template_id: "batch-remove-background",
      category: "cutout",
      produces: ["cutout"],
    };
    const ecommerceTpl: WorkflowTemplate = {
      ...FANOUT_TEMPLATE,
      id: "ecommerce-product-scenes",
      name: "E-commerce Product Scene Pack",
      category: "ecommerce",
      accepts: ["cutout", "product"],
    };
    const genericTpl: WorkflowTemplate = {
      ...FANOUT_TEMPLATE,
      id: "generic-any-tpl",
      name: "Generic Batch",
      accepts: ["any"],
    };
    const ordered = chainTargetTemplates(cutoutRun, [
      FANOUT_TEMPLATE,
      genericTpl,
      ecommerceTpl,
    ]);
    expect(ordered.map((tpl) => tpl.id)).toEqual([
      "ecommerce-product-scenes",
      "generic-any-tpl",
      "wedding-studio-set",
    ]);
  });

  it("resolves catalog i18n with locale fallback and round-trips portable template JSON", () => {
    const localizedTpl: WorkflowTemplate = {
      ...FANOUT_TEMPLATE,
      produces: ["portrait"],
      accepts: ["portrait", "any"],
      i18n: {
        "zh-CN": {
          name: "婚纱写真套系",
          description: "上传人像照片生成多组婚纱风格大片。",
        },
      },
      shots: [
        {
          ...FANOUT_TEMPLATE.shots[0],
          width: 1024,
          height: 1536,
          i18n: { "zh-CN": { label: "教堂白纱" } },
        },
      ],
    };
    expect(templateTitle(localizedTpl, "zh-CN")).toBe("婚纱写真套系");
    expect(templateDescription(localizedTpl, "zh-CN")).toBe(
      "上传人像照片生成多组婚纱风格大片。",
    );
    expect(shotLabel(localizedTpl.shots[0], "zh-CN")).toBe("教堂白纱");
    expect(templateTitle(localizedTpl, "en-US")).toBe("Wedding Studio Set");

    const exported = templateToExportJson(localizedTpl);
    const parsed = parseImportedTemplateJson(exported, WORKFLOW_CATALOG.categories);
    expect(parsed.name).toBe("Wedding Studio Set");
    expect(parsed.produces).toEqual(["portrait"]);
    expect(parsed.accepts).toEqual(["portrait", "any"]);
    expect(parsed.shots?.[0].width).toBe(1024);
    expect(parsed.shots?.[0].height).toBe(1536);
    expect(() => parseImportedTemplateJson("not json", WORKFLOW_CATALOG.categories)).toThrow();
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

function mockWorkflowDefaults(overrides: {
  model_backends: Record<string, ModelBackend>;
  sizes?: SizePresetOption[];
  enhancement_presets?: ComposerOptions["enhancement"]["presets"];
}) {
  const base = composerOptions();
  vi.spyOn(api, "currentDefaults").mockResolvedValue({
    ...GENERATION_DEFAULTS,
    options: composerOptions({
      model_backends: overrides.model_backends,
      sizes: overrides.sizes ?? [],
      enhancement: {
        ...base.enhancement,
        presets: overrides.enhancement_presets ?? [],
      },
    }),
  });
}

describe("WorkflowsView end-to-end UI flow", () => {
  afterEach(() => {
    invalidateStudioConfiguration();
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
      ...WORKFLOW_CATALOG,
      version: 1,
      templates: [FANOUT_TEMPLATE, PROMPT_FILE_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL, QWEN_MODEL],
    });
    mockWorkflowDefaults({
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
      ...WORKFLOW_CATALOG,
      version: 1,
      templates: [PROMPT_FILE_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL],
    });
    mockWorkflowDefaults({
      model_backends: {
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
      },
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
    // Dialogs render in a portal on the document body.
    const nameInput = document.querySelector(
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

  it("renders template variables, descriptor-driven variant/strength controls, and one-click output chaining", async () => {
    const STRUCTURE_TEMPLATE: WorkflowTemplate = {
      id: "structure-restyling-set",
      name: "Structure-Locked Restyling Set",
      description: "Lock pose and layout while exploring visual styles.",
      category: "style-structure",
      execution_mode: "fanout",
      required_reference_mode: "structure",
      slots: [
        {
          key: "structure",
          label: "Composition guide",
          role: "structure",
          required: true,
          multiple: false,
          max_items: 1,
          mask: false,
          fallback_text: "the scene",
          description: "Upload one layout guide.",
        },
      ],
      variables: [
        {
          key: "subject_desc",
          label: "Subject note",
          kind: "text",
          default: "",
          required: true,
          placeholder: "e.g. a modernist villa",
          description: "Applied to each restyled shot.",
          options: [],
        },
        {
          key: "mood",
          label: "Lighting mood",
          kind: "select",
          default: "Golden hour",
          required: false,
          placeholder: "",
          description: "",
          options: [
            { value: "Golden hour", label: "Golden hour" },
            { value: "Blue hour", label: "Blue hour" },
          ],
        },
      ],
      shots: [
        {
          id: "oil",
          label: "Oil painting",
          prompt: "Oil painting of {{subject_desc}}, {{mood}}.",
          enabled: true,
        },
      ],
      default_prompt: "",
      defaults: {
        width: 1024,
        height: 1024,
        use_source_size: false,
        reference_variant: "fast",
        reference_strength: 0.9,
        seed_strategy: "incremental",
      },
      builtin: true,
      created_at: "2026-05-01T00:00:00Z",
      updated_at: "2026-05-01T00:00:00Z",
      eligible_models: [KREA2_MODEL],
      recommended_model: KREA2_MODEL,
    };

    const COMPLETED_RUN: WorkflowRun = {
      ...SAMPLE_RUN,
      id: "22222222222222222222222222222222",
      name: "Background Removal Batch",
      template_id: "batch-remove-background",
      template_name: "Batch Background Removal",
      category: "cutout",
      status: "completed",
      variables: { mood: "Golden hour" },
      counts: {
        total: 1,
        queued: 0,
        running: 0,
        succeeded: 1,
        failed: 0,
        cancelled: 0,
        missing: 0,
      },
      items: [
        {
          ...SAMPLE_RUN.items![0],
          state: "succeeded",
          outputs: [{ path: "/tmp/cutout.png" }],
        },
      ],
    };

    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      ...WORKFLOW_CATALOG,
      version: 2,
      templates: [STRUCTURE_TEMPLATE, FANOUT_TEMPLATE],
      installed_models: [KREA2_MODEL, IDEOGRAM_MODEL],
    });
    mockWorkflowDefaults({
      model_backends: {
        [KREA2_MODEL]: MODEL_BACKENDS[KREA2_MODEL],
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
      },
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({
      references: [
        {
          id: "cccccccccccccccccccccccccccccccc",
          url: "/v1/identity-references/cccccccccccccccccccccccccccccccc",
        },
      ],
    });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({ runs: [COMPLETED_RUN] });
    vi.spyOn(api, "workflowRun").mockResolvedValue({ run: COMPLETED_RUN });
    const previewSpy = vi.spyOn(api, "previewWorkflowRun").mockResolvedValue({
      preview: {
        name: "Structure-Locked Restyling Set",
        template_id: "structure-restyling-set",
        template_name: "Structure-Locked Restyling Set",
        execution_mode: "fanout",
        model: KREA2_MODEL,
        variables: { subject_desc: "a glass pavilion", mood: "Blue hour" },
        settings: {
          width: 1024,
          height: 1024,
          reference_variant: "fidelity",
          reference_strength: 0.75,
        },
        item_count: 1,
        reference_count: 1,
        items: [
          {
            index: 0,
            shot_id: "oil",
            label: "Oil painting",
            prompt: "Oil painting of a glass pavilion, Blue hour.",
            seed: 42,
            references: { structure: ["cccccccccccccccccccccccccccccccc"] },
          },
        ],
      },
    });
    const exportSpy = vi
      .spyOn(api, "exportWorkflowRunReferences")
      .mockResolvedValue({
        run_id: COMPLETED_RUN.id,
        kind: "identity",
        references: [
          {
            id: "dddddddddddddddddddddddddddddddd",
            url: "/v1/identity-references/dddddddddddddddddddddddddddddddd",
            source_item_index: 0,
            source_label: "Chapel portrait",
          },
        ],
        skipped_indices: [],
      });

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

    // Pick Structure-Locked Restyling Set
    await harness.act(() => {
      findButton(harness.container, "Use template").click();
    });

    // Bind slot from recent references
    await harness.act(() => {
      findButton(harness.container, "Pick recent").click();
    });
    await harness.act(() => {
      const recentBtn = harness.container.querySelector(
        ".workflow-recent-picker__item",
      ) as HTMLButtonElement;
      recentBtn.click();
    });

    // Required text variable blocks advancing until filled
    const reviewBtn = findButton(harness.container, "Review & configure");
    expect(reviewBtn.disabled).toBe(true);
    expect(harness.container.textContent).toContain("Subject note");

    const varTextInput = harness.container.querySelector(
      '.workflow-variables-panel input[type="text"]',
    ) as HTMLInputElement;
    const varSelectTrigger = harness.container.querySelector(
      ".workflow-variables-panel .select__trigger",
    ) as HTMLButtonElement;
    expect(varSelectTrigger).not.toBeNull();
    await harness.act(() => {
      setInputValue(varTextInput, "a glass pavilion");
      varSelectTrigger.click();
    });
    const blueHourOption = [
      ...document.querySelectorAll<HTMLButtonElement>(".select__menu .select__option"),
    ].find((opt) => opt.textContent?.includes("Blue hour"));
    expect(blueHourOption).toBeDefined();
    await harness.act(() => {
      blueHourOption!.click();
    });
    expect(reviewBtn.disabled).toBe(false);

    // Advance to Step 3 and verify descriptor-driven Reference variant & Reference strength controls
    await harness.act(() => {
      reviewBtn.click();
    });
    expect(harness.container.textContent).toContain("Reference variant");
    expect(harness.container.textContent).toContain("Reference strength");

    const variantTrigger = harness.container.querySelector<HTMLButtonElement>(
      '.workflow-review__rail .select__trigger[aria-label="Reference variant"]',
    );
    expect(variantTrigger).not.toBeNull();
    await harness.act(() => {
      variantTrigger!.click();
    });
    const fidelityOption = [
      ...document.querySelectorAll<HTMLButtonElement>(".select__menu .select__option"),
    ].find((opt) => /fidelity/i.test(opt.textContent ?? ""));
    expect(fidelityOption).toBeDefined();
    await harness.act(() => {
      fidelityOption!.click();
    });
    await harness.act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 250));
    });
    expect(previewSpy).toHaveBeenCalled();
    const lastSubmission =
      previewSpy.mock.calls[previewSpy.mock.calls.length - 1][0];
    expect(lastSubmission.variables).toEqual({
      subject_desc: "a glass pavilion",
      mood: "Blue hour",
    });
    expect(lastSubmission.settings?.reference_variant).toBe("fidelity");
    expect(lastSubmission.settings?.reference_strength).toBe(0.9);

    // Switch to Batch runs tab and chain completed run outputs into next template
    await harness.act(async () => {
      findButton(harness.container, "Batch runs").click();
      await Promise.resolve();
    });
    expect(harness.container.textContent).toContain(
      "Chain 1 output(s) to next template",
    );
    await harness.act(async () => {
      findButton(harness.container, "Chain outputs").click();
      await Promise.resolve();
    });
    expect(exportSpy).toHaveBeenCalledTimes(1);
    // Automatically jumped back to Wizard Step 2 with chained image bound!
    expect(harness.container.textContent).toContain("Change template");
    const chainedThumb = harness.container.querySelector(
      ".workflow-thumb img",
    ) as HTMLImageElement | null;
    expect(chainedThumb).not.toBeNull();
    expect(chainedThumb?.src).toContain("dddddddddddddddddddddddddddddddd");

    harness.unmount();
  });

  it("stages Gallery photos into Step 1, hides unavailable templates, supports selective chaining and ZIP download", async () => {
    const UNAVAILABLE_TPL: WorkflowTemplate = {
      ...FANOUT_TEMPLATE,
      id: "unavailable-tpl",
      name: "Missing Model Pack",
      eligible_models: [],
      recommended_model: null,
    };
    const MULTI_OUTPUT_RUN: WorkflowRun = {
      ...SAMPLE_RUN,
      id: "33333333333333333333333333333333",
      status: "completed",
      produces: ["portrait"],
      counts: {
        total: 2,
        queued: 0,
        running: 0,
        succeeded: 2,
        failed: 0,
        cancelled: 0,
        missing: 0,
      },
      items: [
        {
          ...SAMPLE_RUN.items![0],
          state: "succeeded",
          outputs: [
            {
              path: "/tmp/out0.png",
              image: {
                id: "img-out-0",
                path: "out0.png",
                urls: {
                  image: "/v1/images/img-out-0/file",
                  thumbnail: "/v1/images/img-out-0/thumbnail",
                  generation_data: "/v1/images/img-out-0/generation-data",
                },
                origin: "create",
                format: "png",
                size: 1000,
                modified_at: "2026-05-01T10:01:00Z",
                revision: "rev0",
                width: 1024,
                height: 1536,
              },
            },
          ],
        },
        {
          ...SAMPLE_RUN.items![1],
          state: "succeeded",
          outputs: [
            {
              path: "/tmp/out1.png",
              image: {
                id: "img-out-1",
                path: "out1.png",
                urls: {
                  image: "/v1/images/img-out-1/file",
                  thumbnail: "/v1/images/img-out-1/thumbnail",
                  generation_data: "/v1/images/img-out-1/generation-data",
                },
                origin: "create",
                format: "png",
                size: 1000,
                modified_at: "2026-05-01T10:02:00Z",
                revision: "rev1",
                width: 1024,
                height: 1536,
              },
            },
          ],
        },
      ],
    };

    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      ...WORKFLOW_CATALOG,
      version: 3,
      templates: [FANOUT_TEMPLATE, UNAVAILABLE_TPL],
      installed_models: [IDEOGRAM_MODEL],
    });
    mockWorkflowDefaults({
      model_backends: {
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
      },
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({ runs: [MULTI_OUTPUT_RUN] });
    vi.spyOn(api, "workflowRun").mockResolvedValue({ run: MULTI_OUTPUT_RUN });
    const importSpy = vi
      .spyOn(api, "importCatalogImagesAsReferences")
      .mockResolvedValue({
        kind: "source",
        references: [
          {
            id: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
            url: "/v1/identity-references/eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
            source_image_id: "gallery-img-1",
            source_label: "gallery-img-1.png",
          },
        ],
        skipped_ids: [],
      });
    const exportSpy = vi
      .spyOn(api, "exportWorkflowRunReferences")
      .mockResolvedValue({
        run_id: MULTI_OUTPUT_RUN.id,
        kind: "source",
        references: [
          {
            id: "ffffffffffffffffffffffffffffffff",
            url: "/v1/identity-references/ffffffffffffffffffffffffffffffff",
            source_item_index: 1,
            source_label: "Garden veil",
          },
        ],
        skipped_indices: [],
      });
    const archiveSpy = vi
      .spyOn(api, "archiveImages")
      .mockResolvedValue(new Blob(["zip-bytes"], { type: "application/zip" }));
    if (typeof URL.createObjectURL !== "function") {
      Object.defineProperty(URL, "createObjectURL", {
        value: () => "blob:mock-zip",
        configurable: true,
      });
    }
    if (typeof URL.revokeObjectURL !== "function") {
      Object.defineProperty(URL, "revokeObjectURL", {
        value: () => {},
        configurable: true,
      });
    }
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-zip");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});

    const onStagedHandled = vi.fn();
    const harness = render(
      <WorkflowsView
        jobsVersion={0}
        focus={null}
        onFocusHandled={() => {}}
        stagedImages={{ imageIds: ["gallery-img-1"], token: 7 }}
        onStagedImagesHandled={onStagedHandled}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
    });

    // Step 1 shows staged banner, shot preview chips, and collapses unavailable templates inside <details>
    expect(harness.container.textContent).toContain(
      "1 photo(s) selected from Gallery",
    );
    expect(harness.container.textContent).toContain("Chapel portrait");
    const unavailableDetails = harness.container.querySelector(
      ".workflow-unavailable-group",
    ) as HTMLDetailsElement | null;
    expect(unavailableDetails).not.toBeNull();
    expect(unavailableDetails?.open).toBe(false);

    // Selecting a template auto-imports the staged gallery photo into the primary slot
    await harness.act(async () => {
      findButton(harness.container, "Use template").click();
      await Promise.resolve();
    });
    expect(importSpy).toHaveBeenCalledWith({
      image_ids: ["gallery-img-1"],
      kind: "source",
    });
    expect(onStagedHandled).toHaveBeenCalledWith(7);
    expect(
      harness.container.querySelector(".workflow-thumb img")?.getAttribute("src"),
    ).toContain("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee");

    // Switch to Batch runs, select ONLY item index 1, verify selective ZIP + selective chaining
    await harness.act(async () => {
      findButton(harness.container, "Batch runs").click();
      await Promise.resolve();
    });
    const checkboxes = [
      ...harness.container.querySelectorAll(
        '.workflow-output-card__select input[type="checkbox"]',
      ),
    ] as HTMLInputElement[];
    expect(checkboxes.length).toBe(2);
    await harness.act(() => {
      checkboxes[1].click();
    });
    expect(harness.container.textContent).toContain("1 of 2 outputs selected");

    await harness.act(async () => {
      findButton(harness.container, "Download 1 ZIP").click();
      await Promise.resolve();
    });
    expect(archiveSpy).toHaveBeenCalledWith(["img-out-1"]);

    await harness.act(async () => {
      findButton(harness.container, "Chain 1 selected").click();
      await Promise.resolve();
    });
    expect(exportSpy).toHaveBeenCalledWith(MULTI_OUTPUT_RUN.id, {
      kind: "source",
      item_indices: [1],
    });

    harness.unmount();
  });

  it("opens Gallery picker and Paint mask controls on Step 2 and supports per-shot aspect and prompt reset on Step 3", async () => {
    const INPAINT_TEMPLATE: WorkflowTemplate = {
      ...FANOUT_TEMPLATE,
      id: "mask-inpaint-test",
      name: "Targeted Inpaint Pack",
      required_reference_mode: "inpaint",
      slots: [
        {
          key: "source",
          label: "Source photo",
          role: "source",
          required: true,
          multiple: false,
          max_items: 1,
          mask: false,
          fallback_text: "the photo",
          description: "Base image",
        },
        {
          key: "mask",
          label: "Edit mask",
          role: "mask",
          required: true,
          multiple: false,
          max_items: 1,
          mask: true,
          fallback_text: "",
          description: "White areas are edited",
        },
      ],
      shots: [
        {
          id: "shot-a",
          label: "Variant A",
          prompt: "Edit {{source}} cleanly.",
          enabled: true,
        },
      ],
    };

    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      ...WORKFLOW_CATALOG,
      version: 3,
      templates: [INPAINT_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL],
    });
    mockWorkflowDefaults({
      model_backends: { [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL] },
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({ runs: [] });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [
        {
          id: "gal-1",
          revision: "r1",
          origin: "create",
          path: "job/gal-1.png",
          width: 1024,
          height: 1024,
          format: "png",
          size: 2048,
          modified_at: "2026-05-01T10:00:00Z",
          urls: {
            image: "/v1/images/gal-1/file",
            thumbnail: "/v1/images/gal-1/thumbnail",
            generation_data: "/v1/images/gal-1/generation-data",
          },
        },
      ],
      next_cursor: null,
      total: 1,
      favorites: 0,
      max_bulk_ids: 500,
    });
    const importSpy = vi
      .spyOn(api, "importCatalogImagesAsReferences")
      .mockResolvedValue({
        kind: "source",
        references: [
          {
            id: "1234567890abcdef1234567890abcdef",
            url: "/v1/identity-references/1234567890abcdef1234567890abcdef",
            source_image_id: "gal-1",
            source_label: "gal-1.png",
          },
        ],
        skipped_ids: [],
      });
    const previewSpy = vi.spyOn(api, "previewWorkflowRun").mockResolvedValue({
      preview: {
        name: "Targeted Inpaint Pack",
        template_id: "mask-inpaint-test",
        template_name: "Targeted Inpaint Pack",
        execution_mode: "fanout",
        model: IDEOGRAM_MODEL,
        settings: { width: 1024, height: 1536 },
        item_count: 1,
        reference_count: 2,
        items: [
          {
            index: 0,
            shot_id: "shot-a",
            label: "Variant A",
            prompt: "Edit image 1 cleanly.",
            seed: 42,
            width: 1024,
            height: 1024,
            references: {
              source: ["1234567890abcdef1234567890abcdef"],
              mask: ["fedcba0987654321fedcba0987654321"],
            },
          },
        ],
      },
    });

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

    // Select template -> Step 2
    await harness.act(() => {
      findButton(harness.container, "Use template").click();
    });

    // Click "From Gallery" on the source slot, select image, confirm import
    await harness.act(async () => {
      findButton(harness.container, "From Gallery").click();
      await Promise.resolve();
    });
    const pickerCard = document.querySelector(
      ".workflow-gallery-picker__card",
    ) as HTMLButtonElement | null;
    expect(pickerCard).not.toBeNull();
    await harness.act(() => {
      pickerCard!.click();
    });
    await harness.act(async () => {
      findButton(harness.container, "Use 1 selected").click();
      await Promise.resolve();
    });
    expect(importSpy).toHaveBeenCalledWith({
      image_ids: ["gal-1"],
      kind: "source",
    });

    // Mask slot now has Paint mask enabled because source photo is bound
    const paintBtn = findButton(harness.container, "Paint mask");
    expect(paintBtn.disabled).toBe(false);

    // Upload a mask file directly so we can advance to Step 3
    const fileInputs = [
      ...harness.container.querySelectorAll('input[type="file"]'),
    ] as HTMLInputElement[];
    vi.spyOn(api, "uploadEditReference").mockResolvedValue({
      reference: {
        id: "fedcba0987654321fedcba0987654321",
        url: "/v1/identity-references/fedcba0987654321fedcba0987654321",
      },
    });
    const maskFile = new File(["mask"], "mask.png", { type: "image/png" });
    Object.defineProperty(fileInputs[1], "files", {
      value: [maskFile],
      configurable: true,
    });
    await harness.act(async () => {
      fileInputs[1].dispatchEvent(new Event("change", { bubbles: true }));
      await Promise.resolve();
    });

    // Advance to Step 3
    await harness.act(() => {
      findButton(harness.container, "Review & configure").click();
    });

    // Change per-shot aspect ratio to 1:1 (1024x1024) and edit prompt then reset it
    const aspectTrigger = harness.container.querySelector<HTMLButtonElement>(
      ".workflow-shot-aspect .select__trigger",
    );
    expect(aspectTrigger).not.toBeNull();
    const shotTextarea = harness.container.querySelector(
      ".workflow-shot-row textarea",
    ) as HTMLTextAreaElement;
    await harness.act(() => {
      aspectTrigger!.click();
    });
    const squareOption = [
      ...document.querySelectorAll<HTMLButtonElement>(".select__menu .select__option"),
    ].find((opt) => opt.textContent?.includes("1:1"));
    expect(squareOption).toBeDefined();
    await harness.act(() => {
      squareOption!.click();
      setInputValue(shotTextarea, "Modified prompt text");
    });
    expect(shotTextarea.value).toBe("Modified prompt text");
    const resetBtn = harness.container.querySelector(
      '[aria-label="Reset prompt to default"]',
    ) as HTMLButtonElement | null;
    expect(resetBtn).not.toBeNull();
    await harness.act(() => {
      resetBtn!.click();
    });
    expect(shotTextarea.value).toBe("Edit {{source}} cleanly.");

    await harness.act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 250));
    });
    expect(previewSpy).toHaveBeenCalled();
    const lastSub = previewSpy.mock.calls[previewSpy.mock.calls.length - 1][0];
    expect(lastSub.shots?.[0].width).toBe(1024);
    expect(lastSub.shots?.[0].height).toBe(1024);

    harness.unmount();
  });

  it("supports draft-to-4K promotion, one-click retry-failed, and Chat edit handoff in the run monitor", async () => {
    const DRAFT_PARTIAL_RUN: WorkflowRun = {
      ...SAMPLE_RUN,
      id: "44444444444444444444444444444444",
      status: "completed_with_errors",
      counts: {
        total: 2,
        queued: 0,
        running: 0,
        succeeded: 1,
        failed: 1,
        cancelled: 0,
        missing: 0,
      },
      items: [
        {
          ...SAMPLE_RUN.items![0],
          index: 0,
          shot_id: "chapel",
          label: "Chapel portrait",
          prompt: "Bridal portrait.",
          seed: 100,
          job_id: "job-draft-0",
          state: "succeeded",
          draft: true,
          attempts: 1,
          outputs: [
            {
              path: "/tmp/draft-0.png",
              image: {
                id: "img-draft-0",
                path: "draft-0.png",
                origin: "create",
                format: "png",
                size: 1234,
                modified_at: "2026-05-01T10:01:00Z",
                revision: "rev-draft-0",
                width: 1024,
                height: 1536,
                urls: {
                  image: "/v1/images/img-draft-0/file",
                  thumbnail: "/v1/images/img-draft-0/thumbnail",
                  generation_data: "/v1/images/img-draft-0/generation-data",
                },
              },
            },
          ],
          promoted_jobs: [],
        },
        {
          ...SAMPLE_RUN.items![1],
          index: 1,
          shot_id: "garden",
          label: "Garden veil",
          prompt: "Garden portrait.",
          seed: 101,
          job_id: "job-failed-1",
          state: "failed",
          draft: true,
          attempts: 1,
          error: "GPU OOM",
          outputs: [],
          promoted_jobs: [],
        },
      ],
    };

    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      ...WORKFLOW_CATALOG,
      version: 2,
      templates: [FANOUT_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL],
    });
    mockWorkflowDefaults({
      model_backends: {
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
      },
      enhancement_presets: [
        {
          id: "seedvr2-blend",
          revision: 1,
          label: "SeedVR2 + Blend",
          description: "",
          settings: {} as unknown as import("../../src/types/api").EnhancementSettings,
        },
      ],
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({
      runs: [DRAFT_PARTIAL_RUN],
    });
    vi.spyOn(api, "workflowRun").mockResolvedValue({ run: DRAFT_PARTIAL_RUN });
    const promoteSpy = vi
      .spyOn(api, "promoteWorkflowRun")
      .mockResolvedValue({
        run: DRAFT_PARTIAL_RUN,
        promoted_job_ids: ["job-4k-0"],
        skipped_indices: [],
      });
    const retryFailedSpy = vi
      .spyOn(api, "retryFailedWorkflowRun")
      .mockResolvedValue({
        run: DRAFT_PARTIAL_RUN,
        retried_indices: [1],
        skipped_indices: [],
      });

    const onOpenChatEdit = vi.fn();
    const harness = render(
      <WorkflowsView
        jobsVersion={0}
        focus={null}
        onFocusHandled={() => {}}
        onOpenGallery={() => {}}
        onOpenChatEdit={onOpenChatEdit}
        onNotify={() => {}}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
    });

    await harness.act(async () => {
      findButton(harness.container, "Batch runs").click();
      await Promise.resolve();
    });

    // Draft badge & bulk promotion bar appear
    expect(harness.container.textContent).toContain("Base draft");
    expect(harness.container.textContent).toContain(
      "Fast drafts ready — promote winners to 4K (1)",
    );

    // Choose SeedVR2 + Blend refinish pipeline and promote all drafts to 4K
    const presetTrigger = harness.container.querySelector<HTMLButtonElement>(
      ".workflow-promote-bar .select__trigger",
    );
    expect(presetTrigger).not.toBeNull();
    await harness.act(() => {
      presetTrigger!.click();
    });
    const blendOption = [
      ...document.querySelectorAll<HTMLButtonElement>(".select__menu .select__option"),
    ].find((opt) => /SeedVR2.*Blend/i.test(opt.textContent ?? ""));
    expect(blendOption).toBeDefined();
    await harness.act(() => {
      blendOption!.click();
    });
    await harness.act(async () => {
      findButton(harness.container, "Promote all to 4K").click();
      await Promise.resolve();
    });
    expect(promoteSpy).toHaveBeenCalledWith(DRAFT_PARTIAL_RUN.id, {
      enhancement: { preset: "seedvr2-blend" },
    });

    // One-click retry failed requeues all failed/cancelled items
    await harness.act(async () => {
      findButton(harness.container, "Retry failed (1)").click();
      await Promise.resolve();
    });
    expect(retryFailedSpy).toHaveBeenCalledWith(DRAFT_PARTIAL_RUN.id);

    // Chat edit button hands off the output image id
    const chatEditBtn = harness.container.querySelector(
      '[aria-label="Chat edit"]',
    ) as HTMLButtonElement | null;
    expect(chatEditBtn).not.toBeNull();
    await harness.act(() => {
      chatEditBtn!.click();
    });
    expect(onOpenChatEdit).toHaveBeenCalledWith("img-draft-0");

    harness.unmount();
  });

  it("pins favorite templates persistently and saves custom template previews from completed runs", async () => {
    const CUSTOM_TEMPLATE: WorkflowTemplate = {
      ...FANOUT_TEMPLATE,
      id: "my-custom-look",
      name: "My Custom Look",
      builtin: false,
      preview: undefined,
    };
    const CUSTOM_RUN: WorkflowRun = {
      ...SAMPLE_RUN,
      id: "55555555555555555555555555555555",
      template_id: CUSTOM_TEMPLATE.id,
      template_name: CUSTOM_TEMPLATE.name,
      status: "completed",
      slots: { source: ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] },
      counts: {
        total: 1,
        queued: 0,
        running: 0,
        succeeded: 1,
        failed: 0,
        cancelled: 0,
        missing: 0,
      },
      items: [
        {
          ...SAMPLE_RUN.items![0],
          index: 0,
          shot_id: "chapel",
          label: "Chapel portrait",
          state: "succeeded",
          outputs: [
            {
              path: "/tmp/custom-out.png",
              image: {
                id: "img-custom-0",
                path: "custom-out.png",
                origin: "create",
                format: "png",
                size: 1024,
                modified_at: "2026-05-01T10:01:00Z",
                revision: "rev-c0",
                width: 1024,
                height: 1536,
                urls: {
                  image: "/v1/images/img-custom-0/file",
                  thumbnail: "/v1/images/img-custom-0/thumbnail",
                  generation_data: "/v1/images/img-custom-0/generation-data",
                },
              },
            },
          ],
        },
      ],
    };

    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      ...WORKFLOW_CATALOG,
      version: 3,
      templates: [FANOUT_TEMPLATE, CUSTOM_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL],
    });
    mockWorkflowDefaults({
      model_backends: {
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
      },
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({ runs: [CUSTOM_RUN] });
    vi.spyOn(api, "workflowRun").mockResolvedValue({ run: CUSTOM_RUN });
    const savePreviewSpy = vi
      .spyOn(api, "saveWorkflowTemplatePreview")
      .mockResolvedValue({
        template: {
          ...CUSTOM_TEMPLATE,
          preview: {
            kind: "before_after",
            aspect_ratio: "2:3",
            before: {
              file: "p-1-before.webp",
              url: "/v1/workflow-templates/my-custom-look/preview/p-1-before.webp",
            },
            after: {
              file: "p-1-after.webp",
              url: "/v1/workflow-templates/my-custom-look/preview/p-1-after.webp",
            },
          },
        },
      });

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

    // Pin the second template ("My Custom Look") and verify it floats to first and enables Favorites pill
    const pinButtons = [
      ...harness.container.querySelectorAll(".workflow-card__favorite"),
    ] as HTMLButtonElement[];
    expect(pinButtons.length).toBe(2);
    await harness.act(() => {
      pinButtons[1].click();
    });

    const titlesAfterPin = [
      ...harness.container.querySelectorAll(".workflow-card__title"),
    ].map((el) => el.textContent);
    expect(titlesAfterPin[0]).toBe("My Custom Look");
    expect(harness.container.textContent).toContain("Favorites (1)");

    // Filter to Favorites -> only pinned card remains
    await harness.act(() => {
      findButton(harness.container, "Favorites (1)").click();
    });
    expect(
      harness.container.querySelectorAll(".workflow-card__title").length,
    ).toBe(1);

    // Switch to Batch runs and click "Save as preview" on the custom template's completed run
    await harness.act(async () => {
      findButton(harness.container, "Batch runs").click();
      await Promise.resolve();
    });
    await harness.act(async () => {
      findButton(harness.container, "Save as preview").click();
      await Promise.resolve();
    });
    expect(savePreviewSpy).toHaveBeenCalledWith(CUSTOM_TEMPLATE.id, {
      kind: "before_after",
      before_reference_id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      after_image_id: "img-custom-0",
    });

    harness.unmount();
  });

  it("renders a breadcrumb subbar in wizard and runs subviews and opens outputs in the unified ImageDetailDrawer", async () => {
    const OUTPUT_IMAGE = {
      id: "wf-img-1",
      revision: "rev-1",
      origin: "create" as const,
      path: "workflows/wf-img-1.png",
      width: 1024,
      height: 1536,
      format: "png",
      size: 4096,
      modified_at: "2026-05-01T10:01:00Z",
      urls: {
        image: "/v1/images/wf-img-1/file",
        thumbnail: "/v1/images/wf-img-1/thumbnail",
        generation_data: "/v1/images/wf-img-1/generation-data",
      },
    };
    const RUN_WITH_IMAGE: WorkflowRun = {
      ...SAMPLE_RUN,
      id: "44444444444444444444444444444444",
      status: "completed",
      counts: {
        total: 1,
        queued: 0,
        running: 0,
        succeeded: 1,
        failed: 0,
        cancelled: 0,
        missing: 0,
      },
      items: [
        {
          ...SAMPLE_RUN.items![0],
          state: "succeeded",
          outputs: [{ path: "/tmp/wf-img-1.png", image: OUTPUT_IMAGE }],
        },
      ],
    };

    vi.spyOn(api, "workflowTemplates").mockResolvedValue({
      ...WORKFLOW_CATALOG,
      version: 3,
      templates: [FANOUT_TEMPLATE],
      installed_models: [IDEOGRAM_MODEL],
    });
    mockWorkflowDefaults({
      model_backends: { [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL] },
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
    vi.spyOn(api, "workflowRuns").mockResolvedValue({ runs: [RUN_WITH_IMAGE] });
    vi.spyOn(api, "workflowRun").mockResolvedValue({ run: RUN_WITH_IMAGE });
    vi.spyOn(api, "generationData").mockResolvedValue({});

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

    // Catalog root has no breadcrumb subbar
    expect(harness.container.querySelector(".workflow-subbar")).toBeNull();

    // Entering template wizard displays breadcrumb subbar with clickable root
    await harness.act(() => {
      findButton(harness.container, "Use template").click();
    });
    const subbar = harness.container.querySelector(".workflow-subbar");
    expect(subbar).not.toBeNull();
    expect(subbar?.textContent).toContain("Wedding Studio Set");

    // Clicking breadcrumb root returns to Catalog
    await harness.act(() => {
      subbar?.querySelector<HTMLButtonElement>(".workflow-subbar__crumb button")?.click();
    });
    expect(harness.container.querySelector(".workflow-subbar")).toBeNull();

    // Entering Batch runs and clicking output opens unified ImageDetailDrawer
    await harness.act(async () => {
      findButton(harness.container, "Batch runs").click();
      await Promise.resolve();
    });

    const outputTrigger = harness.container.querySelector<HTMLButtonElement>(
      ".workflow-output-card__preview-btn",
    );
    expect(outputTrigger).not.toBeNull();
    await harness.act(async () => {
      outputTrigger?.click();
      await Promise.resolve();
    });
    expect(document.querySelector(".image-detail")).not.toBeNull();

    // Escape closes the unified Lightbox
    await harness.act(() => {
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(document.querySelector(".image-detail")).toBeNull();

    harness.unmount();
  });
});


describe("primaryPhotoSlot", () => {
  const slot = (key: string, extra: object) => ({ key, mask: false, multiple: false, required: false, ...extra });

  it("prefers a required multi-photo slot, then a required one, then any photo slot", () => {
    const template = (slots: object[]) => ({ slots }) as unknown as Parameters<typeof primaryPhotoSlot>[0];
    expect(primaryPhotoSlot(template([slot("a", {}), slot("b", { required: true }), slot("c", { required: true, multiple: true })]))?.key).toBe("c");
    expect(primaryPhotoSlot(template([slot("a", {}), slot("b", { required: true })]))?.key).toBe("b");
    expect(primaryPhotoSlot(template([slot("m", { mask: true, required: true }), slot("a", {})]))?.key).toBe("a");
  });
});

describe("GalleryPickerModal", () => {
  const makeImage = (id: string, overrides: Partial<import("../../src/types/api").ImageRecord> = {}) => ({
    id,
    revision: `rev-${id}`,
    origin: "create" as const,
    path: `job/${id}.png`,
    width: 1024,
    height: 1536,
    format: "png",
    size: 4096,
    modified_at: "2026-05-01T10:00:00Z",
    urls: {
      image: `/v1/images/${id}/file`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
    ...overrides,
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("filters by origin and favorites while retaining selections across filter switches", async () => {
    const imgA = makeImage("gal-a", { origin: "create", favorite: true });
    const imgB = makeImage("gal-b", { origin: "idle", path: "idle/gal-b.png" });
    const imagesSpy = vi.spyOn(api, "images").mockImplementation(async (_limit, _cursor, _signal, filters) => {
      const list = [imgA, imgB].filter((item) => {
        if (filters?.origin && item.origin !== filters.origin) return false;
        if (filters?.favorite && !item.favorite) return false;
        return true;
      });
      return {
        images: list,
        next_cursor: null,
        total: list.length,
        favorites: 1,
        max_bulk_ids: 500,
      };
    });
    const onSelectImages = vi.fn();
    const onClose = vi.fn();

    const harness = render(
      <GalleryPickerModal
        open={true}
        kind="source"
        multiple={true}
        maxSelect={3}
        slotTitle="Reference image"
        onClose={onClose}
        onImported={() => {}}
        onSelectImages={onSelectImages}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
    });

    // Select second image (idle origin)
    const cards = [...document.querySelectorAll<HTMLButtonElement>(".workflow-gallery-picker__card")];
    expect(cards).toHaveLength(2);
    await harness.act(() => {
      cards[1].click();
    });
    expect(document.querySelectorAll(".gallery-picker__picked-item")).toHaveLength(1);

    // Filter to favorites only -> gal-b is no longer in the grid, yet stays selected!
    const favButton = document.querySelector<HTMLButtonElement>(
      '.gallery-picker__filters button[aria-label="Show saved images only"]',
    );
    expect(favButton).not.toBeNull();
    await harness.act(async () => {
      favButton!.click();
      await Promise.resolve();
    });
    expect(imagesSpy).toHaveBeenLastCalledWith(
      36,
      null,
      expect.any(AbortSignal),
      { query: undefined, origin: undefined, favorite: true },
    );
    const filteredCards = [...document.querySelectorAll<HTMLButtonElement>(".workflow-gallery-picker__card")];
    expect(filteredCards).toHaveLength(1);

    // Select gal-a too, then confirm -> both gal-b and gal-a are returned
    await harness.act(() => {
      filteredCards[0].click();
    });
    expect(document.querySelectorAll(".gallery-picker__picked-item")).toHaveLength(2);

    // Filter by Studio origin to verify origin SegmentedControl wiring
    const studioRadio = [...document.querySelectorAll<HTMLButtonElement>('.gallery-picker__filters [role="radio"]')].find(
      (btn) => btn.textContent?.trim() === "Create",
    );
    expect(studioRadio).toBeDefined();
    await harness.act(async () => {
      studioRadio!.click();
      await Promise.resolve();
    });
    expect(imagesSpy).toHaveBeenLastCalledWith(
      36,
      null,
      expect.any(AbortSignal),
      { query: undefined, origin: "create", favorite: true },
    );

    const confirmBtn = [...document.querySelectorAll<HTMLButtonElement>(".gallery-picker__actions button")].find(
      (btn) => btn.textContent?.includes("Use 2 selected"),
    );
    expect(confirmBtn).toBeDefined();
    await harness.act(async () => {
      confirmBtn!.click();
      await Promise.resolve();
    });
    expect(onSelectImages).toHaveBeenCalledWith([imgB, imgA]);
    expect(onClose).toHaveBeenCalledTimes(1);

    harness.unmount();
  });

  it("supports double-click quick pick in single-select mode", async () => {
    const img = makeImage("gal-quick");
    vi.spyOn(api, "images").mockResolvedValue({
      images: [img],
      next_cursor: null,
      total: 1,
      favorites: 0,
      max_bulk_ids: 500,
    });
    const onSelectImages = vi.fn();
    const onClose = vi.fn();

    const harness = render(
      <GalleryPickerModal
        open={true}
        kind="source"
        multiple={false}
        maxSelect={1}
        slotTitle="Source photo"
        onClose={onClose}
        onImported={() => {}}
        onSelectImages={onSelectImages}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
    });

    const card = document.querySelector<HTMLButtonElement>(".workflow-gallery-picker__card");
    expect(card).not.toBeNull();
    await harness.act(async () => {
      card!.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
      await Promise.resolve();
    });
    expect(onSelectImages).toHaveBeenCalledWith([img]);
    expect(onClose).toHaveBeenCalledTimes(1);

    harness.unmount();
  });
});
