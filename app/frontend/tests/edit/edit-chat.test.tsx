import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "../../src/lib/api";
import type {
  EditSession,
  EditSessionTurn,
  GenerationDefaults,
  ImageRecord,
  Job,
} from "../../src/types/api";
import { EditView } from "../../src/views/EditView";
import {
  composerOptions,
  GENERATION_DEFAULTS,
  IDEOGRAM_MODEL,
  MODEL_BACKENDS,
  QWEN_MODEL,
} from "../backendFixtures";
import { render } from "../harness";

function findButton(root: HTMLElement, text: string): HTMLButtonElement {
  const buttons = Array.from(root.querySelectorAll("button"));
  const exact = buttons.find(
    (button) =>
      button.textContent?.trim() === text ||
      button.getAttribute("aria-label") === text,
  );
  if (exact) return exact;
  const partial = buttons.find(
    (button) =>
      button.textContent?.includes(text) ||
      button.getAttribute("aria-label")?.includes(text),
  );
  if (!partial) {
    throw new Error(
      `Button "${text}" not found. Available: ${buttons
        .map((b) => b.textContent?.trim() || `[${b.getAttribute("aria-label") ?? ""}]`)
        .join(" | ")}`,
    );
  }
  return partial;
}

function setTextareaValue(element: HTMLTextAreaElement, value: string): void {
  const setter = Object.getOwnPropertyDescriptor(
    window.HTMLTextAreaElement.prototype,
    "value",
  )?.set;
  setter?.call(element, value);
  element.dispatchEvent(new Event("input", { bubbles: true }));
}

function makeDefaults(): GenerationDefaults {
  return {
    ...GENERATION_DEFAULTS,
    options: composerOptions({
      models: [IDEOGRAM_MODEL, QWEN_MODEL],
      model_backends: {
        [IDEOGRAM_MODEL]: MODEL_BACKENDS[IDEOGRAM_MODEL],
        [QWEN_MODEL]: MODEL_BACKENDS[QWEN_MODEL],
      },
    }),
  };
}

function makeImage(id: string, width: number, height: number): ImageRecord {
  return {
    id,
    revision: "1",
    origin: "create",
    path: `edits/sess-1/${id}.png`,
    width,
    height,
    format: "png",
    size: 1024,
    modified_at: "2026-05-01T00:01:08Z",
    urls: {
      image: `/v1/images/${id}/file`,
      thumbnail: `/v1/images/${id}/thumbnail`,
      generation_data: `/v1/images/${id}/generation-data`,
    },
  };
}

function makeTurn(overrides: Partial<EditSessionTurn> = {}): EditSessionTurn {
  return {
    id: "turn-1",
    index: 1,
    chain_depth: 1,
    parent_turn_id: null,
    instruction: "Make the jacket velvet navy",
    compiled_prompt: "Make the jacket velvet navy",
    model: IDEOGRAM_MODEL,
    mode: "edit",
    reference_resolution: 1536,
    steps: null,
    seed: 42,
    toggles: {},
    draft: true,
    input_reference_id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    extra_reference_ids: [],
    result_reference_id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    job_id: "job-t1",
    state: "succeeded",
    error: null,
    created_at: "2026-05-01T00:01:00Z",
    finished_at: "2026-05-01T00:01:08Z",
    outputs: [
      {
        path: "edits/sess-1/turn-1.png",
        image: makeImage("img-t1", 1024, 1536),
      },
    ],
    promoted_jobs: [],
    ...overrides,
  };
}

function makeSession(overrides: Partial<EditSession> = {}): EditSession {
  const turns = overrides.turns ?? [makeTurn()];
  return {
    id: "sess-1",
    title: "Studio portrait edit",
    created_at: "2026-05-01T00:00:00Z",
    updated_at: "2026-05-01T00:01:00Z",
    source_reference_id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    source_image_id: "img-4k",
    source_width: 1024,
    source_height: 1536,
    original_width: 4096,
    original_height: 6144,
    base_recovered: true,
    recovered_from_job_id: "job-orig",
    model: IDEOGRAM_MODEL,
    mode: "edit",
    reference_resolution: 1536,
    toggles: {},
    output_subdir: "edits/sess-1",
    turn_count: turns.length,
    succeeded_count: turns.filter((t) => t.state === "succeeded").length,
    active_count: 0,
    turns,
    ...overrides,
  };
}

describe("EditView conversational editing", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("loads a session, surfaces base recovery, sends a follow-up turn, and promotes to 4K", async () => {
    const initial = makeSession();
    const turn2 = makeTurn({
      id: "turn-2",
      index: 2,
      parent_turn_id: "turn-1",
      instruction: "Warm golden hour rim light",
      compiled_prompt: "Warm golden hour rim light",
      seed: 43,
      job_id: "job-t2",
      result_reference_id: "cccccccccccccccccccccccccccccccc",
      outputs: [
        {
          path: "edits/sess-1/turn-2.png",
          image: makeImage("img-t2", 1024, 1536),
        },
      ],
    });
    const withTurn2 = makeSession({ turns: [initial.turns![0], turn2] });
    const withPromoted = makeSession({
      turns: [
        initial.turns![0],
        {
          ...turn2,
          promoted_jobs: [
            {
              job_id: "job-p2",
              state: "succeeded",
              error: null,
              created_at: "2026-05-01T00:02:00Z",
              finished_at: "2026-05-01T00:02:20Z",
              outputs: [
                {
                  path: "edits/sess-1/turn-2-4k.png",
                  image: makeImage("img-t2-4k", 4096, 6144),
                },
              ],
            },
          ],
        },
      ],
    });

    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });
    const submitSpy = vi.spyOn(api, "submitEditTurn").mockResolvedValue({
      session: withTurn2,
      turn: turn2,
    });
    const promoteSpy = vi.spyOn(api, "promoteEditTurn").mockResolvedValue({
      session: withPromoted,
      job: { id: "job-p2" } as Job,
    });

    const onNotify = vi.fn();
    const harness = render(
      <EditView
        jobsVersion={0}
        launch={null}
        onLaunchHandled={() => {}}
        onOpenGallery={() => {}}
        onNotify={onNotify}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const baseBadge = findButton(harness.container, "Base canvas");
    expect(baseBadge.getAttribute("aria-label")).toContain(
      "Recovered the pre-upscale base canvas (1024×1536) from your 4K output (4096×6144)",
    );
    await harness.act(() => {
      baseBadge.click();
    });
    expect(document.querySelector(".tooltip")?.textContent).toContain(
      "Recovered the pre-upscale base canvas (1024×1536) from your 4K output (4096×6144)",
    );
    expect(harness.container.textContent).toContain("Make the jacket velvet navy");

    const textarea = harness.container.querySelector(
      ".edit-composer__input",
    ) as HTMLTextAreaElement;
    expect(textarea).not.toBeNull();

    await harness.act(() => {
      setTextareaValue(textarea, "Warm golden hour rim light");
    });

    await harness.act(async () => {
      findButton(harness.container, "Send edit").click();
      await Promise.resolve();
    });

    expect(submitSpy).toHaveBeenCalledTimes(1);
    expect(submitSpy.mock.calls[0][0]).toBe("sess-1");
    expect(submitSpy.mock.calls[0][1]).toMatchObject({
      instruction: "Warm golden hour rim light",
      parent_turn_id: "turn-1",
      draft: true,
    });
    expect(harness.container.textContent).toContain("Warm golden hour rim light");

    await harness.act(() => {
      findButton(harness.container, "Finish 4K").click();
    });
    await harness.act(async () => {
      findButton(harness.container, "Finish in 4K").click();
      await Promise.resolve();
    });

    expect(promoteSpy).toHaveBeenCalledWith("sess-1", "turn-2", {});
    const readyButton = findButton(harness.container, "4K Ready");
    expect(readyButton).toBeDefined();
    await harness.act(() => {
      readyButton.click();
    });
    expect(harness.container.textContent).toContain("4K final image is ready.");

    harness.unmount();
  });

  it("supports branching from Original so parent_turn_id is null", async () => {
    const initial = makeSession();
    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });
    const submitSpy = vi.spyOn(api, "submitEditTurn").mockResolvedValue({
      session: initial,
      turn: initial.turns![0],
    });

    const harness = render(
      <EditView
        jobsVersion={0}
        launch={null}
        onLaunchHandled={() => {}}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    await harness.act(() => {
      findButton(harness.container, "Branch from Original").click();
    });

    const textarea = harness.container.querySelector(
      ".edit-composer__input",
    ) as HTMLTextAreaElement;
    await harness.act(() => {
      setTextareaValue(textarea, "Change background to snowy mountains");
    });

    await harness.act(async () => {
      findButton(harness.container, "Send edit").click();
      await Promise.resolve();
    });

    expect(submitSpy).toHaveBeenCalledTimes(1);
    expect(submitSpy.mock.calls[0][1].parent_turn_id).toBeNull();

    harness.unmount();
  });

  it("creates a new session automatically when launched from a gallery image", async () => {
    const created = makeSession({ id: "sess-launched", turns: [] });
    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: created });
    const createSpy = vi.spyOn(api, "createEditSession").mockResolvedValue({
      session: created,
    });
    const onLaunchHandled = vi.fn();

    const harness = render(
      <EditView
        jobsVersion={0}
        launch={{ imageId: "img-4k", token: 1 }}
        onLaunchHandled={onLaunchHandled}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({ source_image_id: "img-4k" }),
    );
    expect(onLaunchHandled).toHaveBeenCalledWith(1);
    const launchedBadge = findButton(harness.container, "Base canvas");
    expect(launchedBadge.getAttribute("aria-label")).toContain(
      "Recovered the pre-upscale base canvas (1024×1536) from your 4K output (4096×6144)",
    );

    harness.unmount();
  });

  it("shows 4K downscale banner, quality notice, depth warning, and calls retryEditTurn", async () => {
    const deepTurn = {
      id: "turn-4",
      index: 4,
      parent_turn_id: "turn-3",
      retried_from_turn_id: null,
      chain_depth: 4,
      instruction: "Add soft sunset rim light",
      compiled_prompt: "Add soft sunset rim light",
      extra_reference_ids: [],
      input_reference_id: "ref-turn-3",
      model: "qwen_image/qwen-image-2.1__bf16.safetensors",
      mode: "instruction",
      reference_resolution: 1536,
      steps: 25,
      draft: true,
      toggles: {},
      seed: 100,
      job_id: "job-t4",
      state: "succeeded" as const,
      error: null,
      outputs: [],
      result_image_id: "img-t4",
      result_reference_id: "ref-t4",
      created_at: "2026-04-12T00:04:00Z",
      finished_at: "2026-04-12T00:04:10Z",
      promoted_jobs: [],
    };
    const retriedTurn = {
      ...deepTurn,
      id: "turn-5",
      index: 5,
      retried_from_turn_id: "turn-4",
      seed: 202,
      job_id: "job-t5",
      state: "queued" as const,
      result_image_id: null,
      result_reference_id: null,
    };
    const session = makeSession({
      base_recovered: false,
      source_downscaled: true,
      source_width: 1368,
      source_height: 2048,
      original_width: 4096,
      original_height: 6144,
      source_quality: {
        grade: "fair",
        warnings: [
          {
            code: "blurry_image",
            severity: "warn",
            message: "Image looks soft or out of focus.",
          },
        ],
        metrics: {
          width: 1368,
          height: 2048,
          source_width: 4096,
          source_height: 6144,
          aspect_ratio: 1.5,
          sharpness: 12.4,
          brightness: 128,
          contrast: 70,
          has_alpha: false,
        },
      },
      turns: [deepTurn],
    });
    const afterRetry = {
      ...session,
      turn_count: 2,
      turns: [deepTurn, retriedTurn],
    };

    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [session] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session });
    const retrySpy = vi.spyOn(api, "retryEditTurn").mockResolvedValue({
      session: afterRetry,
      turn: retriedTurn,
    });

    const harness = render(
      <EditView
        jobsVersion={0}
        launch={null}
        onLaunchHandled={() => {}}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const downscaleBadge = findButton(harness.container, "Scaled input");
    await harness.act(() => {
      downscaleBadge.click();
    });
    expect(document.querySelector(".tooltip")?.textContent).toContain(
      "Scaled 4K input (4096×6144) down to a fast 1368×2048 working canvas.",
    );

    const qualityBadge = findButton(harness.container, "Image quality tip");
    await harness.act(() => {
      qualityBadge.click();
    });
    expect(document.querySelector(".tooltip")?.textContent).toContain(
      "Photo appears soft or out of focus",
    );

    const depthBadge = harness.container.querySelector<HTMLButtonElement>(
      ".edit-composer__depth-badge",
    );
    expect(depthBadge).not.toBeNull();
    await harness.act(() => {
      depthBadge!.click();
    });
    expect(document.querySelector(".tooltip")?.textContent).toContain(
      "Turn depth 4",
    );

    await harness.act(async () => {
      findButton(harness.container, "Retry with new seed").click();
      await Promise.resolve();
    });

    expect(retrySpy).toHaveBeenCalledWith(session.id, "turn-4", {});
    expect(harness.container.textContent).toContain("Retried from #4");

    harness.unmount();
  });

  it("shows Masked badge on masked turns, opens Paint mask modal, and hands off active result to Workflows", async () => {
    const initial = makeSession({
      turns: [
        {
          ...makeSession().turns![0],
          mask_reference_id: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        },
      ],
    });
    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });

    const onSendToWorkflow = vi.fn();
    const harness = render(
      <EditView
        jobsVersion={0}
        launch={null}
        onLaunchHandled={() => {}}
        onOpenGallery={() => {}}
        onSendToWorkflow={onSendToWorkflow}
        onNotify={() => {}}
      />,
    );

    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(harness.container.textContent).toContain("Masked");
    expect(findButton(harness.container, "Paint mask")).toBeDefined();

    await harness.act(() => {
      findButton(harness.container, "Use in Template").click();
    });
    expect(onSendToWorkflow).toHaveBeenCalledWith(["img-t1"]);

    harness.unmount();
  });

  it("toggles the sessions sidebar and closes the narrow overlay sidebar on Escape", async () => {
    const initial = makeSession();
    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });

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
      const harness = render(
        <EditView
          jobsVersion={0}
          launch={null}
          onLaunchHandled={() => {}}
          onOpenGallery={() => {}}
          onNotify={() => {}}
        />,
      );

      await harness.act(async () => {
        await Promise.resolve();
        await Promise.resolve();
      });

      const root = harness.container.querySelector<HTMLElement>(".edit-view");
      expect(root?.dataset.sidebarOpen).toBe("false");

      const toggles = [
        ...harness.container.querySelectorAll<HTMLButtonElement>(
          'button[aria-label="Toggle sessions"]',
        ),
      ];
      const headerToggle = toggles.find((btn) => !btn.closest(".edit-sidebar"));
      expect(headerToggle).toBeDefined();
      await harness.act(() => headerToggle?.click());
      expect(root?.dataset.sidebarOpen).toBe("true");

      await harness.act(() => {
        window.dispatchEvent(
          new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
        );
      });
      expect(root?.dataset.sidebarOpen).toBe("false");

      harness.unmount();
    } finally {
      window.matchMedia = originalMatchMedia;
    }
  });

  it.each([1180, 1440])(
    "keeps the sessions drawer collapsed by default at %ipx and closes on backdrop click",
    async (viewportWidth) => {
      const initial = makeSession();
      vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
      vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
      vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
      vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });
      vi.stubGlobal("innerWidth", viewportWidth);
      const harness = render(
        <EditView
          jobsVersion={0}
          launch={null}
          onLaunchHandled={() => {}}
          onOpenGallery={() => {}}
          onNotify={() => {}}
        />,
      );
      await harness.act(async () => {
        await Promise.resolve();
        await Promise.resolve();
      });
      const root = harness.container.querySelector<HTMLElement>(".edit-view");
      expect(root?.dataset.sidebarOpen).toBe("false");

      const stageToggle = harness.container.querySelector<HTMLButtonElement>(
        ".edit-stage__sessions-btn",
      );
      expect(stageToggle).not.toBeNull();
      await harness.act(() => {
        stageToggle!.click();
      });
      expect(root?.dataset.sidebarOpen).toBe("true");

      const backdrop = harness.container.querySelector<HTMLElement>(
        ".edit-sidebar__backdrop",
      );
      expect(backdrop).not.toBeNull();
      await harness.act(() => {
        backdrop!.click();
      });
      expect(root?.dataset.sidebarOpen).toBe("false");

      harness.unmount();
      vi.unstubAllGlobals();
    },
  );

  it("opens the floating model settings popover, updates selections via custom Select, and closes on Escape", async () => {
    const initial = makeSession();
    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });
    const submitSpy = vi.spyOn(api, "submitEditTurn").mockResolvedValue({
      session: initial,
      turn: initial.turns![0],
    });

    const harness = render(
      <EditView
        jobsVersion={0}
        launch={null}
        onLaunchHandled={() => {}}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(harness.container.querySelector(".edit-chat__settings")).toBeNull();
    await harness.act(() => {
      findButton(harness.container, "Settings").click();
    });
    const settingsPopover = harness.container.querySelector<HTMLElement>(
      ".edit-chat__settings",
    );
    expect(settingsPopover).not.toBeNull();

    // Open Resolution custom Select inside the popover and pick 2048px;
    // interacting with the portalled .select__menu must not dismiss the popover.
    const resTrigger = settingsPopover!.querySelector<HTMLButtonElement>(
      "#edit-settings-resolution",
    );
    expect(resTrigger).not.toBeNull();
    await harness.act(() => {
      resTrigger!.click();
    });
    const opt2048 = [
      ...document.querySelectorAll<HTMLButtonElement>(
        ".select__menu .select__option",
      ),
    ].find((opt) => opt.textContent?.includes("2048"));
    expect(opt2048).toBeDefined();
    await harness.act(() => {
      opt2048!.click();
    });
    expect(harness.container.querySelector(".edit-chat__settings")).not.toBeNull();

    await harness.act(() => {
      window.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(harness.container.querySelector(".edit-chat__settings")).toBeNull();

    const textarea = harness.container.querySelector(
      ".edit-composer__input",
    ) as HTMLTextAreaElement;
    await harness.act(() => {
      setTextareaValue(textarea, "Crisper fabric texture");
    });
    await harness.act(async () => {
      findButton(harness.container, "Send edit").click();
      await Promise.resolve();
    });
    expect(submitSpy).toHaveBeenCalledTimes(1);
    expect(submitSpy.mock.calls[0][1].reference_resolution).toBe(2048);

    harness.unmount();
  });

  it("sends on Enter, preserves Shift+Enter and IME composition, and confirms per-turn deletion", async () => {
    const turn1 = makeTurn();
    const initial = makeSession({ turns: [turn1] });
    const afterDelete = makeSession({ turns: [] });
    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });
    const submitSpy = vi.spyOn(api, "submitEditTurn").mockResolvedValue({
      session: initial,
      turn: turn1,
    });
    const deleteTurnSpy = vi
      .spyOn(api, "deleteEditTurn")
      .mockResolvedValue({ session: afterDelete });

    const harness = render(
      <EditView
        jobsVersion={0}
        launch={null}
        onLaunchHandled={() => {}}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const textarea = harness.container.querySelector(
      ".edit-composer__input",
    ) as HTMLTextAreaElement;
    await harness.act(() => {
      setTextareaValue(textarea, "Softer shadows");
    });

    // Shift+Enter inserts newline without submitting
    await harness.act(() => {
      textarea.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Enter",
          shiftKey: true,
          bubbles: true,
          cancelable: true,
        }),
      );
    });
    expect(submitSpy).not.toHaveBeenCalled();

    // IME composition Enter does not submit
    await harness.act(() => {
      const imeEvent = new KeyboardEvent("keydown", {
        key: "Enter",
        bubbles: true,
        cancelable: true,
      });
      Object.defineProperty(imeEvent, "isComposing", { value: true });
      textarea.dispatchEvent(imeEvent);
    });
    expect(submitSpy).not.toHaveBeenCalled();

    // Plain Enter submits the edit
    await harness.act(async () => {
      textarea.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Enter",
          bubbles: true,
          cancelable: true,
        }),
      );
      await Promise.resolve();
    });
    expect(submitSpy).toHaveBeenCalledTimes(1);
    expect(submitSpy.mock.calls[0][1].instruction).toBe("Softer shadows");

    // Per-turn 2-click delete confirmation
    const stageDeleteBtn = harness.container.querySelector<HTMLButtonElement>(
      ".edit-stage__delete-btn",
    );
    expect(stageDeleteBtn).not.toBeNull();
    await harness.act(() => {
      stageDeleteBtn!.click();
    });
    expect(deleteTurnSpy).not.toHaveBeenCalled();
    const confirmDeleteBtn = harness.container.querySelector<HTMLButtonElement>(
      ".edit-stage__delete-confirm",
    );
    expect(confirmDeleteBtn).not.toBeNull();
    await harness.act(async () => {
      confirmDeleteBtn!.click();
      await Promise.resolve();
    });
    expect(deleteTurnSpy).toHaveBeenCalledWith("sess-1", "turn-1");

    harness.unmount();
  });

  it("renames the active session inline via PATCH and supports Escape cancel", async () => {
    const initial = makeSession({ title: "Original Title", turns: [] });
    const renamed = makeSession({ title: "Golden Portrait", turns: [] });
    vi.spyOn(api, "defaults").mockResolvedValue(makeDefaults());
    vi.spyOn(api, "workflowTemplates").mockRejectedValue(new Error("optional"));
    vi.spyOn(api, "editSessions").mockResolvedValue({ sessions: [initial] });
    vi.spyOn(api, "editSession").mockResolvedValue({ session: initial });
    const renameSpy = vi
      .spyOn(api, "renameEditSession")
      .mockResolvedValue({ session: renamed });

    const harness = render(
      <EditView
        jobsVersion={0}
        launch={null}
        onLaunchHandled={() => {}}
        onOpenGallery={() => {}}
        onNotify={() => {}}
      />,
    );
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(
      harness.container.querySelector(".edit-chat__title")?.textContent,
    ).toBe("Original Title");

    // Open rename, then cancel with Escape.
    const openBtn = harness.container.querySelector<HTMLButtonElement>(
      ".edit-chat__rename-btn",
    );
    expect(openBtn).not.toBeNull();
    await harness.act(() => {
      openBtn!.click();
    });
    const input = harness.container.querySelector<HTMLInputElement>(
      ".edit-chat__rename-input",
    );
    expect(input).not.toBeNull();
    await harness.act(() => {
      input!.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    });
    expect(renameSpy).not.toHaveBeenCalled();
    expect(
      harness.container.querySelector(".edit-chat__rename-input"),
    ).toBeNull();

    // Open rename again, enter new title, and submit.
    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>(".edit-chat__rename-btn")!
        .click();
    });
    const renameInput = harness.container.querySelector<HTMLInputElement>(
      ".edit-chat__rename-input",
    )!;
    const setter = Object.getOwnPropertyDescriptor(
      HTMLInputElement.prototype,
      "value",
    )?.set;
    await harness.act(() => {
      setter?.call(renameInput, "Golden Portrait");
      renameInput.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const form = harness.container.querySelector<HTMLFormElement>(
      ".edit-chat__rename-form",
    )!;
    await harness.act(async () => {
      form.dispatchEvent(
        new Event("submit", { bubbles: true, cancelable: true }),
      );
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(renameSpy).toHaveBeenCalledWith("sess-1", "Golden Portrait");
    expect(
      harness.container.querySelector(".edit-chat__title")?.textContent,
    ).toBe("Golden Portrait");
    harness.unmount();
  });
});
