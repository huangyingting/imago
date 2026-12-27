import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  api,
  clearDefaultsSnapshot,
  invalidateRecipeConfiguration,
  invalidateStudioConfiguration,
  parseApiError,
  parseApiJson,
  readDefaultsSnapshot,
} from "../../src/lib/api";
import { serviceText } from "../../src/i18n";
import { fetchGenerationData } from "../../src/lib/queries";
import { createAppQueryClient, setActiveQueryClient } from "../../src/lib/queryClient";
import { STORAGE_KEYS } from "../../src/lib/storageKeys";
import { MODEL_BACKENDS } from "../backendFixtures";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("parseApiError", () => {
  it("extracts the structured service error code and message", () => {
    const error = parseApiError(400, "Bad Request", {
      error: {
        code: "invalid_job",
        message: "params.width and params.height must be supplied together",
      },
    });

    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(400);
    expect(error.code).toBe("invalid_job");
    expect(error.message).toMatch(/width and params.height/i);
  });

  it("provides a useful fallback for malformed error responses", () => {
    const error = parseApiError(503, "Service Unavailable", "<html />");

    expect(error.code).toBe("http_error");
    expect(error.message).toBe("Service Unavailable");
    expect(error.payload).toBe("<html />");
  });
});

describe("parseApiJson", () => {
  it("preserves uint64 seed values that exceed JavaScript safe integers", () => {
    const parsed = parseApiJson(
      '{"job":{"effective":{"params":{"seed":18446744073709551615}}}}',
    ) as {
      job: { effective: { params: { seed: string } } };
    };

    expect(parsed.job.effective.params.seed).toBe(
      "18446744073709551615",
    );
  });

  it("does not rewrite seed-like text inside server strings", () => {
    const parsed = parseApiJson(
      '{"message":"example \\"seed\\":18446744073709551615","seed":12}',
    ) as { message: string; seed: number };

    expect(parsed.message).toContain('"seed":18446744073709551615');
    expect(parsed.seed).toBe(12);
  });

  it("parses image payloads that need no seed protection", () => {
    expect(
      parseApiJson(
        '{"images":[{"id":"abc","revision":"def"}],"next_cursor":null}',
      ),
    ).toEqual({
      images: [{ id: "abc", revision: "def" }],
      next_cursor: null,
    });
  });

  describe("recipe API", () => {
    it("loads the prompt-independent recipe contract", async () => {
      const payload = {
        recipes: [],
        total: 0,
        default_recipe_id: "default",
        original_recipe_id: "default",
      };
      const request = vi.fn().mockResolvedValue(
        new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
      vi.stubGlobal("fetch", request);

      await expect(api.recipes()).resolves.toEqual(payload);
      expect(request).toHaveBeenCalledWith(
        "/v1/recipes",
        expect.objectContaining({ credentials: "same-origin" }),
      );
    });
  });

  describe("image API", () => {
    it("encodes search, origin, and pagination filters", async () => {
      const request = vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({ images: [], next_cursor: null, total: 0 }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        ),
      );
      vi.stubGlobal("fetch", request);

      await api.images(25, "abc123", undefined, {
        query: "  silver aurora  ",
        origin: "create",
      });

      expect(request).toHaveBeenCalledWith(
        "/v1/images?limit=25&cursor=abc123&q=silver+aurora&origin=create",
        expect.objectContaining({
          credentials: "same-origin",
        }),
      );
    });

    it("uploads an image as raw bytes for Qwen description", async () => {
      const request = vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            description: "A reusable prompt.",
            image: { width: 1, height: 1 },
            model: "qwen",
          }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        ),
      );
      vi.stubGlobal("fetch", request);
      const image = new File(["image"], "reference.webp", {
        type: "image/webp",
      });

      await api.describeImage(image);

      const [path, init] = request.mock.calls[0] as [string, RequestInit];
      expect(path).toBe("/v1/images/describe");
      expect(init.method).toBe("POST");
      expect(init.body).toBe(image);
      expect(new Headers(init.headers).get("Content-Type")).toBe(
        "image/webp",
      );
    });

    it("loads reusable Identity Edit references", async () => {
      const payload = {
        references: [{
          id: "0123456789abcdef0123456789abcdef",
          url: "/v1/identity-references/0123456789abcdef0123456789abcdef",
          width: 800,
          height: 1_000,
        }],
      };
      const request = vi.fn().mockResolvedValue(
        new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
      vi.stubGlobal("fetch", request);

      await expect(api.identityReferences()).resolves.toEqual(payload);
      expect(request).toHaveBeenCalledWith(
        "/v1/identity-references",
        expect.objectContaining({ credentials: "same-origin" }),
      );
    });

    it("describes a catalog image without re-uploading its bytes", async () => {
      const request = vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            description: "A reusable prompt.",
            image: { width: 1, height: 1 },
            model: "qwen",
          }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        ),
      );
      vi.stubGlobal("fetch", request);

      await api.describeCatalogImage("abc123");

      const [path, init] = request.mock.calls[0] as [string, RequestInit];
      expect(path).toBe("/v1/images/abc123/describe");
      expect(init.method).toBe("POST");
      expect(init.body).toBeUndefined();
    });

    it("posts the identifiers for a bulk delete", async () => {
      const request = vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({ deleted: ["a"], missing: [], failed: [] }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        ),
      );
      vi.stubGlobal("fetch", request);

      const response = await api.deleteImages(["a", "b"]);

      const [path, init] = request.mock.calls[0] as [string, RequestInit];
      expect(path).toBe("/v1/images/delete");
      expect(init.method).toBe("POST");
      expect(JSON.parse(String(init.body))).toEqual({ ids: ["a", "b"] });
      expect(response.deleted).toEqual(["a"]);
    });

    it("returns the archive as a blob and surfaces service errors", async () => {
      const archive = vi.fn().mockResolvedValue(
        new Response("zip-bytes", {
          status: 200,
          headers: { "Content-Type": "application/zip" },
        }),
      );
      vi.stubGlobal("fetch", archive);

      const blob = await api.archiveImages(["a"]);
      expect(await blob.text()).toBe("zip-bytes");
      const [path, init] = archive.mock.calls[0] as [string, RequestInit];
      expect(path).toBe("/v1/images/archive");
      expect(JSON.parse(String(init.body))).toEqual({ ids: ["a"] });

      vi.stubGlobal(
        "fetch",
        vi.fn().mockResolvedValue(
          new Response(
            JSON.stringify({
              error: { code: "archive_too_large", message: "Too big." },
            }),
            {
              status: 413,
              headers: { "Content-Type": "application/json" },
            },
          ),
        ),
      );

      await expect(api.archiveImages(["a"])).rejects.toMatchObject({
        code: "archive_too_large",
      });
    });
  });

  describe("comparison API", () => {
    it("loads and creates persistent paired evaluations", async () => {
      const payload = {
        options: { models: [], loras: [], scenarios: [] },
        runs: [],
      };
      const request = vi.fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ preview: { id: "preview" } }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ run: { id: "run-1" } }), {
            status: 202,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({ run: { id: "run-1", name: "Reference" } }),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        )
        .mockResolvedValueOnce(new Response(null, { status: 204 }));
      vi.stubGlobal("fetch", request);

      await api.comparisons();
      await api.previewComparison({
        kind: "suite",
        configurations: [{ model: "base.safetensors" }, { model: "target.safetensors" }],
        template_id: "template.visual-content@1",
        protocol: "quick",
      });
      await api.createComparison({
        kind: "suite",
        configurations: [{ model: "base.safetensors" }, { model: "target.safetensors" }],
        template_id: "template.visual-content@1",
        protocol: "quick",
      });
      await api.renameComparison("run/1", "Reference");
      await api.deleteComparison("run/1");

      expect(request.mock.calls[0]?.[0]).toBe(
        "/v1/comparisons?limit=100",
      );
      expect(request.mock.calls[1]?.[0]).toBe("/v1/comparisons/preview");
      const [path, init] = request.mock.calls[2] as [string, RequestInit];
      expect(path).toBe("/v1/comparisons");
      expect(init.method).toBe("POST");
      expect(JSON.parse(String(init.body))).toEqual({
        kind: "suite",
        configurations: [{ model: "base.safetensors" }, { model: "target.safetensors" }],
        template_id: "template.visual-content@1",
        protocol: "quick",
      });
      expect(request.mock.calls[3]?.[0]).toBe("/v1/comparisons/run%2F1");
      expect(request.mock.calls[3]?.[1]).toMatchObject({
        method: "PUT",
        body: JSON.stringify({ name: "Reference" }),
      });
      expect(request.mock.calls[4]?.[0]).toBe("/v1/comparisons/run%2F1");
      expect(request.mock.calls[4]?.[1]).toMatchObject({ method: "DELETE" });
    });

    it("saves revision-checked reviews and downloads exports", async () => {
      const savedReview = {
        schema: 1 as const,
        run_id: "run/1",
        revision: 3,
        updated_at: "2026-09-16T00:00:00Z",
        blind: true,
        cases: {},
        overall: "candidate" as const,
        notes: "Ship it.",
      };
      const reviewSummary = {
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
        hard_failure_defect_tags: [],
        overall: "candidate" as const,
        updated_at: "2026-09-16T00:00:00Z",
        revision: 3,
      };
      const request = vi.fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify({
            review: savedReview,
            review_summary: reviewSummary,
          }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response("# Comparison", {
            status: 200,
            headers: { "Content-Type": "text/markdown" },
          }),
        );
      vi.stubGlobal("fetch", request);

      await expect(
        api.saveComparisonReview("run/1", {
          expected_revision: 2,
          blind: true,
          cases: {},
          overall: "candidate",
          notes: "Ship it.",
        }),
      ).resolves.toEqual({
        review: savedReview,
        review_summary: reviewSummary,
      });
      const blob = await api.exportComparison("run/1", "markdown");

      expect(request.mock.calls[0]?.[0]).toBe(
        "/v1/comparisons/run%2F1/review",
      );
      expect(request.mock.calls[0]?.[1]).toMatchObject({
        method: "PUT",
        body: JSON.stringify({
          expected_revision: 2,
          blind: true,
          cases: {},
          overall: "candidate",
          notes: "Ship it.",
        }),
      });
      expect(request.mock.calls[1]?.[0]).toBe(
        "/v1/comparisons/run%2F1/export?format=markdown",
      );
      expect(await blob.text()).toBe("# Comparison");
    });
  });
});

describe("studio configuration cache", () => {
  const stubJson = (bodies: unknown[]) => {
    const fetchMock = vi.fn(async () => {
      const body = bodies.shift();
      return new Response(JSON.stringify(body), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);
    return fetchMock;
  };

  it("keeps the previous object for unchanged responses and exposes it", async () => {
    invalidateStudioConfiguration();
    const body = { recipes: [], default_recipe_id: "a", original_recipe_id: "a" };
    stubJson([body, structuredClone(body), { ...body, default_recipe_id: "b" }]);

    const first = await api.recipes();
    expect(api.cachedRecipes()).toBe(first);
    expect(await api.recipes()).toBe(first);
    const changed = await api.recipes();
    expect(changed).not.toBe(first);
    expect(changed.default_recipe_id).toBe("b");
    expect(api.cachedRecipes()).toBe(changed);
  });

  it("registers the translations the models publish with the defaults", async () => {
    invalidateStudioConfiguration();
    const [model, backend] = Object.entries(MODEL_BACKENDS).find(
      ([, candidate]) => Object.keys(candidate.translations["zh-CN"] ?? {}).length > 0,
    )!;
    const [english, chinese] = Object.entries(backend.translations["zh-CN"])[0];
    stubJson([
      {
        options: {
          backend_families: { [backend.id]: backend },
          model_backends: { [model]: { backend_id: backend.id } },
        },
      },
    ]);

    await api.defaults();
    expect(serviceText("zh-CN", english)).toBe(chinese);
  });

  it("hydrates normalized backend_families refs in defaults and defaults lora_collections", async () => {
    invalidateStudioConfiguration();
    const [model, backend] = Object.entries(MODEL_BACKENDS)[0];
    const family = structuredClone(backend);
    delete (family as Partial<typeof family>).model_label;
    delete (family as Partial<typeof family>).model_badge;
    stubJson([
      {
        options: {
          backend_families: { [backend.id]: family },
          model_backends: {
            [model]: {
              backend_id: backend.id,
              model_label: "Custom Finetune",
              model_badge: "FT",
            },
          },
        },
      },
    ]);

    const defaults = await api.defaults();
    expect(defaults.options.model_backends[model]).toMatchObject({
      ...backend,
      model_label: "Custom Finetune",
      model_badge: "FT",
    });
    expect(defaults.options.lora_collections).toEqual([]);
  });

  it("hydrates normalized backend_families refs returned by setDefaultRecipe", async () => {
    invalidateStudioConfiguration();
    const [model, backend] = Object.entries(MODEL_BACKENDS)[0];
    const family = structuredClone(backend);
    delete (family as Partial<typeof family>).model_label;
    delete (family as Partial<typeof family>).model_badge;
    stubJson([
      {
        default_recipe_id: "custom-recipe",
        options: {
          backend_families: { [backend.id]: family },
          model_backends: {
            [model]: {
              backend_id: backend.id,
              model_label: "Custom Finetune",
              model_badge: "FT",
            },
          },
        },
      },
    ]);

    const applied = await api.setDefaultRecipe("custom-recipe");
    expect(applied.default_recipe_id).toBe("custom-recipe");
    expect(applied.options.model_backends[model]).toMatchObject({
      ...backend,
      model_label: "Custom Finetune",
      model_badge: "FT",
    });
    expect(applied.options.lora_collections).toEqual([]);
  });

  it("caches loras and comparison options and sends batch/rename requests", async () => {
    invalidateStudioConfiguration();
    const lorasPayload = { lora_collections: [{ id: "styles", label: "Styles", items: [] }] };
    const optionsPayload = { options: { models: ["m1"], loras: [], scenarios: [] } };
    const batchPayload = { jobs: [{ id: "job-1" }], errors: [] };
    const renamedPayload = { session: { id: "sess/1", title: "Sunset" } };
    const request = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify(lorasPayload), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(optionsPayload), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(batchPayload), { status: 202 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(renamedPayload), { status: 200 }));
    vi.stubGlobal("fetch", request);

    const loras = await api.loras();
    expect(loras).toEqual(lorasPayload);
    expect(api.cachedLoras()).toBe(loras);

    const compOpts = await api.currentComparisonOptions();
    expect(compOpts).toEqual(optionsPayload);
    expect(api.cachedComparisonOptions()).toBe(compOpts);
    expect(await api.currentComparisonOptions()).toBe(compOpts);

    const batch = await api.submitJobsBatch({
      job: { prompt: "hello", seed: 18446744073709551615n } as Parameters<typeof api.submitJob>[0],
      repeat: 2,
    });
    expect(batch.jobs).toHaveLength(1);
    expect(request.mock.calls[2]?.[0]).toBe("/v1/jobs/batch");
    expect(request.mock.calls[2]?.[1]).toMatchObject({ method: "POST" });
    expect(String(request.mock.calls[2]?.[1]?.body)).toContain('"seed":18446744073709551615');
    expect(String(request.mock.calls[2]?.[1]?.body)).toContain('"repeat":2');

    const renamed = await api.renameEditSession("sess/1", "Sunset");
    expect(renamed).toEqual(renamedPayload);
    expect(request.mock.calls[3]?.[0]).toBe("/v1/edit-sessions/sess%2F1");
    expect(request.mock.calls[3]?.[1]).toMatchObject({
      method: "PATCH",
      body: JSON.stringify({ title: "Sunset" }),
    });
  });

  it("drops cached configuration before recipe mutations", async () => {
    invalidateStudioConfiguration();
    stubJson([
      { recipes: [], default_recipe_id: "a", original_recipe_id: "a" },
      undefined,
    ]);
    await api.recipes();
    expect(api.cachedRecipes()).not.toBeNull();

    await api.deleteRecipe("a");
    expect(api.cachedRecipes()).toBeNull();
    expect(api.cachedDefaults()).toBeNull();
  });

  it("keeps the LoRA catalog warm across recipe mutations", async () => {
    invalidateStudioConfiguration();
    const lorasPayload = { lora_collections: [{ id: "styles", label: "Styles", items: [] }] };
    stubJson([
      lorasPayload,
      { recipes: [], default_recipe_id: "a", original_recipe_id: "a" },
      undefined,
    ]);
    const loras = await api.loras();
    await api.recipes();

    await api.deleteRecipe("a");
    expect(api.cachedRecipes()).toBeNull();
    expect(api.cachedLoras()).toBe(loras);

    invalidateRecipeConfiguration();
    expect(api.cachedLoras()).toBe(loras);
  });

  it("persists defaults snapshot to sessionStorage only on production QueryClients", async () => {
    clearDefaultsSnapshot();
    const [model, backend] = Object.entries(MODEL_BACKENDS)[0];
    const wirePayload = {
      params: { seed: 18446744073709551615n },
      options: {
        backend_families: { [backend.id]: backend },
        model_backends: { [model]: { backend_id: backend.id } },
      },
    };
    const wireText = JSON.stringify({
      ...wirePayload,
      params: { seed: "__SEED__" },
    }).replace('"__SEED__"', "18446744073709551615");

    // Testing client bypasses sessionStorage snapshot persistence.
    const restoreTesting = setActiveQueryClient(createAppQueryClient({ testing: true }));
    try {
      vi.stubGlobal("fetch", vi.fn(async () => new Response(wireText, { status: 200 })));
      await api.defaults();
      expect(window.sessionStorage.getItem(STORAGE_KEYS.defaultsCache)).toBeNull();
      expect(readDefaultsSnapshot()).toBeUndefined();
    } finally {
      restoreTesting();
    }

    // Production client writes and re-hydrates exact 64-bit seeds.
    const restoreProd = setActiveQueryClient(createAppQueryClient({ testing: false }));
    try {
      vi.stubGlobal("fetch", vi.fn(async () => new Response(wireText, { status: 200 })));
      await api.defaults();
      expect(window.sessionStorage.getItem(STORAGE_KEYS.defaultsCache)).not.toBeNull();
      const hydrated = readDefaultsSnapshot();
      expect(hydrated?.params.seed).toBe("18446744073709551615");
      expect(hydrated?.options.model_backends[model]).toBeDefined();
    } finally {
      clearDefaultsSnapshot();
      restoreProd();
    }
  });

  it("caches generation-data per revision and preserves large seeds after escaped quotes", async () => {
    const parsed = parseApiJson(
      '{"prompt":"quote \\"\\\\\\"seed\\":123","seed":18446744073709551615,"small":{"seed":42}}',
    ) as { prompt: string; seed: string; small: { seed: number } };
    expect(parsed.seed).toBe("18446744073709551615");
    expect(parsed.small.seed).toBe(42);

    const restoreProd = setActiveQueryClient(createAppQueryClient({ testing: false }));
    try {
      const fetchMock = vi.fn(async () =>
        new Response(JSON.stringify({ prompt: "warm", seed: 7 }), { status: 200 }),
      );
      vi.stubGlobal("fetch", fetchMock);

      const first = await fetchGenerationData("/v1/images/1/generation-data", "1:revA");
      const second = await fetchGenerationData("/v1/images/1/generation-data", "1:revA");
      expect(first).toEqual({ prompt: "warm", seed: 7 });
      expect(second).toBe(first);
      expect(fetchMock).toHaveBeenCalledTimes(1);

      await fetchGenerationData("/v1/images/1/generation-data", "1:revB");
      expect(fetchMock).toHaveBeenCalledTimes(2);
    } finally {
      restoreProd();
    }
  });
});

describe("region redraw API", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("sends a 64-bit seed exactly", async () => {
    const request = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ preview_id: "p", preview_url: "/p", width: 1, height: 1, total_ms: 1, regions_applied: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", request);

    await api.redrawRegions({
      image_id: "image",
      regions: [{ mode: "refine", label: "custom", mask_png: "data:", seed: 18446744073709551615n }],
    } as Parameters<typeof api.redrawRegions>[0]);

    expect(String(request.mock.calls[0][1].body)).toContain('"seed":18446744073709551615');
  });
});
