import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

// @ts-expect-error ESM generator tool has no .d.ts
import { generateApiTypes } from "../../../tools/generate_api_types.mjs";
import { OPENAPI_VERSION, type ApiPath, type ApiSchema } from "../../src/types/api.generated";
import {
  asEditSessionId,
  asImageId,
  asJobId,
  asRecipeId,
  type ImageId,
  type JobId,
} from "../../src/types/ids";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(HERE, "..", "..", "..");
const OPENAPI_PATH = path.join(APP_ROOT, "backend", "imago", "openapi.json");
const GENERATED_PATH = path.join(APP_ROOT, "frontend", "src", "types", "api.generated.ts");

describe("OpenAPI 3.1 TypeScript contract", () => {
  it("keeps frontend/src/types/api.generated.ts strictly in sync with backend/imago/openapi.json", () => {
    const doc = JSON.parse(fs.readFileSync(OPENAPI_PATH, "utf8"));
    const expected = generateApiTypes(doc);
    const actual = fs.readFileSync(GENERATED_PATH, "utf8");

    expect(OPENAPI_VERSION).toBe("3.1.0");
    expect(actual).toBe(expected);
  });

  it("publishes every core Studio API endpoint in the generated path contract", () => {
    const requiredPaths: ApiPath[] = [
      "/v1/status",
      "/v1/defaults",
      "/v1/events",
      "/v1/jobs",
      "/v1/jobs/batch",
      "/v1/images",
      "/v1/recipes",
      "/v1/loras",
      "/v1/comparisons",
      "/v1/comparisons/options",
      "/v1/workflow-templates",
      "/v1/workflow-runs",
      "/v1/edit-sessions",
      "/v1/regions/capabilities",
    ];
    const doc = JSON.parse(fs.readFileSync(OPENAPI_PATH, "utf8")) as {
      paths: Record<string, unknown>;
    };
    for (const route of requiredPaths) {
      expect(doc.paths).toHaveProperty(route);
    }

    // Type-level check that core generated wire schemas remain defined.
    const sampleError: ApiSchema<"ApiErrorEnvelope"> = {
      error: { code: "invalid_request", message: "bad input" },
    };
    expect(sampleError.error.code).toBe("invalid_request");
  });

  it("provides branded entity ID constructors that remain string-compatible", () => {
    const imageId: ImageId = asImageId("img-1");
    const jobId: JobId = asJobId("job-1");
    const recipeId = asRecipeId("recipe-1");
    const sessionId = asEditSessionId("sess-1");

    expect(String(imageId)).toBe("img-1");
    expect(String(jobId)).toBe("job-1");
    expect(String(recipeId)).toBe("recipe-1");
    expect(String(sessionId)).toBe("sess-1");
  });
});
