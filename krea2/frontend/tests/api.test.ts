import { describe, expect, it } from "vitest";

import {
  ApiError,
  parseApiError,
  parseApiJson,
} from "../src/lib/api";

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
});
