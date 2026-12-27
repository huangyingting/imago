import { describe, expect, it } from "vitest";

import { exactSeed, parseApiJson } from "../../src/lib/api";

describe("exactSeed", () => {
  it("keeps 64-bit seeds exact whether typed, numeric or returned as API strings", () => {
    const big = "18446744073709551615";
    expect(exactSeed(big)).toBe(18446744073709551615n);
    expect(exactSeed(" 42 ")).toBe(42n);
    expect(exactSeed(42)).toBe(42n);
    // The API parser leaves seeds past 2^53 as strings so they do not round.
    const parsed = parseApiJson(`{"settings":{"seed":${big}}}`) as { settings: { seed: unknown } };
    expect(exactSeed(parsed.settings.seed)).toBe(18446744073709551615n);
  });

  it("rejects anything that is not an unsigned integer", () => {
    for (const value of ["", "-1", "1.5", "abc", -3, 1.5, Number.MAX_SAFE_INTEGER + 2, undefined, null]) {
      expect(exactSeed(value)).toBeUndefined();
    }
  });
});
