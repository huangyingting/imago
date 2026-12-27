import { describe, expect, it } from "vitest";

import { describeNegativeUse } from "../../src/components/ImageDetailDrawer";

describe("describeNegativeUse", () => {
  it("reports negative-conditioning guidance as applied", () => {
    const result = describeNegativeUse({
      cfg: 1,
      negative_guidance: {
        enabled: true,
        strength: 0.2,
        steps: 5,
        effective_steps: 5,
      },
    });

    expect(result.applied).toBe(true);
    expect(result.detail).toContain("0.2");
    expect(result.detail).toContain("5 steps");
  });

  it("reports classifier-free guidance as applied", () => {
    const result = describeNegativeUse({
      cfg: 3.5,
      negative_guidance: { enabled: false, strength: 0, effective_steps: 0 },
    });

    expect(result.applied).toBe(true);
    expect(result.detail).toContain("3.5");
  });

  it("marks a recorded prompt as unused when both paths are off", () => {
    const result = describeNegativeUse({
      cfg: 1,
      negative_guidance: {
        enabled: false,
        strength: 0,
        steps: 5,
        effective_steps: 0,
      },
    });

    expect(result.applied).toBe(false);
    expect(result.detail).toContain("not applied");
  });

  it("treats a zero-strength guidance block as unused", () => {
    expect(
      describeNegativeUse({
        cfg: 1,
        negative_guidance: { enabled: true, strength: 0, effective_steps: 0 },
      }).applied,
    ).toBe(false);
  });

  it("stays conservative without metadata", () => {
    expect(describeNegativeUse(null).applied).toBe(false);
  });
});
