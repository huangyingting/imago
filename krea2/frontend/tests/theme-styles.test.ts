import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const styles = readFileSync(resolve("frontend/src/styles.css"), "utf8");
const foundationMarker =
  "/* -------------------------------------------------------------- foundation */";

describe("shared theme styles", () => {
  it("keeps literal colors in the shared token palette", () => {
    const foundationIndex = styles.indexOf(foundationMarker);
    expect(foundationIndex).toBeGreaterThan(0);
    const componentStyles = styles.slice(foundationIndex);

    expect(componentStyles).not.toMatch(/#[0-9a-f]{3,8}\b/i);
    expect(componentStyles).not.toMatch(/\brgba?\(/i);
  });
});
