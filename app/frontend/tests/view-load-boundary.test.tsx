import { describe, expect, it, vi } from "vitest";

import { ViewLoadBoundary } from "../src/components/ViewLoadBoundary";
import { render } from "./harness";

function MissingChunk(): never {
  throw new TypeError("Failed to fetch dynamically imported module");
}

describe("ViewLoadBoundary", () => {
  it("offers a reload instead of blanking the app when a view fails to load", () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const harness = render(
      <ViewLoadBoundary>
        <MissingChunk />
      </ViewLoadBoundary>,
    );

    const alert = harness.container.querySelector('[role="alert"]');
    expect(alert?.textContent).toContain("This view could not load.");
    expect(alert?.querySelector("button")?.textContent).toBe("Reload");
    harness.unmount();
    vi.restoreAllMocks();
  });
});
