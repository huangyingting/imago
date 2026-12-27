import { describe, expect, it, vi } from "vitest";

import { ViewLoadBoundary } from "../../src/components/ViewLoadBoundary";
import { render } from "../harness";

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
    expect(alert?.textContent).toContain("Failed to fetch dynamically imported module");
    expect(alert?.querySelector("button")?.textContent).toBe("Reload");
    harness.unmount();
    vi.restoreAllMocks();
  });

  it("recovers cleanly when Try again is clicked after a transient render error", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let shouldThrow = true;
    function FlakyView() {
      if (shouldThrow) throw new Error("Simulated render crash");
      return <div data-testid="recovered">Healthy view</div>;
    }

    const harness = render(
      <ViewLoadBoundary>
        <FlakyView />
      </ViewLoadBoundary>,
    );
    try {
      const alert = harness.container.querySelector('[role="alert"]');
      expect(alert?.textContent).toContain("Simulated render crash");

      shouldThrow = false;
      const retryButton = Array.from(harness.container.querySelectorAll("button")).find(
        (button) => button.textContent === "Try again",
      );
      expect(retryButton).toBeDefined();
      await harness.act(() => {
        retryButton!.click();
      });
      expect(harness.container.querySelector('[data-testid="recovered"]')?.textContent).toBe(
        "Healthy view",
      );
    } finally {
      harness.unmount();
      vi.restoreAllMocks();
    }
  });
});
