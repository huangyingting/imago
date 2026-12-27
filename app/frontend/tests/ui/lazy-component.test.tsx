import type { ComponentType } from "react";
import { describe, expect, it } from "vitest";

import { lazyComponent } from "../../src/lib/lazyComponent";
import { render } from "../harness";

describe("lazyComponent", () => {
  it("renders nothing until loaded, then renders synchronously", async () => {
    let resolve: (component: ComponentType<{ label: string }>) => void = () => {};
    let calls = 0;
    const lazy = lazyComponent<{ label: string }>(() => {
      calls += 1;
      return new Promise((done) => {
        resolve = done;
      });
    });
    const first = render(<lazy.Component label="ready" />);
    expect(first.container.textContent).toBe("");
    await first.act(async () => {
      resolve(({ label }) => <span>{label}</span>);
    });
    expect(first.container.textContent).toBe("ready");
    first.unmount();

    const second = render(<lazy.Component label="again" />);
    expect(second.container.textContent).toBe("again");
    expect(calls).toBe(1);
    second.unmount();
  });

  it("retries a load that failed", async () => {
    let attempts = 0;
    const lazy = lazyComponent<object>(async () => {
      attempts += 1;
      if (attempts === 1) throw new Error("chunk failed");
      return () => <span>loaded</span>;
    });
    await expect(lazy.preload()).rejects.toThrow("chunk failed");
    await lazy.preload();
    const harness = render(<lazy.Component />);
    expect(harness.container.textContent).toBe("loaded");
    harness.unmount();
  });
});
