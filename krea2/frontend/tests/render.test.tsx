import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";

import App from "../src/App";

describe("App", () => {
  it("renders the Create workspace as the default view", () => {
    window.history.replaceState(null, "", "#create");

    const html = renderToString(<App />);

    expect(html).toContain("Turn an idea into");
    expect(html).toContain("Describe your image");
    expect(html).toContain("Advanced controls");
  });
});
