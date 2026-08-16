import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";

import App from "../src/App";
import { ImageDetailDrawer } from "../src/components/ImageDetailDrawer";
import { GalleryView } from "../src/views/GalleryView";
import type { ImageRecord } from "../src/types/api";

const image: ImageRecord = {
  id: "abc123",
  origin: "job",
  path: "/data/out/sample.png",
  width: 2048,
  height: 2048,
  format: "png",
  size: 4_100_000,
  modified_at: "2026-01-01T00:00:00Z",
  urls: {
    image: "/v1/images/abc123/file",
    thumbnail: "/v1/images/abc123/thumbnail",
    generation_data: "/v1/images/abc123/generation-data",
  },
};

describe("App", () => {
  it("renders the Create workspace as the default view", () => {
    window.history.replaceState(null, "", "#create");

    const html = renderToString(<App />);

    expect(html).toContain("Turn an idea into");
    expect(html).toContain("Describe your image");
    expect(html).toContain("Advanced controls");
    expect(html).toContain('class="view-swap"');
  });

  it("keeps service health in the shell instead of the compose page", () => {
    window.history.replaceState(null, "", "#create");

    const html = renderToString(<App />);

    expect(html).toContain('aria-label="Service status"');
    expect(html).toContain("Connecting");
    expect(html).not.toContain("Recent creations");
  });

  it("no longer sweeps a progress beam across the header", () => {
    window.history.replaceState(null, "", "#create");

    const html = renderToString(<App />);

    expect(html).not.toContain("app-shell__beam");
  });
});

describe("GalleryView", () => {
  it("renders a density-aware responsive grid", () => {
    const html = renderToString(<GalleryView revision={0} onNotify={() => {}} />);

    expect(html).toContain('class="gallery-grid gallery-grid--loading"');
    expect(html).toContain('data-density="cozy"');
    expect(html).toContain("Gallery tile size");
  });

  it("streams pages on scroll instead of a load-more button", () => {
    const html = renderToString(<GalleryView revision={0} onNotify={() => {}} />);

    expect(html).not.toContain("Load more");
  });
});

describe("ImageDetailDrawer", () => {
  it("shows a WebP preview and defers the original", () => {
    const html = renderToString(
      <ImageDetailDrawer
        image={image}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
      />,
    );

    expect(html).toContain("/v1/images/abc123/thumbnail?max_side=512");
    expect(html).toContain("/v1/images/abc123/thumbnail?max_side=1024");
    expect(html).toContain("Preview 1024 × 1024 WebP");
    expect(html).not.toContain('class="viewer__layer viewer__layer--full');
    expect(html).toContain("/v1/images/abc123/file");
  });

  it("omits browsing controls when no neighbours exist", () => {
    const html = renderToString(
      <ImageDetailDrawer
        image={image}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
      />,
    );

    expect(html).not.toContain("viewer-nav");
    expect(html).not.toContain("viewer__count");
  });

  it("offers previous and next browsing with a position readout", () => {
    const html = renderToString(
      <ImageDetailDrawer
        image={image}
        onClose={() => {}}
        onDeleted={() => {}}
        onNotify={() => {}}
        onPrevious={() => {}}
        onNext={null}
        position={7}
        total={42}
      />,
    );

    expect(html).toContain('aria-label="Previous image"');
    expect(html).toContain('aria-label="Next image"');
    expect(html).toContain('class="viewer__count"');
    expect(html).toContain("42");
    const next = html.slice(html.indexOf("viewer-nav__button--next"));
    expect(next.slice(0, 120)).toContain("disabled");
  });
});
