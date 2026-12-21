import { renderToString } from "react-dom/server";
import { prerender } from "react-dom/static";
import type { ComponentProps } from "react";
import { beforeAll, describe, expect, it } from "vitest";

import App, { serviceInstanceChanged } from "../src/App";
import { ImageDetailDrawer } from "../src/components/ImageDetailDrawer";
import { GalleryView } from "../src/views/GalleryView";
import type { ImageRecord } from "../src/types/api";
import { overlay, render } from "./harness";

const image: ImageRecord = {
  id: "abc123",
  revision: "rev-1",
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
  it("detects a backend restart across a deployment", () => {
    const previous = {
      mode: "source",
      state: "idle",
      ready: true,
      uptime_seconds: 120,
      stage: null,
      current: null,
      queue: null,
      last_error: null,
      last_outputs: [],
      instance_id: "old",
    };

    expect(serviceInstanceChanged(previous, {
      ...previous,
      uptime_seconds: 1,
      instance_id: "new",
    })).toBe(true);
    expect(serviceInstanceChanged(previous, {
      ...previous,
      uptime_seconds: 125,
    })).toBe(false);
    expect(serviceInstanceChanged(
      { ...previous, instance_id: undefined },
      { ...previous, uptime_seconds: 1, instance_id: "new" },
    )).toBe(true);
    expect(serviceInstanceChanged(
      previous,
      { ...previous, uptime_seconds: 1, instance_id: undefined },
    )).toBe(true);
    expect(serviceInstanceChanged(
      { ...previous, instance_id: undefined },
      { ...previous, instance_id: undefined, uptime_seconds: 1 },
    )).toBe(true);
  });

  it("renders the Create workspace as the default view", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    expect(html).toContain('<h1 class="sr-only">Studio</h1>');
    expect(html).toContain(">Prompt</label>");
    expect(html).toContain('aria-controls="advanced-controls"');
    expect(html).toContain('class="view-swap"');
    expect(html).toContain(
      'class="main-content main-content--studio"',
    );
  });

  it("falls back from the retired Label hash to Studio", () => {
    window.history.replaceState(null, "", "#label");

    const html = renderToString(<App />);

    expect(html).toContain('<h1 class="sr-only">Studio</h1>');
    expect(html).not.toContain('<h1 class="sr-only">Label</h1>');
  });

  it("unifies the prompt canvas and settings rail in one workspace", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    // The workspace stays flat, with independent editor and inspector areas.
    expect(html).toContain('class="composer"');
    expect(html).not.toContain('class="composer panel"');
    expect(html).toContain('class="composer__canvas"');
    expect(html).toContain('class="composer__rail"');
    expect(html).not.toContain('class="program-panel"');
    expect(html).toContain(
      'class="composer__canvas"><section class="recipe-bar"',
    );
    expect(html).not.toContain('class="composer__canvas panel"');
    expect(html).not.toContain('class="composer__rail panel"');
    expect(html).toContain('class="composer__rail-scroll"');
    expect(html).toContain('class="composer__primary-actions"');
    expect(html).toContain('class="button button--secondary button--describe"');
    expect(html).not.toContain('class="workspace-heading"');
    expect(html).not.toContain('class="run-summary"');
    for (const heading of [
      "Base generation",
      "Style",
      "Image enhancements",
      "Generation checks",
      "Saving",
      "Image pipeline",
    ]) {
      expect(html).toContain(`>${heading}<`);
    }
    expect(html).not.toContain("create-hero");
  });

  it("leads with controls rather than promotional headings or prompt instructions", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    expect(html).not.toContain("Create an image");
    expect(html).not.toContain("Your ideas. Your models. Your machine.");
    expect(html).not.toContain("Creative direction");
    expect(html).not.toContain("Private by design");
    expect(html).not.toContain("A clear direction goes a long way.");
    expect(html).not.toContain("Frame &amp; detail");
    expect(html).toContain(">Prompt</label>");
    expect(html).toContain(">Parameters</h2>");
    expect(html).not.toContain("Start with a prompt. Tune only what matters.");
  });

  it("keeps service health in the shell instead of the compose page", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    expect(html).toContain('aria-label="Service status"');
    expect(html).toContain("Connecting");
    expect(html).not.toContain("Recent creations");
  });

  it("no longer sweeps a progress beam across the header", () => {
    window.history.replaceState(null, "", "#studio");

    const html = renderToString(<App />);

    expect(html).not.toContain("app-shell__beam");
    expect(html).not.toContain("status__thread");
  });

  it("constrains Compare to a viewport shell with two scroll regions", async () => {
    window.history.replaceState(null, "", "#compare");

    // Compare is code-split; prerender waits for the lazy view to resolve.
    const { prelude } = await prerender(<App />);
    const html = await new Response(prelude).text();

    expect(html).toContain('class="app-shell app-shell--compare"');
    expect(html).toContain('data-scroll-region="sidebar-panel"');
    expect(html).toContain('data-scroll-region="results"');
  });
});

describe("GalleryView", () => {
  it("renders a density-aware responsive grid", () => {
    const html = renderToString(
      <GalleryView
        update={{
          token: 0,
          pending: false,
          preserveTail: true,
          deletedIds: [],
        }}
        onNotify={() => {}}
      />,
    );

    expect(html).toContain('class="gallery-grid gallery-grid--loading"');
    expect(html).toContain('data-density="cozy"');
    expect(html).toContain("Gallery tile size");
  });

  it("streams pages on scroll instead of a load-more button", () => {
    const html = renderToString(
      <GalleryView
        update={{
          token: 0,
          pending: false,
          preserveTail: true,
          deletedIds: [],
        }}
        onNotify={() => {}}
      />,
    );

    expect(html).not.toContain("Load more");
  });
});

/**
 * The drawer portals to the body to escape the animated view wrapper, and the
 * server renderer cannot follow a portal, so its markup is read from the DOM.
 */
function drawerHtml(
  props: Partial<ComponentProps<typeof ImageDetailDrawer>> = {},
) {
  const harness = render(
    <ImageDetailDrawer
      image={image}
      onClose={() => {}}
      onDeleted={() => {}}
      onNotify={() => {}}
      {...props}
    />,
  );
  const html = overlay().innerHTML;
  harness.unmount();
  return html;
}

describe("ImageDetailDrawer", () => {
  beforeAll(() => {
    Element.prototype.scrollTo ??= () => {};
  });

  it("shows a WebP preview and defers the original", () => {
    const html = drawerHtml();

    expect(html).toContain("/v1/images/abc123/thumbnail?max_side=512");
    expect(html).toContain("/v1/images/abc123/thumbnail?max_side=1024");
    // The information panel states file size and which image layer loaded.
    expect(html).toContain('class="image-detail__layer">Preview');
    expect(html).toContain("2048");
    expect(html).not.toContain('class="viewer__layer viewer__layer--full');
    expect(html).not.toContain("/v1/images/abc123/file");
  });

  it("keeps Close with disabled browsing controls when no neighbours exist", () => {
    const html = drawerHtml();

    expect(html).toContain("image-detail__navigation");
    expect(html).toContain("image-detail__nav-button");
    expect(html).toContain('aria-label="Close image detail"');
    expect(html).not.toContain("viewer-nav");
    expect(html).not.toContain("viewer__count");

    const host = document.createElement("div");
    host.innerHTML = html;
    const navigation = host.querySelector(".image-detail__navigation");
    expect(
      navigation?.querySelector<HTMLButtonElement>(
        '[aria-label="Previous image"]',
      )?.disabled,
    ).toBe(true);
    expect(
      navigation?.querySelector<HTMLButtonElement>(
        '[aria-label="Next image"]',
      )?.disabled,
    ).toBe(true);
    expect(
      navigation?.querySelector('[aria-label="Close image detail"]'),
    ).toBeNull();
    expect(
      host.querySelector(".image-detail__head")
        ?.querySelector('[aria-label="Close image detail"]'),
    ).not.toBeNull();
  });

  it("keeps identity in the first of three compact panel sections", () => {
    const html = drawerHtml();

    expect(html).not.toContain('class="image-detail__bar"');
    expect(html).toContain('class="image-detail__head"');
    expect(html).not.toContain('aria-label="Download original"');
    expect(html).toContain('aria-label="Delete image"');
    expect(html).toContain('aria-label="Close image detail"');
    expect(html).not.toContain("viewer__bar");
    expect(html).not.toContain("viewer-nav");
    expect(html).not.toContain("image-detail__visual-meta");
    const drawer = html.slice(html.indexOf('class="image-detail__drawer"'));
    const stage = html.slice(
      html.indexOf('class="image-detail__stage"'),
      html.indexOf('class="image-detail__drawer"'),
    );
    expect(stage).not.toContain("image-detail__stage-info");
    expect(stage).not.toContain("image-detail__path");
    expect(drawer).toContain('class="image-detail__head"');
    expect(drawer).toContain('class="image-detail__scroll"');
    expect(drawer).toContain('class="image-detail__controls"');
    expect(drawer).toContain('class="image-detail__tools"');
    expect(drawer).toContain("image-information");
    expect(drawer).toContain("image-detail__path");
    const host = document.createElement("div");
    host.innerHTML = html;
    const head = host.querySelector(".image-detail__head");
    const sections = host.querySelectorAll<HTMLElement>(
      ".image-detail__section",
    );
    expect(sections).toHaveLength(3);
    expect(sections[0]?.classList).toContain("image-information");
    expect(sections[0]?.classList).toContain("is-open");
    expect(sections[1]?.classList).not.toContain("is-open");
    expect(sections[2]?.classList).not.toContain("is-open");
    expect(head?.querySelector(".image-detail__path")).toBeNull();
    expect(head?.contains(host.querySelector(".image-detail__tools"))).toBe(true);
    expect(
      head?.contains(host.querySelector('[aria-label="Close image detail"]')),
    ).toBe(true);
    expect(drawer.indexOf('class="image-detail__scroll"')).toBeLessThan(
      drawer.indexOf('class="image-detail__controls"'),
    );
  });

  it("offers previous and next browsing with a position readout", () => {
    const html = drawerHtml({
      onPrevious: () => {},
      onNext: null,
      position: 7,
      total: 42,
    });

    expect(html).toContain('class="image-detail__count"');
    expect(html).toContain("42");
    const nextIndex = html.indexOf('aria-label="Next image"');
    expect(html.slice(nextIndex - 200, nextIndex)).toContain("disabled");

    const stageStart = html.indexOf('class="image-detail__stage"');
    const drawerStart = html.indexOf('class="image-detail__drawer"');
    const stage = html.slice(stageStart, drawerStart);
    expect(stage).not.toContain('aria-label="Previous image"');
    expect(stage).not.toContain('aria-label="Next image"');
    expect(stage).not.toContain("image-detail__step");
    const drawer = html.slice(drawerStart);
    expect(drawer).toContain('class="image-detail__navigation"');
    expect(drawer).toContain('aria-label="Previous image"');
    expect(drawer).toContain('aria-label="Next image"');
    const controls = drawer.slice(
      drawer.indexOf('class="image-detail__controls"'),
    );
    expect(controls).toContain('aria-label="Previous image"');
    expect(controls).toContain('aria-label="Next image"');
    const host = document.createElement("div");
    host.innerHTML = html;
    const footer = host.querySelector(".image-detail__controls");
    const navigation = footer?.querySelector(".image-detail__navigation");
    expect(
      footer?.querySelector('[aria-label="Close image detail"]'),
    ).toBeNull();
    expect(navigation?.children).toHaveLength(3);
    expect(navigation?.firstElementChild?.getAttribute("aria-label")).toBe(
      "Previous image",
    );
    expect(navigation?.lastElementChild?.getAttribute("aria-label")).toBe(
      "Next image",
    );
    expect(footer?.lastElementChild).toBe(
      navigation,
    );
  });
});
