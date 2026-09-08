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

  it("animates overlay content without fading stable full-screen roots", () => {
    expect(styles).toMatch(
      /\.modal\s*\{[^}]*animation:\s*dialog-in\s+0\.22s/s,
    );
    expect(styles).toMatch(
      /\.image-detail__stage\s*\{[^}]*animation:\s*browser-media-in/s,
    );
    expect(styles).toMatch(
      /\.image-detail__drawer\s*\{[^}]*animation:\s*browser-panel-in/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer\s*>\s*section\s*\{[^}]*animation:\s*browser-media-in/s,
    );
    expect(styles).toMatch(
      /\.labelling-preview\s*\{[^}]*animation:\s*dialog-in/s,
    );
    expect(
      styles.match(/\.lightbox\s*\{([^}]+)\}/)?.[1],
    ).not.toContain("animation:");
    expect(
      styles.match(/\.comparison-image-viewer\s*\{([^}]+)\}/)?.[1],
    ).not.toContain("animation:");
    expect(styles).not.toMatch(
      /@keyframes browser-(?:media|panel)-(?:in|up)\s*\{\s*from\s*\{[^}]*opacity/s,
    );
    expect(styles).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)[\s\S]*animation-duration:\s*0\.001ms\s*!important/,
    );
  });

  it("centers every comparison viewer information component", () => {
    expect(styles).toMatch(
      /\.comparison-image-viewer__content\s*\{[^}]*justify-items:\s*center/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__content header\s*\{[^}]*justify-items:\s*center/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__mode-switch\s*\{[^}]*justify-self:\s*center/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__meta\s*\{[^}]*justify-content:\s*center/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__prompt\s*\{[^}]*text-align:\s*center/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__content footer\s*\{[^}]*justify-content:\s*center/s,
    );
    expect(styles).not.toMatch(
      /@container comparison-viewer-info \(max-height: 190px\) and \(min-width: 720px\)/,
    );
  });

  it("keeps notifications in flow below the header without covering content", () => {
    expect(styles).toMatch(
      /\.notification-stack\s*\{[^}]*justify-items:\s*end;[^}]*width:\s*100%;[^}]*max-width:\s*calc\(var\(--page-wide\)[^;]+;[^}]*margin:\s*0 auto/s,
    );
    expect(styles).toMatch(
      /\.notification\s*\{[^}]*width:\s*min\(370px,\s*100%\)/s,
    );
    expect(
      styles.match(/\.notification-stack\s*\{([^}]+)\}/)?.[1],
    ).not.toMatch(/\bposition:\s*(?:fixed|absolute)/);
    expect(styles).toMatch(
      /@keyframes notification-in\s*\{\s*from\s*\{[^}]*translateY\(-10px\)/s,
    );
    expect(styles).not.toContain(".toast-region");
  });
});
