import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { describe, expect, it } from "vitest";

function loadStylesheet(entryPath: string): string {
  const raw = readFileSync(entryPath, "utf8");
  const baseDir = dirname(entryPath);
  return raw.replace(
    /^@import\s+["']([^"']+)["'](?:\s+layer\([^)]+\))?;\s*$/gm,
    (_match, relPath: string) =>
      relPath.startsWith(".") ? loadStylesheet(resolve(baseDir, relPath)) : "",
  );
}

const styles = loadStylesheet(resolve("frontend/src/styles.css"));
const foundationMarker =
  "/* -------------------------------------------------------------- foundation */";

describe("shared theme styles", () => {
  it("shares Studio control density without shrinking touch targets or restyling sliders", () => {
    const composer = styles.match(/\.composer\s*\{([^}]+)\}/)?.[1];
    expect(composer).toContain("--compact-control-height: 28px");
    expect(composer).toContain("--compact-control-font-size: var(--step-0)");
    expect(styles).toMatch(
      /\.select__menu\[data-compact\] \.select__option\s*\{[^}]*min-height:\s*var\(--menu-control-height, 34px\)/s,
    );
    expect(styles).toMatch(
      /@media \(pointer: coarse\)\s*\{\s*\.composer\s*\{[^}]*--compact-control-height:\s*44px/s,
    );
    expect(styles).toMatch(
      /\.composer__rail \.field input\.slider\s*\{[^}]*min-height:\s*0;[^}]*height:\s*26px;[^}]*padding:\s*0/s,
    );
    expect(styles).not.toContain('.finishing-strength input[type="range"]');
  });

  it("uses the workbench layout without overriding the shared visual tokens", () => {
    expect(styles).toMatch(
      /\.composer\[data-workbench="true"\]\s*\{[^}]*grid-template-areas:\s*"topbar inspector"\s*"canvas inspector"\s*"feed inspector"/s,
    );
    expect(styles).toMatch(
      /\.composer\[data-workbench="true"\]\[data-feed-empty="true"\],\s*\.composer\[data-workbench="true"\]\[data-feed-open="false"\]\s*\{[^}]*grid-template-areas:\s*"topbar inspector"\s*"canvas inspector"/s,
    );
    expect(styles).toMatch(
      /\.composer\[data-workbench="true"\]\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)\s*clamp\(328px,\s*24\.5vw,\s*368px\)/s,
    );
    expect(styles).toMatch(
      /\.inspector-tab\s*\{[^}]*height:\s*38px/s,
    );
    expect(styles).toMatch(
      /\.inspector-tab__count\s*\{[^}]*position:\s*absolute;[^}]*top:\s*2px;[^}]*right:\s*2px/s,
    );
    expect(styles).toContain("--rail-w: 52px");
    expect(styles).not.toContain('"program"');
    expect(styles).not.toContain("--studio-light-paper:");
    expect(styles).not.toContain("--studio-dark-paper:");
    expect(styles).toContain("--paper: #f6f5f1");
  });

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
      /\.image-detail__drawer\s*\{[^}]*transition:[^}]*transform\s+var\(--dur-med\)/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer\s*>\s*section\s*\{[^}]*animation:\s*browser-media-in/s,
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

  it("keeps checks in the viewer panel while prompts overlay the image", () => {
    expect(styles).toMatch(
      /\.comparison-image-viewer__controls\s*\{[^}]*display:\s*grid/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__info\s*\{[^}]*display:\s*grid;[^}]*grid-template-rows:\s*minmax\(0,\s*1fr\) auto/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__prompt-overlay\s*\{[^}]*z-index:\s*3;[^}]*overflow:\s*auto;[^}]*backdrop-filter:\s*blur\(10px\)/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__prompt-toggle\s*\{[^}]*z-index:\s*4;[^}]*align-self:\s*start;[^}]*justify-self:\s*end/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__content\s*\{[^}]*overflow-y:\s*auto/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__content\s*\{[^}]*align-items:\s*center;[^}]*justify-content:\s*center;[^}]*text-align:\s*center/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__meta\s*\{[^}]*justify-content:\s*center/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__prompt\s*\{[^}]*text-align:\s*left/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__layout\[data-info-position="bottom"\][\s\S]*?\.comparison-image-viewer__controls\s*\{[^}]*grid-row:\s*2/s,
    );
    expect(styles).toMatch(
      /@media\s*\(min-width:\s*761px\)[\s\S]*?\.comparison-image-viewer__layout\[data-info-position="bottom"\][\s\S]*?\.comparison-image-viewer__controls\s*\{[^}]*grid-column:\s*2/s,
    );
    expect(styles).toMatch(
      /@media\s*\(min-width:\s*761px\)[\s\S]*?\.comparison-image-viewer__layout\[data-info-position="bottom"\][\s\S]*?\.comparison-image-viewer__content\s*\{[^}]*grid-column:\s*1/s,
    );
  });

  it("toggles a seamless inline review from the compact toolbar", () => {
    const gridScrollRule = styles.match(
      /\.comparison-grid-scroll\s*\{([^}]+)\}/,
    )?.[1];
    const resultsBodyRule = styles.match(
      /\.comparison__results-body\s*\{([^}]+)\}/,
    )?.[1];
    const resultContentRule = styles.match(
      /\.comparison-result-content\s*\{([^}]+)\}/,
    )?.[1];
    const reviewRule = styles.match(
      /\.comparison-review\s*\{([^}]+)\}/,
    )?.[1];
    const reviewBodyRule = styles.match(
      /\.comparison-review__body\s*\{([^}]+)\}/,
    )?.[1];
    const reviewCasesRule = styles.match(
      /\.comparison-review__cases\s*\{([^}]+)\}/,
    )?.[1];
    const reviewCaseRule = styles.match(
      /\.comparison-review__case\s*\{([^}]+)\}/,
    )?.[1];
    const reviewTextareaRule = [
      ...styles.matchAll(/\.comparison-review textarea\s*\{([^}]+)\}/g),
    ].map((match) => match[1]).find(
      (rule) => rule?.includes("resize: none"),
    );
    const reviewVariantsRule = styles.match(
      /\.comparison-review__variants\s*\{([^}]+)\}/,
    )?.[1];
    const reviewOverallRule = styles.match(
      /\.comparison-review__overall\s*\{([^}]+)\}/,
    )?.[1];
    const reviewDefectRule = styles.match(
      /\.comparison-review__defects label\s*\{([^}]+)\}/,
    )?.[1];

    expect(gridScrollRule).toContain("min-height: 0");
    expect(resultsBodyRule).toContain("background: transparent");
    expect(resultContentRule).not.toContain("min-height");
    expect(resultContentRule).not.toContain("background");
    expect(styles).not.toMatch(/\.comparison-review-switch\s*\{/);
    expect(reviewRule).toContain("margin: 0");
    expect(reviewRule).toContain("padding: 0");
    expect(reviewRule).toContain("border-radius: 0");
    expect(reviewBodyRule).toContain("gap: 0");
    expect(reviewCasesRule).toContain("gap: 0");
    expect(reviewCaseRule).toContain("border-radius: 0");
    expect(reviewTextareaRule).toContain("height: 44px");
    expect(reviewTextareaRule).toContain("max-height: 44px");
    expect(reviewTextareaRule).toContain("resize: none");
    expect(reviewVariantsRule).toContain("grid-template-columns: repeat(");
    expect(reviewOverallRule).toContain(
      "grid-template-columns: minmax(220px, 0.7fr) minmax(260px, 1fr) auto",
    );
    expect(reviewDefectRule).toContain("background: transparent");
    expect(reviewDefectRule).toContain("border: 0");
    expect(styles).toMatch(
      /\.comparison-review__defects label:has\(input:checked\)\s*\{[^}]*background:\s*var\(--accent-soft\)/,
    );
    expect(styles).toMatch(
      /\.comparison-review__defects label\[data-hard-failure\]:has\(input:checked\)\s*\{[^}]*background:\s*var\(--hot-soft\)/,
    );
    expect(styles).toMatch(
      /@container comparison-review \(max-width:\s*680px\)[\s\S]*?\.comparison-review__overall,[\s\S]*?grid-template-columns:\s*minmax\(0,\s*1fr\)/,
    );
  });

  it("uses one compact header and field typography system in comparison", () => {
    const comparisonRule = styles.match(
      /\.comparison\s*\{([^}]+)\}/,
    )?.[1];
    const toolbarRule = styles.match(
      /\.comparison__toolbar\s*\{([^}]+)\}/,
    )?.[1];
    const sidebarHeadRule = styles.match(
      /\.comparison-sidebar__head\s*\{([^}]+)\}/,
    )?.[1];
    const sidebarTabsRule = styles.match(
      /\.segmented--tabs\s*\{([^}]+)\}/,
    )?.[1];

    expect(comparisonRule).toContain("--comparison-header-height: 49px");
    expect(comparisonRule).toContain("background: var(--workspace-canvas)");
    expect(toolbarRule).toContain("height: var(--comparison-header-height)");
    expect(sidebarHeadRule).toContain(
      "height: var(--comparison-header-height)",
    );
    expect(toolbarRule).toContain("background: var(--panel-surface)");
    expect(sidebarHeadRule).toContain("background: var(--panel-surface)");
    expect(sidebarTabsRule).toContain("background: var(--panel-surface)");
    expect(styles).toMatch(
      /\.comparison-config-card > \.field > label,[\s\S]*?\.comparison-config-card \.comparison-field-label\s*\{[^}]*font-size:\s*var\(--step-0\)/,
    );
  });

  it("keeps the global topbar compact without a full-width bottom line", () => {
    const rootRule = styles.match(/:root\s*\{([^}]+)\}/)?.[1];
    const topbarRule = styles.match(/\n\.topbar\s*\{([^}]+)\}/)?.[1];
    const topbarInnerRule = styles.match(
      /\.topbar__inner\s*\{([^}]+)\}/,
    )?.[1];
    const queueRule = styles.match(/\.status__queue\s*\{([^}]+)\}/)?.[1];

    expect(rootRule).toContain("--topbar-h: 52px");
    expect(topbarRule).not.toContain("border-bottom");
    expect(topbarInnerRule).toContain("min-height: var(--topbar-h)");
    expect(queueRule).toContain("height: 30px");
    expect(styles).not.toContain(".status__thread");
  });

  it("uses one canvas background across every page", () => {
    const rootRule = styles.match(/:root\s*\{([^}]+)\}/)?.[1];
    const bodyRule = styles.match(/body\s*\{([^}]+)\}/)?.[1];
    const shellRule = styles.match(/\.app-shell\s*\{([^}]+)\}/)?.[1];
    const mainRule = styles.match(/\.main-content\s*\{([^}]+)\}/)?.[1];
    const comparisonRule = styles.match(
      /\.comparison\s*\{([^}]+)\}/,
    )?.[1];
    const gridCanvasRule = styles.match(
      /\.comparison-grid-scroll\s*\{([^}]+)\}/,
    )?.[1];

    expect(rootRule).toContain("--workspace-canvas: var(--paper-sunk)");
    expect(bodyRule).toContain("background-color: var(--workspace-canvas)");
    expect(shellRule).toContain("background: var(--workspace-canvas)");
    expect(mainRule).toContain("background: var(--workspace-canvas)");
    expect(comparisonRule).toContain("background: var(--workspace-canvas)");
    expect(gridCanvasRule).toContain("background: var(--workspace-canvas)");
  });

  it("uses the shared semantic surface hierarchy", () => {
    const rootRule = styles.match(/:root\s*\{([^}]+)\}/)?.[1];
    const topbarRule = styles.match(/\n\.topbar\s*\{([^}]+)\}/)?.[1];
    const settingsRule = styles.match(
      /\.settings-phase-card\s*\{([^}]+)\}/,
    )?.[1];
    const fieldRule = styles.match(
      /\.field input,[\s\S]*?\.prompt-input textarea\s*\{([^}]+)\}/,
    )?.[1];
    const mediaRule = styles.match(
      /\.comparison-grid__media\s*\{([^}]+)\}/,
    )?.[1];

    expect(rootRule).toContain("--chrome-surface: var(--paper)");
    expect(rootRule).toContain("--panel-surface: var(--surface)");
    expect(rootRule).toContain("--control-surface: var(--surface-2)");
    expect(rootRule).toContain("--media-canvas: var(--mat)");
    expect(topbarRule).toContain("background: var(--chrome-surface)");
    expect(settingsRule).toContain("background: var(--panel-surface)");
    expect(fieldRule).toContain("background: var(--control-surface)");
    expect(mediaRule).toContain("background: var(--media-canvas)");
  });

  it("embeds notifications flat inside the fixed left topbar slot with modal float fallback", () => {
    expect(styles).toMatch(
      /\.notification-stack\s*\{[^}]*position:\s*relative;[^}]*max-width:\s*min\(560px,\s*100%\)/s,
    );
    expect(styles).toMatch(
      /\.notification-stack--floating\s*\{[^}]*position:\s*fixed;[^}]*z-index:\s*var\(--z-toast\)/s,
    );
    expect(styles).toMatch(
      /\.topbar__notices\s*\{[^}]*flex:\s*1 1 0;[^}]*justify-content:\s*flex-start/s,
    );
    const stack = styles.match(/\.notification-stack\s*\{([^}]+)\}/)?.[1];
    expect(stack).not.toMatch(/\bbottom:/);
    expect(stack).not.toMatch(/\bright:/);
    expect(styles).not.toMatch(/\.app-shell--studio \.notification-stack/);
    const inlineCard = styles.match(/\n\.notification\s*\{([^}]+)\}/)?.[1];
    expect(inlineCard).toContain("background: transparent");
    expect(inlineCard).toContain("border: 0");
    expect(inlineCard).toContain("box-shadow: none");
    expect(inlineCard).toContain("animation: notification-in");
    expect(styles).toMatch(
      /\.notification-stack--floating \.notification\s*\{[^}]*background:\s*var\(--surface\);[^}]*box-shadow:\s*var\(--shadow-pop\)/s,
    );
    expect(styles).toMatch(/\.notification--warning\s*\{/);
    expect(styles).toMatch(/\.notification-stack__tray\s*\{/);
    expect(styles).toMatch(
      /\.notification__message\s*\{[^}]*overflow:\s*hidden;[^}]*text-overflow:\s*ellipsis;[^}]*white-space:\s*nowrap/s,
    );
    expect(styles).toMatch(
      /\.notification--tray \.notification__message\s*\{[^}]*white-space:\s*normal/s,
    );
    expect(styles).toMatch(/@keyframes notification-in\s*\{/);
    expect(styles).toMatch(/@keyframes notification-out\s*\{/);
    expect(styles).not.toContain(".toast-region");
  });

  it("lays out the gallery picker dialog with a recessed scroll stage and pinned chrome", () => {
    const picker = readFileSync(
      resolve("frontend/src/features/workflows/components/GalleryPickerModal.tsx"),
      "utf8",
    );
    expect(picker).toContain('contentClassName="flex flex-col overflow-hidden"');
    expect(picker).toMatch(/overflow-y-auto[^"]*bg-canvas/);
    expect(picker).toMatch(/<footer[^>]*border-t border-line bg-surface/);
  });

  it("uses one width for every desktop right-side panel and anchors the queue popover", () => {
    expect(styles).toMatch(
      /:root\s*\{[^}]*--side-panel-width:\s*clamp\(340px,\s*25vw,\s*400px\)/s,
    );
    expect(styles).toMatch(
      /\.header-popover-layer\s*\{[^}]*pointer-events:\s*none/s,
    );
    expect(styles).toMatch(
      /\.header-popover\s*\{[^}]*width:\s*min\(416px,\s*calc\(100vw - 24px\)\)[^}]*box-shadow:\s*var\(--shadow-pop\)/s,
    );
    expect(styles).toMatch(
      /\.composer\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)\s+var\(--side-panel-width\)/s,
    );
    expect(styles).toMatch(
      /\.image-detail__drawer\s*\{[^}]*width:\s*min\(var\(--side-panel-width\),\s*calc\(100vw - 24px\)\)/s,
    );
    expect(styles).toMatch(
      /\.comparison__workspace\[data-sidebar-open\]\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)\s+var\(--side-panel-width\)/s,
    );
    expect(styles).toMatch(
      /\.comparison-sidebar\s*\{[^}]*grid-column:\s*2;[^}]*border-left:\s*1px solid var\(--line\)/s,
    );
    expect(styles).toMatch(
      /\.comparison-image-viewer__layout\s*\{[^}]*grid-template-columns:[^}]*var\(--side-panel-width\)/s,
    );
  });

  it("contains queue content without horizontal scrolling", () => {
    expect(styles).toMatch(
      /\.header-popover__body\s*\{[^}]*min-width:\s*0;[^}]*overflow-x:\s*hidden;[^}]*overflow-y:\s*auto/s,
    );
    expect(styles).toMatch(
      /@media \(max-width: 760px\)\s*\{[^}]*\.header-popover__scrim\s*\{[^}]*display:\s*block/s,
    );
    expect(styles).toMatch(
      /\.queue-panel\s*\{[^}]*width:\s*100%;[^}]*min-width:\s*0/s,
    );
    expect(styles).toMatch(
      /\.job-row\s*\{[^}]*width:\s*100%;[^}]*min-width:\s*0;[^}]*max-width:\s*100%/s,
    );
    expect(styles.match(/\.job-row\s*\{([^}]+)\}/)?.[1]).not.toContain(
      "border-left:",
    );
    expect(styles.match(/\.lane\s*\{([^}]+)\}/)?.[1]).not.toContain(
      "border-left:",
    );
    expect(styles).toMatch(
      /\.job-row::before\s*\{[^}]*position:\s*absolute;[^}]*width:\s*3px;[^}]*background:\s*var\(--row\)/s,
    );
    expect(styles).toMatch(
      /\.lane::before\s*\{[^}]*position:\s*absolute;[^}]*width:\s*3px;[^}]*background:\s*var\(--lane-accent\)/s,
    );
    expect(styles).toMatch(
      /\.job-row__summary\s*\{[^}]*grid-template-columns:\s*auto minmax\(0,\s*1fr\) auto/s,
    );
    expect(styles).toMatch(
      /\.job-row__facts-line\s*\{[^}]*overflow:\s*hidden;[^}]*text-overflow:\s*ellipsis;[^}]*white-space:\s*nowrap/s,
    );
    expect(styles).toMatch(
      /\.tooltip\s*\{[^}]*max-width:\s*min\(34ch,\s*calc\(100vw - 16px\)\);[^}]*max-height:\s*calc\(100vh - 16px\);[^}]*overflow:\s*hidden/s,
    );
  });

  it("keeps comparison history rows readable inside a scrolling list", () => {
    expect(styles).toMatch(
      /\.comparison-history__list\s*\{[^}]*display:\s*grid;[^}]*grid-auto-rows:\s*max-content;[^}]*min-height:\s*0;[^}]*overflow-y:\s*auto;[^}]*scrollbar-gutter:\s*stable/s,
    );
  });

  it("keeps selected Compare LoRA names compact", () => {
    expect(styles).toMatch(
      /\.comparison-stack__member strong\s*\{[^}]*font-size:\s*var\(--step-0\);[^}]*font-weight:\s*600;[^}]*line-height:\s*1\.25/s,
    );
  });

  it("renders Gallery detail drawer as a floating glass overlay with scrollable sections", () => {
    expect(styles).toMatch(
      /html\.modal-open,\s*body\.modal-open\s*\{[^}]*overflow:\s*hidden/s,
    );
    expect(styles).toMatch(
      /\.lightbox\s*\{[^}]*width:\s*100%;[^}]*height:\s*100%;[^}]*overflow:\s*hidden/s,
    );
    expect(styles).toMatch(
      /\.image-detail\s*\{[^}]*display:\s*block;[^}]*width:\s*100%;[^}]*height:\s*100%/s,
    );
    expect(styles).toMatch(
      /\.image-detail__drawer\s*\{[^}]*position:\s*absolute;[^}]*backdrop-filter:\s*blur\(/s,
    );
    expect(styles).toMatch(
      /\[hidden\]:where\(:not\(\[hidden="until-found"\]\)\)\s*\{[^}]*display:\s*none\s*!important/s,
    );
    expect(styles).toMatch(
      /\.image-detail__scroll\s*\{[^}]*display:\s*flex;[^}]*overflow-y:\s*auto;[^}]*overscroll-behavior:\s*contain/s,
    );
    expect(styles).toMatch(
      /\.image-detail__section\.is-open\s*\{[^}]*display:\s*grid;[^}]*grid-template-rows:\s*auto auto/s,
    );
    const sectionContentRule = styles.match(
      /\.image-detail__section-content\s*\{([^}]+)\}/,
    )?.[1];
    expect(sectionContentRule).toBeTruthy();
    expect(sectionContentRule).not.toContain("overflow: auto");
    expect(sectionContentRule).not.toContain("overscroll-behavior: contain");
    expect(styles).toMatch(
      /\.image-information__content\s*\{[^}]*display:\s*grid;[^}]*grid-auto-rows:\s*max-content;[^}]*align-content:\s*start/s,
    );
    expect(styles).toMatch(
      /\.image-information__facts\s*\{[^}]*display:\s*grid;[^}]*grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/s,
    );
    expect(styles).toMatch(
      /\.prompt-panel__bar\s*\{[^}]*display:\s*grid;[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\) auto/s,
    );
    expect(styles).not.toContain(".image-detail__stage-info");
    expect(styles).toMatch(
      /@media \(max-width: 760px\),[\s\S]*\.image-detail__drawer\s*\{[^}]*position:\s*absolute;[^}]*inset:\s*auto 0 0 0;[^}]*width:\s*100%/s,
    );
  });

  it("uses one inset focus ring on bordered controls", () => {
    expect(styles).toMatch(
      /button:focus-visible,\s*input:focus-visible,\s*select:focus-visible,\s*textarea:focus-visible\s*\{[^}]*outline-offset:\s*-2px/s,
    );
    expect(styles).toMatch(
      /\.field input:focus,[\s\S]*?\.prompt-input textarea:focus\s*\{[^}]*outline:\s*2px solid var\(--accent\)[^}]*outline-offset:\s*-2px[^}]*box-shadow:\s*none/s,
    );
    expect(styles).toMatch(
      /\.select__trigger:focus-visible\s*\{[^}]*outline:\s*2px solid var\(--accent\)[^}]*outline-offset:\s*-2px[^}]*box-shadow:\s*none/s,
    );
    expect(styles).toMatch(
      /\.composer \.field textarea:focus-visible,[\s\S]*?\.composer \.image-description__result textarea:focus-visible\s*\{[^}]*outline:\s*2px solid var\(--accent\)[^}]*outline-offset:\s*-2px/s,
    );
  });

  it("keeps composite Studio labels aligned with ordinary field labels", () => {
    expect(styles).toMatch(
      /\.field__label-row label,\s*\.field__group-label\s*\{[^}]*font-size:\s*var\(--step-2\)/s,
    );
    expect(styles).toMatch(
      /\.composer__rail \.field__label-row label,\s*\.composer__rail \.field__group-label\s*\{[^}]*font-size:\s*var\(--compact-control-font-size\);[^}]*font-weight:\s*var\(--weight-medium\)/s,
    );
  });

  it("enforces unified 3-weight typography hierarchy and CJK 600 webfont in Generation Settings", () => {
    expect(styles).toContain("--weight-regular: 400");
    expect(styles).toContain("--weight-medium: 500");
    expect(styles).toContain("--weight-semibold: 600");
    expect(styles).toContain("noto-sans-sc-ui-600.woff2");
    expect(styles).toMatch(
      /\.settings-section__title\s*\{[^}]*font-size:\s*var\(--step-1\);[^}]*font-weight:\s*var\(--weight-semibold\)/s,
    );
    expect(styles).toMatch(
      /\.settings-phase-card__title\s*\{[^}]*font-size:\s*var\(--step-1\);[^}]*font-weight:\s*var\(--weight-semibold\)/s,
    );
  });
});

describe("class names", () => {
  it("styles every modifier class a component names", () => {
    const defined = new Set(styles.match(/\.[a-zA-Z][\w-]*/g)?.map((name) => name.slice(1)));
    // A hook for tests and descendant selectors, styled through its block.
    const hooks = new Set(["image-information__facts--generation"]);
    const sources = (readdirSync(resolve("frontend/src"), { recursive: true }) as string[])
      .filter((file) => file.endsWith(".tsx"))
      .map((file) => readFileSync(join(resolve("frontend/src"), file), "utf8"));
    const modifiers = new Set(
      sources.flatMap((source) =>
        [...source.matchAll(/className=(?:"([^"]+)"|\{`([^`]+)`\})/g)]
          .flatMap((match) => (match[1] ?? match[2].replace(/\$\{[^}]*\}/g, " ")).split(/\s+/))
          // ``block--`` is a prefix a template completes with a runtime value.
          .filter((name) => /^[a-z][\w-]*--[\w-]+$/.test(name)),
      ),
    );
    const unstyled = [...modifiers].filter((name) => !defined.has(name) && !hooks.has(name));
    expect(unstyled).toEqual([]);
  });
});
