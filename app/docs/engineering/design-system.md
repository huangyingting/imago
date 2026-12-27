# Imago Studio Design System

This specification defines the visual language, CSS layer architecture, typography scale, component selection rules, motion system, and automated guardrails for the Studio UI (`app/frontend/`).

Every new view, modal, panel, or feature stylesheet MUST follow these rules. Automated assertions in `frontend/tests/contracts/architecture.test.ts` and `frontend/tests/contracts/theme-styles.test.ts` enforce them in CI.

---

## 1. CSS Layer Architecture

All styles enter through `src/styles.css` in a strict 8-layer cascade combining Tailwind CSS v4 (locked exclusively to Imago's semantic tokens) with shared Studio primitives:

```css
@layer reset, theme, tokens, base, primitives, layout, features, utilities;
```

| Layer | Directory / Entry | Responsibility |
|---|---|---|
| `reset` | `styles/base/reset.css` | Box model, document defaults, form font inheritance, scrollbar utilities (`.scroll-thin`, `.scroll-none`). |
| `theme` | `tailwindcss/theme.css` | Tailwind CSS v4 theme base; immediately cleared and remapped by `styles/tokens/tailwind.css` (`--color-*: initial`, `--text-*: initial`, `--radius-*: initial`, `--shadow-*: initial`, `--font-*: initial`, `--breakpoint-*: initial`). |
| `tokens` | `styles/tokens/fonts.css`, `theme.css` | Single source of truth for colors, surfaces, typography, spacing/geometry, radii, shadows, z-index, and motion tokens (light & dark themes). |
| `base` | `styles/base/typography.css`, `focus.css`, `motion.css` | Headings, links, `.eyebrow`, `.u-eyebrow`, `.u-truncate`, `.u-mono-meta`, shared focus rings, `@keyframes`, and global `prefers-reduced-motion` policy. |
| `primitives` | `styles/primitives/*.css` | Reusable UI building blocks shared by every view: `button`, `badge`, `form`, `select`, `segmented`, `slider`, `search-input`, `overlay`, `feedback`, `surface`, `media`. |
| `layout` | `styles/layout/shell.css` | Application chrome: workspace shell, top bar, left rail, mobile bottom nav, page headers. |
| `features` | `styles/features/*.css` | Strictly domain-unique rules that cannot be expressed via Studio primitives or Tailwind token utilities (`studio`, `queue`, `gallery`, `lightbox`, `compare`). Views like Previews, Workflows, and Edit/Redraw compose directly from Studio primitives + Tailwind utilities with zero dedicated feature CSS files. |
| `utilities` | `tailwindcss/utilities.css` | Token-locked Tailwind v4 utilities (`bg-surface`, `text-muted`, `rounded-sm`, `max-desktop:`, `max-tablet:`, `max-mobile:`, etc.) sitting above `features` so utility overrides win cleanly without `!important`. |

**Studio-as-template rule:**
- Treat the Image Generation (Studio) page and `styles/primitives/` + `src/components/ui/` as the single canonical UI template. Every other page reuses those exact elements and primitives rather than inventing parallel styles unless an interaction is genuinely unique to that view.

**Hard rules:**
- No raw color literals (`#...`, `rgb(...)`, `hsl(...)`) outside `styles/tokens/` (only `transparent`, `currentColor`, `inherit`, `none`, `initial`, `unset` are permitted).
- Every `var(--name)` without a fallback must be declared in CSS, and no custom property may self-reference (`--x: var(--x)`).
- Every `font-size` declaration must use a typography token (`var(--step-*)`, `var(--text-*)`, or `var(--font-size-*)`).
- Every `z-index > 8` must use a `--z-*` token (`--z-sticky: 10`, `--z-dropdown: 30`, `--z-chrome: 50`, `--z-rail: 60`, `--z-drawer: 65`, `--z-popover: 80`, `--z-modal: 120`, `--z-modal-top: 140`, `--z-toast: 160`, `--z-menu: 180`, `--z-tooltip: 200`). Local stacking inside `isolation: isolate` containers stays in `0..8`.
- In Tailwind CSS v4 arbitrary utilities, always annotate non-color CSS variables with their CSS data type — e.g. `bg-[image:var(--accent-grad)]` and `text-[length:var(--step-2)]`. Untyped `bg-[var(...)]` and `text-[var(...)]` compile to `background-color` / `color` and silently break gradients and font sizes.

---

## 2. Typography Scale & Usage

Font families:
- `--font-sans`: Inter Variable + subsetted Imago CJK + system sans fallback. Default for all UI copy.
- `--font-mono`: Space Mono + Imago CJK + system monospace. Use for seeds, dimensions, timestamps, step counts, API tokens, shortcuts, and uppercase eyebrows. Always pair numeric readouts with `font-variant-numeric: tabular-nums`.

Font weights:
- `--weight-regular` (`400`): body copy, descriptions, prompt inputs.
- `--weight-medium` (`500`): labels, controls, badges, tabs, secondary actions.
- `--weight-semibold` (`600`): headings, primary buttons, active states, emphasis.

| Token | Alias | Size | Exact UI Role |
|---|---|---|---|
| `--text-3xs` | — | `0.625rem` (`10px`) | Ultra-compact counters, micro corner overlays, dense timeline ticks. Avoid for readable prose. |
| `--text-2xs` | `--step-0` | `0.6875rem` (`11px`) | Monospace eyebrows, `<Badge>`, status pills, keyboard hints, timestamps, compact `<Notice compact>`, HUD readouts, metadata tags. |
| `--text-xs` | `--step-1` | `0.75rem` (`12px`) | Helper text, descriptions, `.modal__description`, tooltips, compact buttons (`.button--small`), form hints, secondary captions. |
| `--text-sm` | `--step-2` | `0.8125rem` (`13px`) | **Default Studio UI body size.** Field labels, modal/popover body text (`.modal__body`, `.header-popover__body`), list rows, `<Notice>`, search inputs, sidebar items. |
| `--text-base` | `--step-3` | `0.875rem` (`14px`) | Standard buttons (`.button`), form inputs & prompt textareas, card titles, modal/popover titles (`.modal__header h2`), empty-state copy. |
| `--text-lg` | `--step-4` | `1rem` (`16px`) | Primary CTA buttons, section sub-headings (`h3`), mobile touch form inputs (prevents iOS auto-zoom). |
| `--text-xl` | `--step-6` | `1.25rem` (`20px`) | Top-level view headings (`h1`, `h2`) and dialog hero titles. |

**Rule of thumb:** Never rely on `body`'s inherited `1rem` inside a dialog or panel without an explicit scale token; `.modal__body` and `.header-popover__body` default to `var(--step-2)`.

---

## 3. Surfaces & Color Semantics

| Token | Role |
|---|---|
| `--workspace-canvas` | Outer page backdrop behind panels and grids. |
| `--chrome-surface` | Top bar, navigation rail, docked bars. |
| `--panel-surface` | Elevated side panels, drawers, popovers, toolbars. |
| `--surface` / `--surface-2` | Card fills and recessed headers / subtle fills. |
| `--control-surface` / `--control-active` | Inputs, selects, secondary buttons, focused controls. |
| `--media-canvas` & `--media-*` | Dark photographic mat & translucent HUD tokens (`--media-control`, `--media-ink`, `--media-line`). Always dark in both light and dark themes so artwork contrast stays neutral. |

Semantic accents:
- `--accent` / `--accent-soft` / `--accent-line`: primary actions, active selections, info notices, focus rings.
- `--teal` / `--teal-soft`: completed, ready, active/enabled, positive confirmations.
- `--amber` / `--amber-soft`: warnings, queued/pending states, trigger chips, quality advisories.
- `--hot` / `--hot-soft`: errors, failures, destructive actions.

---

## 4. Component Selection Matrix

Always use the shared React primitives in `src/components/ui/` (also re-exported from `src/ui/index.ts`) and their matching classes in `src/styles/primitives/` before writing bespoke feature markup or styles.

### Actions & Buttons (`components/ui/Button.tsx`, `IconButton.tsx`, `InlineConfirmButton.tsx`, `PopoverMenu.tsx`, `primitives/button.css`)
| Situation | Component / Class | Notes |
|---|---|---|
| Single primary CTA per section/dialog | `<Button variant="primary">` | Limit to one primary action per footer or toolbar. Supports `busy`, `icon`, `size="small"\|"compact"\|"generate"`, `active`. |
| Default secondary action | `<Button variant="secondary">` | Standard bordered action (`size="small"` or `size="compact"` inside compact toolbars & modals). |
| Low-emphasis toolbar / row action | `<Button variant="ghost">` | Borderless until hovered. |
| Confirmed destructive action | `<Button variant="danger">` | Use only inside confirmation steps (e.g. Delete, Purge). |
| Initial destructive trigger | `<Button variant="danger-quiet">` | Outlined danger button that opens a confirmation or inline confirm. |
| Inline link-style action | `<Button variant="text">` | Renders `.text-button` for secondary reset/navigation actions inside banners or modal footers. |
| Icon-only control | `<IconButton label="..." variant="default\|quiet\|soft\|danger\|media\|rail" tone="accent-tint\|teal\|error"? badge? badgeTone? danger? size="default\|sm\|xs" round? active? tooltip?>` | Wraps `.icon-button` (or `.media-btn` / `.image-detail__rail-btn` over dark photographic stages) with accessible `aria-label`, optional corner count/dot `badge`, semantic `tone`, and `<Tooltip>` by default (pass `tooltip={false}` when unneeded). Use `variant="soft"` for Studio-matched recessed utility icon buttons across the rail, editors, and toolbars. |
| Two-step inline destructive confirmation | `<InlineConfirmButton label confirmLabel onConfirm confirming? onConfirmingChange? variant? size? danger? icon? disabled? busy?>` | Unified icon trigger that transitions in place to a compact danger `<Button>` for row/toolbar deletes without bespoke per-feature confirm state boilerplate. |
| File upload trigger button | `<FileButton variant="primary\|secondary\|ghost\|icon" size? accept? multiple? disabled? icon? onFiles>` | Unified `<label>` + `.sr-only` `<input type="file">` button that auto-resets after selection so the same file can be re-uploaded. Use `<ImageFileInput>` only when an unstyled hidden input is paired with a custom dropzone. |
| Floating action menu | `<PopoverMenu media?>` + `<MenuItem danger? active? busy? icon?>` + `<MenuDivider>` | Unified role="menu" surface (pass `media` over dark photographic stages) with accessible menu items and dividers. |

### Forms & Inputs (`components/ui/Field.tsx`, `Input.tsx`, `Checkbox.tsx`, `RangeField.tsx`, `HelpTip.tsx`, `Switch.tsx`, `SearchInput.tsx`, `primitives/{form,select,segmented,slider,search-input}.css`)
| Situation | Component / Class | Notes |
|---|---|---|
| Labeled form field with optional hint & error | `<Field id? label? hint? description? error? action? inline? optional?>` | Unified label row, `<HelpTip>` info trigger, `.field__error`, and `fieldControlDescription()` ARIA wiring (also wrapped by Studio's `<StudioField>`). |
| Text / numeric / search / prompt input or textarea | `<Input compact? mono? translucent? invalid?>`, `<Textarea compact? mono? translucent? invalid?>` | Unified `.field-control` primitives with shared focus-ring, surface, and error-state tokens. |
| Checkbox / selectable option card | `<Checkbox checked onChange label? variant="default\|compact\|pill\|defect\|overlay"?>`, `<CheckboxCard checked onChange title description? meta?>` | Unified custom checkboxes replacing raw `<input type="checkbox">` across Compare, Workflows, and Studio pickers. |
| Range slider with readout | `<RangeField value min max step onChange displayValue? inline? bare? help?>` | Unified `.slider` primitive supporting stacked field, compact `inline` toolbar, and `bare` (slider + `<output>`) layouts. |
| Standalone inline help button | `<HelpTip label ariaLabel? placement? iconSize?>` | Unified info-icon trigger (`.field__info`) backed by `<Tooltip>`. |
| Boolean setting toggle | `<Switch checked onChange label id? compact? disabled? invalid? describedBy?>` | Unified accessible labeled checkbox toggle (`.field__switch`, `.field__switch--compact`). |
| Filter / search text box | `<SearchInput value onChange placeholder ariaLabel clearLabel? compact?>` | Unified `.search-input` with search icon, clear button, and focus-return behavior across Gallery, Compare, Workflows, and Pickers. |

### Status, Metadata & Selection (`components/ui/Badge.tsx`, `Chip.tsx`, `KeyValueGrid.tsx`, `ProgressBar.tsx`, `SelectableItem.tsx`, `MediaThumb.tsx`, `SegmentedControl.tsx`, `primitives/badge.css`)
| Situation | Component / Class | Notes |
|---|---|---|
| Read-only status, category, or count | `<Badge tone="neutral\|accent\|teal\|amber\|danger\|overlay" mono? live?>` | Non-interactive pill. Set `live` for pulsing running/active indicator; set `tone="overlay"` over images. |
| Interactive filter, toggle, or tag | `<Chip as="button\|span\|label" variant="default\|surface\|ghost\|amber\|danger" size="default\|sm" active? accent? mono? icon?>` | Unified `.chip` primitive; defaults to `<button type="button">` for interactive filters/tabs and supports `as="span"` / `as="label"` where semantic HTML requires it. |
| Linear completion meter | `<ProgressBar value max? label? tone="accent\|teal\|amber\|danger" size="sm\|md"?>` | Unified accessible `role="progressbar"` fill bar across Workflows, Compare, and Edit progress banners. |
| Selectable sidebar / list / card item | `<SelectableItem active? variant="default\|ghost\|card" onClick?>` | Unified `.surface-item` interactive button with active accent border/fill states. |
| Selectable image thumbnail button | `<MediaThumb src alt active? badge? footer? onClick?>` | Unified `.media-thumb-btn` selectable thumbnail shared by Edit, Redraw, Compare, and Workflows. |
| Metadata key/value summary grid | `<KeyValueGrid items columns="auto\|two" ariaLabel?>` | Unified `<dl>` grid with eyebrow `<dt>` labels, tabular `<dd>` values, optional `mono` and `wide` cells (used by Queue job specs and Lightbox metadata). |
| Mutually exclusive mode switch, toggles, or tablist | `<SegmentedControl mode="radiogroup\|toggle\|tabs" variant="default\|tabs" allowDeselect? bare? optionClassName?>` | Unified single-choice radiogroup, toggle group (`aria-pressed`), or keyboard-navigable tablist (`role="tablist"` with roving Arrow/Home/End). |
| LoRA stack editor | `<LoraStack variant="slider\|number" items emptyText? addControl?>` | Shared add/remove/strength LoRA stack used by both Studio conditioning (`slider`) and Compare candidate overrides (`number`). |
| Option list (> 4 choices or long labels) | `<Select>` | Custom accessible dropdown with keyboard support. |

### Feedback & Validation (`components/ui/Notice.tsx`, `primitives/feedback.css`, `useNotifications`)
| Situation | Component / Class | Notes |
|---|---|---|
| Single form field validation error | `.field__error` | Placed directly under the offending input inside `<Field>` / `.field`. |
| Persistent inline error, warning, or advisory | `<Notice tone="neutral\|info\|warning\|danger" compact? icon? action? bodyClassName?>` | Left-accented banner. Use `compact` inside tight cards, rows, or composer docks; use `bodyClassName` for custom body layouts instead of deep selector overrides. |
| Transient action confirmation / background failure | `onNotify({ tone, title, description })` | Floating auto-dismissing toast pill; never use for errors the user must act on inside a form. |

### Empty States, Disclosures & Dropzones (`components/ui/EmptyState.tsx`, `Disclosure.tsx`, `Dropzone.tsx`)
| Situation | Component / Class | Notes |
|---|---|---|
| Empty view, list, or picker | `<EmptyState icon? title? description? action? tone="default\|error" compact? inline? panel?>` | Default for full-page empty views; `compact` for modal/tab panels; `inline` for tight sidebars/popovers; `tone="error"` for failed loads. |
| Collapsible section / drawer panel | `<Disclosure as="div\|section\|details" title open? defaultOpen? onToggle? icon? meta? action? headerClassName?>` | Accessible `aria-expanded` / `aria-controls` toggle (or native `<details className="surface-disclosure">`) with shared `.surface-disclosure__chevron` rotation across Studio settings, Workflows, Edit, Compare, and Lightbox. |
| Drag-and-drop / click file upload area | `<Dropzone as="label\|div\|button" compact? dragging?>` | Unified dashed drop target with hover and drag-active spring states. |

### Containers, Overlays & Media Stages (`components/ui/Modal.tsx`, `Drawer.tsx`, `ConfirmDialog.tsx`, `ZoomHud.tsx`, `primitives/overlay.css`, `surface.css`, `media.css`)
| Situation | Component / Class | Notes |
|---|---|---|
| Destructive or irreversible confirmation modal | `<ConfirmDialog title onClose onConfirm cancelLabel confirmLabel confirmVariant? confirmIcon? busy? error?>` | Wraps `<Modal size="sm">` with initial focus on the safe cancel button, `<Button>` footer, and inline error display. |
| Blocking form, detail, or workbench dialog | `<Modal size="sm\|md\|lg\|xl\|workbench" elevated? header? headerClassName? contentClassName?>` | Wrap contents in `.modal__body` and actions in `.modal__footer` (`--divided`, `--split`, `--stack`). Sizes: `sm` 460px, `md` 520px, `lg` 760px, `xl` 860px, `workbench` full-viewport workbench modal (`elevated` raises to `--z-modal-top`). |
| Slide-over sidebar / sheet drawer | `<Drawer open onClose side="left\|right" backdrop? ariaLabel?>` | Unified backdrop + slide-over panel with Escape handling for narrow/overlay sidebars (Edit sessions, Compare sidebar, etc.). |
| Contextual top-bar panel (queue, recipes, notifications) | `.header-popover` | Non-blocking desktop popover; turns into scrim-backed sheet at `<= 760px`. |
| Card / panel / toolbar / accent container | `.surface-card` (`--interactive`, `--compact`, `--flat`), `.surface-accent-rail`, `.surface-finishing-card`, `.surface-translucent-panel`, `.surface-danger-strip`, `.surface-header-subtle`, `.surface-panel`, `.surface-toolbar` (`--accent`, `__label`), `.surface-row` (`--tight`, `--between`, `--end`, `--wrap`), `.surface-stack` | Shared Studio border, radius, elevation, accent-rail, translucent panel, flex row/stack layout, and hover-lift behavior; `.surface-disclosure__chevron` rotates 180° when `[aria-expanded="true"]` or `.is-open`. |
| Full-bleed image viewer & HUD controls | `<ZoomHud>` + `<HudButton>` + `<HudChip>` + `<MediaPillButton>` + `.media-stage` (`--soft`) + `.media-hud` + `.media-cover` + `.media-card__overlay` + `.media-select-check` + `.media-frame-bordered` | Unified dark-mat canvas, floating HUD buttons/chips/pills, hover/touch action scrims, and selectable thumbnail buttons shared by Lightbox, Compare, Gallery, Studio CreationFeed, Edit, Redraw, and Workflows. |
| Before/after split curtain | `<BeforeAfterStage interaction="drag\|hover" leftSrc? rightSrc split? onSplitChange? ...>` + `.before-after*` | Unified pointer-drag / hover split comparison stage shared by Edit, Redraw, and Workflow template previews. |
| Typography & truncation helpers | `.u-eyebrow`, `.u-truncate`, `.u-mono-meta` | Shared uppercase monospace eyebrows, single-line ellipsis truncation, and muted monospace metadata readouts (`styles/base/typography.css`). |
| Custom subtle scrollbars | `.scroll-thin` / `.scroll-none` | Shared thin / hidden scrollbar utilities instead of per-feature `::-webkit-scrollbar` blocks. |

---

## 5. Motion & Reduced Motion

All durations and curves live in `styles/tokens/theme.css`; all `@keyframes` live in `styles/base/motion.css`.

- `--dur-instant` (`100ms`): active press feedback (`scale(0.96..0.97)`).
- `--dur-fast` (`150ms`): hover color/border transitions, tooltips, badges, notices, scrims.
- `--dur-med` (`260ms`): dialogs, drawers, card hover lifts, empty states.
- `--dur-slow` (`420ms`): layout reveals and collapse transitions.
- Curves: `--ease` (standard), `--ease-out-expo` (entrances & hover settle), `--ease-spring` (tactile pop/press).

**Invariants:**
- Never animate `opacity` on `.lightbox` or `.comparison-image-viewer` backdrops (prevents flash on dark media mats).
- Respect `@media (prefers-reduced-motion: reduce)` — `motion.css` collapses non-essential transitions and entrance animations automatically while preserving functional spinners.

---

## 6. Responsive Breakpoints

Only three canonical width tiers are allowed across all stylesheets:

| Breakpoint | Target | Paired min-width |
|---|---|---|
| `max-width: 1180px` | Compact desktop / tablet landscape (side panels narrow or collapse to drawers) | `min-width: 1181px` |
| `max-width: 760px` | Tablet portrait & mobile shell (rail moves to bottom nav, popovers gain scrim) | `min-width: 761px` |
| `max-width: 480px` | Small phone (single-column forms, stacked modal footers, tighter gutters) | — |

Use `@media (hover: none)` / `@media (pointer: coarse)` only for touch-target sizing and hover suppression.

---

## 7. Automated Guardrails

`frontend/tests/contracts/architecture.test.ts` and `frontend/tests/contracts/theme-styles.test.ts` enforce:
1. Exact 8-layer `@layer` order and stylesheet imports in `src/styles.css`.
2. Tailwind CSS v4 token-lock (`--color-*: initial`, `--text-*: initial`, `--radius-*: initial`, `--shadow-*: initial`, `--font-*: initial`, `--breakpoint-*: initial`), descending `@custom-variant` responsive order (`max-desktop` → `max-tablet` → `max-mobile`), and zero self-referencing CSS custom properties (`--x: var(--x)`).
3. Zero raw color literals outside `styles/tokens/`.
4. Zero undefined `var(--*)` references without fallbacks; zero unused `--*` declarations or `@keyframes`.
5. Token-only `font-size` declarations across all stylesheets.
6. Token-only `z-index > 8` declarations.
7. Canonical width breakpoints (`1180px`, `760px`, `480px`).
8. Every exported component in `src/components/ui/` (and re-exported via `src/ui/index.ts`) and every core primitive family in `src/styles/primitives/` must be actively used in the application (zero dead primitives), and feature stylesheets may not define custom `::-webkit-scrollbar` blocks (use `.scroll-thin` / `.scroll-none` from `base/reset.css`).
9. Raw primitive markup (`.button`/`.text-button`/`.icon-button`/`.image-detail__rail-btn`/`.surface-item`/`.media-thumb-btn`/`.media-hud__btn`/`.media-hud__chip`/`.media-btn--pill` on `<button>`, `<label className="... button|icon-button ...">`, `.chip`, `.badge`, `.popover-menu*`, `.empty-state`, `.notice`, `.search-input`, `.field__switch`, `.field__info`, `.field-checkbox*`, `.slider`, `.segmented__option`, `.progress-bar`, `.drawer-backdrop`/`.drawer-panel`, `.modal-layer`, and raw `<details>`, `<input type="checkbox">`, `<input type="file">`, `<input type="range">`, `role="progressbar"`, `<select>`) is forbidden in TSX files outside `src/components/ui/` — callers must compose the shared UI library instead.
10. Every `block--modifier` class rendered in JSX must have a corresponding CSS rule.
11. Inline `color-mix(...)` expressions and arbitrary Tailwind `[&...]` deep selector hacks are forbidden in TSX — use Tailwind `/opacity` semantic utilities, semantic primitive classes in `styles/primitives/`, or explicit component slot props (`headerClassName`, `contentClassName`, `bodyClassName`).
12. Shared UI primitives (`src/components/ui/` and `src/ui/`) must never import from `src/features/`.
13. Non-color CSS variables inside Tailwind v4 arbitrary utilities (`bg-[...]`, `text-[...]`) must carry explicit type hints (`image:`, `length:`) so gradients and font sizes do not silently compile to color properties.

**Browser visual verification:** Vitest/jsdom tests verify structure and contracts, not real layout or rendering. For changes affecting layout, modals, overlays, or themes, verify in a real browser (Playwright) across desktop and mobile viewports in both light and dark themes to catch z-index/backdrop layering, theme contrast, canvas overlay visibility, and runtime rendering regressions.
