# Studio workbench architecture

Studio is a capability-driven workbench, not a collection of model-specific pages. The application owns the layout, state and validation; model adapters own their capabilities and parameters. Visual tokens, CSS layers, typography scale, and shared UI primitives are specified in [Studio design system](../engineering/design-system.md).

## Layout

- **Input canvas:** prompt, recipe, edit sources and references, and submission. It remains the primary action surface. The creation feed of recent results sits below it.
- **Inspector (Parameters):** one tab per settings group — base generation, style, character, negative prompt, refine and upscale, finishing, and saving. A tab shows its own group; **Expand all** shows every group, ordered in four phases: Base & composition; Style & controls; Refine & upscale; Finishing & saving.
- Desktop uses two columns: a wide input workspace and the inspector, which can be closed. At most one right-side panel, the inspector or the queue, is open at a time. At 1180px and below the workspace stacks into one column with page scrolling, and the inspector opens as a drawer over the page that Escape closes.
- Keep the original paper, graphite and deep-green palette and shared typography tokens. Do not introduce separate Studio font sizes or color overrides. The UI does not display a processing-flow panel or graph.

Use `StudioWorkbench` for the shell, `StudioField` for labels/errors/hints, `StudioDisclosure` for advanced settings, and the shared `Select` for choices. Do not add model-name conditionals to these components. New capabilities are declared by the backend and rendered by the existing controls.

## Tokens and interaction

- Use the tokens in `styles/tokens/` (imported by `styles.css` and documented in [Studio design system](../engineering/design-system.md)): `--workbench-gap`, `--side-panel-width`, `--panel-surface`, `--control-surface`, `--line`, `--accent`, `--hot`, `--muted`, and `--step-0` through `--step-6`.
- Short controls use inline `StudioField` rows with aligned labels. Guidance belongs in the label tooltip plus an `aria-describedby` target, not permanent prose under every field.
- Use a single primary action for submission. Preview, describe and secondary actions use secondary buttons. Do not create separate visual button systems per feature.
- Errors use the shared field error pattern and a concise summary. Unsupported combinations explain why and which dependency is missing; never silently clear an incompatible input.
- Keep keyboard focus, visible focus rings, `aria-expanded`/`aria-controls`, and screen-reader descriptions.

## State and data

- `GenerationFormValues` is the form projection. New UI state must not store duplicated model rules or infer capabilities from filenames.
- Output processing has a type and independently editable parameters. The type is determined by the enabled model-upscale, tiled-redraw, SeedVR2 and blend stages; ColorMatch is optional within tiled redraw, and DLSS and stage seeds are independent. The wire field `enhancement.preset` identifies the type, and `revision` selects its initial parameter defaults. A configured or edited value (for example 25% conventional detail instead of 40%) does not change the type. Custom only means that the enabled primary stages have no named type. Selecting a type loads its parameter defaults.
- The inspector remembers which `StudioDisclosure` advanced controls are expanded in this browser. These are display preferences, not generation settings.
- `Program v2` is the immutable backend plan: render and finish nodes share one graph and explicit external ports. The API returns it with `program_graph`. Model selection stays in the inspector; the model catalog API is diagnostic and is not a duplicate selector.
- `/v1/program/preview` is an explicit API for structural preview without enqueueing. Studio does not automatically preview or render a processing-flow panel; generation remains the only primary action.
- Stored data has no compatibility shims: when a recipe or job format changes, the job queues are reset (queued jobs resubmitted, completed jobs dropped) instead of adding readers for old shapes. New stage controls should map to typed program fields rather than adding ad-hoc flags to the shell.

## Extension checklist

1. Declare capability, input/output ports, defaults and incompatibilities in the adapter.
2. Add a shared field/control only if the capability cannot use an existing primitive.
3. Add localized labels and guidance; run the pinned CJK font test when adding Chinese strings.
4. Test selection, disabled reasons, keyboard navigation, responsive layout, preview and submission parity.
5. Keep the UI and API on the same plan; do not implement independent model-family branching in the frontend.
