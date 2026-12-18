# Studio design system and workbench

Studio is a capability-driven workbench, not a collection of model-specific pages. The application owns the layout, state and validation; model adapters own their capabilities and parameters.

## Layout

- **Input canvas:** prompt, recipe, input assets and submission. It remains the primary action surface.
- **Program:** the live, read-only backend plan. Show typed inputs, outputs, fan-in and fan-out. Select a node to reveal its inspector.
- **Inspector:** selected stage controls, grouped in processing order: conditioning, base render, review, upscale/blend, finishing, delivery.
- Desktop uses two columns: a wide input/program workspace and a consistent inspector. Place the compact program above the prompt so the flow is visible without competing with the editor. At 981–1199px retain that order with a narrower workspace; at 980px and below stack input, program and inspector, with page scrolling rather than nested panels.
- Keep the original paper, graphite and deep-green palette and shared typography tokens. Do not introduce separate Studio font sizes or color overrides. The process navigator lives in the graph; do not duplicate it in the inspector.

Use `StudioWorkbench` for the shell, `ProgramPanel` for plan state, `PipelineGraph` for typed connections, `StudioField` for labels/errors/hints, `StudioDisclosure` for advanced settings, and the shared `Select` for choices. Do not add model-name conditionals to these components. New capabilities are declared by the backend and rendered by the existing controls.

## Tokens and interaction

- Use `styles.css` tokens: `--workbench-input-min`, `--workbench-program-min`, `--workbench-gap`, `--side-panel-width`, `--panel-surface`, `--control-surface`, `--line`, `--accent`, `--hot`, `--muted`, and `--step-0` through `--step-6`.
- Short controls use inline `StudioField` rows with aligned labels. Guidance belongs in the label tooltip plus an `aria-describedby` target, not permanent prose under every field.
- Use a single primary action for submission. Preview, describe and secondary actions use secondary buttons. Do not create separate visual button systems per feature.
- Errors use the shared field error pattern and a concise summary. Unsupported combinations explain why and which dependency is missing; never silently clear an incompatible input.
- Keep keyboard focus, visible focus rings, `aria-expanded`/`aria-controls`, and screen-reader descriptions. Graph edges are decorative; their source, target and port are also exposed as text.

## State and data

- `GenerationFormValues` is the legacy form projection. New UI state must not store duplicated model rules or infer capabilities from filenames.
- Output processing has a type and independently editable parameters. The type is determined by the enabled model-upscale, tiled-redraw, SeedVR2 and blend stages; ColorMatch is optional within tiled redraw, and DLSS and stage seeds are independent. The wire field `enhancement.preset` identifies the type, and `revision` selects its initial parameter defaults. A configured or edited value (for example 25% conventional detail instead of 40%) does not change the type. Custom only means that the enabled primary stages have no named type. Selecting a type loads its parameter defaults.
- The inspector remembers expanded advanced controls and each Human/Image category's Show all and Extreme range switches in this browser. These are display preferences, not generation settings; selected adapters remain visible even when Show all is off.
- `Program v2` is the immutable backend plan: render and finish nodes share one graph and explicit external ports. The API returns it with `program_graph`; legacy `render_graph` and `finish_graph` remain for older clients. Model selection stays in the inspector; the model catalog API is diagnostic and is not a duplicate selector.
- `/v1/program/preview` may compile an empty prompt for structural preview without enqueueing. Live Studio previews are automatic, debounced and cancellable; there is no duplicate manual preview button. A failed preview does not submit a job or discard the draft.
- Recipes and durable jobs remain compatible. New stage controls should map to typed program fields rather than adding ad-hoc flags to the shell.

## Extension checklist

1. Declare capability, input/output ports, defaults and incompatibilities in the adapter.
2. Add a shared field/control only if the capability cannot use an existing primitive.
3. Add localized labels and guidance; run the pinned CJK font test when adding Chinese strings.
4. Test selection, disabled reasons, keyboard navigation, responsive layout, preview and submission parity.
5. Keep the UI and API on the same plan; do not implement independent model-family branching in the frontend.
