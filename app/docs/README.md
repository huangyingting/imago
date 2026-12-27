# Imago engineering documentation

These documents describe the current standalone Imago implementation. They
are organized by topic so a reader can move cleanly from architecture and
runtime behavior to numerical engineering, model contracts, probe evidence,
and future proposals.

## Architecture

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Design](architecture/design.md) | Why is the system built this way? | Maintainers and feature authors |
| [Architecture](architecture/architecture.md) | What are the components and boundaries? | Maintainers and operators |
| [Core flow](architecture/core-flow.md) | What happens from input to saved image? | Maintainers, operators, and integrators |
| [Studio workbench](architecture/studio-workbench.md) | How do Studio layout, state, capability projection, and plan previews stay consistent? | UI and product contributors |

## Engineering & UI

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Algorithms](engineering/algorithms.md) | How are the numerical stages implemented? | Model and performance engineers |
| [Studio design system](engineering/design-system.md) | What are the CSS layers, tokens, typography scale, shared UI primitives, and CI guardrails? | Frontend and UI contributors |
| [Performance engineering](engineering/performance.md) | Which GPU optimizations, quantization paths, and compilation rules actually speed up inference without hurting image quality? | Model, runtime, and performance engineers |
| [Engineering lessons](engineering/engineering-lessons.md) | How do we prove a change keeps the pixels, find where renders diverge, and which defect patterns and working practices did past review passes teach? | Anyone reviewing, refactoring, or tuning the system |

## Models & LoRAs

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Model selection and capability boundaries](models/model-selection.md) | Which installed model family is best for photography, anime, manga, Chinese typography, UI, logos, 3D, or complex spatial prompts, and where does each hit its boundary? | Prompt authors, operators, Studio designers, and MCP integrators |
| [Model native resolutions](models/model-resolutions.md) | What native resolutions and aspect ratios does each model family recommend upstream, and how do Imago presets compare? | Operators, prompt authors, and model engineers |
| [LoRA metadata](models/lora-metadata.md) | How are trigger words, guidance, and source identity represented? | Maintainers and model-library operators |
| [Loraholic controls](models/loraholic-controls.md) | Which logically grouped control files are installed, and what ranges did their authors document? | Operators and prompt authors |

## Evaluations & probes

Retained empirical evidence from upstream evaluations, historical hardware
baselines, and controlled adapter probes.

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [A100 80 GB baseline benchmarks](evaluations/a100-baseline-benchmarks.md) | What were the baseline A100 stage timings, conditioning/edit/style probe findings, and rejected kernel measurements? | Performance engineers comparing hardware generations |
| [Eric Image Processing Nodes evaluation](evaluations/eric-image-processing-nodes.md) | Which restoration ideas and checkpoints are safe and useful to adopt? | Maintainers and model evaluators |
| [Loraholic probe evidence](evaluations/loraholic-probes.md) | How are adapter-off, negative, and positive strengths compared and retained? | Model-library operators and reviewers |
| [Style and GirlsLike probe evidence](evaluations/style-character-probes.md) | How were the public style and character adapters probed, and what was retained? | Model-library operators and reviewers |

## Reference

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Local HTTP service API and MCP server reference](reference/http-and-mcp-api.md) | What are the HTTP API routes, request/response schemas, SSE events, Studio contracts, and MCP tools? | Integrators, operators, and API consumers |

## Proposals

Accepted directions that are not implemented yet. They state which current
decisions they replace; until they land, the documents above remain the
description of the system.

| Proposal | Primary question |
| --- | --- |
| [Multi-user control plane and GPU workers](proposals/multi-user-control-plane.md) | How does Imago become a self-hosted multi-user service with sign-in, workspaces, quotas, pluggable storage and shared GPU workers? |

## Suggested reading order

1. Start with [Design](architecture/design.md) for goals, constraints,
   configuration ownership, and stored-data policy.
2. Read [Architecture](architecture/architecture.md) for runtime topology,
   modules, state, model loading, and deployment boundaries.
3. Follow [Core flow](architecture/core-flow.md) for one-shot, source queue,
   theme, service, and generation lifecycles.
4. For Studio UI work, read [Studio workbench](architecture/studio-workbench.md)
   for state/capability architecture and
   [Studio design system](engineering/design-system.md) for CSS layers, tokens,
   and shared UI primitives.
5. Use [Algorithms](engineering/algorithms.md) as the detailed reference for
   resolution, conditioning, sampling, editing, quantization, upscaling, and
   blending, and [Model native resolutions](models/model-resolutions.md) for
   each model family's upstream recommended native dimensions and Imago
   contract limits.
6. Read [LoRA metadata](models/lora-metadata.md) before adding or replacing an
   adapter, then use [Loraholic controls](models/loraholic-controls.md) for the
   installed control-specific ranges and
   [Loraholic probe evidence](evaluations/loraholic-probes.md) for the
   controlled visual validation method.

## Documentation conventions

- **Base image** means the image decoded directly from the model's sampling,
  before any finishing stage.
- **Reference image** means the lower-resolution image used to restore detail
  during the final blend; it does not necessarily mean an uploaded input.
- **Reference mode** means one of a model's declared ways of conditioning on
  uploaded images (for example Krea 2 `identity`, `style`, `structure`, or
  Qwen Image `instruction`); its images are keyed by **role**.
- Tensor layouts are written explicitly, for example `BHWC` for batch, height,
  width, channels.
- Configuration names use canonical TOML spelling such as `dit-model`.
- Third-party names appear only at explicit dependency, serialized-checkpoint,
  official-reference, or legal-attribution boundaries.

## Source of truth

The code and tests remain authoritative. These documents describe the
implementation at the repository revision that contains them. Pixel-affecting
runtime settings are best inspected with:

```bash
imago --config imago.toml --show-effective-config
```

Saved PNG, JPEG, and WebP files also contain the versioned
`imago.generation` manifest needed to identify the effective settings used
for that image.
