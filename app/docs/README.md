# Imago engineering documentation

These documents describe the current standalone Imago implementation. They
are organized by question rather than by source file so that a reader can move
from intent to implementation without reconstructing the system from code.

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Design](design.md) | Why is the system built this way? | Maintainers and feature authors |
| [Architecture](architecture.md) | What are the components and boundaries? | Maintainers and operators |
| [Studio design system](studio-design.md) | How do Studio layout, controls, state and capabilities stay consistent? | UI and product contributors |
| [Core flow](core-flow.md) | What happens from input to saved image? | Maintainers, operators, and integrators |
| [Algorithms](algorithms.md) | How are the numerical stages implemented? | Model and performance engineers |
| [Model native resolutions](model-resolutions.md) | What native resolutions and aspect ratios does each model family recommend upstream, and how do Imago presets compare? | Operators, prompt authors, and model engineers |
| [Performance engineering](performance.md) | Which GPU optimizations, quantization paths, and compilation rules actually speed up inference without hurting image quality? | Model, runtime, and performance engineers |
| [Engineering lessons](engineering-lessons.md) | How do we prove a change keeps the pixels, find where renders diverge, and which defect patterns and working practices did past review passes teach? | Anyone reviewing, refactoring, or tuning the system |
| [Eric Image Processing Nodes evaluation](evaluations/eric-image-processing-nodes.md) | Which restoration ideas and checkpoints are safe and useful to adopt? | Maintainers and model evaluators |
| [LoRA metadata](lora-metadata.md) | How are trigger words, guidance, and source identity represented? | Maintainers and model-library operators |
| [Loraholic controls](loraholic-controls.md) | Which logically grouped control files are installed, and what ranges did their authors document? | Operators and prompt authors |
| [Loraholic probe evidence](loraholic-probes.md) | How are adapter-off, negative, and positive strengths compared and retained? | Model-library operators and reviewers |
| [Style and GirlsLike probe evidence](style-character-probes.md) | How were the public style and character adapters probed, and what was retained? | Model-library operators and reviewers |

## Proposals

Accepted directions that are not implemented yet. They state which current
decisions they replace; until they land, the documents above remain the
description of the system.

| Proposal | Primary question |
| --- | --- |
| [Multi-user control plane and GPU workers](proposals/multi-user-control-plane.md) | How does Imago become a self-hosted multi-user service with sign-in, workspaces, quotas, pluggable storage and shared GPU workers? |

## Suggested reading order

1. Start with [Design](design.md) for goals, constraints, configuration
   ownership, and stored-data policy.
2. Read [Architecture](architecture.md) for runtime topology, modules, state,
   model loading, and deployment boundaries.
3. Follow [Core flow](core-flow.md) for one-shot, source queue, theme, service,
   and generation lifecycles.
4. Use [Algorithms](algorithms.md) as the detailed reference for resolution,
   conditioning, sampling, editing, quantization, upscaling, and blending, and
   [Model native resolutions](model-resolutions.md) for each model family's
   upstream recommended native dimensions and Imago contract limits.
5. Read [LoRA metadata](lora-metadata.md) before adding or replacing an
   adapter, then use [Loraholic controls](loraholic-controls.md) for the
   installed control-specific ranges and [Loraholic probe evidence](loraholic-probes.md)
   for the controlled visual validation method.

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
