# Krea2Pipe engineering documentation

These documents describe the current standalone Krea2Pipe implementation. They
are organized by question rather than by source file so that a reader can move
from intent to implementation without reconstructing the system from code.

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Design](design.md) | Why is the system built this way? | Maintainers and feature authors |
| [Architecture](architecture.md) | What are the components and boundaries? | Maintainers and operators |
| [Core flow](core-flow.md) | What happens from input to saved image? | Maintainers, operators, and integrators |
| [Algorithms](algorithms.md) | How are the numerical stages implemented? | Model and performance engineers |

## Suggested reading order

1. Start with [Design](design.md) for goals, constraints, configuration
   ownership, and compatibility policy.
2. Read [Architecture](architecture.md) for runtime topology, modules, state,
   model loading, and deployment boundaries.
3. Follow [Core flow](core-flow.md) for one-shot, source queue, theme, service,
   and generation lifecycles.
4. Use [Algorithms](algorithms.md) as the detailed reference for resolution,
   conditioning, sampling, editing, quantization, upscaling, and blending.

## Documentation conventions

- **Base image** means the image decoded directly from Krea 2 sampling.
- **Reference image** means the lower-resolution image used to restore detail
  during the final blend; it does not necessarily mean an Identity Edit input.
- **Edit reference** specifically means an image supplied to Krea2 Identity
  Edit.
- Tensor layouts are written explicitly, for example `BHWC` for batch, height,
  width, channels.
- Configuration names use canonical TOML spelling such as `dit-model`.
- ComfyUI names appear only when documenting an external dependency,
  serialized compatibility marker, deployment path, attribution, or the
  optional comparison harness.

## Source of truth

The code and tests remain authoritative. These documents describe the
implementation at the repository revision that contains them. Pixel-affecting
runtime settings are best inspected with:

```bash
krea2pipe --config krea2pipe.toml --show-effective-config
```

Saved PNG, JPEG, and WebP files also contain the versioned
`krea2pipe.generation` manifest needed to identify the effective settings used
for that image.
