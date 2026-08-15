# Krea2Pipe architecture

[Documentation index](README.md) | [Design](design.md) |
[Core flow](core-flow.md) | [Algorithms](algorithms.md)

## System context

Krea2Pipe combines a single GPU generation worker, durable local state, a
filesystem output store, and an optional loopback monitoring API.

```mermaid
flowchart LR
    A[Prompt author] -->|files| S[Source directories]
    O[Operator] -->|TOML and CLI| K[Krea2Pipe process]
    S --> K
    M[Model library] --> K
    K --> D[(State directory)]
    K --> I[Output images]
    B[Local browser or tool] -->|loopback HTTP| K
    K -->|status, images, metadata| B
    Y[systemd] -->|start, stop, restart| K
```

There is one rendering process per `state-dir`. The HTTP server uses a separate
thread, but generation is serialized in the main worker so one immutable model
bundle and GPU can be reused safely.

## Runtime layers

```mermaid
flowchart TB
    subgraph Interfaces
        CLI[cli.py]
        API[http_api.py]
        PY[Python workflow API]
    end

    subgraph Policy
        CFG[config.py]
        PROF[profiles.py]
        VAL[validation.py]
    end

    subgraph Orchestration
        BATCH[batch.py]
        FLOW[workflow.py]
    end

    subgraph Inference
        PIPE[pipeline.py]
        EDIT[edit.py, enhancers.py, and negative_prompt.py]
        STAGES[usdu.py, seedvr2, blend.py]
    end

    subgraph Model_Runtime
        LOAD[loaders.py and lora.py]
        MODELS[models]
        QUANT[quantization.py, marlin.py, int8.py]
    end

    subgraph Artifacts
        OUT[image_output.py]
        META[metadata.py]
        STATE[(SQLite and JSON state)]
        FILES[PNG, JPEG, WebP]
    end

    CLI --> CFG
    API --> BATCH
    PY --> FLOW
    CFG --> PROF
    CFG --> VAL
    CLI --> BATCH
    CLI --> FLOW
    BATCH --> FLOW
    FLOW --> PIPE
    FLOW --> EDIT
    FLOW --> STAGES
    PIPE --> LOAD
    STAGES --> LOAD
    LOAD --> MODELS
    LOAD --> QUANT
    FLOW --> META
    FLOW --> OUT
    BATCH --> STATE
    OUT --> FILES
    API --> FILES
    API --> META
```

## Interface layer

### Public CLI

`cli.py` has two parser surfaces:

- a small public command parser for selecting actions;
- an internal settings parser that defines TOML keys, defaults, types, and
  effective-config rendering.

The TOML loader maps canonical long-option keys to parser destinations.
This prevents separate CLI and configuration schemas from drifting. Generation
settings cannot be supplied ad hoc on the public CLI; one-shot `--prompt` is
the intentional exception.

### Python API

`WorkflowConfig` and `run_workflow()` are the direct application boundary. The
result includes:

- the final `BHWC` float image tensor;
- final width and height;
- output paths;
- synchronized stage timings;
- all generated intermediate stage tensors.

### HTTP API

`HttpApiServer` wraps `ThreadingHTTPServer` in a context manager. It serves
health, runtime status, image listing/download, thumbnails, generation
metadata, and deletion. It does not invoke `run_workflow()` and therefore
cannot enqueue generation.

`RuntimeStatus` is a lock-protected snapshot shared between the worker and HTTP
threads. Its state machine is:

```mermaid
stateDiagram-v2
    [*] --> starting
    starting --> idle: ready
    idle --> running: begin prompt
    running --> idle: output saved
    running --> degraded: generation error
    idle --> stopping: server shutdown
    degraded --> stopping: process shutdown
    stopping --> [*]
```

## Policy layer

### Configuration

`config.py` parses only schema-2 TOML, rejects unknown keys, permits only the
`[pipeline-overrides]` table, and requires pinned profile metadata. It resolves
profile values before constructing the workflow configuration.

Profile application is a separate mutation operation:

1. Read the current file.
2. Select the target profile revision and Identity Edit state.
3. Remove managed profile keys.
4. Optionally preserve existing pipeline overrides.
5. render a temporary schema-2 file;
6. parse the temporary file;
7. copy the original to a timestamped backup;
8. atomically replace the original.

### Profiles

`profiles.py` owns immutable profile data and the reusable Identity Edit layer.
`PROFILE_MANAGED_KEYS` is the boundary used by parsing and profile updates.
Model keys are `dit-model` and `text-encoder-model`.

Identity Edit accepts only role-based `edit-subject-*` and `edit-scene-*`
keys, which propagate unchanged into the workflow.

Three profiles are exposed publicly. `identity-seedvr2-blend@1` is a
first-class profile whose implementation composes the shared no-USDU settings
with the Identity Edit layer. Profile-management commands map between it and
`seedvr2-blend`; the USDU profile has no identity variant.

### Validation and preflight

Validation is split so inexpensive errors fail first:

| Phase | Checks |
| --- | --- |
| Settings | types, ranges, choices, incompatible combinations |
| Models | enabled-stage checkpoint presence, readability, checkpoint structure |
| Device | CUDA/device capability and requested dtype/backend constraints |
| Output | writable state/output directories and service port |

Disabled stages do not require their models. Identity Edit cannot be combined
with USDU, and exact width/height must be supplied together as multiples of
eight.

## Queue and state architecture

### State directory contents

| Artifact | Purpose | Durability |
| --- | --- | --- |
| `.krea2pipe.lock` | Single process ownership | Held with `flock` |
| `.krea2pipe-source.sqlite3` | Source file index and completion | SQLite WAL |
| `.krea2pipe-theme-progress.json` | Theme index and resolved seeds | Atomic replace |
| `thumbnails/` | Derived WebP cache | Disposable |

Output images are deliberately outside operational state. Deleting output
while idle does not reset queue completion.

### Source queue

`SourceSpec` converts ordered include and leading-`!` exclude entries into
Git-style path specifications. Concrete directories recursively select known
prompt extensions; concrete files are accepted directly.

`SourceQueue` stores:

- source identity derived from normalized source patterns;
- file identity, path, device/inode, metadata, content/tail hashes;
- each active prompt's byte range, line, normalized text hash, duplicate
  occurrence, and durable prompt ID;
- completed prompt IDs and completion time.

Prompt text remains in source files. `next_pending()` reads one stored byte
range and revalidates its text hash and prompt identity. Repeated instability
is surfaced as an error rather than rendering unknown content.

SQLite uses WAL and `synchronous=NORMAL`. The transaction boundary protects
logical completion; a sudden power loss can replay recent work but should not
skip unfinished work.

`SourceWatcher` runs `watchfiles` in a daemon thread and coalesces changed paths
in a bounded set. The main worker consumes one prompt at a time, applies path
updates immediately, and periodically performs a complete metadata
reconciliation. If the watcher fails, periodic reconciliation remains active.

### Theme progress

The progress key hashes the theme plus a custom expansion system prompt. Each
entry stores:

- the original theme;
- the expansion system prompt;
- the next prompt index;
- resolved base, USDU, and SeedVR2 seeds.

Only the exact expected index may be marked complete.

## Model architecture

The primary model bundle consists of:

- Qwen3-VL text encoder for Krea 2 conditioning and optional image grounding;
- single-stream Krea 2 diffusion transformer;
- Qwen-Image/Wan VAE;
- zero or more LoRAs;
- optional USDU and blend upscalers;
- optional SeedVR2 DiT and VAE.

Model paths are resolved below typed model-root folders:

```text
model-root/
  diffusion_models/
  text_encoders/
  vae/
  loras/
  upscale_models/
  SEEDVR2/
```

Absolute checkpoint paths bypass the category prefix. Loaders instantiate large
models on the `meta` device, project accepted checkpoint prefixes, select
quantization policy, and assign converted tensors directly to their target
device.

### Primary model cache

The workflow caches the complete immutable primary model bundle by its full
model configuration. A cache hit reuses loaded weights, LoRAs, and compiled
graphs. Changing a model identifier, LoRA set/strength, dtype, device, or
quantization backend produces a distinct key.

Theme expansion uses the same resident text encoder as image conditioning.
SeedVR2 has its own cache policy because it can offload or retain its DiT
independently.

Weighted negative syntax is resolved before conditioning. Negative-conditioning
guidance keeps positive and weighted-negative conditioning independent and
evaluates both per step without output-statistics normalization.

### Quantization boundary

Checkpoint parsing normalizes BF16/FP16, scaled FP8, and INT8 ConvRot formats
before model-specific loading. The backend layers are:

| Module | Responsibility |
| --- | --- |
| `quantization.py` | format classification, storage estimate, reservations, adapters |
| `marlin.py` | FP8 W8A16 packed linears and dequantization |
| `int8.py` | ConvRot metadata, conversion, and W8A8 kernel linears |
| `loaders.py` | per-model backend decision and strict state assignment |

`auto` conversion reservations are shared so simultaneously loading the DiT and
text encoder cannot both assume all free VRAM is available.

## Image-stage architecture

Stage implementations use semantic tensor boundaries:

- pipeline/model internals: mostly channel-first latent or image tensors;
- workflow stage outputs: `BHWC`, float, nominally in `[0, 1]`;
- PIL/output boundary: CPU byte images plus embedded metadata.

`image_ops.py` owns tensor/PIL conversion, Lanczos and interpolated resizing,
and generic tiled scaling. `image_output.py` owns destination resolution,
collision handling, metadata construction, encoding, fsync, and atomic
replacement.

The workflow is the only module that decides stage ordering. Individual stages
operate on explicit inputs and do not discover or dispatch a graph.

## Output and metadata architecture

Every saved image receives a shared run manifest plus image-specific stage,
batch index, dimensions, and format. PNG uses text chunks. JPEG and WebP use
EXIF `UserComment` for A1111 parameters and `ImageDescription` for JSON.

Output paths support time/date, dimensions, counter, and hostname expansion.
The saver resolves collisions safely and writes atomically so catalog scans do
not expose a partially encoded image.

`ImageCatalog` derives opaque IDs from relative output paths and caches file
metadata. Before returning an existing record, it verifies device, inode, size,
mtime, ctime, root containment, and non-symlink status. Thumbnails include
source metadata in their cache key, so replacing an image invalidates prior
derivatives.

## Concurrency model

| Activity | Thread/process |
| --- | --- |
| Generation and queue completion | Main process thread |
| Filesystem event collection | One daemon thread |
| HTTP accept/requests | Server daemon thread plus request threads |
| `torch.compile` workers | PyTorch-managed subprocesses |
| system service supervision | systemd |

Locks protect runtime status, image catalog records, and watcher buffers.
Generation itself is intentionally single-threaded at the workflow level.

## Deployment topology

The supplied installer targets a Debian/Ubuntu systemd host:

```text
/data/krea2/
  .venv/                 locked runtime environment
  bin/uv                 application-local package manager
  src/krea2pipe/         deployed source
  krea2pipe.toml         preserved installation config
  state/                 queue and API state
  prompts/               default source root
  output/                generated images

/usr/local/libexec/krea2pipe-service
/etc/systemd/system/krea2pipe.service
/var/cache/krea2pipe/inductor/
```

The systemd preflight waits for `/data`, the model root, NVIDIA device nodes,
UVM, and a successful PyTorch CUDA initialization. The service runs as
`azureuser`, has read-only model access, writable application/cache paths, and a
single systemd restart policy.

The installer preserves existing config and output, installs from `uv.lock`,
validates effective config, starts the service, and waits for HTTP health. A
failed deployment restores the previous source, package environment,
configuration, driver, and unit.

## External dependencies

Important dependency boundaries are:

- PyTorch/torchvision for tensor execution, CUDA, compilation, and image ops;
- transformers for Qwen3-VL configuration and tokenizer/model support;
- safetensors for strict checkpoint loading;
- spandrel for image upscaler architectures;
- diffusers and related libraries inside SeedVR2;
- `sgl-kernel` for Marlin FP8;
- `comfy-kitchen` for INT8 ConvRot operators;
- watchfiles and pathspec for incremental source ingestion;
- Pillow, piexif, OpenCV, SciPy, and color-matcher for image and metadata stages.

`tools/reference_runtime.py` is outside the application architecture. It drives
a separate reference installation for numerical and performance comparisons
and is never imported by production Krea2Pipe.

## Verification architecture

CPU tests cover parsing, profiles, state machines, queue identity, image
operations, metadata, samplers, validation, API behavior, and deployment
rendering. GPU tests are guarded and exercise real model/stage integration when
the required device and checkpoints are present.

The standalone comparison harness can save matching latents and stage images,
print synchronized timings and peak VRAM, and trace selected tensor shapes. It
is a development oracle, not a runtime dependency.
