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
    K -->|status, jobs, images, metadata| B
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
        PLAN[planning.py]
        VAL[validation.py]
    end

    subgraph Orchestration
        BATCH[batch.py]
        JOBS[jobs.py]
        FLOW[workflow.py]
    end

    subgraph Inference
        BACKENDS[Backend registry and render sessions]
        PIPE[Krea2 / MOSS runtime]
        EDIT[edit.py, enhancers.py, and negative_prompt.py]
        STAGES[tiled_redraw.py, seedvr2, blend.py]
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
    API --> JOBS
    PY --> FLOW
    CFG --> PROF
    PROF --> PLAN
    CFG --> VAL
    VAL --> PLAN
    CLI --> BATCH
    CLI --> FLOW
    BATCH --> FLOW
    JOBS --> PLAN
    PLAN --> FLOW
    FLOW --> BACKENDS
    BACKENDS --> PIPE
    FLOW --> EDIT
    FLOW --> STAGES
    PIPE --> LOAD
    STAGES --> LOAD
    LOAD --> MODELS
    LOAD --> QUANT
    FLOW --> META
    FLOW --> OUT
    BATCH --> STATE
    JOBS --> STATE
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
metadata, deletion, and parameterized job submission/status. HTTP request
threads validate and snapshot jobs but never invoke `run_workflow()`; the
single main worker claims and renders them.

`SubmittedJobQueue` is a separate lock-protected SQLite store. It atomically
claims the oldest `queued` job, records running/succeeded/failed transitions,
and returns crash-interrupted `running` jobs to `queued` after the output lock
is acquired on startup. Its request payload contains the normalized public
overrides, safe output subdirectory, and a JSON-safe snapshot of the complete
pixel-affecting `WorkflowConfig`. Server-owned runtime paths and output policy
are applied from the current service configuration when the worker claims the
job. A submission also wakes the source watcher or idle theme worker.
Paired comparison runs use `submit_many()` so every request is validated before
one SQLite transaction inserts both the batch and its immutable evaluation
plan. The plan stores durable job ids in the submitted-job database and prunes
the oldest record after 200 runs. Comparison reads derive progress from the
queue and images from `ImageCatalog`, avoiding a second mutable result state.

The public override layer is deliberately narrower than TOML. It maps
allowlisted generation fields onto the already-resolved service configuration;
operational paths other than the relative job subdirectory are never accepted
from clients. `"random"` seeds become concrete before the SQLite transaction.
Job request schema 11 added optional `performance_mode` and `variation_mode`
intent fields. Schema 12 adds the ordered `style_reference.images` contract.
Readers remain compatible with older records; missing intent fields resolve to
`standard` and `stable`, and existing SQLite rows are never rewritten or
migrated for either change.

`RuntimeStatus` is a lock-protected snapshot shared between the worker and HTTP
threads. Its state machine is:

```mermaid
stateDiagram-v2
    [*] --> starting
    starting --> idle: rendering prerequisites ready
    starting --> degraded: rendering prerequisites unavailable
    degraded --> idle: prerequisites recover
    idle --> running: begin prompt
    running --> idle: output saved
    running --> degraded: generation error
    idle --> stopping: server shutdown
    degraded --> stopping: process shutdown
    stopping --> [*]
```

## Policy layer

### Configuration

`config.py` parses only schema-3 TOML, rejects unknown keys, permits only the
`[pipeline-overrides]` table, and requires pinned profile metadata. It resolves
profile values before constructing the workflow configuration.

Profile application is a separate mutation operation:

1. Read the current file.
2. Select the target profile revision and Identity Edit state.
3. Remove managed profile keys.
4. Optionally preserve existing pipeline overrides.
5. render a temporary schema-3 file;
6. parse the temporary file;
7. copy the original to a timestamped backup;
8. atomically replace the original.

### Profiles

`profiles.py` owns immutable profile data and the reusable Identity Edit layer.
`PROFILE_MANAGED_KEYS` is the boundary used by parsing and profile updates.
Model keys are `dit-model` and `text-encoder-model`.

Identity Edit accepts only role-based `edit-subject-*` and `edit-scene-*`
keys, which propagate unchanged into the workflow.

### Intent, policy, and execution plans

`planning.py` is the boundary between product intent and runtime mechanics:

```text
GenerationIntent
    -> PolicyResolver
    -> immutable ExecutionPlan
    -> workflow executor
    -> artifacts + provenance
```

The intent has two independent semantic axes. Performance is `standard` or
`fast`; variation is `stable` or `explore`. Conditioning capabilities such as
Identity Edit, Depth Control, and Style Reference are separate typed inputs,
not extra values on either axis. Profiles still choose deployment defaults and
enhancement policy, while the resolver compiles the exact foundation model,
conditioning protocol, adapter lifecycle, denoise program, finish stages,
review gates, and delivery contract. The plan has a canonical SHA-256
fingerprint and is written to every generated artifact.

Adapters occupy typed roles rather than one undifferentiated stack:

| Role | Lifecycle | Example |
| --- | --- | --- |
| Creative | Static merge | User-selected style |
| Character | Static merge | Manifest-catalogued character identity |
| Style/Control | Static merge | Capability-approved creative or semantic LoRA |
| Protocol | Static merge | Four-step distillation or Ostris Style Reference |
| Scheduled | Runtime-gated side adapter | SDA during steps `[0, 2)` |
| Reference control | Capability-owned | Depth or identity protocol |

Fast is a fixed Euler/simple four-step direct-text kernel. Explore is a fixed
Euler/simple eight-step direct-text kernel that evaluates one shared sigma
schedule and activates SDA only for the first two steps. Explore excludes
creative LoRAs; Fast and Explore exclude tiled redraw, reference workflows, negative
guidance, seed variance, and prompt-adherence shaping until those combinations
are independently validated. The resolver rejects conflicts before model or
GPU work. Executors consume the plan and do not select models, schedulers,
steps, or fallbacks.

Conditioning ownership remains explicit:

| Capability | Input | Resolved execution | Main exclusions |
| --- | --- | --- | --- |
| Direct text | Prompt | Profile/default model and selected semantic axes | None beyond the selected plan |
| Identity Edit | Subject plus optional scene | Identity protocol over a compatible non-tiled profile | Other reference protocols, tiled redraw |
| Depth Control | One managed image | Fast or fidelity depth protocol | Other reference protocols, Visual Relay, guidance shaping, tiled redraw |
| Style Reference | One or two ordered managed images, optionally one catalogued character and approved LoRAs | Selected Krea 2 checkpoint and sampling schedule, retained stack then Ostris static adapter, 8 steps, CFG 1 | Unapproved/unregistered LoRAs, multiple characters, Fast/Explore, other references, guidance shaping, tiled redraw, ColorMatch |

Style Reference images are transient job-owned inputs. They are stored in the
existing managed-reference store and retained while a job is queued or running,
but never become recipe data. Schema 12 introduced this protocol. The request
envelope and generation manifest now use schema 15 for DLSS placement. Schema 14
introduced recipe-owned DLSS5NR conditioning and an independent finishing seed.
Schema 13 introduced optional
direct model upscaling and DLSS5NR finishing; old requests remain readable,
with the new stages disabled when absent and historical DLSS controls preserved.
The submitted-job SQLite schema remains version 2 and
needs no data migration. Compare and MCP intentionally remain direct-text-only.

Six service profiles are exposed publicly: `fast`, `balanced`,
`maximum-detail`, `visual-relay`, `visual-relay-4k`, and `model-upscale-dlss5`. Semantic Fast
performance is an intent axis within compatible direct-text profiles, not the
same concept as the historical `fast` service bundle. Identity Edit is an
independent layer that can be enabled on compatible non-tiled profiles.

`finish.model-upscale` is an alternative to tiled redraw/SeedVR2/blend, using
Spandrel followed by an aspect-preserving Lanczos resize. `finish.dlss5` is
independent, with `enhancement.dlss5.position` selecting `final` (the default,
after cleanup and tonal balance) or `before-upscale`. Early placement runs on the
accepted base image after anatomy review, before any tiled redraw, model upscale,
or SeedVR2/blend, including relay and image-conditioned generation. It preserves
the raw base intermediate and runs exactly once. The ordered execution plan and
image manifest record the placement. Older Krea2 settings lacking placement keep
`final`; no submitted-job SQLite migration is needed. The MIT-licensed
DLSS5NR graph is ported locally and runs one image at a time. Style, intensity,
tone, structure, skin response, automatic mask, seed, and placement are recipe-owned and
exposed in Studio. New defaults use bright-natural (0 / 0.5 / 1.5 / 1 / -1 /
automatic / seed 0); old snapshots and recipes retain natural conditioning
and generation-derived seeds. The visible `model-upscale` preset only selects
upscaling. DLSS is an independent addon and is excluded from processing-preset
matching, while all its settings remain in recipes and request snapshots.
Studio preserves the addon when switching processing methods. The hidden
`model-upscale-dlss5` compatibility preset and service profile retain their
original revision-specific defaults.
Its weights stay outside
the package under `model-root/DLSS5NR`. Neither new stage is enabled in existing
profiles or historical custom recipes.

### Validation and preflight

Validation is split so inexpensive errors fail first:

| Phase | Checks |
| --- | --- |
| Settings | types, ranges, choices, incompatible combinations |
| Models | enabled-stage checkpoint presence, readability, checkpoint structure |
| Device | CUDA/device capability and requested dtype/backend constraints |
| Output | writable state/source-output/job-output/idle-output/probe-output directories and service port |

Disabled stages do not require their models. Identity Edit cannot be combined
with tiled redraw. Style Reference availability requires the selected Krea 2
checkpoint, Ostris protocol adapter, a Qwen checkpoint containing vision
weights, and the image VAE. Character classification and non-character
`style_reference` capability flags are owned by validated server-side LoRA
collection manifests rather than request data, publishers, or path naming.
Compatibility is explicit per item so a future collection addition is not
authorized before its own evaluation. Every selected adapter is required during
model preflight. The policy rejects incompatible modes before GPU work and
preflight checks every resolved reference file. Exact width/height must be
supplied together as multiples of eight.

## Queue and state architecture

### State directory contents

| Artifact | Purpose | Durability |
| --- | --- | --- |
| `.krea2pipe.lock` | Single process ownership | Held with `flock` |
| `.krea2pipe-source-queue.sqlite3` | Source file index and completion | SQLite WAL |
| `.krea2pipe-submitted-job-queue.sqlite3` | Submitted prompt jobs and results | SQLite WAL |
| `.krea2pipe-idle-job-queue.sqlite3` | Lowest-priority generated prompt jobs and results | SQLite WAL |
| `.krea2pipe-idle-generation.json` | Idle retry and generator ownership state | Atomic replace |
| `.krea2pipe-theme-progress.json` | Theme index and resolved seeds | Atomic replace |
| `recipes.json` | Immutable Original recipe, named recipes, and active default pointer | Atomic replace |
| `identity-references/` | Content-addressed managed images shared by Identity, Depth, and Style Reference jobs | Protected while queued/running |
| `thumbnails/` | Derived WebP cache | Disposable |

Source/theme, submitted-job, and generated idle images use separate configured
roots. All are deliberately outside operational state; deleting an image root
while the worker is idle does not reset queue completion. The roots must be
pairwise distinct and non-overlapping so every catalog record has one
unambiguous `source`, `job`, or `idle` namespace.

Startup checkpoints and atomically renames legacy queue databases. It rejects
a state directory containing both a legacy and canonical name so divergent
histories cannot be selected silently.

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

Prompt text remains in source files. `next_pending()` verifies the indexed
file metadata before reading one stored byte range, then revalidates its text
hash and prompt identity. A changed file is reindexed so file-level profile
metadata cannot lag dispatch. Repeated instability is surfaced as an error
rather than rendering unknown content.

SQLite uses WAL and `synchronous=NORMAL`. The transaction boundary protects
logical completion; a sudden power loss can replay recent work but should not
skip unfinished work.

`SourceWatcher` runs `watchfiles` in a daemon thread and coalesces changed paths
in a bounded set. The main worker consumes one prompt at a time, applies path
updates immediately, and periodically performs a complete metadata
reconciliation. If the watcher fails, periodic reconciliation remains active.

### Theme progress

The progress key hashes the theme, custom expansion system prompt, and active
recipe revision. Each entry stores:

- the original theme;
- the expansion system prompt;
- the recipe revision when a saved recipe is active;
- the next prompt index;
- resolved base, tiled redraw, and SeedVR2 seeds.

Only the exact expected index may be marked complete. Status reset removes all
recipe revisions for the selected theme and expansion system prompt.

## Model architecture

The Krea 2 model bundle consists of:

- Qwen3-VL text encoder for Krea 2 conditioning and optional image grounding;
- single-stream Krea 2 diffusion transformer;
- Qwen-Image/Wan VAE;
- zero or more LoRAs;
- optional tiled redraw and blend upscalers;
- optional SeedVR2 DiT and VAE.

Model paths are resolved below typed model-root folders:

```text
model-root/
  diffusion_models/
  text_encoders/
  vae/
  loras/
    _internal/
  upscale_models/
  tokenizers/
  SEEDVR2/
```

Absolute checkpoint paths bypass the category prefix. Loaders instantiate large
models on the `meta` device, project accepted checkpoint prefixes, select
quantization policy, and assign converted tensors directly to their target
device.

### Primary model cache

The Krea2 backend (`backends/krea2.py`) owns the primary model cache and the
shared text-encoder/VAE components; the workflow reaches them only through
`resolve_backend(plan).runtime(...)`. It caches the complete immutable primary
model bundle by its full model configuration. A cache hit reuses loaded weights, LoRAs, and compiled
graphs. Changing a model identifier, LoRA set/strength, dtype, device, or
quantization backend produces a distinct key.

MOSS SFT and its eight-step DMD variant have separate lazy runtime factories
and bundle identities. Their bundle components use the same typed model-root
layout and one shared `diffusion_models/moss_image_sft/` base directory.
Selectable model IDs belong to the bundle catalog, not component filenames.
The managed DMD adapter lives under `loras/_internal/` and remains an
unmerged FP32 side branch at strength 1. Neither MOSS variant accepts arbitrary
creative LoRAs or Krea latent/reference controls.

The residency manager measures lazily loaded backend components and admits an
incoming render against its estimated weights and working set. Cross-backend
eviction is budget-driven, not a model-name switch in the workflow. Cache release
and the outer OOM handler still clear all backend runtimes, upscalers,
restorers, inputs, SeedVR2, depth, and DLSS5NR resources.

Theme expansion and descriptions keep the Krea Qwen3-VL conditioning helper;
they do not replace the active diffusion backend.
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
metadata. A disposable SQLite gallery index persists revision-keyed records and
search documents, so a cold restart can validate by stat without reopening
unchanged images. The filesystem remains authoritative: reconciliation still
walks configured roots, removes deleted records, and detects replacements.
Before returning an existing record, it verifies device, inode, size,
mtime, ctime, root containment, and non-symlink status. Thumbnails include
source metadata in their cache key, so replacing an image invalidates prior
derivatives.

The local React interface is compiled into `src/krea2pipe/web` and served by
the same `ThreadingHTTPServer` as the JSON API. Same-origin delivery avoids a
CORS or token layer inside the loopback-only trust boundary. Hashed assets use
immutable caching while the HTML shell is revalidated; a restrictive content
security policy permits only same-origin scripts, styles, connections, and
images. Interface typefaces are vendored into the same hashed asset directory,
so the bundle stays self-contained and offline. Image delivery escalates on
demand: 256/512 px WebP thumbnails for gallery tiles, a 1024 px WebP preview
when an image is opened, and the original file only for full-resolution viewing
or download.

## Performance telemetry

`GET /v1/performance` returns bounded, process-local wall and synchronized CUDA
stage samples, queue waits, and cold model-load/switch samples. Each group reports
sample count, P50, P95, and maximum; recent samples are capped and contain no
prompt text or paths. Queue wait is the time between durable job creation and
claim, or source prompt indexing and dispatch for rows indexed after schema 8;
older source rows have no timestamp and are not assigned a fabricated wait.
Model loads report actual cold loads, not cache hits; Krea switches also
identify whether the DiT or adapter configuration changed.

Job `result.timings` retains inclusive wall timings for compatibility. For
nested stages, `base_sample_exclusive` is the parent time not already covered by
`sampling` and `decode`. When CUDA is available, `*_cuda` is the synchronized
GPU span; `base_sample_cuda_exclusive` is its exclusive parent span. Do not sum
inclusive and exclusive timings together. The service reports the exclusive sum
for progress. CPU encoding, saving, and CUDA/host transfers are not GPU spans.

## Concurrency model

| Activity | Thread/process |
| --- | --- |
| Generation and queue completion | Main process thread |
| Filesystem event collection | One daemon thread |
| HTTP accept/requests | Server daemon thread plus request threads |
| `torch.compile` workers | PyTorch-managed subprocesses |
| system service supervision | systemd |

Locks protect runtime status, image catalog records, and watcher buffers.
The submitted-job SQLite connection is shared under its own reentrant lock.
Generation itself is intentionally single-threaded at the workflow level.
Service-mode image saving uses one bounded CPU writer: a previous image can
encode and fsync while the next inference runs. A source prompt remains pending
until every output is saved; its in-flight ID is excluded from dispatch, and a
separate SQLite connection commits completion from the save worker. Submitted
and idle jobs are completed only after saving. Late outputs publish to the
gallery without clearing a newer active render. Shutdown drains the writer
before closing queues. Direct Python/CLI rendering remains synchronous.

## Deployment topology

The supplied installer targets a Debian/Ubuntu systemd host:

```text
/data/krea2/
  bin/uv                 application-local package manager
  current -> releases/release-a|release-b
  releases/
    release-a|release-b/
      .venv/             locked runtime environment
      src/krea2pipe/     deployed source
        web/             prebuilt Krea2 Studio static bundle
  krea2pipe.toml         preserved installation config
  state/                 queue and API state, including comparison plans
  prompts/               default source root
  output/                source/theme images
  job-output/            submitted-job images
  idle-output/           lowest-priority generated images
  probe-output/          uncatalogued probe and benchmark evidence

/usr/local/libexec/krea2pipe-service
/etc/systemd/system/krea2pipe.service
/var/cache/krea2pipe/inductor/
```

The systemd preflight waits for `/data`, the model root, NVIDIA device nodes,
UVM, and a successful PyTorch CUDA initialization. The service runs as
`azureuser`, has read-only model access, writable application/cache paths, and a
single systemd restart policy.

The installer preserves shared config, state, cache, prompts, and outputs. It
builds the inactive release at its final path from `uv.lock`, validates the
effective config, drains the old worker, atomically changes `current`, starts
the service, and waits for HTTP health. A failed deployment selects the
previous release and restores its configuration, submitted-job and idle-job
queues, driver, and unit. The lock therefore upgrades PyTorch and every other dependency as
one reviewed release rather than mutating the active environment in place. A
fsynced transaction journal preserves rollback intent across an interrupted
installer or host; the next invocation restores the recorded snapshot before
staging another release. A migrated legacy source/environment remains
untouched but inactive because custom operational paths may live beneath it.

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
- React for the bundled local interface; Vite and TypeScript are build-time
  frontend dependencies only.

## Verification architecture

CPU tests cover parsing, profiles, state machines, queue identity, image
operations, metadata, samplers, validation, API/UI delivery behavior, and
deployment rendering. Frontend unit tests cover request construction and
client behavior; TypeScript checking and the Vite production build verify the
bundled UI. GPU tests are guarded and exercise real model/stage integration
when the required device and checkpoints are present.

The optional `tools/seedvr2_reference.py` check compares fixed tensors against
the official SeedVR2 implementation. It is not a production dependency.

## Multi-backend integration

`krea2pipe.backends` provides `ModelBackend`, `BackendDescriptor`,
`RenderRequest`, `RenderSession`, and a lazy process-wide registry. Built-in
backend IDs are `krea2` (the default), `moss_image`, and `moss_image_dmd`.
Descriptor discovery does not construct model runtimes. The shared model bundle
catalog supplies backend identity and component paths; planning uses declared or
template metadata without requiring installed weights. Existence and compatibility
checks belong to preflight.

`WorkflowConfig` remains the compatibility boundary for TOML, recipes and old
jobs. Rendering adapters now consume typed `RenderInputs` (conditioning,
workflow, sampling, guidance and edit intent); `RenderRequest.cfg` is retained
only as a legacy object. Shared finishing is compiled to a typed `StageGraph`
with explicit image ports and dependencies, while the original finish list and
ordered executor remain available to existing consumers. Studio reads a
versioned composer policy from the backend descriptor and can preview a plan
without enqueueing. Generic image editing is available only when an adapter
explicitly declares edit modes and mask support; Krea's existing Identity Edit
is a separate compatibility mode, and MOSS currently declares no editing.
No Z-Image or Qwen-Image runtime is registered, and arbitrary graph editing is
not exposed.

```mermaid
flowchart TB
    T[REST / MCP / CLI / batch] --> R[WorkflowConfig snapshot]
    R --> V[Validation and preflight]
    V --> P[ExecutionPlan with backend, bundle, guidance]
    REG[BackendRegistry] --> V
    REG --> C[Descriptors and bundle catalog]
    P --> RES[Memory admission and residency]
    RES --> B1[krea2 backend]
    RES --> B2[moss_image backend]
    RES --> B3[moss_image_dmd backend]
    B1 & B2 & B3 --> F[Existing ordered finishing stages]
    F --> M[Manifest with backend identity and component hashes]
```

### Model library ownership and extension points

The default root is `/data/ComfyUI/models`; it is a configurable filesystem
location, not a runtime dependency on that application. Set `model-root` in TOML or
`KREA2_MODEL_ROOT` to use a separate root such as `/data/krea2/models`.
Provisioning and systemd use the configured path. The optional migration script
`krea2/deploy/migrate-model-root.py` renames on one filesystem and can be
reversed with `--rollback`; it is not required. `loaders.resolve_model` also
retargets known legacy absolute asset paths when their category matches the
requested role.

A backend declares `required_roles`, supported tasks and edit modes, mask and
unedited-region capabilities, and a `ComposerPolicy` (steps, workflow choices,
sampling overrides and translated hint keys). Shared finish specs live in
`stages.py`, not in Krea's capability table. New adapters register their own
conditioning/denoise contracts and reuse shared finish specs. Unknown known
checkpoint architectures without a registered backend fail explicitly.

Studio previews the backend's `render_graph` and `finish_graph` as a typed
node/port diagram: external inputs, shared outputs, and explicit fan-in edges
such as ColorMatch (`source` + `redraw`) and blend (`base` + `seedvr2`). The
finish graph's external base/conditioning ports connect to the render graph;
fan-out is represented when multiple consumers reference the same output.
The diagram is read-only; arbitrary graph editing is not exposed.

`GET /v1/capabilities` returns model policies and typed finish ports.
`POST /v1/generation/validate` (alias `/v1/plans/preview`) compiles the same job
request used by submission without persisting a job or loading models. Generic
`edit` requests use `source`, `mode`, optional `mask` and `strength`; upload
source/mask through `POST /v1/edit-references?kind=source|mask`. The managed
store retains edit geometry and alpha, protects queued/running inputs, and
writes edit hashes and mode to output provenance.

### Backend seam

A backend registers a factory under its id. `resolve_backend(plan)` selects the
backend named by the plan's foundation (defaulting to `krea2`). For a
single-pass render the workflow calls `backend.runtime(cfg, plan)`, then
`backend.prepare_render(runtime, RenderRequest(...))`, which returns a
`RenderSession` that encodes conditioning once and exposes `sample(seed)`
returning a BHWC image in `[0, 1]`. Review retries, finishing, and manifests
stay in the workflow. Multi-pass strategies use `backend.isolated_runtime`, and
`release_models()` releases every instantiated backend.

Planning is equally backend-scoped: `register_capabilities` binds a capability
table to a pure render compiler returning `CompiledRender`. A backend cannot
select another backend's conditioning or denoising contracts. Plan schema 2 adds
foundation backend/bundle identity and explicit guidance to the fingerprint;
historical schema 1 manifests remain historical records. Krea's configured,
Fast, Explore, identity, style-reference, relay, and structure-control kernels
retain their original schedules and adapter lifecycles.

All backends share the existing pixel finishing order, including model upscale,
SeedVR2, blend, cleanup, restoration, tonal balance, and DLSS5NR. DLSS still
runs exactly once at its selected `before-upscale` or `final` position, leaves
the raw base artifact intact, and retains its enhancement-cache-only OOM retry.
Krea-only tiled redraw and ColorMatch remain gated by backend capabilities.

### Layer ownership

| Layer | Owns | Must not own |
| --- | --- | --- |
| Transport (`http_api`, `mcp_server`, `cli`, `batch`) | parsing, auth boundary, error mapping | business rules, model knowledge |
| Configuration and validation | existing request snapshots, descriptor constraints and preflight | model loading |
| Planning (`planning.py`) | strategy, capability contracts, denoise program, guidance mode, fingerprint | tensors, model classes |
| Backend runtime (`backends/<id>/`) | model classes, latent format, conditioning, adapter key mapping, sampling protocol | queueing, persistence, HTTP |
| Residency | measured components, incoming memory budgets and eviction | request semantics |
| Finishing | existing pixel stages and Krea's tiled redraw | choosing the render backend |
| Persistence (`jobs`, `metadata`, `recipes`) | versioned records with backend identity | validation rules |
| Provisioning and catalog | bundles, assets, hashes, licenses, LoRA compatibility | runtime policy |
| Assistant | prompt expansion, description, anatomy review | diffusion conditioning |

### Backend regression coverage

`tests/test_backends.py` exercises lazy registration, fake-backend rendering,
ordered finishing, admission, and OOM eviction without loading weights.
`tests/test_backend_planning.py` checks backend-scoped contracts and fingerprint
identity. Existing workflow, finishing, performance, and relay tests continue
to cover the main rendering paths. This integration does not introduce or claim
golden-image/GPU parity suites.
