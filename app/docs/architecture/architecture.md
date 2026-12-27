# Imago architecture

[Documentation index](../README.md) | [Design](design.md) |
[Core flow](core-flow.md) | [Algorithms](../engineering/algorithms.md)

## System context

Imago combines a single GPU generation worker, durable local state, a
filesystem output store, and an optional loopback monitoring API.

```mermaid
flowchart LR
    A[Prompt author] -->|files| S[Source directories]
    O[Operator] -->|TOML and CLI| K[Imago process]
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
        API[http_api.py, api/, services/ControlPlane]
        MCP[mcp_server.py]
        PY[Python workflow API]
    end

    subgraph Policy
        CFG[config.py]
        PROF[profiles.py]
        PLAN[planning.py]
        VAL[validation.py]
    end

    subgraph Orchestration
        LOOPS[render_loops.py]
        BATCH[batch.py]
        JOBS[jobs.py]
        FLOW[workflow.py]
    end

    subgraph Inference
        BACKENDS[Backend registry and render sessions]
        PIPE[Model backend runtimes]
        EDIT[enhancers.py, negative_prompt.py, depth_estimation.py]
        STAGES[tiled_redraw.py, upscale.py, seedvr2, blend.py, final_cleanup.py, restoration.py, tonal_balance.py, dlss5.py]
    end

    subgraph Model_Runtime
        RES[components.py, residency.py, memory_admission.py]
        LOAD[loaders.py and lora.py]
        MODELS[models]
        QUANT[quantization/ package]
    end

    subgraph Artifacts
        OUT[image_output.py]
        META[metadata.py]
        STATE[(SQLite and JSON state)]
        FILES[PNG, JPEG, WebP]
    end

    CLI --> CFG
    MCP --> API
    API --> BATCH
    API --> JOBS
    PY --> FLOW
    CFG --> PROF
    PROF --> PLAN
    CFG --> VAL
    VAL --> PLAN
    CLI --> LOOPS
    LOOPS --> BATCH
    LOOPS --> JOBS
    LOOPS --> FLOW
    BATCH --> FLOW
    JOBS --> PLAN
    PLAN --> FLOW
    FLOW --> BACKENDS
    BACKENDS --> PIPE
    FLOW --> EDIT
    FLOW --> STAGES
    PIPE --> RES
    STAGES --> RES
    RES --> LOAD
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

The loops the service runs (submitted and idle jobs, prompt files, themes and
the idle-generation scheduler) live in `render_loops.py`; `cli.py` parses
arguments, starts the service and hands it to them.

The TOML loader maps canonical long-option keys to parser destinations.
This prevents separate CLI and configuration schemas from drifting. Generation
settings cannot be supplied ad hoc on the public CLI; one-shot `--prompt` (with
an optional `--negative-prompt`) is the intentional exception.

### Python API

`WorkflowConfig` and `run_workflow()` are the direct application boundary. The
result includes:

- the final `BHWC` float image tensor;
- final width and height;
- output paths;
- synchronized stage timings;
- all generated intermediate stage tensors.

### HTTP API

`HttpApiServer` (`http_api.py`) runs a loopback-only Starlette + Uvicorn ASGI
application (`api/`) backed by the transport-agnostic `ControlPlane`
(`services/`), with Pydantic v2 wire schemas (`api/schemas.py`) and an exported
OpenAPI 3.1 contract (`openapi.json`). It serves health, runtime status, SSE
events, image listing/download, thumbnails, generation metadata, deletion to
the trash, and parameterized job submission/status. HTTP request handlers
validate and snapshot jobs through `ControlPlane` but never invoke
`run_workflow()`; the single main worker claims and renders them.

`SubmittedJobQueue` is a separate lock-protected SQLite store. It atomically
claims the oldest `queued` job, records running/succeeded/failed transitions,
and returns crash-interrupted `running` jobs to `queued` after the output lock
is acquired on startup. Its request payload contains the normalized public
overrides, safe output subdirectory, and a JSON-safe snapshot of the complete
pixel-affecting `WorkflowConfig`. Server-owned runtime paths and output policy
are applied from the current service configuration when the worker claims the
job. A submission also wakes the source watcher or idle theme worker.
Comparison runs, workflow runs and edit sessions are `RunStore` tables
(`run_store.py`) in the submitted-job database. `RunStore.submit` validates
every request, then one SQLite transaction inserts the jobs
(`SubmittedJobQueue.submit_many`) and the run record that names them, read
and written inside that transaction so a concurrent change is never
overwritten. Retention prunes the oldest run without active jobs beyond 200
comparison runs, 200 workflow runs or 100 edit sessions. Run reads derive
progress from the queue and images from `ImageCatalog`, avoiding a second
mutable result state.

The public override layer is deliberately narrower than TOML. It maps
allowlisted generation fields onto the already-resolved service configuration;
operational paths other than the relative job subdirectory are never accepted
from clients. `"random"` seeds become concrete before the SQLite transaction.
Job requests use schema 24 (`JOB_REQUEST_SCHEMA_VERSION`); stored rows with any other version are rejected.
`workflow` selects one of the sampling programs the model declares (for
example Krea 2 `fast` and `explore`, MOSS `fast`) and defaults to `standard`.
Uploaded images travel in one `references` block: `mode` names one of the
model's reference modes and `images` maps each declared role to ordered image
IDs, with `strength`, `variant`, `resolution` and `use_source_size` where the
mode declares them.

`McpHttpServer` (`mcp_server.py`) serves the MCP endpoint on its own loopback
port as a client of the same HTTP API: text-to-image generation, workflow
templates and runs, reference uploads, and edit sessions.

`RuntimeStatus` is a lock-protected snapshot shared between the worker and HTTP
threads. It also lists the prompt files the source index skips
(`invalid_source_files`). Its state machine is:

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

### Service features

Comparisons, workflow runs and edit sessions compile into ordinary submitted
jobs, so the one worker renders them; region redraw runs interactively on the
request thread (see the concurrency model below).

| Feature | Module | What it stores |
| --- | --- | --- |
| Recipes | `recipes.py` | Named generation settings and the active default, in `recipes.json` |
| Comparisons | `comparisons.py`, `comparison_runs.py` | Template-matrix and LoRA sweep plans, with blind reviews |
| Workflow templates and runs | `workflow_templates.py`, `workflow_runs.py` | Declarative photo-editing templates (packaged catalog plus custom ones in `workflow-templates.json`); a run compiles a template and its uploads into jobs |
| Edit sessions | `edit_sessions.py` | A branching tree of conversational edit turns on one source photo, with on-demand promotion of a turn to its finished output |
| Region redraw | `region_redraw.py`, `region_detection.py` | Nothing durable: detection, segmentation and redraw run interactively, and a saved result carries a `region_redraw` manifest with its `rounds` |

Templates and sessions stay model-agnostic: eligible models, reference
modes and prompt citation syntax come from the registered descriptors.

## Policy layer

### Configuration

`config.py` parses only schema-6 TOML (`CONFIG_SCHEMA`), rejects unknown keys, permits only the
`[pipeline-overrides]`, `[storage]`, and `[auth]` tables, and requires pinned profile metadata. It resolves
profile values before constructing the workflow configuration.

Profile application is a separate mutation operation:

1. Read the current file.
2. Select the target profile's latest revision.
3. Remove managed profile keys.
4. Optionally preserve existing pipeline overrides.
5. render a temporary schema-6 file;
6. parse the temporary file;
7. copy the original to a timestamped backup;
8. atomically replace the original.

### Profiles

`profiles.py` owns immutable profile data: base profiles, enhancement presets,
and the service profiles that pair one of each. Every declared bundle other
than the default gets a base and service profile of its own id.
`PROFILE_MANAGED_KEYS` is the boundary used by parsing and profile updates.
Model keys are `dit-model` and `text-encoder-model`.

Reference images are operational settings: `reference-mode` names one of the
model's reference modes and `reference = ["ROLE=PATH", ...]` supplies its
images by role.

### Intent, policy, and execution plans

`planning.py` is the boundary between product intent and runtime mechanics:

```text
WorkflowConfig
    -> resolve_execution_plan (backend render_compiler + capability contracts)
    -> immutable ExecutionPlan
    -> workflow executor
    -> artifacts + provenance
```

The plan's `GenerationIntent` holds the canvas, seed, batch size, task, the
`workflow` (one of the sampling programs the model declares, such as Krea 2
`standard`, `fast` or `explore`) and the reference roles. Conditioning
capabilities such as Identity Edit, Depth Control, and Style Reference are
reference modes, separate from the workflow. Profiles still choose deployment
defaults and enhancement policy, while the resolver compiles the exact
foundation model, conditioning protocol, adapter lifecycle, denoise program,
finish stages, and delivery contract. The plan has a canonical SHA-256
fingerprint and is written to every generated artifact.

Adapters occupy typed roles rather than one undifferentiated stack:

| Role | Lifecycle | Example |
| --- | --- | --- |
| Creative | Static merge (`runtime-unmerged` on MOSS) | User-selected style |
| Character | Static merge | Manifest-catalogued character identity |
| Style/Control | Static merge | Style-reference-compatible style or control LoRA |
| Protocol | Static merge | Krea 2 identity adapter or Ostris Style Reference |
| Distillation | Static merge (Krea 2 Fast) or `runtime-unmerged` (MOSS DMD) | Four-step or DMD distillation |
| Scheduled | Runtime-gated side adapter | SDA during steps `[0, 2)` |
| Prompt | Text-encoder hook | Ideogram 4.6 Magic Prompt adapter |

Krea 2's Fast is a fixed Euler/simple four-step direct-text kernel. Explore is a fixed
Euler/simple eight-step direct-text kernel that evaluates one shared sigma
schedule and activates SDA only for the first two steps. Explore excludes
creative LoRAs; Fast and Explore exclude tiled redraw, reference workflows, negative
guidance, seed variance, and prompt-adherence shaping until those combinations
are independently validated. The resolver rejects conflicts before model or
GPU work. Executors consume the plan and do not select models, schedulers,
steps, or fallbacks.

Conditioning ownership remains explicit; for Krea 2:

| Capability | Input | Resolved execution | Main exclusions |
| --- | --- | --- | --- |
| Direct text | Prompt | Profile/default model and selected semantic axes | None beyond the selected plan |
| Identity Edit | Subject plus optional scene | Identity protocol over a compatible non-tiled profile | Other reference protocols, tiled redraw |
| Depth Control | One managed image | Fast or fidelity depth protocol | Other reference protocols, Visual Relay, guidance shaping, tiled redraw |
| Style Reference | One or two ordered managed images, optionally one catalogued character and approved LoRAs | The model's declared style-reference schedule (Krea 2: the selected checkpoint and sampling schedule, retained stack then Ostris static adapter, 8 steps, CFG 1) | Unapproved/unregistered LoRAs, multiple characters, Fast/Explore, other references, guidance shaping, tiled redraw, ColorMatch |

Style Reference images are transient job-owned inputs. They are stored in the
existing managed-reference store and retained while a job is queued or running,
but never become recipe data. The request envelope uses schema 24 and the
generation manifest schema 20 (`metadata.SCHEMA_VERSION`); every enhancement carries direct model upscaling and DLSS5NR settings
(placement, conditioning, and finishing seed), disabled unless selected. The
submitted-job SQLite schema is version 2. Comparisons and the MCP
`imago_generate` tool remain direct-text-only; MCP reaches reference images
through workflow templates and edit sessions.

Service profiles include `fast`, `balanced`, `maximum-detail`, `visual-relay`,
and `visual-relay-4k`, plus one per non-default declared bundle.
A model's Fast or Explore workflow applies within compatible direct-text profiles.
A reference mode such as Krea 2 `identity` applies on any profile whose
stages it allows; the mode's declared settings turn off the ones it does not.

`finish.model-upscale` is an alternative to tiled redraw/SeedVR2/blend, using
Spandrel followed by an aspect-preserving Lanczos resize. `finish.dlss5` is
independent, with `enhancement.dlss5.position` selecting `final` (the default,
after cleanup, restoration and tonal balance) or `before-upscale`. Early placement runs on the
base image, before any tiled redraw, model upscale,
or SeedVR2/blend, including relay and image-conditioned generation. It preserves
the raw base intermediate and runs exactly once. The ordered execution plan and
image manifest record the placement. Missing placement defaults to `final`.
The MIT-licensed
DLSS5NR graph is ported locally and runs one image at a time. Style, intensity,
tone, structure, skin response, automatic mask, seed, and placement are recipe-owned and
exposed in Studio. Bright-natural defaults are 0 / 0.5 / 1.5 / 1 / -1 /
automatic / seed 0. The visible `model-upscale` preset only selects upscaling.
DLSS is an independent addon and is excluded from processing-preset matching,
while all its settings remain in recipes and request snapshots. Studio
preserves the addon when switching processing methods. Its weights stay outside
the package under `model-root/DLSS5NR`. Neither stage is enabled by default in
profiles or custom recipes.

### Validation and preflight

Validation is split so inexpensive errors fail first:

| Phase | Checks |
| --- | --- |
| Settings | types, ranges, choices, incompatible combinations |
| Models | enabled-stage checkpoint presence, readability, checkpoint structure |
| Device | CUDA/device capability and requested dtype/backend constraints |
| Output | writable state/source-output/job-output/idle-output/probe-output directories and service port |

Disabled stages do not require their models. ColorMatch requires tiled
redraw, blend requires SeedVR2, and model upscale excludes tiled redraw,
SeedVR2 and blend. Style Reference availability requires a model whose
descriptor declares the `style_reference` task, with the assets it names
installed (for Krea 2: the selected checkpoint, Ostris protocol adapter, a
Qwen checkpoint containing vision weights, and the image VAE). Character classification and non-character
`style_reference` capability flags are owned by validated server-side LoRA
collection manifests rather than request data, publishers, or path naming.
Compatibility is explicit per item so a future collection addition is not
authorized before its own evaluation. Every selected adapter is required during
model preflight. The policy rejects incompatible modes before GPU work and
preflight checks every resolved reference file. Exact width/height must be
supplied together, as multiples of the model's declared resolution multiple
and within its declared dimension, pixel and aspect limits.

## Queue and state architecture

### State directory contents

| Artifact | Purpose | Durability |
| --- | --- | --- |
| `.imago.lock` | Single process ownership | Held with `flock` |
| `.imago-source-queue.sqlite3` | Source file index and completion | SQLite WAL |
| `.imago-submitted-job-queue.sqlite3` | Submitted prompt jobs and results, plus comparison runs and reviews, workflow runs and edit sessions | SQLite WAL |
| `.imago-idle-job-queue.sqlite3` | Lowest-priority generated prompt jobs and results | SQLite WAL |
| `.imago-control-plane.sqlite3` | Authoritative SQLAlchemy Core control-plane database (SQLite default or PostgreSQL via `database-url`): image catalog, soft-delete trash, blob references, users, `(issuer, subject)` identities, server-side sessions, invitations, setup codes, personal access tokens, and audit events (`CONTROL_PLANE_SCHEMA_VERSION`) | SQLAlchemy Core (SQLite WAL or PostgreSQL) |
| `.imago-idle-generation.json` | Idle retry and generator ownership state | Atomic replace |
| `.imago-theme-progress.json` | Theme index and resolved seeds | Atomic replace |
| `recipes.json` | Immutable Original recipe, named recipes, and active default pointer | Atomic replace |
| `favorites.json` | Favorited catalog image IDs | Atomic replace |
| `workflow-templates.json` | Custom workflow templates | Atomic replace |
| `identity-references/` | Content-addressed managed images shared by reference-mode, workflow, region-redraw and edit-session jobs | Protected while queued/running |
| `thumbnails/` | Derived WebP cache | Disposable |

The databases open through `state.open_sqlite` (rows by name, a 30 s busy
wait, WAL with `synchronous=NORMAL`), and the JSON stores read and write
through `state.read_json_store` and `state.write_json_store`: a store that
cannot be read or carries another version raises instead of being treated as
empty. `imago --check-stores` opens every store read-only and names each one
this release would reject.

Deleting a gallery image renames it into `<root>/.trash/<deleted-ns>-<image-id>/`
at its original relative path, with a `.favorite` marker when it was a
favorite. The catalog walk skips dot-entries, so the entry leaves the gallery;
`/v1/trash` lists, previews, restores and purges entries, and entries older than
30 days are removed when the service starts and whenever the trash is listed.
Restoring renames the file back, so the image keeps its ID and modification
time. Each entry describes itself, so the trash keeps no separate store.

Source/theme, submitted-job, and generated idle images use separate configured
roots. All are deliberately outside operational state; deleting an image root
while the worker is idle does not reset queue completion. The roots must be
pairwise distinct and non-overlapping so every catalog record has one
unambiguous `source`, `job`, or `idle` namespace.

The runtime opens only canonical Imago queue names under `/data/imago/state`.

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

A model bundle (declared in `infra/models.yml`) consists of:

- a diffusion transformer;
- its text encoder and VAE, and optionally a separate decode VAE;
- zero or more LoRAs or managed adapters;

Finishing adds optional upscalers, SeedVR2 (DiT and VAE), restorers and
DLSS5NR, shared by every model.

Model paths are resolved below typed model-root folders:

```text
model-root/
  diffusion_models/
  text_encoders/
  vae/
  loras/
    _internal/
  controlnet/
  upscale_models/
  restoration_models/
  depth_anything/
  detection/
  segmentation/
  SEEDVR2/
  DLSS5NR/
```

Absolute checkpoint paths bypass the category prefix. Loaders instantiate large
models on the `meta` device, project accepted checkpoint prefixes, select
quantization policy, and assign converted tensors directly to their target
device.

### Primary model cache

Every backend subclasses `ComponentBackend` (`backends/component_backend.py`):
it declares `model_config(environment, plan)` and its runtime class, a
`BackendRuntime` that `new_runtime` builds with the backend's descriptor, and
the base keeps the runtime of the current model configuration, builds isolated
runtimes, records model switches and releases. The workflow reaches it only
through `resolve_backend(plan).runtime(...)`. A runtime is thin; a new
configuration replaces it while the components both share stay loaded, so a
switch reuses loaded weights, LoRAs and compiled graphs wherever they match.

MOSS SFT and its eight-step DMD variant have separate lazy runtime factories
and bundle identities. Their bundle components use the same typed model-root
layout and one shared `diffusion_models/moss_image/moss-image-sft/` base directory.
Selectable model IDs belong to the bundle catalog, not component filenames.
A bundle may also declare `loras` (a name under `loras/` and a strength) that a
configuration starting from it applies; the default bundle's become the default
profile's LoRAs. Every other declared bundle gets a base and service profile of
the same id: its own sampling preset (`BackendDescriptor.sampling_preset`) at
1 MP without enhancement. A canonical comparison renders each configuration
at its model's own preset; a sampling override (from the request or the LoRA's
evaluation contract) applies where that model's backend takes it, and CFG
always comes from the model. Tested combinations and robustness pairs are the
base model's (`BackendDescriptor.sampling_presets` and `robustness_pairs`).
The managed DMD adapter lives under `loras/_internal/` and remains an
unmerged FP32 side branch at strength 1. Neither MOSS variant accepts arbitrary
creative LoRAs or Krea latent/reference controls.

Every model part on the GPU is a `Component` in the shared
`ComponentCache` (`components.py`): diffusion DiTs, text encoders and VAEs,
SeedVR2, DLSS5NR, upscalers, restorers and the depth estimator. A component is
identified by owner, role, device, load options and the exact asset files, so
runtimes that name the same one share a single copy. Backends declare their
components and loaders on their `BackendRuntime` (a `ComponentRuntime`) and
own no cache code. Values derived from a part's weights (encoded prompts,
encoded reference images) live in role caches that empty when that part
leaves the GPU; the reference cache remembers each reference image on its
own, by content, so a reference an earlier render encoded is not encoded
again whatever it is combined with.

The residency manager measures loaded components and admits each render or
finishing stage against its exact components plus its estimated working set.
A render is admitted by `memory_admission.admit_render`; each finishing stage
by the admission its entry in `workflow._FINISHERS` declares (model files and
components, plus a working set that scales with its pixels where it does),
and the observed peak corrects the next estimate.
Under pressure it evicts by job need: components neither the remaining stages
nor the next job use go first (unneeded text encoders last among those), then
ones only the next job uses; within a tier it moves the fewest bytes. The next
job is the queued one when known, otherwise assumed to resemble the current.

Evicted components are parked in pinned host memory (`HOST_TIER`) and restored
from there before any disk load. Its budget follows `MemAvailable`, leaving a
reserve for everything else.
Components whose weights never change keep their host copy after a restore,
so the next eviction copies only buffers. After a service job, parked
components it used are prefetched into free GPU memory while outputs save.
`GET /v1/memory` reports residents, host memory and how requests were served.
The outer OOM handler releases every component.

Theme expansion and descriptions run on a `vision_language` model's text
encoder (`ComponentRuntime.expand_theme` and `analyze_images`) without
replacing the active diffusion backend: the active model's runtime when it is
one (Krea 2, Qwen-Image and Ideogram 4.6 all condition on Qwen3-VL, so its
encoder is already resident), else the provider's, the vision-language model
declaring an `expansion_prompt`. Themes expand with those instructions (for
Krea 2, Krea's official ones, recorded with their source in image metadata);
without them, theme mode is rejected. A description reports the encoder that
wrote it.

Weighted negative syntax is resolved before conditioning, only for models
whose descriptor declares `weighted_negative_prompt`; other models reject it. Negative-conditioning
guidance keeps positive and weighted-negative conditioning independent and
evaluates both per step without output-statistics normalization.

### Quantization boundary

Checkpoint parsing normalizes BF16/FP16, scaled FP8, and INT8 ConvRot formats
before model-specific loading. The backend layers are:

| Module | Responsibility |
| --- | --- |
| `quantization/__init__.py` | format classification, storage estimate, reservations, adapters |
| `quantization/marlin.py` | FP8 W8A16 packed linears and dequantization |
| `quantization/native_fp8.py` | native CUDA FP8 linears with dynamic activation quantization |
| `quantization/int8.py` | ConvRot metadata, conversion, and W8A8 kernel linears |
| `loaders.py` | per-model backend decision and strict state assignment |

Every DiT, SeedVR2's included, loads through the same path:
`loaders.parse_quantized_checkpoint`, `loaders.load_quantized_into` and
`loaders.finalize_dit_quantization`, which take BF16, FP8 and INT8
checkpoints alike.

`auto` conversion reservations are shared so simultaneously loading the DiT and
text encoder cannot both assume all free VRAM is available.

## Multi-backend integration

`imago.backends` provides `ModelBackend`, `BackendDescriptor`,
`RenderRequest`, `RenderSession`, and a lazy process-wide registry. Built-in
backend IDs are `krea2`, `moss_image`, `moss_image_dmd`, `z_image`,
`qwen_image` and `ideogram46`. No backend is special: the bundle marked
`default: true` in `infra/models.yml` is what a configuration renders with
until a recipe or request chooses another model.
Descriptor discovery does not construct model runtimes. The shared model bundle
catalog supplies backend identity and component paths; planning uses declared or
template metadata without requiring installed weights. Existence and compatibility
checks belong to preflight.

`WorkflowConfig` is the configuration boundary for TOML, recipes and jobs.
Rendering adapters consume typed `RenderInputs` (conditioning, workflow,
sampling, guidance and edit intent). Shared finishing is compiled to a typed
`StageGraph` with explicit image ports and dependencies. Studio reads a
versioned composer policy from the backend descriptor. Generic image editing
is available only when a backend declares reference modes for it. Arbitrary
graph editing is not exposed.

```mermaid
flowchart TB
    T[REST / MCP / CLI / batch] --> R[WorkflowConfig snapshot]
    R --> V[Validation and preflight]
    V --> P[ExecutionPlan with backend, bundle, guidance]
    REG[BackendRegistry] --> V
    REG --> C[Descriptors and bundle catalog]
    P --> RES[Memory admission and residency]
    RES --> B[Backend named by the plan]
    B --> F[Shared ordered finishing stages]
    F --> M[Manifest with backend identity and component hashes]
```

### Model library ownership and extension points

The default root is `/data/ComfyUI/models`; it is a configurable filesystem
location, not a runtime dependency on that application. Set `model-root` in TOML or
`IMAGO_MODEL_ROOT` to use a separate root such as `/data/imago/models`.
Provisioning and systemd use the configured path.

A backend declares `required_roles`, supported tasks and reference modes,
and a `ComposerPolicy` (steps, workflow choices,
sampling overrides and translated hint keys). Shared finish specs live in
`stages.py`, not in any backend's capability table. New adapters register their own
conditioning/denoise contracts and reuse shared finish specs. Unknown known
checkpoint architectures without a registered backend fail explicitly.

The API exposes typed render and finish graphs for diagnostics. They describe
external inputs, shared outputs, and explicit fan-in edges such as ColorMatch
(`source` + `redraw`) and blend (`base` + `seedvr2`). The Studio UI does not
render this diagram or expose graph editing.

`GET /v1/capabilities` returns model policies and typed finish ports.
`POST /v1/generation/validate` compiles the same job
request used by submission without persisting a job or loading models. A
`references` block names one of the model's reference modes (each descriptor
declares its modes: the task, the image roles with their counts, and any
strength, variants, source canvas, default prompt or alpha output); upload
images through `POST /v1/edit-references?kind=source|mask`. The managed store
retains edit geometry and alpha, protects queued/running inputs, and writes
each image's hash by role, with the mode, to output provenance.

### Backend seam

A backend registers a factory under its id. `resolve_backend(plan)` selects the
backend named by the plan's foundation. For a
single-pass render the workflow calls `backend.runtime(cfg, plan)`, then
`backend.prepare_render(runtime, RenderRequest(...))`, which encodes the
conditioning once and returns a `RenderSession`: `sample_latent(seed)` then
`decode(latent)` give a BHWC image in `[0, 1]`. Every built-in backend returns
the shared `RuntimeSession` (`backends/component_backend.py`), which forwards
to its runtime's `sample_latent(conditioning, seed=..., **sample_args)` and
`decode_vae(latent, **decode_args)` and applies diff snapback when the backend
passes a source; a backend only chooses those arguments. Finishing and
manifests stay in the workflow. A plan whose strategy is not `single-pass` (Krea 2's
`visual-relay` and `structure-control`) runs `backend.render_multipass(runtime,
RenderRequest(...))` on `backend.isolated_runtime`; it returns a
`MultipassRender` (base image, stage images, rendered prompt) and the workflow
applies the same non-diffusion finish. Settings only a model's runtime reads (Krea 2's grounding sizes, edit boosts and relay strengths) are `ModelSetting`s its descriptor declares: the shared configuration, CLI options, TOML keys, profiles and type validation are generated from the declarations, and the model reads them with `cfg.setting(name)` and checks their ranges. Hooks a model needs only for what its descriptor declares are optional
protocols in `backends/base.py`, and a contract test ties each to the
declaration: `validate_assets` (format checks beyond the shared completeness
check), `validate_lora` (models implementing `loras`), `edit_canvas_dimensions`
(reference modes with a source canvas), `validate_plan_assets` (assets beyond the bundle),
`generation_metadata` (model-specific manifest details) and `render_multipass`.
The Studio offers a model's reference modes, their variants and visual relay
only when `validation.conditioning_available` can plan them for that model and
those assets are present, so availability needs no per-model code.
Everything else is shared: GPU reservations come from the runtime's declared
components and the descriptor's `MemoryProfile`; image metadata records the
planned foundation; bundle completeness, LoRA support and installed-model
listing are checked in the registry; a redraw runs through
`refine_tiling.redraw`, which redraws each batch image on its own and spreads
the fewest overlapping tiles that cover a side evenly over it. Each frame goes
through `BackendRuntime.refine_frame`, one partial denoise of the frame by
`refine_tiling.refine_by_sampling` with the render's own denoiser; a runtime
overrides only `refine_sampler` or `refine_decode_args` when it samples or
decodes a frame its own way. Turbo quantizes through `int8.quantize_turbo`.

Every runtime samples through the shared `sampling.sample_items` loop, one
image per sampling run, and every model renders and redraws in the one grad
mode `backends.base.model_grad_mode` (compiled graphs guard on it). A denoiser
that carries state from one step to the next registers it with
`sampling.step_state` (Qwen-Image's cached prompt-prefix keys and values), so
a call that compiled new graphs can run again from the state it started
with.

Planning is equally backend-scoped: the descriptor declares its capability
contracts (`capabilities`) and its pure `render_compiler` returning
`CompiledRender`, and `planning.capabilities_for` reads them together with the
shared finishing contracts. A backend cannot
select another backend's conditioning or denoising contracts. The current plan
schema includes foundation backend/bundle identity and explicit guidance in
the fingerprint. Each backend's programs keep the schedules and adapter
lifecycles its contract declares (for example Krea 2's configured, Fast,
Explore, identity, style-reference, relay, and structure-control kernels).

All backends share the existing pixel finishing order, including model upscale,
SeedVR2, blend, cleanup, restoration, tonal balance, and DLSS5NR. DLSS still
runs exactly once at its selected `before-upscale` or `final` position, leaves
the raw base artifact intact, and retains its enhancement-cache-only OOM retry.
Tiled redraw and ColorMatch run for every model whose descriptor declares
them, through the shared redraw.

A session samples, guides and reports with the plan's denoise program
(`plan.render.denoise`: steps, sampler, scheduler, CFG), never the request's
values: a fixed workflow such as Krea 2 Fast replaces whatever the request
asked for, and image metadata records the program and the base render's
actual size. `RenderInputs` therefore carries no sampling fields.

Diff snapback (`snapback.py`) is a shared post-process: a backend that
declares the `snapback` toggle names the source its session restores with
`snapback.snapback_source` and applies `snapback.diff_snapback` to what it
decodes. Only Ideogram 4.6 declares it. Turning it on for another model
changes that model's edit outputs, and it can undo global restyles, so a
model adopts it only after a visual review of its edit modes.

Unmerged low-rank adapters ride on `quantization.AdapterHost`, shared by the
FP8, INT8 and compute-dtype adapted linears. INT8 merges its static adapters
into one GEMM pair; FP8 and adapted linears keep them separate so renders
with several LoRAs stay bit-identical to earlier releases (see
`docs/engineering/performance.md`).

### Layer ownership

| Layer | Owns | Must not own |
| --- | --- | --- |
| Transport (`http_api`, `mcp_server`, `cli`, `batch`) | parsing, auth boundary, error mapping | business rules, model knowledge |
| Configuration and validation | existing request snapshots, descriptor constraints and preflight | model loading |
| Planning (`planning.py`) | strategy, capability contracts, denoise program, guidance mode, fingerprint | tensors, model classes |
| Backend runtime (`backends/<id>*.py` or `backends/<id>/`) | model classes, latent format, conditioning, adapter key mapping, sampling protocol | queueing, persistence, HTTP |
| Residency | measured components, incoming memory budgets and eviction | request semantics |
| Finishing | shared pixel stages and the shared redraw | choosing the render backend |
| Persistence (`jobs`, `metadata`, `recipes`) | versioned records with backend identity | validation rules |
| Provisioning and catalog | bundles, assets, hashes, licenses, LoRA compatibility | runtime policy |
| Assistant | prompt expansion, description | diffusion conditioning |

### Backend regression coverage

`tests/backends/test_backends.py` exercises lazy registration, fake-backend rendering,
ordered finishing, admission, and OOM eviction without loading weights.
`tests/runtime/test_backend_planning.py` checks backend-scoped contracts and fingerprint
identity. Existing workflow, finishing, performance, and relay tests continue
to cover the main rendering paths. This integration does not introduce or claim
golden-image/GPU parity suites.

## Image-stage architecture

Stage implementations use semantic tensor boundaries:

- pipeline/model internals: mostly channel-first latent or image tensors;
- workflow stage outputs: `BHWC`, float, nominally in `[0, 1]`;
- PIL/output boundary: CPU byte images plus embedded metadata.

`image_ops.py` owns tensor/PIL conversion, Lanczos and interpolated resizing,
and generic tiled scaling. `tiling.py` holds what every tiled pass shares: tile
start rules, overlap fades, and the float32 weighted `Stitcher`. Its callers
are the tiled VAE decode (`vae_decode.py`), the tiled image models
(`upscale.apply_tiled_model`, which runs upscalers and 1x restorers and steps
down tile batch, stitch device and tile size after an out-of-memory error),
SeedVR2's VAE tiles, and the redraw tiles (`backends/refine_tiling.py`).
`image_output.py` owns destination resolution, collision handling, metadata
construction, encoding, fsync, and publication without overwriting.

Planning (`planning._finish`) and the workflow are the only modules that decide
stage ordering. Individual stages operate on explicit inputs and do not
discover or dispatch a graph.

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
unchanged images; an index at any other `GALLERY_INDEX_VERSION` is dropped and
rebuilt from the files. The filesystem remains authoritative: reconciliation still
walks configured roots, removes deleted records, and detects replacements.
An image that cannot be opened is logged once per file revision and left out,
so one bad file never breaks the gallery.
Before returning an existing record, it verifies device, inode, size,
mtime, ctime, root containment, and non-symlink status. Thumbnails include
source metadata in their cache key, so replacing an image invalidates prior
derivatives.

The local React interface is compiled into `backend/imago/web` and served by
the same Starlette + Uvicorn ASGI server as the JSON API. Same-origin delivery avoids a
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
claim, or source prompt indexing and dispatch; rows without an indexing
timestamp are not assigned a fabricated wait. Each stage sample is tagged with
its outcome, and render-time estimates read only stages that succeeded.
Model loads report actual cold loads, not cache hits; model switches are
recorded per backend.

Job `result.timings` records inclusive wall timings. For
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
| Interactive GPU work (region redraw, image description) | The request's thread, serialized with renders by the inference coordinator |
| MCP endpoint | Its own server thread, calling the HTTP API |
| Post-job prefetch of parked components | One short-lived daemon thread, under the inference coordinator |
| `torch.compile` workers | PyTorch-managed subprocesses |
| system service supervision | systemd |

Locks protect runtime status, image catalog records, and watcher buffers.
The submitted-job SQLite connection is shared under its own reentrant lock.
Generation itself is intentionally single-threaded at the workflow level:
every GPU task takes the workflow's inference coordinator, which lets a
waiting interactive request go before the next queued render.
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
/data/imago/
  runtime/
    bin/uv               application-local package manager
    current -> releases/release-a|release-b
    releases/
      release-a|release-b/
        .venv/           locked runtime environment
        backend/imago/   deployed source
          web/           prebuilt Imago Studio static bundle
  imago.toml             preserved installation config
  state/                 queue and API state, including comparison plans
  prompts/               default source root
  media/
    source/              source/theme images
    jobs/                submitted-job images
    idle/                lowest-priority generated images
    evaluations/         uncatalogued probe and benchmark evidence

/usr/local/libexec/imago-service
/etc/systemd/system/imago.service
/var/cache/imago/inductor/
```

The systemd preflight waits for `/data`, the model root, NVIDIA device nodes,
UVM, and a successful PyTorch CUDA initialization. The service runs as the
installing account (`IMAGO_SERVICE_USER` or the `sudo` caller), has read-only model access, writable application/cache paths, and a
single systemd restart policy.

The installer preserves shared config, state, cache, prompts, and outputs. It
builds the inactive release at its final path from `uv.lock`, validates the
effective config, and runs the staged release's `--check-stores`, so a store
it would reject fails the install while the old release keeps serving. It then
drains the running worker, atomically changes `current`, starts the service,
and waits for HTTP health. A failed deployment selects the
previous release and restores its configuration, the state-directory stores
that `imago.backup` lists (queues, recipes, favorites, workflow templates,
idle and theme progress), driver, and unit. The lock therefore upgrades PyTorch and every other dependency as
one reviewed release rather than mutating the active environment in place. A
fsynced transaction journal preserves rollback intent across an interrupted
installer or host; it names the installer by PID, boot ID and process start
time, so a PID reused after a reboot does not keep it live. The next invocation
restores the recorded snapshot before staging another release. Only a GPU
architecture change clears `/var/cache/imago/inductor`.

## External dependencies

Important dependency boundaries are:

- PyTorch/torchvision for tensor execution, CUDA, compilation, and image ops;
- transformers for Qwen3-VL configuration and tokenizer/model support;
- safetensors for strict checkpoint loading;
- spandrel for image upscaler architectures;
- diffusers and related libraries inside SeedVR2;
- `sgl-kernel` for Marlin FP8;
- `comfy-kitchen` for INT8 ConvRot operators;
- Starlette, Uvicorn, Pydantic v2, and `mcp` for the loopback ASGI HTTP/SSE
  API, OpenAPI 3.1 schemas, and first-party MCP server;
- watchfiles and pathspec for incremental source ingestion;
- Pillow, piexif, OpenCV, SciPy, and color-matcher for image and metadata stages;
- React 19, TanStack Query, and Zustand for the bundled local Studio interface;
  Vite, Tailwind CSS v4, and TypeScript are build-time frontend dependencies only.

## Verification architecture

CPU tests cover parsing, profiles, state machines, queue identity, image
operations, metadata, samplers, validation, API/UI delivery behavior, and
deployment rendering. Frontend unit tests cover request construction and
client behavior; TypeScript checking and the Vite production build verify the
bundled UI. GPU tests are guarded and exercise real model/stage integration
when the required device and checkpoints are present.

The optional `tools/seedvr2_reference.py` check compares fixed tensors against
the official SeedVR2 implementation. It is not a production dependency.
