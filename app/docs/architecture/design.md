# Imago design

[Documentation index](../README.md) | [Architecture](architecture.md) |
[Core flow](core-flow.md) | [Algorithms](../engineering/algorithms.md)

## Purpose

Imago is a standalone, GPU-resident image generation and enhancement
application. It owns the complete path from prompt ingestion through sampling
with any installed model family, optional editing and upscaling, image saving, resumable queue state,
and local operational visibility.

The design deliberately separates three concerns:

1. **Generation policy**: versioned profiles and explicit pixel-affecting
   overrides.
2. **Execution machinery**: model loading, conditioning, sampling, image
   stages, and caching.
3. **Operations**: prompt sources, durable state, output paths, logging, the
   loopback API, and systemd deployment.

This separation lets code evolve without silently changing an installed
service's selected pipeline or operational configuration.

## Goals

### Standalone execution

Production inference must not require an external graph runtime, workflow JSON,
or model conversion step. Imago loads original safetensors and upscaler
checkpoints directly and exposes a Python API, CLI, and persistent service.

### Semantic project-owned APIs

Project-owned modules and symbols describe their purpose: resolution,
conditioning, sampling, image operations, output, and upscaling. External names
are retained only where interoperability requires them:

- the `comfy-kitchen` package and `torch.ops.comfy_kitchen` operator namespace;
- the serialized `.comfy_quant` checkpoint metadata suffix;
- the installed `/data/ComfyUI/models` model-library path;
- legal attribution centralized in `THIRD_PARTY_NOTICES.md`.

### Reproducible, resumable batch generation

Every selected prompt must receive stable derived seeds. Completion advances
only after all output images have been saved. A crash may therefore repeat the
active prompt, but it must never mark incomplete work as finished.

### Explicit pixel-affecting policy

Pipeline defaults must be reviewable, versioned, and pinned. A code update must
not silently move an existing installation to a new profile revision.
Intentional deviations belong in `[pipeline-overrides]` and are included in
image metadata.

### Memory-aware performance

Imago should use resident models and compiled graphs when beneficial, while
choosing quantized backends according to actual device capability and available
memory. Optimizations that measurably change quality are not enabled merely
because they are faster.

### Fail-fast operation

Configuration type errors, invalid combinations, missing models, unsupported
devices, and unwritable paths are detected before expensive generation. Errors
are surfaced rather than converted into success-shaped fallbacks.

## Non-goals

- A general-purpose visual workflow editor.
- A public network inference API.
- Concurrent generation workers sharing one state directory or GPU model
  cache.
- Automatic model downloading or checkpoint rewriting.
- Bitwise equivalence across different PyTorch, CUDA, GPU, and kernel versions.
- Silent profile upgrades.

## Configuration ownership

Imago uses one external TOML file with two ownership domains.

| Domain | Examples | Owner |
| --- | --- | --- |
| Profile metadata | `config-schema`, `pipeline-profile`, `profile-revision` | User selects; code defines revisions |
| Profile values | models, sampler, resolution, stages, blend | Packaged profile |
| Pipeline overrides | `steps`, `width`, `run-seedvr2` | Explicit user deviation |
| Operational settings | sources, state, output, API, logging, `reference-mode` and `reference` | User installation |

Effective values are layered in a fixed order:

```mermaid
flowchart LR
    A[Application defaults] --> B[Pinned pipeline profile]
    B --> E[Pipeline overrides]
    E --> F[Operational settings]
    F --> G[Validated WorkflowConfig]
```

Operational keys are rejected inside `[pipeline-overrides]`. Conversely,
profile-owned keys in a schema-6 file are rejected at the top level. This makes
ownership visible and prevents a profile application from accidentally
rewriting paths, queue state, API settings, or logging.

Schema-6 profile metadata is mandatory. Applying a profile replaces managed
profile intent, creates a timestamped backup, writes through a temporary file,
validates the new file, and atomically replaces the original.

Reference images are keyed by the roles their reference mode declares (for
example Krea 2 `identity`'s required `subject` and optional `scene`) in
configuration, workflow state, and metadata. Positional reference aliases are
not accepted.

## Why profiles are versioned

A profile is a named, immutable revision of pixel-affecting defaults. Existing
files remain pinned until an operator explicitly applies a profile.
This provides:

- stable output intent across deployments;
- a reviewable diff before revision changes;
- reproducibility metadata with profile name and revision;
- one external configuration file rather than copied templates that drift;
- independent composition of a base profile and an enhancement preset.

The public profile set is:

| Profile | Policy |
| --- | --- |
| `fast@1` | 2048 base render without enhancement |
| `balanced@1` | 2048 base -> SeedVR2 4096 -> restored-reference blend |
| `maximum-detail@3` | 1.5 MP base -> 2x tiled redraw -> ColorMatch -> SeedVR2 4096 -> Nomos blend 0.4 |
| `visual-relay@1` | Two-pass visual relay of the default model without enhancement |
| `visual-relay-4k@1` | Visual relay -> SeedVR2 4096 -> blend |
| `<bundle id>@1` | Each other declared bundle's model at its own sampling preset, 1 MP, without enhancement |

Only the current revision of each profile is packaged: a file pinned to
another revision is rejected until the operator applies the profile again,
and the manifest's profile name and revision record what an image was made
with.

The default avoids tiled redraw. A service reference mode (for example Krea 2
`identity`) layers on any profile; the model's compiler rejects combinations
the mode does not support, such as identity with tiled redraw.

## Stage composition

Stages have explicit enable flags and stable ordering. A disabled stage is not
validated or loaded merely to satisfy an abstract graph.

```mermaid
flowchart LR
    P[Prompt] --> B[Base render]
    B --> D1{DLSS 5 before upscale}
    D1 --> U{tiled redraw}
    U -- enabled --> C{Color match}
    U -- disabled --> MU
    C --> MU{Model upscale}
    MU --> S{SeedVR2}
    S --> L{Final blend}
    L --> F{Final cleanup}
    F --> R{Restoration}
    R --> T{Tonal balance}
    T --> D2{DLSS 5 final}
    D2 --> O[Image output]
```

Model upscale is the alternative to tiled redraw, SeedVR2 and blend; DLSS 5
runs once, at one of its two positions. The finishing stages are declared
data (`workflow._FINISHERS`), so each stage's residency owners, memory
admission and out-of-memory advice live in one table.

The workflow stores every produced intermediate by semantic stage name. The
final result always points at the most recent enabled stage. This keeps
inspection and intermediate saving independent from a specific profile.
Final cleanup is an output-level option rather than an enhancement-preset
member: it runs after whichever enhancement path produced the image and before
optional restoration and tonal balancing, and remains disabled unless
explicitly requested.

## Input-mode design

The public CLI intentionally has a small control surface. Generation settings
live in TOML; CLI commands select an action.

### One-shot prompt

`--prompt` bypasses configured source and theme inputs but uses the same
effective generation settings.

### Source queue

Source mode is the production ingestion path for externally authored prompts.
Its design assumes source files are normally immutable after publication:

- filesystem events provide low-latency indexing;
- periodic reconciliation recovers missed events;
- SQLite stores file ranges and compact identities, not all prompt text;
- prompt text is reread from its source range only when needed;
- file identity and prompt occurrence preserve completion across common moves
  and line reordering.

### Theme queue

Theme mode expands a theme into a deterministic sequence of prompts with a
vision-language model's text encoder, the active model's when it has one, so
expansion does not replace the resident diffusion model. A compact JSON file stores the next index
and all resolved stage seeds. Each active recipe revision has its own entry;
the same theme, expansion system prompt, and recipe revision resume the same
sequence after restart.

## Reliability model

### Single process ownership

An advisory file lock under `state-dir` prevents two renderers from mutating
the same queue and progress files.

### At-least-once active work

The durability boundary is saved output:

1. Generate every image in the batch.
2. Save all required files atomically.
3. Commit source completion in SQLite, advance theme progress atomically, or
   record submitted-job success.

If generation, saving, or completion persistence fails, the prompt remains
pending. A submitted job interrupted in `running` state is requeued at startup.
This intentionally favors duplicate output after abrupt failure over lost work.

### Atomic files

Configuration updates, JSON stores, and thumbnails use temporary files
followed by an atomic rename. Images are written to a temporary file and
published under a free name with a hard link, so a save never replaces an
existing image; a save that fails removes the files it already wrote. Partial
files are not treated as completed artifacts.

### Deployment rollback

The installer builds the inactive release slot from the locked dependency
graph and validates it, including a read-only check that it can open every
store in the state directory, before stopping the running service. On
release-to-release upgrades, the running worker finishes and commits its active
item without claiming another; an atomic symlink then selects the staged
release. Failed startup or health checks select the previous release and
restore its configuration, queue checkpoints, service driver, and systemd
unit. A durable transaction journal makes the next installer invocation
perform the same restoration after a process interruption or host failure.

## Service and API trust boundary

The HTTP API exposes health, status, parameterized job submission/status and
recent-job pagination, recipes, persistent comparison plans, workflow
templates and runs, edit sessions, region detection and redraw, output
catalog, downloads, thumbnails, embedded generation data, and deletion. The
bundled browser UI is a static same-origin client of those routes, and the
MCP endpoint is another client of them. Request threads may validate and
atomically snapshot a job batch into the submitted-job queue but never call
the generation workflow; the main worker remains the only workflow caller.
Interactive region redraws and image descriptions run on the request thread,
serialized with the worker's renders.

Comparison cases hold prompt, browser-safe seed, and dimensions constant
across variants. A suite compares up to eight configurations, each a model
and a LoRA stack, each sampling at its model's own preset unless the request
overrides it; a sweep varies one adapter's strength or isolates its trigger.
Enhancement is fixed to base-only and output to WebP. Curated bilingual prompt suites are category-specific.
The planner records strict configuration-difference metadata. Suites default to
A/B warning behavior when multiple variables change; callers may
set `strict_attribution: true` to require exactly one pixel-affecting
configuration difference at preview and submission time. Difference counting
is causal: every added or removed LoRA and every shared-LoRA strength change is
one variable, any relative-order change among shared adapters is one
`lora-order` variable, and a checkpoint change is one variable. Order metadata
contains only the shared adapters, so membership and ordering remain distinct.
Profiles publish their valid scenarios and deterministic Quick recommendations;
required LoRA prompt concepts are compiled into both built-in and custom sweep
prompts. Trigger isolation remains a sweep and separates adapter presence from
trigger presence with off, on-without-trigger, and on-with-trigger variants.
Suite seed batches preserve the original first-batch case IDs and seeds.
The visual-content profile includes a `people=none` clockwork and red-plum
still life so object count and mechanical preservation can regress independently
of faces, hands, anatomy, or other human-content behavior.
Completed plans remain immutable: management may rename the display title,
hydrate a new planner from the stored settings, or delete one terminal plan
with its exact output tree. Active plans are never pruned; retention removes
the oldest terminal plan and WebP tree after 200 retained runs.
Adult-only aesthetic, anatomy, erotic, explicit, partnered, group, and bondage
templates require explicit opt-in and use nested protocol budgets rather than
being appended wholesale. Purpose-specific LoRAs select specialized profiles,
while multi-LoRA runs deterministically combine every member profile and
applicable prompt contract. Plans share one SQLite transaction with their submitted jobs rather than
duplicating job lifecycle, and completed paths resolve through the normal image
catalog. Missing or deleted outputs are reported as missing rather than as
successful results.

Comparison plans use schema 3 (`COMPARISON_STORE_VERSION`); the store rejects any other version. Mutable human review is isolated from immutable plans in a revisioned
`comparison_reviews` table. Review updates validate retained case and variant
IDs and use optimistic revisions. Paired cases accept only A/B/same decisions;
unpaired sweep cases accept only a preferred variant, so the two review modes
cannot produce ambiguous records. Deletion removes both records. JSON and
Markdown exports combine the reconciled run snapshot with blind A/B/same case
decisions, defect tags, notes, and overall candidate/hold/reject disposition.
Review summaries add reviewed/completed/remaining case counts, A/B/same counts,
per-tag defect totals, and severe hard-failure totals. Severe tags are anatomy,
artifacts, content loss, identity, prompt adherence, and trigger leakage. Both
the stored review and its derived summary are included in exports.

There is no TLS, so the server accepts only numeric loopback addresses. Remote
access must cross an independently authenticated local proxy or
operating-system boundary. The one credential Imago checks itself is a personal
access token: any request whose Authorization header carries an `imago_pat_`
token must present exactly one live token, and a read-only token may only read.
This lets a proxy admit scripts to `/v1/*` by that header without its own
sign-in, while every other request still depends on the proxy. Tokens are
managed only from a request without a token, so a leaked token cannot mint
more. Static responses use a restrictive content
security policy, deny framing, and do not load third-party fonts, scripts, or
services; the interface typefaces are vendored into the bundle and served from
`/assets/`.

The interface loads images in three deliberate steps to keep transfers small:
gallery tiles request 256 or 512 px cached WebP thumbnails through `srcset`,
opening an image renders the cached 512 px frame immediately and fetches a
1024 px WebP preview, and the original file is transferred only for an explicit
full-resolution view or download.

The catalog treats `media-dir/source`, `media-dir/jobs`, and `media-dir/idle`
as untrusted mutable storage. Probe and benchmark evidence lives under
`media-dir/evaluations` and is intentionally outside the catalog:

- symlinks, hidden files, incomplete files, and unsupported formats are
  excluded;
- resolved files must remain below the configured root;
- cached inode and timestamp data are revalidated before use;
- thumbnail cache data stays under `state-dir`, not among original outputs;
- an image that cannot be opened is skipped, not fatal to the gallery.
- a delete renames the image into a `.trash` entry inside its own root, so it
  leaves the gallery but can be restored for 30 days.

Requests cannot replace any output root. Jobs may select only a normalized
relative `output.subdir` below `media-dir/jobs`; traversal and absolute paths
are rejected before persistence and output resolution rechecks containment
before every save. Source, submitted-job, and idle roots are distinct managed
subdirectories. Catalog IDs include the source/job/idle namespace and the path
within that subdirectory.

Job generation overrides are an explicit API allowlist rather than arbitrary
TOML keys. Type/range validation runs before insertion, model values are
filename IDs under the configured diffusion-model directory, and the resulting
pixel-affecting workflow configuration is stored with the request. Operational
settings, model roots, devices, state paths, output policy, and API settings
remain server-owned and are resolved when the worker claims the job.

During deployment, a phase- and PID-bearing marker makes every mutating API
request return 503 throughout worker drain and new-process health checking.
Only a live `drain` phase stops workers from claiming another item; the
`starting` phase allows the new worker to initialize but not process work
before the transaction commits. The stopped service's state stores (the job
and source databases, WAL-checkpointed, and the JSON stores) are copied into
the deployment backup; rollback restores them before the previous binary
starts. A persistent transaction journal keeps
the API read-only and workers paused if the installer disappears, while a
stale volatile marker alone does not block work.

## Model and backend policy

Model paths are resolved under typed model-root subdirectories unless already
absolute. The loaders reject unexpected checkpoint keys and missing required
weights.

Quantization selection follows two principles:

1. Serialized format detection is independent for the DiT and text encoder.
2. `auto` selects a supported backend using conversion-memory reservations so
   concurrent model decisions cannot claim the same free VRAM.

Compute-dtype weights receive merged LoRA deltas. Packed FP8 and INT8 weights
retain compute-dtype low-rank side adapters rather than requantizing the delta.

## Reproducibility contract

Each final and optional intermediate image contains:

- A1111-compatible text parameters;
- a versioned `imago.generation` JSON manifest.

The manifest records profile provenance, prompt data, model identifiers, LoRAs,
resolved seeds, base dimensions, sampler and scheduler, edit controls, stage
settings, output format, and software versions. Absolute model paths are
reduced to filenames to avoid exposing machine-local layout.

This is an identification and replay contract, not a claim of cross-platform
bitwise stability. Reproduction also requires the same checkpoint bytes,
software stack, kernels, and compatible hardware.

## Performance principles

- Keep model components cached process-wide, and park evicted ones in pinned
  host memory rather than reloading them from disk.
- Compile repeated transformer blocks instead of entire shape-variable
  workflows, with one compiled copy per block layout so a graph never depends
  on what the process compiled before.
- Reuse the systemd-managed Inductor cache across process restarts.
- Keep cuDNN's heuristic algorithm choice so a seed renders identically across restarts.
- Use tiled operations where full-frame memory would be unsafe.
- Synchronize CUDA around measured stages so timings represent completed GPU
  work.
- Prefer measured end-to-end improvements; reject faster microbenchmarks that
  regress full-pipeline speed or output quality.

## Extension rules

### Adding a stage

1. Give the stage a semantic module and configuration namespace.
2. Define its position and input/output tensor layout: a finishing stage is
   declared in `stages.FINISH_SPECS`, ordered in `planning._finish`, and
   given its residency owners, memory admission and out-of-memory advice in
   `workflow._FINISHERS`.
3. Validate settings and resources only when enabled.
4. Add progress reporting, synchronized timing, and out-of-memory context.
5. Store its output in the stage map.
6. Add its pixel-affecting settings to the generation manifest.
7. Decide whether the setting is profile-owned or operational.
8. Add CPU tests and a guarded GPU integration test where appropriate.

### Adding a profile revision

1. Bump the revision; never change a packaged revision's values in place.
2. Document the pixel-affecting difference.
3. Verify effective-config rendering and the output of `--apply-profile`.
4. Check that `--keep-pipeline-overrides` keeps existing overrides valid.
5. Do not make deployment apply the new revision to existing installations
   implicitly.

### Adding a quantized format

1. Detect it from checkpoint structure or declared metadata.
2. Normalize format parsing before loader-specific projection.
3. Estimate converted storage and participate in shared reservations.
4. Preserve strict key and scale validation.
5. Define LoRA behavior for packed weights.
6. Record the selected backend in metadata.

## Key decisions

| Decision | Reason | Consequence |
| --- | --- | --- |
| One TOML plus code-defined profiles | Avoid copied-template drift | Profile revisions ship with code |
| Reference modes as typed inputs | Orthogonal to enhancement stages | No combinatorial profile names |
| Area-based base resolution | Predictable pixel count and VRAM | Exact width/height remains an override |
| SQLite source index | Large queues need incremental state | State schema is explicitly versioned |
| Filesystem output catalog | Output files are the product | The SQLite gallery index is a disposable accelerator, rebuilt from the files |
| Loopback-only API | No authentication or TLS | Remote use requires a trusted proxy |
| Personal access tokens checked by Imago | Scripts have no browser session for the proxy to sign in | The proxy admits `imago_pat_` bearer requests to `/v1/*`; Imago verifies every one |
| Delete moves images to a per-root trash | A bulk delete of the wrong selection must be recoverable | Trashed files keep disk space for 30 days; restore keeps the image ID |
| At-least-once active prompt | Never skip unfinished work | A crash can repeat the active prompt |
| Strict checkpoint loading | Detect incompatible files early | Community variants need explicit support |
| Compatibility names only at boundaries | Keep internal design semantic | Some external strings cannot be renamed |
| No readers for older stored formats | Shims and migrations accumulate and hide drift | A format change resets the job queues: queued jobs are exported and resubmitted, completed jobs are dropped |
