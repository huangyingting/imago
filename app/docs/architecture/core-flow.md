# Imago core flow

[Documentation index](../README.md) | [Design](design.md) |
[Architecture](architecture.md) | [Algorithms](../engineering/algorithms.md)

## End-to-end overview

Imago resolves one validated workflow configuration into an immutable
execution plan, selects an input mode, and serially turns each prompt into one
or more saved images.

```mermaid
flowchart TD
    A[Process start] --> B[Parse public CLI]
    B --> C{Management command?}
    C -- yes --> D[Inspect or atomically update config]
    C -- no --> E[Load TOML and resolve profile]
    E --> F[Build and validate WorkflowConfig]
    F --> G[Acquire state lock]
    G --> H{Service mode?}
    H -- yes --> I[Start loopback API]
    H -- no --> J[Select input mode]
    I --> J
    J --> K{Prompt, source, or theme}
    K -- prompt --> L[Run once]
    K -- source --> M[Run durable source queue]
    K -- theme --> N[Run resumable theme sequence]
    L --> O[Workflow]
    M --> O
    N --> O
    O --> P[Save images and execution-plan provenance]
    P --> Q[Commit completion]
```

## Startup and action selection

`main()` first parses the public CLI.

Management actions return without initializing models:

- list or show profiles;
- generate a configuration template;
- show effective configuration;
- apply the latest revision of a profile;
- back up or restore configuration and durable state;
- check, without writing, that this release can open every store in the
  state directory (`--check-stores`), or whether the running source service
  has drained;
- reset selected completion state.

For generation, the process:

1. Requires `--config FILE`.
2. Parses TOML with strict known-key validation.
3. Resolves the pinned profile and pipeline overrides.
4. Resolves random seeds once for the process.
5. Constructs `WorkflowConfig`.
6. Validates settings and input-mode requirements.
7. Acquires the state-directory lock.
8. Starts the loopback API when service mode applies.
9. Enters prompt, source, or theme processing.

## Configuration resolution flow

```mermaid
sequenceDiagram
    participant CLI as Public CLI
    participant C as config.py
    participant P as profiles.py
    participant A as Internal parser
    participant V as validation.py

    CLI->>C: load_config(path, canonical keys)
    C->>P: resolve_profile(name, revision)
    P-->>C: packaged pixel-affecting values
    C->>C: overlay pipeline-overrides
    C->>C: overlay top-level operational values
    C-->>A: destination-keyed settings
    A-->>CLI: argparse namespace
    CLI->>V: validate WorkflowConfig
    V-->>CLI: valid or explicit error
```

Unknown keys, nested tables, and misplaced profile-owned
settings fail before model loading.

## One-shot prompt flow

`imago --config FILE --prompt TEXT` ignores configured source and theme
blocks. It still uses the selected profile, model settings, seeds, output
format, and metadata behavior.

```mermaid
sequenceDiagram
    participant U as User
    participant C as CLI
    participant W as Workflow
    participant O as Output

    U->>C: --config FILE --prompt TEXT
    C->>C: resolve and preflight config
    C->>W: run_workflow(prompt config)
    W-->>C: final image, stages, timings
    W->>O: save final and optional intermediates
    O-->>C: durable paths
    C-->>U: print paths
```

If saving is disabled, the Python result still contains the image. Source and
theme modes reject saving-disabled operation because completion could not be
made durable.

## Source queue flow

### Initial indexing

1. Normalize include and exclude source patterns.
2. Derive a source identity from normalized patterns.
3. Open or create the schema-versioned SQLite database.
4. Start the filesystem watcher when reconciliation is not zero.
5. Reconcile current file metadata and index new/changed content.
6. Report total, completed, and pending counts.

A prompt file the index cannot read, or whose `imago-profile` directive is
malformed or names a profile this release lacks, is skipped rather than
stopping the service: its prompts stay inactive until the file is fixed, and
the runtime status lists it under `invalid_source_files`.

### Prompt execution

```mermaid
sequenceDiagram
    participant W as SourceWatcher
    participant Q as SourceQueue
    participant C as CLI worker
    participant G as Workflow
    participant S as Image saver

    W-->>Q: coalesced changed paths
    Q->>Q: update file and prompt index
    C->>Q: next_pending()
    Q-->>C: verified prompt and durable ID
    C->>C: derive per-prompt stage seeds
    C->>G: run_workflow(derived config)
    G->>S: save batch atomically
    S-->>C: output paths
    C->>Q: mark(prompt)
    Q->>Q: SQLite completion transaction
```

The seed offset is a stable 63-bit value derived from the prompt's durable
identity. It is added modulo each stage's seed range:

- base and tiled redraw: unsigned 64-bit;
- SeedVR2: unsigned 32-bit.

Prompt completion is committed only after all batch paths exist. On error,
runtime status becomes degraded and the prompt remains pending.

### Event and reconciliation loop

The main worker processes at most one prompt before checking for changed paths.
This prevents a large existing backlog from starving newly published source
files. A periodic full reconciliation repairs missed events. If the watcher
fails, the process logs the failure and keeps operating with periodic
reconciliation.

Before each source prompt, the worker atomically claims the oldest submitted
job, if any. A submission wakes an idle watcher immediately. Submission during
generation does not interrupt that GPU call; it runs after the active prompt
and before the next source prompt. Full reconciliation checks for submitted
work between files and yields without marking unscanned files stale.

With `reconcile-interval = 0`, source mode performs one reconciliation,
consumes the current queue, and exits. Service mode requires a positive
interval.

## Theme flow

Theme mode expands each indexed item with the resident vision-language text encoder before
running the image workflow.

```mermaid
sequenceDiagram
    participant P as ThemeProgress
    participant C as CLI worker
    participant Q as Vision-language encoder
    participant W as Workflow
    participant O as Image saver

    C->>P: load theme entry and resolved seeds
    P-->>C: next_index and stage seeds
    loop until prompt-count or interrupted
        C->>C: claim submitted job first, if present
        C->>C: prompt_seed = base_seed + index
        C->>Q: expand theme and system prompt
        Q-->>C: expanded image prompt
        C->>W: run_workflow(index-derived seeds)
        W->>O: save batch atomically
        O-->>C: output paths
        C->>P: mark_completed(index)
        P->>P: atomic JSON replacement
    end
```

`prompt-count = 0` means unbounded. A positive count is a resumable target for
each active recipe revision. Changing the default recipe switches to that
revision's sequence between theme items. After a finite service-mode theme
reaches its target, the generation worker becomes idle while the API remains
available and wakes for submitted jobs.

The image manifest includes the original theme, expansion index, prompt seed,
expanded prompt, expansion system prompt, and whether the packaged system
prompt was used.

## Workflow flow

The workflow is stage-oriented rather than graph-oriented. Before any GPU
operation, `resolve_execution_plan` compiles the configuration into one
immutable `ExecutionPlan`. Each stage receives explicit inputs from that plan
and returns an image tensor; the executor does not reinterpret semantic modes.

```mermaid
flowchart TD
    I[WorkflowConfig] --> R[resolve_execution_plan]
    R --> P[Immutable execution plan]
    P --> S{Render strategy}
    S -- single-pass --> B[Prepare session, sample and decode the base]
    S -- multi-pass --> MP[Backend render_multipass]
    S -- promotion --> PB[Load the saved draft base]
    B --> D1{DLSS 5 before upscale?}
    MP --> D1
    PB --> D1
    D1 --> U{Tiled redraw in plan?}
    U -- yes --> UI[Redrawn image]
    U -- no --> CUR[Current image]
    UI --> C{ColorMatch in plan?}
    C -- yes --> CM[Color-matched image]
    C -- no --> CUR
    CM --> CUR
    CUR --> FIN[Planned finishing stages in table order]
    FIN --> M[Manifest per batch and stage]
    M --> O[Atomic output]
```

The finishing stages after ColorMatch run in one fixed order: model upscale,
SeedVR2, blend, cleanup, restoration, tonal balance, and DLSS 5 at its
`final` position. `planning._finish` lists the enabled ones, `stages.py`
joins them into the plan's typed stage graph, and
`workflow._run_nondiffusion_enhancements` walks that graph. A declared table,
`workflow._FINISHERS`, holds what the workflow, residency and memory
admission know about each stage: its timing and output name, the residency
owners of its models, its memory admission, its out-of-memory advice and the
progress line announced when the plan leaves it out. Before each stage runs,
its weights and estimated working set are admitted on the GPU; resident
components are evicted only as far as the estimate requires. A stage that
still runs out of memory releases the diffusion runtimes and retries once.
Cleanup and tonal balance run on the GPU like the model stages.

Multi-pass renders (Krea 2's `visual-relay` and `structure-control`) skip
tiled redraw and ColorMatch. A promotion finishes a saved draft base without
sampling it again; only a redraw on another model may redraw it.

The denoise program owns one sampler, scheduler, CFG, step count, and contiguous
half-open phases covering the complete schedule. Krea 2's Fast resolves to a
four-step distillation program. Its Explore resolves to eight steps with SDA
active in `[0, 2)` and inactive in `[2, 8)`; both phases use the same
precomputed sigma schedule. Runtime adapter gates are shared device scalars and
are reset before and after every sample, including exceptional exits.

Every model samples a batch one image at a time through the shared
`sampling.sample_items` loop: image `i` draws its noise from its own seed
(`sampling.item_seed`), so each image equals the single render of that seed.

Color matching is designed to follow tiled redraw: it transfers color from the base
reference to the current upscaled image. Final blend is executed only when
SeedVR2 also runs because it blends a restored conventional-upscale reference
into the SeedVR2 result.

### Default profile

`balanced@1` runs:

1. Resolve a 4 Mi-pixel square base, exactly `2048 x 2048`.
2. Stable-deduplicate the ordered per-LoRA trigger buckets, prepend them to the
   untouched user prompt, and encode that effective positive prompt. When
   guidance is enabled, encode the independent weighted negative-conditioning
   branch.
3. Sample and decode the base image.
4. Run SeedVR2 at a 4096 target with a 4096 long-edge cap.
5. Model-upscale the base reference, resize it to SeedVR2 dimensions, optionally
   apply the 1x refiner, and blend at factor `0.4`.
6. Optionally apply edge-aware final cleanup; it is disabled by default.
7. Optionally apply neutral tonal balance.
8. Return and optionally save the 4096-class final image plus metadata. Encoding
   format and quality are operational settings, not profile values.

Tiled redraw and standalone color matching are disabled in this profile.

A service reference mode keeps the same post-processing flow. For example,
`balanced@1` with Krea 2's `identity` reference mode replaces the base
stage's ER-SDE/beta sampling and LoRAs with what the mode declares: Euler/simple, no LoRAs, the bundled identity
adapter, 512 px grounding, and neutral reference boost. The service selects it
with `reference-mode = "identity"` and `reference = ["subject=..."]`; a
`scene=...` reference is conditioned before the subject, as the mode declares.

`maximum-detail@3` keeps the default model's tuned base sampler (Krea 2:
ER-SDE/beta) but uses the
source workflow's 1.5 MP resolution budget. It runs 2x tiled redraw,
ColorMatch, SeedVR2 with a 4096 long-edge cap, and the active Nomos blend at
factor `0.4`. In normal mode that final node retains 60% of the SeedVR2 image
and mixes in 40% of the conventional upscale. The source workflow's
SkinContrast node is bypassed, so its downstream factor-0.2 self-blend is a
no-op and is not part of this profile. The `tiled-redraw` enhancement preset
(revision 2) uses the same path through ColorMatch and stops before SeedVR2.
Only the current revision of each profile and preset is packaged. Krea 2's
`identity` mode turns tiled redraw and ColorMatch off, because the redraw path
does not carry clean reference latents, edit RoPE frames, attention boosts,
or per-tile reference masks.

### Stage bookkeeping

The result stores each produced stage under a semantic key. Progress callbacks
and synchronized timings use the same stage boundaries. If an enabled stage
raises CUDA out-of-memory, the workflow wraps it with stage name, batch size,
base resolution, and the stage's own advice from `_FINISHERS`, so the operator
receives actionable context.

## Model lifecycle

```mermaid
flowchart TD
    A[ExecutionPlan foundation] --> B[resolve_backend and backend.runtime]
    B --> C[model_config: the runtime's model configuration]
    C --> D{Current runtime for it?}
    D -- yes --> E[Reuse the runtime]
    D -- no --> F[New BackendRuntime; shared components stay loaded]
    E --> G[Admit the runtime's components and working set]
    F --> G
    G --> H[Parts load lazily from the component cache]
    H --> I{Parked in host memory?}
    I -- yes --> J[Copy back to the GPU]
    I -- no --> K[Load from disk: classify BF16, FP8 or INT8, apply adapters by lifecycle, finalize packed linears, compile repeated blocks]
```

Every model part is a `Component` keyed by owner, role, device, load options
and asset files, so a configuration change reloads only the parts that
differ. Except on MOSS, the DiT loads on a worker thread while the prompt
and references encode. Finishing models (upscalers, restorers, SeedVR2, DLSS5NR) are
components too, loaded only when their stages run and admitted like any
other.

## Reference-mode flow

A reference mode changes conditioning and base sampling, not queue
semantics. Krea 2's `identity` mode, for example:

1. Validates the required subject, optional scene, and optional subject mask
   against the roles the mode declares.
2. Adds the bundled identity adapter as a static protocol adapter.
3. Fits references to the target geometry.
4. Encodes image grounding with Qwen3-VL.
5. Encodes clean reference latents with the VAE, each image remembered in the
   runtime's reference cache by its content.
6. Constructs edit-aware RoPE frame IDs and optional reference attention bias.
7. Samples the base image with the sampling the mode declares.
8. Continues through enabled post-processing stages.

## Output flow

For each selected stage and each batch item:

1. Build a shared run manifest from effective pixel-affecting settings.
2. Add image-specific stage, batch index, dimensions, and format.
3. Resolve subdirectory and filename placeholders.
4. Convert the `BHWC` float tensor to a PIL image.
5. Encode A1111 parameters and the JSON manifest.
6. Save to a temporary file in the target directory and fsync it.
7. Publish it under the first free name with a hard link, which never
   replaces an existing file, so concurrent savers each get their own name.

```mermaid
flowchart LR
    T[BHWC float tensor] --> P[PIL image]
    C[WorkflowConfig] --> G[Generation manifest]
    G --> E[PNG text or EXIF]
    P --> E
    E --> X[Temporary encoded file]
    X --> S[fsync]
    S --> R[Hard-link publish under a free name]
```

When `save-intermediates` is enabled, each stage is saved with the same
metadata rules. A save is whole or not at all: if any file fails, the files
that save already wrote are removed. Source/theme completion still waits for
every required output.

## Service request flow

The HTTP thread reads runtime status and output files, or validates and durably
queues a parameterized job. It never calls `run_workflow()`. Interactive
requests (region redraw and image description) run their GPU work on the
request thread, serialized with the worker's renders by the workflow's
inference coordinator, which lets a waiting interactive request go before the
next queued render starts.

```mermaid
flowchart TD
    R[Loopback request] --> V{Route and input valid?}
    V -- no --> E[Structured JSON error]
    V -- yes --> H{Endpoint}
    H -->|health or status| S[RuntimeStatus snapshot]
    H -->|normalize overrides and snapshot config| Q[(Submitted-job SQLite FIFO)]
    H -->|job status| Q
    I[(Idle-job SQLite FIFO)] -->|claim only after foreground drains| W
    H -->|list or get| C[Filesystem catalog]
    H -->|thumbnail| T[Validated cached derivative]
    H -->|generation data| M[Embedded manifest reader]
    H -->|delete| D[Remove image and thumbnails]
    H -->|region redraw or describe| G[Interactive GPU work]
    Q -->|wake and claim in main thread| W[Generation workflow]
```

The catalog reconciles all three configured output roots on demand. Image IDs
hash the `source`, `job`, or `idle` origin together with the relative path, so
equal paths in different roots remain distinct. An image that cannot be
opened is logged once and skipped; the rest of the gallery keeps working.

Comparison runs, workflow runs and edit sessions queue their jobs through
`RunStore.submit`: the jobs and the run record commit in one transaction of
the submitted-job database, so neither exists without the other.

A region redraw (`POST /v1/regions/redraw`) crops each requested region,
upscales it, redraws it with the shared refine (or an instruction or identity
reference mode), and blends it back. The result is cached as a preview that
later rounds can redraw again; saving it writes a `region_redraw` manifest
whose `rounds` list every round's regions, oldest first.

The scheduler checks the submitted FIFO before each source/theme item. It lets
the current render finish, drains queued submitted jobs in arrival order, and
then resumes configured work. Submitted jobs snapshot prompt text and use the
allowlisted request parameters over the service configuration. The complete
pixel-affecting render configuration, including the concrete seed, is
snapshotted at submission so retries do not drift after a restart or TOML
generation-setting edit. Server-owned runtime paths and output policy are
resolved from the current service configuration when work is claimed, so a
changed `media-dir` remains inside the active catalog. An optional safe
relative subdirectory is appended below the job root. Their state transitions are
`queued -> running -> succeeded|failed`; startup changes stale `running` rows
back to `queued`.

Built-in wildcard generation persists at most one item in a separate idle-job
SQLite FIFO. The worker claims that lane only after submitted and source/theme
work are empty. A render already using the GPU finishes safely, then any newly
arrived foreground work runs before another idle item. Idle images use the
separate `media-dir/system/idle` directory and never enter submitted-job history.

## Shutdown and failure flow

- In service mode, the first `SIGINT` or `SIGTERM` drains the worker: the active
  render finishes and commits its queue state, but no new item is claimed. A
  second signal forces the normal interruption path.
- Outside service mode, `SIGINT` leaves the active prompt pending and exits
  with code 130.
- Expected configuration, state, device, filesystem, and database errors are
  logged and return code 1.
- A stage-specific CUDA OOM reports the stage and relevant dimensions.
- A normal submitted-job failure is stored on the job and the service remains
  ready. Source CUDA OOM retries durably after 60, 120, and 240 seconds; only
  exhaustion rejects the prompt. Other source prompts can run while cooling down,
  and idle generation does not displace a cooling source prompt.
- The HTTP status changes to degraded on fatal active prompt failure.
- Context managers stop the API, watcher, database, and lock.
- systemd restarts transient service failures according to its bounded policy.
- A failed deployment health check atomically selects the previous release and
  restores its config, service assets, and the state-directory stores
  (queues, recipes, favorites, workflow templates, idle and theme progress).

## Observability

Progress strings identify model loading and each image stage. In service mode
they are also exposed as the current status stage. Logging can write to stderr
and a 10 MiB rotating file with five backups.

The workflow result provides stage timings. The API provides uptime, current
source/theme/submitted item, source queue counts, last outputs, last error, and
durable per-job status. Saved manifests provide the durable record of what
produced each image.
