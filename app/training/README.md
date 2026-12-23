# Character LoKR training

This component automates reproducible character LoKR training without
coupling it to the live imago service. It trains adapters for any model family
whose descriptor declares a **training profile**; today that is Krea 2.

The pipeline itself names no model family. It holds the trainer drivers (how
to install, run, resume, and verify Fizgig and OneTrainer) and reads every
family fact from the family's profile: training models, pinned toolkit and
trainer checkouts, trainer recipes and configuration templates, the adapter
format, and defaults for new projects and evaluation.

Every project names its family in `[project].family` and its trainer in
`[training].backend`. `pipeline.py init` takes `--family` (default: the only
family with a training profile) and `--backend` (default: the first trainer
the profile declares).

Training dependencies stay in each tool's virtual environment and are not
added to the inference service.

## Model families

A family's profile is the `training` field of its `BackendDescriptor`, written
in its contract module (`backend/imago/backends/<id>_contract.py`) with the
types in `backend/imago/backends/training.py`. The training scripts run under
the system or Fizgig Python, where `imago` and torch may not import, so they
read the profiles as JSON: `python -m imago.bundles --write` publishes every
profile in `backend/imago/model_bundles.json` under `training`, keyed by
family, next to the bundle catalog (`--check` and the bundle tests fail while
it is stale). A profile declares:

| Field | Meaning |
|---|---|
| `resolution` | Native training size: dataset buckets, previews, and evaluation renders |
| `assets` | Model files training loads, by `[models]` key: a component role of the family's first declared bundle (pinned by `infra/models.yml`) or a pinned Hugging Face file that no bundle ships |
| `toolkit` | The pinned Fizgig checkout that prepares and captions every dataset |
| `captioner` | The toolkit's caption backend and the asset it loads |
| `adapter` | The trained LoRA format (one of the descriptor's `lora_formats`; the pipeline verifies `lokr`), its targets, and its module key prefix |
| `trainers` | Each supported trainer: `fizgig` (architecture, scripts, asset roles, flow shift, module count, recipe defaults) or `onetrainer` (pinned fork, preset, dependencies, Diffusers base snapshot, configuration and concept templates, resume keys, adapter metadata, defaults) |
| `sample_prompts` | Preview and evaluation prompts for new projects |
| `minimum_free_vram_gib`, `evaluation_strength` | GPU headroom and the LoRA strength checkpoints are evaluated at |

In a trainer's configuration template, a string `"$name"` is the project's
value of `name` (paths, epochs, backups, seeds); every other value is the
recipe and reaches the trainer exactly as declared. The descriptor rejects a
profile whose adapter its own LoRA validation would reject.

To train a new family, declare its profile on its descriptor, run
`python -m imago.bundles --write`, and initialize a project with
`--family <id>`. A family without a profile is rejected with the list of
families that support training. Supporting a trainer the pipeline does not yet
drive, or an adapter format other than LoKR, needs a new driver here.

### Krea 2

New Krea 2 projects use a pinned
[OneTrainer fork](https://github.com/ifmylove2011/OneTrainer) and the public
GirlsLike-Krea2 recipe: factor 24 decomposed LoKr, vec trick, INT_W8A8,
BF16, `NEG_SQUARE`, Automagic3, constant `3e-4` LR, 1024 buckets, batch 1, and
31 epochs. Fizgig prepares datasets and captions with the FP8 Qwen3-VL text
encoder; it is also available as a training backend (`--backend fizgig`).

Pinned revisions:

- OneTrainer GirlsLike compatibility fork:
  `0bba10c8c7cc795fade3e0c7492b9937f36b7152`
- Fizgig: `f320f2b301904114b4b7ebac8ff3ac068c079f01`
- Krea-2-Raw Diffusers snapshot:
  `6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603`

OneTrainer's three missing editable dependencies are cloned separately at
pinned revisions during setup:

- Diffusers `1ffa4236a48af8d1d2eaeed6c84027af19acfc39`
- MGDS `3a6994ad18a490acc4f3876658167525b7d88da7`
- Muon `f90a42b28e00b8d9d2d05865fe90d9f39abcbcbd`

Fizgig training uses the single-file RAW DiT, Turbo LoRA (previews), and FP8
text encoder from `Comfy-Org/Krea-2`, and the VAE of the first declared Krea 2
bundle.

## Boundaries

Use images you own or have permission to use, and obtain consent before
training a real person's identity. Do not use the result for impersonation,
fraud, harassment, or misleading identity claims.

The pipeline does not stop imago, erase queued jobs, or publish a resulting
identity into Studio. It refuses to begin GPU work while `imago.service` is
active or when configured free VRAM is unavailable. Stop inference deliberately
only after its queue is safe, then run training. Publication remains a separate
review decision because it requires licensing, trigger, sensitivity, and
catalog metadata.

For a dedicated training host, set
`[training].manage_inference_service = true`. Installing or resuming the
training unit then disables and stops `imago.service`, preventing both
services from racing after a reboot. A verified training completion, explicit
pause, or uninstall re-enables Imago; failed training retries keep the GPU
reserved for recovery.

## What is automated

1. Pin and install Fizgig plus the selected trainer in isolated checkouts, at
   the revisions the family's profile declares.
2. Optionally fetch the pinned training models the family's profile declares
   for the selected backend, including the caption model.
3. Normalize consented raw images without modifying them; screen quality,
   exact/near duplicates, face count, and identity consistency; then balance
   portrait, half-body, and full-body coverage.
4. Generate an auditable JSON report and labelled contact sheet.
5. Generate missing captions with the profile's captioner and prepend the
   character trigger.
6. Validate image count, duplicate bytes and basenames, image decoding, caption
   coverage, trigger coverage, pinned model size/SHA-256, trainer revision, and
   free VRAM.
7. Generate either OneTrainer's JSON concept/config files from the profile's
   templates or Fizgig's dataset TOML.
8. Train the selected LoKR recipe with complete optimizer backups.
9. Verify the final tensor layout, finite values, metadata, pinned trainer
   identity, and the profile's module/factor/alpha contract.
10. Write a run journal, exact command plan, logs, and artifact SHA-256 report.
11. Optionally run as a project-scoped systemd service that starts on boot,
    resumes the newest contract-compatible state after a crash or power loss,
    and exits without retraining after a verified completion.

## Automatic drop-folder queue

For unattended operation, install the generic queue once and then drop one
folder per character into `/data/imago/training/inbox/`. No project config is
required inside the folder:

```text
inbox/
  new-character/
    portrait-01.jpg
    portrait-01.txt       optional existing caption
    portrait-02.png
    ...
    .ready                optional: declare a slow copy complete immediately
```

Without `.ready`, the queue waits until the folder has been unchanged for 120
seconds. This prevents training from starting on a partially copied dataset.
Adding `.ready` is useful for large network copies: create it only after every
image and caption has arrived.

Existing, non-empty same-basename `.txt` captions are reused and never sent to
the captioner for replacement. The queue only prepends its generated synthetic trigger
when the caption does not already begin with it. Images without a usable
sidecar are captioned automatically. Every task records the input caption
counts in its durable job state.

Create and review the host-level configuration:

```bash
sudo python3 app/training/auto_queue.py init-config \
  --output /data/imago/training/auto-queue.toml \
  --user "$(id -un)"
```

`init-config` takes `--family` when more than one family has a training
profile. Then install the queue:

```bash
sudo python3 app/training/queue_service.py install \
  --config /data/imago/training/auto-queue.toml \
  --python /usr/bin/python3.12 \
  --start
```

The default contract:

- creates a content-addressed project of the evaluation bundle's model family
  and a deterministic synthetic trigger;
- selects up to 30 suitable images from at most 500 inputs;
- reuses existing captions and generates only missing captions;
- runs the family's pinned OneTrainer recipe for the configured epoch count
  (`queue.epochs`, the profile's default: 31 for Krea 2);
- retains the latest **eight** complete optimizer checkpoints (the profile's
  default `queue.rolling_backup_count`);
- stops Imago only while captioning, training, or evaluating on the GPU;
- resumes the latest validated checkpoint after a service or machine restart;
- evaluates the retained checkpoints with four fixed prompts at seed `424242`,
  at the family's training resolution and evaluation strength;
- ranks identity using ArcFace similarity to the selected training-set
  identity centroid, with consistency and face-coverage penalties;
- writes `output/<job>-recommended.safetensors`,
  `evaluation/EVALUATION.md`, `evaluation/evaluation-report.json`, and
  `evaluation/checkpoint-comparison.jpg`;
- removes the completed job's optimizer backups, OneTrainer cache, and
  non-winning adapters after the recommendation and report are durably
  published, leaving only `<job>-recommended.safetensors`;
- removes temporary copies from the inference model directory and restores
  Imago after success or a reported failure.

Automatic identity scores are useful for repeatable checkpoint selection, but
they do not measure every kind of prompt drift or aesthetic artifact. Review
the generated comparison sheet before publishing a real-person adapter.

Checkpoint evaluation defaults to `/data/imago/runtime/current/.venv/bin/imago`.
The queue preserves this symlink path so later evaluations follow the active
inference release after a deployment, without restarting the training queue.
For an existing config pinned to a release slot, update
`evaluation.imago_executable` to this path.

Evaluation renders with the diffusion model, text encoder and VAE of the
declared bundle named by `evaluation.bundle`, from the model library
that `evaluation.imago_config` (the Imago service configuration) sets as
`model-root`. Sampling settings come from that model's preset in the release.
The bundle's family must declare a training profile with a OneTrainer
trainer; its projects train that family.

Inspect the queue without changing it:

```bash
python3 app/training/auto_queue.py status \
  --config /data/imago/training/auto-queue.toml

sudo systemctl status imago-training.service
sudo journalctl -u imago-training.service -f
```

Each input content fingerprint is processed once. If files are added or
changed, the new fingerprint becomes a separate isolated job instead of
silently mutating a completed training contract. Failed jobs retain an
explicit error and retry after five minutes. Only supported images and their
matching `.txt` files are imported; scripts or other files in the drop folder
are never executed or copied.

## First run

Create a project. Use a synthetic trigger that is not an ordinary word or a
real name:

```bash
python3 app/training/pipeline.py init \
  --name my-character \
  --trigger ohwx_character \
  --family krea2 \
  --backend onetrainer \
  --workspace /data/imago/training/my-character
```

Put consented, unedited source images in
`/data/imago/training/my-character/raw/`. Supply more than the 30-image target
when possible so the selector has alternatives. Varied backgrounds, clothing,
angles, expressions, lighting, and camera distances remain valuable. Images do
not need a common aspect ratio. Do not burn a name, trigger, or other label into
the training image.

Review `training.toml`, `caption-instruction.txt`, and
`sample-prompts.txt`. The shortest complete workflow is:

```bash
python3 app/training/pipeline.py all \
  --config /data/imago/training/my-character/training.toml \
  --download-models
```

`all` installs the pinned tools, reuses or downloads the training models,
prepares `raw/` into a managed `images/` dataset, captions the selection,
caches it where supported, trains, and verifies the final adapter. Raw images
are never edited, renamed, or deleted.

OneTrainer requires the complete Diffusers-format base model directory set by
`onetrainer.base_model` (Krea-2-Raw for Krea 2); the single-file DiT in
`[models]` is not a substitute. `fetch-models` downloads the pinned snapshot
there and only the caption model into the shared model directory. Existing
valid files there are reused. The Fizgig backend uses and SHA-256 verifies
every single-file model the profile declares (for Krea 2: RAW DiT, VAE, text
encoder, and the Turbo LoRA for previews).

### Prepare and review before using the GPU

Preparation uses InsightFace and OpenCV through Fizgig's CPU environment. It is
safe to run while `imago.service` is active:

```bash
python3 app/training/pipeline.py setup \
  --config /data/imago/training/my-character/training.toml

python3 app/training/pipeline.py prepare \
  --config /data/imago/training/my-character/training.toml \
  --cpu-only
```

Review:

- `generated/preparation-contact-sheet.jpg` for identity and framing;
- `generated/preparation-report.json` for every selection, rejection reason,
  quality metric, identity similarity, source hash, and output hash.

The selector corrects EXIF orientation, converts to RGB, limits the longest
edge, rejects poor exposure or blur, removes exact and conservative 256-bit
dHash near-duplicates, requires one sufficiently large face, keeps the largest
consistent ArcFace identity cluster, and fills framing quotas. It can derive up
to four portrait crops from accepted wider shots when portrait coverage is
short. Derived files are recorded explicitly in the report.

Rerunning is idempotent: a source/config fingerprint and selected-output hashes
avoid repeated face analysis when nothing changed. Publication uses the report
as an atomic manifest: a new content-addressed generation is complete before
the manifest changes, and only paths owned by an earlier manifest can be
pruned. The fingerprint also includes the preparation helper, pinned Fizgig
revision, and SHA-256 identities of the local InsightFace `buffalo_l` model
files. A similarly named user file is never treated as owned. To deliberately
reanalyze unchanged input:

```bash
python3 app/training/pipeline.py prepare \
  --config /data/imago/training/my-character/training.toml \
  --cpu-only \
  --force
```

Omit `--cpu-only` to generate missing captions immediately after CPU
selection. That caption stage is GPU-gated and refuses to compete with the live
production service. CPU preparation remains complete if the later GPU
preflight is blocked.

Inspect the exact commands and automatically selected epoch count:

```bash
python3 app/training/pipeline.py plan \
  --config /data/imago/training/my-character/training.toml
```

Run the entire caption/cache/train/verify pipeline:

```bash
python3 app/training/pipeline.py run \
  --config /data/imago/training/my-character/training.toml
```

Do not bypass the free-VRAM guard just to run beside production inference.
`--allow-busy-gpu` exists for a machine whose other GPU allocations were
measured and intentionally accepted, not as an OOM workaround or a routine way
to ignore the production-service guard.

## Captions

Missing `.txt` sidecars for selected managed images are generated
automatically. Existing captions are preserved when an output image remains
unchanged. This command needs only the profile's pinned caption model (the
Qwen3-VL text encoder for Krea 2), not the trainer's other models. To
regenerate all captions:

```bash
python3 app/training/pipeline.py caption \
  --config /data/imago/training/my-character/training.toml \
  --overwrite
```

Every caption should start with the trigger and describe separable facts:
framing, viewpoint, expression, hairstyle, clothing, pose, setting, and light.
Descriptions prevent those attributes from being absorbed into the identity.
Review generated captions before an expensive run. In particular, correct
front/profile mismatches and remove guessed personal attributes.

For OneTrainer, every non-empty line in a multi-line `.txt` caption must begin
with the trigger because OneTrainer may choose any line as the sample prompt.
For Fizgig training, caption changes require text-cache regeneration and image
changes require latent regeneration. The orchestrator records source and
caption SHA-256 values and invalidates only affected cache entries.

## Preparation controls

The `[preparation]` table in `training.toml` controls selection. Defaults are:

| Setting | Default | Purpose |
|---|---:|---|
| `target_images` | 30 | Managed images selected for training |
| dataset `minimum_images` | 12 | Fail rather than train a weak tiny set |
| `maximum_source_images` | 500 | Bound CPU work and accidental directory scans |
| `maximum_source_pixels` | 64 million | Reject oversized inputs before full decode |
| `minimum_edge` / `maximum_edge` | 512 / 2048 | Reject tiny sources and normalize oversized ones |
| `minimum_blur` | 60 | Laplacian-variance sharpness floor |
| luminance range | 25–235 | Reject severe under/overexposure |
| `maximum_clipped_fraction` | 0.35 | Reject heavily clipped shadows/highlights |
| `minimum_detection_score` | 0.45 | Reject uncertain face detections |
| `minimum_face_edge` | 40 px | Still permit usable full-body faces |
| `minimum_identity_similarity` | 0.30 | ArcFace cluster/medoid inclusion floor |
| `maximum_perceptual_distance` | 4 / 256 bits | Conservative near-duplicate cutoff |
| framing shares | 25% / 40% / 35% | Portrait / half-body / full-body targets |

Threshold failures are not silently relaxed. Add better raw sources or adjust
a documented setting after reviewing the report. Face detection intentionally
rejects group images; images where the identity is fully hidden are unsuitable
for this automated path.

### Manually curated datasets

To retain full manual control, set `preparation.enabled = false`, put curated
images and same-basename captions directly in `images/`, and use `run` as
before. Do not mix manual image files with an enabled raw workflow: the
orchestrator rejects mixed datasets rather than train silently on an
unreviewed union. Disabling preparation never deletes manual files.
Configurations created before the `[preparation]` table existed remain manual
by default. When preparation is enabled, an empty or unavailable `raw/`
directory is always an error; the pipeline never falls back to stale prepared
files.

Manual filenames must use an extension recognized exactly by pinned Fizgig:
lowercase `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, or `.avif` is recommended
(the all-uppercase equivalents are also accepted). Mixed-case suffixes such as
`.Jpg` and optional `.jxl` files are rejected rather than silently omitted by
the trainer.

## Training recipes

Each family's profile fixes its recipes. For Krea 2, the default OneTrainer
configuration reproduces the public GirlsLike-Krea2 recipe:

| Setting | Default | Reason |
|---|---:|---|
| Resolution | 1024 x 1024 area buckets | Preserve face and full-body detail |
| LoKr | dim/alpha 100000, factor 24, vec trick | GirlsLike compatibility |
| Epochs | 31 | Public GirlsLike recipe |
| LR / scheduler | `3e-4` / constant | Public GirlsLike recipe |
| Optimizer | Automagic3, fused backward | Per-parameter adaptive optimizer |
| Timestep distribution | `NEG_SQUARE` | Fork-specific GirlsLike setting |
| Model / train dtype | INT_W8A8 / BF16 | H100-friendly memory profile |
| Batch / accumulation | 1 / 1 | Fused backward requires accumulation 1 |
| Backup | every epoch and before save, rolling | Recover after reboot while bounding disk use |

`generated/onetrainer-config.json` and
`generated/onetrainer-concepts.json` are regenerated from `training.toml`.
The pipeline invokes the profile's pinned preset
(`training_presets/krea2_lokr_xxx_am_full24.json` for Krea 2) and overlays
all recipe-critical values. This is a compatibility fork, not OneTrainer's
official main branch; official OneTrainer does not currently provide this
fork's `NEG_SQUARE` and Automagic3 combination.

The factor, LR, optimizer, precision, epoch-selection, EMA, and compilation
knobs in `[training]` configure Fizgig and are not silently substituted into
this fixed OneTrainer recipe. Only shared controls
such as `seed` and `minimum_free_vram_gib` apply to both backends.

Set `training.backend = "fizgig"` to use Krea 2's factor-8 full-matrix recipe.
That backend targets about 1200 image presentations, selects 20-60
epochs, uses adaptive `5e-5..1e-4` LR, EMA 0.98, per-image loss handling,
cached latents/text, and matched previews. Factor 8 produces an adapter around
400 MB in Fizgig measurements.

The Fizgig backend selects epochs as:

```text
ceil(target_image_steps / image_presentations_per_epoch)
```

clamped to the configured minimum and maximum. Per-epoch checkpoints and
previews are intentionally retained so the visually best epoch can be chosen
instead of assuming the final epoch is best.

Fizgig can auto-recaption images whose per-image loss is repeatedly stuck, but
that feature intentionally rewrites caption sidecars during training. It is
therefore disabled by default. Enable `training.auto_recaption = true` only
after reviewing the initial captions and accepting those controlled mutations.

## Pause, resume, and inspect

For a direct Fizgig run, request a graceful pause with:

```bash
python3 app/training/pipeline.py pause \
  --config /data/imago/training/my-character/training.toml
```

Resume the newest complete state:

```bash
python3 app/training/pipeline.py run \
  --config /data/imago/training/my-character/training.toml \
  --resume-latest
```

Each resumable state carries a pipeline contract covering the configuration,
prepared image and caption hashes, cache inputs, model revisions/checksums,
preview prompts, orchestrator implementation, and pinned Fizgig revision.
`--resume-latest` refuses a state whose contract differs from the current run.

OneTrainer pauses via `SIGINT`, not a pause file. When it receives `SIGINT`,
`backup_before_save` writes LoKr, optimizer, progress, and config state before
exiting. Use the systemd pause command below for OneTrainer. On restart, the
orchestrator scans all backup directories, skips partial/corrupt newer ones,
loads the optimizer with the pinned OneTrainer Python, checks the saved recipe
and concepts, then explicitly passes the validated backup path. It never uses
OneTrainer's unsafe name-only `continue_last_backup` selection.

OneTrainer uses `rolling_backup = true` with a configurable
`rolling_backup_count` (eight by default), so excess epoch backups are pruned
instead of accumulating every optimizer snapshot. Keeping several complete
generations allows recovery when power loss interrupts the newest write. Every
validation also enforces
`[training].minimum_free_disk_gib` (40 GiB by default) on the workspace
filesystem before GPU work starts. Put the workspace, model snapshot, cache,
backup, and output on a persistent volume with enough headroom; do not place
them on a small root filesystem.

## Run as a Linux service

The service entry point is idempotent. It starts normally when no state exists,
passes the newest validated backend-specific state after an interruption, and
treats a checksum-verified final artifact as complete instead of starting a
second training run. Incomplete or recipe-mismatched states are never used.

Install one service per character after creating and reviewing its
`training.toml`. The installer renders absolute repository, Python, config, and
mount paths into a project-specific unit, so the repository does not need to
live under `/opt`:

```bash
sudo python3 app/training/service.py install \
  --config /data/imago/training/my-character/training.toml \
  --user "$(id -un)" \
  --python /usr/bin/python3 \
  --start
```

This creates and enables
`imago-training-my-character.service`. The workspace, model directory,
trainer checkout, configuration, caches, and output must be on storage that
survives replacement or reboot of the GPU machine. The generated unit waits
for those mounts and networking, retries a failed process after five minutes,
and starts again during boot. A hard interruption may lose the current epoch,
but the previous complete optimizer/RNG/EMA state remains resumable.

Inspect the service and follow its journal:

```bash
sudo python3 app/training/service.py status \
  --config /data/imago/training/my-character/training.toml

sudo python3 app/training/service.py logs \
  --config /data/imago/training/my-character/training.toml
```

Request a graceful persistent pause:

```bash
sudo python3 app/training/service.py pause \
  --config /data/imago/training/my-character/training.toml
```

The pause command disables boot autostart first. For OneTrainer it stops the
unit with `SIGINT` and allows up to 30 minutes for the final backup; the wrapper
forwards that signal to the trainer. For Fizgig it requests an epoch-boundary
pause without killing the trainer. After the unit becomes inactive, resume and
re-enable boot recovery with:

```bash
sudo python3 app/training/service.py resume \
  --config /data/imago/training/my-character/training.toml
```

An abrupt power loss can lose progress since the previous complete backup, but
the service will skip any partial backup and resume the newest complete one.
Remove the unit only when the run and its service are no longer needed:

```bash
sudo python3 app/training/service.py uninstall \
  --config /data/imago/training/my-character/training.toml
```

For diagnostics without systemd, the exact service entry point is:

```bash
python3 app/training/pipeline.py service \
  --config /data/imago/training/my-character/training.toml
```

Show dataset, GPU, journal, state, and artifact status:

```bash
python3 app/training/pipeline.py status \
  --config /data/imago/training/my-character/training.toml
```

Re-run only final compatibility verification:

```bash
python3 app/training/pipeline.py verify \
  --config /data/imago/training/my-character/training.toml
```

Outputs are under the project workspace:

```text
raw/                          immutable user-supplied source images
images/                       managed normalized images and .txt captions
cache/                        reusable VAE and text caches
output/                       final LoKR and Fizgig states/previews
onetrainer/backup/            OneTrainer LoKr/optimizer/progress backups
onetrainer/tensorboard/       OneTrainer training metrics
generated/training-config.toml current-run start configuration snapshot
generated/preparation-report.json selections, rejections, metrics, and hashes
generated/preparation-contact-sheet.jpg visual audit of the selected dataset
generated/preparation-contact-sheet-<hash>.jpg manifest-owned audit generation
generated/preparation-source-manifest.json raw snapshot bound to the run
generated/dataset.toml        generated Fizgig dataset contract
generated/onetrainer-config.json generated OneTrainer training overrides
generated/onetrainer-concepts.json generated OneTrainer concept definition
generated/run-plan.json       exact commands and computed epochs
generated/pipeline-state.json stage journal
generated/model-verification.json pinned model identities and SHA-256 values
generated/artifact-report.json final size, SHA-256, module and shape report
logs/                         caption, cache, training, model and setup logs
```

The final adapter is `output/<project-name>.safetensors`. It is verified
against the profile: its module count and key prefix, finite weights, and the
trainer's metadata. For Krea 2, OneTrainer output is 256 `diffusion_model.*`
LoKr groups with BF16-finite weights, alpha 100000, factor 24, the complete
GirlsLike recipe metadata, and the pinned fork revision; Fizgig output keeps
its stricter 264-group full-matrix, unit-alpha, base-shape contract.
