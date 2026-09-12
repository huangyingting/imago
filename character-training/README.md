# Krea 2 character LoKR training

This component automates a reproducible character LoKR run without coupling
training to the live krea2pipe service. It uses a pinned
[Fizgig](https://github.com/shootthesound/Fizgig) headless backend because that
trainer:

- trains the Krea 2 **RAW** 12.9B single-stream MMDiT;
- supports full-matrix LyCORIS LoKR;
- writes `diffusion_model.*.lokr_w1/lokr_w2` tensors that krea2pipe already
  loads;
- exposes Qwen3-VL captioning, reusable latent/text caches, per-image loss
  monitoring, adaptive learning rate, EMA, previews, and resumable state.

The pinned revision is
`f320f2b301904114b4b7ebac8ff3ac068c079f01` (2026-09-09). Training dependencies
live in Fizgig's own virtual environment and are not added to the inference
service.

## Boundaries

Use images you own or have permission to use, and obtain consent before
training a real person's identity. Do not use the result for impersonation,
fraud, harassment, or misleading identity claims.

The pipeline does not stop krea2pipe, erase queued jobs, or publish a resulting
identity into Studio. It refuses to begin GPU work while `krea2pipe.service` is
active or when configured free VRAM is unavailable. Stop inference deliberately
only after its queue is safe, then run training. Publication remains a separate
review decision because it requires licensing, trigger, sensitivity, and
catalog metadata.

## What is automated

1. Pin and install the trainer in an isolated checkout.
2. Optionally fetch the Krea 2 RAW DiT, Turbo LoRA, VAE, and Qwen3-VL text
   encoder.
3. Normalize consented raw images without modifying them; screen quality,
   exact/near duplicates, face count, and identity consistency; then balance
   portrait, half-body, and full-body coverage.
4. Generate an auditable JSON report and labelled contact sheet.
5. Generate missing captions with Qwen3-VL and prepend the character trigger.
6. Validate image count, duplicate bytes and basenames, image decoding, caption
   coverage, trigger coverage, pinned model size/SHA-256, trainer revision, and
   free VRAM.
7. Generate Fizgig's dataset TOML.
8. Cache VAE latents and text embeddings, reusing valid existing caches.
9. Train full-matrix LoKR with per-epoch adapters and resumable optimizer/RNG
   state, per-image loss handling, adaptive LR, EMA, and matched previews.
10. Verify all 264 final tensor pairs, unit alpha, finite values, ComfyUI names,
   and every Kronecker product shape against the RAW base checkpoint.
11. Write a run journal, exact command plan, logs, and artifact SHA-256 report.

## First run

Create a project. Use a synthetic trigger that is not an ordinary word or a
real name:

```bash
python3 character-training/pipeline.py init \
  --name my-character \
  --trigger ohwx_character \
  --workspace /data/krea2-training/my-character
```

Put consented, unedited source images in
`/data/krea2-training/my-character/raw/`. Supply more than the 30-image target
when possible so the selector has alternatives. Varied backgrounds, clothing,
angles, expressions, lighting, and camera distances remain valuable. Images do
not need a common aspect ratio. Do not burn a name, trigger, or other label into
the training image.

Review `training.toml`, `caption-instruction.txt`, and
`sample-prompts.txt`. The shortest complete workflow is:

```bash
python3 character-training/pipeline.py all \
  --config /data/krea2-training/my-character/training.toml \
  --download-models
```

`all` installs the pinned backend, reuses or downloads the model bundle,
prepares `raw/` into a managed `images/` dataset, captions the selection,
caches it, trains, and verifies the final adapter. Raw images are never edited,
renamed, or deleted.

The model bundle is roughly 30 GiB (32 GB decimal). Existing valid files in the
shared `/data/krea2-training/models` directory are reused. Every fetch and
training preflight hashes each required file against its pinned Hugging Face
LFS object, so same-size corruption cannot be hidden by restored timestamps.

### Prepare and review before using the GPU

Preparation uses InsightFace and OpenCV through Fizgig's CPU environment. It is
safe to run while `krea2pipe.service` is active:

```bash
python3 character-training/pipeline.py setup \
  --config /data/krea2-training/my-character/training.toml

python3 character-training/pipeline.py prepare \
  --config /data/krea2-training/my-character/training.toml \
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
python3 character-training/pipeline.py prepare \
  --config /data/krea2-training/my-character/training.toml \
  --cpu-only \
  --force
```

Omit `--cpu-only` to generate missing Qwen captions immediately after CPU
selection. That caption stage is GPU-gated and refuses to compete with the live
production service. CPU preparation remains complete if the later GPU
preflight is blocked.

Inspect the exact commands and automatically selected epoch count:

```bash
python3 character-training/pipeline.py plan \
  --config /data/krea2-training/my-character/training.toml
```

Run the entire caption/cache/train/verify pipeline:

```bash
python3 character-training/pipeline.py run \
  --config /data/krea2-training/my-character/training.toml
```

Do not bypass the free-VRAM guard just to run beside production inference.
`--allow-busy-gpu` exists for a machine whose other GPU allocations were
measured and intentionally accepted, not as an OOM workaround or a routine way
to ignore the production-service guard.

## Captions

Missing `.txt` sidecars for selected managed images are generated
automatically. Existing captions are preserved when an output image remains
unchanged. This command needs only the pinned Qwen3-VL text encoder, not the RAW
DiT, VAE, or Turbo LoRA. To regenerate all captions:

```bash
python3 character-training/pipeline.py caption \
  --config /data/krea2-training/my-character/training.toml \
  --overwrite
```

Every caption should start with the trigger and describe separable facts:
framing, viewpoint, expression, hairstyle, clothing, pose, setting, and light.
Descriptions prevent those attributes from being absorbed into the identity.
Review generated captions before an expensive run. In particular, correct
front/profile mismatches and remove guessed personal attributes.

Caption changes require text-cache regeneration; image changes require latent
regeneration. Fizgig's own `--skip_existing` check only compares filenames and
resolution, so the orchestrator also records source and caption SHA-256 values.
It deletes only the affected cache entries before calling both cache stages;
unchanged entries remain reusable.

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

## Training recipe

The generated configuration targets an A100-class worker:

| Setting | Default | Reason |
|---|---:|---|
| Resolution | 1024 x 1024 area buckets | Preserve face and full-body detail |
| LoKR factor | 8 | Fizgig's validated high-likeness default |
| Image presentations | about 1200 | Converted to 20-60 epochs from dataset size |
| LR | `5e-5` | Current Krea 2 LoKR recommendation |
| Adaptive LR | `5e-5..1e-4` | Controlled range instead of LoRA's higher ceiling |
| EMA | `0.98` | Stabilize late-epoch likeness |
| Base precision | dynamic fp8 | Accurate enough and memory-efficient |
| Batch size | 1 | Required for true per-image loss/LR intervention |
| Preview | every epoch, 1024 square | Compare checkpoints before overfitting |
| State | every epoch, keep last 2 | Resume without unbounded optimizer storage |
| Auto-recaption | off | Preserve reviewed captions unless explicitly enabled |

Factor 8 produces a large adapter (about 400 MB in Fizgig's measurements).
Factor 16 is about 100 MB but gives up some of the likeness advantage while
retaining LoKR's training cost. Prefer standard low-rank LoRA when file size
matters more than LoKR identity capacity.

The pipeline selects epochs as:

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

Request a graceful pause while `run` is active. The command refuses to create a
stale request when no run owns the project lock. Fizgig completes the current
epoch, writes a full state directory, and exits cleanly; the wrapper records
the paused state instead of expecting a final adapter:

```bash
python3 character-training/pipeline.py pause \
  --config /data/krea2-training/my-character/training.toml
```

Resume the newest complete state:

```bash
python3 character-training/pipeline.py run \
  --config /data/krea2-training/my-character/training.toml \
  --resume-latest
```

Each resumable state carries a pipeline contract covering the configuration,
prepared image and caption hashes, cache inputs, model revisions/checksums,
preview prompts, orchestrator implementation, and pinned Fizgig revision.
`--resume-latest` refuses a state whose contract differs from the current run.

Show dataset, GPU, journal, state, and artifact status:

```bash
python3 character-training/pipeline.py status \
  --config /data/krea2-training/my-character/training.toml
```

Re-run only final compatibility verification:

```bash
python3 character-training/pipeline.py verify \
  --config /data/krea2-training/my-character/training.toml
```

Outputs are under the project workspace:

```text
raw/                          immutable user-supplied source images
images/                       managed normalized images and .txt captions
cache/                        reusable VAE and text caches
output/                       epoch adapters, states, previews, final LoKR
generated/training-config.toml current-run start configuration snapshot
generated/preparation-report.json selections, rejections, metrics, and hashes
generated/preparation-contact-sheet.jpg visual audit of the selected dataset
generated/preparation-contact-sheet-<hash>.jpg manifest-owned audit generation
generated/preparation-source-manifest.json raw snapshot bound to the run
generated/dataset.toml        generated Fizgig dataset contract
generated/run-plan.json       exact commands and computed epochs
generated/pipeline-state.json stage journal
generated/model-verification.json pinned model identities and SHA-256 values
generated/artifact-report.json final size, SHA-256, module and shape report
logs/                         caption, cache, training, model and setup logs
```

The final adapter is `output/<project-name>.safetensors`. Verification requires
standard full-matrix LoKR with alpha 1. Decomposed LyCORIS variants are rejected
because krea2pipe intentionally supports the full-matrix form used by the
GirlsLike adapters and this training backend.
