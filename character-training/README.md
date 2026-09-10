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
3. Generate missing captions with Qwen3-VL and prepend the character trigger.
4. Validate image count, duplicate bytes and basenames, image decoding, caption
   coverage, trigger coverage, pinned model size/SHA-256, trainer revision, and
   free VRAM.
5. Generate Fizgig's dataset TOML.
6. Cache VAE latents and text embeddings, reusing valid existing caches.
7. Train full-matrix LoKR with per-epoch adapters and resumable optimizer/RNG
   state, per-image loss handling, adaptive LR, EMA, and matched previews.
8. Verify all 264 final tensor pairs, unit alpha, finite values, ComfyUI names,
   and every Kronecker product shape against the RAW base checkpoint.
9. Write a run journal, exact command plan, logs, and artifact SHA-256 report.

## First run

Create a project. Use a synthetic trigger that is not an ordinary word or a
real name:

```bash
python3 character-training/pipeline.py init \
  --name my-character \
  --trigger ohwx_character \
  --workspace /data/krea2-training/my-character
```

Put consented source images in
`/data/krea2-training/my-character/images/`. Good character data normally has
20-40 sharp images with varied backgrounds, clothing, angles, expressions, and
lighting. Include tight face crops, half-body images, and several full-body
images. Avoid duplicates, watermarks, group shots, heavy filters, and many
near-identical frames. Images do not need a common aspect ratio.

Review `training.toml`, `caption-instruction.txt`, and
`sample-prompts.txt`, then install the pinned trainer and fetch the model
bundle:

```bash
python3 character-training/pipeline.py setup \
  --config /data/krea2-training/my-character/training.toml \
  --download-models
```

The model bundle is roughly 30 GiB (32 GB decimal). Existing valid files in the
shared `/data/krea2-training/models` directory are reused. The first preflight
hashes each file against its pinned Hugging Face LFS object; later checks reuse
that result while the file identity is unchanged.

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

`all --download-models` combines setup, downloads, and the full run:

```bash
python3 character-training/pipeline.py all \
  --config /data/krea2-training/my-character/training.toml \
  --download-models
```

Do not bypass the free-VRAM guard just to run beside production inference.
`--allow-busy-gpu` exists for a machine whose other GPU allocations were
measured and intentionally accepted, not as an OOM workaround or a routine way
to ignore the production-service guard.

## Captions

Missing `.txt` sidecars are generated automatically. Existing captions are
preserved. This command needs only the pinned Qwen3-VL text encoder, not the
RAW DiT, VAE, or Turbo LoRA. To regenerate all captions:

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
images/                       source images and .txt captions
cache/                        reusable VAE and text caches
output/                       epoch adapters, states, previews, final LoKR
generated/training-config.toml current-run start configuration snapshot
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
