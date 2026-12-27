# Imago

A **standalone Python image-generation and 4K upscaling application** with Krea 2, MOSS-Image, Z-Image Turbo, Qwen Image 2.1 and
Ideogram 4.6 backends.
It runs directly as a library, CLI, or persistent system service:

```
prompt ─▶ Krea 2 txt2img (2048²) ───────────────▶ SeedVR2 (4096²)
                  │                                      │
                  └─▶ 4×UltraSharpV2 Lite + Lanczos ─────┤
                                                         ▼
                                              ImageBlend 0.4
                                                         │
                                                   4096² JPEG
```

Model weights are loaded from the configurable `model-root` directory (default
`/data/ComfyUI/models`) in their original `safetensors` / `.pth` format.
An alternative root such as `/data/imago/models` is optional; set `model-root`
in TOML or `IMAGO_MODEL_ROOT` in the environment. Absolute checkpoint paths are
also accepted, and no conversion or external workflow runtime is required.

---

## Quick start

From the monorepo root, run `setup-dev.ps1` once and activate the root `.venv`.
Then run the application from `app/`:

```bash
cd app
imago --help

# generate, edit, and use a complete TOML configuration
imago --generate-config
# $EDITOR imago.toml

# run the source or theme queue configured in TOML
imago --config imago.toml

# one-time prompt using the same TOML generation settings
imago --config imago.toml --prompt \
  "a red fox in a misty pine forest at dawn"
```

For a standalone checkout of `app/`, `uv sync` and `uv run` work with a
project-local environment.

### MOSS-Image-SFT

[MOSS-Image-SFT](https://github.com/OpenMOSS/MOSS-Image) is supported as a
separate `moss_image` backend alongside Krea 2. It uses a native port of
the official 42-layer DiT, Qwen3.5-9B conditioning and the FLUX.2 VAE, not
Krea-compatible weights or an external workflow wrapper. Existing Krea defaults are unchanged.

Install the pinned official bundle (about 26 GiB) with:

```bash
cd app
uv sync
uv run python tools/install_bundle.py --bundle moss-image-sft --model-root /data/ComfyUI/models
```

`tools/install_bundle.py --bundle <id>` installs any bundle declared in
`infra/models.yml`. Components use the same shared library categories as Krea,
not a private Hugging Face snapshot nested inside a checkpoint directory:

```text
/data/ComfyUI/models/
  diffusion_models/moss_image/moss-image-sft/  # config, index, transformer shards
  text_encoders/qwen3.5-9b__bf16/              # config, index, encoder shards
  text_encoders/qwen3.5-9b.tokenizer/          # tokenizer and chat template
  vae/flux2-vae__f32.safetensors
  loras/_internal/moss_image/
    lodestones-moss-image-sft-8step-dmd__v1.0.0.safetensors
```

`infra/models.yml` declares each bundle and pins every component
file's revision, size, and SHA-256. The installer verifies existing assets and
downloads each shared component only once. Both model choices use the same
`moss_image/moss-image-sft/` transformer directory; the DMD bundle adds only its internal
adapter. Model IDs are independent of component directory names.
Regenerate the packaged catalog after manifest changes with
`uv run python -m imago.bundles --write`.
Runtime loading is offline and never executes downloaded Python.
Incomplete or incompatible bundles are excluded from Studio's model picker.

Select **moss_image_sft** in Studio. Switching backends resets the
sampling program and removes incompatible Krea adapters/reference modes.
Upstream recommends **50 steps, CFG 3, Euler, shift 5**, with block 22
skipped only in the negative branch. The `moss-image-sft` CLI profile uses
the Standard workflow preset described below. Studio allows 1–100 MOSS steps and
keeps those values intact in recipes and remixes. The `moss` scheduler is the
official V2 shifted, nearest-training-grid schedule, not Krea's `simple`.

For CLI use, create a separate configuration rather than changing the active
service's profile:

```bash
uv run imago --generate-config moss-image.toml
uv run imago --config moss-image.toml --apply-profile moss-image-sft
uv run imago --config moss-image.toml --prompt \
  'A minimalist poster with the large title "MOSS IMAGE" above a red fox.'
```

API jobs use `"model": "moss_image_sft"`; omitted sampling parameters receive
MOSS defaults when switching from Krea. Explicit incompatible parameters are
rejected. Prompt/layout JSON is passed literally, supports up to 4096 tokens
including the chat template, and is never rewritten as weighted conditioning.
Keep layout coordinates consistent with the requested canvas. Both dimensions
must be divisible by 16. Use the shared finishing pipeline for efficient
1536-to-4096 output. Negative prompts are plain
text and use ordinary CFG. The supported model IDs are `moss_image_sft` and
`moss_image_sft_dmd`; private snapshot layouts are not supported.

Standalone MOSS finetunes can also be placed directly in `diffusion_models/`
as `.safetensors` files. Their tensor layout, not their filename, identifies
the backend. Native and fused-QKV checkpoints reuse the shared Qwen3.5 encoder,
tokenizer and FLUX.2 VAE, and default to the SFT sampling program without adding
the managed DMD adapter. INT8 ConvRot files use native W8A8 kernels automatically
when available; unsupported devices convert the rotated weights to the compute
dtype. Attention, normalization and residuals remain in the compute dtype.
Scaled FP8 finetunes also retain their weight scales, including fused QKV.
They automatically use native FP8 tensor-core linears on supported GPUs;
other devices convert the scaled weights to the compute dtype. The existing
`fp8-backend` setting applies to MOSS as well.

Every MOSS SFT checkpoint, including local finetunes, shares two
server-published workflow presets:

- **Standard** — 25 steps, ER-SDE with the beta scheduler, and CFG 2.8.
- **Fast** — 12 steps with the managed DMD adapter at 0.5 strength, ER-SDE with
  the simple scheduler, CFG 3, and negative-branch layer 22 skipped during the
  first half of denoising.

Both use 2-megapixel framings snapped to multiples of 32.

Studio applies the selected workflow's preset when the model or workflow
changes; the presets are published by `/v1/defaults`, not restated in the UI.

MOSS currently supports BF16/FP16/FP32 resident inference, seeded batches, and
the existing nondiffusion enhancements (including SeedVR2, model upscale,
DLSS5NR, cleanup and restoration). FP32 noise, CFG accumulation, Euler updates
and VAE decode follow upstream. Allow roughly 32 GiB of VRAM for BF16 at 1024²;
larger canvases/batches need more. Shared memory admission preserves resident
models when they fit and releases optional caches when the incoming workload
needs room. Jobs use the same queue, enhancement stages, output roots, and
generation metadata as Krea, with backend and bundle identities recorded.
Krea LoRAs/LoKRs, Krea's Explore workflow, Identity Edit, Style
Reference, structural control, visual relay and weighted negative
guidance are explicitly unsupported on MOSS. The SFT model takes its own
LoRAs from `loras/moss_image/` and tiled redraw; the DMD model takes neither.

#### Eight-step MOSS DMD

[lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)
is available as the `moss_image_dmd` backend. Its bundle is the official base
bundle plus the pinned `lora.safetensors` (about 1.1 GiB); installing it adds
only the adapter when the base bundle is already present:

```bash
uv run python tools/install_bundle.py --bundle moss-image-sft-dmd --model-root /data/ComfyUI/models
```

Select **moss_image_sft_dmd** in Studio, or apply the CLI profile
`moss-image-sft-dmd`. API model switches apply **8 steps, CFG 1, Euler/moss
(shift 5)** automatically. These sampling settings are fixed; negative prompts
and CFG evaluation are unavailable. Existing SeedVR2/Blend/DLSS finishing stages
can upscale its output to 4096 exactly as for regular MOSS. The adapter lives
in the service-owned `loras/_internal/` category, not a public LoRA collection,
and is never offered as a creative adapter.

The runtime follows the author's current adapter-only recommendation: the
official base transformer plus the managed LoRA at strength 1. FP32 side
branches preserve small updates without merging them into BF16 weights.
The adapter is internal to this model choice, not a user-selectable Krea LoRA.
It shares the official text encoder, tokenizer and VAE, with no duplicate base
download. This is an upstream work-in-progress model; image quality can differ
from the 50-step SFT.

### Other model families

`infra/models.yml` also declares these bundles; install each with
`tools/install_bundle.py --bundle <id>` and select it in Studio, through a
job's `model`, or with the CLI profile of the same name:

| Bundle | Backend | Tasks |
| --- | --- | --- |
| `z-image-turbo` | `z_image` (Qwen3-4B encoder, FLUX.1 VAE) | Text to image, tiled redraw |
| `qwen-image-21` | `qwen_image` (Qwen3-VL-8B encoder, 64-channel RGBA VAE) | Text to image, instruction edit, background removal with an alpha channel, tiled redraw |
| `ideogram-46-dev`, `ideogram-46-dev-int8` | `ideogram46` (Qwen3-VL-8B encoder, FLUX.2 VAE) | Text to image, instruction edit, tiled redraw; optional `magic-prompt` caption expansion and `snapback` for same-size edits |

Each backend's sampling defaults, reference modes and limits come from its
`backends/<id>_contract.py` and are published by `/v1/defaults`.

### Requirements

* Python ≥ 3.12 and < 3.13, CUDA 13 GPU runtime. PyTorch 2.11 and torchvision
  are locked to their official cu130 distributions. Developed and
  tested on an **NVIDIA A100 80 GB** (the full 4096² run peaks at **55 GB**; override
  `seedvr2-resolution = 2048` or `run-seedvr2 = false` under
  `[pipeline-overrides]` on smaller cards).
* A model library containing these category directories. Set its absolute path
  with `model-root` in TOML:

| Path (below `model-root`) | Purpose |
| --- | --- |
| `diffusion_models/krea2/krea2-moody-mix__v7.0-bf16.safetensors` | Krea 2 DiT (default bundle `krea2-moody-v70`) |
| `diffusion_models/krea2/krea2-turbo__bf16.safetensors` | Optional Krea 2 Turbo DiT (`krea2-turbo` bundle) |
| `text_encoders/qwen3-vl-4b__bf16.safetensors` | Qwen3-VL-4B text encoder |
| `vae/qwen-image-16ch__bf16.safetensors` | VAE |
| `vae/wan2.1-vae__f16.pth` | Optional Wan2.1 final-image decode VAE |
| `loras/krea2/styles/krea2-atmospheric-photography__v1.0.0.safetensors` | Default LoRA (strength 0.5) |
| `loras/_internal/krea2/krea2-turbo-distill-4step__v1.1.0.safetensors` | Optional internal Fast workflow adapter |
| `loras/_internal/krea2/krea2-turbo-sda__v1.0.0.safetensors` | Optional internal Explore workflow adapter |
| `loras/_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors` | Optional internal identity-edit adapter |
| `loras/_internal/krea2/ostris-krea2-style-reference__v1.0.0.safetensors` | Optional internal Ostris Style Reference protocol adapter |
| `controlnet/krea2/krea2-depth-control-lora__21889413.safetensors` | Optional depth control for visual relay and structure references |
| `depth_anything/Depth-Anything-V2-Large-hf__7581137e/` | Optional depth estimator |
| `upscale_models/4x-UltraSharpV2_Lite.pth` | Default 4× upscaler |
| `upscale_models/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth` | Optional 4× SwinIR fidelity upscaler |
| `SEEDVR2/seedvr2_ema_7b_fp16.safetensors` | SeedVR2 7B DiT |
| `SEEDVR2/ema_vae_fp16.safetensors` | SeedVR2 video VAE |
| `DLSS5NR/dlss5nr.safetensors` | Optional locally supplied DLSS5NR weights |

LoRA files use
`<publisher>-<adapter>__vMAJOR.MINOR.PATCH.safetensors`: lowercase ASCII
kebab-case identifies the publisher and adapter, and a complete semantic
version makes upgrades explicit and sortable. Studio discovers LoRAs only
through valid `.imago-collection.json` manifests in family-scoped
`loras/<family>/<collection>/` directories; other files and nested directories
are never published. The installed Krea 2 layout uses `characters/`,
`independent-characters/`, `human-controls/`, `image-controls/`, and `styles/`
below `loras/krea2/`, while `_internal/` holds service-owned adapters. The two-level display taxonomy is
declared by collection and item categories in the sibling manifest rather
than additional folders. Publisher identity stays in the filename (`girlslike-*`,
`loraholic-*`) rather than creating another directory layer. Moving a file into
a public directory does not make its tensor layout compatible. The runtime
accepts both native `diffusion_model.*` Krea 2 LoRA keys and the equivalent
official diffusers/MuseAI `transformer.*` module names.

A collection manifest uses schema 1 to identify the collection as
`style`, `character`, or `control`, fixes its selection behavior, and gives
each versioned local file a stable id, human label, description, compatible
base-model metadata, strength range, and optional subcategory. The
collection-level `category` defines the top category; each item's `category`
defines its subcategory. Control
items additionally define the labels at both ends of their slider, optional
recommended bounds within the full range, and whether they are visible by
default. Missing recommended bounds use the full range, and `default_visible`
defaults to `true`. Disabled items remain
documented in the manifest but are omitted from the API. The service validates
each manifest against the files on disk and publishes valid entries through
`options.lora_collections`.

Studio and Compare list only positively recognized diffusion checkpoints and
compatible LoRAs. Safetensors headers are checked without loading tensor
data: model names do not establish compatibility, and unknown architectures are
not assumed to belong to any family. Each item must belong to the family whose
`loras/<family>/` folder holds it, and that family's backend validates its
tensor pairs; for Krea 2, complete native, diffusers, Kohya, or full-matrix
LoKR pairs must match Krea 2 targets and shapes. Incompatible items are omitted with a server log message; empty
collections are hidden. Explicit job submissions and default-recipe selection
validate selected assets too, so manually supplying a hidden ID does not bypass
these checks. Installed files and saved history are not modified.

```json
{
  "schema": 1,
  "id": "portrait-controls",
  "label": "Human controls",
  "category": "Human controls",
  "kind": "control",
  "selection": "sliders",
  "description": "Optional portrait controls.",
  "items": [{
    "id": "hair-length",
    "label": "Hair length",
    "path": "publisher-hair-length__v1.0.0.safetensors",
    "version": "1.0.0",
    "description": "Adjust apparent hair length.",
    "category": "Global",
    "default_strength": 0,
    "min_strength": -2.5,
    "max_strength": 2.5,
    "recommended_min_strength": -1.5,
    "recommended_max_strength": 1.5,
    "step": 0.1,
    "default_visible": true,
    "low_label": "Shorter",
    "high_label": "Longer",
    "compatibility": { "base_models": ["krea2"] }
  }]
}
```

Optional prompt metadata lives in a separate `.imago-metadata.json` sidecar,
not in application code or the operational manifest. Its item ids must exactly
match the enabled manifest items. The service validates and merges trigger
words, UI guidance, and source identity into `options.lora_collections`.

```json
{
  "schema": 1,
  "collection": "portrait-controls",
  "guidance": "Optional guidance inherited by every item.",
  "items": [{
    "id": "hair-length",
    "trigger_words": [],
    "guidance": "Negative values: Shorter; positive values: Longer; 0: off.",
    "source": {
      "url": "https://example.test/model-version",
      "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "original_filename": "publisher-hair-length.safetensors"
    }
  }]
}
```

The format and current public collection audit are documented in
[LoRA metadata](docs/models/lora-metadata.md). Detailed Loraholic provenance remains
in [Loraholic controls](docs/models/loraholic-controls.md).

---

## Pipeline architecture

| Operation | Implementation |
| --- | --- |
| Model family contract (tasks, presets, reference modes, render compiler) | `backends/<id>_contract.py` |
| Adapter training profile (training models, trainer pins and recipes, adapter format, evaluation defaults), published in `model_bundles.json` for `app/training` | `backends/training.py` types, declared as `training` in `backends/<id>_contract.py` |
| Model family runtime (loading, rendering, redraw) | `backends/<id>.py` or `backends/<id>/`, with weight code in `models/` |
| Execution plans and capabilities | `planning.py`, `backends/render_planning.py` |
| Shared component residency, host parking, and derived caches | `components.py`, `residency.py`, `backends/component_backend.py` |
| Model and LoRA loading | `loaders.py`, `lora.py`, `backends/krea2/loading.py` |
| Shared quantized layers and adapters | `quantization/` (`__init__.py`, `native_fp8.py`, `marlin.py`, `int8.py`) |
| Qwen3-VL text conditioning | `models/text_encoder.py` |
| Krea 2 sampling and VAE | `backends/krea2/pipeline.py`, `sampling.py`, `models/krea2_{dit,vae}.py` |
| Krea 2 tap stacking, grounded and weighted conditioning | `backends/krea2/conditioning.py` |
| Seed variance | `enhancers.py` |
| Prompt adherence | `models/krea2_dit.py` |
| Weighted negative-conditioning guidance | `negative_prompt.py`, `backends/krea2/conditioning.py` |
| Grounded identity editing | `backends/krea2/edit.py`, `backends/krea2/conditioning.py` |
| Style Reference | `backends/krea2/style_reference.py` |
| Depth-guided visual translation and structure control | `visual_relay.py`, `backends/krea2/relay.py` |
| Resolution and image output | `resolution.py`, `image_output.py` |
| Optional standalone color transfer | `color_match.py` |
| Optional model upscale and final blend | `blend.py` |
| Optional edge-aware final cleanup | `final_cleanup.py` |
| Tensor conversion, resizing, and tiled scaling | `image_ops.py`, `upscale.py`, `tiling.py`, `tiled_redraw.py`, `backends/refine_tiling.py` |
| SeedVR2 diffusion upscaling | `seedvr2/` |

`workflow.py` orchestrates these independent stages. `WorkflowConfig`
(`workflow_config.py`) contains their defaults and exposes every setting
through Python and TOML. The CLI
deliberately does not duplicate generation settings.

Quantization format parsing and packed linear implementations stay outside the
pipeline orchestration. Compute-dtype LoRA side adapters use the shared
`quantization/` boundary, so FP8, INT8, and future packed linear backends can
reuse them. DiT and Qwen loaders consume the same normalized checkpoint
classification, prefix projection, conversion estimate, and memory-reservation
policy. Shared constants drive both CLI choices and validation. Each
backend caches one runtime keyed by the immutable model configuration it
projects from the plan; its parts are shared `Component`s, so an unchanged
encoder and VAE stay resident across DiT/LoRA switches, and a replaced DiT
stays loaded only until residency evicts it under memory pressure, parking it
in pinned host memory. Encoded prompts and prepared sources live in role
caches (`ComponentRuntime.role_cache`) bounded by entry count, and for Krea 2
prompts also by tensor bytes; they empty when their components leave the GPU
and carry over to the next runtime that shares them.
Interactive description and theme expansion do not evict the active DiT.

Native FP8 sibling projections share activation quantization while their LoRA
branches retain compute-dtype inputs. Boosted edits use a broadcast key bias
and split attention instead of a quadratic dense mask, and only edit target
tokens reach the final projection. Plain generation retains its established
output-head layout and explicit Qwen attention mask.

SeedVR2
loads through the same shared quantized loader with two declared options:
mixed storage (its norms and modulation keep FP8 parameters and cast them at
use) and the Marlin fallback for an `auto` conversion that does not fit.
Kernel capability checks also
verify that the installed binary can load, so automatic selection falls
back safely instead of failing after model allocation.

### Krea2 and Qwen FP8

`fp8-backend = "auto"` detects FP8 independently in the primary Krea2 DiT and
Qwen3-VL-4B encoder. On Ada/Hopper/Blackwell it preserves E4M3 weights and uses
native scaled FP8 tensor-core GEMMs with dynamically quantized activations.
Otherwise it uses compute-dtype conversion; the supported A100/H100 deployment
has enough memory for that fallback. `native` and `convert` force either
behavior. The `marlin` choice requires a compatible `sgl-kernel` installed
separately. Concurrent DiT/Qwen loading reserves projected
conversion storage atomically so both decisions cannot overcommit the same free
VRAM. Raw unit-scale tensors and scaled FP8 checkpoint conventions are supported:
scale markers, per-layer `.comfy_quant`, and standalone `weight_scale`
tensors are recognized; every scale is required and applied. Both full
`model.language_model.*` and compact `model.*` Qwen key layouts are accepted.

| File | SHA-256 |
| --- | --- |
| `krea2_turbo_fp8_scaled.safetensors` | `eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1` |
| `qwen3vl_4b_fp8_scaled.safetensors` | `54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094` |

Download locations and third-party provenance are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The clean scaled DiT converts all 256 FP8 core linears to Marlin and retains
its eight support projections in BF16 as stored. Its file-level quantization
metadata marks 96 linears for full-precision matrix multiplication. Marlin is
already W8A16, so it
preserves that activation-precision boundary while consuming the scaled FP8
weights directly. Scaled Qwen converts all 252 transformer linears; its tied
token embedding remains BF16 as stored by the checkpoint.

LoRAs do not need FP8 variants. With a native or Marlin base, their standard BF16/FP16
low-rank matrices remain side adapters and are evaluated after the packed base
linear, avoiding lossy requantization of the LoRA delta. The tested
`atmospheric photography` LoRA patched 168 FP8 linears. There is no public FP8
Krea2 VAE in this bundle: its verified VAE is the existing BF16 file
(`a70580f...023d1f`), and the local architecture contains 71 convolutions and
zero linear layers. Marlin is a GEMM kernel, so it cannot accelerate that VAE;
cuDNN BF16 remains the correct path.

Measured end to end on A100 at the real 1248², eight-step base stage with the
public FP8 DiT, scaled FP8 Qwen, and the LoRA:

| Backend | DiT storage | Qwen storage | Peak VRAM | First base | Warm base |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 conversion | 23.88 GiB | 7.49 GiB | 34.49 GiB | 23.74 s | **6.76 s** |
| Marlin W8A16 | **12.39 GiB** | **4.11 GiB** | **19.60 GiB** | **13.42 s** | 11.38 s |

Marlin saves 14.89 GiB peak and avoids BF16's first-run compile cost, but its
large diffusion GEMMs are compute-bound: warm generation is 68% slower.
Prompt encoding remains negligible after model loading, while a
64-token theme expansion improves from 3.25 to 2.48 seconds because
autoregressive decoding is memory-bound. The eight-step decoded images versus
BF16 conversion measured 2.36/255 mean absolute difference and 0.99860 cosine
similarity. `auto` selects conversion on A100 and native FP8 on H100. The `marlin`
option requires a separately installed, ABI-compatible kernel build.

### Krea2 and Qwen INT8 ConvRot

`int8-backend = "auto"` recognizes tensorwise INT8 ConvRot
serialization independently in the Krea2 DiT and Qwen text encoder. It reads
the per-row `weight_scale` and `convrot`, `convrot_groupsize`, and optional
format metadata from per-layer `.comfy_quant` tensors or the safetensors file
header's `_quantization_metadata.layers`. Header-only Krea2 checkpoints from
StarNodes (including the `Moody-Krea-Mix-v8` and `v8SE` INT8 files) are
supported without rewriting the files; `model.diffusion_model.` layer names
are also recognized when the checkpoint is loaded without that prefix. The
packed path uses `comfy-kitchen` W8A8 tensor-core kernels: each input is
rotated and dynamically row-quantized while the checkpoint remains INT8.
`convert` reconstructs BF16/FP16 weights with the inverse regular Hadamard
rotation.

Automatic selection follows measured workload performance. The Krea2 DiT uses
the faster packed kernel whenever supported. Qwen uses faster compute-dtype
conversion when the expanded weights plus 12 GiB of runtime headroom fit
current free VRAM, and otherwise keeps the lower-memory packed representation.
`kernel` and `convert` force either behavior for both models. Concurrent
conversion reservations prevent FP8 and INT8 model loads from overcommitting
the same free-memory snapshot. BF16 kernels require Ampere or newer; FP16
kernels require Turing or newer. Unsupported devices use conversion.

| File | SHA-256 |
| --- | --- |
| `Krea2-Turbo-int8-ConvRot.safetensors` | `778cdba5023ce37d20024c971be097d47434db899044721b45c29b37a09fcc12` |
| `qwen3-vl-4b-heretic_int8.safetensors` | `f70bc614fa5448fb11915fd03d9041dbacaff36f4bf1ca2c9761dbfb9842a436` |

The public Krea2 checkpoint kernelizes all 224 linears in its 28 main blocks;
the remaining support projections stay BF16 as stored. Standard LoRAs remain
BF16/FP16 side adapters on packed layers rather than being requantized; the
atmospheric-photography LoRA patches 168 of those linears. The public Qwen
checkpoint kernelizes all 252 text-transformer linears while retaining its tied
token embedding in BF16. VAE convolutions continue to use BF16 cuDNN.

Measured end to end on A100 at 1248² with eight sampling steps, a BF16 Qwen
encoder, the public INT8 DiT, and the atmospheric-photography LoRA:

| Backend | DiT storage | Peak VRAM | First base | Warm base |
| --- | ---: | ---: | ---: | ---: |
| BF16 conversion | 24.47 GiB | 34.49 GiB | 29.53 s | 6.83 s |
| ConvRot W8A8 | **13.16 GiB** | **23.33 GiB** | **8.10 s** | **6.48 s** |

ConvRot saves 11.16 GiB of peak memory, cuts cold latency by 72.6%, and is 5.1%
faster after warmup, so `auto` prefers the kernel whenever hardware supports
it. The decoded kernel and conversion images measured 3.64/255 mean absolute
difference and 0.99794 cosine similarity. Conversion remains available for
unsupported hardware or strict W8A16-equivalent activation behavior.

For the Qwen checkpoint, conversion used 7.66 GiB and encoded a warm prompt in
0.042 s; packed ConvRot used 4.27 GiB and took 0.067 s. A 64-token theme
expansion took 3.07 s converted versus 3.94 s packed. The packed path still
reduces load time from 2.61 s to 0.77 s, so it remains useful under VRAM
pressure even though `auto` selects conversion on an otherwise free A100.

### Neutral tonal range

Enable `tonal-balance = true` or select **Automatic tonal correction** under Studio's
**Image enhancements** settings to preserve the image's colors while correcting
a conservative global cast and extending its luminance to deep black and true
white. The stage runs after ColorMatch, SeedVR2, and blend, before optional
DLSS5NR finishing. It transforms
the image to D65 CIELAB, estimates a bounded cast only from near-neutral
midtones, retains the relative chroma of colored areas, and stretches the 0.5th
and 99.5th lightness percentiles independently for each image. Chroma tapers
only at the new endpoints so mapped black and white pixels remain neutral. The
settings can be tuned for CLI/source processing:

```toml
tonal-balance = true
tonal-balance-black-percentile = 0.5
tonal-balance-white-percentile = 99.5
tonal-balance-neutral-strength = 1.0
```

This is intentionally a finishing stage rather than a CoSXL sampler. Standard
SDXL's restricted brightness range is associated with its non-zero terminal
SNR training schedule; the corresponding published remedy combines
zero-terminal-SNR training, v-prediction, final-timestep sampling, and guidance
rescaling ([Lin et al., WACV 2024](https://arxiv.org/abs/2305.08891)).
CoSXL is an SDXL-derived checkpoint trained for a cosine-continuous EDM
v-prediction schedule, and its weights are gated by Stability AI's
[non-commercial research license](https://huggingface.co/stabilityai/cosxl).
Krea 2 instead uses its own flow-matching model and resolution-shifted
integration ([official inference code](https://github.com/krea-ai/krea-2));
substituting CoSXL's schedule would violate the checkpoint's training contract
and cannot reproduce CoSXL's dynamic-range behavior.

### Edge-aware final cleanup

Enable `final-cleanup = true` or select **Artifact cleanup** under Studio's
**Image enhancements** settings to suppress low-contrast high-frequency
artifacts in flat regions without broadly blurring the image. The stage runs
after final blend and before neutral tonal balance. It builds a luminance-edge
protection mask, applies a compact bilateral filter in D65 CIELAB, and blends
the filtered result only where structural gradients are weak.

```toml
final-cleanup = true
final-cleanup-strength = 0.4
```

The default strength of `0.4` was selected from native 4096×4096 output
comparisons. The feature remains disabled by default. Lower strengths are more
conservative; values above `0.4` can soften fine fabric and surface texture.
When enabled on a CUDA worker, filtering runs on the configured GPU.

### Optional restoration

Studio's **Image enhancements** section and the CLI/configuration API expose
one default-off restoration mode. Restoration runs after final cleanup and
before neutral tonal balance:

```toml
restoration-mode = "off"
restoration-strength = 1.0
```

`smart-sharpen` is Imago's clean-room luminance-only finishing pass and
requires no model. The neural choices are `scunet-real-psnr` for fidelity,
`scunet-real-gan` for more perceptual texture, and `dncnn-color-blind` for
lower latency. Strength blends each neural result with the original image.

Neural modes require approved, locally installed checkpoints under
`<model-root>/restoration_models/`:

- `scunet_color_real_psnr.pth`
- `scunet_color_real_gan.pth`
- `dncnn_color_blind.pth`

The project does not bundle or automatically download these weights because
their use and redistribution terms require separate approval.

### Conventional upscale models

Studio's **Model upscale** path lists locally installed Spandrel-compatible
weights. `SwinIR classical x4 · Fidelity` is the source-preserving choice for
faces, text, diagrams, and archival-style reconstruction.
`NomosWebPhoto · Fast photo` remains a faster photographic option but may
alter fine texture; the default upscaler is `4x-UltraSharpV2_Lite.pth`. Install the SwinIR
checkpoint as:

`<model-root>/upscale_models/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth`

Expected SHA-256:
`4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215`.
The checkpoint is not bundled with the repository.

### DLSS 5 enhancement

**DLSS 5** in Studio's **Image enhancements** applies
a same-resolution DLSS5NR pass. **Processing order** selects **Final step
(default)**, after every other stage including cleanup and tonal correction, or
**Before upscaling**, on the accepted base image before tiled redraw, direct model
upscaling, or SeedVR2/blend. DLSS runs only once, including when no upscaler is
enabled. It is off by default and independent of the output-processing
preset. Changing the upscaling method does not change the DLSS switch or settings.
Enabling DLSS shows its processing order, intensity and recommended-preset status; expand
**Advanced DLSS settings** for the remaining controls. **Restore recommended**
keeps the chosen processing order and resets the seven appearance values to the recommendation in
[huangyingting/DLSS5NR-PyTorch#4](https://github.com/huangyingting/DLSS5NR-PyTorch/issues/4):

| Control | New default | Range / meaning |
| --- | --- | --- |
| Style | `0` | Learned style index: `0`, `1`, or `2` |
| Intensity | `0.5` | `0`–`2`; smaller values retain more source detail; `0` is an exact no-op |
| Tone | `1.5` | `0`–`2` tone conditioning, not an exposure adjustment |
| Structure | `1` | `0`–`2` structure conditioning |
| Skin response | `-1` | `-1`–`2`; negative values use automatic conditioning, not skin brightness |
| Automatic mask | On | Automatic mask conditioning; when off, structure is manual and skin response is ignored |
| Seed | `0` | Unsigned 32-bit integer, or `generation` to follow the image-generation seed |

Batch images increment the resolved DLSS seed, wrapping at 2³². The default
seed is fixed and independent of the image-generation seed; `generation`
follows it instead. Recipes, drafts, jobs, Retry, Remix, and image metadata
always carry every DLSS control, including the processing order.

Before-upscaling reduces DLSS's working resolution (for example, 2048 instead of
4096 before a 2x upscale), but the subsequent upscaler can alter its result. The
two orders are not quality-equivalent; see the controlled example in
[#155](https://github.com/huangyingting/imago/issues/155), not a universal quality
or GPU-speed guarantee.

This is the MIT-licensed independent **DLSS5NR-PyTorch** port, not NVIDIA's
official DLSS SDK, frame generation, or a temporal game integration.
The port lives in `backend/imago/dlss5nr/`; attribution and the exact upstream
revision are in `THIRD_PARTY_NOTICES.md`. It uses native FP16 on CUDA (Ampere
or newer) and FP32 on CPU, independently of the generation model's dtype.
Images are processed sequentially as whole fields without quality-changing
tiling or resizing. Upstream measured about 29 GiB peak CUDA allocation for
4096×4096; resident generation models need additional memory. CPU is a slow
compatibility path. Each side of the image entering DLSS must be at least 33
pixels: the base image for before-upscaling, or the processed image for final.

Supply locally converted weights you are authorized to use:

```text
MODEL_ROOT/DLSS5NR/dlss5nr.safetensors
```

No weights, proprietary DLLs or SDK files are bundled or downloaded. Missing
resources fail before generation when the stage is enabled; disabled DLSS
does not load or require them. For a local converted checkout, copy its
`models/dlss5nr.safetensors` into this directory.

Studio's **Processing type → Model upscale** uses the
selected Spandrel model (`4x-UltraSharpV2_Lite.pth` by default), resizes its result with Lanczos
to a 4096-pixel longest side. It does not enable DLSS. It bypasses tiled diffusion,
ColorMatch, SeedVR2 and blend. Its model and output longest side can be changed
in **Image pipeline**; save it as a new named recipe to retain those choices.
DLSS can be added in **Image enhancements**, just as for any other recipe.
To append DLSS to another profile, use explicit overrides:

```toml
[pipeline-overrides]
run-dlss5 = true
dlss5-position = "final" # or "before-upscale"
dlss5-style = 0
dlss5-intensity = 0.5
dlss5-tone = 1.5
dlss5-structure = 1.0
dlss5-skin = -1.0
dlss5-auto-mask = true
dlss5-seed = 0 # or "generation"
```

The public CLI is TOML-driven. Custom direct upscaling uses
`run-model-upscale`, `model-upscale-model`, and
`model-upscale-resolution` in `[pipeline-overrides]`, with tiled redraw,
SeedVR2 and blend disabled. The job API accepts
`"enhancement": {"preset": "model-upscale"}`, and adds
`"dlss5": {"enabled": true, "position": "before-upscale", "style": 0, "intensity": 0.5, "tone": 1.5,
"structure": 1, "skin": -1, "auto_mask": true, "seed": 0}` to any existing enhancement.
Custom stage settings use `"model_upscale": {"enabled": true, "model":
"4xNomosWebPhoto_RealPLKSR.pth", "resolution": 4096}`. Both stages round-trip
through recipes, queue snapshots, embedded image metadata and Remix.

### SeedVR2

`backend/imago/seedvr2/` embeds the official
[ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR) implementation
(Apache-2.0, `seedvr2/LICENSE`) directly.
`runner.py` mirrors `projects/inference_seedvr2_7b.py`. Deviations from
upstream, all documented in `seedvr2/__init__.py`:

* `common.distributed` → `parallel.py`: single process, every sequence-parallel
  collective is an identity op.
* `flash_attn_varlen_func` → `dit/attention.py::sdpa_varlen_func`, built on
  `torch.scaled_dot_product_attention` (equal-length fast path + grouped
  general path).
* apex `FusedLayerNorm`/`FusedRMSNorm` → torch equivalents (`FusedRMSNormCompat`
  keeps the checkpoint key names).
* `.safetensors` checkpoints are loadable. For mixed-FP8 weights, `auto` uses
  native FP8 on CUDA compute capability 8.9+, an available Marlin W8A16 kernel
  on supported older GPUs, and compute-dtype conversion elsewhere.
* `color_fix.py` provides selectable correction, and `max_resolution` caps the
  long edge.
* `vae/tiling.py` adds spatial VAE tiling (`encode_tiled`/`decode_tiled`, on by
  default with a 1088-pixel tile and 64-pixel overlap). The official repo always runs
  the VAE on the whole frame, which costs ~10 s and 35 GB more at 4096².

Unequal-window attention caches its grouping/index plans and scatters each
group together without changing SDPA group sizes or ordering. Single-image
modulation broadcasts its vectors instead of repeating full token tables;
LAB correction scatters histogram matches instead of sorting inverse
permutations, and reference wavelet processing computes only the low-pass
result it uses. Model residency is separate from per-request seeds, output
resolution, and correction settings, while fixed prompt embeddings and
same-device positional caches survive repeated requests. These paths retain
the existing compute dtype, spatial VAE tiles, and stock PyTorch convolutions.

---

## Validation

The CPU suite covers configuration, profiles, queues, metadata, samplers,
conditioning, image operations, and service behavior. GPU tests exercise real
models and verify deterministic seeds, output shapes, ranges, stage routing,
and resource behavior. An optional official SeedVR2 check compares identical
latents and noise; measured DiT correlation is 0.9970 and decoded mean absolute
difference is 0.45/255.

### Running the tests

```bash
pytest                                  # CPU suite; GPU tests skip as needed
pytest -m gpu                           # real-model GPU tests
IMAGO_SEEDVR2_REFERENCE=1 pytest -m gpu # include the official SeedVR2 check
npm ci && npm test                      # frontend unit tests
npm run typecheck && npm run build      # rebuild the committed UI bundle
```

These commands assume the monorepo root `.venv` is active. In a standalone
`app/` checkout, prefix them with `uv run`.

GPU tests are skipped automatically when CUDA or the model library
(`IMAGO_MODEL_ROOT`, default `/data/ComfyUI/models`) is absent.

The official SeedVR2 check also reads the official checkout from
`SEEDVR2_REFERENCE_ROOT` (default `/data/imago/reference/seedvr2`); ordinary
GPU tests do not.

Frontend sources live under `frontend/`; Vite writes the production bundle to
`backend/imago/web/`. Commit both source changes and the rebuilt bundle so the
Python wheel and systemd installer do not require Node.js. Inter and Space Mono
subsets are vendored under `frontend/src/fonts/`; a compact Noto Sans SC subset
covers the interface and catalog labels, with native platform fonts handling
uncommon CJK glyphs. Vite emits every bundled webfont into `assets/`, so no CDN
or external font request is ever made.

When Chinese UI or catalog copy changes, regenerate both font weights (`400`
and `600`) from the pinned Noto CJK source before building:

```bash
curl -fL -o /tmp/NotoSansCJKsc-Regular.otf \
  https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
curl -fL -o /tmp/NotoSansCJKsc-DemiLight.otf \
  https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Medium.otf
uv run python tools/build_cjk_subset.py --weight 400 /tmp/NotoSansCJKsc-Regular.otf
uv run python tools/build_cjk_subset.py --weight 600 /tmp/NotoSansCJKsc-DemiLight.otf
```

The font coverage test (`tests/contracts/test_frontend_fonts.py`) fails when
runtime Chinese text introduces a glyph that is absent from either committed
subset.

---

## Self-hosted backup and drafts

Run `imago --config FILE --backup DIR` to snapshot configuration, recipes,
favorites, workflow templates and their previews, idle and theme progress, queue databases,
managed reference images and favorited originals.
SQLite uses its backup API, so the service can stay running. The destination
must be empty and separate from state/configuration; it and its contents are
private to the backup owner. Copy it to independent storage; deployment rollback
is not a backup. To restore, stop the service and run
`imago --config FILE --restore-backup DIR`; the command takes the state lock
and validates all conflicts before changing live state. A failed restore rolls
back files already replaced. If the configuration is missing, restore uses the
original state and output roots recorded in the backup. Backups report missing
favorites rather than silently omitting them.

Studio's **Draft only** checkbox writes a lossless base PNG and skips finishing.
A succeeded draft offers **Make final** in Jobs; promotion reuses that exact
base and seed, and runs the selected finishing stages without diffusion.
Drafts require one image per job. The service status includes disk warnings at
20 GiB free and critical alerts at 5 GiB; no image is automatically deleted.

## Performance

Current NVIDIA H100 NVL tuning, quantization rules (`native_fp8`, `marlin`,
ConvRot `int8`), projection fusion, residency policy, and verified benchmarks
live in [Performance engineering](docs/engineering/performance.md).

Historical A100 80 GB baseline timings (~45.0 s warm for a 4096² Krea 2 +
SeedVR2 + Blend render) and controlled conditioning, negative-guidance, visual
relay, Identity Edit, and Style Reference measurements are retained in
[A100 80 GB baseline benchmarks](docs/evaluations/a100-baseline-benchmarks.md).

---

## Batch queue and service

The public CLI has generation, inspection, and profile-management forms:

| Command | Behavior |
| --- | --- |
| `imago --config FILE` | Run the `source` or `theme` mode configured in TOML |
| `imago --config FILE --prompt TEXT` | Generate `TEXT` once; configured source/theme queue settings are ignored |
| `imago --config FILE --reset-status` | Clear completion state for the selected mode and exit |
| `imago --generate-config [FILE]` | Write a complete documented TOML recipe and exit |
| `imago --list-profiles` | List packaged profiles and revisions |
| `imago --show-profile NAME` | Print the latest revision of a packaged profile |
| `imago --config FILE --show-effective-config` | Print the fully resolved TOML |
| `imago --config FILE --check-source-drained` | Print `{"empty": bool, "instance_id": str}` for the running source service: empty when it has no pending, queued, running, or unindexed work; exits non-zero when it cannot tell. Installed nodes run it as `/usr/local/libexec/imago-service --check-source-drained` |
| `imago --config FILE --check-stores` | Check, without writing, that this release can open every versioned store in `state-dir` (source index, job databases and the runs they hold, recipes, templates, favorites, theme and idle state); exits non-zero naming each store and its version. The installer runs it from the staged release before it stops the service |
| `imago --config FILE --apply-profile NAME` | Apply or switch to the latest named profile |
| `imago --config FILE --backup DIR` / `--restore-backup DIR` | Back up or restore configuration, durable state, and favorited originals (see Self-hosted backup and drafts) |

Generation always requires `--config FILE`; `--generate-config`, `--list-profiles`,
and `--show-profile` do not.
All model, sampling, resolution, stage, output, batch, queue, and logging
settings live in TOML. Configuration switches such as `--source`, `--theme`,
`--batch-size`, and `--device` are intentionally not accepted by the CLI.
`prompt` is the opposite: it is CLI-only and is rejected in TOML.

`prompt-mode` explicitly selects the active configuration block:

| `prompt-mode` | Used settings | Ignored settings |
| --- | --- | --- |
| `"source"` | `sources`, `reconcile-interval` | Theme settings |
| `"theme"` | `theme`, `theme-system-prompt`, `prompt-count` | Source settings |

Both blocks may remain configured, making mode changes a one-line edit. CLI
`--prompt` is the one-time mode and ignores both configured blocks.

For file queue mode, `sources` is one include/exclude list. Each non-empty,
non-comment line in a selected file is one prompt, and `batch-size` images are
generated together for each line:

```toml
prompt-mode = "source"
sources = [
  "/data/imago/media/system/prompts/**/*.txt",
  "/data/imago/campaign.prompts",
  "!/data/imago/media/system/prompts/archive/**",
  "!/data/imago/media/system/prompts/**/draft-?.txt",
]
batch-size = 2
state-dir = "/data/imago/state"
media-dir = "/data/imago/media"
subdir = "%hostname"
```

One prompt file may select a packaged service profile for all of its prompts.
Place exactly one directive before the first prompt:

```text
# Campaign input generated by the editorial system
# imago-profile: visual-relay-4k@1

A family crossing a rain-soaked Shanghai street at night
Two chefs presenting a banquet in a bright hotel kitchen
```

The `@REVISION` suffix is recommended for explicit reproducibility. It may be
omitted, in which case the latest available revision is resolved and pinned
when the file is indexed. A file without the directive continues to inherit
the worker's current default recipe, preserving existing source-queue
behavior. A declared profile replaces the default recipe's packaged
generation and enhancement settings for that file, while operational settings
such as state/output paths, service configuration, filenames, and output
format remain worker-owned.

When a file profile and the default recipe contain conflicting values, source
mode resolves them in this order:

| Setting | Effective source |
| --- | --- |
| Prompt text | The current non-comment line in the source file |
| Profile-managed model, LoRA, dimensions, sampler, scheduler, steps, Visual Relay, and built-in enhancement stages | The file's declared service profile |
| Seed, negative prompt, Final Cleanup, tonal balance, and other settings not owned by a service profile | The current default recipe |
| State/output paths, filename and format, API, device, and batch size | The worker configuration |

The service profile therefore wins for every overlapping pipeline value;
profile-managed settings are not partially merged with the recipe. Applying a
file profile also disables external Identity Edit references inherited from
the default recipe. Identity Edit used internally by `visual-relay` fidelity
mode is unaffected. The directive accepts packaged service profile names, not
Studio recipe names or IDs; files requiring a saved custom recipe must
currently leave the directive unset and use that recipe as the worker default.

The directive is file-scoped and cannot appear after a prompt or more than
once. Invalid syntax and unknown profile names or revisions fail indexing with
the source path and line number instead of silently falling back. Changing a
file's directive gives its prompts new durable identities, so completed lines
are queued again under the new profile. Appended lines inherit the profile
that was pinned for the file.

Source mode is an event-driven consumer. Linux filesystem events index newly
added files immediately; existing immutable files are not reread. Byte offsets,
lengths, compact prompt IDs, and completion state live in
`STATE_DIR/.imago-source-queue.sqlite3`; full prompt text remains only in
source files and one prompt is read on demand. A metadata-only tree
reconciliation runs every five minutes by default to recover from missed events
or unsupported filesystems. Set `reconcile-interval = 0` for a finite run that
consumes the current files and exits.

The source index uses schema 8; other versions are rejected rather than
migrated. Source prompts whose effective
text exceeds the supported length are durably rejected with an explicit error.
CUDA out-of-memory is transient: it retries after 60, 120, and 240 seconds,
then becomes terminal after the fourth failed attempt. Retries survive restarts,
allow later source files to run while cooling down, and do not enable idle
work while source retries are pending.
Dispatch walks files in path order without repeatedly scanning completed
prompt history; completion and reset transactions maintain the pending index
across source views.

Each indexed file receives a persistent random identity. Same-filesystem
renames retain it through device/inode matching; Git-style moves that recreate
the file use exact content or unique prompt-similarity matching. Prompt IDs use
that file identity, normalized prompt content, and duplicate occurrence rather
than path or line number. Renaming a file or adding, deleting, and reordering
lines therefore does not rerender unchanged prompts. A copy made while the
original still exists is intentionally treated as a distinct source. Moves
outside the configured `sources` patterns are inactive until they return.

SQLite uses WAL with `synchronous=NORMAL`, so status commits do not fsync every
image. Process crashes remain transactional; an abrupt power loss may replay a
recent prompt rather than incorrectly skipping unfinished work. Keep
`state-dir` persistent. `media-dir` is the image store: each workspace's
images live in `media-dir/workspaces/<id>/`, the node's prompt files in
`media-dir/system/prompts/`, source/theme renders in `media-dir/system/source/`
and idle images in `media-dir/system/idle/`; an
`evaluations` directory beside `media-dir` holds uncatalogued probe evidence.
The media directory may be removed while the service is idle without losing
queue completion state.

Normal `sources` entries include files and leading-`!` entries exclude them.
Patterns support Git-style `*`, `**`, `?`, and character classes such as
`[0-9]`; they are not regular expressions. Concrete folders recursively include
`.txt`, `.text`, `.prompt`, and `.prompts` files, while concrete files are
included regardless of extension. Glob entries control their own filename
matching and can therefore select other extensions. Relative entries resolve
from the process working directory. For reliable ingestion, write a temporary
file and atomically rename it to a matched path when complete.

### Resident-Qwen theme mode

Instead of supplying prompt files, provide a theme and let the same Qwen3-VL
model used for Krea conditioning expand it into varied prompts:

```toml
prompt-mode = "theme"
theme = "Quiet architecture where nature and technology coexist"
prompt-count = 0
```

`prompt-count` is optional. Omitting it or setting it to zero runs continuously
until interrupted; a positive value makes the theme run finite. All source
settings are ignored in this mode. Qwen remains on the GPU across generation,
using Krea 2's official
[`docs/expansion.txt`](https://github.com/krea-ai/krea-2/blob/db3984fbc6e13b34c0064990fc2d95ac64d00058/docs/expansion.txt)
as its default system prompt. Override `theme-system-prompt` with a TOML
multiline string to customize Qwen's expansion behavior. Different
deterministic sampling seeds produce a new expanded paragraph for each index.
Expansion takes about 6 seconds on the target A100 and is performed before the
image pipeline.

The theme may specify its output language directly, for example:

```toml
prompt-mode = "theme"
theme = "请只用中文输出。主题：一座自然与科技和谐共存的未来城市。"
theme-system-prompt = "请将主题扩写成一个详细的中文图像生成提示词。"
```

Theme progress, the resolved base/tiled redraw/SeedVR2 seeds, and the next prompt index
are atomically persisted in
`STATE_DIR/.imago-theme-progress.json`. Each active recipe revision has an
independent sequence, so switching the default recipe starts or resumes that
revision with its own seeds. Restarting resumes the same sequence; increasing a
finite `prompt-count` continues it. The expanded prompt, original theme, index,
prompt seed, and expansion-system source are also stored inside every image's
reproducibility manifest.

### Idle wildcard generation

Service mode can keep the GPU productive after both the selected source/theme
lane and the submitted-job lane are empty:

```toml
service-mode = true
idle-generation = true
idle-prompt-seed = "random"
media-dir = "/data/imago/media"
```

Idle generation uses the 12 positive templates and 20 wildcard catalogs of
the upstream set that `backend/imago/idle_prompt_data/seductive/SOURCE.json`
records, bundled in that directory.
Explicit entries are excluded from the imported catalogs. Each template is
equally likely; `{a|b}` choices and `__seductive/name__` wildcards are expanded
locally. The upstream directory has no `camera.txt`, so its camera clauses are
omitted rather than borrowing another catalog. The sole subject is always a
beautiful, sexy 28-year-old adult Chinese woman in non-explicit fashion
photography with covered intimate areas.
It does not depend on a checkout under a user home directory or network access.
Each idle prompt is assembled locally, assigned a
concrete 64-bit image seed, and submitted through the existing durable job
contract into the dedicated
`state-dir/.imago-idle-job-queue.sqlite3` FIFO. Its images are written
directly below `media-dir/system/idle`, so they do not appear in Studio's submitted
job history. An integer `idle-prompt-seed` makes the prompt and image-seed
sequence repeatable within a service run; `"random"` starts a new sequence
after each restart.

Generation and enhancement settings come from the service's current default
recipe; unsaved Studio changes do not affect idle generation.

Only one idle job is queued at a time. Submitted jobs and source/theme work
always take priority over a queued idle job. Work that arrives during an active
idle render starts immediately after that render because GPU calls are never
force-interrupted. Failed idle jobs back off exponentially from one minute to
one hour. Retry ownership and deadlines survive restarts in
`state-dir/.imago-idle-generation.json`. The feature is disabled by
default, requires `service-mode`, and can run after source mode is empty or
after a finite theme completes. It is rejected for an unbounded theme because
that lane never becomes idle. One-shot `--prompt` runs ignore the idle setting.
The existing submitted-job, source-queue, recipe, and draft schemas and saved
records are unchanged.

Completion advances only after every output image is durably saved. Source mode
then commits the prompt ID transactionally to SQLite; theme mode atomically
advances its JSON progress file. If the process or machine stops mid-image, the
active prompt remains pending and is safely retried. To consume the selected
source or theme again, clear only its completion state:

```bash
imago --config imago.toml --reset-status
```

Resetting theme status clears every saved recipe revision for that theme and
expansion system prompt. It does not delete existing images.

The recommended service configuration is TOML:

```bash
sudo deploy/install-imago-service.sh
journalctl -u imago -f
```

The installer runs the service as the account that invoked `sudo` (set
`IMAGO_SERVICE_USER` to choose another, for example
`sudo IMAGO_SERVICE_USER=<service-user> deploy/install-imago-service.sh`),
records it in the unit, configures
`/data/ComfyUI/models` as the model root, and enables the systemd service.
Application code and its locked environment occupy alternating
`/data/imago/runtime/releases/release-a` and `release-b` slots; the
`/data/imago/runtime/current` symlink selects the active release. Configuration,
state, prompts, outputs, caches (`/data/imago/runtime/cache`), logs
(`/data/imago/runtime/logs`), and the application-local `uv` binary
(`/data/imago/runtime/bin/uv`) stay outside those replaceable slots. Prompt
files placed under `/data/imago/media/system/prompts` are consumed recursively
and images are written under `/data/imago/media/system/source/<hostname>`;
submitted jobs use `/data/imago/media/workspaces/owner/create` and idle
generation uses `/data/imago/media/system/idle`. The
portable `%hostname` subdirectory token is resolved when each source/theme image
is saved. Pass `--no-start` to
install or update the service without starting it. The deployment script
targets a Debian/Ubuntu systemd host; the service account and
`/data/ComfyUI/models` must already exist.

Deployment does not change the selected pipeline unless requested. To switch
profiles after installing the new code:

```bash
sudo deploy/install-imago-service.sh --pipeline balanced
sudo deploy/install-imago-service.sh --pipeline maximum-detail
```

The installer does not configure reference modes; set `reference-mode` and
`reference` in the configuration file for a service-wide Identity Edit.

If the configured profile is no longer packaged, pass `--pipeline` with one of
the current profile names. Explicit profile application replaces invalid
profile metadata before validating the resulting configuration.

Profile application is atomic, creates a timestamped TOML backup, preserves
operational settings, validates the effective configuration, and only then
starts the service. Existing source, state, output, API, service-mode, and
logging values are never rewritten by deployment.

The installer serializes deployments with a host lock and builds the inactive
release completely at its final path before touching the running service.
`uv sync --frozen` installs exactly the dependency graph in the new
`uv.lock`, so PyTorch and torchvision switch with the release only when their
reviewed lock entries change; deployment never follows an unpinned latest
version. Before touching the running service, the installer validates the
configuration and runs `imago --check-stores` from the new release; if that
release cannot open a store in `state-dir`, it stops and the running service
keeps serving. Once the release layout is installed, the old worker drains its
current render without claiming another item, the `current` symlink changes
atomically, and the new process must pass its REST readiness check and, when
enabled, an MCP initialize request before deployment is accepted. A startup
or health failure atomically restores the previous
release, service assets, configuration, and queue checkpoints; a rollback
stops the new service within 30 seconds, killing whatever is still running
instead of waiting out the drain. The service uses only the release selected
by `current`.
The release holds exactly the source tree's Studio build; earlier releases'
hashed web assets are not carried forward. The process instance change makes
an already-open Studio tab reload.
The rollback snapshot and transaction phase are flushed before cutover; if the
installer or host is interrupted, its next invocation restores that snapshot
before attempting another deployment. The transaction journal names the
installer by PID, boot ID and process start time, so a PID reused after a
reboot never makes an interrupted transaction look live.

The installer is also the service launcher, so deployment, readiness handling,
and runtime paths stay in one versioned file. Its privileged preflight retries
the `/data` mount and GPU initialization every 30 seconds without creating a
service restart storm. A soft `Wants=`/`After=` dependency lets systemd finish
the initial `data.mount` attempt before preflight runs, without preventing
recovery when the disk appears late. Preflight waits for cloud-init to finish
editing `fstab`; after a mount failure it re-probes the configured block device
to restore missing udev filesystem links and retries `data.mount`; it never
reloads systemd from inside the service's own start job. It initializes headless GPUs with `nvidia-smi`, loads
NVIDIA Unified Virtual Memory, and verifies CUDA through the installed PyTorch.
The renderer then starts as the service account with `NoNewPrivileges=true`; systemd's
single native restart policy handles later process failures.

For a RAID-backed `/data`, define the array and filesystem persistently in
`mdadm.conf` and `/etc/fstab`; do not rely on a one-time manual mount. `nofail`
may be retained so an unavailable data disk does not block the whole machine.
Verify the dependency and boot result with:

```bash
systemctl show imago -p SubState -p NRestarts -p After
systemctl status data.mount imago
journalctl -b -u data.mount -u imago
```

The uv version is pinned once, by `required-version` in `pyproject.toml`; uv
refuses to sync the project with any other version, and CI reads the same pin.
The installer does not require uv to be installed beforehand. On every install
it reuses, in order, an explicit `UV_BIN`, `/data/imago/runtime/bin/uv`, or uv
from root's `PATH`, but only when `uv --version` reports the required version.
Otherwise it downloads and SHA-256 verifies Astral's standalone installer for
that version, then runs it as the service account with
`UV_UNMANAGED_INSTALL=/data/imago/runtime/bin` and `UV_NO_MODIFY_PATH=1`. This
avoids root-owned uv state and does not alter shell profiles. Clean bootstrap
requires `curl` or `wget`; later redeployments reuse the application-local
binary and can run without downloading uv again. Changing the pin means
updating `required-version` together with the installer's reviewed checksum.

```bash
# Force a trusted existing executable of the required version:
sudo UV_BIN=/path/to/uv deploy/install-imago-service.sh
```

This follows Astral's
[standalone installation guidance](https://docs.astral.sh/uv/getting-started/installation/)
and its
[`UV_UNMANAGED_INSTALL` guidance](https://docs.astral.sh/uv/reference/installer/).

Before creating the uv environment, the installer checks Debian package state
and installs `python3-dev` when missing:

```bash
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  python3-dev
```

This provides `Python.h` for locked dependencies that need to compile native
extensions. The check is idempotent, so later deployments skip `apt-get` when
`python3-dev` is already installed.

### Local HTTP service API and MCP server

Service mode runs a loopback-only Starlette + Uvicorn ASGI server (`:8787`)
backed by the transport-agnostic `ControlPlane` (`backend/imago/services/`),
and optionally a first-party MCP server (`:8790/mcp`) that calls the same local
HTTP API:

```toml
service-mode = true
api-host = "127.0.0.1"
api-port = 8787
media-dir = "/data/imago/media"
default-recipe-id = "default"
mcp-enabled = true
mcp-host = "127.0.0.1"
mcp-port = 8790
```

- **Machine-readable contract:** OpenAPI 3.1 specification at
  [`backend/imago/openapi.json`](backend/imago/openapi.json) (sync with
  `python tools/export_openapi.py` and `npm run api:types`).
- **Full endpoint, schema, SSE, Studio, and MCP reference:**
  [Local HTTP service API and MCP server reference](docs/reference/http-and-mcp-api.md).
- **Quick readiness check:** `curl -s http://127.0.0.1:8787/v1/status` must
  report `"ready":true`.

### Image formats and reproducibility metadata

The saver supports PNG, JPG/JPEG, and WebP. Every final image and optional
intermediate contains two forms of metadata:

- An A1111-compatible `parameters` record with the effective rendered prompt,
  negative prompt,
  steps, sampler, CFG, seed, base size, and diffusion model.
- A versioned `imago.generation` JSON manifest with all pixel-affecting
  settings and profile provenance: `prompt.user` retains the user-authored
  prompt, `prompt.positive` records the effective trigger-prefixed prompt, each
  LoRA records its owned trigger bucket, plus model identifiers, resolved seeds, base dimensions,
  sampler and scheduler, tiled redraw, ColorMatch, SeedVR2, blend, dtype, batch index,
  image stage, output dimensions, and software versions. The manifest also embeds
  the complete immutable execution plan, capability revisions, adapter roles
  and lifecycles, denoise phases, and canonical plan fingerprint.

PNG stores these as `parameters` and `imago` text chunks. JPEG and WebP
store the parameters in EXIF `UserComment` and the JSON manifest in EXIF
`ImageDescription`. PNG uses fast level-1 lossless compression so saving a
4096-class output does not dominate generation time. Read the structured
manifest directly:

```python
import socket

from imago.metadata import read_generation_manifest

settings = read_generation_manifest(
    f"/data/imago/media/system/source/{socket.gethostname()}/image.png"
)
```

Machine-local model-root paths are intentionally omitted; absolute checkpoint
paths are reduced to filenames. Reproducing the same pixels therefore requires
the same model files, application/PyTorch versions, and compatible hardware in
addition to the embedded settings.

The supplied unit keeps the `torch.compile` cache under
`/var/cache/imago`, so it survives a reboot; the installer clears the compile
caches only when the GPU's compute capability changes, because a cold cache
recompiles every model and can change rendered pixels. The unit restarts after
transient failures but stops after five starts in five minutes instead of
looping on a bad configuration. The installer renders its `User` from
`IMAGO_SERVICE_USER` or the account that invoked `sudo`, and its writable
paths from the configuration. Producers can atomically add prompt files to any configured
source directory; the event-driven consumer indexes them without rescanning
existing file contents.

### Production failure handling and logging

Before loading weights, the application validates numeric settings, CUDA
availability, every checkpoint needed by enabled stages, and output-directory
access. Saved images are written to a temporary file, fsynced, and atomically
renamed. An exclusive lock under `state-dir` prevents the service and a manual
run from mutating the same queue/progress state concurrently.

Each stage logs elapsed time and peak allocated CUDA memory. A CUDA allocation
failure identifies the failed stage, current batch and base resolution, and
the relevant settings to reduce. The application deliberately does not
silently split a batch because doing so can change numerical results.
An exhausted CUDA-memory retry fails the active job or rejects the source
prompt without stopping the worker. Failed-frame tensors are released before
DLSS retries with streamed blocks or evicts completed enhancement caches.
Color-transfer failures and output errors are also fatal rather than producing
a success-shaped fallback.

Console logging defaults to `INFO` and is available through `journalctl` under
systemd. The first service stop signal finishes the active render, persists
its completion, and exits without claiming another item; a second signal
forces interruption. Set `log-level = "DEBUG"` for diagnostics or configure
`log-file = "/data/imago/runtime/logs/imago.log"` for an additional rotating log
(10 MiB per file, five backups). A forced or non-service interruption exits
with status 130 without marking the active prompt complete.

---

## Layout

```
backend/imago/
  workflow.py      stage orchestration (run_workflow)
  workflow_config.py  WorkflowConfig: every render, enhancement and service setting with its defaults
  color_match.py   optional standalone color-transfer stage
  blend.py         optional model-upscale / Lanczos / blend stage
  cli.py           `imago` command line entry point and the service's render lanes
  cli_options.py   command-line options, the TOML layer under them, and the WorkflowConfig they resolve to
  batch.py         prompt file/folder queue and persistent resume ledger
  jobs.py          the durable submitted-job and idle-job queues
  job_requests.py  submitted job requests: parameters, enhancement, references and output, validated
  http_api.py      loopback ASGI HTTP server (Uvicorn + ControlPlane)
  api/             Starlette ASGI app, OpenAPI 3.1 schemas, and domain routes
  services/        transport-agnostic control-plane services
  image_catalog.py gallery image records, thumbnails, manifests and archives
  composer_options.py  the models, presets, limits and defaults the Studio reads
  runtime_status.py    worker, source-lane and idle-lane status and its events
  run_store.py     comparison and workflow runs stored beside the jobs
  comparisons.py   comparison planning; comparison_runs.py stores runs, reviews and exports
  workflow_templates.py  guided workflow templates; workflow_runs.py compiles and stores their runs
  evaluations.py   scenario selection and evaluation contracts over evaluation_catalog.py's data
  snapback.py      diff snapback: restores pixels a same-size edit left alone
  config.py        TOML service configuration
  accel.py         transparent backend tuning and regional torch.compile
  planning.py      execution plans and capabilities read from backend descriptors
  components.py    shared model components, residency, and derived caches
  backends/        one backend per model family:
    <id>_contract.py   the BackendDescriptor (tasks, presets, reference modes, render compiler, training profile)
    training.py        training profile types; app/training reads the published profiles
    <id>.py or <id>/   the runtime module or package (for example `backends/krea2/` and `backends/moss_image/`)
    descriptors.py     the list of declared model families
  models/          model weight code (Krea 2 DiT, VAEs, text encoder, other families)
  quantization/    checkpoint classification, LoRA adapters, and FP8/INT8 kernels (`__init__.py`, `native_fp8.py`, `marlin.py`, `int8.py`)
  sampling.py      flow-model schedules and native samplers
  loaders.py       model-root checkpoint loading
  lora.py          LoRA weight merging
  resolution.py    aspect-ratio-aware image dimension selection
  image_output.py  atomic image saving and portable parameters
  metadata.py      versioned image generation manifests and extraction
  image_ops.py     tensor/PIL conversion, resizing, and tiled scaling
  tiling.py        shared tile layout, fades and stitching
  upscale.py       spandrel model upscaling with tiled inference
  tiled_redraw.py  whole-image upscale and ordered diffusion redraw
  seedvr2/         embedded official SeedVR2 implementation (Apache-2.0)
    vae/tiling.py  spatial tiled VAE encode/decode
docs/                engineering docs (`architecture/`, `engineering/`, `models/`, `evaluations/`, `reference/`, `proposals/`)
tests/               pytest suite (`api/`, `backends/`, `contracts/`, `imaging/`, `runtime/`, `workflows/`, plus opt-in `test_gpu.py`)
frontend/            React/TypeScript source and categorized Vitest tests
package.json         frontend build scripts and locked npm dependencies
```

## Licence / attribution

* `backend/imago/seedvr2/` — derived from ByteDance-Seed/SeedVR, Apache-2.0
  (licence retained in that directory).
* Krea 2 model reference: <https://github.com/krea-ai/krea-2>.
* Additional provenance and development-only reference tooling are documented
  in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
