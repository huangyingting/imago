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

When Chinese UI or catalog copy changes, regenerate the subset from the pinned
Noto CJK source before building:

```bash
curl -fL -o /tmp/NotoSansCJKsc-Regular.otf \
  https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
uv run python tools/build_cjk_subset.py /tmp/NotoSansCJKsc-Regular.otf
```

The font coverage test fails when runtime Chinese text introduces a glyph that
is absent from the committed subset.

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

## Performance (A100 80 GB, default profile)

| Stage | Output | Warm time |
| --- | --- | ---: |
| text encode (resident Qwen) | — | cached for repeated prompts |
| Krea 2 sampling + VAE decode | 2048² | ~24.0 s |
| Tiled redraw | skipped | — |
| ColorMatch | skipped | — |
| SeedVR2 (7B) | 4096² | ~16.1 s |
| 4× model upscale + Lanczos + blend 0.4 | 4096² | ~4.3 s |
| JPEG save (quality 100) | 4096² | ~0.4 s |
| **resident total, including orchestration** | **4096²** | **~45.0 s**, ~55.1 GiB |

Measured on A100 80 GB with PyTorch 2.11, an eight-step 2048² BF16 base,
`er_sde`/`simple`, the default photography LoRA, and the 7B SeedVR2/LAB/blend
4096² recipe. Two controlled warm replays took 44.87 and 45.26 seconds. The
preceding service baseline averaged 45.96 seconds; an installed-code direct
replay took 46.36 seconds. After deployment, real API jobs took 44.78 and
45.20 seconds, averaging 44.99 seconds. The default render improvement is
modest, about 2.1%, rather than a major sampling speedup. SeedVR2's warm stage
peak allocation
fell from 56.10 to 53.86 GiB.

The controlled pixel comparison preserves the entire recipe, including the
SeedVR2 seed.
Against the installed-code replay, the base tensors are identical and final
float-image mean absolute difference is 0.00034/255. First-image timing depends
heavily on checkpoint loading, CUDA warmup, and compilation; it is not
interchangeable with resident timing. Inductor's disk cache persists in the
supplied service. H100 native-FP8 improvements are not included in these A100
measurements.

Model-upscale stitching uses GPU accumulation when memory headroom permits,
with CPU accumulation tried before reducing tile size after a stitching OOM.
Gallery cold scans can be compared with `uv run python tools/benchmark_gallery_index.py --count 1000`; the disposable SQLite index avoids reopening unchanged images, while reconciliation still verifies the filesystem. CPU image decoding and saving do not hold the inference coordinator; a
separate save lock preserves unique filenames. Service mode uses one bounded
CPU output writer so a previous save can overlap the next inference; durable
queue completion still waits for every output to be saved.
JPEG/WebP metadata is included in the initial encode rather than inserted by
rereading and rewriting the completed image.

`batch-size=N` (or a job's `params.batch_size`) renders N images of one prompt
in one job. Image `i` draws its initial noise, every sampler step's noise, and
its tiled-redraw noise from `seed + i`, and its saved parameters and generation
manifest record that seed, so any image of a batch can be remixed on its own.
Krea 2, Qwen Image 2.1, and MOSS denoise one image at a time, so every image
runs the same compiled batch-1 graph as a single render and is bit-identical to
it; batched sampling rounded differently (compiled graphs, low-rank LoRA GEMMs,
turbo INT8) and gained at most ~5%, because one image already saturates an
H100. Z-Image samples the batch together for its ~13% gain at 1024x1024; its
images match their single renders in composition (28–40 dB PSNR) but not
bit-for-bit. VAEs decode one image at a time because their memory grows with
the batch while their throughput does not. A batch therefore mainly shares one
prompt encoding and one model load across its images.

Every model decodes through the same memory-checked path
(`vae_decode.decode_within_memory`): one pass when its measured working set
fits in free GPU memory (Krea 2 1,261 B/px, Z-Image 1,792, MOSS 4,102, Qwen
6,718; Qwen needs ~26 GiB at 2048x2048), otherwise straight to 1024-pixel
overlapping tiles (`vae_decode.decode_tiled`, 52–60 dB PSNR against one pass),
and a one-pass attempt that still runs out of memory retries tiled. A finished
render is therefore never lost to a decode out-of-memory error. The saver writes `_00`, `_01`, … suffixes.

### Conditioning diversity and prompt adherence

Two independent, opt-in conditioning controls are available. Their defaults
preserve the original pipeline exactly:

* `seed-variance-*` measures the real-token conditioning standard deviation and
  perturbs a
  configurable percentage of values or complete token vectors. Imago
  derives seeds `base seed + batch index` modulo 2^64, so every image in a
  batch receives a different deterministic perturbation and batch prefixes
  remain reproducible.
* `prompt-adherence-*` applies a shaped text-fusion activation profile with a
  75% relative RMS cap. Text fusion is computed once before denoising, so the
  enhancement is applied once to the cached context.

Third-party provenance and retained licenses for both algorithms are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

For batch diversity without changing the adherence path, start with:

```toml
batch-size = 4

[pipeline-overrides]
seed-variance-strength = 1.0
seed-variance-percent = 50.0
seed-variance-distribution = "uniform"
seed-variance-granularity = "values"
seed-variance-mask-percent = 0.0
seed-variance-mask-starts-at = "beginning"

prompt-adherence-strength = 0.0
prompt-adherence-text-scale = 1.0
```

`seed-variance-strength = 1.0` means one measured conditioning standard
deviation; `0` disables the feature. `uniform` and `gaussian` use matched
variance. `tokens` makes the percentage select whole token vectors instead of
individual scalar values. To combine both methods, begin conservatively with
`prompt-adherence-strength = 0.5` and keep `prompt-adherence-text-scale = 1.0`;
full strength is intentionally aggressive.

### Negative-conditioning guidance

For a separate negative-conditioning branch while preserving Turbo's native
positive evaluation, use negative-conditioning guidance:

```toml
negative-prompt = "(extra limbs:1.5), (reversed foot:1.5)"

[pipeline-overrides]
cfg = 1.0
negative-guidance-strength = 0.2
negative-guidance-steps = 5
```

During the first `negative-guidance-steps`, Imago evaluates the positive
and negative conditioning independently, adds
`strength * (positive - negative)` to the positive output, and returns that
result without mean, standard-deviation, or rescale adjustment. Later steps
evaluate only the positive branch. Within a guided step, strength `0.2` is
mathematically equivalent to ordinary CFG `1.2`. A step value above the active
schedule covers every available step; strength `0` disables the second DiT
evaluation entirely.

`negative-guidance-strength` accepts `0..1` and cannot be combined with CFG
above 1. The same guidance is applied to text-to-image, Identity Edit, and tiled redraw
redraws. ASCII or Chinese commas and semicolons, plus newlines, separate
negative concepts. Override the TOML value for one CLI image:

```bash
imago --config FILE \
  --prompt "A studio portrait with natural hands" \
  --negative-prompt "extra fingers, blurry face"
```

Individual concepts can use positive magnitudes in the separate negative
prompt, for example `(extra limbs:1.4), (bad reflection:1.1)`. Each magnitude
scales that concept's Qwen hidden-state displacement from a length-matched
neutral row before the independent negative DiT pass. Unweighted concepts use
`1.0`. Fixed negative conditioning is cached by exact prompt text, so subsequent
generations also reuse its prepared DiT context. If
`negative-guidance-strength = 0` and ordinary CFG is also `1`, the negative
branch is skipped completely.

### Visual relay

Visual relay is a reusable two-stage translation engine rather than a fixed
image style. The `visual-relay@1` and `visual-relay-4k@1` service profiles
currently supply a tested flat caricature-to-photograph preset, while the
engine accepts independent source- and target-medium prefixes so future
presets such as illustration-to-3D do not require another inference
implementation.

The user's prompt remains one unchanged string. Stage one prepends the source
medium instructions, and stage two prepends the target medium instructions to
that same prompt. Both stages use the same selected user LoRA stack, trigger
words, seed, step count, sampler, and scheduler. The default is
`er_sde`/`beta` at 8 steps; Illustrator LoRA and prompt adherence are not
added internally.

Studio publishes separate source- and target-medium selectors. Built-in source
templates include editorial caricature, graphic novel, and animation
keyframe; target templates include cinematic photograph, cinematic 3D, and
editorial illustration. The instruction text remains visible and editable.
Editing either template changes that side to `Custom`. Jobs, recipes, retries,
and remixes store the full source and target prefixes rather than only a
preset ID, so a saved render remains reproducible if the built-in template
catalog changes later. Each prefix is limited to 4,096 characters.

```toml
config-schema = 6
pipeline-profile = "visual-relay"
profile-revision = 1
```

`visual-relay-mode` has three values:

| Mode | Conditioning path |
| --- | --- |
| `off` | Direct Krea 2 generation |
| `fast` | 1024-class source → Depth Anything V2 Large → grounded source + Krea 2 Depth ControlNet-LoRA |
| `fidelity` | Fast path + Identity Edit adapter + 1024-class clean-latent source at boost `0.5` |

Fidelity enables Identity and clean-latent together; the unsupported
clean-latent-without-Identity combination is not representable. Relay jobs use
one image per batch, full denoise, CFG 1, and at most 4.3 million target pixels.
Use SeedVR2 after the relay for larger delivery sizes. Tiled redraw, prompt
adherence, seed variance, negative guidance, and separately
uploaded Identity references are rejected because they do not preserve the
validated two-stage conditioning contract.

The source intermediate and normalized depth map are available as
`relay_source` and `relay_depth` stages when intermediate saving is enabled.
Generation metadata records both rendered stage prompts, the ControlNet and
depth estimator identifiers, and whether the atomic Fidelity path was active.
The relay's DiT is isolated and discarded after each job so its internal Depth
and Identity adapters cannot leak into ordinary generation.

### Identity edit

Identity edit is not ordinary img2img: the reference enters Qwen3-VL for
semantic grounding and also enters the DiT as clean VAE tokens. Source tokens
use RoPE frame 1 (and optional frame 2), while the noisy target remains frame 0.

```toml
config-schema = 6
pipeline-profile = "balanced"
profile-revision = 1
reference-mode = "identity"
reference = [
  "subject=/data/imago/faces/subject.jpg",
  # "scene=/data/imago/scenes/scene.jpg",             # optional two-reference mode
  # "subject_mask=/data/imago/faces/subject-mask.png", # optional boost mask
]
```

Identity Edit is one of Krea 2's declared reference modes, an independent
conditioning layer over a compatible service bundle. `reference-mode`
selects it for every service render, and each `ROLE=PATH` entry of the
`reference` list supplies an image for a role the mode declares. It selects Euler/simple, drops the configured LoRAs, and
applies the bundle's identity adapter with fit geometry, 512 px grounding, and
neutral reference boost. Tiled redraw is rejected in identity edit mode, so
use it with profiles such as `fast` or `balanced`. Remove `reference-mode` to
return to text-only rendering.

In two-reference mode, the `scene` reference is optional and the `subject`
reference remains required. The runtime orders the scene first and
the subject last. One subject reference is broadcast across the configured
output batch. References use the training-matched v1.2 pixel-space geometry.
`edit-subject-boost = 1` is neutral, `4` is a strong likeness preset, and
values above 10 tend to over-copy.
`edit-scene-boost` independently controls the scene reference. A grayscale
subject boost mask restricts subject fidelity to selected regions and receives
the same pixel-space transform as the subject. Neutral boosts retain
the fused FlashAttention path; non-neutral boosts require an additive attention
bias and are materially slower at native 2048-class resolutions.

Grounding at 384–768 px is in-distribution; 512 can improve stubborn scene
changes, while 1024 can improve face detail. Keep generation at or below about
2 MP. Euler is recommended because SDE noise can disrupt the reference-copy
channel. Turbo normally uses CFG 1; Raw supports CFG above 1 and Imago
automatically grounds the negative prompt on the same references. The edit
path currently rejects tiled redraw because its tiled diffusion pass does
not carry source tokens; SeedVR2 and the final non-diffusion blend remain
available.

Use a concise restaging instruction such as `Create a photo of this person at
a night market.` Describe the intended change rather than adding repeated
identity, pose, or background-preservation clauses; unspecified content is
preserved by the edit conditioning. For a substantial pose change, state the
framing and action explicitly. If the subject reference pose dominates, lowering
`edit-subject-boost` from 4 to 3 and `edit-grounding-px` from 768 to 512 gives
the target more freedom.

The built-in edit system prompt tells Qwen to focus on stable facial structure
and ignore expression, gaze, hair, accessories, makeup, pose, body, clothing,
background, lighting, camera angle, and composition. The generation prompt
controls all of those ignored attributes. Set `edit-system-prompt` to a
non-empty string only to override this behavior.

While edit mode is enabled, `edit-prompt-prefix` is prepended once before Qwen
encoding to assign only the reference facial identity to the main female
character. Set it to an empty string to disable automatic prefixing. Normal
text-to-image prompts are never changed. The DiT still receives VAE tokens for
the complete reference, so use a tightly cropped face reference when strict
face-only transfer is required.

A native 2048×2048 edit is 4.19 MP and exceeds the recommended range, which can
produce split or duplicated subjects. For a final 2048×2048 image, generate at
1408×1408 (1.98 MP) and enable SeedVR2 with a 2048 px target instead.

The Qwen checkpoint must include `model.visual.*` tensors. Vision weights are
loaded lazily only when edit mode is enabled, so text-to-image startup and VRAM
behavior are unchanged. Attribution and the retained Apache-2.0 license are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Style Reference

Style Reference transfers the visual language of one or two uploaded images
without treating either image as an identity or depth input. Studio exposes it
inline in the Style section and preserves image order. It retains the selected
Krea 2 checkpoint, sampler, and scheduler while adding the internal Ostris
protocol adapter at strength 1 and enforcing eight steps, CFG 1, Standard
performance, Stable variation, batch size 1, and no KV cache. One enabled LoRA
whose validated `.imago-collection.json` declares `kind: "character"` may stay
active. Additional published LoRAs may stay active only when their item
compatibility declares `style_reference: true`; collection-level flags do
not opt items in, so future additions require their own evaluation. All
retained adapters preserve their strengths and trigger buckets and are merged
in stack order before Ostris. A second character, an unregistered LoRA, or a
published LoRA without that explicit capability is rejected. The normal
16-adapter request limit still applies.

All 76 deployed character LoRAs match Moody Krea 2 Mix V5's targets and tensor
shapes. Controlled H100 probes additionally cover full-matrix LoKR, rank-32
LoRA, and rank-48 LoRA characters combined with Style Reference. Each
combination retained character identity without load failures or structural
artifacts. Strong identity adapters can reduce the visible style-transfer
effect at strength 1; this is weighting competition, not execution
incompatibility. Full-matrix LoKR adapters merge into BF16/FP16 foundation
weights or retain compute-dtype Kronecker factors beside packed FP8/INT8
weights, without expanding or requantizing the base model. Separate probes
cover both Krea 2 Turbo and Moody Krea 2 Mix V5; Moody retains its normal
ER-SDE/simple sampling path.

All 36 deployed Loraholic adapters are explicitly approved: 27 Human controls,
7 Image controls, and the Wetness and Candid styles. They are 256-target
rank-1 through rank-8 LoRAs whose targets and tensor shapes fully match Moody
V5 and overlap the Ostris adapter. H100 comparisons confirmed that Hair length,
Brightness, and Candid remain directionally effective alone and together with
a character plus Style Reference. The combined stack remained stable and kept
the reference's palette and geometry; sampling stayed near 5.1 seconds with
the same 26.37 GiB peak allocation as the baseline.

Upload each image through `POST /v1/identity-references`, then submit its opaque
managed id in order under the `style` reference mode:

```json
{
  "prompt": "A glass observatory at dusk",
  "references": {
    "mode": "style",
    "images": {
      "style": [
        "32-character-first-reference-id",
        "32-character-optional-second-id"
      ]
    }
  }
}
```

A request selects one reference mode, so Style Reference is mutually exclusive
with Identity Edit and Structure Control.
Fast, Explore, Visual Relay, negative guidance, seed variance, prompt-adherence
shaping, tiled redraw, ColorMatch, and LoRAs without explicit
Style Reference compatibility are also excluded. SeedVR2, Blend, final cleanup,
and tonal balance remain available. Queue snapshots retain the ordered managed
ids, compatible LoRA stack, and trigger buckets across restarts and protect
active reference files from pruning. Generation metadata records each id,
prepared filename, SHA-256 digest, protocol, adapter identities, and immutable
execution-plan fingerprint; Gallery can therefore show provenance and restore
available references for remixing.

References are transient job inputs, not recipe-owned settings. Studio disables
recipe management while the mode is active, stores the current references in
the tab draft, and excludes them from saved recipes. Compare and MCP remain
direct-text-only and do not expose Style Reference.

Internally Qwen3-VL sees labeled `Picture N:` inputs, while the DiT appends
their clean VAE tokens after the noisy target. Reference tokens use independent
RoPE frames, remain conditioned at timestep zero, and are removed from the
denoiser output. The Qwen view is capped at `384 × 384` total pixels and the
VAE view at one megapixel; neither path upscales a small source.

### Where the time went

Baseline official SeedVR inference took **88 s / 62.8 GB**. Six optimizations
reduced that cost:

1. **Spatial VAE tiling** (`seedvr2/vae/tiling.py`, ~10 s and 35 GB). The
   official repo only has whole-frame VAE. The default uses 1088 px tiles with
   64 px overlap (a 1024 px stride) and is numerically stable.
2. **numpy pin** (~1.5 s). `color-matcher`'s `hm-mkl-hm` transfer was ~1.7×
   slower on numpy 2.4 (5.9 s vs 3.5 s on a 2496² image). `pyproject.toml` now
   pins numpy `>=2.5.5,<2.6`; re-measure that transfer before moving past 2.5.
3. **Regional `torch.compile`** (~7 s warm). The 28 repeated Krea2 blocks share
   one dynamic compiled graph across base and tiled redraw resolutions. The RealPLKSR
   4× model runs channels-last and compiled. Model upscaling, for the final
   blend and before tiled redraw, uses 1056 px tiles (544 px for transformer
   architectures, 416 px for ATD) and halves the tile after a CUDA OOM. Tiled
   redraw's separate diffusion tile geometry is unchanged.
4. **Cross-image batching**. RealPLKSR and tiled redraw submit corresponding tiles
   together. Independent `ColorMatch` transfers run on four CPU workers; at
   batch 4 this reduced that stage from 8.0 s to 2.6 s. Tiled model upscaling
   now caches one broadcast feather mask per tile shape and uses a single-channel
   denominator instead of rebuilding batch/channel copies. At the real 2496 px
   input size this reduced the H100 upscale from 2.32 s to 2.07 s with bit-exact
   output. Batched PIL/Lanczos and tiled redraw image operations use up to four workers;
   a four-image 4096→2048 Lanczos resize fell from 2.13 s to 1.10 s, also exactly.
5. **Native GQA and static-input reuse**. Krea2 passes its 48 query heads and
   12 KV heads directly to SDPA instead of materialising four copies of K/V.
   Prompt fusion, resolution-dependent RoPE, and sigma schedules are cached
   across identical tiled redraw tile calls, and the ancestral sampler no longer
   evaluates CUDA sigma scalars as Python booleans. On H100, four repeated
   tile-setup calls fell from 11.21 ms to 2.74 ms.
6. **Native SeedVR2 layout operations**. Hot-path channel and video-axis
   rearrangements use PyTorch `movedim`/`permute` directly without changing
   tensor values.

For a locally supplied mixed-FP8 SeedVR2 checkpoint (none is provisioned),
`seedvr2-fp8-backend = "auto"`
chooses native FP8 on Ada/Hopper/Blackwell (CUDA capability 8.9+). On older
GPUs it chooses the faster BF16/FP16 conversion when the converted checkpoint
plus 12 GiB of runtime headroom fit in currently available memory, then falls
back to Marlin W8A16. CPU and unsupported GPUs use conversion because no packed
kernel is available. BF16 Marlin requires Ampere or newer; FP16 Marlin supports
CUDA capability 7.5+. The setting can also force `native`, `marlin`, or
`convert`; unsupported forced modes fail explicitly. Marlin keeps 285 aligned
linear weights in FP8, while the one unaligned input projection and the mixed
FP16 block use ordinary compute-dtype linear layers. Marlin now requires a
separately installed `sgl-kernel` build matching PyTorch's C++ ABI.

Measured on the A100 80 GB at the real 4096² SeedVR2 stage:

| Mixed-FP8 backend | DiT storage | Warm peak VRAM | Warm stage time |
| --- | ---: | ---: | ---: |
| BF16 conversion | 15.36 GiB | 24.34 GiB | 16.34 s |
| Marlin W8A16 | **7.90 GiB** | **16.96 GiB** | 17.76 s |

Marlin saves 7.38 GiB of peak memory with an 8.7% stage-time cost on A100.
Against conversion, the decoded output measured 0.18/255 mean absolute pixel
difference, 14.59/255 localized maximum, and 0.99977 cosine similarity. This is
a weight-memory optimization rather than the fastest choice on a high-memory
A100. Consequently, `auto` selects conversion when the memory check passes.
Force Marlin when several models must remain resident or when VRAM pressure
matters more than the small throughput loss. The FP16 checkpoint remains the
default.

SageAttention 2.2 was built locally and measured at the real Krea2 shape
(48 heads, head dimension 128, about 6.6K tokens): **5.81 ms SDPA vs 5.31 ms
Sage**, only 1.09× at the attention kernel and under one second end-to-end.
It also changes attention output (correlation 0.99993), so the pipeline deliberately
keeps exact PyTorch SDPA. FlashAttention 2 and xFormers use effectively the same
kernel path as modern PyTorch SDPA on this A100.

A `torch.compile` probe on repeated SeedVR2 blocks improved a warm 256 px H100
run by 1.12×, but changed the result by 0.27/255 mean absolute error
(13.45/255 maximum). It therefore remains disabled; the small gain does not
justify a quality-changing default. Larger 1536/2048 px SeedVR2 VAE tiles were
also rejected: at 4096 px they were slower than the default tiles, consumed
more VRAM, and changed decoded pixels.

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
  "/data/imago/prompts/**/*.txt",
  "/data/imago/campaign.prompts",
  "!/data/imago/prompts/archive/**",
  "!/data/imago/prompts/**/draft-?.txt",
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
`state-dir` persistent. `media-dir/source`, `media-dir/jobs`, and
`media-dir/idle` contain catalogued images; `media-dir/evaluations` holds
uncatalogued probe evidence. The media directory may be removed while the
service is idle without losing queue completion state.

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
directly below `media-dir/idle`, so they do not appear in Studio's submitted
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
files placed under `/data/imago/prompts` are consumed recursively and images are
written under `/data/imago/media/source/<hostname>`; submitted jobs use
`/data/imago/media/jobs` and idle generation uses `/data/imago/media/idle`. The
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

### Local HTTP service API

Service mode and its submitted-job output root use flat TOML keys:

```toml
service-mode = true
api-host = "127.0.0.1"
api-port = 8787
media-dir = "/data/imago/media"
default-recipe-id = "default"
```

Probe and benchmark tools write their evidence below
`/data/imago/media/evaluations`. This subdirectory is not a catalog root, so
probe images never appear in Gallery.

| Setting | Default | Meaning |
| --- | --- | --- |
| `service-mode` | `false` | Run the API alongside source/theme processing. The installer seeds a new node's configuration from the repository `imago.toml`, which sets this to `true`. CLI `--prompt` and `--reset-status` never start the API. |
| `api-host` | `"127.0.0.1"` | Numeric loopback IPv4 or IPv6 address. Hostnames and non-loopback addresses are rejected. |
| `api-port` | `8787` | Unused TCP port from 1 to 65535. The installer never rewrites an existing configuration, so a custom port is kept. |
| `decode-vae` | unset | VAE used only for final pixel decoding; unset uses the model bundle's `decode_vae` component, else `vae`. Studio and submitted jobs may select another compatible checkpoint without changing the `vae` used for image/reference encoding. |
| `media-dir` | `"media"` | One storage root with managed `source/`, `jobs/`, `idle/`, and uncatalogued `evaluations/` subdirectories. |
| `default-recipe-id` | `"default"` | Stable internal id of the immutable Original recipe. The active default recipe is selected in Studio and persisted in `recipes.json`. |

There is intentionally no TLS and no sign-in. Loopback-only binding is
therefore mandatory; use operating-system access controls or an authenticated
local proxy if another trust boundary is needed. The only credential the API
checks itself is a personal access token (see below). Source service mode requires
`reconcile-interval > 0` so watching stays active. When a finite theme reaches
`prompt-count`, generation becomes idle but the API continues running.

Every request must carry exactly one `Host` authority matching the configured
numeric loopback address and listening port. This prevents a browser from
crossing the unauthenticated local API boundary through DNS rebinding. A
reverse proxy must replace the upstream authority, for example:

```caddyfile
reverse_proxy 127.0.0.1:8787 {
	header_up Host 127.0.0.1:8787
}
```

#### Access tokens for scripts

Scripts have no browser session, so they authenticate with a personal access
token. Create one in Studio (the key button in the side rail) or on the node:

```bash
imago --config /data/imago/imago.toml --create-access-token "nightly batch" \
  --access-token-scope write --access-token-days 90   # 0 never expires
imago --config /data/imago/imago.toml --list-access-tokens
imago --config /data/imago/imago.toml --revoke-access-token ID
```

The secret (`imago_pat_…`) is printed once; only its SHA-256 hash is stored in
`state-dir/access-tokens.json`. Send it as a bearer token:

```bash
curl -H "Authorization: Bearer $IMAGO_TOKEN" https://imago.example.com/v1/images?limit=10
```

A `read` token may only issue `GET` and `HEAD`. Every request whose
Authorization header contains `imago_pat_` must carry exactly one live token,
or it is refused with `401`; requests without one are unaffected. Tokens are
listed, created and revoked only from a request without a token. For scripts to
reach the API through an authenticating proxy, let `/v1/*` requests that carry
such a token past its sign-in; Imago then verifies them. With caddy-security:

```caddyfile
@api {
	path /v1/*
	not header Authorization "Bearer imago_pat_*"
}
@page not path /v1/*
authorize @api with api_policy
authorize @page with browser_policy
reverse_proxy 127.0.0.1:8787 {
	header_up Host 127.0.0.1:8787
}
```

#### Trash

Deleting images in Gallery (or with `DELETE /v1/images/{id}` and
`POST /v1/images/delete`) moves them to a trash inside their output root
(`media-dir/<root>/.trash/`). Gallery's trash button lists them, restores them
to their original path and ID (favorites included), or deletes them for good.
Entries are removed automatically after 30 days; until then they still use disk
space. The API is `GET /v1/trash`, `GET /v1/trash/{id}/thumbnail`, and
`POST /v1/trash/restore`, `/v1/trash/purge` (both `{"ids": [...]}`) and
`/v1/trash/empty`.

Open `http://127.0.0.1:8787/` for the bundled Imago Studio interface. It
provides responsive Studio, Gallery, and Compare workspaces over the same-origin API,
including advanced generation overrides, live worker progress, durable recent
jobs, generation metadata, downloads, image deletion with a restorable trash, and persistent
configuration matrices and LoRA strength sweeps. Studio reads
`GET /v1/defaults` and prefills every setting with the value the service would
have applied, so the form shows real numbers instead of "Default" placeholders.
Recipe-aware discard actions restore the selected recipe, while temporary
settings can be discarded back to the active default. The workspace
organizes its right-side inspector as Base generation, Style, Character,
Refine & upscale (the Image pipeline), Image enhancements, Negative prompt, and
Saving. Base generation groups model selection, the model's workflow choice,
and the steps slider. Its Advanced settings disclosure contains sampler, scheduler,
CFG, and decode VAE. Advanced generation and DLSS settings share one disclosure
component; invalid advanced fields automatically reveal themselves before focus.
Mode-controlled sampling is explicitly identified, and switching back to
Standard restores the previous editable sampling settings.
Image enhancements groups optional cleanup,
tonal correction, and DLSS in execution order, with detailed DLSS controls collapsed
until requested. Inspector fields share the compact typography of Image and Human
controls, with 28-pixel desktop inputs and matching dropdown menus. All sliders
reuse the shared slider styling; touch inputs retain 44-pixel targets and text
entry avoids mobile browser auto-zoom. The built-in anatomy filter belongs to
Negative prompt; the file format belongs to Saving. Negative text and its guidance settings
have their own section. Image pipeline contains the
framing, processing type, calculated final size, conditional blend
status, and Visual guidance.
Visual guidance is shown only when the selected output processing does not use
tiled redraw; choosing a tiled-redraw type turns active guidance off before
hiding its controls. Stage parameters, precision, memory, and fallback choices
remain service-managed. Base generation exposes one model-declared workflow
choice instead of another sampler matrix; for Krea 2 its **Sampling** dropdown
offers Standard, Fast, and Explore. Fast selects a fixed four-step distilled Euler/simple kernel. Explore
selects Standard performance, removes the inherited creative stack, and uses
an eight-step Euler/simple program with SDA active only for the first two
steps. Choosing Fast or Explore turns reference guidance off and disables the
fixed sampling controls; both modes reject tiled redraw because it would add a
second diffusion pass with a different schedule. Choosing a style or reference
returns to a compatible Standard path. Drafts, recipes, queue reuse, metadata Remix, and recipe
fingerprints preserve the workflow field.
The workspace
retains unsaved prompt and configuration edits through navigation
and reloads within the browser tab; this draft is kept in session storage,
not on the server or shared across tabs. Edits stay local to the composer and
storage writes are debounced for 400 ms, with pending changes flushed on
navigation, unmount, and page hide. Only explicit edits override newly
loaded service defaults. The collapsed Negative prompt summary reports whether
text and negative guidance are active without exposing the prompt itself, and
job remixes restore both.
The defaults response also carries an `options` block describing what this deployment can
actually offer, so the composer only presents choices the service can honour:
framings, diffusion checkpoints, semantic LoRA collections, enhancement presets, conventional
upscalers, and SeedVR2 checkpoints are all read from the running service rather
than hard-coded. Studio compiles one named GirlsLike character, optional
Loraholic character-control sliders, and an ordered visual-style stack into the
existing `params.loras` job field. Character adapters start at their manifest
`default_strength`; selecting a character reveals a shared weight slider using
its `min_strength`, `max_strength`, and `step`. Weight changes retain the
character's trigger selection and survive drafts, recipes, and Remix. A zero
weight keeps the character selected so it can be adjusted again, but contributes
no adapter during rendering. Human controls are separate from named Character
selection. A control at zero is absent from the job rather than a no-op
adapter. Studio groups controls by their manifest category, shows common
Human and Image controls by default, and provides per-category switches to
reveal all controls or unlock full extreme ranges. Suggested slider segments
are green and unlocked outer segments are amber. Active uncommon controls
remain visible. All visual styles, including entries marked sensitive in
metadata, share the same Style picker. Each enabled LoRA owns an ordered
trigger bucket shown above the prompt: required alternatives select exactly
one by default, but their removable tag can intentionally disable the
automatic trigger without disabling the LoRA. Optional triggers are explicit
toggles, and removing a LoRA removes only its bucket. The user's prompt is
never rewritten; validated buckets are prepended only when the render is
encoded.
Delivery exposes PNG, JPEG, and WebP per job.
The configured job output root and subfolder remain service-managed and are not
shown in Studio. Saving Studio defaults also persists the selected image format.

The **Compare** workspace exposes two universal workflows. **Template matrix**
runs one to eight configurations over a reusable built-in prompt suite. The
planner uses one configuration-count stepper instead of separate capability and
comparison modes: one configuration automatically means capability evaluation,
while two to eight automatically means configuration comparison. The familiar
A/B setup remains the default, and C through H can be added for a wider matrix.
At count one, comparative attribution is hidden and one fixed configuration is
applied across the selected template. Each configuration selects its own
checkpoint and an ordered stack of up to four fixed-strength LoRAs, so the same
workflow covers model-only, LoRA-only, and combined configuration comparisons.
Six focused built-in
suites cover the capability families exercised by prior LoRA probes:

- **Visual effect and content retention** checks people, exact clothing,
  mature faces, motion, materials, surreal scenes, and a strict no-person
  clockwork-fox/red-plum still life for pure mechanical and object retention.
  This catches the wardrobe leakage, identity convergence, dropped objects,
  and subject replacement observed in style collections.
- **People and character consistency** checks a character across headshots,
  hair, full bodies, period settings, and multi-person scenes.
- **Human facial expressions · 32** keeps one adult face, camera, wardrobe,
  background, and lighting fixed while varying only observable brow, eye,
  cheek, mouth, jaw, gaze, and head-position cues. It spans neutral and
  positive affect, surprise, cognitive and social cues, self-conscious
  emotions, sadness, threat, aversion, and pain; Quick, Standard, and Deep
  cover nested 8-, 16-, and 32-expression sets.
- **Adult intimate expressions · 32** uses one clearly adult subject and a
  fixed private portrait setup to isolate observable facial cues across
  flirtation, desire, arousal, rising pleasure, climax, and afterglow. It is
  sensitive-only, requires explicit adult-content confirmation, and provides
  nested 8-, 16-, and 32-expression coverage.
- **Adult content and anatomy** spans nudity, female and male anatomy,
  partnered and group interaction, and bondage equipment.
- **Adult Chinese woman · 32 intimate poses** stresses participant count,
  limb ownership, pose topology, and contact placement over the complete pose
  catalog.

Quick, Standard, and Deep select nested coverage sizes within the chosen
suite. Every configuration must be unique. A single configuration is valid;
when there are several, each alternative must differ from configuration A.

Suite callers can send the complete matrix explicitly:

```json
{
  "kind": "suite",
  "configurations": [
    {"model": "base.safetensors", "loras": []},
    {
      "model": "candidate.safetensors",
      "loras": [{"id": "style.example", "strength": 0.75}]
    },
    {
      "model": "base.safetensors",
      "loras": [{"id": "control.example", "strength": 1.0}]
    }
  ],
  "template_id": "template.visual-content@1",
  "protocol": "quick",
  "seed_batches": 1
}
```

The eight-configuration ceiling is also constrained by
the final 64-render and 128 Mi-pixel budgets.

**LoRA strength sweep** fixes one checkpoint, an optional ordered LoRA stack,
and exactly one built-in or custom prompt. It then renders one distinct LoRA
at a configurable start, end, and step over one to four matched-seed batches.
Strength zero is always added as the adapter-off reference and the swept LoRA
cannot also appear in the fixed stack. The UI previews the exact schedule and
render count before submission.

Sweep prompt choices expose the selected LoRA profile's complete scenario set
and deterministic Quick recommendations. Required prompt-contract concepts are
inserted into applicable built-in prompts and into custom sweep prompts, and
the additions are retained in each case. Trigger isolation is an additive
`sweep_mode` that renders exactly three matched variants: LoRA off, LoRA on
without its trigger, and LoRA on with one published trigger. Omitting
`sweep_mode` retains the original strength-sweep behavior.

Template matrices accept one to four deterministic seed batches. Batch one
retains the original case IDs and seeds; later batches add stable seed
repetitions while remaining subject to the same 64-render and 128 Mi-pixel
limits. Preview plans report whether each alternative differs from
configuration A by one or multiple pixel-affecting variables. Multiple changes
remain valid but carry an attribution warning.
Setting
`strict_attribution: true` on a suite instead rejects any plan whose
difference count from A is not exactly one for every alternative. Each LoRA
addition, removal, or shared-LoRA strength change counts separately; changing
only the relative order of shared adapters counts as one LoRA-order change,
including when other adapters are added or removed in the same comparison.

Every variant in a template configuration group, or every strength within a
sweep batch, uses the same effective prompt, browser-safe stable seed,
dimensions, step count, sampler, and scheduler. When configurations require
different trigger words, the planner inserts one deterministic union into
every prompt and disables per-variant trigger reinjection, preserving
byte-for-byte prompt equivalence. The planner explicitly selects
`base-only@1`, clears unrelated LoRAs and negative guidance, and submits the
complete run through one atomic `SubmittedJobQueue.submit_many()` transaction,
including the persistent run plan. Comparison requests accept only the
`suite` and `sweep` kinds.

Every LoRA can own an independent `.imago-evaluation.json` contract that
selects a versioned profile, effect mode, strength schedule, trigger strategy,
target axis, required ordinary concepts, applicability, and optional canonical
sampling overrides. Invalid evaluation metadata never hides the adapter from
Studio. Compare instead reports it as invalid; an unprofiled adapter supports
only a generic Quick loadability check.

The shared evaluation catalog compiles typed semantic components into exact
English and Chinese prompts deterministically. A constrained coverage planner
selects profile-appropriate scenarios across framing, people count, era,
setting, light, pose, and declared semantic pairs without constructing a
Cartesian product. Quick is a strict prefix of Standard, which is a strict
prefix of Deep where the profile supports those protocols. Canonical sampling isolates the target effect. Sampling robustness rotates the
four strongest tested native pairs—Euler/beta, Heun++ 2/simple, exponential
Heun 2/SGM uniform, and DPM++ SDE GPU/simple—while preserving the paired
invariant inside every case. The custom-sampling panel also provides named
presets for the tested 1 MP, combined 2 MP base/quality-speed, LoRA-detail,
clean-output, and fastest-acceptable recommendations. Every finalist sampler
remains available for manual selection.

The versioned LoRA evaluation contracts validate published
strength ranges, sensitive-content requirements, trigger policy, and
applicability. Source hashes, fixed strengths, stack order, prompts, sampling,
and trigger choices enter the plan fingerprint.

The planner previews semantic coverage, compiled prompts, strength and sampling
schedules, render count, pixel budget, and a stable fingerprint before
submission. The submitted fingerprint must still match the resolved plan, so
metadata changes cannot silently queue work different from the preview. Results
form an edge-to-edge case-by-variant matrix with no card gaps; purpose, target,
strength, sampler, scheduler, seed, and fixed comparison invariants are
shown in compact captions below each image so evaluation pixels remain
unobstructed.

One run may contain at most 64 renders and 128 MiB-pixels. A strength sweep
supports at most 12 active strengths plus the zero reference and four seed
batches. These server-advertised limits are enforced again when previewing and
submitting; for example, the full 32-pose matrix fits at 1024 square but is
rejected at 2048 square.

Adult evaluation is an explicit opt-in. Its bilingual scenarios state
unambiguous adult ages and cover clothed, lingerie, partially clothed, nude, and
bondage states; aesthetic, erotic, and explicit intensity; female and male
sexual-organ detail; front, side, rear, low, and overhead viewpoints; dawn
through night; ancient, early-modern, and contemporary settings; and solo,
couple, and group compositions. Partnered and group scenarios explicitly state
consent. Quick uses four fixed diagnostic anchors, Standard broadens the
coverage without queueing the whole catalog, and Deep exhausts all adult
scenarios. Female-genital, male-genital, breast, anal, bondage, adult-style, and
adult-detail profiles keep purpose-specific prompts and checks. Sensitive LoRAs
and profiles containing only adult scenarios require `include_sensitive=true`.
Results are always WebP under
`media-dir/jobs/comparisons/<run-id>/<case-id>/<variant>/`. Compare resolves
them through the image catalog so thumbnails and generation metadata remain
available, but this dedicated evaluation tree is excluded from Gallery search,
browsing, and Gallery thumbnail prewarming. The
`comparisons/` top-level job subdirectory is reserved for this purpose and is
rejected in ordinary jobs and recipes. Comparison notifications reconcile
aggregate run progress, so one variant cannot report the entire run as complete
or failed. Run definitions and durable job IDs live beside their jobs in the
submitted-job SQLite database. Revisioned per-case reviews are stored in a
separate `comparison_reviews` table and are removed with their run. Exactly
two configurations retain blind A/B/same decisions, per-variant defect tags
and notes, plus candidate/hold/reject disposition. Single-configuration,
three-or-more-configuration, and strength-sweep cases use a preferred result
instead; multi-configuration blind review assigns a stable anonymous A–H order
per case. The API rejects payloads that mix those review modes.
`PUT /v1/comparisons/{id}/review` saves a review;
`GET /v1/comparisons/{id}/export?format=json|markdown` downloads a durable
review snapshot together with derived completion, A/B/same, per-tag defect,
and hard-failure counts. Hard failures are anatomy, artifacts, content loss,
identity, prompt-adherence, and trigger-leakage defects. The result toolbar
keeps management behind one
compact action: rename changes only the display name, **Use settings** opens a
fresh planner without mutating the retained run, and guarded deletion removes
one terminal plan with its exact WebP result tree. Retention keeps active runs
and prunes the oldest terminal plan and output tree above 200 runs. `GET
/v1/comparisons/{id}` reconciles current queue state and resolves completed
images dynamically, so restarts do not require a second result database.

Identity Edit remains available through the service API and configuration,
but it is not exposed as a separate top-level web workspace. Historical
Identity Edit job remixes return to Studio with their compatible generation
settings and omit the identity references. The API accepts one required subject
image, an optional scene image, and an optional subject mask. PNG, JPEG, and WebP uploads are validated,
EXIF-oriented, alpha-composited over white, converted to metadata-free RGB PNG,
and reduced to a 2048 px maximum side before being content-addressed under
`state-dir/identity-references`. The prepared preview is returned to API
clients. The 24 most recently uploaded references are available through the API
as cached 128 px WebP thumbnails.
Only the opaque reference id enters the public job request;
the immutable queue snapshot resolves it into the existing `WorkflowConfig`, so a
queued edit survives a browser close or service restart without accepting a raw
server path. Duplicate prepared images share one stored file.

Identity Edit renders stay within Krea 2's 2 MP edit limit. The same queue, worker, model cache, sampler, output
writer, SeedVR2, and blend pipeline are used; selecting the `identity` reference
mode only adds the bundle's identity adapter to that configuration. It selects
Euler/simple, neutral reference strength, and no configured LoRAs, and rejects
tiled redraw. The normal checkpoint, prompt guidance,
SeedVR2, Blend, and delivery behavior
remain available. Retry preserves the original
reference ids; recipes intentionally store creative settings rather than
personal reference images.

Style Reference is a separate inline workflow in Studio's **Style** section.
It accepts one required and one optional managed image, shows upload progress,
dimensions, replacement and removal actions, and lets two inputs be reordered.
Enabling it retains the selected Krea 2 checkpoint, sampler, and scheduler
while normalizing incompatible inherited settings to the eight-step, CFG-1
execution contract before submission. One selected character remains available
with its triggers. Studio also keeps only Style, Human control, and Image
control adapters carrying the server-published compatibility flag, and hides
unapproved choices while the mode is active. Disabling it restores the prior
form settings during the mounted session; after a reload the draft still
restores the references and validated Style Reference settings. Concrete images
never enter recipes.

Studio groups generated-reference Visual Relay and uploaded references under
**Visual guidance** inside **Image pipeline**, next to **Output processing**,
because both affect the same image path. Guidance appears only for compatible
output processing; a preset that enables tiled redraw turns guidance off and
hides it, while Base only, SeedVR2, and Blend remain compatible. Each relay mode
also publishes its compatible diffusion models, so changing checkpoints removes
unsupported choices before submission. Its two sources remain mutually
exclusive behind one master switch. When enabled, Studio asks for either
**Two-stage** or **Reference image** and renders only that source's controls:
Visual Relay generates an intermediate image first, while an upload replaces
that first stage with the user's prepared image. References parked by an
automatic compatibility change remain in the tab draft and return when the
user re-enables the compatible source; explicitly choosing Two-stage still
clears the uploaded reference. An uploaded reference uses Krea 2's `structure`
reference mode: the image goes directly through Depth Anything V2 Large,
grounded image conditioning, and the pinned Krea 2 Depth ControlNet-LoRA
before target sampling. The per-job request is:

```json
{
  "prompt": "Turn this composition into a paper diorama",
  "references": {
    "mode": "structure",
    "images": { "structure": ["32-character-reference-id"] },
    "variant": "fast",
    "strength": 1.0
  }
}
```

`variant` accepts `fast` or `fidelity` and defaults to `fast` when omitted. Fast uses grounded image conditioning plus
Depth. Fidelity atomically adds the pinned Identity Edit adapter and a clean
source latent with the configured reference boost, preserving identity and
source detail more strongly at additional runtime and VRAM cost.

Depth control uses batch size 1 and CFG 1, accepts strengths above 0 through
2, and cannot be combined with generated-reference Visual Relay, a separate
Identity Edit request, negative guidance, seed variance, prompt adherence,
or tiled redraw. The direct target is capped at 4.3 million
pixels; SeedVR2 can enlarge the result afterward. Queue snapshots retain the
opaque reference id and variant across restarts and protect active
references from pruning. Generation metadata records the input hash, reference
mode, variant and strength, Identity/clean-latent settings, pinned models, and
`control_source`, `control_depth`, and `base` stages.

The optional scene is a composition and environment reference, not a second
identity input. It can compete with an incompatible generation prompt, so omit
it when the prompt defines a different setting or layout.

Composing and watching share one
page: a compact 52 px sticky top bar carries navigation together with service
state, the current stage, and concise background-lane counts. It avoids a
full-width divider or duplicate progress hairline; its Queue button opens a
right-side drawer with the source or theme lane above a dense, filterable list
of submitted jobs. Studio, Gallery, Compare, and every other main route share
one `workspace-canvas` background token, while cards, inspectors, media, and
the top bar retain their intentional elevation surfaces. Those surfaces use
one semantic palette across views: `chrome-surface` for navigation,
`panel-surface` for drawers and inspectors, `control-surface` for inputs and
buttons, and `media-canvas` behind images. The drawer only
opens when it is asked for, so submitting a prompt confirms with a
notification instead of sliding a panel over the composer. When a render
finishes, its notification is itself the button: clicking anywhere on the
message opens the gallery with that image already on screen in the viewer. Queue rows lead
with the output or current state plus one clipped line of size, runtime or steps,
and age. Hovering or focusing the row exposes its prompt, model, pipeline, seed,
files, and exact timeline without widening the drawer, while expanding it keeps
the complete settings available. Compact labelled icon actions can open the
output, send the prompt and settings back to the composer, retry a failed render
with its exact original request, or cancel a job that has not started yet, and a
banner above the list clears the entire backlog behind one confirmation while
leaving running work to finish. The composer
uses a flat, paper-and-graphite workspace with a deep-green accent, shared
with Gallery and Compare in both light and dark themes. The workspace starts
with its recipe controls, without promotional headings or introductory copy.
Visible interface copy is task-oriented rather than implementation-oriented:
navigation names the destination action, background work is shown as jobs and
renders, advanced Studio fields describe their effect, and comparison review
choices state the recommendation they record.
On a desktop, the prompt canvas and configuration inspector scroll
independently. **Describe image** and **Generate** sit directly below the prompt
editor; image description opens as a focused dialog instead of expanding the
canvas. Narrow viewports use a single document flow: prompt, actions, then
configuration, without a floating action bar. Short desktop windows keep both
columns and allow the page to scroll when needed. Text editors use a single
border that changes color on focus, without an additional outline.
Size is chosen as a framing rather
than as pixels: a **Framing** dropdown lists every aspect ratio the service
publishes without exposing its internal base dimensions. Each entry leads with
a rectangle drawn to that ratio, so the shape of the render reads before any
technical settings do; descriptive names ("Widescreen", "Portrait Photo") are
dropped because the glyph already communicates the shape. Because a dropdown mounted in the narrow
settings rail would otherwise truncate its own options, every menu measures its
content and grows past its trigger, hanging from the trigger's right edge when
it would otherwise run off screen. The selected pipeline preset owns the base
render budget. **Tiled redraw** and **Maximum detail** both use the source
workflow's 1.5 MP base, 2× tiled redraw, and ColorMatch front half. **Maximum
detail** continues through SeedVR2 with a 4096 long-edge cap and the
4x-UltraSharpV2 Lite blend at factor 0.4; the bypassed SkinContrast branch from the source
workflow is not reproduced. Studio shows the calculated final output dimensions
directly below the ratio and preset while keeping base pixels, stage toggles,
models, factors, and other enhancement parameters internal, except the direct
model-upscale recipe's model and output longest side.
When the selected preset includes the final blend, a compact read-only blend
row appears in the same **Image pipeline** section; presets without that
stage omit the row entirely.
There are no manual width and height fields; a remix carrying a size this
deployment no longer offers gets its own **Custom** entry rather than leaving
the control looking unset. Standard **Steps** use a slider over the model's tuned band (6-12 for Krea 2,
defaulting to 8); Fast stores its fixed four-step
distilled contract in recipes. There is no seed field at all, because a fresh
random seed is what an interactive
composer almost always wants; a remix that carries an exact seed says so in a
small status strip with a **Randomize** action, so reproducibility stays
available without occupying the rail. Independently collapsible, framed sections separate **Base generation**,
**Style**, **Character**, **Refine & upscale**, **Image enhancements**,
**Negative prompt**, and **Saving**.
Each section shows its current values in a compact summary; **Expand all** and
**Collapse all** support detailed editing.
Closing a section never discards its settings, and validation reopens the
affected section and focuses its invalid control. The model is a
dropdown of recognized checkpoints of every installed model family under
`diffusion_models`, the **LoRA stack** blends installed adapters compatible
with the selected model together with an
independent strength slider each, spanning **-10 to 10** in 0.05 increments.
Negative strengths reverse the adapter contribution; recipes, defaults, and
image or job remixes preserve the signed values. CFG stays with Base generation,
while the negative prompt and negative-guidance controls share their own
section. Its editor is a
single-line text box with no resize handle; existing or pasted line-separated
concepts appear with comma separators. An untouched empty field shows
`Artifacts, text, blur` in full and fills it as editable text on first focus,
after service defaults have loaded. Existing prompts and explicitly cleared
values are preserved; the suggestion is not submitted unless accepted by
focusing the field. The identity-edit
adapter is deliberately absent from that list: the pipeline attaches it itself
whenever edit mode runs and discards any manual copy, so offering it would only
invite a selection the renderer overrides. The rail earns its width rather than
spending it: short controls are inspector rows with the label beside the
control instead of stacked above it, so every control in a panel lands on the
same edge and costs one row rather than two, and only the step slider, the
prompt fields, and the LoRA stack take the full width. Per-field guidance lives
in the label's info affordance instead of a standing line of prose under every
control, so the settings that matter stay on screen together; the hint text is
still attached with `aria-describedby`, so assistive technology reads it
whether or not the bubble is open. Configuration controls and their portalled
menus share a compact type scale; touch devices keep larger targets and readable
input text. Dropdown menus are rendered in a
portal, so no panel can clip them. Every overlay is portalled to the document
body for a second reason as well: the view wrapper animates a transform, and a
transformed ancestor becomes the containing block for `position: fixed`, which
otherwise anchored a dialog to the scrolled page instead of the viewport and
stretched it to the full height of the gallery.

The Studio treats reusable generation setups as **recipes**, not as another
advanced-settings subsection. A compact recipe bar spans the prompt canvas and
settings inspector: selecting one restores framing, step count, checkpoint,
LoRA stack and trigger choices, guidance, sampler, scheduler,
enhancement, and output settings. The positive prompt remains independent on
the canvas, never marks a recipe as modified, is never saved in a recipe, and
survives recipe switches. The negative prompt remains recipe data because it is
part of negative-guidance sampling. Recipe save buttons appear only when
settings require a decision. Editable recipes expose **Discard changes** and
**Save changes**; modified Original and temporary settings expose **Save as new
recipe** instead. Clean recipes show no save action. Low-frequency duplication,
default selection, and deletion live in a compact More menu. Naming or
duplicating opens a focused dialog with name and optional description; failed
saves retain both fields for correction. Choosing another recipe while settings
are modified opens a blocking dialog with Save and switch, Discard and switch,
and Cancel; Original and temporary settings can be named and saved as a copy
without leaving that dialog. Delete and **Set as default** use focused
confirmation dialogs rather than surprise actions or expanding the recipe bar.
Deleting preserves the current canvas settings as temporary work unless they
exactly match another saved recipe. The
built-in **Original** recipe is an immutable recovery point seeded during first
initialization: it cannot be updated, renamed, or deleted. Setting another saved
recipe as default changes only the persisted default pointer, so Original and
the selected recipe both remain intact. New submitted jobs and source/theme
renders immediately use the selected default without rewriting TOML or
restarting the service. TOML retains operational settings and the stable
internal `default-recipe-id` used to identify Original; source paths, state,
device/API settings, and source/theme output layout never become recipe data.
Recipes and the active default pointer live in
`state-dir/recipes.json`, written via a sibling temporary file,
because they are user data rather than service topology.
The recipe store and `/v1/recipes` contract use Recipe terminology
consistently.

The codebase carries no compatibility readers, aliases, or migrations for older
stored formats: each store accepts only its current schema (job requests 24,
generation manifests 20, comparison runs 3, source index 8, theme progress 3,
idle generation state 2, recipes 4, workflow templates 2, workflow runs 2,
edit sessions 1; see the `*_SCHEMA_VERSION` and
`*_STORE_VERSION` constants). When a
stored format changes, operators reset the job queues instead — export queued
and running jobs, retire the job databases (dropping completed jobs and
comparison runs), install the new release, and resubmit the exported jobs
through `POST /v1/jobs` so the current schema and configuration apply. The
installer refuses, before it drains the running service, a release that
cannot open a store (`imago --check-stores`), so the reset comes first. The
source index is not part of that reset because it records which prompt-file
lines have already rendered.

Gallery and Compare start with compact task controls instead of introductory
headings. Gallery keeps thumbnail density in a compact picker alongside search
and filters. Compare places Template matrix and LoRA strength sweep planners
beside run history in a collapsible right sidebar. One to eight compact
configuration cards combine one model with an ordered LoRA stack; secondary
explanations use help tooltips, and the sweep renders its schedule as
scan-friendly chips. Selecting a retained comparison closes the sidebar for an
unobstructed result surface, and selecting an image opens a fixed, full-viewport
single/group viewer. That viewer has no dedicated top bar: title, mode,
navigation, and close controls live in a compact adaptive side or bottom
region together with the selected result's metadata, purpose, and check items.
An `i` control on the selected image opens only its prompt in a scrollable
translucent layer over that image, matching the compact Comparison grid
interaction without changing the image layout. The viewer enumerates
row/column and right-edge/bottom-edge placements for every viewport shape,
maximizes the complete uncropped image
area, and uses a source-ratio grid with zero gaps or rounded corners between
results. Only complete regular grids are eligible, so a three-image group uses
a `3×1` or `1×3` strip instead of a `2×2` grid with a black unused cell. The
strip fills one available axis and remains centered on the other. The reserved
image track and panel placement are independent: the
panel itself is physically anchored to `top/right/bottom: 0` for a side layout
or `left/right/bottom: 0` for a footer layout, so centering and subpixel sizing
of either a single image or a same-case group cannot pull controls away from
the viewport edge. New and recent work share the sidebar through tabs. The
sidebar and result surface are
independent scroll regions, including while the sidebar is collapsed, and the
result surface uses four edge-to-edge images per desktop row. Result
annotations use a compact caption below each image rather than covering
evaluation pixels. Single images and result grids are centered on both axes
within the available image region. Grid, tile, media, and image boxes have no
gap, padding, or margin, so multi-image layouts always have at least one
directly joined row or column. The layout marks the axis that must touch both
edges and CSS forces that stage dimension to its grid track's exact `100%`,
avoiding paired subpixel gutters after centering. Single images and
same-ratio groups fill their already source-ratio-matched cells directly;
mixed-ratio groups retain contained images. The adaptive panel centers its
selected-result metadata, purpose, and checks within the available panel
content area.

The result toolbar has a dedicated Review switch. Review is off by default and
the review region is then absent from both the DOM and the result layout, with
no reserved height beneath the grid. Turning it on inserts the review region
flush beneath the result grid, where the blind-review control, case rows, and
overall decision form make one continuous, gap-free surface. Each case remains
independently collapsible, and unsaved drafts survive toggling the panel or
changing retained runs. JSON and Markdown exports live in the adjacent
overflow menu instead of occupying permanent toolbar buttons. Review and
overflow use the same compact icon-button geometry, with Review's active state
showing whether the panel is enabled. The result and planner headers share one
fixed height and surface treatment, so their dividing line stays aligned. Any
viewport space beyond a short result grid belongs to the ordinary results
canvas rather than a hidden review container. That canvas uses the same
`paper-sunk` background as the image grid, so there is no color seam below the
last row; only an enabled, rendered review panel paints a review surface. The
review form uses fixed-height, non-resizable note fields, a compact save action,
side-by-side variant defect groups, and a one-row overall decision/notes/action
layout when width permits; its container query collapses that layout cleanly
for narrow result areas.

On a wide screen the viewer uses a one-row 112–132 px bottom band when that
gives larger images; its metadata, purpose, and checks occupy the left side,
while the single/group browsing controls occupy the far-right side. A side
control panel is used only when it produces more complete image pixels; in that
right-side form, metadata stays centered while the entire title, single/group,
paging, and close control block is anchored at the lower-right. Narrow bottom
layouts stack metadata first and browsing controls at the very bottom, so
nothing is pushed past the viewport. The selected image's
prompt layer scrolls independently when its content exceeds the image. Images can be
paged by swiping the picture sideways as well as by the arrows and arrow keys.
A swipe has to travel at least 56 px and be clearly more sideways than vertical,
so a tap on a control and a vertical scroll of the prompt layer both still do
what they say; mouse drags are ignored so text selection keeps working.
Controls sized for a dense desktop rail — the segmented filters, the flag and
favourite badges, the small buttons — grow to a 36 px minimum wherever the
pointer is coarse, and the label info affordance keeps its glyph size while its
pressable area extends past it, so the inspector rows keep their alignment.
Every hint uses an in-app tooltip
instead of the platform `title` bubble, so hints appear instantly and share the
interface typography. Studio can optionally queue every non-empty prompt line
as a separate job with the same generation settings. This multiline mode
accepts up to 2 MiB of UTF-8 text in total while retaining the submitted-job
limit of 32,768 characters for each individual line. **Describe image** opens an inline panel within the
prompt workspace, without a modal, focus trap, or page scroll lock. It accepts a PNG,
JPEG, or WebP from the file picker, drag and drop, or an image pasted directly
into the prompt field. The service passes it in memory to the resident
Qwen3-VL-4B vision model and returns an editable, generation-ready description;
the existing prompt is not replaced until the user explicitly chooses
**Use as prompt** or **Replace prompt**. Uploads are limited to 20 MB and 40
megapixels, are never written to disk, and are serialized with generation so
the vision request cannot race the renderer for GPU memory. A request waits for
the active render to finish, then runs before the next background source/theme
item so a continuous queue cannot starve the interactive action. The
interface subscribes to `GET /v1/events`, so worker progress, queue
transitions, and new images are pushed rather than polled; job outcomes surface
as keyed notifications. A normal job replaces its queued notification through
generation and completion, while every image in one comparison run updates one
shared comparison notification. Polling resumes
automatically only when the stream is unavailable. Gallery tiles stream 256/512
px WebP thumbnails through `srcset`, opening an image loads a 1024 px WebP
preview, and the original file is fetched only when the full resolution or a
download is requested. Original and thumbnail URLs carry the image record's
opaque `revision` token, and versioned thumbnails are served as immutable with
a long `max-age`, so a repeat visit renders the grid from the browser cache
without a single round trip; replacing a file changes the token and URL. Every
image response also carries an `ETag`, the server speaks HTTP/1.1 with
keep-alive and disables Nagle delays so small responses do not stall on a
reused connection. Thumbnail encoding runs outside the catalog lock behind a
per-file gate and a shared four-encode limit, so concurrent tiles are encoded
in bounded parallel work and a duplicate
request waits for the in-flight encode
instead of repeating it. Tiles are also encoded ahead of demand rather than on
first sight: publishing a rendered image queues its gallery sizes on a small
pool of daemon workers, and the service warms whatever the existing library is
still missing once at startup. Visible requests take priority over newly
published images, which take priority over background library warming.
Generating a tile costs roughly 90 ms, almost
all of it decoding the 4096 px original, which a gallery page would otherwise
pay for every visible image at once — measured on this catalog it moved the
median tile from 622 ms to 29 ms. When a larger tile is already cached the
smaller sizes downscale that instead of decoding the original again, which is
about four times cheaper. The listening socket also raises its accept queue
well above the 5 that `socketserver` defaults to; an overflowing queue is
dropped rather than refused, so a burst of connections used to stall on a
client's SYN retransmission for a full second.
Completed output paths are inserted into the catalog
directly before the image event is published; periodic directory scans still
recover external filesystem changes without putting a full walk on every
render's critical path. Scans run outside the record lock and merge concurrent
publications and deletions before replacing the snapshot. Sorted catalog
views, revision-keyed metadata, and search documents are reused; a bulk action
reconciles missing IDs once and removes cached thumbnails in one directory
pass rather than once per image. Startup backfill also prunes orphaned and
obsolete-revision thumbnail files after
a complete catalog scan; it also removes interrupted thumbnail encodes older
than an hour. In-flight encodes, active revisions, and unrelated files are
preserved. On the roughly 700-image local catalog,
requests separated by the reconciliation interval fell from 149-173 ms to
43-71 ms.

Memoized workspaces and image cards also keep worker
status updates and unchanged catalog records from rerendering the gallery. The
grid mounts only viewport rows plus a small overscan and any focused row;
loaded image records remain available for range selection and viewer paging.
Row geometry follows the measured responsive CSS grid, with scroll anchors and
keyboard focus preserved when rows are retired.
The production build emits gzip sidecars for hashed JavaScript and CSS assets;
the service negotiates them with representation-specific ETags and `Vary:
Accept-Encoding`. The original files remain available for clients that do not
accept gzip. Generation-data responses also support conditional ETag requests.

Gallery search runs against the complete server catalog — including unloaded
pages — and matches prompts, negative prompts, filenames, folders, and model
names, with separate Studio and Source filters. Metadata search documents are
indexed lazily by image revision so normal browsing has no indexing cost and
repeat searches do not reopen image files. The checkbox button in the Gallery
header turns the grid into a selection surface: clicking a tile marks it
instead of opening it, shift-clicking extends the run from the last marked
tile, and **Select loaded** takes everything fetched so far. The selection can
then be downloaded as one ZIP grouped by origin or deleted in a single request
behind a confirmation, which keeps clearing a bad batch to a couple of clicks
rather than one dialog per image. Bulk delete answers what to throw away; the
heart on a tile answers what to keep. Saved images are recorded in
`state/favorites.json` by catalog id, so a mark survives a restart, and the
heart in the Gallery header filters the grid down to them. Marks are written
through optimistically and roll back with a notification if the service rejects
one, and deleting an image — singly or in bulk — drops its mark so the count
cannot drift.
The image dialog keeps every control — browsing, favourite, describe, full
resolution, download, delete, and close — on one icon toolbar above the
artwork, split by a hairline into creative actions and file utilities, so
nothing overlaps the image and the metadata column scrolls independently
beside it. Each fact is stated once: the header carries the filename, origin,
true pixel size, format, byte size, and modified date, plus a badge saying
whether the preview or the original is on screen, and clicking the filename
copies the full path. The side column opens on a single **Prompt** panel with a
**Recorded** / **Described** toggle rather than two lookalike prompt blocks, so
the stored prompt and a fresh description share one surface and both can be
copied. **Describe** reads the image with the same resident Qwen3-VL-4B model
as the composer, but by catalog id, so an existing render is turned back into
an editable prompt without uploading a single byte; it switches the panel to
the **Described** tab so the result is never hidden below the fold, and can be
sent straight to the composer as a remix. Delete confirmation is anchored
directly under the header instead of inside the scrolling column, so pressing
Delete always shows its prompt. When portable generation metadata is present,
its Remix action sends the prompt, exact seed, dimensions, and compatible
sampling settings back to Studio for review without submitting a job
automatically.
The interface ships a light and a dark
theme in an "aurora studio" look — cool graphite neutrals lit by a fixed
violet-to-cyan gradient field, soft squircle surfaces, pill controls, and a
violet-to-fuchsia accent ramp — with locally vendored Inter and Space Mono
webfonts, so it never issues an external request. The UI is a prebuilt static bundle inside the Python package;
production deployment does not install Node.js or run a frontend build.

Local clients can submit a prompt plus an allowlisted `params` object and an
optional safe output subdirectory. Submitted jobs form a persistent
high-priority FIFO lane: an idle worker starts one immediately, while a busy
worker finishes its current source, theme, or submitted render and then runs
submitted jobs before taking more source/theme work. A running GPU call is
never interrupted.

Omitted parameters inherit the effective service configuration. At submission,
`"random"` is resolved to a concrete 64-bit seed and the complete
pixel-affecting generation configuration is stored with the job. A restart or
later TOML generation-setting change therefore cannot alter queued pixels.
Server-owned runtime settings—including `model-root`, device, output format,
and `media-dir`—are intentionally resolved from the current configuration
when the job runs. Unknown fields are rejected rather than silently ignored.
`model` is a model ID: a checkpoint path below `model-root/diffusion_models`
of at most a family directory and a file (for example
`krea2/krea2-moody-mix__v7.0-bf16.safetensors`), or a bundle's model ID such
as `moss_image_sft`; absolute paths, `..` and backslashes are rejected. Each
backend caches one runtime, so switching models replaces it; shared components
stay resident until residency evicts them (see Pipeline architecture).

| Job parameter | Accepted value |
| --- | --- |
| `seed` | Base-generation unsigned 64-bit integer or `"random"` |
| `workflow` | A workflow the selected model publishes in `/v1/defaults` (`standard`, or a model's own such as Krea 2's `fast` and `explore`); switching it applies that workflow's sampling |
| `width`, `height` | Supplied together, within the selected model's resolution policy (its side multiple, maximum side and pixel count; at most 4096 and 16,777,216 pixels by default) |
| `steps` | Integer from 1 through 100 |
| `batch_size` | Integer from 1 through 8: images rendered together from this prompt, seeds `seed` … `seed + n − 1`; defaults to the service's `batch-size`. Not accepted with drafts, Visual Relay, structure control, or Style Reference, and not stored in recipes |
| `model` | Existing model ID under `diffusion_models`, not a path |
| `loras` | Ordered array of at most 16 `{"name", "strength", "triggers", "trigger_disabled"}` objects; each name is an existing ID under `loras`, strength is finite with magnitude at most 10, and `triggers` is that LoRA's validated string bucket. `required_one` metadata requires exactly one published trigger unless the object explicitly supplies `triggers: []` with `trigger_disabled: true`; `optional` accepts an explicit subset. A top-level empty array disables every inherited adapter. |
| `negative_prompt` | String up to 32,768 characters; an empty string clears the service default. `(concept:weight)` weights are read only by models whose `/v1/defaults` backend entry sets `weighted_negative_prompt` (Krea 2); other models reject weighted syntax |
| `negative_guidance_strength` | Number from 0 through 1 |
| `negative_guidance_steps` | Integer from 1 through 100 |
| `cfg` | Positive finite number subject to the existing negative-guidance compatibility rules |
| `sampler` | One of the selected model's samplers (each model lists its own in `/v1/defaults`) |
| `scheduler` | One of the selected model's schedulers |
| `final_cleanup` | Boolean enabling edge-aware cleanup after blend and before tonal balance |
| `final_cleanup_strength` | Finite number from 0 through 1; `0.4` is the validated 4096-pixel default |
| `tonal_balance` | Boolean enabling color-preserving cast correction and conservative perceptual black/white-point mapping after all enhancement stages |
| `acceleration_mode` | `standard` or `turbo` |
| `decode_vae` | A bare VAE file name under `model-root/vae`, used only for the final decode |
| `vae_degrid`, `magic_prompt`, `snapback` | Booleans; accepted only by models that declare the toggle |
| `prompt_adherence_strength` | Number from 0 through 2 |
| `visual_relay_mode`, `visual_relay_source_prefix`, `visual_relay_target_prefix` | `off`, `fast` or `fidelity`, and prefixes of at most 4,096 characters |
| `restoration_mode`, `restoration_strength` | A restoration mode (see Optional restoration) and a number from 0 through 1 |
| `prompt_style`, `prompt_prefix` | A packaged prompt style, and a custom prefix of at most 2,048 characters |

Setting only `negative_prompt` does not implicitly enable negative guidance.
When the inherited strength is zero, submit
`negative_guidance_strength` as well.

Submitted images are written below `media-dir/jobs`; source and theme images
use `media-dir/source`. `output.subdir` is optional, relative, limited to
1,024 characters, and cannot contain hidden components, `..`, or escape the
configured job root. `media-dir` and `state-dir` must not overlap, and
`media-dir` cannot be the filesystem root. The `comparisons` and `idle`
subdirectories are reserved.

Probe and benchmark scripts use `media-dir/evaluations`, outside all three
catalogued subdirectories, so their evidence is never indexed as user output.

Submitted prompts and state are stored in
`state-dir/.imago-submitted-job-queue.sqlite3`. On restart, a job that was
`running` is returned to `queued`; terminal jobs remain queryable. This gives
at-least-once execution: a hard crash after saving output but before recording
success can produce a duplicate on retry. Failed submitted jobs record their
error and normally leave the worker ready for later work. Because this lane
always has precedence, a continuous stream of submissions can delay file/theme
work.

The runtime opens only canonical Imago queue and state files under `/data/imago/state`.

The installer copies the repository's `imago.toml` (adding the
`/data/imago/prompts/**/*.txt` source) only when `/data/imago/imago.toml` is
absent, and never rewrites an existing file. Validation accepts only numeric
loopback `api-host`/`mcp-host`, and source service mode requires
`reconcile-interval` greater than zero.

Deployment validates an inactive release before stopping the running service.
Unknown request or configuration fields are rejected, including in completed
jobs. Keep runtime state separate between installations.
Every installer-managed model, state, output, probe, and log path must resolve
to a strict descendant of `/data`; `/data` itself and paths outside that mount
are rejected before ownership or sandbox changes. The shared
`/data/imago/imago.toml` must be a regular file, not a symbolic link.
During release-to-release upgrades, the drain phase lets the worker finish and
commit its active render without claiming new source, theme, or submitted
work. During drain and new-process startup, every mutating API request returns
HTTP 503 so rollback cannot discard a newly accepted job, recipe update, or
other state change. Source queue reconciliation finishes before
the new process reports healthy. The service also validates the configured
device, model resources, and output writability before reporting ready; missing
prerequisites are retried while HTTP remains available for diagnostics. It does
not dispatch work until readiness succeeds and the deployment transaction clears. The active-release symlink changes atomically; a failed
health check selects the previous release and restores the pre-cutover state
snapshot (the source, submitted and idle queue databases plus the recipe,
favorite, workflow-template, idle and theme files) before restarting it. Installation sets ownership only on approved installed
files and required directories; it does not recursively traverse the output
library, thumbnail cache, or release environments.

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Serve the bundled local Imago Studio interface |
| `GET /health` | Returns HTTP 200 when rendering prerequisites are ready and 503 while starting, degraded, or stopping; startup prerequisite failures include `readiness_error` |
| `GET /v1/status` | Process instance ID, active mode, worker stage, current source/theme item, queue progress, uptime, last error, and `readiness_error`; also `ready`, `source_paused`, `eta_seconds`, `idle_queue`, `last_outputs`, disk `storage`, and `invalid_source_files` (`{path, error}` for each prompt file the source queue skips until it is fixed) |
| `GET /v1/performance` | Bounded process-local stage wall/CUDA timings, queue wait, and model load/switch samples with P50/P95/max; no prompt text or paths |
| `GET /v1/memory` | GPU-resident model components, the last admissions, pinned host memory (parked components, kept copies, budget) and how component requests were served (resident, restored from host memory, loaded) |
| `POST /v1/jobs/{id}/promote` | Enhance a succeeded lossless draft without rerunning diffusion; accepts optional `enhancement` |
| `POST /v1/source/pause` / `POST /v1/source/resume` | Pause or resume source dispatch without interrupting the active render or foreground jobs |
| `DELETE /v1/jobs/{id}` | Cancel queued work immediately (HTTP 204) or request running foreground cancellation at the next safe stage (HTTP 202); HTTP 409 once it is finished |
| `GET /v1/events` | Server-sent event stream of `hello`, `status`, `jobs`, and `images` frames; resume with `Last-Event-ID` and inspect `hello.replay_complete`. `hello.status` and `status` frames include cached disk `storage`, and `jobs` frames carry a resource `scope` (`kind`, `id`) for targeted UI refreshes |
| `GET /v1/defaults` | Return the active default recipe plus `default_recipe_id`, `original_recipe_id`, composer `limits`, deployment-specific framings, Identity, Style Reference, and structure-control availability, versioned enhancement presets, normalized `backend_families` + `model_backends` references, conventional upscalers, and SeedVR2 checkpoints |
| `GET /v1/loras` | Return installed public LoRA collections and items with strong `ETag` / `If-None-Match` (`304 Not Modified`) caching |
| `PUT /v1/defaults` | Select a saved `recipe_id` as the default and apply it to subsequent submitted and source/theme renders without mutating either recipe |
| `GET /v1/recipes` | List prompt-free recipes plus the active `default_recipe_id` and immutable `original_recipe_id` under the state directory |
| `POST /v1/recipes` | Save a named recipe containing a complete validated generation setup; the positive prompt is intentionally excluded |
| `PUT /v1/recipes/{id}` | Replace a saved recipe while retaining its stable id and creation timestamp; Original is immutable |
| `DELETE /v1/recipes/{id}` | Delete a named recipe that is neither Original nor the active default |
| `GET /v1/comparisons/options` | Return installed model/LoRA targets with evaluation status and the versioned scenario/profile/protocol catalog with `ETag` / `If-None-Match` (`304 Not Modified`) caching |
| `GET /v1/comparisons?limit=20` | Return newest persistent comparison run summaries (`limit` accepts 1–100) |
| `POST /v1/comparisons/preview` | Resolve coverage, exact prompts, sampling and strength schedules, render/pixel budgets, and a stable plan fingerprint without creating jobs |
| `POST /v1/comparisons` | Atomically queue a built-in template matrix for one to eight unique model-plus-LoRA configurations, or one matched-seed LoRA strength sweep; an optional preview fingerprint rejects stale plans, output is forced to base-only WebP, and sensitive templates, prompts, or LoRAs require explicit opt-in |
| `GET /v1/comparisons/{id}` | Reconcile a stored comparison plan with its durable jobs and resolve completed outputs into normal catalog image records |
| `PUT /v1/comparisons/{id}` | Rename only the retained run's mutable display name |
| `DELETE /v1/comparisons/{id}` | Delete one terminal run and its exact comparison output tree; active runs return HTTP 409 |
| `GET /v1/workflow-templates` | List built-in (loaded declaratively from `backend/imago/workflow_catalog/*.json` with full `i18n` and `produces`/`accepts` chaining tags) and user-created guided workflow templates along with dynamically resolved `eligible_models` and capability-ranked `recommended_model`, with `ETag` / `If-None-Match` (`304 Not Modified`) caching |
| `POST /v1/workflow-templates` | Save a custom guided workflow template (`fanout`, `per_image`, or `prompt_file`) with optional `variables` (`text`/`select` using `{value, label, i18n?}` options), per-shot canvas dimensions, `produces`/`accepts` tags, and default `reference_variant` / `reference_strength` |
| `PUT /v1/workflow-templates/{id}` | Update a user-created workflow template; built-in templates are immutable |
| `DELETE /v1/workflow-templates/{id}` | Delete a user-created workflow template; built-in templates return HTTP 409 |
| `POST /v1/workflow-references/from-images` | Promote one or more existing Gallery catalog image IDs directly into `IdentityReferenceStore` as `source`, `identity`, or `mask` references (server-side, without re-uploading from the browser) |
| `POST /v1/workflow-runs/preview` | Compile a template submission (including `variables`, per-shot aspect/size overrides, `reference_variant`, and `reference_strength`) into resolved per-item prompts, dimensions, seeds, and references without enqueueing jobs |
| `POST /v1/workflow-runs` | Atomically create a workflow run and submit all compiled items to `SubmittedJobQueue` under `workflows/<run_id>/` while protecting bound references from eviction |
| `GET /v1/workflow-runs?limit=20` | List newest workflow runs with live reconciled status counts; `limit` accepts 1–200 |
| `GET /v1/workflow-runs/{id}` | Return a single workflow run with per-item live states, compiled prompts, seeds, bound variables, and resolved output catalog image records |
| `POST /v1/workflow-runs/{id}/export-references` | Promote completed workflow run outputs (confined to catalog output roots) into `IdentityReferenceStore` as `source` (preserving RGBA alpha) or `identity` references for chaining into a second workflow stage |
| `POST /v1/workflow-runs/{id}/items/{index}/retry` | Enqueue a replacement job for one item (optionally overriding `prompt` or `seed`), reusing the run's protected references |
| `POST /v1/workflow-runs/{id}/cancel` | Cancel all still-queued jobs belonging to a workflow run |
| `DELETE /v1/workflow-runs/{id}` | Delete one non-active workflow run record and release its reference protection; active runs return HTTP 409 |
| `POST /v1/workflow-runs/{id}/promote` | Promote succeeded draft items (`item_indices`, optional `enhancement`); HTTP 202 |
| `POST /v1/workflow-runs/{id}/retry-failed` | Requeue every failed item; HTTP 202 |
| `POST\|DELETE /v1/workflow-templates/{id}/preview`, `GET /v1/workflow-templates/{id}/previews/{file}` | Set, clear, or serve a template's preview images |
| `GET /v1/models` | The model catalog: declared bundles and installed local finetunes with `selectable`, `tasks`, and `reference_modes` |
| `GET /v1/jobs/{id}/program` | The job's resolved execution plan |
| `POST /v1/program/preview` | Like `/v1/generation/validate`, with an optional prompt |
| `GET\|POST /v1/edit-sessions`, `GET\|PATCH\|DELETE /v1/edit-sessions/{id}` | List, create, read, rename (`PATCH` with `{title}`), or delete conversational edit sessions on an uploaded or Gallery source |
| `POST /v1/edit-sessions/{id}/turns`, `POST /v1/edit-sessions/{id}/turns/{turn}/retry\|promote` | Queue an edit turn, retry it as a sibling attempt, or promote it to final 4K output |
| `GET /v1/regions/capabilities`, `POST /v1/regions/detect\|segment\|redraw\|save`, `GET /v1/regions/previews/{id}` | Face, hand and object detection, SAM 2.1 segmentation, and masked region redraw; saved results go to `media-dir/jobs/redraw/` with a `region_redraw` manifest whose `rounds` list each redraw round |
| `GET /v1/capabilities` | Model-specific composer policies and shared typed finish ports. |
| `POST /v1/generation/validate` | Preview the same plan as submission without enqueueing or loading models. |
| `POST /v1/edit-references?kind=source\|mask` | Upload a lossless source or mask for generic editing; existing `/v1/identity-references/{id}` URLs can read either. |
| `POST /v1/jobs` | Queue a prompt with optional `params`, complete normalized `enhancement`, optional `references` selecting one of the model's declared reference modes (`mode`, uploaded ids by role in `images`, optional `edit_mask`, and optional `strength`, `variant`, `resolution` and `use_source_size`), and `output` (`subdir`, optional `format`); return HTTP 202 with requested and effective settings. `effective.params.width/height` are the base render canvas, while `effective.output.width/height` are the final pipeline output dimensions. |
| `POST /v1/jobs/batch` | Queue up to 100 jobs in one round trip via `{items: [...]}` or `{job, repeat: N}`; returns HTTP 202 with `{jobs, errors}` for partial or full success, or HTTP 400 when every item fails validation |
| `GET /v1/jobs?limit=50&cursor=ID` | Newest-first submitted jobs plus state counts; `limit` accepts 1–200 |
| `GET /v1/jobs/{id}` | Return submitted job state, timestamps, attempts, output paths, or error |
| `DELETE /v1/jobs?state=queued` | Drop the whole backlog and return `cleared` plus fresh counts; running work is left to finish |
| `GET /v1/images?limit=50&cursor=ID&q=TEXT&origin=job&favorite=true` | Newest-first catalog plus filtered `total` and the catalog-wide `favorites` count; `q` matches paths and embedded prompt/model metadata, `origin` accepts `source`, `job`, or `idle`, and `favorite=true` narrows to saved images |
| `GET /v1/images/resolve?path=…` | Resolve an absolute workflow result path to its exact catalog image |
| `POST /v1/images/describe` | Describe one raw PNG, JPEG, or WebP upload with resident Qwen3-VL-4B; returns an editable generation prompt and image dimensions |
| `POST /v1/identity-references` | Validate and preprocess one raw PNG, JPEG, or WebP managed input for Identity Edit, Style Reference, or structure control; persist it under the state directory and return its opaque id, prepared dimensions, and preview URL |
| `GET /v1/identity-references` | Return up to 24 most recently uploaded prepared references |
| `GET /v1/identity-references/{id}` | Return one prepared local managed reference by opaque id |
| `GET /v1/identity-references/{id}/thumbnail` | Return a cached 128 px WebP picker thumbnail for one prepared reference |
| `POST /v1/images/delete` | Delete up to 500 catalog images by id; returns `deleted`, `missing`, and `failed` identifiers |
| `POST /v1/images/archive` | Stream up to 500 catalog images back as one ZIP grouped by origin; HTTP 413 above 1 GiB |
| `GET /v1/images/{id}?rev=REVISION` | Download the original image; catalog responses supply the current versioned URL |
| `GET /v1/images/{id}/thumbnail?max_side=512&rev=REVISION` | Cached WebP thumbnail; defaults to 512 and accepts 1–1024 without upscaling |
| `GET /v1/images/{id}/generation-data` | Extract the embedded imago reproducibility manifest as JSON |
| `POST /v1/images/{id}/describe` | Describe an image already in the catalog without re-uploading its bytes |
| `PUT /v1/images/{id}/favorite` | Mark an image as saved; idempotent, and returns the record plus the new total |
| `DELETE /v1/images/{id}/favorite` | Remove the mark; idempotent |
| `DELETE /v1/images/{id}` | Permanently remove the image and cached thumbnails |

The status instance ID changes on every service start. Studio watches it through
the event stream and fallback status polling, then reloads itself after a
deployment so an older tab cannot keep stale models, recipes, or API behavior.

```bash
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/v1/status
curl http://127.0.0.1:8787/v1/defaults
curl -N http://127.0.0.1:8787/v1/events
curl -H 'Content-Type: image/png' --data-binary @reference.png \
  http://127.0.0.1:8787/v1/images/describe
IDENTITY_ID="$(
  curl -sS -H 'Content-Type: image/jpeg' --data-binary @subject.jpg \
    http://127.0.0.1:8787/v1/identity-references |
  python -c 'import json,sys; print(json.load(sys.stdin)["reference"]["id"])'
)"
STYLE_ID="$(
  curl -sS -H 'Content-Type: image/png' --data-binary @style.png \
    http://127.0.0.1:8787/v1/identity-references |
  python -c 'import json,sys; print(json.load(sys.stdin)["reference"]["id"])'
)"
curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H 'Content-Type: application/json' \
  --data "{
    \"prompt\":\"Create a photo of this person at a night market\",
    \"references\":{\"mode\":\"identity\",\"images\":{\"subject\":[\"$IDENTITY_ID\"]}},
    \"params\":{\"width\":1408,\"height\":1408}
  }"
curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H 'Content-Type: application/json' \
  --data "{
    \"prompt\":\"A glass observatory at dusk\",
    \"references\":{\"mode\":\"style\",\"images\":{\"style\":[\"$STYLE_ID\"]}}
  }"
curl 'http://127.0.0.1:8787/v1/jobs?limit=20'
curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H 'Content-Type: application/json' \
  --data '{
    "prompt":"A candid environmental portrait in a busy night market",
    "params":{
      "seed":"random",
      "width":1536,
      "height":1024,
      "steps":12,
      "loras":[{"name":"film-grain.safetensors","strength":0.6}],
      "negative_prompt":"blurry, distorted anatomy",
      "negative_guidance_strength":0.4
    },
    "output":{"subdir":"campaign-42"}
  }'
curl http://127.0.0.1:8787/v1/jobs/JOB_ID
curl -X DELETE http://127.0.0.1:8787/v1/jobs/JOB_ID
curl -X DELETE 'http://127.0.0.1:8787/v1/jobs?state=queued'
curl 'http://127.0.0.1:8787/v1/images?limit=20'
curl 'http://127.0.0.1:8787/v1/images?q=night+market&origin=job'
curl -o thumbnail.webp \
  'http://127.0.0.1:8787/v1/images/IMAGE_ID/thumbnail?max_side=1024'
curl http://127.0.0.1:8787/v1/images/IMAGE_ID/generation-data
curl -X POST http://127.0.0.1:8787/v1/images/IMAGE_ID/describe
curl -X PUT http://127.0.0.1:8787/v1/images/IMAGE_ID/favorite
curl -X DELETE http://127.0.0.1:8787/v1/images/IMAGE_ID/favorite
curl 'http://127.0.0.1:8787/v1/images?favorite=true'
curl -X DELETE http://127.0.0.1:8787/v1/images/IMAGE_ID
curl -X POST http://127.0.0.1:8787/v1/images/delete \
  -H 'Content-Type: application/json' \
  --data '{"ids":["IMAGE_ID_A","IMAGE_ID_B"]}'
curl -X POST http://127.0.0.1:8787/v1/images/archive \
  -H 'Content-Type: application/json' -o selection.zip \
  --data '{"ids":["IMAGE_ID_A","IMAGE_ID_B"]}'
```

JSON errors consistently use
`{"error":{"code":"...","message":"..."}}`. The image-list response contains
an `images` array, filtered `total`, a nullable `next_cursor`, and
`max_bulk_ids`, the most image IDs one bulk delete or archive may name; pass
the cursor unchanged with the same filters to fetch the next page. The job-list
response follows the same cursor convention
and also returns `counts` for `queued`, `running`, `succeeded`, and `failed`.
Status states are `starting`, `idle`, `running`, `degraded`, and `stopping`.
`GET /v1/events` pushes those transitions instead of requiring polling. It
opens with a `hello` frame carrying the current status snapshot, job counts,
a safe resume cursor, replay status, and the heartbeat interval, then emits `status` frames on
every worker transition, `jobs` frames on queue transitions with refreshed
`counts`, and an `images` frame when outputs land or images are deleted. Comment heartbeats
arrive every 15 seconds. Clients may resume after a drop by sending
`Last-Event-ID` (or `?last_event_id=`); missed events are replayed when they
are still buffered. `hello.resumed` reports that a cursor was supplied, while
`hello.replay_complete` reports whether its entire gap could be replayed; a
false value requires fresh job and image snapshots.
Consecutive `status` frames are coalesced so a slow reader receives the latest
state rather than a backlog, and the server accepts at most 32 concurrent
streams (`MAX_EVENT_STREAMS`), answering further attempts with HTTP 503 `too_many_streams`.
Job states are `queued`, `running`, `succeeded`, and `failed`. Job requests
must be UTF-8 JSON no larger than 64 KiB, contain only `prompt`, `params`,
`enhancement`, `references`, `output`, `draft`, and `promote`, and use a
non-empty prompt of at most 32,768 characters. Submission can
temporarily return HTTP 503 while a deployment health check is in progress.

The catalog is derived from complete PNG, JPEG, and WebP files beneath
`media-dir/source`, `media-dir/jobs`, and `media-dir/idle`, so manual additions and
deletions are reflected without a second database. Each image record includes
`origin: "source" | "job" | "idle"` plus an opaque `revision`; IDs include the
origin namespace so equal relative paths cannot collide, while revisions
change when the file behind an ID is replaced. Hidden files, unsupported files, unsafe symlinks, and
incomplete atomic-save temporary files are excluded. Generated thumbnails are
cached under `state-dir/thumbnails`; deleting a media subdirectory while idle
remains safe. Image IDs are opaque hashes of origin and relative output path
and therefore change if files are renamed. A missing manifest returns 404;
malformed or unsupported embedded data returns 422. Deletion is immediate and
irreversible.
Deleting an image does not reset source/theme completion state, so it will not
automatically regenerate; use `--reset-status` when regeneration is intended.

`--generate-config` writes `imago.toml` in the current directory. Pass a
path to write elsewhere, for example
`imago --generate-config /etc/imago.toml`. The generated file contains
every operational default with comments plus a pinned pipeline selector;
profile-owned values stay in packaged, versioned definitions. Optional
`sources`, `theme`, and edit-reference entries are left commented. Existing
files are never overwritten.
Set `prompt-mode` to select one configured block; the other block is ignored.
A one-shot `--prompt` ignores both blocks but retains every generation setting
from the file.

Configuration schema 6 and all three profile header fields are mandatory;
files with any other schema are rejected.

Imago composes versioned base profiles with six enhancement presets:

| Enhancement preset | Fixed pipeline |
| --- | --- |
| `model-upscale@1` | Base → dedicated model upscale (`model-upscale-resolution`) |
| `base-only@1` | Base render only |
| `seedvr2@1` | Base → SeedVR2 |
| `seedvr2-blend@1` | Base → SeedVR2 → Blend |
| `tiled-redraw@2` | 1.5 MP base → 2× tiled redraw → ColorMatch |
| `tiled-redraw-seedvr2-blend@2` | 1.5 MP base → 2× tiled redraw → ColorMatch → SeedVR2 4096 → Blend 0.4 |

Five small service bundles select a base profile and a default enhancement
preset:

| Service profile | Enhancement |
| --- | --- |
| `fast@1` | `base-only@1` |
| `balanced@1` | `seedvr2-blend@1` |
| `maximum-detail@3` | `tiled-redraw-seedvr2-blend@2` |
| `visual-relay@1` | `base-only@1` |
| `visual-relay-4k@1` | `seedvr2-blend@1` |

Only the revision listed for each profile is packaged; a configuration that
pins any other revision is rejected. `maximum-detail@3` uses the 1.5 MP
source-workflow path. Every other declared bundle also gets a base and service
profile named after its bundle id, rendering that model with its own sampling
preset at 1 MP without enhancement. Identity Edit is a separate reference mode
and cannot be combined with tiled redraw. The deployed default is:

```toml
config-schema = 6
pipeline-profile = "balanced"
profile-revision = 1
```

Profiles are pinned: installing newer code does not silently change an
existing file. Applying a named profile moves the pin to its latest revision
and clears old overrides unless `--keep-pipeline-overrides` is supplied. Effective precedence is packaged
service bundle, then `[pipeline-overrides]`, then operational settings; a
configured `reference-mode` then fixes the settings and LoRAs that mode
declares. Inspect before generation
with:

```bash
imago --list-profiles
imago --show-profile balanced
imago --show-profile maximum-detail
imago --show-profile visual-relay
imago --show-profile visual-relay-4k
imago --config imago.toml --show-effective-config
```

Intentional pixel-affecting deviations belong only in the final table:

```toml
[pipeline-overrides]
steps = 10
sampler = "euler"
```

Supported aspect ratios are `1:1`, `2:3`, `3:2`, `3:4`, `4:3`, `4:5`, `5:4`,
`3:5`, `5:3`, `9:16`, `16:9`, `9:21`, and `21:9`. A random seed is chosen when the service starts; prompt
lines still receive durable source/content identities during that process, and
the resolved seed is written to image metadata. LoRAs are merged in listed
order and may each use a different strength. `dtype` controls model compute precision and VRAM;
`bfloat16` is recommended for the target A100, while `float16` is available
for hardware compatibility and `float32` mainly for debugging.

The final blend stage applies `blend-upscale-model`, resizes the reference with
Lanczos, optionally applies the configured 1× `blend-refiner-model`, and blends
the result into SeedVR2. Set `blend-refiner-model = ""` to skip refinement or
`run-blend = false` to return SeedVR2 directly.

The optional final-cleanup stage then suppresses weak high-frequency artifacts
while protecting structural edges. It is disabled by default and uses the
validated `final-cleanup-strength = 0.4` when enabled. Neutral tonal balance,
when enabled, runs after cleanup.

### First-party MCP server

Service mode also starts a first-party
[Streamable HTTP MCP](https://modelcontextprotocol.io/) endpoint at
`http://127.0.0.1:8790/mcp`. It is part of the main `imago` process, so
systemd startup, graceful drain, double-slot release switching, and rollback
cover the REST and MCP listeners together. MCP handlers call the fixed
loopback REST origin instead of opening the job databases or model directories;
REST remains the single source of truth for validation, queue ordering,
sensitive-content confirmation, deployment drains, and error responses.

```toml
mcp-enabled = true
mcp-host = "127.0.0.1"
mcp-port = 8790
```

The MCP listener, like the REST API, rejects non-loopback bindings. Disable it
with `mcp-enabled = false`. It intentionally implements no public
authentication: the loopback socket is the trust boundary, while an HTTPS edge
proxy owns caller identity, key revocation, rate limits, and audit policy.

The tool surface is limited to generation, workflow templates, conversational
editing and image retrieval:

| Purpose | MCP tool |
| --- | --- |
| Submit one constrained Base-only generation | `imago_generate` |
| Poll compact generation state | `imago_get_generation` |
| Retrieve that job's preview or full image | `imago_get_generation_image` |
| Retrieve any catalog image (workflow output or edit turn) by ID | `imago_get_image` |
| List built-in and custom workflow templates | `imago_list_workflow_templates` |
| Upload a source, identity or mask reference, or import a catalog image | `imago_upload_reference` |
| Run a workflow template, then poll its items | `imago_run_workflow_template`, `imago_get_workflow_run` |
| Start and inspect a conversational edit session | `imago_create_edit_session`, `imago_get_edit_session` |
| Submit, retry, or promote to 4K an edit turn | `imago_submit_edit_turn`, `imago_retry_edit_turn`, `imago_promote_edit_turn` |

`imago_generate` requires only `prompt`. `aspect_ratio` defaults to `1:1` and
accepts integer ratios from `1:4` through `4:1`, such as `3:2`, `4:3`, or
`16:9`. `scale_factor` is simple base-resolution math: `1` (the default) fixes
the long edge at 1024, while `2` fixes it at 2048; the short edge follows the
ratio and is rounded to the default model's side multiple. An optional `seed` accepts an unsigned
64-bit integer or `random`.

Every `imago_generate` job uses the service's currently configured base model, an empty
LoRA stack, Base-only output processing, one image, and no Visual Relay,
final cleanup, or tonal balance. It cannot select another
model, LoRA, reference, or enhancement profile. An MCP-enabled service requires
`batch-size = 1`; disable MCP before configuring larger native batches.

Generation creation returns a compact durable job ID rather than waiting for
GPU work. Poll `imago_get_generation` until `image_ready` is true, then pass
the same job ID to `imago_get_generation_image`; callers never need an image
catalog ID. `preview` defaults to a 1024 px WebP thumbnail and accepts
`max_side` from 1 to 1024, the thumbnail endpoint's range; `full` returns
the original PNG, JPEG, or WebP.
`imago_get_image` takes the same `variant` and `max_side` for the image IDs
that workflow runs and edit turns return. Raw preview and full-image responses
are capped at 8 MiB and 32 MiB respectively, and uploaded references at
12 MiB. `imago_get_generation` and `imago_get_generation_image` reject jobs
that do not match the restricted MCP base profile. Status/configuration discovery, queue mutation,
catalog listing, image deletion, recipes, and Comparison operations
are deliberately not exposed.

For private use without publishing another service, tunnel the loopback
listener and configure the AI client with `http://127.0.0.1:8790/mcp`:

```bash
ssh -N -L 8790:127.0.0.1:8790 -p <ssh-port> <admin-user>@<worker-host>
```

For unattended shared access, use a revocable API key at the pinned
`caddy-security` edge. The client sends `X-Api-Key` on every request, Caddy
authorizes the `mcp/client` role, removes the key and forced realm headers,
rewrites the upstream `Host` for MCP's DNS-rebinding guard, and only then
proxies to `127.0.0.1:8790`. The complete tested template, key creation,
rotation, revocation, and OAuth compatibility boundary are in
[`infra/docs/mcp-reverse-proxy.md`](../infra/docs/mcp-reverse-proxy.md).

Do not expose TCP 8790 or the unauthenticated REST listener directly. A
`caddy-security` browser JWT is not a durable machine credential: increasing
its lifetime does not renew it, and an HTML login redirect does not implement
MCP OAuth 2.1. Use the API-key path for clients with custom-header support and
a standards-compliant OAuth 2.1 gateway for clients that only support MCP
OAuth.

VS Code with GitHub Copilot can keep the API key in a password input:

```json
{
  "inputs": [
    {
      "type": "promptString",
      "id": "imago-api-key",
      "description": "Imago MCP API key",
      "password": true
    }
  ],
  "servers": {
    "imago": {
      "type": "http",
      "url": "https://imago.example.com/mcp",
      "headers": {
        "X-Api-Key": "${input:imago-api-key}"
      }
    }
  }
}
```

Claude Code accepts the same remote endpoint:

```bash
claude mcp add --transport http imago https://imago.example.com/mcp \
  --header "X-Api-Key: $IMAGO_MCP_API_KEY"
claude mcp get imago
```

Cursor uses the equivalent user-global `~/.cursor/mcp.json`; keep the file out
of repositories when it contains a literal API key:

```json
{
  "mcpServers": {
    "imago": {
      "url": "https://imago.example.com/mcp",
      "headers": {
        "X-Api-Key": "REPLACE_WITH_API_KEY"
      }
    }
  }
}
```

Check the listener independently with an MCP initialize request:

```bash
curl --fail-with-body http://127.0.0.1:8790/mcp \
  -H 'Accept: application/json, text/event-stream' \
  -H 'Content-Type: application/json' \
  --data '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"operator-probe","version":"1"}}}'
```

A successful JSON-RPC result proves the transport process is live;
`imago_get_generation` additionally proves MCP can reach the worker API when
called with a returned job ID.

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
    f"/data/imago/media/source/{socket.gethostname()}/image.png"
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
    <id>.py or <id>/   the runtime that loads weights, renders, and redraws (Krea 2 adds krea2_*.py helpers)
    descriptors.py     the list of declared model families
  models/          model weight code (Krea 2 DiT, VAEs, text encoder, other families)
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
tests/               pytest suite (CPU + opt-in GPU)
frontend/            React/TypeScript source and Vitest tests
package.json         frontend build scripts and locked npm dependencies
```

## Licence / attribution

* `backend/imago/seedvr2/` — derived from ByteDance-Seed/SeedVR, Apache-2.0
  (licence retained in that directory).
* Krea 2 model reference: <https://github.com/krea-ai/krea-2>.
* Additional provenance and development-only reference tooling are documented
  in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
