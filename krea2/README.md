# krea2pipe

A **standalone Python Krea 2 image-generation and 4K upscaling application**.
It runs directly as a library, CLI, or persistent system service:

```
prompt ─▶ Krea 2 txt2img (2048²) ───────────────▶ SeedVR2 (4096²)
                  │                                      │
                  └─▶ 4×NomosWebPhoto + Lanczos ─────────┤
                                                         ▼
                                              ImageBlend 0.4
                                                         │
                                                   4096² JPEG
```

Model weights are loaded from the configurable `model-root` directory in their
original `safetensors` / `.pth` format. Absolute checkpoint paths are also
accepted, and no conversion or external workflow runtime is required.

---

## Quick start

From the monorepo root, run `setup-dev.ps1` once and activate the root `.venv`.
Then:

```bash
krea2pipe --help

# generate, edit, and use a complete TOML configuration
krea2pipe --generate-config
# $EDITOR krea2pipe.toml

# run the source or theme queue configured in TOML
krea2pipe --config krea2pipe.toml

# one-time prompt using the same TOML generation settings
krea2pipe --config krea2pipe.toml --prompt \
  "a red fox in a misty pine forest at dawn"
```

For a standalone checkout of `krea2`, `uv sync` and `uv run` continue to work
normally with a project-local environment.

### Image analysis

The bundled Qwen3-VL-4B vision tower can conservatively flag severe anatomy
defects: extra attached arms or legs, multiple heads on one body, an entire
limb unmistakably absent with a visible stump, a fully detached isolated head,
or a major external organ visibly connected to a grossly impossible body
region. The displaced-organ check requires the torso, pelvis, organ, and point
of origin to be unobstructed; for example, a penis must visibly emerge from a
non-groin location such as the chest, upper abdomen, arm, knee, or outer thigh.
Multiple overlapping people, occlusion, cropping, merely unseen limbs, props,
reflections, hands, joints, pose, and every ambiguous case pass. Results are
written to JSONL with a `flagged` boolean and the model's short `RESULT: PASS`
or `RESULT: FLAG` finding. Every initial flag is automatically checked by a
second skeptical vision pass; any plausible overlap, occlusion, or ownership
ambiguity downgrades it to a pass:

```bash
krea2-analyze /data/krea2/output/VM01 \
  --limit 10 \
  --output /data/krea2/output/VM01-analysis.jsonl
```

Use explicit image paths instead of a directory to select a representative
sample. The stock `qwen3vl_4b_bf16.safetensors` checkpoint is the default and
recommended reviewer; `--temperature 0` makes the report deterministic.

## Engineering documentation

- [Design](docs/design.md): goals, constraints, configuration ownership, and
  reliability decisions.
- [Architecture](docs/architecture.md): runtime components, state, model
  boundaries, deployment, and dependencies.
- [Core flow](docs/core-flow.md): CLI, queue, theme, service, generation, and
  output lifecycles.
- [Algorithms](docs/algorithms.md): numerical details for sampling, editing,
  quantization, and image enhancement.

Python API:

```python
from krea2pipe.workflow import WorkflowConfig, run_workflow

result = run_workflow(WorkflowConfig(prompt="a red fox in a misty pine forest"))
print(result.width, result.height, result.paths, result.timings)
image = result.image            # torch.Tensor, (B, H, W, C) float32 in [0, 1]
base = result.stages["base"]    # every intermediate stage is kept
```

### Requirements

* Python ≥ 3.12 and < 3.13, CUDA GPU. Developed and tested on an **NVIDIA A100 80 GB**
  (the full 4096² run peaks at **55 GB**; override
  `seedvr2-resolution = 2048` or `run-seedvr2 = false` under
  `[pipeline-overrides]` on smaller cards).
* A model library containing these category directories. Set its absolute path
  with `model-root` in TOML:

| Path (below `model-root`) | Purpose |
| --- | --- |
| `diffusion_models/moodyKrea2Mix_v50BF16.safetensors` | Krea 2 DiT |
| `diffusion_models/krea2_turbo_fp8_scaled.safetensors` | Optional scaled-E4M3 Krea 2 Turbo DiT |
| `diffusion_models/Krea2-Turbo-int8-ConvRot.safetensors` | Optional INT8 ConvRot Krea 2 Turbo DiT |
| `text_encoders/qwen3vl_4b_bf16.safetensors` | Qwen3-VL-4B text encoder |
| `text_encoders/qwen3vl_4b_fp8_scaled.safetensors` | Optional scaled-E4M3 Qwen3-VL-4B encoder |
| `text_encoders/qwen3-vl-4b-heretic_int8.safetensors` | Optional INT8 ConvRot Qwen3-VL-4B encoder |
| `vae/qwen_image_vae.safetensors` | VAE |
| `loras/atmospheric photography.safetensors` | Default LoRA (strength 0.5) |
| `loras/krea2_identity_edit_v1_2.safetensors` | Optional Krea2 Identity Edit adapter |
| `upscale_models/4xNomosWebPhoto_RealPLKSR.pth` | 4× ESRGAN-style upscaler |
| `upscale_models/1xSkinContrast-SuperUltraCompact.pth` | 1× portrait reference refiner |
| `SEEDVR2/seedvr2_ema_7b_fp16.safetensors` | SeedVR2 7B DiT |
| `SEEDVR2/seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors` | Optional mixed-FP8 SeedVR2 7B DiT |
| `SEEDVR2/ema_vae_fp16.safetensors` | SeedVR2 video VAE |

---

## Pipeline architecture

| Operation | Implementation |
| --- | --- |
| Model and LoRA loading | `loaders.py`, `lora.py` |
| Shared quantized layers and adapters | `quantization.py`, `marlin.py`, `int8.py` |
| Qwen3-VL text conditioning | `models/text_encoder.py` |
| Krea 2 sampling and VAE | `pipeline.py`, `sampling.py`, `models/{dit,vae}.py` |
| Seed variance and prompt adherence | `enhancers.py` |
| Weighted negative-conditioning guidance | `negative_prompt.py`, `models/text_encoder.py` |
| Grounded identity editing | `edit.py`, `models/text_encoder.py` |
| Resolution and image output | `resolution.py`, `image_output.py` |
| Optional standalone color transfer | `color_match.py` |
| Optional model upscale and final blend | `blend.py` |
| Tensor conversion, resizing, and tiled scaling | `image_ops.py`, `upscale.py`, `usdu.py` |
| SeedVR2 diffusion upscaling | `seedvr2/` |

`workflow.py` orchestrates these independent stages. `WorkflowConfig` contains
their defaults and exposes every setting through Python and TOML. The CLI
deliberately does not duplicate generation settings.

Quantization format parsing and packed linear implementations stay outside the
pipeline orchestration. Compute-dtype LoRA side adapters use the shared
`quantization.py` boundary, so FP8, INT8, and future packed linear backends can
reuse them. DiT and Qwen loaders consume the same normalized checkpoint
classification, prefix projection, conversion estimate, and memory-reservation
policy. Backend constants drive both CLI choices and validation, and the model
cache is keyed by the complete immutable `Krea2Models` configuration. SeedVR2
keeps a separate mixed-FP8 policy because it also supports native FP8, while
reusing the shared Marlin linear implementation. Kernel capability checks also
verify that the installed binary can load, so automatic selection falls
back safely instead of failing after model allocation.

### Krea2 and Qwen FP8

`fp8-backend = "auto"` detects FP8 independently in the primary Krea2 DiT and
Qwen3-VL-4B encoder. It chooses the faster compute-dtype conversion when the
converted weights plus 12 GiB of runtime headroom fit in currently available
GPU memory. Otherwise, a supported CUDA GPU preserves E4M3 weights and replaces
aligned linear layers with `sgl-kernel` Marlin W8A16; unsupported devices use
conversion because they have no packed-kernel alternative. `marlin` and
`convert` force either behavior. Concurrent DiT/Qwen loading reserves projected
conversion storage atomically so both decisions cannot overcommit the same free
VRAM. Raw unit-scale tensors and scaled FP8 checkpoint conventions are supported:
legacy scale markers, per-layer `.comfy_quant`, and standalone `weight_scale`
tensors are recognized; every scale is required and applied. Both full
`model.language_model.*` and compact `model.*` Qwen key layouts are accepted.

| File | Source | SHA-256 |
| --- | --- | --- |
| `krea2_turbo_fp8_scaled.safetensors` | [`Comfy-Org/Krea-2_ComfyUI`](https://huggingface.co/Comfy-Org/Krea-2_ComfyUI) | `eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1` |
| `qwen3vl_4b_fp8_scaled.safetensors` | [`AlperKTS/Krea2_FP8`](https://huggingface.co/AlperKTS/Krea2_FP8) | `54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094` |

The clean scaled DiT converts all 256 FP8 core linears to Marlin and retains
its eight support projections in BF16 as stored. Its file-level quantization
metadata marks 96 linears for full-precision matrix multiplication. Marlin is
already W8A16, so it
preserves that activation-precision boundary while consuming the scaled FP8
weights directly. Scaled Qwen converts all 252 transformer linears; its tied
token embedding remains BF16 as stored by the checkpoint.

LoRAs do not need FP8 variants. With a Marlin base, their standard BF16/FP16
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
similarity. Use `convert` when A100 memory is plentiful and steady-state speed
matters; use `marlin` when capacity or cold-start latency matters. `auto`
selects conversion on an otherwise free A100 80 GB and falls back to Marlin
when other allocations leave insufficient headroom.

### Krea2 and Qwen INT8 ConvRot

`int8-backend = "auto"` recognizes tensorwise INT8 ConvRot
serialization independently in the Krea2 DiT and Qwen text encoder. It reads
the per-row `weight_scale`, `convrot`, `convrot_groupsize`, and optional format
metadata directly from safetensors. The packed path
uses `comfy-kitchen` W8A8 tensor-core kernels: each input is rotated and
dynamically row-quantized while the checkpoint remains INT8. `convert`
reconstructs BF16/FP16 weights with the inverse regular Hadamard rotation.

Automatic selection follows measured workload performance. The Krea2 DiT uses
the faster packed kernel whenever supported. Qwen uses faster compute-dtype
conversion when the expanded weights plus 12 GiB of runtime headroom fit
current free VRAM, and otherwise keeps the lower-memory packed representation.
`kernel` and `convert` force either behavior for both models. Concurrent
conversion reservations prevent FP8 and INT8 model loads from overcommitting
the same free-memory snapshot. BF16 kernels require Ampere or newer; FP16
kernels require Turing or newer. Unsupported devices use conversion.

| File | Source | SHA-256 |
| --- | --- | --- |
| `Krea2-Turbo-int8-ConvRot.safetensors` | [`lilcheaty/Krea2-INT8-ConvRot`](https://huggingface.co/lilcheaty/Krea2-INT8-ConvRot) | `778cdba5023ce37d20024c971be097d47434db899044721b45c29b37a09fcc12` |
| `qwen3-vl-4b-heretic_int8.safetensors` | [`DreamFast/Qwen3-VL-4b-Heretic-ComfyUI`](https://huggingface.co/DreamFast/Qwen3-VL-4b-Heretic-ComfyUI) | `f70bc614fa5448fb11915fd03d9041dbacaff36f4bf1ca2c9761dbfb9842a436` |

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

### SeedVR2

`src/krea2pipe/seedvr2/` embeds the official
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
  native FP8 on CUDA compute capability 8.9+, Marlin W8A16 on supported older
  GPUs, and compute-dtype conversion elsewhere.
* `color_fix.py` provides selectable correction, and `max_resolution` caps the
  long edge.
* `vae/tiling.py` adds spatial VAE tiling (`encode_tiled`/`decode_tiled`, on by
  default with a 1024/128 tile). The official repo always runs
  the VAE on the whole frame, which costs ~10 s and 35 GB more at 4096².

---

## Validation

The pipeline was checked numerically against independent reference execution
and the official SeedVR2 implementation:

| Stage | Metric | Result |
| --- | --- | --- |
| Qwen text conditioning | cosine similarity of the conditioning | **0.999985** |
| Diffusion sampler (1 step) | latent cosine similarity | **0.99995** (1248²) |
| base image (8 steps) | mean abs pixel difference | **3.97 / 255** |
| `UltimateSDUpscale` | mean abs pixel difference | **0.35 / 255** |
| scheduler sigmas | `sgm_uniform`, `simple`, `normal`, `beta`, … | exact match |
| SeedVR2 DiT (identical latents + noise) | latent correlation | **0.9970** |
| SeedVR2 decoded pixels | mean abs pixel difference | **0.45 / 255** |
| SeedVR2 VAE encode | all 83 module outputs vs the reference | **bit-exact** |
| SeedVR2 VAE decode (including tiled) | mean abs difference vs the reference | **0.0000 / 255** |

The residuals are bf16 accumulation-order noise (different attention batching,
different RMSNorm kernels); an 8-step sampling chain amplifies the per-step
difference, which is why the base image sits at ~4/255 while a single step is at
1e-5 cosine distance.

### Running the tests

```bash
pytest                       # CPU + real-model GPU tests
pytest -m gpu                # just the opt-in GPU tests
KREA2_PARITY=1 pytest -m gpu # include development reference checks
```

These commands assume the monorepo root `.venv` is active. In a standalone
`krea2` checkout, prefix them with `uv run`.

GPU tests are skipped automatically when CUDA or `KREA2_MODEL_ROOT` is absent.

CPU tests cover dimension selection, tiled-upscale sizing, blend modes, colour
matching, EXIF metadata, scheduler/sampler/LoRA maths, the USDU tiling helpers,
and the rewritten SeedVR2
pieces (`sdpa_varlen_func` vs a naive attention loop, LAB round-trip, wavelet
reconstruction, `NaResize` semantics). GPU tests run the real models and assert
determinism, shapes, ranges and the tolerances above.

---

## Performance (A100 80 GB, default profile)

| Stage | Output | Warm time |
| --- | --- | ---: |
| text encode (resident Qwen) | — | 0.05 s |
| Krea 2 sampling + VAE decode | 2048² | ~35 s |
| Ultimate SD upscale | skipped | — |
| ColorMatch | skipped | — |
| SeedVR2 (7B) | 4096² | ~9.5 s |
| 4× model upscale + Lanczos + blend 0.4 | 4096² | ~3 s |
| JPEG save (quality 100) | 4096² | ~0.3 s |
| **resident total** | **4096²** | **~47–48 s**, ~55 GB |

The first image after service startup is about **69 s** because checkpoints and
compiled kernels must be loaded. Resident runs are approximately **47–48 s**.
The one-time compile from source takes longer on the very first run, but
Inductor's disk cache is persistent in the supplied service.

`batch-size=N` creates one independent latent per requested image: one prompt
produces N different deterministic images. Krea2 samples the latent batch
together, enabled USDU runs batch corresponding tiles, and SeedVR2 batches its
parity-safe VAE work while preserving independent batch-1 DiT
numerics. The saver writes `_00`, `_01`, … suffixes.

### Conditioning diversity and prompt adherence

Two independent, opt-in conditioning controls are available. Their defaults
preserve the original pipeline exactly:

* `seed-variance-*` ports the conditioning-noise method from
  [KreaSeedVarianceEnhancer](https://github.com/harukimix/KreaSeedVarianceEnhancer/tree/1515d23a5b399a44ccd97482e1105a43937268ae).
  It measures the real-token conditioning standard deviation and perturbs a
  configurable percentage of values or complete token vectors. Krea2Pipe
  derives seeds `base seed + batch index` modulo 2^64, so every image in a
  batch receives a different deterministic perturbation and batch prefixes
  remain reproducible.
* `prompt-adherence-*` ports the text-fusion activation profile and 75% relative
  RMS cap from
  [ComfyUI-Krea2T-Enhancer](https://github.com/capitan01R/ComfyUI-Krea2T-Enhancer/tree/6666ffb729b2afc8ecdffd3cb6f121555ec948cb).
  The standalone pipeline computes text fusion once before denoising, so the
  enhancement is applied once to that cached context rather than monkey-patched
  into every sampler call. Its MIT notice is preserved under
  `src/krea2pipe/third_party/`.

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
the upstream profile is intentionally aggressive at full strength.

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

During the first `negative-guidance-steps`, Krea2Pipe evaluates the positive
and negative conditioning independently, adds
`strength * (positive - negative)` to the positive output, and returns that
result without mean, standard-deviation, or rescale adjustment. Later steps
evaluate only the positive branch. Within a guided step, strength `0.2` is
mathematically equivalent to ordinary CFG `1.2`. A step value above the active
schedule covers every available step; strength `0` disables the second DiT
evaluation entirely.

`negative-guidance-strength` accepts `0..1` and cannot be combined with CFG
above 1. The same guidance is applied to text-to-image, Identity Edit, and USDU
redraws. ASCII or Chinese commas and semicolons, plus newlines, separate
negative concepts. Override the TOML value for one CLI image:

```bash
krea2pipe --config FILE \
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

### Krea2 identity edit

Krea2Pipe ports
[`lbouaraba/comfyui-krea2edit`](https://github.com/lbouaraba/comfyui-krea2edit/tree/86f886dac23013d88996e3a2e99093ba44d322fb)
as an opt-in standalone path. It is not ordinary img2img: the reference enters
Qwen3-VL with the instruction for semantic grounding and also enters the DiT as
clean VAE tokens. Source tokens use RoPE frame 1 (and optional frame 2), while
the noisy target remains frame 0.

```toml
config-schema = 2
pipeline-profile = "identity-seedvr2-blend"
profile-revision = 1
identity-edit = true
edit-subject-image = "/data/krea2/faces/subject.jpg"
# edit-scene-image = "/data/krea2/scenes/scene.jpg" # optional two-reference mode
# edit-subject-boost-mask = "/data/krea2/faces/subject-mask.png"
```

The first-class Identity Edit profile composes the no-USDU enhancement path
with an internal Identity Edit layer. It selects Euler/simple, disables
unrelated style LoRAs, and applies the v1.2 adapter with fit geometry, 512 px
grounding, and neutral reference boost. Apply it atomically with:

```bash
krea2pipe --config FILE \
  --apply-profile identity-seedvr2-blend \
  --identity-reference /data/krea2/faces/reference.jpg
```

`--identity-reference`, `--enable-identity-edit`, and
`--disable-identity-edit` are profile-management shortcuts: they switch between
`seedvr2-blend` and `identity-seedvr2-blend` while retaining the configured
reference path when disabling. Schema-2 files that select `seedvr2-blend` plus
`identity-edit = true` remain readable. Only the canonical `edit-subject-*`
and `edit-scene-*` controls are accepted.

In two-reference mode, `edit-scene-image` is optional and
`edit-subject-image` remains required. The runtime orders the scene first and
the subject last. One subject reference is broadcast across the configured
output batch. References use the training-matched v1.2 pixel-space geometry.
`edit-subject-boost = 1` is neutral, `4` is
the upstream strong likeness preset, and values above 10 tend to over-copy.
`edit-scene-boost` independently controls the scene reference. A grayscale
subject boost mask restricts subject fidelity to selected regions and receives
the same pixel-space transform as the subject. Neutral boosts retain
the fused FlashAttention path; non-neutral boosts require an additive attention
bias and are materially slower at native 2048-class resolutions.

Grounding at 384–768 px is in-distribution; 512 can improve stubborn scene
changes, while 1024 can improve face detail. Keep generation at or below about
2 MP. Euler is recommended because SDE noise can disrupt the reference-copy
channel. Turbo normally uses CFG 1; Raw supports CFG above 1 and Krea2Pipe
automatically grounds the negative prompt on the same references. The edit
path currently rejects UltimateSDUpscale because its tiled diffusion pass does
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
behavior are unchanged. The port preserves the upstream Apache-2.0 license at
`src/krea2pipe/third_party/Krea2Edit.LICENSE`.

### Corrected ComfyUI comparison

The batch-2 reference must opt into independent image VAE handling; otherwise
the 3D VAE interprets the image batch as video time and only one image reaches
USDU diffusion. With that correction, identical fp16 models, SDPA, no block
swap, and the same 1248² → 2496² → 4096² workload:

| Stage | krea2pipe warm | ComfyUI corrected | Difference |
| --- | ---: | ---: | ---: |
| text encode | 0.05 s | 1.0 s | −0.95 s |
| Krea 2 sample + VAE decode | 13.7 s | 16.9 s | −3.2 s |
| USDU | 27.3 s | 29.7 s | −2.4 s |
| ColorMatch | 2.3 s | 2.2 s | +0.1 s |
| SeedVR2 | 38.6 s | 44.2 s | −5.6 s |
| model upscale + Lanczos + blend | 13.7 s | 21.6 s | −7.9 s |
| **pipeline total** | **95.7 s** | **115.6 s** | **−19.9 s** |
| **peak VRAM** | **55.0 GB** | **56.8 GB** | **−1.8 GB** |

krea2pipe is 17.2% faster for equivalent batch-2 work. Reference image writes
occur outside its timers. ComfyUI loads the Krea 2 checkpoints before its
timers, so cold-start totals are not directly comparable.

The 4B Qwen encoder remains pinned so theme expansion and conditioning reuse
the same weights. This reduces a resident encode from 1.3 s to 0.05 s and adds
7.57 GB of persistent VRAM. Measured batch-2 peaks were 69.1 GB during the
cold compiled run and 55.0 GB warm. No parity-safe GPU stage showed a remaining
performance gap.

### Where the time went

Baseline official SeedVR inference took **88 s / 62.8 GB**. Six optimizations
reduced that cost:

1. **cuDNN `Conv3d` workaround** (`conv3d_compat.py`, ~9 s). PyTorch 2.9/2.10
   built against cuDNN ≥ 9.10.2 dispatch fp16/bf16 `Conv3d` through a path that
   uses ~3× the memory and is much slower. Calling `torch.cudnn_convolution`
   directly avoids it. Both VAEs are `Conv3d`-based, so the optimization also
   helps the Krea 2 VAE.
   SeedVR2 VAE encode 5.9 → 3.6 s, decode 12.8 → 7.8 s.
2. **Spatial VAE tiling** (`seedvr2/vae/tiling.py`, ~10 s and 35 GB). The
   official repo only has whole-frame VAE. The default uses 1024 px tiles with
   128 px overlap and is numerically stable.
3. **numpy pin** (~1.5 s). `color-matcher`'s `hm-mkl-hm` transfer is ~1.7×
   slower on numpy ≥ 2.4 (5.9 s vs 3.5 s on a 2496² image), so `pyproject.toml`
   caps it at `<2.4`.
4. **Regional `torch.compile`** (~7 s warm). The 28 repeated Krea2 blocks share
   one dynamic compiled graph across base and USDU resolutions. The RealPLKSR
   4× model runs channels-last and compiled. The final blend path defaults to
   1024 px tiles on the target A100/H100 GPUs, with automatic 512 px retry after
   a CUDA OOM. USDU keeps 512 px for its smaller 1248 px input: a production-shape
   H100 benchmark found 1024 px was about 2% slower and used 3.7× the isolated
   upscaler VRAM there. USDU's separate diffusion tile geometry is unchanged.
5. **Cross-image batching**. RealPLKSR and USDU submit corresponding tiles
   together. Independent `ColorMatch` transfers run on four CPU workers; at
   batch 4 this reduced that stage from 8.0 s to 2.6 s. Tiled model upscaling
   now caches one broadcast feather mask per tile shape and uses a single-channel
   denominator instead of rebuilding batch/channel copies. At the real 2496 px
   input size this reduced the H100 upscale from 2.32 s to 2.07 s with bit-exact
   output. Batched PIL/Lanczos and USDU image operations use up to four workers;
   a four-image 4096→2048 Lanczos resize fell from 2.13 s to 1.10 s, also exactly.
6. **Native GQA and static-input reuse**. Krea2 passes its 48 query heads and
   12 KV heads directly to SDPA instead of materialising four copies of K/V.
   Prompt fusion, resolution-dependent RoPE, and sigma schedules are cached
   across identical USDU tile calls, and the ancestral sampler no longer
   evaluates CUDA sigma scalars as Python booleans. On H100, four repeated
   tile-setup calls fell from 11.21 ms to 2.74 ms.
7. **Native SeedVR2 layout operations**. Hot-path channel and video-axis
   rearrangements use PyTorch `movedim`/`permute` directly, following the
   optimization used by the ComfyUI SeedVR2 integration without changing
   tensor values.

For the optional mixed-FP8 SeedVR2 checkpoint, `seedvr2-fp8-backend = "auto"`
chooses native FP8 on Ada/Hopper/Blackwell (CUDA capability 8.9+). On older
GPUs it chooses the faster BF16/FP16 conversion when the converted checkpoint
plus 12 GiB of runtime headroom fit in currently available memory, then falls
back to Marlin W8A16. CPU and unsupported GPUs use conversion because no packed
kernel is available. BF16 Marlin requires Ampere or newer; FP16 Marlin supports
CUDA capability 7.5+. The setting can also force `native`, `marlin`, or
`convert`; unsupported forced modes fail explicitly. Marlin keeps 285 aligned
linear weights in FP8, while the one unaligned input projection and the mixed
FP16 block use ordinary compute-dtype linear layers. `sgl-kernel==0.3.21`
provides the bundled Marlin kernels.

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

The ComfyUI SeedVR2 integration also motivated a `torch.compile` probe. Compiling
the repeated SeedVR2 blocks improved a warm 256 px H100 run by 1.12×, but changed
the result by 0.27/255 mean absolute error (13.45/255 maximum). It therefore
remains disabled; the small gain does not justify a quality-changing default.
Larger 1536/2048 px SeedVR2 VAE tiles were also rejected: at 4096 px they were
slower than the 1024 px default, consumed more VRAM, and changed decoded pixels.

---

## Batch queue and service

The public CLI has generation, inspection, and profile-management forms:

| Command | Behavior |
| --- | --- |
| `krea2pipe --config FILE` | Run the `source` or `theme` mode configured in TOML |
| `krea2pipe --config FILE --prompt TEXT` | Generate `TEXT` once; configured source/theme queue settings are ignored |
| `krea2pipe --config FILE --reset-status` | Clear completion state for the selected mode and exit |
| `krea2pipe --generate-config [FILE]` | Write a complete documented TOML template and exit |
| `krea2pipe --list-profiles` | List packaged profiles and revisions |
| `krea2pipe --show-profile NAME` | Inspect a packaged profile and its Identity Edit layer |
| `krea2pipe --config FILE --show-effective-config` | Print the fully resolved TOML |
| `krea2pipe --config FILE --apply-profile NAME` | Apply or switch to the latest named profile |
| `krea2pipe --config FILE --upgrade-profile` | Upgrade the pinned profile revision |

Generation always requires `--config FILE`; only template generation does not.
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
  "/data/krea2/prompts/**/*.txt",
  "/data/krea2/campaign.prompts",
  "!/data/krea2/prompts/archive/**",
  "!/data/krea2/prompts/**/draft-?.txt",
]
batch-size = 2
state-dir = "/data/krea2/state"
output-dir = "/data/krea2/output"
subdir = "%hostname"
```

Source mode is an event-driven consumer. Linux filesystem events index newly
added files immediately; existing immutable files are not reread. Byte offsets,
lengths, compact prompt IDs, and completion state live in
`STATE_DIR/.krea2pipe-source.sqlite3`; full prompt text remains only in source
files and one prompt is read on demand. A metadata-only tree reconciliation
runs every five minutes by default to recover from missed events or unsupported
filesystems. Set `reconcile-interval = 0` for a finite run that consumes the
current files and exits.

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
`state-dir` persistent. `output-dir` contains images only and may be removed
while the service is idle without losing queue completion state.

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

Theme progress, the resolved base/USDU/SeedVR2 seeds, and the next prompt index
are atomically persisted in
`STATE_DIR/.krea2pipe-theme-progress.json`. Restarting resumes the same
sequence; increasing a finite `prompt-count` continues it. The expanded prompt,
original theme, index, prompt seed, and expansion-system source are also stored
inside every image's reproducibility manifest.

Completion advances only after every output image is durably saved. Source mode
then commits the prompt ID transactionally to SQLite; theme mode atomically
advances its JSON progress file. If the process or machine stops mid-image, the
active prompt remains pending and is safely retried. To consume the selected
source or theme again, clear only its completion state:

```bash
krea2pipe --config krea2pipe.toml --reset-status
```

Resetting status does not delete existing images.

The recommended service configuration is TOML:

```bash
sudo deploy/install-krea2pipe-service.sh
journalctl -u krea2pipe -f
```

The installer runs the service as `azureuser`, installs the locked environment and
application under `/data/krea2`, configures `/data/ComfyUI/models` as the model
root, and enables the systemd service. Prompt files placed under
`/data/krea2/prompts` are consumed recursively and images are written under
`/data/krea2/output/<hostname>`. The portable `%hostname` subdirectory token is
resolved when each image is saved. Existing configuration and outputs are
preserved when the installer is rerun. Pass `--no-start` to install or update
the service without starting it. The deployment script targets a Debian/Ubuntu
systemd host; the `azureuser` account and `/data/ComfyUI/models` must already
exist.

Deployment does not change the selected pipeline unless requested. To switch
profiles after installing the new code:

```bash
sudo deploy/install-krea2pipe-service.sh --pipeline seedvr2-blend
sudo deploy/install-krea2pipe-service.sh \
  --pipeline identity-seedvr2-blend \
  --identity-reference /data/krea2/faces/reference.jpg
sudo deploy/install-krea2pipe-service.sh --pipeline usdu-seedvr2-blend
sudo deploy/install-krea2pipe-service.sh --upgrade-profile
```

Profile application is atomic, creates a timestamped TOML backup, preserves
operational settings, validates the effective configuration, and only then
starts the service. Existing source, state, output, API, service-mode, and
logging values are never rewritten by deployment.

The installer is also the service launcher, so deployment, readiness handling,
and runtime paths stay in one versioned file. Its privileged preflight retries
the `/data` mount and GPU initialization every 30 seconds without creating a
service restart storm. A soft `Wants=`/`After=` dependency lets systemd finish
the initial `data.mount` attempt before preflight runs, without preventing
recovery when the disk appears late. Preflight waits for cloud-init to finish
editing `fstab`; after a mount failure it re-probes the configured block device
to restore missing udev filesystem links, reloads generated mount units, and
retries `data.mount`. It initializes headless GPUs with `nvidia-smi`, loads
NVIDIA Unified Virtual Memory, and verifies CUDA through the installed PyTorch.
The renderer then starts as `azureuser` with `NoNewPrivileges=true`; systemd's
single native restart policy handles later process failures.

For a RAID-backed `/data`, define the array and filesystem persistently in
`mdadm.conf` and `/etc/fstab`; do not rely on a one-time manual mount. `nofail`
may be retained so an unavailable data disk does not block the whole machine.
Verify the dependency and boot result with:

```bash
systemctl show krea2pipe -p SubState -p NRestarts -p After
systemctl status data.mount krea2pipe
journalctl -b -u data.mount -u krea2pipe
```

The installer does not require uv to be installed beforehand. It first reuses,
in order, an explicit `UV_BIN`, `/data/krea2/bin/uv`, uv from root's `PATH`, or
the invoking sudo user's `~/.local/bin/uv`. If none exists, it downloads
Astral's official standalone installer over HTTPS and runs it as `azureuser` with
`UV_UNMANAGED_INSTALL=/data/krea2/bin` and `UV_NO_MODIFY_PATH=1`. This avoids
root-owned uv state and does not alter shell profiles. Clean bootstrap requires
`curl` or `wget`; later redeployments reuse the application-local binary and can
run without downloading uv again. The bootstrap defaults to uv 0.12.3; override
only the version when necessary:

```bash
sudo UV_VERSION=0.12.3 deploy/install-krea2pipe-service.sh
# Or force a trusted existing executable:
sudo UV_BIN=/path/to/uv deploy/install-krea2pipe-service.sh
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

### Local HTTP image API

Service mode is configured with three flat TOML keys:

```toml
service-mode = true
api-host = "127.0.0.1"
api-port = 8787
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `service-mode` | `false` | Run the API alongside source/theme processing. The deployment installer changes this to `true`. CLI `--prompt` and `--reset-status` never start the API. |
| `api-host` | `"127.0.0.1"` | Numeric loopback IPv4 or IPv6 address. Hostnames and non-loopback addresses are rejected. |
| `api-port` | `8787` | Unused TCP port from 1 to 65535. The installer preserves an existing custom port. |

There is intentionally no authentication or TLS. Loopback-only binding is
therefore mandatory; use operating-system access controls or an authenticated
local proxy if another trust boundary is needed. The API does not accept
generation prompts: watched files/folders and configured themes remain the only
inputs. Source service mode requires `reconcile-interval > 0` so watching stays
active. When a finite theme reaches `prompt-count`, generation becomes idle but
the API continues running.
The installer enforces `service-mode = true` and `api-host = "127.0.0.1"`.
It preserves a configured API port and changes an explicit finite
`reconcile-interval = 0` to 300 seconds so the deployed
source watcher remains persistent.

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Returns HTTP 200 when ready and 503 while starting, degraded, or stopping |
| `GET /v1/status` | Active mode, worker stage, current source/theme item, queue progress, uptime, and last error |
| `GET /v1/images?limit=50&cursor=ID` | Newest-first catalog; `limit` defaults to 50 and accepts 1–200 |
| `GET /v1/images/{id}` | Download the original image |
| `GET /v1/images/{id}/thumbnail?max_side=512` | Cached WebP thumbnail; defaults to 512 and accepts 1–1024 without upscaling |
| `GET /v1/images/{id}/generation-data` | Extract the embedded krea2pipe reproducibility manifest as JSON |
| `DELETE /v1/images/{id}` | Permanently remove the image and cached thumbnails |

```bash
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/v1/status
curl 'http://127.0.0.1:8787/v1/images?limit=20'
curl -o thumbnail.webp \
  'http://127.0.0.1:8787/v1/images/IMAGE_ID/thumbnail?max_side=1024'
curl http://127.0.0.1:8787/v1/images/IMAGE_ID/generation-data
curl -X DELETE http://127.0.0.1:8787/v1/images/IMAGE_ID
```

JSON errors consistently use
`{"error":{"code":"...","message":"..."}}`. The image-list response contains
an `images` array and a nullable `next_cursor`; pass that cursor unchanged to
fetch the next page. Status states are `starting`, `idle`, `running`,
`degraded`, and `stopping`.

The catalog is derived from complete PNG, JPEG, and WebP files beneath
`output-dir`, so manual additions and deletions are reflected without a second
database. Hidden files, unsupported files, unsafe symlinks, and incomplete
atomic-save temporary files are excluded. Generated thumbnails are cached under
`state-dir/thumbnails`; deleting `output-dir` while idle remains safe. Image IDs
are opaque hashes of relative output paths and therefore change if files are
renamed. A missing manifest returns 404; malformed or unsupported embedded data
returns 422. Deletion is immediate and irreversible.
Deleting an image does not reset source/theme completion state, so it will not
automatically regenerate; use `--reset-status` when regeneration is intended.

`--generate-config` writes `krea2pipe.toml` in the current directory. Pass a
path to write elsewhere, for example
`krea2pipe --generate-config /etc/krea2pipe.toml`. The generated file contains
every operational default with comments plus a pinned pipeline selector;
profile-owned values stay in packaged, versioned definitions. Optional
`sources`, `theme`, and edit-reference entries are left commented. Existing
files are never overwritten.
Set `prompt-mode` to select one configured block; the other block is ignored.
A one-shot `--prompt` ignores both blocks but retains every generation setting
from the file.

Configuration schema 2 and all three profile header fields are mandatory;
implicit schema-1 flat files are rejected.

Krea2Pipe provides three profiles:

| Profile | Pipeline |
| --- | --- |
| `seedvr2-blend@1` (default) | 2048-class base, SeedVR2 4096, blend 0.4 |
| `identity-seedvr2-blend@1` | Identity Edit base, SeedVR2 4096, blend 0.4 |
| `usdu-seedvr2-blend@1` | 2048-class base, 2x USDU, SeedVR2 4096, blend 0.4 |

Identity Edit and USDU are not currently composable, so there is deliberately
no identity-USDU profile. The default profile avoids the slower USDU and
standalone ColorMatch stages:

```toml
config-schema = 2
pipeline-profile = "seedvr2-blend"
profile-revision = 1
identity-edit = false
```

Profiles are pinned: installing newer code does not silently change an
existing file. `--upgrade-profile` prints the packaged-setting diff, explicitly
moves the pin to the newest revision, and retains `[pipeline-overrides]`;
applying a named profile uses its latest revision and clears old overrides unless
`--keep-pipeline-overrides` is supplied. Effective precedence is packaged
profile (including the composed Identity Edit layer), then
`[pipeline-overrides]`, then operational settings. Inspect before generation
with:

```bash
krea2pipe --list-profiles
krea2pipe --show-profile seedvr2-blend
krea2pipe --show-profile identity-seedvr2-blend
krea2pipe --config krea2pipe.toml --show-effective-config
```

Intentional pixel-affecting deviations belong only in the final table:

```toml
[pipeline-overrides]
steps = 10
sampler = "euler"
```

Supported aspect ratios are `1:1`, `2:3`, `3:2`, `3:4`, `4:3`, `9:16`,
`16:9`, and `21:9`. A random seed is chosen when the service starts; prompt
lines still receive durable source/content identities during that process, and
the resolved seed is written to image metadata. LoRAs are merged in listed
order and may each use a different strength. `dtype` controls model compute precision and VRAM;
`bfloat16` is recommended for the target A100, while `float16` is available
for hardware compatibility and `float32` mainly for debugging.

The final blend stage applies `blend-upscale-model`, resizes the reference with
Lanczos, optionally applies the configured 1× `blend-refiner-model`, and blends
the result into SeedVR2. Set `blend-refiner-model = ""` to skip refinement or
`run-blend = false` to return SeedVR2 directly.

### Image formats and reproducibility metadata

The saver supports PNG, JPG/JPEG, and WebP. Every final image and optional
intermediate contains two forms of metadata:

- An A1111-compatible `parameters` record with the prompt, negative prompt,
  steps, sampler, CFG, seed, base size, and diffusion model.
- A versioned `krea2pipe.generation` JSON manifest with all pixel-affecting
  settings and profile provenance: model identifiers and LoRAs, resolved seeds, base dimensions,
  sampler and scheduler, USDU, ColorMatch, SeedVR2, blend, dtype, batch index,
  image stage, output dimensions, and software versions.

PNG stores these as `parameters` and `krea2pipe` text chunks. JPEG and WebP
store the parameters in EXIF `UserComment` and the JSON manifest in EXIF
`ImageDescription`. PNG uses fast level-1 lossless compression so saving a
4096-class output does not dominate generation time. Read the structured
manifest directly:

```python
import socket

from krea2pipe.metadata import read_generation_manifest

settings = read_generation_manifest(
    f"/data/krea2/output/{socket.gethostname()}/image.png"
)
```

Machine-local model-root paths are intentionally omitted; absolute checkpoint
paths are reduced to filenames. Reproducing the same pixels therefore requires
the same model files, application/PyTorch versions, and compatible hardware in
addition to the embedded settings.

The supplied unit keeps the `torch.compile` cache under
`/var/cache/krea2pipe`, so it survives a reboot. It restarts after transient
failures but stops after five starts in five minutes instead of looping on
a bad configuration. Adjust its `User`, paths and config before installing it
on another account. Producers can atomically add prompt files to any configured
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
silently split a batch because doing so can change numerical results; the
active prompt remains pending and can be retried after adjusting the config.
Color-transfer failures and output errors are also fatal rather than producing
a success-shaped fallback.

Console logging defaults to `INFO` and is available through `journalctl` under
systemd. Set `log-level = "DEBUG"` for diagnostics or configure
`log-file = "/data/krea2/logs/krea2pipe.log"` for an additional rotating log
(10 MiB per file, five backups). A clean interruption exits with status 130
without marking the active prompt complete.

---

## Layout

```
src/krea2pipe/
  workflow.py      stage orchestration (WorkflowConfig / run_workflow)
  color_match.py   optional standalone color-transfer stage
  blend.py         optional model-upscale / Lanczos / blend stage
  cli.py           `krea2pipe` command line entry point
  batch.py         prompt file/folder queue and persistent resume ledger
  http_api.py      loopback monitoring and generated-image management API
  config.py        TOML service configuration
  accel.py         transparent backend tuning and regional torch.compile
  pipeline.py      Krea2Pipeline: encode / sample / decode
  sampling.py      flow-model schedules and Euler-family samplers
  models/          dit.py (Krea 2 single-stream DiT), vae.py (Wan VAE), text_encoder.py
  edit.py          grounded-reference fitting, RoPE, attention bias, and edit forward
  loaders.py       model-root checkpoint loading
  lora.py          LoRA weight merging
  resolution.py    aspect-ratio-aware image dimension selection
  image_output.py  atomic image saving and portable parameters
  metadata.py      versioned image generation manifests and extraction
  prompting.py     official Krea 2 prompt-expansion system instructions
  image_ops.py     tensor/PIL conversion, resizing, and tiled scaling
  upscale.py       spandrel model upscaling with tiled inference
  usdu.py          UltimateSDUpscale
  conv3d_compat.py cuDNN Conv3d fast path (see "Where the time went")
  seedvr2/         embedded official SeedVR2 implementation (Apache-2.0)
    vae/tiling.py  spatial tiled VAE encode/decode
tests/               pytest suite (CPU + opt-in GPU)
```

## Licence / attribution

* `src/krea2pipe/seedvr2/` — derived from ByteDance-Seed/SeedVR, Apache-2.0
  (licence retained in that directory).
* Krea 2 model reference: <https://github.com/krea-ai/krea-2>.
* Additional provenance and development-only reference tooling are documented
  in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
