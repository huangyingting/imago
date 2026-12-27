# Imago algorithms

[Documentation index](../README.md) | [Design](../architecture/design.md) |
[Architecture](../architecture/architecture.md) | [Core flow](../architecture/core-flow.md)

## Scope and notation

This document describes the algorithms implemented by Imago, including
their tensor boundaries, numerical formulas, stage ordering, and important
invariants. It distinguishes current implementation behavior from broader
model interpretation.

Tensor layout notation:

| Symbol | Meaning |
| --- | --- |
| `B` | batch size |
| `C` | channels |
| `H`, `W` | image or latent height and width |
| `L` | token sequence length |
| `BHWC` | batch, height, width, channels |
| `BCHW` | batch, channels, height, width |

Workflow image tensors are `BHWC` floating-point values nominally in `[0, 1]`.
Latents are `BCHW` in the layout each backend's descriptor declares
(`latent_channels`, `latent_downsample`); Krea 2's, for example, have 16
channels at `H/8 x W/8`. The VAE maps image values from `[0, 1]` to model
space `[-1, 1]` for encoding and reverses that mapping after decoding.
Sections named after a model describe that backend's own implementation.

## Algorithm map

```mermaid
flowchart TD
    A[Resolve dimensions] --> B[Encode text]
    B --> C{Reference mode?}
    C -- yes --> D[Ground images and encode clean references]
    C -- no --> E[Prepare text context]
    D --> E
    E --> F[Optional conditioning enhancers]
    F --> G[Create latent noise]
    G --> H[Flow-model sampling]
    H --> I[VAE decode base image]
    I --> J[Enabled finishing stages in plan order]
    J --> T[Encode image and metadata]
```

### Finishing order

The execution plan (`planning.py`) lists the enabled finishing stages in one
fixed order; each reads the previous stage's image:

| Order | Stage | Section |
| ---: | --- | --- |
| 1 | DLSS 5 before upscaling | [DLSS 5](#dlss-5) |
| 2 | tiled redraw | [Tiled redraw](#tiled-redraw) |
| 3 | color match (pre-redraw image to redraw) | [Color matching](#color-matching) |
| 4 | direct model upscale | [Conventional model upscaling](#conventional-model-upscaling) |
| 5 | SeedVR2 | [SeedVR2](#seedvr2) |
| 6 | blend (SeedVR2's input into its output) | [Resize and blend](#resize-and-blend) |
| 7 | final cleanup | [Final cleanup](#final-cleanup) |
| 8 | restoration | [Optional restoration](#optional-restoration) |
| 9 | neutral tonal balance | [Neutral tonal balance](#neutral-tonal-balance) |
| 10 | DLSS 5 final step | [DLSS 5](#dlss-5) |

`workflow._FINISHERS` declares every post-diffusion stage once: its timing
name, residency owners, memory admission and out-of-memory advice. On CUDA,
the DLSS stages and every stage after color matching first admit their weights
plus an estimated working set (`memory_admission`), evicting resident
components least recently used first only as far as the estimate requires;
the model-free cleanup and tonal balance are sized by their pixel count and run
on the job's device. A stage that still runs out of memory releases the
diffusion runtimes (DLSS: the finished enhancement models) and retries once.
RGB-only stages run without the alpha channel, which is re-attached at the
end.

## Base resolution

### Selection precedence

Exact dimensions win only when both `width` and `height` are configured.
Otherwise, Imago derives dimensions from `aspect-ratio`, `megapixels`, and
`multiple-of`.

For an aspect ratio `r_w:r_h`, requested area `M` in Mi-pixels, and alignment
multiple `m`:

```text
pixels = M * 1024 * 1024
scale  = sqrt(pixels / (r_w * r_h))
width  = round((r_w * scale) / m) * m
height = round((r_h * scale) / m) * m
```

The final area is approximate because each side is rounded independently.
`multiple-of` must be divisible by eight. Exact width and height must each be
multiples of eight.

Examples with `multiple-of = 32`:

| Aspect ratio | Megapixels | Resolved dimensions |
| --- | ---: | ---: |
| `1:1` | 4.0 | `2048 x 2048` |
| `1:1` | 1.5 | `1248 x 1248` |
| `3:4` | 3.0 | `1536 x 2048` |
| `16:9` | 2.25 | `2048 x 1152` |

Area-based sizing makes base sampling cost and VRAM more comparable across
aspect ratios. Exact dimensions remain available for a fixed output contract.
For each model family's upstream recommended native resolutions, alignment
multiples, and comparison with Studio's default presets, see
[Model native resolutions](../models/model-resolutions.md).

## Text conditioning

### Krea 2 text path

The positive and negative prompts are wrapped in the Krea 2 Qwen3-VL chat
template. The fixed system/user prefix tokens are removed from the returned
conditioning sequence.

The raw outputs (before the final RMSNorm) of 12 Qwen decoder layers are
selected (`TEXT_DECODER_LAYERS`, zero-based):

```text
1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34
```

Each selected output has width 2560. They are stacked and flattened so the final
conditioning shape is:

```text
(B, L, 12 * 2560)
```

The DiT reshapes this to `(B, L, 12, 2560)` before applying the text-fusion
path. A batch-one context is expanded to the image batch without re-encoding.

### Weighted negative conditioning

The separate negative prompt recognizes `(concept:weight)` expressions with
positive magnitudes for models whose descriptor declares
`weighted_negative_prompt` (Krea 2); requests that use the syntax with any
other model are rejected instead of encoding it as literal text. The encoder's
own tokenizer maps weighted spans through its offset mapping on the exact full
chat string the encoder runs; a span that maps to no token, or into the
stripped chat prefix, is rejected. Grounded prompts are mapped after image
placeholders have expanded, so their text positions include the visual-token
prefix.

For a selected token hidden state `H`, neutral hidden state `H0`, and magnitude
`w > 0`, conditioning is:

```text
H_weighted = H0 + abs(w) * (H - H0)
```

The neutral row has the same sequence length and uses Qwen's pad token. In
grounded mode it retains the original visual embeddings, position IDs, visual
mask, and deep-stack features. Unweighted concepts use magnitude `1`, which
leaves normal conditioning unchanged. The resulting conditioning is evaluated
only by the independent negative DiT branch.

### Prompt adherence

Prompt adherence modifies Krea 2's existing text-fusion representation rather
than adding classifier guidance.

Let `R` be the original `txtfusion(context)` output. When adherence strength is
nonzero:

1. Split the stacked 12-layer taps into 24 equal chunks.
2. Scale them by a fixed 24-entry activation profile and global multiplier 15,
   each interpolated from 1 by the strength.
3. Run the candidate through the same fusion path.
4. Compute candidate delta `Delta = candidate - R`.
5. Limit the relative root-mean-square delta:

```text
rms(Delta) / rms(R) <= 0.75
```

6. Apply the configured text scale through the text MLP.

Zero strength with `text-scale = 1` preserves the normal path.

### Seed variance

Seed variance perturbs every model's conditioning tensor the same way before
sampling (`enhancers.vary_conditioning`). It is disabled when strength is zero
and then returns the original tensor object unchanged.

For each batch item, deterministic derivation from the item's own seed (see
[Batch sampling](#batch-sampling)) creates separate random streams for:

- noise values;
- the random selection mask.

This domain separation prevents mask generation from consuming the same stream
as perturbation values.

Options determine:

- uniform or Gaussian perturbation;
- element-level or whole-token selection;
- the percentage to perturb;
- a protected prefix or suffix percentage;
- strength as a multiple of the measured conditioning standard deviation.

Batch-one conditioning is expanded before independent per-image perturbations
are applied, so each image's variance equals that of the single render of its
seed.

## DiT image tokens and position encoding

The Krea 2 DiT uses patch size 2 at the latent boundary.

### Tokenization

1. Pad latent height and width to patch-size multiples.
2. Rearrange each `2 x 2` latent patch into one token.
3. Project patch tokens with the model's first layer.
4. Concatenate:

```text
[text tokens | image tokens]
```

If the latent has 16 channels, each raw image token contains
`16 * 2 * 2 = 64` values before projection.

### Position IDs and RoPE

Position identifiers have three axes:

```text
[time, y, x]
```

Text positions use zero-valued spatial axes. Image positions enumerate their
latent patch grid. The per-axis rotary embeddings are concatenated and applied
to attention queries and keys.

Identity Edit extends this same positional system with separate clean-reference
frames before the noisy target frame.

### Reconstruction

After the last transformer block:

1. The final projection operates on the combined sequence.
2. Only the image-token span is retained.
3. Tokens are rearranged back to `BCHW`.
4. Patch padding is cropped to the original latent dimensions.

The architectural sequence layout and shapes are stable code behavior. Exact
floating-point attention results are not guaranteed across PyTorch, CUDA, or
kernel versions.

### Krea 2 VAE

Krea 2 uses the Qwen-Image VAE (Wan 2.1 architecture) on still images
(`models/krea2_vae.py`). A still-image latent has one temporal frame, and full
causal temporal padding makes every earlier frame zero, so each causal 3D
convolution reduces to its kernel's last temporal slice applied as a 2D
convolution. Checkpoints keep their 3D weights and are sliced as they load;
temporal feature caching and temporal up- and downsampling are not needed.

## Flow-model parameterization

`FlowModelSampling` uses a shifted continuous sigma parameterization whose
shift `mu` each backend sets: Krea 2 uses `1.15`, Z-Image `ln 3`, Ideogram 4.6
`0`, and Qwen-Image 2.1 interpolates `mu` linearly in the latent sequence
length (`backends/qwen_image.dynamic_shift_mu`). MOSS-Image builds its own
shifted schedule at shift 5 (`backends/moss_image/schedule.py`).

For normalized time `t` and exponent `p = 1`:

```text
               exp(mu)
S(t) = --------------------------
       exp(mu) + (1 / t - 1)^p
```

Ten thousand values are precomputed for `t = 1/T, ..., T/T`, where
`T = 10000`.

The percentage mapping is:

```text
percent <= 0  -> sigma 1
percent >= 1  -> sigma 0
otherwise     -> S(1 - percent)
```

### CONST model scaling

Given sigma `s`, random noise `n`, latent `z`, and model velocity output `v`:

```text
model input             = current noisy state
denoised estimate D     = model_input - s * v
initial noise scaling   = s * n + (1 - s) * z
inverse noise scaling   = sampled_state / (1 - s)
```

The sampler functions receive a model wrapper that returns the denoised
estimate `D`, not raw velocity `v`.

## Sigma schedules

All samplers consume adjacent sigma pairs. Supported schedules are:

| Scheduler | Construction |
| --- | --- |
| `sgm_uniform` | Uniform spacing in the model's timestep domain |
| `normal` | Uniform timestep spacing from maximum to minimum sigma |
| `simple` | Evenly spaced indexes selected from the precomputed sigma table |
| `beta` | Beta-distribution quantiles mapped to discrete model timesteps |

The simple scheduler selects from the descending precomputed sigma table and
terminates at zero.

The beta scheduler:

1. Creates evenly spaced values on `[0, 1)` and reverses them.
2. Applies the configured beta percent-point function.
3. Rounds to nearest discrete timestep.
4. Removes adjacent duplicate timesteps.
5. Terminates at zero.

### Partial denoise

For requested step count `N` and denoise fraction `d`:

- `d` absent or above `0.9999`: use the normal full schedule;
- `d <= 0`: return an empty schedule;
- otherwise build `floor(N / d)` steps and retain only the final `N + 1`
  sigma entries.

This starts sampling later in the trajectory while preserving the requested
number of integration intervals. Every backend's refine slices its schedule
this way (`sampling.executed_sigmas`), so a refine step count means the same
work on every model.

## Initial and sampler noise

Each batch item's latent noise is generated deterministically on CPU from that
item's seed (`sampling.item_seed`: the request seed for the first image, then
`seed + index` modulo `2^64`). A separate seeded per-device sampler supplies
stochastic sampler noise from the same item seed. When that sampler itself
runs on CPU, its seed is offset by one so it does not reuse the initial-noise
stream.
`dpmpp_sde_gpu` instead uses a seeded Brownian tree on the latent device so
its two substeps receive consistent increments from the same stochastic path.

Source queue seeds add a stable durable-prompt offset. Theme seeds add the
prompt index. Arithmetic is modulo `2^64` for base/tiled redraw and modulo `2^32` for
SeedVR2.

### Batch sampling

Every backend samples a batch through `sampling.sample_items`: one sampling
run per image, each on the same batch-one graph a single render uses, so each
image of a batch equals the single render of its own seed. The backend
supplies a denoiser context per item; it stays open for the whole run, so a
model can open runtime-adapter gates there (`sampling.gated_adapters`) or
register step state (`sampling.step_state`). Qwen-Image 2.1 registers its
prefix K/V cache this way: when a denoiser call compiled new graphs,
`sampling.sample` restores the registered state and runs the call again, so a
process's first render matches its later ones.

## Euler sampler

At step `i`, let:

- `x_i` be the current state;
- `s_i` be the current sigma;
- `s_(i+1)` be the next sigma;
- `D_i` be the model's denoised estimate.

The derivative and Euler update are:

```text
d_i = (x_i - D_i) / s_i
dt  = s_(i+1) - s_i
x_(i+1) = x_i + d_i * dt
```

This sampler adds no stochastic noise.

## Additional native solvers

The service also implements the Krea 2 Turbo finalist samplers used by Studio
and Compare:

| Sampler | Method |
| --- | --- |
| `heun` | Two-evaluation Heun update with an Euler final interval |
| `exp_heun_2_x0` | Deterministic second-order exponential Heun in data-prediction and half-log-SNR space |
| `dpm_2_ancestral` | Second-order DPM update with rectified-flow ancestral re-noising |
| `dpmpp_2s_ancestral` | Two-stage DPM-Solver++ with rectified-flow ancestral re-noising |
| `dpmpp_sde_gpu` | Two-stage stochastic DPM-Solver++ with seeded device-local Brownian increments |
| `res_multistep` | Deterministic second-order residual multistep update |
| `sa_solver_pece` | Stochastic Adams predictor-evaluate-correct-evaluate update |

Log-SNR solvers move an exact first sigma of one just below the endpoint before
calling `logit`, and all solvers short-circuit the final zero-sigma interval to
the denoised estimate. Stochastic samplers use the job seed, so repeated runs
with the same complete configuration remain reproducible.

## Heun++ 2 sampler

`heunpp2` is a deterministic three-evaluation solver. For each interval, it
first takes an Euler prediction. Interior intervals evaluate the model at the
next two sigma values and blend all three derivatives:

```text
w2 = s_(i+1) / (3 * s_0)
w3 = s_(i+2) / (3 * s_0)
d' = (1 - w2 - w3) * d_i + w2 * d_(i+1) + w3 * d_(i+2)
x_(i+1) = x_i + d' * dt
```

The penultimate interval uses a two-evaluation Heun update with
`w2 = s_(i+1) / (2 * s_0)`. The final interval uses Euler because no later
sigma is available. The implementation follows the upstream k-diffusion
algorithm and works with every supported schedule, including `sgm_uniform`.

## Euler ancestral rectified-flow sampler

For ancestral strength `eta`, define:

```text
downstep_ratio = 1 + (s_next / s - 1) * eta
s_down         = s_next * downstep_ratio
a_next         = 1 - s_next
a_down         = 1 - s_down

renoise_coeff =
    sqrt(s_next^2 - s_down^2 * a_next^2 / a_down^2)
```

The deterministic interpolation is:

```text
r = s_down / s
x = r * x + (1 - r) * D
```

When `eta > 0`, the renoising step is:

```text
x = (a_next / a_down) * x
    + normal_noise * s_noise * renoise_coeff
```

For a zero-size sigma interval, the implementation uses `x = D` directly.

## ER-SDE sampler

ER-SDE is an optional one-, two-, or three-stage solver. `max_stage` outside
`1..3` is rejected.

The solver derives:

```text
half_log_snr_i = -logit(s_i)
lambda_i       = exp(-half_log_snr_i)
alpha_i        = s_i / lambda_i

noise_scaler(v) = v * (exp(v^0.3) + 10)
```

For one interval from `s` to `t`, define:

```text
alpha_ratio = alpha_t / alpha_s
noise_ratio = noise_scaler(lambda_t) / noise_scaler(lambda_s)
```

The first-stage update is:

```text
x_t = alpha_ratio * noise_ratio * x_s
      + alpha_t * (1 - noise_ratio) * D_s
```

Stage two uses the change between current and previous denoised estimates to
form a first derivative correction. It numerically approximates the required
coefficient integral on 200 lambda points.

Stage three uses the change between the current and previous first derivatives
to add a second derivative correction.

When stochastic noise is enabled, Gaussian noise is scaled by:

```text
alpha_t * sqrt(
    lambda_t^2 - lambda_s^2 * noise_ratio^2
)
```

The first schedule value is moved just below the exact endpoint when necessary
to avoid an infinite logit. A zero-size interval again short-circuits to the
denoised estimate.

The equations above describe the implemented solver. They should not be used
to infer behavior for arbitrary alternate flow parameterizations without
checking the corresponding scaling functions.

## Classifier-free guidance

The pipeline computes positive and negative denoised predictions when CFG
requires them:

```text
guided = negative + cfg * (positive - negative)
```

At `cfg = 1`, the standard Krea 2 path skips unnecessary
negative-conditioning evaluation.
Identity Edit reuses prepared reference context across positive and negative
passes where possible.

A model's contract may end CFG early (`BackendDescriptor.cfg_cutoff`, the share
of executed steps guided; `1` guides every step). Qwen-Image 2.1 and
Ideogram 4.6 declare `0.75`: their last quarter of steps runs the positive
prediction alone, which avoids halos and skips a quarter of the negative
passes. Z-Image declares `0.5`. The render plan records the cutoff in its
`GuidancePlan`, redraws build theirs with the refine model's
(`render_planning.guidance_plan`), and every runtime composes its positive and
negative predictions with `sampling.guided` from that plan. A step window spans
`(sigmas[k + 1], sigmas[k]]` for step `k`, so it counts steps rather than model
calls whatever the sampler evaluates inside a step.

Negative-conditioning guidance is an independent configuration mode:

```text
guided = positive + strength * (positive - negative)
```

The guided output is returned without mean, standard-deviation, or rescale
adjustment. The equation is used only for the configured number of initial
guidance steps (the same step window); later steps return the positive
prediction directly. Strength
`0.2` is therefore equivalent to ordinary CFG `1.2` within those early steps,
while keeping the positive evaluation and additional negative-conditioning
guidance amount
explicit. Strength `0` skips every negative pass. This mode requires `cfg = 1`.
It is the plan's `early_negative` guidance, which `sampling.guided` runs as CFG
at `1 + strength` over its window, and the shared single-pass compiler plans
it from the request. A model supports it by declaring the `negative_guidance`
feature with the `early_negative` guidance mode and its contract, without
runtime code.

## Identity Edit

Identity Edit contributes both semantic image grounding and clean latent
reference tokens.

```mermaid
flowchart LR
    I[Subject and optional scene BHWC] --> G[Training-matched fit geometry]
    G --> V[VAE encode clean reference]
    G --> Q[Qwen3-VL vision patches]
    P[Prompt] --> Q
    Q --> C[Grounded text context]
    V --> R[Reference latent tokens and RoPE frames]
    C --> D[Edit-aware DiT forward]
    R --> D
    T[Noisy target tokens] --> D
    D --> O[Target-token denoised output]
```

### Reference geometry

For source size `(h_s, w_s)` and target `(h_t, w_t)`:

Start with:

```text
scale = min(h_t / h_s, w_t / w_s)
```

This preserves the complete source. When the scaled image is within eight
percent of both target sides, the implementation uses a fill-scale crop path.
Otherwise, resized dimensions are rounded to multiples of 16 and a centered
crop is derived.

Masks use the same geometry as their corresponding reference, with bilinear
antialiased resizing. Images use bicubic antialiased resizing.

### Grounding image tokens

Each grounding image:

1. Must be one `BHWC` RGB image.
2. Is capped by `edit-grounding-px` when nonzero.
3. Is rounded to a multiple of `patch_size * merge_size`, currently 32.
4. Is constrained by encoder minimum and maximum pixel limits.
5. Becomes vision patch tokens plus grid metadata `[1, grid_h, grid_w]`.

The prompt template inserts one vision start/pad/end slot per image.
Multimodal position IDs have time, height, and width axes. The encoder verifies
that each image token span matches the declared grid length.

### Clean latent references

Fitted references are VAE-encoded and tokenized with replicated boundary
padding. A non-native fit may center-crop and resize the latent source to the
target latent shape. Each reference image is encoded once into the runtime's
shared reference cache (`ComponentRuntime.encode_references`), keyed by its
content hash, target size and image shape, so a reference an earlier render
encoded is reused whatever it is combined with. The DiT-projected source
tokens are cached by the references' content hashes and the latent shape.

The edit-aware DiT sequence is:

```text
[text | optional clean scene | clean subject | noisy target]
```

The forward pass returns only the target-token suffix. Optional attention bias
uses independent scene and subject multipliers for their reference columns. A
grayscale subject boost mask can limit the subject reference's boosted region.

## Style reference

The experimental Ostris path deliberately remains separate from Identity Edit
because its adapter was trained against a different token and timestep
contract:

```text
[text at t | noisy target at t | clean reference 1 at t=0 | reference 2 at t=0]
```

Text and target tokens use RoPE frame zero. Each reference starts its own
height/width grid at zero and uses frame one or two. Only the target span is
returned to the sampler. The reference images are independently area-fitted:
Qwen3-VL receives at most `384 * 384` pixels, while the clean VAE view receives
at most `1024 * 1024` pixels. Sources already within a budget retain their
native size; downscaled VAE views are snapped down to multiples of 16 without
exceeding either the source dimensions or the pixel budget.

The fused text context, projected clean-reference tokens, and RoPE frequencies
are prepared once and reused across denoising steps. Normal joint attention is
retained. Reference K/V caching is not valid for the bundled public adapter
because it was not trained with isolated reference attention.

## Model loading and LoRA application

### Checkpoint loading

Large models are instantiated on the `meta` device. Checkpoint tensors are
loaded on CPU, normalized, converted or retained according to quantization
policy, and assigned directly to the target device.

Unexpected keys fail loading. Missing keys fail after assignment. Two known
non-model payload tensors in community Krea2 files are explicitly ignored.

### LoRA equation

For low-rank matrices `A` and `B`, configured strength `s`, and optional alpha
(the adapter's scalar `.alpha` tensor, else the file's `ss_network_alpha`):

```text
alpha_scale = alpha / rank       # when alpha exists
alpha_scale = 1                  # otherwise

Delta_W = s * alpha_scale * (B @ A)
W       = W + Delta_W
```

A full-matrix LoKR (`lokr_w1`, `lokr_w2`) adds `s * kron(w1, w2)` and ignores
alpha. `lora.py` parses every adapter file for every model; a model family
supplies only its key mapper.

LoRAs are applied in configured order. Zero-strength entries are removed.
Identity Edit replaces ordinary style LoRAs with its packaged adapter.

Compute-dtype base weights receive the delta in place. Packed FP8/INT8 linears
retain `A` and `B` as compute-dtype side adapters evaluated after the packed
base operation. An enabled LoRA that patches no model weights is an error.

## Quantized checkpoint classification

Checkpoint parsing (`quantization.parse_quantized_checkpoint`) is shared by
every model's DiT, SeedVR2's included, and the Qwen text encoders; DiTs then
load through `loaders.load_quantized_into` and
`loaders.finalize_dit_quantization`.

```mermaid
flowchart TD
    A[Safetensors state] --> B[Extract INT8 ConvRot specs]
    B --> C[Extract FP8 scale metadata]
    C --> D{Detected format}
    D -->|compute dtype| E[Direct load]
    D -->|FP8| F{Backend}
    D -->|INT8| G{Backend}
    D -->|mixed| H[Reject unless explicitly allowed]
    F -->|convert| I[Dequantize to compute dtype]
    F -->|native| N[Scaled FP8 W8A8 linears]
    F -->|marlin| J[Packed W8A16 linears]
    G -->|convert| K[Inverse rotation and dequantize]
    G -->|kernel| L[Packed ConvRot W8A8 linears]
```

Format parsing happens before prefix projection and is repeated after selecting
a model prefix so incompatible mixed projections cannot pass unnoticed.

### Conversion reservations

An `auto` load that converts (INT8 without its kernel, FP8 without native FP8)
estimates the target compute-dtype bytes and atomically reserves that
conversion storage before model allocation. Concurrent DiT and text
encoder loads therefore cannot both make a decision using the same free-memory
snapshot.

## FP8

Scale metadata supports:

- `.scale_weight`;
- `.weight_scale`;
- `.comfy_quant`, retained as a serialized compatibility suffix.

Every required scale must be present and valid. Group scales resolve only to
group sizes 32, 64, or 128.

`auto` selects native FP8 where the device runs it and otherwise converts to
the compute dtype under a conversion reservation.

Native FP8 (`quantization/native_fp8.py`) keeps FP8 weights and quantizes activations to
FP8 E4M3 per row at run time, then runs `torch._scaled_mm` with the row
scales; the bias is added afterwards. It requires CUDA compute capability at
least 8.9 (on 8.9, BF16 compute only) and in- and out-features divisible by 16;
other FP8 linears are dequantized to compute dtype.

Marlin W8A16 requires:

- CUDA;
- FP16 or BF16 activation dtype;
- compute capability at least 7.5;
- compute capability at least 8.0 for BF16;
- two-dimensional FP8 weights;
- aligned linear dimensions, including `K` divisible by 128 and `N` divisible
  by 64.

Unaligned linears are dequantized to compute dtype. Explicit `marlin` fails on
unsupported devices and on FP8 formats other than E4M3FN; `auto` can select
conversion instead. A model that declares the Marlin fallback (SeedVR2) runs
Marlin when an `auto` conversion cannot reserve its memory.

A model that declares mixed storage (SeedVR2, whose norms and modulation cast
their parameters at use) keeps every checkpoint tensor's dtype on a kernel
backend. Native FP8 then leaves FP8 parameters outside the linears in FP8 and
casts FP8 buffers to the compute dtype; Marlin casts them to the compute dtype.

## INT8 ConvRot

INT8 ConvRot metadata contains:

- two-dimensional INT8 weights;
- per-row `weight_scale`;
- `convrot = true`;
- `convrot_groupsize`;
- optional format metadata.

The width must be divisible by the group size, and scale count must match the
weight rows. The regular Hadamard implementation accepts power-of-four group
sizes.

The kernel backend:

1. Rotates activations with the matching Hadamard transform.
2. Dynamically quantizes activation rows.
3. Executes the packed W8A8 operator through `comfy-kitchen`.

The conversion backend applies scale and the inverse regular Hadamard rotation
to reconstruct compute-dtype weights.

Kernel capability requires CUDA, supported compute dtype and GPU capability,
and a loadable `comfy-kitchen` operator. Explicit `kernel` raises when these
conditions are unmet; `auto` falls back to conversion.

## Conventional model upscaling

`upscale_with_model()`:

1. Converts `BHWC` to device `BCHW`.
2. Runs the spandrel model through `upscale.apply_tiled_model`, which the
   neural restoration models share.
3. Lanczos-resizes to an exact output size when one is requested.
4. Converts the result back to `BHWC`.

The default tile is 1056 pixels with a 32-pixel overlap; transformer
architectures (DAT, ATD, DRCT, HAT, SwinIR, Swin2SR) cap it at 544 (ATD 416)
and on CUDA may run several tiles per batch. On CUDA, inputs from 512 pixels
use whole tiles spread evenly along each side (`tiling.even_starts`); other
inputs step by `tile - overlap`. The stitched output stays on the GPU while it
fits. A CUDA out-of-memory error steps down, retrying each time: fewer tiles
per batch, then stitching on the CPU, then half-size tiles until the tile
would fall below 128, at which point the error propagates.

The direct model-upscale stage (`upscale.upscale_to_resolution`) runs this to
an aspect-preserving size whose longest side is `model-upscale-resolution`.

### Tiled accumulation

`tiling.py` holds the overlapping-tile arithmetic every tiled pass shares: tile
start rules, per-axis feather weights and the float32 weighted-sum
`Stitcher`. Each caller keeps its own start rule and feather curve. For every
input tile:

1. Run the model on a matching batch of tiles.
2. Construct or reuse an output-space feather mask.
3. Add `tile_output * mask` to the destination accumulator.
4. Add `mask` to a weight accumulator.
5. Divide accumulated output by accumulated weights.

Feather masks are cached by output tile shape, dtype, and device. This provides
smooth overlap without retaining a full set of output tiles.

## Tiled redraw

Every backend redraws the same way (`backends/refine_tiling.redraw`): it scales
the image by `upscale_by`, then refines it with partial denoise as its
descriptor's `refine_tiling` declares. Each image of a batch is redrawn on its
own from `seed + index`, so it equals the redraw of that image alone. The
`disabled` traversal keeps the scaled image without refining it.

### Target size

```text
target_w = round(input_w * upscale_by / multiple) * multiple
target_h = round(input_h * upscale_by / multiple) * multiple
```

`multiple` is the backend's latent patch. With an upscale model, an RGB image
is upscaled and then resized to the exact target; otherwise it is resized with
Lanczos.

### Refining a frame

The runtime's `refine_frame` refines each frame (the whole canvas or one
tile). The shared implementation (`refine_tiling.refine_by_sampling`)
VAE-encodes the frame, samples it from the `denoise` point of the stretched
schedule ([Partial denoise](#partial-denoise)) with the render's own denoiser
and guidance, and decodes it as RGB. A backend overrides only
`refine_sampler` or `refine_decode_args` when it samples or decodes a frame
its own way.

### Whole frame or tiles

A canvas up to `whole_frame_max_pixels` (4.2 MP by default) is refined in one
pass, so the model sees the whole picture. A larger canvas is refined in
overlapping tiles whose outputs are blended back with a feather ramp
(`cosine`, `cosine-full` or `linear`) across the overlaps; tile `i` is seeded
with `seed + i`. Along each side the redraw uses the fewest tiles that cover it
with at least the declared overlap, shrinks them to the smallest multiple that
still covers it, and spaces them evenly. The weighted sum is kept on the GPU
while it fits beside the model.

### Tile traversal

Backends that declare `honors_traversal` (Krea 2, Ideogram 4.6) follow the
requested order:

| Traversal | Order |
| --- | --- |
| `linear` | row-major |
| `checkerboard` | alternating tiles, then the remaining tiles |

## Color matching

The optional color-match stage transfers color statistics from the base image
to the tiled redraw image through the configured `color-matcher` method.

- Conversion and transfer run on CPU.
- Batch sizes above one use up to four worker threads.
- Strength zero is identity.
- The transferred image is interpolated with the original according to
  strength.
- Output is `float32` clamped to `[0, 1]`.

The default profile omits this stage because it omits tiled redraw.

## Optional restoration

The default-off restoration stage runs after final cleanup and before neutral
tonal balance. CLI, configuration, HTTP jobs, recipes, metadata, and Studio
share one mutually exclusive `restoration-mode` and a strength from zero to
one. The supported modes are `smart-sharpen`, `scunet-real-psnr`,
`scunet-real-gan`, and `dncnn-color-blind`; `off` preserves prior behavior.

Every mode accepts floating-point `BHWC` RGB tensors, preserves shape, dtype,
and batch ordering, and returns values in `[0, 1]`. Mode `off` or a zero
strength returns the original tensor object.

### Smart sharpening

Smart sharpening converts RGB to CIELAB and modifies only normalized
lightness. It subtracts a separable Gaussian blur, removes detail below the
configured threshold, compresses the remaining detail to limit halos, and
adds the bounded detail back at the configured amount. Replacing only
lightness reduces chroma shifts at high-contrast edges.

### Neural restoration

SCUNet real-PSNR, SCUNet real-GAN, and DnCNN color-blind use Spandrel
single-image descriptors with scale 1 and three-channel input/output. They run
through overlapping same-resolution 512-pixel tiles (`upscale.apply_tiled_model`),
which after a CUDA OOM stitch on the CPU and then use smaller tiles, then
interpolate the restored image with the original according to
`restoration-strength`.

Checkpoints are loaded locally from `restoration_models/` under the configured
model root:

- `scunet_color_real_psnr.pth`
- `scunet_color_real_gan.pth`
- `dncnn_color_blind.pth`

Imago does not bundle or provision these weights; operators must approve
their checkpoint terms and install them locally.

The rationale, external checkpoint evaluation, and adoption recommendation
are recorded in
[Eric Image Processing Nodes evaluation](../evaluations/eric-image-processing-nodes.md).

## Final cleanup

Final cleanup (`final_cleanup.py`, default off, strength `0.4` when enabled)
suppresses low-contrast high-frequency artifacts while protecting structural
edges. It converts the image to float32 CIELAB on its device, computes a
bilateral-filtered copy, and blends toward it with weight
`strength * (1 - edge_protection)`, where the edge mask comes from Sobel
gradients of blurred luminance. Lightness moves at 0.55 of that weight and
chroma at the full weight. Strength zero returns the input.

## Neutral tonal balance

Neutral tonal balance (`tonal_balance.py`, default off) works per batch item in
CIELAB:

1. Sample the image on a stride of at most 262,144 pixels.
2. Estimate a global cast from near-neutral samples (lightness 10 to 98,
   chroma at most 12, weighted toward lower chroma), clamped to 8 units per
   axis, scaled by the neutral strength, and ignored with fewer than 32
   candidates.
3. Map the configured black and white lightness percentiles (defaults `0.5`
   and `99.5`) to 0 and 100.
4. Subtract the cast and fade chroma within 5 lightness units of black and
   white.

## DLSS 5

DLSS 5 (`dlss5.py`, the ported graph in `dlss5nr/`) is a same-resolution
enhancement that runs before upscaling or as the final step. It processes one
image at a time, seeding image `i` with `seed + i` modulo `2^32`, preserves
dimensions and alpha, and returns the input unchanged at intensity zero.

## SeedVR2

SeedVR2 performs diffusion super-resolution after the optional tiled redraw,
color matching and direct model upscale.

### Configuration and component

The workflow injects its device, dtype and acceleration mode and defaults the
model directory to:

```text
model-root/SEEDVR2
```

The loaded DiT and VAE pair is one shared model component, keyed by the DiT
and VAE paths, variant, dtype, FP8 backend, acceleration mode and device. It
stays loaded across calls until memory pressure parks it in host memory; each
request applies its own CFG, step count and VAE tile settings to it. The DiT
loads through the shared quantized loader
(`quantization.parse_quantized_checkpoint`, `loaders.load_quantized_into`),
which declares the Marlin fallback and mixed storage described under
[FP8](#fp8).

### Input preparation

Each `BHWC` image is an independent one-frame job:

1. Convert to channel-first form.
2. Scale the short side to `resolution` (bicubic, antialiased), unless that
   would take the long side past `max-resolution`, which then sets the scale.
3. Clamp.
4. Center-crop to dimensions divisible by 16.
5. Normalize with mean and scale 0.5, mapping `[0, 1]` to `[-1, 1]`.

### Latent condition and inference

1. Draw from a generator seeded with SeedVR2's unsigned 32-bit seed, not from
   the process-wide generators.
2. Optionally offload the DiT before VAE encoding.
3. VAE-encode the condition image, using configured tiled VAE processing; a
   CUDA out-of-memory error halves the VAE tile batch and retries.
4. Draw diffusion noise and augmentation noise; each image starts from the
   configured seed.
5. Apply configured conditioning noise through the SeedVR2 forward schedule.
6. Build super-resolution conditioning.
7. Run the DiT on each image on its own, then decode with the tiled VAE.

Default profile values use one diffusion step, CFG 1, no conditioning noise,
and Lab color correction.

### Post-processing

1. Apply `none`, wavelet, AdaIN, or Lab color correction against the prepared
   input.
2. Clamp model output to `[-1, 1]`.
3. Map to `[0, 1]`.
4. Return float `BHWC`.

`SeedVR2Config.keep_dit_resident` (on by default) controls whether the SeedVR2
DiT stays on the device across VAE phases. Releasing the upscaler unloads its models and clears the cached
RoPE frequencies.

## Resize and blend

### Generic resize

`resize_bhwc()` can preserve aspect ratio when one requested dimension is zero.
Center-crop mode crops in channel-first space before interpolation. Lanczos is
a Lanczos-3 float32 tensor kernel that gives the same result on CPU and GPU;
other supported modes use PyTorch interpolation.

### Blend modes

The primary and secondary images are matched to the primary dimensions. The
supported per-pixel blend functions are:

- normal;
- multiply;
- screen;
- overlay;
- soft light;
- difference.

After computing mode result `B(A, R)`, the final factor `f` is:

```text
output = lerp(A, B(A, R), f)
```

where `A` is the primary SeedVR2 image and `R` is the restored reference.

### Final restored-reference blend

`upscale_and_blend()`:

1. Model-upscales the lower-resolution source image.
2. Lanczos-resizes it to the SeedVR2 result dimensions.
3. Optionally runs the configured 1x refiner.
4. Blends it into the SeedVR2 image.

This combines SeedVR2's generated high-frequency detail with controlled
structure and texture restored from the base or pre-SeedVR2 image.

## Output encoding and metadata

Each output tensor is converted to uint8 by multiplying by 255, clipping, and
converting to a PIL image.

The saver embeds:

- A1111-compatible parameters;
- the versioned `imago.generation` manifest.

PNG stores text chunks and uses lossless compression level 1. JPEG and WebP
store parameters in EXIF `UserComment` and JSON in EXIF `ImageDescription`.
JPEG and WebP honor configured quality.

The generation manifest (schema 20, `metadata.SCHEMA_VERSION`) records all pixel-affecting settings; only
that version is read back for Remix. `base.references` records the reference
mode, its task and label, and each image by its declared role (numbered when a
role takes several, such as `style-1`); backend-specific details such as Krea 2
grounding and boosts sit in the backend's own section. Reference and mask identifiers hash exact loaded
bytes rather than only paths. Each file adds stage name, batch index,
dimensions, and actual format.

Absolute model paths are reduced to basenames. Input references are recorded as
basename plus SHA-256, avoiding machine-local path disclosure while preserving
content identity.

## Determinism boundaries

Expected deterministic inputs include:

- resolved stage seeds;
- durable source identity or theme index;
- prompt and expansion system prompt;
- model and LoRA bytes;
- exact edit-reference and mask bytes;
- effective profile and overrides;
- software and backend versions.

The following can prevent bitwise equivalence even with identical metadata:

- GPU architecture;
- PyTorch, CUDA, cuDNN, compiler, or kernel versions;
- nondeterministic CUDA kernels;
- kernels a fresh `torch.compile` tuned differently (see `performance.md` 2.3);
- different quantization backend selection under `auto`;
- different checkpoint files sharing a filename.

The manifest is therefore sufficient to describe intent and identify inputs,
but not to guarantee platform-independent identical pixels.

## Implementation map

| Algorithm area | Primary implementation |
| --- | --- |
| Base resolution | `resolution.py`, `WorkflowConfig.resolve_size()` |
| Text and grounded conditioning | `models/text_encoder.py`, `backends/krea2/conditioning.py` |
| DiT patching, RoPE, and forward pass | `models/krea2_dit.py` |
| Conditioning enhancers | `enhancers.py` (seed variance), `models/krea2_dit.py` (prompt adherence) |
| Flow schedules, batch sampling and solvers | `sampling.py` |
| Krea 2 latent/VAE pipeline | `backends/krea2/pipeline.py`, `models/krea2_vae.py` |
| Krea 2 Identity Edit geometry and attention | `backends/krea2/edit.py` |
| Krea 2 style reference, visual relay and structure control | `backends/krea2/style_reference.py`, `backends/krea2/relay.py` |
| Depth estimation | `depth_estimation.py` |
| Checkpoint classification and reservations | `quantization/__init__.py` |
| FP8 and INT8 kernels | `quantization/{native_fp8,marlin,int8}.py` |
| Model loading and LoRA | `loaders.py`, `lora.py` |
| Generic resize and tiled accumulation | `image_ops.py`, `upscale.py`, `tiling.py` |
| Tiled redraw | `backends/refine_tiling.py`, `tiled_redraw.py` (settings) |
| SeedVR2 wrapper | `seedvr2/runner.py`, `seedvr2/infer.py` |
| Color and blend stages | `color_match.py`, `blend.py` |
| Cleanup, restoration and tonal balance | `final_cleanup.py`, `restoration.py`, `tonal_balance.py` |
| DLSS 5 | `dlss5.py`, `dlss5nr/` |
| Stage order and orchestration | `planning.py`, `stages.py`, `workflow.py` (`_FINISHERS`) |
| Finishing memory admission | `memory_admission.py`, `residency.py` |
| Metadata and encoding | `metadata.py`, `image_output.py` |
