# Performance engineering and inference tuning practices

This document captures the empirically verified inference optimizations,
hardware-specific tradeoffs, and rejected anti-patterns in Imago across
**NVIDIA H100 (SM90)** and **NVIDIA A100 (SM80)** GPUs. Every practice below is
backed by production benchmarks and numerical parity checks against our BF16
baselines.

---

## 1. Guiding principles

1. **Measure stage-level wall time before optimizing.** Use
   `GET /v1/performance` (`p50` / `p95` per stage and resolution) rather than
   guessing. On an H100 rendering `2048 × 2048 → 4096 × 4096`, steady-state wall
   time is dominated by DiT sampling (~53%) and SeedVR2 4K refinement (~40%);
   text encoding (`0.07 s`), VAE decode (`0.26 s`), and saving (`0.34 s`) are
   already minor.
2. **Never trade anatomy or style fidelity for synthetic speed.** Any speedup
   that skips solver steps, extrapolates hidden states across nonlinear
   solvers, or drops adapter updates must be verified visually on tight
   multi-person poses and with active LoRAs.
3. **Treat GPU architectures differently.** Hopper (H100, SM90) and Ampere
   (A100, SM80) have different optimal attention and GEMM kernels. A kernel
   that accelerates A100 can regress H100.
4. **Never rely on Python `register_forward_hook` inside `torch.compile`.**
   Execute adapters explicitly inside `nn.Module.forward()`.

---

## 2. Backend & compiler practices (`accel.py`)

### 2.1 Zero-cost global CUDA flags (`accel.tune_backends()`)
- Enable `torch.backends.cudnn.benchmark = True` so cuDNN selects the fastest
  convolution algorithm for repeated VAE, upscaler, and restoration shapes.
- Enable `torch.backends.cuda.matmul.allow_tf32 = True` and
  `torch.backends.cudnn.allow_tf32 = True` to accelerate FP32 projections and
  embeddings on Ampere/Hopper without changing BF16/FP16 paths.
- Move 2D convolutional modules (FLUX.2 VAE, Z-Image VAE, upscalers,
  restoration models) to `memory_format=torch.channels_last` (`NHWC`).

### 2.2 Per-block `torch.compile` (`accel.compile_repeated_blocks`)
- **Compile each repeated transformer block rather than the full model**, using
  `dynamic=True`. All layers share one Inductor graph, cutting cold-compile
  time from minutes to ~3–10 s while keeping one graph across aspect ratios and
  tile sizes.
- **Keep persistent Inductor disk caches** (`/tmp/torchinductor_$USER` or
  `TORCHINDUCTOR_CACHE_DIR`) across service restarts.
- **Compile cached-step paths too:** For models with a separate KV-cached step
  method (such as `QwenImage21TransformerBlock._forward_cached_impl`), compile
  the cached path explicitly as well as `forward()`. On H100, compiling
  Qwen-Image-2.1 blocks improves steady-state 15-step `1024 × 1024` sampling
  from `5.67 s` (`2.65 it/s`) to **`4.81 s` (`3.14 it/s`, 1.18× speedup)** with
  `<1%` relative latent delta.
- **Avoid Python forward hooks inside compiled blocks:** TorchDynamo can
  silently drop `nn.Module.register_forward_hook` when adjacent blocks differ
  in hook presence (e.g., partial-layer MOSS LoRAs that skip block 22). Wrap
  adapted `nn.Linear` layers in an explicit hook-free module (`_AdaptedLinear`)
  or execute `self.adapters` inside `ConvRotInt8Linear` / `NativeFP8Linear`.

---

## 3. Quantization & projection fusion (`int8.py`, `native_fp8.py`, `dit.py`)

### 3.1 Quantize first, fuse second
- In `optimize_for_inference(int8_turbo=True)` (Krea 2 `SingleStreamDiT` and
  `MOSSImageTransformer`), **always run `quantize_blocks_to_int8_convrot`
  before `fuse_projections()`**.
- Fusing first converts `q, k, v` or `gate, up` into a larger `nn.Linear` and
  previously missed re-fusing attention QKV after dynamic INT8 conversion.
  Quantizing first guarantees both `attn._fused_qkvg` / `_qkv_fused` and
  `mlp._fused_gate_up` execute as fused W8A8 `ConvRotInt8Linear` GEMMs, and
  unlocks the fused `input_act="swiglu"` epilogue on `mlp.down` when no
  adapters are attached.

### 3.2 Native W8A8 INT8: ConvRot vs. plain Tensorwise (`int8.py`)
- **ConvRot INT8** (`convrot=True`, `group_size=256`, rowwise scale) applies a
  regular Hadamard rotation to suppress activation outliers, halving VRAM and
  disk size (Krea 2: `26.3 GB → 13.8 GB`; MOSS: `10.2 GB → 5.4 GB`) while
  improving H100 steady-state 24-step `1024 × 1280` latency from `9.9 s` to
  `8.5 s` (1.16×).
- **Plain Tensorwise INT8** (`format: "int8_tensorwise"`, `convrot=False`,
  `group_size=0`, scalar or rowwise scale) is supported natively in
  `ConvRotInt8Linear` by expanding scalar scales to row vectors and passing
  `convrot=False` to `int8_linear`, reaching **`7.62 s`** steady-state on H100
  (1.30× faster than BF16).
- **Guard `group_size=0`:** Never compute `in_features % group_size` or enable
  the ConvRot-only `input_act="swiglu"` fused down-projection when
  `not layer.convrot` or `layer.group_size == 0`.
- **Merge multiple static LoRA adapters on quantized layers:** When 2+ static
  `LowRankAdapter` instances attach to one `ConvRotInt8Linear`, concatenate
  their `down` and scaled `up` factors (`_refresh_adapters`) into one pair of
  batched GEMMs.

### 3.3 Hardware-specific attention dispatch (`device_supports_int8_attention`)
- **A100 / Ampere & Ada (SM80–SM89):** Enable `int8_attention` for ~1.5–2×
  attention speedup under INT8 Turbo and pre-quantized checkpoints.
- **H100 / Hopper (SM90+):** **Disable `int8_attention`** (`capability >= (9, 0)`).
  Native cuDNN WGMMA BF16 Flash SDPA is both faster and numerically lossless on
  Hopper.

### 3.4 Native FP8 bias rule (`native_fp8.py`)
- Always add `bias` **after** `torch._scaled_mm` in `NativeFP8Linear`. Hopper
  rejects fused bias epilogues for several rowwise FP8 shapes (including MOSS
  text FFN projections).

---

## 4. Conditioning, caching & memory residency

### 4.1 Prompt embedding LRU caches
- Cache text-encoder outputs with a bounded LRU cache (`max_entries=16`) across
  all families (`Krea2Pipeline`, `MossRuntime`, `QwenImageRuntime` text-only,
  `ZImageRuntime`).
- On MOSS-Image with the INT8 Qwen3.5-9B text encoder, caching eliminates
  repeated encoding of the built-in anatomy negative prompt (`92.6 ms → 0.015 ms`,
  6,000× faster on cache hit).
- **Carry caches across DiT/LoRA swaps:** Preserve `_prompt_cache` whenever the
  text encoder component itself is reused (`MossBackend.runtime()` and
  `Krea2Pipeline.inherit_conditioning()`), and clear it whenever
  `release_component("text_encoder")` runs.

### 4.2 Precomputed RoPE & Prefix KV Caching
- **MOSS-Image (`prepare_conditioning`):** Precompute RoPE embeddings and run
  `text_embedder` once per denoise pass rather than repeating on every step.
- **Qwen-Image-2.1 (`PrefixKVCache`):** Compute and cache text + reference-image
  K/V tensors on step 0, then attend only over `[cached_prefix, target_tokens]`
  for steps `1..N-1`.

### 4.3 INT8 text encoder for MOSS-Image
- Prefer the single-file ConvRot INT8 Qwen3.5-9B text encoder (`~8.35 GiB` VRAM
  vs. ~18 GiB BF16) on CUDA, dropping unused `visual.*` weights during load so
  the full MOSS DiT + text encoder + FLUX.2 VAE + SeedVR2 stack stays resident
  on 80–96 GB GPUs without thrashing.

### 4.4 GPU residency & OOM handling (`residency.py`)
- Keep all active models resident in VRAM normally; evict completed enhancement
  caches only on an OOM retry rather than reloading checkpoints between jobs.
- Validate per-component `(path, size, mtime_ns, dev, ino)` asset identities on
  cached runtimes so in-place checkpoint or LoRA updates never serve stale
  weights.

---

## 5. Model-specific sampling & pipeline practices

### 5.1 MOSS-Image universal vs. fast workflow (`moss_profiles.py`)
- **Universal baseline (quality):** `25 steps`, `er_sde`, `beta`, `CFG 3.0`,
  `2.0 MP` (`1184 × 1760` or `1440 × 1440`), no layer skipping, default-on
  anatomy negative prompt (~11–13 s base on H100, ~21.5 s total 4K with
  `SeedVR2 + Blend`).
- **Fast 12-step DMD (`moss_workflow="fast"`):** Auto-attaches the internal
  8-step DMD LoRA at `0.50` strength (`12 steps`, `er_sde`, `simple`, `CFG 3.0`,
  skip layer 22 in `0..0.5`), cutting base sampling roughly in half (~4.5 s)
  while preserving user LoRA compatibility and prompt responsiveness.
- **Whole-frame 2K self-refine (`MossRuntime.refine_image`):** Run seamless
  whole-frame img2img up to `4.72 MP` (~2176 × 2176, ~7.2 s, zero tile seams)
  and switch to cosine-feathered overlapping tiles only above that threshold.

### 5.2 4K upscaling path
- For 2.0 MP base outputs, **direct `SeedVR2 + Blend`** (`21.6 s`, `ΔE = 0.78`)
  outperforms cross-model tiled redraw + SeedVR2 in both speed and color/detail
  fidelity.

---

## 6. Empirically rejected anti-patterns (do not re-introduce)

| Idea tested | Measured outcome on H100 | Why it was rejected |
| --- | --- | --- |
| **MOSS Spectrum / solver-space step skipping** | Fast on paper, severe limb melting on tight poses | ER-SDE is a 3rd-order stochastic solver; linear/Chebyshev hidden-state extrapolation overshoots finite differences and corrupts anatomy. |
| **MOSS Batched CFG (`batch=2` + `attn_mask`)** | `425 ms → 635 ms` (**0.67× slower**) + `12.6%` numerical drift | Passing a boolean `attn_mask` to pad unequal positive/negative text lengths forces SDPA off the fast unmasked FlashAttention kernel. Two unmasked `batch=1` calls are strictly faster and exact. |
| **Two-pass MOSS 4 MP base sampling** | Softer detail, slower than 2 MP + SeedVR2 | Coarse-to-fine latent upscaling blurs fine skin pores and fabrics compared to 2.0 MP native + `SeedVR2 + Blend`. |
| **8-step MOSS DMD at `strength=1.0`** | Fast (~3 s) but blurry and flat | Full distillation strength discards fine textures; semi-distilled `12 steps @ 0.50` retains sharp realism. |
| **SM80 `int8_attention` on H100 (SM90)** | Slower than native BF16 SDPA | Tuned specifically for Ampere/Ada; Hopper cuDNN WGMMA BF16 SDPA wins in both latency and precision. |
| **MOSS `register_forward_hook` LoRAs under `torch.compile`** | Partial-layer LoRA delta dropped from `4.51%` to `0.53%` | TorchDynamo drops Python forward hooks when layers differ in hook presence (e.g., LoRAs skipping layer 22). Always use `_AdaptedLinear` / native `self.adapters`. |

---

## 7. Benchmark reference (NVIDIA H100 NVL 96 GB)

| Workload | Resolution / Steps | Steady-state latency | Notes |
| --- | --- | --- | --- |
| Krea 2 BF16 (Moody V7.0) | `1024 × 1280`, 24 steps | `~9.9 s` | Compiled blocks + QKV/SwiGLU fusion |
| Krea 2 INT8 ConvRot (Moody V8) | `1024 × 1280`, 24 steps | `~8.5 s` | 14.1 GB VRAM, fused W8A8 |
| Krea 2 INT8 Tensorwise (V8 Premium) | `1024 × 1280`, 24 steps | `~7.6 s` | Native W8A8 (`convrot=False`) |
| Krea 2 4K production (`SeedVR2 + Blend`) | `2048² → 4096²`, 8 steps | `~20.0 s` | `10.5 s` sample + `7.9 s` SeedVR2 + `0.9 s` blend |
| MOSS-Image FP8/INT8 universal | `1184 × 1760` (2 MP), 25 steps | `~11–13 s` | Compiled blocks + INT8 Qwen3.5-9B + prompt cache |
| MOSS-Image Fast 12-step DMD | `1184 × 1760` (2 MP), 12 steps | `~4.5 s` | Internal DMD LoRA @ `0.50` + user LoRAs |
| Qwen-Image-2.1 BF16 | `1024 × 1024`, 15 steps | `~4.8 s` | Compiled blocks + `PrefixKVCache` (1.18× vs eager) |

---

## 8. High-value next optimization opportunities

1. **Compile SeedVR2 DiT blocks:** SeedVR2 accounts for ~40% of 4K production
   time (`7.9 s` p50); compiling its repeated blocks and trimming redundant
   `torch.cuda.empty_cache()` calls in `workflow.py` is the largest remaining
   end-to-end win (`~1.2–2.0 s/image`).
2. **Hopper FlashAttention-3 / SageAttention:** Worth evaluating specifically
   for SM90 long-sequence DiT blocks (`2048 × 2048` / `2.0 MP`).
3. **Asynchronous image encoding & disk save:** Overlap JPEG/PNG/EXIF encoding
   (`~0.34 s`) with the next queued job's prompt encoding.
4. **Native pre-quantized FP8/INT8 loading for Qwen-Image-2.1:** Eliminates
   load-time dynamic quantization overhead and halves DiT VRAM.
