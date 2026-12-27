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
- Keep `torch.backends.cudnn.benchmark = False` and one Inductor compile
  thread: the same seed must render the same image after a restart (see the
  rejected parallel compile and benchmark search below).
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
- **Every compiled module gets one dynamic graph from the first call, with
  duck sizing off** (`accel.compile_module`). The FLUX.2 VAE decoder compiled
  with default specialization ran different kernels for the same latent
  after other sizes had been decoded (a first square input built a
  square-only graph that later calls bypassed; max `0.002`); the dynamic
  graph is history-independent and decodes as fast (`0.62 s` vs `0.64 s` at
  2048 px).
- **Every compiled call starts its trace without the float specializations
  of earlier compiles** (`accel.compile_module`). Dynamo keeps the symbolic
  floats it had to specialize (`zf5`, `zf88`, ...) in one process-wide set
  that a successful compile never clears, so a later trace numbering its
  floats the same way bakes them in as constants. After a MOSS render had
  compiled the shared FLUX.2 decoder, the Ideogram 4.6 block compiled with
  three RMSNorm `eps` values as constants instead of inputs: a different
  fusion, and the same seed sampled a different latent (max `6.2`, mean
  `0.17`; mean `|d|` up to `15.8/255` after later stages). Clearing the set
  before each compiled call made Ideogram after MOSS bit-identical to
  Ideogram alone. Inductor `deterministic = True` did not help here (the
  graphs themselves differed), and is not used.
- **Token generation runs on the flash attention kernel, not cuDNN**
  (`models/text_encoder._reproducible_generation`). With cuDNN, a
  single-token decode step now and then returned a different result for
  bit-identical query, key, value and layout (max `6e-5`, about every
  second run); seeded sampling turned that into a different Magic Prompt
  expansion and a different image for the same seed (two fresh processes:
  mean `|d|` `56/255`). With flash attention, 12 of 12 repeated
  generations and two fresh render processes matched exactly. Prompt
  encoding and the DiT keep cuDNN attention, which repeated exactly in every
  check. Decoding now replays a captured step whose masked attention over
  static buffers runs the memory-efficient kernel (flash takes no mask); it
  repeats exactly as well (below).
- **Keep persistent Inductor disk caches** (`/tmp/torchinductor_$USER` or
  `TORCHINDUCTOR_CACHE_DIR`) across service restarts.
- **Compile cached-step paths too:** For models with a separate KV-cached step
  method (such as `QwenImage21TransformerBlock._forward_cached_impl`), compile
  the cached path explicitly as well as `forward()`
  (`accel.compile_repeated_method`). On H100, compiling
  Qwen-Image-2.1 blocks improves steady-state 15-step `1024 × 1024` sampling
  from `5.67 s` (`2.65 it/s`) to **`4.81 s` (`3.14 it/s`, 1.18× speedup)** with
  `<1%` relative latent delta.
- **Compile VAE decoders.** The FLUX.2 VAE that MOSS and Ideogram share is
  loaded once by `models/flux2_vae.load_flux2_vae` (channels-last, compiled
  decoder) under one loader identity, so both use one resident copy. On H100 at
  `1024²` Ideogram's decode drops `0.187 → 0.095 s`. The Qwen-Image-2.1 VAE
  decoder compiles too: `127 → 76 ms` at `1024²` and `520 → 373 ms` at `2048²`
  (`57 dB` vs eager, `63–64 dB` end to end), with peak memory `54.3 → 48.6 GiB`
  at `2048²`. Channels-last is slower for that VAE (see section 6). The Z-Image
  `AutoencoderKL` decoder compiles as well (channels-last + `compile_module`),
  cutting `2048 × 1152` decode on A100 from `675 → 268 ms` (**2.52×**).
  A compiled decoder is not bit-reproducible across fresh compiles; see 2.3.
- **Avoid Python forward hooks inside compiled blocks:** TorchDynamo can
  silently drop `nn.Module.register_forward_hook` when adjacent blocks differ
  in hook presence (e.g., partial-layer MOSS LoRAs that skip block 22). Wrap
  adapted `nn.Linear` layers in an explicit hook-free module (`quantization.AdaptedLinear`)
  or execute `self.adapters` inside `ConvRotInt8Linear` / `NativeFP8Linear`.


### 2.3 Compiled-kernel reproducibility (decided: keep compiled, 2026-12-24)

The same latent can decode to slightly different pixels after a fresh compile.
This is a property of Inductor, not of any model's code.

- **Cause: runtime autotuning.** On its first run Inductor's
  `CachingAutotuner` benchmarks several tilings (block sizes, reduction
  splits) for many kernels and keeps the fastest. Which one wins depends on
  timing noise, so two processes can choose differently: comparing two
  processes, 14 of the 48 VAE decoder kernels had chosen another tiling.
  Another tiling sums in another order, and BF16/FP32 addition is not
  associative, so the last bits differ.
- **Size.** About `0.35%` of 8-bit pixels differ by `±1` after a plain decode.
  A tiled redraw re-encodes and denoises that decode, which amplifies it: after
  a graph change Ideogram 4.6 and MOSS redraws shifted by up to `12/255` and
  `38/255` once.
- **When it happens.** Only on a new compile and tuning: a change that alters
  the traced graph (e.g. `x.pow(2)` becoming `x.square()`), new input shapes,
  an emptied compile cache, or another machine (each node tunes on its own).
  Kernels land in the FX graph cache, so later processes reuse them. A
  service restart then renders bit-identically, as MOSS did on 2026-12-24.
- **Inductor `deterministic = True` does not stick.** Dynamo's
  `convert_frame` restores `torch.use_deterministic_algorithms` around each
  frame, and that setter rewrites `torch._inductor.config.deterministic`, so
  the flag is reset before the kernels are tuned.
- **Measured options:**

  | Option | Pixels that differ | Cost |
  |---|---|---|
  | Compiled, default tuning (kept) | `~0.35%`, `±1` | none |
  | Pinned tuning (`triton.autotune_pointwise = False`, `test_configs.force_filter_reduction_configs = True`) | `~0.025%` | render speed unmeasured |
  | Eager decoder | none | decode `0.257 s` instead of `0.128 s` at `1152²` |

  A residual per-process difference remains with pinned tuning. It was not
  traced to cuDNN or memory addresses, and it is stable within a process.
- **Decision.** Keep the decoders compiled with default tuning. `±1` in 8-bit
  output is invisible, and a node with a warm cache reproduces its own
  renders. Whole renders amplify it (2.5).
- **When comparing renders across a code change,** expect a one-time shift if
  the change alters a compiled graph. Before blaming the change, render twice
  with the new code (a restart in between): identical results mean the code
  is deterministic and the shift came from retuning. Also check the changed
  layer on its own, eager and compiled, against the old version.

### 2.4 Compiled-graph selection follows process history (fixed, 2026-12-25)

A Krea 2 draft with a fixed seed rendered one image as a process's first
render and another from its second render on, and the image it settled on
depended on what the process had compiled before (another checkpoint or LoRA
stack). Eager renders were identical; Inductor's tuning was not the cause.

- **Cause: shared Dynamo caches.** Dynamo keeps one cache per code object
  and tries its newest graph first. Every block of every DiT shared the
  block class's ``forward``, so blocks of different layouts (LoRA-merged or
  not) and of different models compiled into one cache, and the graph a
  block ran changed as later blocks and models compiled theirs. One more
  graph compiles during the first denoiser call from its inputs.
- **Fix.** `accel.compile_repeated_blocks` gives each call, and each block
  layout in it, its own copy of ``forward`` (`accel.compile_repeated_method`
  does the same for a second entry point such as Qwen-Image's cached step),
  and `sampling.sample` runs a
  denoiser call again when it compiled a graph, so the settled graphs give
  its result. The first render after a start, later renders and renders
  after a restart are now identical (`1024²` draft: four of four).
- **Rejected:** one copy per block (also identical, but the first render
  compiled for `103 s` instead of `13.6 s`); Inductor deterministic mode (no
  effect, see 2.3).
- **Cost:** one extra denoiser call per call that compiled, about `0.3 s` on
  a process's first render. A re-run starts from the step state its call
  started with (`sampling.step_state`), so Qwen-Image's prefix KV cache no
  longer steers it onto the cached path; its first render after a start
  matches later ones (fixed 2026-12-25).

### 2.5 A fresh compile renders a fixed seed differently (open, 2026-12-25)

2.3's per-process tuning, measured on whole renders: a fresh compile (another
node, an emptied cache) renders a fixed seed differently, and a redraw
amplifies a decode's `±1`: Krea 2 up to `242/255`, MOSS `50`, Ideogram 4.6
`8` (`2048²` base plus redraw). Eager mode is bit-identical throughout. A
node with a warm cache reproduces its own renders, and the installer no longer
wipes the cache after an unclean stop (only when the GPU architecture
changes), so the difference shows across nodes and after a recompile.

- **Two causes.**
  1. **Timed tuning (2.3).** Fixed by pinned tuning
     (`triton.autotune_pointwise = False`,
     `test_configs.force_filter_reduction_configs = True`) plus
     `torch.use_deterministic_algorithms(True, warn_only=True)` around
     compiled calls only (it makes Inductor's deterministic mode stick and
     needs `CUBLAS_WORKSPACE_CONFIG=:4096:8`; process-wide it slowed eager
     code, SeedVR2 `+7%`). Pinned tuning alone left four reduction kernels
     (RMS norm, attention prologue) timing `R0_BLOCK` 1024 against 512, and
     Ideogram varied in one fresh process of three. With both, the same
     job renders bit-identically in fresh processes (Krea: 56 of 56 traced
     blocks; Ideogram: three of three).
  2. **Dynamic graphs tune for their first input's sizes.** A `1024²` render
     compiled before the `2048²` target still changed the target (first DiT
     block: identical inputs, different output).
- **Options measured for cause 2, none adopted.**
  - *Static per-shape graphs* (`dynamic=False`): order-independent, but the
    DiT sequence includes the prompt's text tokens, so every new prompt
    length recompiles (`17709` vs `16556` tokens at one size) until Dynamo's
    recompile limit sends it to eager.
  - *A fixed size hint* (`mark_dynamic(..., hint_override=N)` /
    `_dynamo_hint_overrides`) on every input dimension: fixed dimensions
    (e.g. the `36864`-wide modulation vector) then fail to trace and fall
    back to eager. It would need each model to declare which input
    dimensions vary (tokens, latent height and width).
- **Cost of fixing cause 1 alone** (dynamic graphs, H100, warm): base
  sampling `11.71 s` (`11.72 s` before), SeedVR2 `4.96 s` (`4.98 s`), Krea 2
  tiled redraw `16.7 s` (`15.5 s`, `+7.8%`). Not adopted on its own: it
  helps only after a recompile on the same node, while nodes still differ by
  cause 2.

---

## 3. Quantization & projection fusion (`quantization/int8.py`, `quantization/native_fp8.py`, the DiTs in `models/`)

### 3.1 Quantize first, fuse second
- In `optimize_for_inference(int8_turbo=True)` (Krea 2 `SingleStreamDiT`,
  `MOSSImageTransformer`, Ideogram 4.6, Z-Image, and Qwen-Image-2.1), **always
  run `quantize_blocks_to_int8_convrot` before `fuse_projections()`** (or fuse
  and refresh `takes_swiglu_input` unconditionally afterward so pre-quantized
  INT8 checkpoints also activate fused SwiGLU). Every model fuses through
  `int8.fuse_parallel_linears`, which joins ConvRot INT8 or compute-dtype
  projections that share an input. Ideogram's gate (`w1`) and up (`w3`)
  projections run as one GEMM with the SwiGLU INT8 epilogue on `w2` (`1024²`,
  12 steps on H100: sampling `2.31 → 2.29 s`, peak `35.8 → 34.3 GiB`); Z-Image
  fuses `FeedForward(w1, w3)` into `_FusedZFeedForward` with `swiglu_down` on
  `w2` (bit-identical in eager BF16; `5.02 → 4.91 s` for 9 steps at
  `2048 × 1152` on A100 turbo).
- Fusing first converts `q, k, v` or `gate, up` into a larger `nn.Linear` and
  previously missed re-fusing attention QKV after dynamic INT8 conversion.
  Quantizing first guarantees both `attn._fused_qkvg` / `_qkv_fused` and
  `mlp._fused_gate_up` execute as fused W8A8 `ConvRotInt8Linear` GEMMs, and
  unlocks the fused `input_act="swiglu"` epilogue on `mlp.down` when no
  adapters are attached.

### 3.2 Native W8A8 INT8: ConvRot vs. plain Tensorwise (`quantization/int8.py`)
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
- **Keep INT8 `auto` backend selection consistent across loaders:**
  `Qwen3VLTextEncoder` resolves `resolve_int8_backend(...)` before
  `try_reserve_conversion(...)` (matching `loaders.load_quantized_into`, which
  every DiT loads through), so 80 GB GPUs
  run native INT8 kernels instead of dequantizing INT8 text checkpoints to BF16.
- **Hardware-adaptive service runtime & cache management (`install-imago-service.sh`, `accel.py`):**
  The systemd unit configures `PYTORCH_ALLOC_CONF=expandable_segments:True`,
  `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, and `CUDA_CACHE_MAXSIZE=2147483648` across
  all GPUs. `service_preflight` records `nvidia-smi --query-gpu=compute_cap` in
  `${CACHE_DIR}/gpu-arch` and automatically clears stale Inductor/Triton/CUDA
  caches if a disk moves between architectures (e.g., H100 ↔ A100), then logs
  the detected hardware profile via `python -m imago.accel`.

### 3.3 Hardware-specific attention dispatch (`device_supports_int8_attention`)
- **A100 / Ampere & Ada (SM80–SM89):** Enable `int8_attention` for long
  sequences under INT8 Turbo and pre-quantized checkpoints (`1.18×–1.33×` over
  FlashAttention at `L = 9216`).
- **Minimum sequence-length threshold (`INT8_ATTENTION_MIN_SEQ_LEN = 3072`):**
  On A100 (`sm_80`), `comfy_kitchen.int8_attention` is slower than PyTorch
  FlashAttention on short sequences (`0.42×` at `L = 128–256`, `0.62×` at
  `L = 1024`, `0.87×` at `L = 2048`), crossing over at `L = 3072` (`1.04×`).
  `int8.scaled_dot_product_attention` therefore requires both query and key
  lengths `>= 3072` (plus CUDA, BF16/FP16, head dim 64 or 128, no mask,
  non-causal). Short attention passes — Z-Image `context_refiner` (`L ≈ 64–256`),
  small draft sizes, and SeedVR2 Swin windows (`L <= 463`) — stay on faster,
  lossless FlashAttention. SeedVR2 does not enable INT8 attention at all,
  cutting A100 4K turbo DiT latency `2.12 → 1.97 s` (**−7.2%**) with better
  numerical fidelity.
- **H100 / Hopper (SM90+):** **Disable `int8_attention`** (`capability >= (9, 0)`).
  Native cuDNN WGMMA BF16 Flash SDPA is both faster and numerically lossless on
  Hopper.
- Every DiT (and SeedVR2 `_sdpa`) dispatches through
  `int8.scaled_dot_product_attention`. At head dim 256 (Ideogram 4.6) the
  kernel runs but gains nothing on an A100 (`1×18×4096×256` BF16: `4.38 ms`
  INT8 vs `4.36 ms` SDPA, same `1.6%` relative error as at 128), so it falls
  back to lossless SDPA.

### 3.4 Native FP8 bias rule (`quantization/native_fp8.py`)
- Always add `bias` **after** `torch._scaled_mm` in `NativeFP8Linear`. Hopper
  rejects fused bias epilogues for several rowwise FP8 shapes (including MOSS
  text FFN projections).

---

## 4. Conditioning, caching & memory residency

### 4.1 Prompt embedding LRU caches
- Cache text-encoder outputs in a bounded LRU role cache in every family
  (`ComponentRuntime.prompt_cache`: 16 entries and 256 MiB); `Krea2Pipeline`'s
  grounded-prompt and prepared-context caches keep 8 entries and 256 MiB.
- On MOSS-Image with the INT8 Qwen3.5-9B text encoder, caching eliminates
  repeated encoding of the built-in anatomy negative prompt (`92.6 ms → 0.015 ms`,
  6,000× faster on cache hit).
- **Carry caches across DiT/LoRA swaps:** a role cache names the components it
  derives from. `RuntimeCache.get` passes it to the next runtime through
  `ComponentRuntime.inherit` when that runtime shares all of those components,
  and the component cache empties it whenever one of them leaves the GPU.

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

### 4.4 DiT load overlaps render preparation (`ComponentBackend.prepare_render`)
- `prepare_render` loads the runtime's DiT on a worker while the backend's
  `prepare_session` runs: reference encoding, Magic Prompt expansion and prompt
  encoding, for every conditioning protocol. Loading is file reads and
  host-to-device copies that release the GIL, and every component loads under
  its own lock.
- Only loaders that build under a thread-local `torch.device("meta")`
  (`loaders.build_quantized_dit`, Krea's loader) may do this; MOSS builds
  through diffusers `from_pretrained`, whose Accelerate hooks patch module
  construction process-wide, so it sets `loads_dit_while_preparing = False`.
- Cold renders at `768²` (H100): Z-Image `12.4 → 9.8 s` (the DiT loads behind
  its 8 s text-encoder load); Qwen-Image `36.6 → 36.5 s` and Ideogram
  `17.6 → 17.7 s` (their encoders were already resident or load in about 1 s,
  so there is little to overlap).

### 4.5 Token generation replays one captured decode step (`Qwen3VLTextEncoder._decode`)
- Magic Prompt expansion, theme expansion and image descriptions decode on
  the Qwen3-VL encoder token by token. Eagerly, every token launched every
  kernel of every layer (plus the Magic Prompt LoRA hooks): `52 ms/token`
  on the 8B BF16 encoder, `77 ms` on FP8, against a memory-bound floor near
  `5 ms`.
- The prompt still prefills eagerly; its cache is copied into fixed
  buffers sized for `max_new_tokens`, and one decode step (token, cache
  slot and rotary position in device tensors, a mask of the visible slots)
  is captured as a CUDA graph and replayed per token: `9.6 ms/token` BF16,
  `14.0 ms` FP8; capture costs `30–70 ms` per generation. Sampling stays on
  the host.
- A whole Magic Prompt (brief and caption, H100): `33.0 → 12.6 s`. Three
  repeats matched exactly, as did a run whose capture overlapped heavy
  host-to-device copies on another thread (capture is thread-local, so a DiT
  loading meanwhile does not break it).
- Where a Magic Prompt's time goes now (H100, 8B BF16 encoder): replay
  `9.1 ms/token` without the LoRA, `11.7 ms` with its 252 hooks, plus
  `0.6 ms` choosing each token on the host; per expansion, attaching the
  LoRA costs `165 ms` and detaching `27 ms`. Keeping the 840 MB adapter
  resident would save about 1.5% and is not done; merging it into the
  weights cannot be undone exactly in BF16.
- **Nothing may free cached memory or synchronize the device during a
  capture** (`cuda_capture`). Allocations and copies on other threads are
  safe, but `empty_cache` on another thread made the next capture an illegal
  memory access that poisons the context, and `synchronize` there failed
  (199 of 200 captures in a stress test). Residency eviction does both while
  a DiT prefetch runs beside a Magic Prompt, so every such call in the
  process goes through `cuda_capture.empty_cache`/`synchronize`, which wait
  for a capture in progress (a test rejects direct calls); the same stress
  test then passed 200 of 200. Greedy tokens match the eager loop
  for about 80 tokens, then rounding differences pick other words: an
  expansion changes once for a given seed, then stays fixed.

### 4.6 GPU residency & OOM handling (`residency.py`)
- Keep all active models resident in VRAM normally rather than reloading
  checkpoints between jobs. Before each finishing stage, `memory_admission`
  evicts resident components, least recently used first, only as far as the
  stage's estimate requires; an OOM retry then releases the diffusion runtimes
  (DLSS: the completed enhancement models).
- Validate per-component `(path, size, mtime_ns, dev, ino)` asset identities on
  cached runtimes so in-place checkpoint or LoRA updates never serve stale
  weights.
- **Park evicted components in pinned host memory (`HOST_TIER`).** A component
  evicted from the GPU keeps its prepared state (merged LoRAs, INT8/fused
  weights, compiled blocks) in page-locked RAM, and the next job that needs it
  gets a host-to-device copy at about 50 GB/s instead of a reload and re-prepare.
  - The budget is `min(96 GiB, 35% of RAM)`. The least recently parked entries go first.
  - Entries are keyed by the runtime's full model identity, so changed assets
    or adapters never restore stale weights.
  - Arenas are ordinary allocations pinned with `cudaHostRegister`, about 0.1 s/GiB
    against 0.5 s/GiB for PyTorch's pinned allocator, and they are reused.
  - Measured on an H100 NVL, alternating Krea 2, MOSS, Krea 2 Explore, Qwen-Image-2.1
    and Z-Image at 1024² with every repeat render bit-identical:
    - per-switch wall time: Krea 2 `4.93 → 3.34 s`, Explore `5.21 → 3.48 s`,
      Z-Image `4.29 → 2.67 s`, Qwen `6.77 → 6.28 s`;
    - steady-state cycle `58.1 → 50.4 s`.
    - Parking 24 GiB takes 0.45 s and restoring it 0.45 s.
  - The move must keep strides (compiled graphs), the inference-tensor status
    (Krea adapter gates are written in place under `no_grad`), and shared
    buffers. `module.to()` splits a buffer registered in several modules; the
    tier does not. It must also return buffers that a module's own `_apply`
    rebuilds on the CPU (MOSS `RoPE.bands`).

---

## 5. Model-specific sampling & pipeline practices

### 5.1 MOSS-Image universal vs. fast workflow (`STANDARD`, `FAST` and `PROTOCOLS` in `backends/moss_image_contract.py`)
- **Universal baseline (quality, default):** `25 steps`, `er_sde`, `beta`,
  `CFG 2.8`, `2.0 MP` (`1440 × 1440` or `1920 × 1088`), no layer skipping, no
  bundled LoRA, cinema anatomy negative prompt (`~17.8 s` total 4K on H100 with
  `SeedVR2 + Blend`).
- **Fast 12-step DMD (`workflow="fast"`):** Auto-attaches the internal
  8-step DMD LoRA at `0.50` strength (`12 steps`, `er_sde`, `simple`, `CFG 3.0`,
  skip layer 22 in `0..0.5`), cutting base sampling roughly in half (`~11.1 s`
  total 4K on H100) while preserving user LoRA compatibility and prompt
  responsiveness.
- **Whole-frame 2K self-refine (MOSS's `refine_tiling`):** Run seamless
  whole-frame img2img up to `4.72 MP` (~2176 × 2176, ~7.2 s, zero tile seams)
  and switch to cosine-feathered overlapping tiles only above that threshold.

### 5.2 4K upscaling path (`SeedVR2 + Blend`, issue #261)
- Across all four cinema model families on H100 NVL (`16:9 → 4096 × 2304`),
  **moderate native base (`1.5–2.25 MP` / `2K`) + `SeedVR2 + Blend`** (`+2.9 s`
  SeedVR2 + `+0.45–0.80 s` Blend) dominates both oversized native bases and
  direct single-pass 4K in both speed and 1:1 4K photographic texture:
  - **Z-Image Turbo**: `12 steps` `er_sde/beta` @ `1280` (`1.5 MP`) → **`7.2 s`**
    (faster & cleaner than stock 9-step `native-4k` `8.25 s`); @ `1536`
    (`2.25 MP`) → **`9.5 s`**.
  - **MOSS-Image SFT**: `12-step Fast DMD` @ `2 MP` → **`11.1 s`**; `25 steps`
    Fine Cinema @ `2 MP` → **`17.8 s`** (1.9× faster than old 30-step 3 MP
    `33.6 s` with matching 1:1 4K detail); `25 steps` @ `3 MP` → **`28.9 s`**
    (matches 30–36 steps after SeedVR2+Blend).
  - **Qwen-Image 2.1**: `25 steps` Fine Cinema @ `1.5 MP` → **`16.3 s`**
    (3.0× faster than `4 MP + 4K` `49.3 s` and 1.8× faster than stock 4 MP
    `29.7 s`); @ `2.0 MP` → **`22.6 s`**.
  - **Ideogram 4.6 dev**: `16 steps` Fine Cinema @ `2K` (`2048 × 1152`) →
    **`20.4 s`** (`12 steps` → **`16.4 s`**) — **5.2×–6.5× faster AND cleaner**
    than single-pass Native 4K Direct (`106.9 s` warm).
- For 2.0 MP base outputs, **direct `SeedVR2 + Blend`** (`ΔE = 0.78`)
  outperforms cross-model tiled redraw + SeedVR2 in both speed and color/detail
  fidelity.

### 5.3 SeedVR2 VAE tile batching adapts to free VRAM (`seedvr2/infer.py`)
- At `2048² → 4096²` on H100 the SeedVR2 stage is `7.9 s`: VAE encode `1.73 s`,
  DiT `2.49 s`, VAE decode `3.53 s`. The VAE, not the DiT, dominates.
- Batching 4 tiles per VAE call instead of 2 cuts the stage to `7.56 s`
  (`−4.3%`) with output parity at the run-to-run noise floor (`59.8 dB`), but
  raises peak memory from `30.7` to `41.8 GiB` (~`5.6 GiB` per 1088² tile).
- **Hopper only:** in production the 4-tile batch made A100 80GB SeedVR2
  `4–6%` slower (e.g. `7.50 → 7.80 s`, `8.20 → 8.70 s`) and one A100 hit a
  decode OOM, while H100s improved (`7.98 → 7.77 s` live). A100s therefore
  keep 2 tiles.
- The tile batch is sized at each encode/decode from **free** VRAM
  (`adaptive_tile_batch_size`: up to 4 tiles on SM90+, 2 on Ampere, `4 GiB`
  reserve), not total VRAM, so a crowded GPU falls back to fewer tiles. A CUDA
  OOM halves the batch and retries, which gives identical results.
  `vae_tile_batch_size` still pins a fixed value.
- **Still-frame `InflatedCausalConv3d` 2D fast path (`seedvr2/vae/causal_inflation_lib.py`):**
  For `T=1` images with `MemoryState.DISABLED`, checking the single-frame padded
  footprint against `self.memory_limit` (`_fits_still_frame_memory_limit`)
  enables the temporal-summed `F.conv2d` fast path even when `memory_limit` is
  finite (`0.5 GiB` / `4.0 GiB`), which previously fell back to `F.conv3d` on
  every VAE layer. End-to-end A/B verified on A100 80GB (`2048² → 4096²`,
  FP16): steady-state drops `13.62 s → 8.84 s` (**1.54×, −35.1%**: `vae_encode`
  `2.88 → 1.47 s`, `vae_decode` `6.06 → 2.83 s`, warmup `41.16 → 24.36 s`),
  peak allocated VRAM drops **`33.95 → 26.16 GiB` (−7.79 GiB)**, and visual
  parity holds at **`PSNR 53.34 dB` / `SSIM 0.9979` / `ΔE mean 0.24`**.
- **Fused eager RMSNorm (`F.rms_norm`) in SeedVR2 DiT (`seedvr2/dit/normalization.py`):**
  Because the SeedVR2 DiT runs eagerly, replacing the multi-op `FusedRMSNormCompat`
  implementation with `F.rms_norm(x.float(), ..., None, eps).to(x.dtype) * weight`
  cuts SeedVR2 4K DiT time `4.50 s → 4.36 s` (**−3.1%**) while preserving
  `53.34 dB` end-to-end output parity.

### 5.4 Redraw tiles share each side evenly (`backends/refine_tiling._axis_layout`, 2026-12-25)
- A redraw used to step tiles at `tile − overlap` and then add one tile flush
  with the far edge. At `4096²` Krea 2's `2048` px tiles (192 px overlap) sat at
  `0, 1856, 2048`: the last tile redrew 1856 px its neighbour had already done,
  nine full `2048²` passes in all.
- Each side now keeps the fewest tiles that cover it with at least the declared
  overlap, shrinks them to the smallest multiple that still does, and spaces
  them evenly: Krea 2 at `4096²` uses nine `1504²` tiles (54% of the pixels).
  The Krea 2 `2048² → 4096²` redraw (2 steps, denoise 0.1) drops from `32.5 s`
  to `15.6 s` warm (**2.1×**), peak memory `53.1 → 50.9 GiB`, with no visible
  seams. Every backend's 3072 px redraw shrinks from `1536` to about `1200` px tiles.

---

## 6. Empirically rejected anti-patterns (do not re-introduce)

| Idea tested | Measured outcome on H100 / A100 | Why it was rejected |
| --- | --- | --- |
| **MOSS Spectrum / solver-space step skipping** | Fast on paper, severe limb melting on tight poses | ER-SDE is a 3rd-order stochastic solver; linear/Chebyshev hidden-state extrapolation overshoots finite differences and corrupts anatomy. |
| **MOSS Batched CFG (`batch=2` + `attn_mask`)** | `425 ms → 635 ms` (**0.67× slower**) + `12.6%` numerical drift | Passing a boolean `attn_mask` to pad unequal positive/negative text lengths forces SDPA off the fast unmasked FlashAttention kernel. Two unmasked `batch=1` calls are strictly faster and exact. |
| **Two-pass MOSS 4 MP base sampling** | Softer detail, slower than 2 MP + SeedVR2 | Coarse-to-fine latent upscaling blurs fine skin pores and fabrics compared to 2.0 MP native + `SeedVR2 + Blend`. |
| **8-step MOSS DMD at `strength=1.0`** | Fast (~3 s) but blurry and flat | Full distillation strength discards fine textures; semi-distilled `12 steps @ 0.50` retains sharp realism. |
| **Parallel Inductor compile workers (`compile_threads` 32)** | Faster cold compiles (first MOSS render `26.8 s` vs `37.4 s`, Krea and Ideogram within `1 s`), same steady state | The same seed rendered differently from process to process once several models shared a run (max `4/255` on a refine, amplified up to `0.6` by later stages); `accel.compile_module` pins one compile thread, which made every Krea 2, Qwen-Image and Z-Image case of the 117-case matrix bit-identical across processes. The compile cache persists across restarts, so only a new release or new shapes pay the slower compile. |
| **`cudnn.benchmark = True`** | No measurable gain on H100 (base renders of all five model families and SeedVR2 + blend within ±0.5%), but Ideogram 4.6 renders of one seed differed across processes (mean 0.002, max 0.57) | The search times convolution algorithms per process and may pick different ones each start; compiled sampling amplifies the numeric difference. With the heuristic choice, renders are bit-identical across processes. |
| **SM80 `int8_attention` on H100 (SM90)** | Slower than native BF16 SDPA | Tuned specifically for Ampere/Ada; Hopper cuDNN WGMMA BF16 SDPA wins in both latency and precision. |
| **SM80 `int8_attention` on short sequences (`L < 3072`, e.g. SeedVR2 Swin windows)** | A100: `0.42×–0.87×` slower than FlashAttention at `L <= 2048`; SeedVR2 4K turbo DiT regressed `+7.2%` (`1.97 → 2.12 s`) | Activation quantization and kernel launch overhead dominate until `L >= 3072` (`INT8_ATTENTION_MIN_SEQ_LEN`). |
| **Sharing `compile_repeated_blocks` across Z-Image `noise_refiner` and `layers`** | A100 `2048 × 1152` 9-step DiT: `standard` `6.82 → 9.26 s` (**+36% slower**), `turbo` `4.91 → 7.23 s` (**+47% slower**) | `noise_refiner` runs on image tokens only (`L = 9216`) while `layers` runs on unified tokens (`L = 9344`); sharing one compiled wrapper triggers Dynamo guard thrashing. Compile `model.layers` alone. |
| **Whole-block `torch.compile` of the SeedVR2 DiT** | >30 min of CPU-side retracing with the GPU idle; never finished | Blocks call the RoPE `lru_cache` (`get_axial_freqs`) and mutate a Python `Cache`, so Dynamo retraces endlessly. Compiling only the tensor submodules (`mlp`, norms) works but saves just `0.11 s` (`0.5%`) for ~`4 s` of cold compile — not worth it. |
| **`comfy_kitchen.adaln` inside compiled Qwen-Image-2.1 blocks** | A100: `0.167 ms → 0.240 ms` (**1.44× slower**) | Opaque custom-op barrier prevents Inductor from fusing `LayerNorm * (1 + s)` and forces a `zeros_like` shift allocation; compiled eager `LayerNorm * (1 + s)` is strictly faster. |
| **CUTLASS INT8 residual epilogue (`residual` / `residual_scale`) inside compiled DiT blocks** | A100 end-to-end steady-state: Krea 2 1024×1280 `-0.62%` (`26.45 dB`), Krea 2 2048² `-0.23%` (`17.47 dB` framing shift), MOSS `-0.81%` (`26.20 dB`), Qwen-2.1 Turbo `-0.82%` (`44.03 dB`) | Standalone eager microbenchmarks improved `1.2–2.1×`, but under `torch.compile` Inductor already fuses `x + gate * out` with the following Norm. Moving the add into an opaque custom op breaks Inductor post-fusion (net `<0.9%`) while changing FP32/BF16 residual accumulation order and breaking seed reproducibility. |
| **MOSS `input_act="situ"` + `F.rms_norm` inside compiled blocks** | A100 end-to-end MOSS 25-step: `9.43 s → 9.49 s` (`+0.65%`, noise) and `PSNR 24.38 dB` | Under `torch.compile`, Inductor already compiles manual `RMSNorm + modulation` to the exact same latency (`0.171 ms` vs `0.172 ms`), and `input_act="situ"` adds divergence without measurable end-to-end speedup. |
| **Double-compiling `QwenImage21TransformerBlock.forward_cached`** | Redundant nested Dynamo wrappers | `backends/qwen_image.py` compiles `_forward_cached_impl`; do not also wrap `block.forward_cached` inside `optimize_for_inference()`. Removing the duplicate preserves `68.89 dB` parity (`SSIM 0.99997`) on both Turbo INT8 and Standard BF16. |
| **`torch.compile` of SeedVR2 VAE `ResnetBlock3D`s** | `7.56 s → 9.21 s` (**22% slower**), `148 s` cold compile | Inductor's conv3d + GroupNorm graphs lose to cuDNN eager kernels. |
| **Channels-last Qwen-Image-2.1 VAE** | Decode `127.8 → 151.5 ms`, encode `35.0 → 39.1 ms` at `1024²` on H100 | Its causal 2D convolutions take a singleton time axis; NHWC adds layout conversions. The compiled decoder alone is the win. |
| **`channels_last_3d` SeedVR2 VAE** | `7.90 s → 10.84 s` (**37% slower**) | cuDNN's 3D convolutions are faster in the default NCDHW layout here. |
| **2112 px SeedVR2 VAE tiles** (2×2 grid) | `8.73 s`, slower than 1088 px tiles; `45 dB` PSNR vs baseline | Larger tiles are slower per pixel and visibly change the output. |
| **Raising SeedVR2 VAE `conv_max_mem` to 16 GiB** | `7.90 s → 7.86 s` (noise) | Convolutions are not split at the default 4 GiB budget for 1088² tiles. |
| **Removing workflow `gc.collect()` / `empty_cache()`** | `18.71 s → 18.38 s` end to end (`−0.34 s`) but **+2.6 GiB** peak reserved | The earlier `1.2–2.0 s` estimate did not hold; the memory cost is the wrong trade on A100s that keep several models resident. |
| **FlashAttention-3 for Krea 2 / SeedVR2** | Not installed: attention is `22%` of GPU time and already runs cuDNN's Hopper WGMMA flash kernel | FA3-class kernels are already in use on H100 (best case `~0.4–0.8 s`), and FA3 does not run on A100. |
| **Parking through PyTorch's pinned allocator (`pin_memory=True` per tensor)** | First park of a 32 GiB Krea 2 runtime `21.7 s` (vs. `3 s` to reload it) | `cudaHostAlloc` pins at ~0.5 s/GiB and rounds blocks up to powers of two. One registered arena per component pins about 5× faster, and its bytes are exactly accounted. |
| **Pageable (unpinned) host parking** | 8 GiB in `0.43 s` / out `0.39 s`, vs. `0.15 s` pinned | Copies from pageable memory are about 3× slower, which loses most of the gain over a reload for 30 GiB models. |
| **MOSS `register_forward_hook` LoRAs under `torch.compile`** | Partial-layer LoRA delta dropped from `4.51%` to `0.53%` | TorchDynamo drops Python forward hooks when layers differ in hook presence (e.g., LoRAs skipping layer 22). Always use `quantization.AdaptedLinear` / native `self.adapters`. |
| **Merging static LoRA adapters on FP8 and adapted linears** | One linear with three rank-32 adapters on H100: `+100%` → `+26%` over the base GEMM; a 2-LoRA MOSS FP8 render visibly changed composition at the same seed (mean `4.3/255`, PSNR `25.5 dB`) | Merged factors round differently, so existing seeds and recipes stop reproducing. INT8 keeps merging (`AdapterHost.merges_static_adapters`); turning it on for FP8 needs an explicit decision to accept new outputs. |
| **WASM / WebGPU for Studio image operations** | Redraw editor at 4× CPU throttle: brush move `0.8 ms`, editor open `~60 ms`; model switch `56 ms`, gallery search keystroke `48 ms`, viewer step `32 ms`, no long tasks | The redraw editor caps its canvas at the `1024 px` thumbnail side; the workflow mask painter paints at the source photo's size, where a whole-mask overlay redraw (undo, invert, clear) is the one per-pixel JavaScript path (section 9). Brush strokes repaint only their rectangle (`0.5 ms`). Every other measured interaction is layout and paint the browser does natively, under the 200 ms threshold even throttled; the slowness users saw was API latency during renders (section 9). |
| **GPU canvas filter for the mask overlay** (SVG `luminanceToAlpha` + compositing instead of a pixel loop) | Headless Chromium (software canvas) at 4× throttle, 2048² mask: `240 ms` vs `126 ms` for the loop; overlay alpha within 8 levels | Its only advantage is GPU compositing, which cannot be measured on the GPU-less test host, and the readback-free path still has to finish before the next paint. The lookup-table loop gives identical pixels in `84 ms` (section 9). Revisit with a measured GPU browser. |

---

## 7. Benchmark reference (NVIDIA H100 NVL 96 GB)

| Workload | Resolution / Steps | Steady-state latency | Notes |
| --- | --- | --- | --- |
| Krea 2 BF16 (Moody V7.0) | `1024 × 1280`, 24 steps | `~9.9 s` | Compiled blocks + QKV/SwiGLU fusion |
| Krea 2 INT8 ConvRot (Moody V8) | `1024 × 1280`, 24 steps | `~8.5 s` | 14.1 GB VRAM, fused W8A8 |
| Krea 2 INT8 Tensorwise (V8 Premium) | `1024 × 1280`, 24 steps | `~7.6 s` | Native W8A8 (`convrot=False`) |
| Krea 2 4K production (`Detail · 4K`, `SeedVR2 + Blend`) | `2048² → 4096²`, 8 steps `er_sde/beta` | `~18.7 s` (`~14.4 s` at `16:9` `2048×1152`) | Zero-cost `prompt_adherence_strength = 0.4` (`0 ms` DiT overhead) + `SeedVR2` (adaptive 4-tile VAE) + `Blend` (#263) |
| Krea 2 4K speed tier (`Fast · 4K`, `SeedVR2 + Blend`) | `1664px → 4096px`, 8 steps `er_sde/beta` | `~12.0 s` (`16:9` `1664×928 → 3840×2144`) | `~34%` faster base render (`4.0 s` vs `6.0 s` base) with near-identical 4K output quality (#263) |
| MOSS-Image FP8/INT8 universal | `1184 × 1760` (2 MP), 25 steps | `~11–13 s` | Compiled blocks + INT8 Qwen3.5-9B + prompt cache |
| MOSS-Image Fast 12-step DMD | `1184 × 1760` (2 MP), 12 steps | `~4.5 s` | Internal DMD LoRA @ `0.50` + user LoRAs |
| Qwen-Image-2.1 BF16 (`standard`) | `1024 × 1024`, 15 steps | `4.57 s` CUDA (`5.36 s` wall) | Compiled blocks + `PrefixKVCache`, `67.7 GiB` VRAM (#266) |
| Qwen-Image-2.1 ConvRot INT8 (`turbo`) | `1024 × 1024`, 15 steps | `3.92 s` CUDA (`4.80 s` wall) | **1.17×** CUDA vs BF16, `63.3 GiB` VRAM (`−4.4 GiB`), `PSNR 33.15 dB / SSIM 0.9847` (#266) |
| Qwen-Image-2.1 Instruction Edit (`standard` → `turbo`) | `1024 × 1024`, 15 steps | `5.76 s → 4.93 s` CUDA (`6.85 → 6.00 s` wall) | **1.17×** steady-state CUDA (`PSNR 46.62 dB / SSIM 0.9991`); pass 1 adds one-time edit-shape compile (`9.30 s` / `12.18 s`) (#266) |
| Qwen-Image-2.1 T2I (`standard` → `turbo`) | `1536 × 1024`, 25 steps | `12.26 s → 10.30 s` CUDA (`13.21 → 11.33 s` wall) | **1.19–1.20×** CUDA, `PSNR 36.50 dB / SSIM 0.9928` (#266) |
| Ideogram 4.6 T2I (`standard` → `turbo`) | `1024 × 1024`, 16 steps | `5.81 s → 4.73 s` CUDA (`6.66 → 5.61 s` wall) | **1.23×** CUDA, `75.2 → 56.5 GiB` VRAM (`−18.7 GiB`), `PSNR 34.32 dB / SSIM 0.9819` (#266) |
| Ideogram 4.6 Instruction Edit (`standard` → `turbo`) | `1024 × 1024`, 16 steps | `7.74 s → 6.13 s` CUDA (`8.87 → 7.12 s` wall) | **1.26×** CUDA, `−18.7 GiB` VRAM, `PSNR 44.05 dB / SSIM 0.9954` (#266) |
| Ideogram 4.6 2K T2I (`standard` → `turbo`) | `2048 × 1152`, 16 steps | `15.14 s → 12.55 s` CUDA (`17.19 → 13.65 s` wall) | **1.21×** CUDA (`1.20–1.26×` wall), `SSIM 0.9596` (minor plaque layout shift only; see #266) |

- **When to choose `turbo` (ConvRot INT8) vs `standard` (BF16) on H100 (#266):**
  First `turbo` warmup pays a one-time dynamic quantization + compile cost
  (`~21.0 s` on Qwen-Image-2.1, `~15.9 s` on Ideogram 4.6), and new sequence
  shapes (such as the first instruction-edit pass) trigger a one-time graph
  compile. Keep `standard` BF16 for single-shot renders needing strict
  cross-run seed reproducibility; prefer `turbo` for multi-turn Chat Edit
  sessions, multi-shot workflow batches, and crowded multi-model VRAM residency
  where steady-state **1.17×–1.26×** CUDA speedups and **4.4–18.7 GiB** VRAM
  savings compound across runs.

### Reference (NVIDIA A100 80 GB PCIe, SM80)

| Workload | Resolution / Steps | Steady-state latency | Notes |
| --- | --- | --- | --- |
| SeedVR2 4K (`ema_7b_fp16` + `ema_vae_fp16`) | `2048² → 4096²` | **`8.84 s`** (was `13.62 s`) | **1.54× (−35.1%)**, **−7.79 GiB** peak VRAM (`33.95 → 26.16 GiB`), `PSNR 53.34 dB / ΔE 0.24` (`vae_encode 1.47 s`, `dit 4.36 s`, `vae_decode 2.83 s`) |
| SeedVR2 4K (`16:9`, `standard` → `turbo`) | `2048 × 1152 → 4096 × 2304` | `4.79 s → 4.34 s` | `tile_batch=2` (`23.7 GiB`), ConvRot INT8 DiT + lossless FlashAttention (`dit 2.41 → 1.97 s`, **−7.2%** vs INT8 attention) |
| Krea 2 BF16 (Moody V7.0, `standard` → `turbo`) | `2048 × 1152`, 8 steps (DiT) | `10.82 s → 6.84 s` | **1.58×** in turbo (`1352 → 855 ms/step`), compiled blocks + `int8_attention` + fused SwiGLU |
| Krea 2 INT8 ConvRot (Moody V8, `standard` → `turbo`) | `2048 × 1152`, 8 steps (DiT) | `7.35 s → 6.80 s` | `918 → 850 ms/step`; `1024 × 1280` 24 steps `10.89 s`, `2048²` 8 steps `17.24 s` (`29.0 GiB`) |
| Krea 2 INT8 Tensorwise (V8 Premium, `standard` → `turbo`) | `2048 × 1152`, 8 steps (DiT) | `7.24 s → 6.70 s` | `905 → 838 ms/step`, native W8A8 (`convrot=False`) |
| MOSS-Image v7.2 FP8 SFT (`standard` → `turbo`) | `2048 × 1152`, 8 steps (DiT) | `5.42 s → 3.93 s` | **1.38×** (`677 → 491 ms/step`); FP8 dequantized to BF16 in `standard`, ConvRot INT8 + `int8_attention` in `turbo` |
| MOSS-Image v7.2 FP8 DMD (`standard` → `turbo`) | `2048 × 1152`, 8 steps (DiT) | `6.61 s → 4.57 s` | **1.45×** (`826 → 572 ms/step`); unmerged FP32 DMD adapter in `standard`, fused ConvRot QKV + adapter in `turbo` |
| Z-Image Turbo (`standard` → `turbo`) | `2048 × 1152`, 9 steps (DiT) | `6.82 s → 4.91 s` | **1.39×** (`758 → 546 ms/step`), `_FusedZFeedForward` + `swiglu_down` + `int8_attention` (`L >= 3072`); compiled VAE decode `675 → 268 ms` (**2.52×**) |
| Qwen-Image-2.1 BF16 (`standard` → `turbo`) | `2048 × 1152`, 8 steps (DiT) | `6.90 s → 4.74 s` | **1.45×** (`862 → 593 ms/step`), compiled `_forward_cached_impl` + `PrefixKVCache`; `1024²` 15 steps `5.22 → 3.54 s` |
| Ideogram 4.6 BF16 (`standard` → `turbo`) | `2048 × 1152`, 8 steps (DiT) | `8.42 s → 6.12 s` | **1.38×** (`1052 → 765 ms/step`), fused SwiGLU + lossless FlashAttention (`head_dim=256`) |

---

## 8. High-value next optimization opportunities

Measured on H100 for a production `2048² → 4096²` Krea 2 job (`18.7 s` warm):
INT8 GEMMs take `48%` of GPU time, attention `22%` (already cuDNN Hopper
flash), elementwise kernels `11%`, and VAE convolutions only `3%`; the GPU is
busy `97%` of the time between jobs. Kernel-level tuning is close to
exhausted, so the remaining levers change precision or work and need a visual
quality review:

1. **Pre-quantized FP8/INT8 checkpoint for Qwen-Image-2.1:** Its loader
   already takes FP8 and INT8 checkpoints (`loaders.build_quantized_dit`), but
   the bundle ships BF16; a pre-quantized file would eliminate load-time
   dynamic quantization overhead and halve DiT VRAM.

Asynchronous output encoding/saving is already in place (`OutputWriter`
overlaps each save with the next render).

---

## 9. Studio responsiveness

Measured with headless Chromium over the DevTools protocol at 4× CPU
throttling (`/v1` timings on an H100 node while it rendered):

| Path | Before | After | Change |
| --- | --- | --- | --- |
| `/v1/defaults` mid-render | `140–190 ms` | `4–8 ms` | 1 ms GIL switch interval while the HTTP server runs; the model-library signature is reused for 2 s; cached composer options are shared, not deep-copied |
| `/v1/workflow-templates` mid-render | `160–335 ms` | `31 ms` | Same |
| `/v1/comparisons/preview` | `275 ms` | `46 ms` | Accepted LoRAs are remembered until their file, manifest or model file changes (`backends/registry.validate_lora`) |
| Redraw editor brush move / press | `60 ms` / `138 ms` | `0.9 ms` / `11 ms` | Cached base and tint canvases; only the stroke's dirty rectangle is re-tinted |
| Redraw editor open | full-size original | `1024 px` thumbnail | Editing canvases are thumbnail-sized |
| Redraw mask submit | blocking `toDataURL` | `toBlob` | PNG encoding leaves the main thread (`lib/canvas.canvasPngDataUrl`) |
| Mask overlay redraw (undo, invert, clear), 2048² mask | `126 ms` | `84 ms` | One 32-bit word per pixel through a 256-entry lookup table (`lib/mask.tintMask`); `getImageData` alone is `39 ms` of it. Binary mask export `97 → 82 ms` |

A render's main thread holds the GIL while it launches kernels, so any request
path that does many small I/O calls (each releases and re-acquires the GIL)
waited a full switch interval per call. Keep request handlers free of
per-request filesystem walks.
