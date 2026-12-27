# A100 80 GB baseline benchmarks and feature probes

[Documentation index](../README.md) | [Performance engineering (H100)](../engineering/performance.md) | [Algorithms](../engineering/algorithms.md)

Historical reference measurements captured on an NVIDIA A100 80 GB (PyTorch 2.11, default BF16/SeedVR2 4096² profile), covering default stage timings, conditioning diversity, negative-conditioning guidance, visual relay, Identity Edit, Style Reference, and rejected kernel probes. For current NVIDIA H100 NVL tuning, quantization rules, and active benchmarks, see [Performance engineering](../engineering/performance.md).

## Stage timings (default profile)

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
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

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
listed in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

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
