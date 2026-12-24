# Model native resolutions

[Documentation index](README.md) | [Algorithms](algorithms.md) |
[Performance engineering](performance.md) | [Design](design.md)

This reference records each model family's **upstream officially recommended
native resolutions**, how Imago's backend contracts constrain canvas sizes
(`ResolutionPolicy` and `size_presets`), and where Studio's current global
presets differ from upstream recommendations.

By default, Studio derives its global framing list from
`PRESET_LONG_SIDE = 2048` snapped to `PRESET_MULTIPLE = 32`
(`backend/imago/resolution.py`), which yields `2048 × 2048` (4.19 MP) at `1:1`,
`1536 × 2048` (3.15 MP) at `3:4`, and `2048 × 1152` (2.36 MP) at `16:9`. A
backend overrides that list only when its descriptor sets `size_presets`
(`composer_options.py`).

---

## Summary matrix

| Model family | Upstream official native recommendation | Imago contract limits (`*_contract.py`) | Studio default presets | Alignment note |
| --- | --- | --- | --- | --- |
| **Krea 2** | **Turbo**: **1K–2K** (`1024`–`2048`, example `2048 × 2048`)<br>**Raw** (base / LoRA training): **up to 1K** (`1024 × 1024`) | `multiple = 8`, max side `4096`, max pixels `16.78 MP`; task caps: `edit ≤ 2.0 MP`, `visual_relay` / `structure_control ≤ 4.3 MP` | Global (`long_side = 2048`) | **Aligned** for Turbo text-to-image. Keep Identity Edit at or below `2.0 MP` (for example `1408 × 1408`). |
| **MOSS-Image** | **Recommended**: **`1.0` / `1.5` / `2.0 MP`** total area<br>**Extrapolation range**: `0.25 MP` (`512 × 512`) to `4.0 MP` (`2K`) | `multiple = 16`, max side `4096`, max pixels `16.78 MP`; `size_presets = 2.0 MP` (`multiple = 32`) on SFT (`None` on DMD) | SFT: **2.0 MP area** (`1440 × 1440`, `1248 × 1664`, `1920 × 1088`)<br>DMD: Global (`long_side = 2048`) | **Aligned** on SFT. Empirical fineness tests (#250) show `~3.0 MP` (e.g. `2304 × 1296` at `16:9`) within the official `2–4 MP` extrapolation range significantly improves base micro-detail. |
| **Z-Image Turbo** | Three official tiers: **`1024` (default, ~1.0 MP)**, **`1280` (~1.6 MP)**, **`1536` (upper tier, ~2.36 MP)** | `multiple = 16`, max side `4096`, max pixels `16.78 MP`; `large_canvas_threshold = 1536` (`large_canvas_upscale_by = 1.0`) | Global (`long_side = 2048`) | **Studio presets run larger than upstream**: `1:1` defaults to `2048 × 2048` (4.19 MP), exceeding the official `1536 × 1536` (2.36 MP) top tier. Prefer `1024`–`1536` tier base canvases and finish to 4K with SeedVR2. |
| **Qwen Image 2.1** | **~4.2 MP native 2K-area canvases** across aspect ratios (`2048 × 2048`, `2400 × 1792`, `2528 × 1696`, `2752 × 1536`) | `multiple = 32`, max side `4096`, max pixels `16.78 MP`; default edit reference canvas budget `1024²` (1.0 MP) | Global (`long_side = 2048`) | **Studio wide framings are smaller than upstream**: `16:9` defaults to `2048 × 1152` (2.36 MP) vs. upstream `2752 × 1536` (4.23 MP). Note that untiled 64-channel RGBA VAE decode needs ~26 GiB at `2048 × 2048`. |
| **Ideogram 4.6 dev** | **Native 1K / 2K / 4K** direct generation: 1K (`≤ 1024²`), **2K (`≤ 2048²`, API `auto` default)**, **native 4K (`≤ 4096²` = 16.78 MP)** | `multiple = 16`, `min_dimension = 256`, `max_dimension = 8192`, `max_pixels = 16.78 MP`, `max_aspect = 6.0` | Global (`long_side = 2048`, 2K tier) | Contract supports the full native 4K envelope (`256`–`8192` sides, `6:1` aspect ratio). Enter explicit width/height when rendering native 4K directly. |

---

## Per-family official specifications

### Krea 2 (`krea2_contract.py`)

- **Official sources**:
  - [krea-ai/krea-2 `README.md`](https://github.com/krea-ai/krea-2/blob/main/README.md)
- **Upstream guidance**:
  - **Krea 2 Raw** (undistilled base checkpoint used for LoRA training): *"The model has been trained to generate upto 1k resolution."* (`1024 × 1024`; Imago's `TrainingProfile` trains at `1024 × 1024`).
  - **Krea 2 Turbo** (8-step distilled inference, and Turbo-based finetunes such as Moody V7/V8): *"The model can generate images from 1k ~ 2k resolution."* Official CLI example uses `--width 2048 --height 2048` with `--mu 1.15`; upstream pads sides to multiples of 16.
- **Imago contract & task caps**:
  - Native `ResolutionPolicy(multiple=8, max_dimension=4096, max_pixels=16_777_216)`.
  - `task_max_pixels`: `edit` is capped at `2_000_000` px (~`1408 × 1408`; larger Identity Edit canvases risk duplicated or split subjects), while `visual_relay` and `structure_control` are capped at `4_300_000` px (~`2048 × 2048`).
  - `tiled-redraw` base profile defaults to `1.5 MP` followed by `2×` tiled redraw.

### MOSS-Image (`moss_image_contract.py`)

- **Official sources**:
  - [OpenMOSS/MOSS-Image `USERGUIDE_ZH.md`](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE_ZH.md)
  - [OpenMOSS-Team/MOSS-Image-SFT model card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)
- **Upstream guidance**:
  - Officially recommends **`1.0 MP`, `1.5 MP`, and `2.0 MP`** total pixel counts.
  - Supports native extrapolation across **`0.25 MP` (`512 × 512`) to `4.0 MP` (2K)** at arbitrary aspect ratios; both width and height must be positive multiples of **16**.
- **Imago contract & practical notes**:
  - `ResolutionPolicy(multiple=16, max_dimension=4096, max_pixels=16_777_216)`.
  - `DESCRIPTOR` (`moss_image`, SFT and local finetunes) is currently the only backend declaring explicit `size_presets = SizePresets(megapixels=2.0, multiple=32)`:
    - `1:1`: `1440 × 1440` (2.07 MP)
    - `3:4` / `4:3`: `1248 × 1664` / `1664 × 1248` (2.08 MP)
    - `16:9` / `9:16`: `1920 × 1088` / `1088 × 1920` (2.09 MP)
  - `DMD_DESCRIPTOR` (`moss_image_dmd`, 8-step DMD) sets `size_presets = None`, falling back to global `2048` long-side presets; `1.5–2.0 MP` canvases remain the safer match to its SFT base.
  - For maximum base-only micro-detail without upscaling artifacts (#250), raising native canvas area to **`~3.0 MP`** (for example `2304 × 1296` at `16:9`, `1728 × 1728` at `1:1`) stays inside the official `2–4 MP` extrapolation range and yields substantially finer textures than `2.0 MP`. Avoid two-pass `4.0 MP` latent upscaling (see [Performance engineering](performance.md)); for 4K finishing (#261), **`25 steps` @ `2.0 MP` + `SeedVR2 + Blend`** (`17.8 s` on H100) matches `30–36 steps @ 3.0 MP` (`33.6–39.3 s`) in 1:1 4K detail at nearly 2× the speed, `25 steps @ 3.0 MP` (`28.9 s`) removes 4.7 s of redundant steps, and `12-step Fast DMD @ 2.0 MP + SeedVR2 + Blend` delivers full 4K in `11.1 s`.

### Z-Image Turbo (`z_image_contract.py`)

- **Official sources**:
  - [Tongyi-MAI/Z-Image-Turbo model card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
  - [Tongyi-MAI/Z-Image-Turbo official demo `app.py`](https://huggingface.co/spaces/Tongyi-MAI/Z-Image-Turbo/blob/main/app.py) (`RES_CHOICES`)
  - [Z-Image Technical Report (`arXiv:2511.22699`)](https://arxiv.org/abs/2511.22699)
- **Upstream guidance**:
  - Quick Start defaults to **`1024 × 1024`** (9 steps / 8 NFEs, CFG 0/1).
  - The official demo defines three resolution tiers (all multiples of 16, spanning ~1.0 MP to ~2.36 MP):

    | Tier | `1:1` | `4:3` / `3:4` | `3:2` / `2:3` | `16:9` / `9:16` | `21:9` / `9:21` |
    | --- | --- | --- | --- | --- | --- |
    | **`1024` (default, ~1.0 MP)** | `1024 × 1024` | `1152 × 864` / `864 × 1152` | `1248 × 832` / `832 × 1248` | `1280 × 720` / `720 × 1280` | `1344 × 576` / `576 × 1344` |
    | **`1280` (~1.6 MP)** | `1280 × 1280` | `1472 × 1104` / `1104 × 1472` | `1536 × 1024` / `1024 × 1536` | `1536 × 864` / `864 × 1536` | `1680 × 720` / `720 × 1680` |
    | **`1536` (max tier, ~2.36 MP)** | `1536 × 1536` | `1728 × 1296` / `1296 × 1728` | `1872 × 1248` / `1248 × 1872` | `2048 × 1152` / `1152 × 2048` | `2016 × 864` / `864 × 2016` |

- **Imago contract & practical notes**:
  - `ResolutionPolicy(multiple=16, max_dimension=4096, max_pixels=16_777_216)` with `size_presets = None`.
  - Model presets publish empirically validated **Fine Cinema** recipes (`12 steps`, `er_sde/beta`, `CFG 1.0`) across both **4K SeedVR2 + Blend** (`fine-cinema-4k` @ `1536` `9.5 s`, `fine-cinema-4k-fast` @ `1280` `7.2 s` — faster and cleaner than stock 9-step `native-4k` `8.25 s`, #261) and all three native base tiers (`1536` ~2.25 MP, `1280` ~1.5 MP, `1K` ~1.0 MP) plus **Fine Cinema · Negative CFG** (`CFG 1.35`, `cfg_cutoff=0.5` first-half tapered CFG with anatomy/optical negative guards) alongside the stock 9-step `euler/simple` baselines (`fast-1k`, `native-max`, `native-4k`; see #259).
  - Because Studio currently applies the global `2048` long-side presets, square and near-square ratios (`2048 × 2048`, `1536 × 2048`) exceed the upstream `1536` tier (~2.36 MP) and can exhibit structural repetition. Only `16:9` (`2048 × 1152`) lands directly on the official `1536` tier.
  - `refine_defaults` sets `large_canvas_threshold = 1536` with `large_canvas_upscale_by = 1.0`.

### Qwen Image 2.1 (`qwen_image_contract.py`)

- **Official sources**:
  - [Qwen/Qwen-Image-2.1 model card](https://huggingface.co/Qwen/Qwen-Image-2.1) (`Quick Start` and `Supported Aspect Ratios`)
  - [QwenLM/Qwen-Image-2.1 GitHub repository](https://github.com/QwenLM/Qwen-Image-2.1)
  - [Qwen-Image-2.1 release blog](https://qwen.ai/blog?id=qwen-image-2.1)
- **Upstream guidance**:
  - Both text-to-image and transparent RGBA generation examples default to **`2048 × 2048`** (`~4.2 MP`).
  - Official `Supported Aspect Ratios` table (all multiples of **32**, centered around **4.2–4.3 MP**):

    | Aspect ratio | Official dimensions | Area |
    | --- | --- | ---: |
    | `1:1` | `2048 × 2048` | 4.19 MP |
    | `4:3` / `3:4` | `2400 × 1792` / `1792 × 2400` | 4.30 MP |
    | `3:2` / `2:3` | `2528 × 1696` / `1696 × 2528` | 4.29 MP |
    | `16:9` / `9:16` | `2752 × 1536` / `1536 × 2752` | 4.23 MP |

- **Imago contract & practical notes**:
  - `ResolutionPolicy(multiple=32, max_dimension=4096, max_pixels=16_777_216)` with `size_presets = None`.
  - Uses upstream's resolution-adaptive exponential shift (`base_seq_len=256`, `max_seq_len=8192`, `base_shift=0.5`, `max_shift=0.9`, unclamped, with `shift_terminal=0.02`; e.g., `μ ≈ 0.69` at `1024 × 1024` and `μ ≈ 1.24` at `2400 × 1600`) plus 75% tapered CFG when `cfg != 1.0`.
  - Model presets publish **Fine Cinema · 4K Fast (`1.5 MP + SeedVR2`)** (`25 steps`, `er_sde/beta`, tapered `CFG 1.6`, `16.3 s` warm on H100 — 3× faster than `4 MP + 4K` with matching 1:1 4K detail, #261) and **Fine Cinema · 4K (`2 MP + SeedVR2`)** (`22.6 s`), alongside native **Fine Cinema · 2K** (`25 steps`, ~4 MP 32-aligned), **Fine Cinema · 2K HQ** (`30 steps`), **Fine Cinema · 1.5 MP fast**, and the CFG-free **Native 2K** / **Balanced · 1 MP fast** baselines.
  - Wide ratios in Studio's global `2048` long-side presets (`2048 × 1152` = 2.36 MP) are smaller than upstream's `4.2 MP` aspect-ratio table (`2752 × 1536`), while `1:1` (`2048 × 2048`) matches directly.
  - The 64-channel RGBA VAE uses roughly `6,718 B/px` untiled (~26 GiB VRAM at `2048 × 2048`); Imago's edit mode defaults `edit_canvas_dimensions` to a `1024²` (`1.0 MP`) area budget (`backends/qwen_image.py`) so multi-reference edits stay within comfortable VRAM limits.

### Ideogram 4.6 dev (`ideogram46_contract.py`)

- **Official sources**:
  - [Generate with Ideogram 4.6 — Ideogram API Docs](https://developer.ideogram.ai/api-reference/images/generate/ideogram-4-6)
  - [Precise edit with Ideogram 4.6 — Ideogram API Docs](https://developer.ideogram.ai/api-reference/images/precise-edit/ideogram-4-6)
- **Upstream guidance**:
  - Built specifically for **native 1K, 2K, and 4K direct generation** using a resolution-shifted logit-normal schedule anchored to `512 × 512` (`models/ideogram46.py`):
    - **1K tier**: total pixels `≤ 1024 × 1024` (1.05 MP)
    - **2K tier**: total pixels `≤ 2048 × 2048` (4.19 MP; official API `auto` default)
    - **Native 4K tier**: total pixels up to **`4096 × 4096`** (`16,777,216` px / 16.78 MP) generated directly from scratch rather than upscaled
  - Side bounds: **`256` to `8192` px**, aspect ratios between **`1:6` and `6:1`**. (Official hosted API requires exact dimensions divisible by `32`; the open-weight DiT / FLUX.2 VAE latent stride is `16`.)
- **Imago contract & practical notes**:
  - `ResolutionPolicy(multiple=16, min_dimension=256, max_dimension=8192, max_pixels=16_777_216, max_aspect=6.0)` with `size_presets = None`.
  - Studio's global presets cover the **2K tier** (`long_side = 2048`). Empirical 4K benchmarks (#261) show **`2K (2048px) + SeedVR2 + Blend 4K`** (`20.4 s` at 16 steps / `16.4 s` at 12 steps on H100) is **5.2×–6.5× faster AND visibly sharper/cleaner** than direct single-pass `4096px` native 4K (`106.9 s` warm, `225 s` cold); direct 4K remains available via `fine-cinema-4k-direct` and `native-4k` presets.
  - In edit mode, packed `4 × 4` reference VAE tokens are capped at `MAX_REFERENCE_TOKENS = 20,480` (~`4096²` combined reference area), and Magic Prompt resizes reference previews to at most `1024 px` on the long side.

---

## Known Studio preset gaps

Studio's current global `PRESET_LONG_SIDE = 2048` rule works well for Krea 2
and Ideogram 4.6's 2K default, while MOSS SFT explicitly publishes its `2.0 MP`
presets. Three gaps remain if per-backend `size_presets` are refined later:

1. **Z-Image Turbo** inherits `long_side = 2048`, pushing `1:1` (`4.19 MP`)
   above its official `1536` upper tier (`2.36 MP`).
2. **Qwen Image 2.1** inherits `long_side = 2048`, undersizing wide ratios
   (`16:9` at `2.36 MP` instead of upstream's `4.23 MP` `2752 × 1536`).
3. **MOSS-Image DMD** leaves `size_presets = None` instead of sharing MOSS
   SFT's `2.0 MP` presets.
