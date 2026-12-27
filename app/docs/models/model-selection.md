# Model selection and capability boundaries

[Documentation index](../README.md) | [Model native resolutions](model-resolutions.md) |
[Performance engineering](../engineering/performance.md) | [Design](../architecture/design.md)

This guide documents the empirical strengths, failure modes, and genre boundaries
of Imago's five installed model families so operators, prompt authors, workflow
designers, and MCP clients can route each task to the right backend.

All conclusions below come from a controlled **5-model × 16-genre (80-image)**
benchmark run on a single NVIDIA H100 NVL (96 GB) through the live
`imago.service` queue (full side-by-side comparison sheets, prompts, and
per-image timings in GitHub issue **#283**).

---

## Controlled benchmark setup

Every render in issue #283 held the following variables strictly constant
(verified against each job's `effective` snapshot):

- **Shared controls**: `seed = 42026`, `prompt_style = "off"`,
  `negative_prompt = ""`, `loras = []`, `enhancement.preset = "base-only"`.
- **Native 1:1 resolution and tuned sampling per family**:

| Model family | Tested checkpoint | Checkpoint type | Native 1:1 size | Steps / CFG / Sampler | Median warm `base_sample` (H100 NVL) |
| --- | --- | --- | --- | --- | --- |
| **Krea 2** | `krea2/krea2-moody-mix__v8-premium-int8_tensorwise.safetensors` | Photorealistic finetune *(Moody V8)* | `2048 × 2048` | `8` / `1.0` / `er_sde/beta` (`prompt_adherence = 0.4`) | **10.0 s** |
| **Ideogram 4.6 dev** | `ideogram46/ideogram_4.6_bf16.safetensors` | Official generalist base | `2048 × 2048` | `16` / `1.35` / `er_sde/logit_normal_detail` | **33.1 s** |
| **Qwen Image 2.1** | `qwen_image/qwen-image-2.1__bf16.safetensors` | Official generalist base | `2048 × 2048` *(native 2K tier)* | `25` / `1.6` / `er_sde/beta` | **44.8 s** |
| **MOSS-Image** | `moss_image/moss-moody-mix__v7.2-fp8.safetensors` | Photorealistic finetune *(Moody V7.2)* | `1440 × 1440` *(2.0 MP tier)* | `25` / `2.8` / `er_sde/beta` | **11.8 s** |
| **Z-Image Turbo** | `z_image/z-image-turbo__bf16.safetensors` | Official generalist base | `1536 × 1536` *(upper tier)* | `12` / `1.0` / `er_sde/beta` | **5.3 s** |

> **Checkpoint-type caveat**: The installed `krea2` and `moss_image` checkpoints
> are photorealistic Moody community finetunes, whereas `ideogram46`,
> `qwen_image`, and `z_image` are official generalist base checkpoints. That
> finetune prior amplifies photographic lighting and surface micro-texture on
> `krea2` and `moss_image`, while occasionally pulling strictly flat or
> monochrome 2D prompts back toward realism (most visibly on `moss_image` in
> G3 manga and G13 watercolor).

---

## 16-genre capability matrix

Scores reflect visual inspection of all 80 renders (issue #283): `5★` =
best-in-class / production-ready; `4★` = strong; `3★` = usable with caveats;
`2★` = clear capability failure.

| Domain | Genre | Krea 2 *(10s)* | Ideogram 4.6 *(33s)* | Qwen 2.1 *(45s)* | MOSS-Image *(12s)* | Z-Image Turbo *(5.3s)* |
| --- | --- | --- | --- | --- | --- | --- |
| **Photography & Realism** | **G1** Editorial portrait photography | **★★★★★** Best film mood & depth | **★★★★☆** Most authentic candid look | ★★★☆ Flat lighting, stiff framing | **★★★★☆** Strong skin & rim light | ★★★★ Clean & natural, flatter DR |
| | **G9** Architecture & interior photography | **★★★★★** Magazine-cover light & materials | ★★★★ Crisp reflections & concrete | ★★★★☆ Exact verticals & stone texture | **★★★★★** Deepest wide-angle realism | ★★★★☆ Natural light in ~7s |
| | **G10** Commercial food macro | **★★★★★** Appetizing close-up texture | ★★★★☆ Most authentic real-camera look | ★★★★ Clean, slightly dry sheen | **★★★★★** Best backlit steam & yolk | ★★★☆ Off-recipe garnish, flatter light |
| | **G15** High-fashion full-body motion | ★★★★ Vivid silk sheen, calmer drape | ★★★★☆ Authentic runway poise & pleats | **★★★★★** Editorial low-angle wind & couture | ★★★★☆ Dramatic dark silk physics | ★★★★ Clean anatomy, simpler pleats |
| **2D & Storytelling** | **G2** 2D Japanese cel-shaded anime | ★★★★☆ Sharpest pure ink outlines | ★★★☆ Small subject, storybook brushwork | **★★★★★** Theatrical key-visual composition | ★★★★ Polished painted LN look | ★★★ Simpler silhouette & lighting |
| | **G3** 4-panel B&W manga + Chinese text | ★★ Garbled Chinese, color bleed, logic break | ★★★★ Strict B&W screentone, 3/4 CN | **★★★★★** Publication-grade B&W, 4/4 CN | ★★★★ 4/4 CN exact, but color cat bleed | ★★★ Colorized, minor text glitches |
| | **G13** Children's watercolor picture book | ★★★★☆ Rich pigment granulation | ★★★★ Clean framed washes, flatter fox | **★★★★★** Authentic wet-on-wet & paper | ★★★☆ Dark, semi-realistic fur bleed | ★★★★ True paper texture, wood boat |
| **Fine & Concept Art** | **G6** Song Dynasty blue-green ink landscape | ★★★☆ Saturated print/poster look | ★★★★ Refined gongbi linework | **★★★★★** Most authentic Song silk patina | ★★★★☆ Rich antique silk & negative space | ★★★ Complete elements, stiffer ink |
| | **G12** Classical European oil painting | ★★★★ Strong drama, photo-like face | ★★★★☆ Authentic aged varnish & brush | **★★★★★** Museum-grade impasto & craquelure | ★★★★ Deep chiaroscuro, film-still look | ★★★★ Good canvas & crackle in 5.5s |
| | **G11** AAA sci-fi environment concept art | ★★★★☆ Vivid vines & rain-night contrast | ★★★★ Vast scale, muted palette | **★★★★★** Painterly brushwork & god rays | ★★★★☆ Cinematic, leans film-still | ★★★★ Strong light & scale in 5.3s |
| **Commercial & UI** | **G4** Skincare e-commerce + Chinese copy | ★★☆ Great bottle light, broken Chinese | **★★★★★** Minimalist luxury, 5/5 text | **★★★★★** Best commercial hero polish, 5/5 text | **★★★★☆** Most realistic droplets, 5/5 text | ★★★★ 5/5 text exact in 5.2s |
| | **G5** Bilingual Bauhaus exhibition poster | ★★☆ Strong English/shape, broken Chinese | **★★★★★** Best print grid & paper grain, exact | **★★★★★** Strongest modern layout, exact | ★★★★☆ Clean gallery minimalism, exact | ★★★★ Exact bilingual text, stiffer grid |
| | **G14** Bilingual mobile App UI & chart | ★★ Broken Chinese labels (unusable) | ★★★★☆ Best Apple-like UI polish, 1 CN typo | **★★★★★** 6/6 exact labels, crisp cards & chart | **★★★★★** 6/6 exact labels in 12s, soft cards | ★★★★ Clean in 5.3s, 1 missing char |
| | **G16** Minimalist flat vector brand logo | **★★★★☆** Strong circular negative space, exact EN | **★★★★★** Most refined luxury linework & kerning | **★★★★★** Clever negative-space "A" peak, exact EN | ★★★★☆ Clean modern "A" & crescent, exact EN | ★★★★ Clean exact EN, more generic |
| **3D & Reasoning** | **G7** 3D vinyl blind-box toy render | ★★★★☆ Crisp metal & warm glow | ★★★★ Cute palette, goggle-like visor | **★★★★★** Official-grade stitching, glass & SSS | **★★★★★** Most expressive pose & visor in 12s | ★★★☆ Accurate, simpler visor gloss |
| | **G8** Strict 4-object spatial + counting | ★★★☆ Best materials, wrong row & gaze | **★★★★★** Exact row, 3 apples, text, cat gaze | ★★★★☆ All constraints met, slight edge crop | **★★★★★** All constraints met in 12s + rich wood | ★★☆ 4 apples (wrong count), misplaced book |

---

## Quick-pick routing by use case

| What you are generating | First choice | Strong alternative | Avoid / caveat |
| --- | --- | --- | --- |
| **Cinematic portrait, atmospheric photography, food macro, architecture** | **Krea 2** *(10s, 2K)* | **MOSS-Image** *(12s, rich texture)* or **Ideogram 4.6** *(candid documentary)* | Qwen 2.1 tends to look flatter on casual portraits (G1). |
| **Japanese anime, B&W manga, traditional Chinese painting, watercolor, oil painting, concept art** | **Qwen Image 2.1** | **Ideogram 4.6** *(oil / gongbi)* or **Krea 2** *(cel lineart / sci-fi)* | MOSS Moody finetune pulls monochrome/storybook styles toward realism (G3, G13). |
| **Chinese e-commerce posters, bilingual graphic design, bilingual App UI mockups** | **Qwen Image 2.1** or **Ideogram 4.6** | **MOSS-Image** *(12s)*; **Z-Image Turbo** *(5s fast draft)* | **Do not use Krea 2 for Chinese copy** (complex CJK characters break across G3/G4/G5/G14). |
| **English-only brand logos, wordmarks, product base plates (text added later)** | **Ideogram 4.6** or **Qwen Image 2.1** | **Krea 2** *(10s, strong English typography & geometry)* or **MOSS-Image** | — |
| **3D stylized product / blind-box toy renders** | **MOSS-Image** *(12s)* or **Qwen Image 2.1** | **Krea 2** *(10s, metallic & glow)* | Disable photography `prompt_style` and `"3D render, CGI"` negatives first. |
| **High-fashion full-body couture & complex fabric motion** | **Qwen Image 2.1** | **Ideogram 4.6** or **MOSS-Image** | — |
| **Multi-object spatial layout, exact counting, gaze/attribute binding** | **Ideogram 4.6** or **MOSS-Image** *(12s)* | **Qwen Image 2.1** | Avoid **Z-Image Turbo** for exact counts (G8); Krea 2 may ignore strict row ordering. |
| **High-throughput brainstorming & layout drafts** | **Z-Image Turbo** *(5.3s)* | **Krea 2** *(10s, 2K)* | Upgrade to Qwen / Ideogram / MOSS once composition is locked. |

---

## Per-family profiles

### Krea 2 (`krea2`, Moody V8 INT8)
- **Role**: High-speed 2K photorealism, lighting/material hero renders, and English graphic design (`~10s` per 2K base).
- **Excels at**: Film-grade portraits (G1), interior architecture (G9), food macro (G10), clean English brand logos (G16), crisp 2D cel outlines (G2), metallic/emissive 3D renders (G7).
- **Hard boundaries**:
  - **Chinese typography**: Fails consistently on multi-stroke Chinese characters (G3, G4, G5, G14), while rendering English text accurately (G5, G8, G16). For Chinese e-commerce with Krea 2, render a clean text-free product plate and composite copy downstream.
  - **Strict multi-subject spatial rows**: Prioritizes pleasing photography over literal left-to-right ordering or inter-object gaze constraints (G8).

### Qwen Image 2.1 (`qwen_image`, official BF16 base)
- **Role**: Broadest artistic range and top Chinese/bilingual commercial typography engine (ranked #1 or tied #1 in **11 of 16 genres**).
- **Excels at**: B&W manga with Chinese dialogue (G3), anime key visuals (G2), Chinese e-commerce/posters/UI (G4, G5, G14), Song gongbi ink landscapes (G6), museum impasto oil painting (G12), watercolor picture books (G13), AAA sci-fi concept art (G11), high-fashion motion (G15), 3D toys (G7), vector logos (G16).
- **Hard boundaries**:
  - **Casual natural portraits & glistening food**: Flatter lighting and stiffer subject staging than Krea 2 / MOSS / Ideogram (G1, G10).
  - **Latency at native 2K**: `~45s` per 2K image on H100 NVL. For production throughput, use Studio's default `1.5 MP + SeedVR2 + Blend` preset (`~16.3s` warm; see [Model native resolutions](model-resolutions.md)) unless dense small Chinese text requires native 2K pixels.

### MOSS-Image (`moss_image`, Moody V7.2 FP8)
- **Role**: Fastest all-rounder (`~11.8s` at `1440 × 1440`) combining strong photoreal textures, zero-error Chinese typography, and exact spatial/counting adherence.
- **Excels at**: Food macro (G10), interior architecture (G9), 3D vinyl toys (G7), exact spatial & counting constraints (G8), bilingual App UI (G14), Chinese e-commerce with hyper-real droplets (G4), editorial portraits (G1), Song landscapes (G6).
- **Hard boundaries**:
  - **Photorealism bleed from Moody finetune**: On prompts requiring strict 2D stylization or monochrome ink, the Moody checkpoint pulls subjects back toward photographic realism (color cat inside B&W manga in G3, darker fur-textured fox in G13, film-still skin in G12).
  - **Lower default native resolution**: `2.0 MP` (`1440 × 1440`); pair with `SeedVR2 + Blend` or extrapolate up to `~3.0 MP` when printing fine detail.

### Ideogram 4.6 dev (`ideogram46`, official BF16 base)
- **Role**: Most reliable generalist for commercial graphic design, brand identity, strict multi-object reasoning, and unretouched documentary photography (`~33s` at 2K).
- **Excels at**: Luxury minimalist logos (G16), print-textured bilingual posters (G5), minimalist e-commerce (G4), exact spatial/counting/gaze prompts (G8), authentic unposed portraits (G1), couture fashion (G15), classical oil painting (G12).
- **Hard boundaries**:
  - **Anime visual punch**: Less dramatic than Qwen 2.1 on Japanese anime key visuals (G2).
  - **Small Chinese characters**: Occasionally drops or substitutes a single complex character in small UI/manga bubbles (G3, G14).

### Z-Image Turbo (`z_image`, official BF16 base)
- **Role**: Ultra-fast (`~5.3s` at `1536 × 1536`) ideation, layout exploration, and lightweight bilingual commercial drafts.
- **Excels at**: Surprising accuracy on short Chinese/English commercial copy (zero errors in G4, G5, G16; 5/6 in G14), clean full-body anatomy (G15), and fast architectural/watercolor drafts (G9, G13).
- **Hard boundaries**:
  - **Complex reasoning & counting**: 6B capacity ceiling shows clearly on multi-object counting and strict spatial binding (rendered 4 apples instead of 3 and misplaced objects in G8).
  - **Strict style isolation & micro-detail**: Drifted into color on B&W manga (G3) and rendered simpler lighting/fabric structure than the larger families (G2, G6, G10, G15).

---

## Configuration pitfalls for non-photographic genres

When switching from photography to anime, manga, illustration, oil painting,
3D renders, UI mockups, or flat vector logos, two photography-biased defaults
can quietly degrade output quality:

1. **Cinema `prompt_style` presets (`backend/imago/prompt_styles.py`)**: All
   16 built-in cinema director/genre presets append a 65mm photography master
   suffix and `_MASTER_IQ_NEGATIVE`, which explicitly penalizes
   `illustration, oil painting, watercolor, 3D render, CGI, anime, cartoon`.
   Always set `prompt_style = "off"` (or `"custom"`) for non-photographic
   genres.
2. **Photography-biased default `negative_prompt`**: Several backends carry a
   photorealistic default negative prompt (for example, `qwen_image`'s default
   excludes `"CGI 3D render"` and `"plastic airbrushed skin"`). Clear or replace
   the negative prompt when rendering 3D toys, stylized cel art, or flat UI/logos.
