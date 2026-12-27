# Model selection and capability boundaries

[Documentation index](../README.md) | [Model native resolutions](model-resolutions.md) |
[Performance engineering](../engineering/performance.md) | [Design](../architecture/design.md)

This guide documents the empirical strengths, failure modes, and genre boundaries
of Imago's five installed model families so operators, prompt authors, workflow
designers, and MCP clients can route each task to the right backend.

All conclusions below come from a controlled **5-model × 33-genre (181-render)**
benchmark suite run on a single NVIDIA H100 NVL (96 GB) through the live
`imago.service` queue — Round 1 (`G1–G16`, 80 plain-text + 16 Ideogram 4.6
native-JSON renders), Round 2 (`G17–G28`, 60 renders covering wildlife optics,
wet CJK neon, luxury watch macro, strict pixel art, 3-view character sheets,
ukiyo-e, stop-motion dioramas, 3-story cutaways, technical exploded blueprints,
bilingual scientific infographics, 4-person/8-hand interaction, and Escher
spaces), and Round 3 (`M1–M5`, 25 photorealistic Chinese mythological beast
renders). Full side-by-side comparison sheets, prompts, and per-image timings
live in GitHub issue **#283**.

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
| **Ideogram 4.6 dev** | `ideogram46/ideogram_4.6_bf16.safetensors` | Official generalist base | `2048 × 2048` | `16` / `1.35` / `er_sde/logit_normal_detail` *(plain text & native JSON)* | **33.1 s** *(plain)* / **33.4 s** *(JSON)* |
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

## 33-genre capability matrix

Scores reflect visual inspection of all 181 renders (issue #283), with
**Ideogram 4.6 scored in its native structured JSON caption mode** (Round 1
plain-text deltas noted where material; see
[Ideogram 4.6 native JSON captioning](#ideogram-46-native-json-captioning)):
`5★` = best-in-class / production-ready; `4★` = strong; `3★` = usable with
caveats; `2★` = clear capability failure.

### Round 1 — Core 16 genres (G1–G16)

| Domain | Genre | Krea 2 *(10s)* | Ideogram 4.6 JSON *(33.4s)* | Qwen 2.1 *(45s)* | MOSS-Image *(12s)* | Z-Image Turbo *(5.3s)* |
| --- | --- | --- | --- | --- | --- | --- |
| **Photography & Realism** | **G1** Editorial portrait photography | **★★★★★** Best film mood & depth | **★★★★★** Golden rim light & authentic film skin *(plain: 4.5★)* | ★★★☆ Flat lighting, stiff framing | **★★★★☆** Strong skin & rim light | ★★★★ Clean & natural, flatter DR |
| | **G9** Architecture & interior photography | **★★★★★** Magazine-cover light & materials | **★★★★★** Razor tilt-shift verticals & morning shadows *(plain: 4.5★)* | ★★★★☆ Exact verticals & stone texture | **★★★★★** Deepest wide-angle realism | ★★★★☆ Natural light in ~7s |
| | **G10** Commercial food macro | **★★★★★** Appetizing close-up texture | **★★★★★** Rich golden broth, chili oil & charred chashu *(plain: 4.5★)* | ★★★★ Clean, slightly dry sheen | **★★★★★** Best backlit steam & yolk | ★★★☆ Off-recipe garnish, flatter light |
| | **G15** High-fashion full-body motion | ★★★★ Vivid silk sheen, calmer drape | **★★★★★** Dynamic stride, sculptural crimson silk train | **★★★★★** Editorial low-angle wind & couture | ★★★★☆ Dramatic dark silk physics | ★★★★ Clean anatomy, simpler pleats |
| **2D & Storytelling** | **G2** 2D Japanese cel-shaded anime | ★★★★☆ Sharpest pure ink outlines | **★★★★☆** Dynamic aerial Shinkai angle & vivid sky *(plain: 4★)* | **★★★★★** Theatrical key-visual composition | ★★★★ Polished painted LN look | ★★★ Simpler silhouette & lighting |
| | **G3** 4-panel B&W manga + Chinese text | ★★ Garbled Chinese, color bleed, logic break | ★★★★ Strict B&W screentone, 3/4 CN *(Panel 3 tiny CN still slips)* | **★★★★★** Publication-grade B&W, 4/4 CN | ★★★★ 4/4 CN exact, but color cat bleed | ★★★ Colorized, minor text glitches |
| | **G13** Children's watercolor picture book | ★★★★☆ Rich pigment granulation | **★★★★★** Full-bleed cold-press paper & wet washes *(plain: 4.5★)* | **★★★★★** Authentic wet-on-wet & paper | ★★★☆ Dark, semi-realistic fur bleed | ★★★★ True paper texture, wood boat |
| **Fine & Concept Art** | **G6** Song Dynasty blue-green ink landscape | ★★★☆ Saturated print/poster look | **★★★★☆** Silk patina, mineral peaks & 2 cranes *(plain: 4★)* | **★★★★★** Most authentic Song silk patina | ★★★★☆ Rich antique silk & negative space | ★★★ Complete elements, stiffer ink |
| | **G12** Classical European oil painting | ★★★★ Strong drama, photo-like face | **★★★★★** Deep Rembrandt chiaroscuro & impasto *(plain: 4.5★)* | **★★★★★** Museum-grade impasto & craquelure | ★★★★ Deep chiaroscuro, film-still look | ★★★★ Good canvas & crackle in 5.5s |
| | **G11** AAA sci-fi environment concept art | ★★★★☆ Vivid vines & rain-night contrast | **★★★★★** Monumental warm dusk vs. cyan vines *(plain: 4.5★)* | **★★★★★** Painterly brushwork & god rays | ★★★★☆ Cinematic, leans film-still | ★★★★ Strong light & scale in 5.3s |
| **Commercial & UI** | **G4** Skincare e-commerce + Chinese copy | ★★☆ Great bottle light, broken Chinese | **★★★★★** Minimalist luxury, 5/5 text exact | **★★★★★** Best commercial hero polish, 5/5 text | **★★★★☆** Most realistic droplets, 5/5 text | ★★★★ 5/5 text exact in 5.2s |
| | **G5** Bilingual Bauhaus exhibition poster | ★★☆ Strong English/shape, broken Chinese | **★★★★★** Best Swiss print grid & paper grain, exact | **★★★★★** Strongest modern layout, exact | ★★★★☆ Clean gallery minimalism, exact | ★★★★ Exact bilingual text, stiffer grid |
| | **G14** Bilingual mobile App UI & chart | ★★ Broken Chinese labels (unusable) | ★★★★ Best card/icon hierarchy, 1 tiny CN typo *(plain & JSON)* | **★★★★★** 6/6 exact labels, crisp cards & chart | **★★★★★** 6/6 exact labels in 12s, soft cards | ★★★★ Clean in 5.3s, 1 missing char |
| | **G16** Minimalist flat vector brand logo | **★★★★☆** Strong circular negative space, exact EN | **★★★★★** Cleanest luxury emblem & kerning, exact EN | **★★★★★** Clever negative-space "A" peak, exact EN | ★★★★☆ Clean modern "A" & crescent, exact EN | ★★★★ Clean exact EN, more generic |
| **3D & Reasoning** | **G7** 3D vinyl blind-box toy render | ★★★★☆ Crisp metal & warm glow | **★★★★★** Luminous star fill, mint visor & rose-gold *(plain: 4.5★)* | **★★★★★** Official-grade stitching, glass & SSS | **★★★★★** Most expressive pose & visor in 12s | ★★★☆ Accurate, simpler visor gloss |
| | **G8** Strict 4-object spatial + counting | ★★★☆ Best materials, wrong row & gaze | **★★★★★** *(plain: exact 3 apples; verbose JSON cue drifted to 4)* | ★★★★☆ All constraints met, slight edge crop | **★★★★★** All constraints met in 12s + rich wood | ★★☆ 4 apples (wrong count), misplaced book |

### Round 2 — Extended 12 genres (G17–G28)

| Domain | Genre | Krea 2 *(9.9s)* | Ideogram 4.6 JSON *(33.4s)* | Qwen 2.1 *(44.8s)* | MOSS-Image *(11.8s)* | Z-Image Turbo *(5.1s)* |
| --- | --- | --- | --- | --- | --- | --- |
| **Optics & Macro** | **G17** Wildlife telephoto documentary (snow leopard) | **★★★★★** Best NatGeo bokeh, spindrift & stalking pose | ★★★★ Crisp spindrift & coat, stiffer pose | ★★★★☆ Authentic cliff stalking & cold breath | ★★★★☆ Backlit fur strands & atmospheric drama | ★★★☆ Mist drifts into curly smoke tendrils |
| | **G18** Rainy neon night street (`拉面` + `深夜食堂`) | ★★★☆ Rich rain/lanterns; `深夜食堂` garbled (`審後食賞`) | ★★★★☆ Both CJK signs exact, sparser alley | ★★★★☆ Crisp puddles & lanterns, both signs exact | **★★★★★** Best wet reflections & spotless CJK signs | ★★★★ Both CJK signs exact in 5.1s, brighter dusk |
| | **G19** Luxury skeleton watch macro (`GENÈVE`) | ★★★☆ Sharp optics; `GENÈVE` garbled (`GEIΛEVE`) | ★★★★☆ Clean `GENÈVE`, lugs & tourbillon cage | **★★★★★** Spotless `GENÈVE`, numerals & layered gears | ★★★★ Crisp `GENÈVE` & gears, turned into pocket watch | ★★★☆ Nice strap, mushy dial & garbled `GENÈVE` |
| **Stylized & Craft** | **G20** Strict 32-bit isometric pixel art RPG | **★★★★★** True chunky discrete pixel grid & dithering | ★★★☆ True pixel grid, sparser courtyard & tiny sprite | ★★★★ Rich RPG tavern, finer semi-antialiased HD-2D | ★★★☆ Smooth painted (breaks strict pixel grid) | **★★★★☆** Genuine chunky pixel grid & crisp tiles |
| | **G21** Character 3-view turnaround sheet | ★★★★☆ Clean cel lines; side drops shoulder pauldron | ★★★★☆ Authentic 2D animation sheet, minor back-goggle drift | **★★★★★** Textbook aligned front/side/back & mirrored vials | ★★★★ Consistent 3 views, drifts to 3D painterly | ★★★ 3D figurine look + contradictory back coat |
| | **G22** Ukiyo-e woodblock print (nishiki-e) | ★★★★☆ Bold keylines & waves, heavier black scale shade | ★★★★☆ Strict flat blocks & paper border, stiffer waves | **★★★★★** Museum Prussian bokashi, carved waves & seal | **★★★★★** Authentic washi margin, bokashi & cartouche | ★★★☆ Pleasant flat tones, lost black keylines |
| | **G23** Stop-motion clay & wool felt diorama | **★★★★★** Laika-grade needle-felt, knit sleeves & oven glow | ★★★★ Only model with literal pinched plasticine thumbprints | **★★★★★** Authentic handmade brick oven, felt & jars | ★★★★☆ Rich hearth glow & knit, lifelike quills | ★★★★ Clean & cute, stray croissant on oven roof |
| **Architecture & Diagrams** | **G24** 3-story Kyoto machiya isometric cutaway | ★★★☆ Cozy lighting, collapsed 3 stories into 2 | ★★★★ All 3 floors exact, plainer box-like walls | **★★★★★** All 3 floors + stairs + tiled roof spotless | **★★★★★** All 3 floors + street facade + lantern spotless | ★★★☆ All 3 floors present, chopped off 3rd-floor roof |
| | **G25** Mechanical exploded-view blueprint (5 callouts) | ★★☆ Assembled camera + garbled labels (`MIROPL`, `SHUTDER`) | **★★★★★** Patent-grade 5-part axis, 5/5 spelling & 5/5 pointers | ★★★★ Crisp TLR art & spelling, dup `05 BODY` + off `03` | ★★★★☆ Clean 5-part axis & 5/5 spelling; body keeps lenses | ★★ Garbled (`01 LENSH` ×2, `02 MIROR`), wrong shape |
| | **G26** Bilingual scientific infographic (Earth's interior) | ★★ Severe CJK & EN garbling (`地球内脉扶构`, `Corier`) | **★★★★★** 100% bilingual spelling AND 4/4 layer pointers exact | ★★★★ 100% spelling & art, `外核`/`内核` pointers swapped | ★★★★☆ 100% spelling & art, `内核` pointer off-layer | ★★★ Clean title, mismatched pairs & `Omer Core` |
| **Interaction & Surrealism** | **G27** Multi-person interactive kitchen (4 people, 8 hands) | ★★★★ Golden light & faces, 3 hands collide on pin | ★★★★☆ Clean 4-person separation, flour cloud & safe hands | ★★★★☆ Genuine documentary family warmth, slight bunching | **★★★★★** Best candid expressions, sunlit flour & 8 clean hands | ★★★☆ Swapped positions & crowded foreground hands |
| | **G28** Surreal Escher impossible library space | ★★★★☆ Inverted ceiling stairs & crisp pool (2 figures) | ★★★★ Clever isometric illusion, pastel-illustrated look | **★★★★★** Monumental gravity-defying stairs & reflections | ★★★★☆ Grand vaulted criss-crossing stairs, tamer paradox | ★★★☆ Ordinary courtyard, zero Escher paradox |

### Round 3 — Photorealistic Chinese mythological beasts (M1–M5)

Tests live-action creature VFX realism combined with Eastern cultural anatomy priors
(specifically wingless Chinese Loong vs. Western bat-winged dragons, non-burning
five-colored Fenghuang vs. fiery raptor Zhuque, and independent tortoise-plus-serpent
Xuanwu):

| Beast | Krea 2 *(10.1s)* | Ideogram 4.6 JSON *(33.6s)* | Qwen 2.1 *(44.7s)* | MOSS-Image *(11.8s)* | Z-Image Turbo *(5.1s)* |
| --- | --- | --- | --- | --- | --- |
| **M1** 东方青龙 *(Chinese Loong, wingless)* | ★★☆ Great wet scales, **forced Western bat wings** despite `"no wings"` | ★★★★☆ Correctly wingless serpentine coil, slightly painterly | **★★★★★** Authentic wingless Eastern Loong, antlers & storm VFX | **★★★★★** Authentic wingless Eastern Loong, wet scales & lightning | ★★☆ **Forced Western bat wings** (wyvern build) |
| **M2** 凤凰 *(Chinese Fenghuang, non-burning)* | ★★★★☆ Sharp real feathers & golden light, coastal cliff vibe | ★★★★ Pretty cloud sea & 5 colors, softer ethereal tail glow | ★★★★☆ Regal pheasant/crane silhouette & Zhangjiajie peaks | **★★★★★** Most authentic NatGeo wildlife realism & cloud sea | ★★★☆ Dynamic pose, smoother fantasy-CGI finish |
| **M3** 玄武 *(Black Tortoise & Serpent)* | **★★★★★** Cinema-grade mossy shell, reflections & obsidian viper | ★★★★☆ Clean wet tortoise & coiled snake, calmer scale | ★★★★☆ Realistic streaming water & scutes, softer snake head | **★★★★★** Monumental dark basalt shell & wet coiled viper | ★★★ **Anatomy merge**: serpent tail fuses into shell ridge |
| **M4** 朱雀 *(Vermilion Bird of the South)* | **★★★★★** IMAX VFX raptor banking, real wind-whipped fire & embers | ★★★★ Dynamic dive, slightly illustrated crimson-indigo sky | ★★★★☆ Majestic diagonal raptor & authentic fiery tail plumes | ★★★★☆ Moody volcanic twilight & glowing wingtip fire | ★★★☆ Smaller silhouette & generic CGI fire trail |
| **M5** 白虎 *(White Tiger of the West)* | **★★★★★** Razor-sharp windblown fur, icy eyes & sunlit spindrift | ★★★★ Clean fur & distant peaks, stiffer posed stance | ★★★★☆ Massive prowling winter tiger in alpine mist | **★★★★★** Colossal prehistoric-scale white tiger & thick fur | ★★★☆ Narrower build & flatter fur micro-texture |
| **Subtotal (out of 25)** | **22.0 / 25** | **21.0 / 25** | **23.5 / 25** | **24.5 / 25** | **16.0 / 25** |

---

## Quick-pick routing by use case

| What you are generating | First choice | Strong alternative | Avoid / caveat |
| --- | --- | --- | --- |
| **Cinematic portrait, wildlife telephoto, food macro, architecture** | **Krea 2** *(10s, 2K)* or **Ideogram 4.6 (JSON)** *(33s, candid film)* | **MOSS-Image** *(12s, rich texture)* | Qwen 2.1 tends to look flatter on casual portraits (G1); plain-text Ideogram loses golden rim lighting. |
| **Rainy CJK neon streets & multi-person candid interaction (4+ people / hands)** | **MOSS-Image** *(12s)* | **Qwen Image 2.1** or **Ideogram 4.6 (JSON)** | Krea 2 garbles CJK street signs (G18) and crowds colliding hands (G27). |
| **Photorealistic Eastern mythology & creatures (Loong, Fenghuang, Xuanwu, Zhuque, Baihu)** | **MOSS-Image** *(12s, 24.5/25)* or **Qwen Image 2.1** *(45s, 23.5/25)* | **Krea 2** *(non-dragon VFX: Xuanwu/Zhuque/Baihu 5★)* or **Ideogram 4.6 (JSON)** | **Avoid Krea 2 & Z-Image for Chinese dragons (M1)** — Western priors force bat wings even when `"no wings"` is specified; Z-Image fuses Xuanwu's serpent into the shell (M3). |
| **Luxury mechanical product macro (watch movements, fine engraving)** | **Qwen Image 2.1** *(5★)* | **Ideogram 4.6 (JSON)** *(4.5★)* | Krea 2 garbles fine engraved dial text (G19); MOSS dropped wristwatch lugs into a pocket watch. |
| **Japanese anime, B&W manga, ukiyo-e, traditional Chinese painting** | **Qwen Image 2.1** | **MOSS-Image** *(ukiyo-e / Song ink)* or **Ideogram 4.6 (JSON)** *(anime / gongbi / flat print)* | MOSS Moody finetune pulls monochrome manga/storybook styles toward realism (G3, G13); Z-Image drops woodblock keylines (G22). |
| **Strict 32-bit isometric pixel art** | **Krea 2** *(10s, 5★)* | **Z-Image Turbo** *(5s, 4.5★)* | MOSS-Image & Qwen 2.1 drift toward smooth painted / HD-2D anti-aliasing (G20). |
| **Character 3-view turnarounds & multi-story architectural cutaways** | **Qwen Image 2.1** *(5★ both)* | **MOSS-Image** *(3-story cutaway 5★)* or **Ideogram 4.6 (JSON)** *(strict 2D sheet 4.5★)* | Krea 2 collapses story counts (G24); Z-Image breaks back-view costume consistency (G21) and drops roofs (G24). |
| **Technical exploded-view blueprints & bilingual scientific infographics (exact pointers)** | **Ideogram 4.6 (JSON)** *(only 5★ on both G25 & G26)* | **MOSS-Image** *(12s, 4.5★ both)* or **Qwen Image 2.1** *(spotless text, check pointer targets)* | **Never use Krea 2 or Z-Image** — severe multi-label garbling and missing structural separation (G25, G26). |
| **Stop-motion clay/wool dioramas & Escher impossible spaces** | **Qwen Image 2.1** *(5★ both)* or **Krea 2** *(clay 5★, Escher 4.5★)* | **MOSS-Image** *(4.5★ both)*; **Ideogram 4.6 (JSON)** *(literal pinched clay marks)* | Z-Image flattens Escher paradoxes into ordinary courtyards (G28). |
| **Watercolor book, classical oil painting, AAA sci-fi concept art** | **Qwen Image 2.1** or **Ideogram 4.6 (JSON)** | **Krea 2** *(sci-fi / watercolor)* or **MOSS-Image** *(concept art)* | Always use native JSON with genre-accurate `style_description.medium` on Ideogram 4.6. |
| **Headline Chinese e-commerce posters & bilingual graphic design** | **Ideogram 4.6 (JSON)** *(33s)* or **Qwen Image 2.1** *(45s)* | **MOSS-Image** *(12s)*; **Z-Image Turbo** *(5s fast draft)* | **Do not use Krea 2 for Chinese copy** (complex CJK characters break across G3/G4/G5/G14/G18/G26). |
| **Dense / small Chinese text (manga speech bubbles, mobile App UI labels)** | **Qwen Image 2.1** or **MOSS-Image** *(12s)* | **Ideogram 4.6** *(headline/callout text only; tiny CN still slips)* | Krea 2 breaks Chinese; Ideogram 4.6 slips on tiny speech-bubble/UI characters even in native JSON (G3, G14). |
| **English-only brand logos, wordmarks, product base plates (text added later)** | **Ideogram 4.6 (JSON)** or **Qwen Image 2.1** | **Krea 2** *(10s, strong English typography & geometry)* or **MOSS-Image** | — |
| **3D stylized product / blind-box toy renders** | **MOSS-Image** *(12s)*, **Ideogram 4.6 (JSON)**, or **Qwen Image 2.1** | **Krea 2** *(10s, metallic & glow)* | Disable photography `prompt_style` and `"3D render, CGI"` negatives first. |
| **High-fashion full-body couture & complex fabric motion** | **Ideogram 4.6 (JSON)** or **Qwen Image 2.1** | **MOSS-Image** | — |
| **Multi-object spatial layout, exact counting, gaze/attribute binding** | **MOSS-Image** *(12s)* or **Ideogram 4.6** | **Qwen Image 2.1** | Avoid **Z-Image Turbo** for exact counts (G8); keep Ideogram numeric counts concise (no parentheticals). |
| **High-throughput brainstorming & layout drafts** | **Z-Image Turbo** *(5.1s)* | **Krea 2** *(10s, 2K)* | Upgrade to Ideogram (JSON) / Qwen / MOSS once composition is locked. |

---

## Per-family profiles

### Krea 2 (`krea2`, Moody V8 INT8)
- **Role**: High-speed 2K photorealism, wildlife/VFX creature hero renders, tactile craft lighting, and unexpectedly strong 32-bit pixel art (`~10s` per 2K base).
- **Excels at**: Film-grade portraits (G1), wildlife telephoto (G17), interior architecture (G9), food macro (G10), stop-motion felt/clay lighting (G23), strict discrete pixel art (G20), photorealistic creature VFX on non-dragon subjects (M3 Xuanwu, M4 Zhuque, M5 Baihu), clean English brand logos (G16), crisp 2D cel outlines (G2).
- **Hard boundaries**:
  - **Chinese typography & multi-callout diagrams**: Fails consistently on multi-stroke Chinese characters (G3, G4, G5, G14, G18, G26) and multi-label technical/engraved text (G19, G25). Render clean text-free plates and composite copy downstream.
  - **Western cultural prior on Eastern dragons**: Forces Western bat wings onto Chinese dragons even with explicit `"wingless"` / `"no wings"` instructions (M1).
  - **Strict structural/spatial counting**: Prioritizes photographic composition over literal left-to-right ordering (G8) or exact multi-story floor counts (collapsed 3 Kyoto machiya floors into 2 in G24), and can tangle colliding hands in crowded group scenes (G27).

### Qwen Image 2.1 (`qwen_image`, official BF16 base)
- **Role**: Broadest artistic, cultural, and structural mastery across all 33 genres (ranked #1 or tied #1 in **18 of 33 genres**, zero cultural or anatomical failures).
- **Excels at**: B&W manga with Chinese dialogue (G3), anime key visuals (G2), Chinese e-commerce/posters/UI (G4, G5, G14), Song gongbi ink (G6), ukiyo-e woodblock (G22), museum oil painting (G12), watercolor (G13), AAA sci-fi concept art (G11), high-fashion motion (G15), 3D toys (G7), vector logos (G16), luxury watch macro (G19), character 3-view turnarounds (G21), stop-motion dioramas (G23), 3-story architectural cutaways (G24), Escher impossible spaces (G28), and culturally faithful wingless Eastern dragons (M1).
- **Hard boundaries**:
  - **Casual natural portraits & glistening food**: Flatter lighting and stiffer subject staging than Krea 2 / MOSS / Ideogram (G1, G10).
  - **Technical diagram leader-line routing**: Renders 100% accurate Chinese/English labels, yet can mis-route pointers to the wrong geological layer or duplicate a callout tag (G25, G26) — prefer Ideogram 4.6 JSON when pointer accuracy is critical.
  - **Latency at native 2K**: `~45s` per 2K image on H100 NVL. For production throughput, use Studio's default `1.5 MP + SeedVR2 + Blend` preset (`~16.3s` warm; see [Model native resolutions](model-resolutions.md)) unless dense small Chinese text requires native 2K pixels.

### MOSS-Image (`moss_image`, Moody V7.2 FP8)
- **Role**: Fastest all-rounder (`~11.8s` at `1440 × 1440`) combining cinema-grade photoreal textures, strong Eastern cultural priors (**#1 overall on photorealistic Chinese mythological beasts at 24.5/25**), zero-error Chinese typography, and reliable multi-person/spatial coherence.
- **Excels at**: Photorealistic Eastern mythological creatures (M1, M2, M3, M5), rainy CJK neon streets with coherent puddle reflections (G18), multi-person 8-hand candid interaction (G27), 3-story architectural cutaways (G24), ukiyo-e woodblock prints (G22), food macro (G10), interior architecture (G9), 3D vinyl toys (G7), exact spatial & counting constraints (G8), bilingual App UI (G14), Chinese e-commerce (G4), and strong runner-up technical diagrams (G25, G26).
- **Hard boundaries**:
  - **Photorealism bleed from Moody finetune**: On prompts demanding strict flat 2D stylization, monochrome ink, or discrete pixels, the Moody checkpoint pulls rendering back toward smooth painterly/3D realism (color cat in B&W manga G3, dark fur fox in G13, smooth painted pixel art G20, 3D-shaded character sheet G21).
  - **Lower default native resolution**: `2.0 MP` (`1440 × 1440`); pair with `SeedVR2 + Blend` or extrapolate up to `~3.0 MP` when printing fine detail.

### Ideogram 4.6 dev (`ideogram46`, official BF16 base)
- **Role**: Co-#1 flagship 2K generalist alongside Qwen Image 2.1 when fed its **native structured JSON caption** (`~33.4s` at 2K — ~25% faster than Qwen 2.1) and the **sole undisputed #1 for structured technical diagrams and bilingual scientific infographics with exact pointer alignment** (G25, G26).
- **Excels at** *(with native JSON)*: Exploded-view engineering blueprints (G25), bilingual scientific infographics with accurate layer pointers (G26), editorial portraits (G1), architecture (G9), food macro (G10), luxury logos (G16), Swiss bilingual posters (G5), luxury e-commerce (G4), couture fashion (G15), classical oil painting (G12), watercolor books (G13), AAA sci-fi concept art (G11), 3D vinyl toys (G7), literal hand-sculpted plasticine clay texture (G23), clean 2D animation model sheets (G21), and strict anatomical exclusion compliance (kept Chinese Loong wingless in M1).
- **Hard boundaries** *(confirmed even in native JSON)*:
  - **Plain-text under-utilization**: Sending raw prose (`magic_prompt = False`, `prompt_style = "off"`) leaves `0.5–1.0★` on the table across lighting, framing dynamism, and non-photographic medium fidelity (11 of 16 Round 1 genres visibly improved with native JSON at zero extra latency).
  - **Tiny / dense Chinese characters**: Headline Chinese copy, neon signs, and diagram callout labels (G4, G5, G18, G26) are 100% exact, while tiny dense characters in manga speech bubbles or mobile UI rows still slip by 1 character (G3 `"你在丁叨吗！"`, G14 `"紫仲线"`).
  - **Wild creature raw grit**: Slightly cleaner/more editorial finish than MOSS/Krea 2 on dramatic wildlife and dark mythological creature VFX (G17, M2, M4, M5).
  - **Counting phrasing**: Keep numeric counts plain (`"three bright green apples"`); redundant parentheticals like `"(count of 3, clearly countable)"` caused a count drift (`3 → 4`) in G8.

### Z-Image Turbo (`z_image`, official BF16 base)
- **Role**: Ultra-fast (`~5.1s` at `1536 × 1536`) ideation, layout exploration, lightweight bilingual drafts, and surprisingly authentic chunky pixel art.
- **Excels at**: Strict discrete isometric pixel art (G20, 4.5★), accurate short Chinese/English commercial copy and street signage (G4, G5, G16, G18), clean full-body anatomy (G15), and fast architectural/watercolor/diorama drafts (G9, G13, G23).
- **Hard boundaries**:
  - **Complex reasoning, diagrams & impossible geometry**: 6B capacity ceiling breaks on multi-object counting (G8), multi-callout engineering/scientific diagrams (G25, G26), 3-view costume consistency (G21), multi-story roofs (G24), and Escher spatial paradoxes (G28).
  - **Cultural & creature anatomy priors**: Forces Western bat wings onto Chinese dragons (M1) and fused Xuanwu's serpent tail directly into the tortoise shell ridge (M3).
  - **Strict style isolation & micro-detail**: Drifted into color on B&W manga (G3), dropped woodblock sumi keylines (G22), and rendered simpler lighting/textures than the larger families (G2, G6, G10, G17, G19).

---

## Ideogram 4.6 native JSON captioning

Ideogram 4.6 dev's DiT was trained on minified structured JSON captions (see
#256 and `backend/imago/models/ideogram46_magic_prompt.py`). Passing a native
JSON caption directly as `prompt` adds **zero latency** (`33.4s` vs. `33.1s`
plain text, avoiding the ~88s two-stage Magic Prompt LoRA overhead while also
supplying `style_description` and `color_palette`, which the LoRA omits):

```json
{
  "high_level_description": "<concise overall scene and intent>",
  "compositional_deconstruction": {
    "background": "<scene shell, backdrop, atmosphere>",
    "elements": [
      {"type": "obj", "desc": "<distinct subject or prop>"},
      {"type": "text", "text": "<exact verbatim characters>", "desc": "<typography and placement>"}
    ]
  },
  "style_description": {
    "aesthetics": "<medium-accurate visual treatment>",
    "lighting": "<directional lighting and contrast>",
    "photo": "<camera/lens — include ONLY for photographic genres>",
    "medium": "<photograph | 2D anime illustration | oil painting on canvas | flat 2D vector logo design | ...>",
    "color_palette": ["#HEX1", "#HEX2", "#HEX3", "#HEX4", "#HEX5"]
  }
}
```

Serialize with `json.dumps(..., ensure_ascii=False, separators=(",", ":"))` and
omit `"photo"` on non-photographic genres so the caption never injects camera
realism into 2D illustration, painting, UI, or flat vector work.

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
