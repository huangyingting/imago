# Loraholic Krea2 controls

This document records the provenance and creator guidance for the Loraholic
controls installed under `/data/ComfyUI/models/loras/human-controls` and
`/data/ComfyUI/models/loras/image-controls`. The runtime
`.imago-collection.json` contains only operational UI configuration.
`.imago-metadata.json` is the machine-readable source for concise numerical
Studio hints, trigger words, source links, and file identity. This document is
the human-readable reference for the longer provenance and audit facts.

The local files were matched to their Civitai releases by full SHA-256 on
2026-09-07. Every release declares Krea 2 as its base model and has no
model-specific trigger token; Eyebrow records the creator's request to include
the ordinary word `eyebrow` in the prompt. A slider value of zero is neutral
and omits the adapter from the render stack.

The source audit covered the latest Krea2 model-file release from all 37
Loraholic LoRA model cards visible through the Civitai API: 34 controls here
and three evaluated visual adapters. The active catalog retains Wetness and
Candid under `styles/`; Realistic was removed after a controlled overlap
comparison. Its temporary comparison winner, Adjust details and photorealism,
was also removed after continued use found no useful contribution. No
superseded Breast Size, Ass and Thighs, Penis Size, Skin Tone, or Weight file is
retained.

## Configured ranges

The top-level folders separate human and image controls. Studio groups human
controls by applicability:

- **Global:** Age, Asian / Caucasian, Body weight, Genital color, Head size,
  Height, Monolid, and Skin detail.
- **Women:** Anal helper, Areola size, Breast size, Eyebrow, Gaping anus, Hair
  length, Hair volume, Hip / ass volume, Labia minora, Mons pubis, Natural /
  augmented breast, Nipple protrusion, Pubic hair, Skin tone, and Thigh gap.
- **Men:** Flaccid / erection, Penis girth, Penis length, and Penis size.

These categories follow the publisher's descriptions and exact-version prompt
metadata rather than the sex shown in a single showcase image. Gaping anus
stays under Women because the publisher explicitly says its training dataset
contains only women. Controls whose function appears generic but whose
publisher materials contain only female examples also stay there until direct
cross-sex evidence is available. Adult detail remains a Global image control
because its effect applies across the adult scene and may alter pose and
camera angle. The reference tables below retain purpose-oriented headings so
related source guidance stays easy to audit.

Each operational manifest item records both a probe-derived recommended range
and the full range listed below. Studio opens the recommended range in green;
the category-level **Extreme range** switch unlocks the full range and marks its
outer segments in amber. Human and Image sliders use 0.1 increments.

### Image controls / Global

| Control | Local file | Studio range | Creator guidance and source |
| --- | --- | ---: | --- |
| Adult detail | `loraholic-nsfw-helper-slider__v1.0.0.safetensors` | -1 to +5 | Values above +2.5 increasingly affect pose and camera angle. [Release 3130045](https://civitai.com/models/2779347?modelVersionId=3130045) |

### Image controls / Detail and Lighting & color

| Control | Local file | Studio range | Creator guidance and source |
| --- | --- | ---: | --- |
| Detail | `loraholic-detail-slider__v1.0.0.safetensors` | -4 to +4 | Use -4 to +4 for detailed scenes or short prompts. Simple portraits may tolerate -6 to +6. [Release 3121642](https://civitai.com/models/2772451?modelVersionId=3121642) |
| Light | `loraholic-light__v1.0.0.safetensors` | -5 to +8 | Primarily changes darker scene areas; the local probe found negative brighter and positive darker. [Release 3110877](https://civitai.com/models/2764018?modelVersionId=3110877) |
| Brightness | `loraholic-brightness__v1.0.0.safetensors` | -5 to +5 | Reversed polarity: negative is brighter and positive is darker. [Release 3111088](https://civitai.com/models/2764196?modelVersionId=3111088) |
| Color temperature | `loraholic-color-temperature__v1.0.0.safetensors` | -3 to +3 | Polarity is unpublished; the local probe found negative cooler and positive warmer. [Release 3107144](https://civitai.com/models/2760910?modelVersionId=3107144) |

### Image controls / Framing & composition

| Control | Local file | Studio range | Creator guidance and source |
| --- | --- | ---: | --- |
| Zoom | `loraholic-zoom__v1.0.0.safetensors` | -5 to +5 | Negative moves closer; positive widens the framing. [Release 3153611](https://civitai.com/models/2717832?modelVersionId=3153611) |
| Subject size difference | `loraholic-size-difference__v1.0.0.safetensors` | -5 to +9 | Positive generally enlarges the male subject relative to the female subject. [Release 3111923](https://civitai.com/models/2764837?modelVersionId=3111923) |
| Height | `loraholic-height__v1.0.0.safetensors` | -4 to +3 | Positive values above about +2.5 may masculinize women. [Release 3111503](https://civitai.com/models/2554542?modelVersionId=3111503) |
| Head size | `loraholic-head-size__v1.0.0.safetensors` | -6 to +6 | Realistic range; the creator also demonstrates deliberately comical values up to +/-20. [Release 3138325](https://civitai.com/models/2785479?modelVersionId=3138325) |

### Human controls / Face & hair and Skin & appearance

| Control | Local file | Studio range | Creator guidance and source |
| --- | --- | ---: | --- |
| Hair length | `loraholic-hair-length__v1.0.0.safetensors` | -2.5 to +2.5 | Stable range; values outside it may affect non-hair objects. [Release 3104273](https://civitai.com/models/2542224?modelVersionId=3104273) |
| Age | `loraholic-age__v1.0.0.safetensors` | -3 to +8 | Negative reduces perceived age and positive increases it; use adult-only prompts. [Release 3067659](https://civitai.com/models/2533032?modelVersionId=3067659) |
| Skin tone v2 | `loraholic-skin-tone__v2.0.0.safetensors` | -3 to +5 | Direction is inferred from the creator's comparison images. [Release 3187970](https://civitai.com/models/2540631?modelVersionId=3187970) |
| Hair volume | `loraholic-hair-volume__v1.0.0.safetensors` | -5 to +5 | Large positive values increasingly introduce fine curls. [Release 3152350](https://civitai.com/models/2541071?modelVersionId=3152350) |
| Asian / Caucasian | `loraholic-ethnicity__v1.0.0.safetensors` | -5 to +4 | The local probe found negative toward Asian appearance and positive toward Caucasian appearance. [Release 3068969](https://civitai.com/models/2729984?modelVersionId=3068969) |
| Monolid | `loraholic-monolid__v1.0.0.safetensors` | -4 to +4 | May affect every visible subject in a multi-person image. [Release 3068870](https://civitai.com/models/2729907?modelVersionId=3068870) |
| Eyebrow | `loraholic-eyebrow__v1.0.0.safetensors` | -2 to +3 | Include `eyebrow` or a similar concept in the prompt. [Release 3137806](https://civitai.com/models/2785065?modelVersionId=3137806) |
| Skin detail | `loraholic-skin-detail__v1.0.0.safetensors` | 0 to +3.5 | Use moderate positive values for natural skin texture; the local probe recommends +1. [Release 3097834](https://civitai.com/models/2682644?modelVersionId=3097834) |

### Human controls / Body proportions

| Control | Local file | Studio range | Creator guidance and source |
| --- | --- | ---: | --- |
| Hip / ass volume v2 | `loraholic-ass__v2.0.0.safetensors` | -4 to +6 | Latest ass-only v2 release. [Release 3207249](https://civitai.com/models/2554616?modelVersionId=3207249) |
| Breast size v2 | `loraholic-breast-size__v2.0.0.safetensors` | -5 to +8 | Use -5 to +5 unclothed; values up to +8 are documented for clothed subjects. [Release 3131773](https://civitai.com/models/2540187?modelVersionId=3131773) |
| Body weight v2 | `loraholic-weight__v2.0.0.safetensors` | -10 to +10 | Full creator-documented skinny-to-fat range; interior values are more conservative. [Release 3073386](https://civitai.com/models/2554553?modelVersionId=3073386) |
| Thigh gap | `loraholic-thigh-gap__v1.0.0.safetensors` | -2 to +5 | Stable range; values above +10 produce extreme gaps. [Release 3147851](https://civitai.com/models/2793083?modelVersionId=3147851) |
| Natural / augmented breast | `loraholic-real-fake-breast__v1.0.0.safetensors` | -5 to +5 | The local same-seed probe found negative values more natural and positive values more augmented. [Release 3192618](https://civitai.com/models/2554586?modelVersionId=3192618) |

### Human controls / Adult anatomy

| Control | Local file | Studio range | Creator guidance and source |
| --- | --- | ---: | --- |
| Areola size | `loraholic-areola-size__v1.0.0.safetensors` | -10 to +10 | Full creator-documented range. [Release 3120387](https://civitai.com/models/2554618?modelVersionId=3120387) |
| Labia minora | `loraholic-labia-minora__v1.0.0.safetensors` | -4 to +6 | Stable range. The stated maximum is -6 to +10, but positive values are potent. [Release 3170393](https://civitai.com/models/2811308?modelVersionId=3170393) |
| Pubic hair | `loraholic-pubes__v1.0.0.safetensors` | -2 to +5 | Use -2 to +2 with `pubic hair`; without it the creator documents values up to +5. [Release 3136749](https://civitai.com/models/2617090?modelVersionId=3136749) |
| Penis size v2 | `loraholic-penis-size__v2.0.0.safetensors` | -4 to +8 | Stable range; extreme positive values up to +20 are intentionally not exposed. [Release 3154138](https://civitai.com/models/2687793?modelVersionId=3154138) |
| Mons pubis | `loraholic-mons-pubis__v1.0.0.safetensors` | -5 to +6 | Potency varies with the prompt and other anatomy adapters. [Release 3168548](https://civitai.com/models/2809785?modelVersionId=3168548) |
| Penis girth | `loraholic-penis-girth__v1.0.0.safetensors` | -4 to +6 | Intended to combine with size or anatomy adapters. [Release 3142123](https://civitai.com/models/2788500?modelVersionId=3142123) |
| Nipple protrusion | `loraholic-protruding-nipples__v1.0.0.safetensors` | -5 to +5 | May conflict with Areola Size. [Release 3191856](https://civitai.com/models/2554559?modelVersionId=3191856) |
| Genital color | `loraholic-genital-color__v1.0.0.safetensors` | -5 to +6 | The local same-seed probe found negative values reduce color intensity and positive values increase it. [Release 3188207](https://civitai.com/models/2825933?modelVersionId=3188207) |
| Flaccid / erection | `loraholic-flaccid-erection__v1.0.0.safetensors` | -6 to +6 | Sign direction is inferred from the adapter naming and comparisons. [Release 3196123](https://civitai.com/models/2832299?modelVersionId=3196123) |
| Penis length | `loraholic-penis-length__v1.0.0.safetensors` | -2 to +10 | Primarily changes length rather than girth. [Release 3158148](https://civitai.com/models/2801352?modelVersionId=3158148) |
| Anal helper | `loraholic-anal-helper__v1.0.0.safetensors` | 0 to +2 | Weak placement control intended for combination; no official range is published. [Release 3105253](https://civitai.com/models/2759414?modelVersionId=3105253) |
| Gaping anus | `loraholic-gaping-anus__v1.0.0.safetensors` | 0 to +1.8 | Prefer the natural-language phrase `gaping anus`; meaningful published strengths begin around +1. [Release 3079720](https://civitai.com/models/2738669?modelVersionId=3079720) |

The full ranges prefer the creator's stable range when a wider maximum is also
documented. The operational manifests separately define the conservative
recommended range that Studio opens by default.

## Verified file identity

| Local file | Official Civitai file | SHA-256 |
| --- | --- | --- |
| `loraholic-areola-size__v1.0.0.safetensors` | `areola_size_krea2_loraholic.safetensors` | `894ddeb7e2eb2ed13beb848dade508b4dca53854f9e90c59173a9d6a275f4547` |
| `loraholic-ass__v2.0.0.safetensors` | `ass_v2_krea2_loraholic.safetensors` | `06be93ed343ba85622819f931015c9c6910034cef81208c308fba03590e7ae42` |
| `loraholic-breast-size__v2.0.0.safetensors` | `breast_size_v2_krea2_loraholic.safetensors` | `24c2acd5d3bf88920a084984099928c85ed17c985d914b8ceb19a1731aafd07f` |
| `loraholic-detail-slider__v1.0.0.safetensors` | `detail_slider_krea2_loraholic.safetensors` | `0a2f68b45d4eba11b47e6381bf44446d561e70510cbdd6454365304c0881aa3b` |
| `loraholic-hair-length__v1.0.0.safetensors` | `hair_length_krea2_loraholic.safetensors` | `da9b8202fbb09bfe1a4adbb31e505abfa45aafb1410e9d3caf0491f41f296870` |
| `loraholic-labia-minora__v1.0.0.safetensors` | `labia_minora_krea2_loraholic.safetensors` | `99f04c0c10c4127048206b98e085e47b93de4f62767af164542f650e03fe6733` |
| `loraholic-light__v1.0.0.safetensors` | `light_krea2_loraholic.safetensors` | `06b87c2c7d5a42edf76af64e646145a88efd611c262f41220fbbed9a96dc5e97` |
| `loraholic-nsfw-helper-slider__v1.0.0.safetensors` | `nsfw_helper_slider_loraholic.safetensors` | `0278852130a587a6001a904a890474e3b5c04fcd715c0be62870d2eb2b2279c9` |
| `loraholic-pubes__v1.0.0.safetensors` | `pubes_krea2_loraholic.safetensors` | `9b3ae35dbe27b5fb2b241fa525594d79c399d078094afd8041e818ef932c3c26` |
| `loraholic-age__v1.0.0.safetensors` | `age_krea2_loraholic.safetensors` | `43fb1a7dc734f99df01add68c15a1bddb9bfdbca0a8773afa9b4968c03f60a9c` |
| `loraholic-skin-tone__v2.0.0.safetensors` | `skintone_v2_krea2_loraholic.safetensors` | `2b7c6f43bcaeb3ec1c58b72a69d4fa756149cb27469c81f55d0dbfb46342931b` |
| `loraholic-weight__v2.0.0.safetensors` | `skinny_fat_v2_loraholic.safetensors` | `1c46848e5320cd8d3158512e6b4ab3c8ab66cee67f3279013aec4a382041d90a` |
| `loraholic-zoom__v1.0.0.safetensors` | `zoom_krea2_loraholic.safetensors` | `65404882e6c41d23219bac2894a0916d4b02fd61d6a16ff25174258ca1f6f1dc` |
| `loraholic-size-difference__v1.0.0.safetensors` | `size_diff_krea2_loraholic.safetensors` | `9b238c96da977b6f9c44e164d2a57c108858ef3a6e21003742ff59a68e6a11cc` |
| `loraholic-height__v1.0.0.safetensors` | `height_krea2_loraholic.safetensors` | `44e7763466e3fa69ed104deb127d421183a00b1ac89ba8821beade6a9992ea4a` |
| `loraholic-hair-volume__v1.0.0.safetensors` | `hair_volume_krea2_loraholic.safetensors` | `2ebabb692ad072353f71cabf4b1385efa5fd2a60daecfcd41cb60c87cc6306cb` |
| `loraholic-ethnicity__v1.0.0.safetensors` | `ethnicity_krea2_loraholic.safetensors` | `ee25813b85fa62c670f61a0cea3b5661c4f921f56708fa39136931a162e7aabd` |
| `loraholic-brightness__v1.0.0.safetensors` | `brightness_krea2_loraholic.safetensors` | `87d7bfd546db8b040f39d50fbcc13c1cd6e2431a0ef2312c00673404a7bfab17` |
| `loraholic-thigh-gap__v1.0.0.safetensors` | `thigh_gap_krea2_loraholic.safetensors` | `f2b67aff7583375cacd4f45d23edf9b485d485981241d33bc3287d09925f0b83` |
| `loraholic-color-temperature__v1.0.0.safetensors` | `color_temp_krea2_loraholic.safetensors` | `f3e652386c4bd22ba4f91012854a110c204e8729f34ec0f1dab409a4a78eaf34` |
| `loraholic-monolid__v1.0.0.safetensors` | `monolid_krea2_loraholic.safetensors` | `07c510f78317291cc08cfa4dff0321edf8e29388ec7ed457bcd51d32655e3d32` |
| `loraholic-head-size__v1.0.0.safetensors` | `head_size_krea2_loraholic.safetensors` | `177e12275c881fec9a4aa3bf6b8592ef0e6e7f201d942db0537a3f176744ffd1` |
| `loraholic-eyebrow__v1.0.0.safetensors` | `eyebrow_krea2_loraholic.safetensors` | `891aa525e5e97bcde6a14b121eb26e21ba970cd3e3faa5774267f0aae8471ff4` |
| `loraholic-penis-size__v2.0.0.safetensors` | `penis_size_krea2_v2_loraholic.safetensors` | `6157e05063b89e091b1d2e6bff3ade235658bb8231eb5b80047b79e5b05ce949` |
| `loraholic-real-fake-breast__v1.0.0.safetensors` | `breast_fake_real_krea2_loraholic.safetensors` | `348108a717193a6846d053cbd26368b5b0d37be6aa72af57ff62a428f37d25fc` |
| `loraholic-mons-pubis__v1.0.0.safetensors` | `mons_pubis_krea2_loraholic.safetensors` | `e9f36e046f8eb44cdff693716a97e098d8814caf5e6330792cbb1613608160a0` |
| `loraholic-penis-girth__v1.0.0.safetensors` | `penis_girth_krea2_loraholic.safetensors` | `ef5139b749e1a30e2d6869dd26d8287a8f3d7e615c750ad34154c24c8edd6f34` |
| `loraholic-protruding-nipples__v1.0.0.safetensors` | `nipples_protruding_krea2_loraholic.safetensors` | `395312cd80224462b051df9be2d2c9ba95e9d388d60f6ef7dcd073db9418b10b` |
| `loraholic-genital-color__v1.0.0.safetensors` | `genital_color_krea2_loraholic.safetensors` | `4c857a0de0a692e42947c742722537e4baca31a102093d6d7336463b39beb9b5` |
| `loraholic-flaccid-erection__v1.0.0.safetensors` | `flaccid_erect_krea2_loraholic.safetensors` | `a571425892382b32879326f121aa2ee7a0b52116275a17341062f53f3b82a33c` |
| `loraholic-penis-length__v1.0.0.safetensors` | `penis_length_krea2_loraholic.safetensors` | `9cd30faa5205db5bcde02d81788cc4e08decc0959f5b59d41e242026eb90f9fb` |
| `loraholic-anal-helper__v1.0.0.safetensors` | `anal_helper_krea2_loraholic.safetensors` | `d311f0c556617d45ff29e604794ebe235d5adec7c2a9e2d8fec0119434b13d85` |
| `loraholic-gaping-anus__v1.0.0.safetensors` | `gape_kear2_loraholic.safetensors` | `ddc29e8ba0e7c9b51ce7fcfd23da35b56e53689bd1b3c8e141cc00dd616b3a89` |
| `loraholic-skin-detail__v1.0.0.safetensors` | `skindetails_krea2_loraholic.safetensors` | `9c8537c435fade7e2251c817d5d66512af0203a1496161a4d9e65af05874148b` |

The two retained Loraholic visual adapters live in `styles/` rather than this
control table: Wetness and Candid. Realistic's source record and generated
comparison remain in the probe evidence as historical audit material.
Their release identities and guidance are recorded in
`styles/.imago-metadata.json` and summarized in
[LoRA metadata](lora-metadata.md).
