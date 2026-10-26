# Style and GirlsLike probe evidence

The public style and GirlsLike adapters were tested by direct Python inference
against `moodyKrea2Mix_v50BF16.safetensors`. Generated evidence is retained
outside the source tree:

```text
/data/krea2/media/evaluations/style-probes-v1/
/data/krea2/media/evaluations/lora-overlap-probes-v1/
/data/krea2/media/evaluations/girlslike-lokr-probes-v1/
/data/krea2/media/evaluations/voyespy-trigger-probes-v1/
```

Each case loads one adapter, renders all comparison panels with one prompt and
seed, then restores the exact BF16 target weights before loading the next
adapter. The manifests record prompts, seeds, adapter hashes, sampling settings,
patched target counts, timings, and image-difference metrics.

## Styles

The original style probe covered 10 candidates and produced 10 comparison
grids. The current catalog retains seven of them. Styles use Euler/beta at
eight steps unless creator guidance specifies otherwise:

- Illustrator uses Heun++ 2 with SGM Uniform at 10 steps.
- Mystic XXX uses Euler/beta at 12 steps.

Automated review chose only values rendered in each comparison. A recommendation
of zero means the tested nonzero settings did not improve that prompt enough to
justify their degradation; it does not mean the file failed to load.

| Style | Conservative tested value |
| --- | ---: |
| Atmospheric photography | +0.5 |
| Cinematic photography V3 | +0.8 |
| Commercial photography | +0.6 |
| Midjourney Chinese Aesthetics | +0.8 |
| RedBook portrait V2 | +0.5 |
| Detailer | -1 |
| Illustrator V2 | +0.5 |
| Mystic XXX V3 | +0.5 |
| Voyespy epoch 16 | +0.5 |
| Realistic | 0 |
| Wetness | 0 |
| Candid beta | +3 |

Detailer and Realistic are retained in this table as historical probe results,
but were removed from the active catalog after the dedicated overlap suite.
That suite also tested Adjust details and photorealism at fixed seeds for CGI
correction, general scene detail, and natural skin texture. It was later
removed after continued use showed no useful contribution. Detail and Skin
detail remain active because they provide distinct bidirectional image control
and targeted human skin control rather than another general realism style.

Voyespy also has a dedicated follow-up suite. It compares adapter-off, `0.5`,
`1.0`, and `1.5` independently for each of the nine complete creator-provided
trigger phrases. All nine concepts produced a visible effect and the review
selected `1.0` for every concept. The phrases are never combined.

## GirlsLike characters

All 66 character adapters have a portrait grid and a full-body grid, for 132
comparison grids total. Every grid compares adapter-off with `0.8`, `1.0`,
`1.2`, and `1.5` at 1024x1024 using Euler/beta, eight steps, and fixed prompts
and seeds within the comparison.

The automated review favored `1.0` for 59 characters and the more conservative
`0.8` for Chen Duling, Fan Bingbing, Jiang Peiyao, Liu Shishi, Liu Yifei,
Song Yi, and Sun Zhenni. Because no external identity reference was used, this
review measures face and body stability rather than claiming identity accuracy.
Studio retains the creator's showcased `1.0` default.

Grid labels use Noto Sans CJK so both Romanized and Chinese names remain
readable. `group-overviews/` contains 14 paged character overview sheets:
seven portrait pages and seven full-body pages.

## Seven Civitai candidates, 2026-09-26

These exact Krea 2 releases were evaluated before a separate publication
decision. Their downloaded files were SHA-256 checked against the official
version API and validated against the installed Krea2 checkpoint's tensor
targets and shapes. D2R Cinematic, Poppet, Filament Art, and Timboris are now
published in the one-level `loras/styles/` collection with conservative
defaults and source metadata. Leena, Nikki, and zjourney weights were deleted;
their evaluation reports, renders, and issues remain as historical evidence.

The suite uses `moodyKrea2Mix_v50BF16.safetensors`, Qwen VAE, 1024x1024,
`er_sde` / `simple`, eight steps, CFG 1, and seeds `31415926` and `27182818`.
Every adapter has three purpose-specific cases, each repeated at two seeds
with adapter-off and three active strengths: 168 completed renders. The complete
trigger-prefixed prompt is identical across the four strengths, including the
adapter-off baseline. This measures the adapter's incremental effect rather
than confounding its weights with a changed prompt.

| Candidate / exact version | Capability and cases | Active strengths | Trigger handling |
| --- | --- | --- | --- |
| [Leena Cindertrap OC / 3361100](https://civitai.com/api/download/models/3361100?fileId=3248837) | Fictional identity consistency: clothed studio portrait, clothed environmental full-body view, artistic figure study; check red hair, green eyes and freckles without specifying those features in the prompt | `0.6`, `1.0`, `1.4` | `l33na`, with the creator's photographic prefix |
| [Wychwood Park Nikki / 3361134](https://civitai.com/api/download/models/3361134?fileId=3248870) | Fictional adult identity consistency across studio knitwear, outdoor tailored clothing and an artistic figure study | `0.6`, `1.0`, `1.4` | `wpnikki` |
| [zjourney Krea / 3094755](https://civitai.com/api/download/models/3094755?fileId=2974302) | Photographic grounding of fantasy: clothed archivist in a stone library, artistic figure study, misty ruined gateway; inspect skin degradation as well as environmental materials | `0.8`, `1.1`, `1.4` | No trigger required; use the Krea2-specific published range, not the different Qwen/Ideogram ranges |
| [D2R Cinematic CGI / 3346125](https://civitai.com/api/download/models/3346125?fileId=3233056) | Cinematic CGI: clothed guard, artistic figure study, layered cathedral interior; inspect edge readability, foreground depth and deliberately compressed tonal ranges | `0.6`, `1.0`, `1.4` | Preserve the complete creator-provided cinematic trigger phrase |
| [Poppet / 3358527](https://civitai.com/api/download/models/3358527?fileId=3246158) | Stylized 3D: mature clothed portrait, mature clothed full-body view, mechanical songbird; inspect silhouette and material coherence | `0.8`, `0.9`, `1.0` | Joint `winx, poppet, stylized 3d render` prefix follows the creator's instructions |
| [Filament Art / 3341719](https://civitai.com/api/download/models/3341719?fileId=3230253) | Interwoven-fiber transformation: clothed portrait, artistic figure study, fox sculpture; inspect strand structure and retention of recognizable forms | `0.6`, `1.0`, `1.4` | `filament` |
| [Timboris / 3359643](https://civitai.com/api/download/models/3359643?fileId=3247304) | Hand-finished matte surfaces: cable-knit portrait, artistic figure study, ceramic/wool/timber still life; distinguish intentional matte stylization from loss of material texture | `1.0`, `1.2`, `1.5` | No trigger; `1.2` is the publisher's starting recommendation |

Human prompts specify fictional adults aged 35-45. Unclothed cases are
non-sexual fine-art rear/three-quarter figure studies without visible genitalia.
Poppet's youth-associated style references warrant clothed-only human cases;
its third case is nonhuman. Character findings concern internal consistency,
not fidelity to a real person or a reference identity.

All enhancement stages, anatomy retries, visual guidance and other LoRAs are
disabled. In particular, no DLSS, upscaler, cleanup, light/color-fix adapter or
detailer is used to conceal or modify the target effect. Rendering uses the
existing serialized service queue, not a competing GPU process or a service
restart. Queue wait is separate from recorded job execution time.

Evidence is retained outside Git under
`/data/krea2/media/evaluations/civitai-seven-20260926/`. `assets.json` records the
exact sources, hashes, tensor counts and capability definitions; `plan.json`
contains all immutable requests and fingerprints; `renders.json` maps those
requests to service jobs and original images. Raw images are in Studio under
`probes/civitai-seven-20260926/`. Pixel differences against the baseline are
change measurements, not quality scores.

### Results and limitations

All seven files passed loading and all 168 jobs completed. The embedded image
manifests were checked against the exact planned checkpoint, LoRA stack, prompt,
seed, dimensions and sampling settings; every enhancement stage remained off.
The two repeated no-trigger figure baselines shared by zjourney and Timboris
were pixel-identical at their matching seeds after intervening adapter changes.
The total recorded job time was 526.336 seconds, including saving but excluding
queue wait. This is a 1024-pixel probe, not a 2048-to-4096 production benchmark.

| Candidate | Starting point from this probe | Observation |
| --- | --- | --- |
| Leena | `1.0`, or `0.6` for a gentler effect | Distinct, repeatable red-haired identity. `1.4` overrode intended clothing in both environmental seeds and changed framing; do not make it an unattended default. |
| Nikki | No reliable general clothed-portrait default | All six active sweater portraits failed the opaque-clothing requirement, including at `0.6`. Facial/body changes are visible, but this is a wardrobe-adherence problem, not a loading failure. |
| zjourney | `0.8` | Subtle on the already-realistic checkpoint; useful as an optional fantasy treatment. Higher strength commonly darkens the image, changes framing or warms skin. No universal portrait-quality improvement was established. |
| D2R Cinematic | `0.6`; `1.0` for stronger CGI | Distinct cinematic surfaces, lighting and environmental depth. `1.4` strongly changes character design and tonal treatment; compressed shadows are partly intentional. |
| Poppet | `0.8` | Coherent stylized 3D output; `0.9-1.0` produce smaller incremental differences. Faces remain youthful-looking despite mature-age wording, including in the trigger-prefixed baseline; human use was tested clothed-only. |
| Filament | `1.0` partial effect; `1.4` strong transformation | The clearest strand-built transformation appears at `1.4`, with recognizable faces and animal silhouettes. `0.6` is weak. This is an artistic effect, not a realism enhancer. |
| Timboris | `1.0` for figures; `1.2` for material scenes | Distinct handmade matte treatment with readable knit and timber. It also changes faces, objects and scene contents; stronger values can introduce clothing into the unclothed figure case. `1.5` is not a conservative default. |

These are manually reviewed starting points selected from rendered values, not
automatic production defaults or statistically broad rankings. The seven
comparison sheets contain all 168 panels; `comparison.html`, `metrics.json`,
`review.json` and `verification.json` accompany the original evidence.
`probe.py` and `audit.py` retain the exact resumable runner and manifest verifier.

Some adapter-off clothing prompts also failed, most noticeably the Nikki
sweater and Filament jacket cases. Those failures must not all be attributed
to the LoRA. Nikki nevertheless failed all six active sweater panels, compared
with one of two adapter-off sweater panels. Trigger-prefixed adapter-off
results also already carry considerable Poppet/D2R styling, so the comparison
measures the additional contribution of the weights, not the total effect of
the prompt plus adapter.

No weights or generated images are committed to Git, and no Style Reference
compatibility is asserted for the four published styles. Their catalog items
are not assigned a Compare profile, so Compare offers Quick loadability only
until an appropriate capability contract is written. Poppet is for clothed
human subjects or nonhuman scenes only; its youthful-looking faces make nude
or adult-content use inappropriate. Filament and Timboris require attribution
to Wackiii and shakir_abdo, respectively. Filament also forbids derivative
models. Publication in this local catalog does not grant redistribution
rights beyond each exact Civitai release's terms.

## Wanimal Style, 2026-09-27

[Wanimal Style v1 / 3363697](https://civitai.com/models/2968565?modelVersionId=3363697)
was evaluated in matched-seed adapter-off comparisons before publication. The
file SHA-256 is
`e40c39a41a0ad023d30247a8dbd4a9608f2d29ccf7a95154ce72def258a11a55`;
its 792 tensors passed Krea2 checkpoint-target and shape validation.

The first suite used a low-light clothed portrait, a clothed theatre-stage
scene, and an empty crystal-curtain corridor. A mature follow-up used clearly
adult fictional subjects in a nude-art study and a consensual, non-explicit
boudoir scene. Both suites compared adapter off with strengths `0.6`, `1.0`,
and `1.4` at seeds `31415926` and `27182818`, using the same 1024x1024,
eight-step `er_sde` / `simple` base-only settings as the other Civitai probes.
All 40 renders and their embedded manifests were verified.

The adapter consistently adds blue-black shadows, warm practical lights,
polished dark interiors, stronger subject separation, and low-light editorial
photography. Strength `0.6` is the conservative choice. The published default
is `1.0` as requested, producing a clearly stronger style, but it can change
faces, clothing, poses and composition. In both mature paired scenes, strengths
`1.0` and `1.4` changed the requested mixed-gender couple into two women and
increased nudity. The catalog therefore marks the item sensitive, documents its
adult/nude-art bias, and recommends `0.6-1.0`; `1.4` is not a preservation-safe
default.

Evidence and resumable runners remain outside Git under
`/data/krea2/media/evaluations/wanimal-style-3363697/`. The complete report and
comparison images are published in [#165](https://github.com/huangyingting/imago/issues/165).

## Wanimal and Luna Atlantis, 2026-10-26

The requested Wanimal release was already installed and catalogued. Its full
SHA-256 matched version `3363697`, file `3251520`, so it was re-probed without
duplicating its catalog entry or changing its existing default of `1.0`.

[Luna Atlantis Photography v1 for Krea 2 / 3344795](https://civitai.com/models/2953070?modelVersionId=3344795)
is newly published in `loras/styles/`. File `3231676`,
`luna_photography_style_waxa_c1-st8000.safetensors`, contains 528 tensors and
passed target/shape checks against the installed Krea2 checkpoint. The download
is 234,680,648 bytes and its full SHA-256 is
`8e6f94f1092d46becdb5a7d7e3da7335a1d5d49323d265b3379a65b416e947b1`.
This is the requested Krea 2 release, not the separate MOSS or Qwen adapter.
The complete trained phrase is
`luna_atlantis, a photography by luna_atlantis`; it is one required trigger,
not two alternative triggers. The publisher permits commercial image use and
does not require attribution.

The follow-up suite compares a daylight window portrait, an evening hotel
portrait, and an empty sunlit room. Human prompts specify fictional adults
aged 40 and opaque clothing. Each case uses seeds `31415926` and `27182818`,
with adapter-off and three nonzero strengths:

| Adapter | Active strengths | Publication decision |
| --- | --- | --- |
| Wanimal Style | `0.6`, `1.0`, `1.4` | Retain default `1.0` and recommended `0.6-1.0`; existing sensitive-content and composition-drift warnings remain applicable. |
| Luna Atlantis | `0.4`, `0.7`, `1.0` | Default `0.4`, recommended `0.4-0.7`, full range `0-1.0`; stronger values are not wardrobe- or identity-preserving. |

All 48 renders completed through the serialized service queue using
`moodyKrea2Mix_v50BF16.safetensors`, Qwen VAE, 1024x1024, eight steps,
`er_sde` / `simple`, and CFG 1. Other LoRAs and all enhancement stages were
disabled. The complete Luna trigger-prefixed prompt is identical between its
adapter-off baseline and active panels. Embedded manifests verify the exact
checkpoint, adapter stack, prompt, seed, sampling settings, and disabled
finishing stages. Total recorded execution time was 296.769 seconds, excluding
queue wait.

Wanimal again showed stronger cool shadows and editorial subject separation,
along with changes to faces, hair, clothing, and framing. Luna adds soft
photographic light and changes portrait mood and interior arrangement. Its
`0.4` panels are the gentler starting point. At `0.7-1.0`, the evening portrait
sometimes changed an opaque dress into sheer lace; `1.0` also substantially
changed faces and poses in the window portraits. Some adapter-off baselines
already failed the fully buttoned or opaque clothing requirement, so not every
wardrobe failure is attributable to the adapter. Neither model should be
treated as a fidelity-preserving enhancement.

Evidence is retained under
`/data/krea2/media/evaluations/wanimal-luna-20261026/`: exact asset hashes,
requests, service job IDs, original images, two comparison sheets, pixel
differences, and `verification.json`. The resumable runner is `probe.py`.
Service outputs use the gallery-excluded comparison run
`0c0fe430802e357ff99ae1ec2662740b`; evidence copies remain outside the catalog.
Pixel differences measure change, not image quality. These two-seed,
three-scene findings are conservative starting guidance rather than a broad
quality ranking. No Style Reference compatibility is asserted for Luna.
