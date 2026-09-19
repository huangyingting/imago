# Style and GirlsLike probe evidence

The public style and GirlsLike adapters were tested by direct Python inference
against `moodyKrea2Mix_v50BF16.safetensors`. Generated evidence is retained
outside the source tree:

```text
/data/krea2/probe-output/style-probes-v1/
/data/krea2/probe-output/lora-overlap-probes-v1/
/data/krea2/probe-output/girlslike-lokr-probes-v1/
/data/krea2/probe-output/voyespy-trigger-probes-v1/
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
