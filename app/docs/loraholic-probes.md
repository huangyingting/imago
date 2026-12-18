# Loraholic Krea2 probe evidence

The installed Loraholic adapters are tested by direct Python inference against
`moodyKrea2Mix_v50BF16.safetensors`. The evidence is stored outside the source
tree because the generated images are large:

```text
/data/imago/media/evaluations/loraholic-probes-v1/
```

## Controlled comparison

Each adapter is loaded alone. Its comparison uses one purpose-specific prompt
and one seed for every panel:

1. documented negative endpoint
2. conservative negative interior value
3. adapter disabled at strength zero
4. conservative positive interior value
5. documented positive endpoint

Positive-only visual adapters use adapter-off, low, recommended, and high
panels instead. All images are 1024x1024 with the same BF16 checkpoint,
Euler/beta sampling, eight steps, and CFG 1. The test does not add the default
Atmospheric Photography adapter.

Prompts are designed around the adapter's stated purpose. Framing controls use
full-body studio compositions, facial controls use close neutral portraits,
size difference uses two adults on one floor plane, image controls use neutral
reference lighting, and adult anatomy controls use opt-in, purpose-specific
adult compositions where the target anatomy is directly visible. This avoids
judging an adapter from a scene where its target cannot be seen.

## Evidence layout

The probe evidence was organized by technical purpose:

- Human controls: Face & hair, Skin & appearance, Body proportions, Adult anatomy
- Image controls: Framing & composition, Lighting & color, Detail
- Styles: Photography, Realism & detail, Illustration, Effects, Adult concepts

The active Studio taxonomy instead groups human controls by applicability:
Global, Women, and Men. Generic appearance and anatomy controls verified for
both sexes are Global; sex-specific anatomy remains under Women or Men. Adult
detail is published as a Global image control. The older purpose labels below
identify the retained evidence groups, not the current UI subcategories.

Each adapter directory contains the raw strength images, `comparison.jpg`, and
`evidence.json`. The JSON records the exact prompt, seed, sampler, scheduler,
model, file SHA-256, strength, elapsed time, and pixel-difference metrics
against the adapter-off base. Root-level `manifest.json`, `groups.json`, and
`analysis-v2.json` provide the consolidated machine-readable record.
`group-overviews/` contains one overview sheet per logical group.
`recommendations.json` records conservative tested negative and positive
values. The same values are appended to the metadata-driven Studio guidance;
they do not replace the wider creator-documented slider endpoints.

The completed run contains 181 source renders, 37 per-adapter comparison
grids, and seven grouped overview grids. Every adapter has an adapter-off base
generated with the same prompt and seed as its nonzero panels.

Recommendations select a rendered interior value with a clear directional
effect. This deliberately avoids publishing an extreme endpoint as the normal
starting point even when one reviewed image remained coherent at that
endpoint. Positive-only styles retain their existing manifest default when it
is the conservative tested value.

## Conservative tested values

These are starting suggestions, not new slider limits. A control remains off
at zero until selected.

| Group | Adapter | Negative | Positive |
| --- | --- | ---: | ---: |
| Image controls / Detail | Detail | -2 | +2 |
| Image controls / Lighting & color | Light | -3 | +4 |
| Image controls / Lighting & color | Brightness | -3 | +3 |
| Image controls / Lighting & color | Color temperature | -2 | +2 |
| Image controls / Framing & composition | Zoom | -3 | +3 |
| Image controls / Framing & composition | Subject size difference | -3 | +5 |
| Human controls / Body proportions | Height | -2 | +2 |
| Human controls / Face & hair | Head size | -3 | +3 |
| Human controls / Face & hair | Hair length | -1.5 | +1.5 |
| Human controls / Skin & appearance | Age | -2 | +4 |
| Human controls / Skin & appearance | Skin tone | -2 | +3 |
| Human controls / Face & hair | Hair volume | -3 | +3 |
| Human controls / Skin & appearance | Asian / Caucasian | -3 | +2.5 |
| Human controls / Face & hair | Monolid | -2 | +2 |
| Human controls / Face & hair | Eyebrow | -1.5 | +2 |
| Human controls / Body proportions | Hip / ass volume | -2 | +3 |
| Human controls / Body proportions | Breast size | -3 | +4 |
| Human controls / Body proportions | Body weight | -5 | +5 |
| Human controls / Body proportions | Thigh gap | -1.5 | +3 |
| Human controls / Body proportions | Natural / augmented breast | -3 | +3 |
| Human controls / Adult anatomy | Areola size | -4 | +4 |
| Human controls / Adult anatomy | Labia minora | -2 | +3 |
| Image controls / Global | Adult detail | -1 | +2 |
| Human controls / Adult anatomy | Pubic hair | -1.5 | +2 |
| Human controls / Adult anatomy | Penis size | -2 | +4 |
| Human controls / Adult anatomy | Mons pubis | -3 | +3 |
| Human controls / Adult anatomy | Penis girth | -2 | +3 |
| Human controls / Adult anatomy | Nipple protrusion | -3 | +3 |
| Human controls / Adult anatomy | Genital color | -3 | +3 |
| Human controls / Adult anatomy | Flaccid / erection | -3 | +3 |
| Human controls / Adult anatomy | Penis length | -1.5 | +5 |
| Historical style (removed) | Realistic | -1 | +1.5 |
| Human controls / Skin & appearance | Skin detail | n/a | +1 |
| Styles / Effects | Wetness | -1 | +1 |
| Styles / Photography | Candid | n/a | +3 |
| Human controls / Adult anatomy | Anal helper | n/a | +1 |
| Human controls / Adult anatomy | Gaping anus | n/a | +1.5 |

The grids are evidence for a conservative operational recommendation, not a
claim that one seed captures every prompt interaction. Creator-documented
ranges remain in the metadata sidecars, while any narrower recommendation
derived from this run is labeled as local probe guidance.

Realistic was removed from the active catalog after a later same-seed overlap
suite. The suite's temporary winner, Adjust details and photorealism, was later
removed after continued use found no useful contribution. This row remains
only to identify the retained historical comparison.
