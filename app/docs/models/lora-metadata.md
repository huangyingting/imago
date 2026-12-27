# LoRA metadata sidecars

Imago separates LoRA behavior, descriptive metadata, and evaluation:

- `.imago-collection.json` controls selection mode, labels, categories,
  default visibility, suggested and full slider bounds, and defaults.
- `.imago-metadata.json` records trigger words, concise numerical-effect
  guidance, and source identity.
- `.imago-evaluation.json` assigns evaluation profiles and adapter-specific
  constraints without affecting ordinary Studio discovery or generation.
- Markdown documents provide the longer human-readable audit trail.

All sidecars live beside the weights in each public
`loras/<family>/<collection>/` directory. Top and subcategories are manifest metadata, not additional
folders. The checked-in sidecars are under `infra/lora-catalog/<family>/<collection>/`;
worker provisioning copies them beside the weights (`lora_catalog_files` in
`infra/models.yml`). The service joins metadata by stable item id. No adapter-specific
trigger or guidance text is embedded in Python or TypeScript.

## Schema 1

Character items also expose a weight slider, using `default_strength`,
`min_strength`, `max_strength`, and `step` directly. Changing the weight does
not replace the selected character or reset its trigger bucket; zero disables
its rendering contribution without removing the selection.

Catalogs verify tensor targets and shapes, not just filenames or collection
labels. An item's `compatibility` may declare only `base_models`, `format`,
`targets`, and `style_reference`. A declared `base_models` list must include
the family whose `loras/<family>/` folder holds the item; without it, the item
belongs to that folder's family. An unknown compatibility field, a
`base_models` list without the folder's family, or any other invalid
collection/metadata structure rejects the whole collection. That family's
backend still requires recognizable tensor pairs. An optional `format` must be
one of the family descriptor's `lora_formats` (Krea 2:
`native_diffusion_model`, `peft_transformer`, `kohya_lora_unet`, or `lokr`);
optional `targets` must be `["dit"]`. Unsupported formats or targets,
incomplete pairs, and mismatched shapes exclude that item from Studio and
Compare and reject direct job selection.

Control items in `.imago-collection.json` use `min_strength` and
`max_strength` as the validated full range. `recommended_min_strength` and
`recommended_max_strength` define the safer range; missing fields fall back to
the full range. The default strength must be inside the recommended range, and
a Compare strength sweep starts and ends there unless the request says
otherwise. `default_visible` defaults to `true` when omitted and is published
with the item. Krea 2 human and image controls use a `0.1` step. Studio lists
every style and control in one stack picker grouped by category; each added
adapter gets a slider over its full range, with the item's endpoint labels
under it.

Each item may declare `"compatibility": {"style_reference": true}` after that
specific weight has passed the Style Reference target/shape and H100
composition checks. Only the literal boolean `true` opts a non-character LoRA
into Style Reference; collection-level, missing, invalid, client-supplied,
publisher-derived, or path-derived values never do. Catalogued character
collections remain covered by their separate one-character policy.

```json
{
  "schema": 1,
  "collection": "styles",
  "guidance": "Optional guidance inherited by items without their own text.",
  "translations": {
    "zh-CN": {
      "label": "风格",
      "category": "风格",
      "description": "可组合使用的视觉风格。",
      "guidance": "未单独提供说明时使用的中文说明。"
    }
  },
  "items": [
    {
      "id": "example-style",
      "trigger_policy": "required_one",
      "trigger_words": ["example trigger"],
      "guidance": "Optional item-specific usage guidance.",
      "translations": {
        "zh-CN": {
          "label": "示例风格",
          "description": "示例视觉风格。",
          "category": "摄影",
          "guidance": "中文使用说明。"
        }
      },
      "source": {
        "url": "https://example.test/exact-release",
        "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "original_filename": "upstream-name.safetensors"
      }
    }
  ]
}
```

| Field | Rule |
| --- | --- |
| `schema` | Must be `1`. |
| `collection` | Must equal the sibling collection manifest id. |
| `guidance` | Optional collection-wide hint inherited by items without item-specific guidance. |
| `translations` | Optional locale map. Collection translations may localize `label`, `category`, `description`, and inherited `guidance`; item translations may additionally localize slider endpoint labels. |
| `items` | Must contain exactly one entry for every enabled manifest item. |
| `id` | Must match the corresponding manifest item id. |
| `trigger_policy` | Optional `required_one` or `optional`. `required_one` selects exactly one literal by default; Studio can persist an intentional empty bucket with `trigger_disabled: true` while keeping the LoRA active. `optional` permits an explicit ordered subset. |
| `trigger_words` | Optional ordered array. Use `[]` when the exact release explicitly has no trigger. Do not invent one. |
| `guidance` | Optional concise numerical effect suitable for a Studio tooltip, including negative/positive direction and zero behavior where applicable. Longer provenance, conflict, and audit notes belong in Markdown documentation. |
| `source.url` | HTTPS URL for the exact upstream release or file. |
| `source.sha256` | Full lowercase SHA-256 of the installed file. |
| `source.original_filename` | Optional upstream filename, without directory components. |

Trigger strings are model tokens or complete trained phrases and are never
translated. Their labels and usage explanation may be localized. Studio keeps
each enabled LoRA's bucket above the prompt without modifying user-authored
text. The service validates every literal against the published item, freezes
the buckets in the job snapshot, and prepends their stable, exact-deduplicated
union only when text conditioning is encoded.

Malformed or incomplete metadata invalidates its collection rather than
silently publishing partial or mismatched hints.

## Evaluation contracts

Evaluation contracts are independent because a Compare-only mistake must not
hide an otherwise valid adapter from Studio. Compare publishes each target as
`profiled`, `unprofiled`, or `invalid`. An unprofiled adapter gets the generic
loadability contract, with no required concepts; an invalid contract is
reported explicitly and the adapter cannot be queued in a comparison. A
member's profile decides which scenarios receive its required concepts and,
when every scenario of the profile is sensitive, that the adapter needs
`include_sensitive`.

```json
{
  "schema": 1,
  "collection": "styles",
  "defaults": {},
  "items": [
    {
      "id": "illustrator",
      "profile": "style.art@1",
      "effect_mode": "style-transfer",
      "trigger_strategy": "selected-one",
      "strength_protocol": "off-default",
      "target_axis": "style.illustration",
      "sampling": {
        "sampler": "heunpp2",
        "scheduler": "sgm_uniform",
        "steps": 10
      }
    }
  ]
}
```

Collection `defaults` apply to every item and item fields override them. This
keeps homogeneous collections such as GirlsLike compact: the collection owns
the character identity profile while each ordinary metadata item continues to
own its trigger and default strength.

| Field | Rule |
| --- | --- |
| `profile` | Versioned profile id from the evaluation catalog. |
| `effect_mode` | `induce`, `bidirectional-control`, `amplify`, `identity-triggered`, `style-transfer`, or `categorical-trigger`. |
| `trigger_strategy` | `none`, `selected-one`, or `each-separately`. Alternatives marked `each-separately` become distinct cases and are never combined. |
| `strength_protocol` | `off-default`, `recommended-endpoints`, or `bidirectional-endpoints`. |
| `target_axis` | Semantic dimension the adapter is expected to change. |
| `polarity` | Optional names for negative and positive endpoints. |
| `prompt_contract.required_concepts` | Ordinary bilingual concepts injected identically into baseline and target prompts. |
| `applicability` | Restrictions such as adult-only subjects or whether reference-backed fidelity may be reported. |
| `sampling` | Optional canonical sampler, scheduler, or step overrides for this adapter. |

The versioned evaluation catalog centrally owns semantic components,
blueprints, bilingual scenarios, profiles, rubrics, stable seeds, and the
deterministic compiler. A profile selects compatible scenarios through a
weighted coverage planner instead of expanding an unconstrained Cartesian
product. Quick is nested in Standard, and Standard is nested in Deep.
Canonical runs isolate the target effect; robustness runs repeat the same
semantic cases across the supported sampling matrix.

A comparison is either a suite or a sweep. A suite renders one to eight
configurations, each a model plus a fixed stack of up to four LoRAs at chosen
non-zero strengths, over the scenarios a comparison template selects for the
Quick, Standard, or Deep protocol, with up to four seed batches. Configuration
A is the baseline. A sweep varies one published LoRA, optionally on top of a
fixed base stack, over one custom prompt or one scenario, with up to four seed
batches. Its strength mode renders the adapter-off baseline plus up to twelve
non-zero values from `strength_start` to `strength_end` by `strength_step`,
which default to the item's recommended range and published step. Its
trigger-isolation mode renders LoRA off, LoRA on without its trigger, and LoRA
on with one published trigger. Strengths outside the published range are
rejected. Models, stacks, strengths, contracts, sources, prompts, and variants
are all fingerprinted.

Adult profiles are opt-in and use explicit adult ages. The shared adult catalog
covers language, subject count, distance, framing, era, wardrobe, time, scene,
occasion, viewpoint, lighting, and aesthetic/erotic/explicit intensity. Quick
uses representative style, organ-detail, partnered, and clothed anchors;
Standard expands male, group, bondage, era, wardrobe, and angle coverage; Deep
uses the complete set. Dedicated female-body, female-genital, male-genital,
dual-sex genital-color, male arousal-state, breast, anal, bondage, adult-style,
and adult-detail profiles keep specialized adapters tied to compatible subjects
and scenes where their intended effect is visible. In particular, a
flaccid/erection control uses neutral male-only prompts rather than inheriting
female scenarios or a prompt that preselects either endpoint.

`POST /v1/comparisons/preview` resolves the complete immutable plan without
creating jobs. It returns the semantic coverage, exact compiled prompts,
sampling and strength schedule, render and pixel budgets, and a fingerprint.
Submission can require that fingerprint, preventing a stale UI preview from
queuing a different plan after metadata or catalog changes.

Character evaluation without a licensed reference set measures identity
**consistency** across scenarios, not identity **fidelity** to a real person.
The latter may be reported only when the contract declares a valid reference
set.

Comparison renders are WebP files in
`media-dir/workspaces/<id>/compare/<run-id>/<case-id>/<NN>-<variant>/`. They stay
addressable through comparison details, including thumbnails and generation
metadata, but do not enter Gallery browsing, search, or Gallery thumbnail
prewarming. Manual review (`PUT /v1/comparisons/<run-id>/review`) is stored in
a revisioned review record separate from immutable run snapshots.

## Installed collection audit

### Characters

The 106 GirlsLike adapters in the `girlslike` collection (folder
`characters/`) match the files in
[`ifmylove2011/girlslike-krea2`](https://huggingface.co/ifmylove2011/girlslike-krea2)
by full SHA-256. Every character has one required name trigger in
`characters/.imago-metadata.json`. The creator recommends strength 0.8 to 1.5,
uses 1.0 in showcase images, and warns that values above 2.0 can visibly
distort faces.

Two private externally trained adapters in the same collection are published in
[`huangyingting/krea2-character-lokrs`](https://huggingface.co/huangyingting/krea2-character-lokrs):
Azhua WAXA V1 defaults to 1.3, and Huangyangtiantian WAXA C1 defaults to 0.7.
Their matched-seed probe sheets and metrics are stored beside the weights.
Azhua has substantial clothing leakage at higher strengths; Huangyangtiantian
is cleanest near 0.7 and becomes artifact-prone at 1.3.

The `independent-characters` collection holds 19 adapters. Ten come from
Civitai and are enabled after matched ten-scenario identity probes: Nana: Ming
Zhu (0.85), Zixuan: Golden Magnolia (1.0), BSS Mila (1.0), Vivian: Shanghai
Noir (1.0), Xiao Xi: Hangzhou Morning (1.0), Yanxi: Chinese Glamour (1.0),
LingLan: Dragon Grace (1.0), Rick's Versatile Beauty v2 (1.0), Nari (1.0), and
Jungnago v1 (1.0). The probes vary seed, angle, expression, framing, clothing,
setting, and light while preserving a shared no-character base for each
scenario. Xiao Xi and Yanxi are marked sensitive because the probe found
frequent revealing or nude clothing overrides. BSS Mila is restricted to
non-commercial use, requires credit, and does not permit derivatives. Nari
permits only the upstream Civitai rental use, forbids derivatives, and
requests no redistribution without consent.

The other nine are LoKr adapters from
[`huangyingting/krea2-character-lokrs`](https://huggingface.co/huangyingting/krea2-character-lokrs),
each with one required `ct_…` trigger: Elaine: Zhong Chuxi, Irene Yun0608, Seo
Jayeong, Wen Shinn, Haein Lin06, Itsjust Stila, Ivy Lee 1912, Jun Ji-hyun, and
Ms Kuan. They default to 1.2 except Itsjust Stila (0.8); Haein Lin06 and
Itsjust Stila are marked sensitive for their nudity bias. Their guidance
records the selected training epoch and its checkpoint-comparison score.

Metadata records each exact source version, full SHA-256, trigger
requirements, probe guidance, and licensing caveats. Both character
collections and their weights are installed automatically by worker
provisioning.

### Human controls

The 14 Krea 2 human controls under `human-controls/` are grouped by
applicability: Global (Age, Asian / Caucasian, Body weight, Height), Women
(Anal helper, Breast size, Hair length, Hair volume, Hip / ass volume, Natural
/ augmented breast, Pubic hair, Skin tone), and Men (Flaccid / erection, Penis
size). Controls with only female examples stay under Women until the publisher
or a controlled male-subject test establishes broader use. Together with the
image controls and the Wetness style, all 20 installed Loraholic adapters
match their exact latest Krea2 Civitai releases by full SHA-256. Height, Age,
Hair length, Skin tone, Breast size, and Natural / augmented breast are marked
`default_visible`. Every control publishes its probe-derived recommended range
and validated full range. See [Loraholic controls](loraholic-controls.md) for
the source-backed range and context notes represented by
`human-controls/.imago-metadata.json`.

### Image controls

The five image controls under `image-controls/` cover Global (Adult detail),
Framing & composition (Subject size difference), Lighting & color (Brightness,
Color temperature), and Detail (Detail). Adult detail is global because it
changes adult-content rendering across the scene and can also affect pose and
camera angle. Detail and Adult detail are marked `default_visible`. All
controls retain zero-neutral slider behavior.

### Styles

| Style | Configured range/default | Trigger words | Guidance summary |
| --- | --- | --- | --- |
| Atmospheric photography | `0..1.5`, default `0.5` | None | Storm light, sun shafts, deeper shadows, and environmental color contrast; subtle on neutral product scenes. |
| V0id cinematic mood | `0..2`, default `1` | None | Cinematic haze, hard backlight, flare, and gloss; `1.5..2.0` can darken skin and add flare. |
| Midjourney Chinese Aesthetics | `0..1.5`, default `0.8` | `MJCN_Style` | `0.6..1.0` locally verified; adds a strong East Asian beauty prior. |
| Ray Cinematic Film | `0..1.2`, default `0.75` | None | `0.5..0.75` locally verified; warm, Kodak Vision3-inspired period-film color. |
| Ray Fujifilm | `0..1.2`, default `0.75` | None | `0.5..0.75` locally verified; green fluorescent shadows, amber practicals, and visible film grain. |
| KREA 2 Midjourney | `0..1`, default `0.7` | None | `0.4..0.8` locally verified; epic portraits and polished world-building; reduce it when exact material fidelity matters. |
| KreaFactory | `0..1`, default `0.75` | `Bradhamel art style` | `0.5..0.9` locally verified with 8 steps and `er_sde / simple`. |
| RedBook Portrait | `0..1.5`, default `0.5` | None | `0.5..0.75` locally verified; `1.0` can homogenize and over-youthen faces. |
| Illustrator | `0..1.5`, default `1` | `Bradhamel art style` | `1.0`, 8-10 steps, `heunpp2 / sgm_uniform`; enhancement disabled. |
| Mystic XXX | `0..1.5`, default `1` | None | Euler/beta for 12 steps on Krea Turbo; sensitive, keep to explicit adult workflows. |
| SNOFS | `0..1.5`, default `1` | None | Natural-language sentences; sensitive, strongly amplifies adult detail. |
| Bondage & gags megapack | `0..1.5`, default `1` | None | `1.0..1.2` with precise descriptions; sensitive. |
| Wetness | `-2..+2`, default `1` | None | Subtle bidirectional material control around `-1..+1`; compare both signs. |
| Filament Art | `0..1.4`, default `1` | `filament` | `1.0` partial, `1.4` strong strand-built transformation; credit Wackiii, no derivatives. |
| Timboris Hand-Finished Matte | `0..1.5`, default `1` | None | `1.0` for figures, `1.2` for material scenes; credit shakir_abdo. |
| Wanimal Style | `0..1.4`, default `1` | None | Sensitive; `0.6` when wardrobe, identity, or composition matters. |
| Luna Atlantis Photography | `0..1`, default `0.4` | `luna_atlantis, a photography by luna_atlantis` | Stronger values change clothing, faces, and composition. |

Each style entry in `styles/.imago-metadata.json` includes its exact Civitai
release URL, upstream filename, and verified SHA-256. The public Krea 2
inventory is 127 characters, 19 controls, and 17 styles. MOSS-Image has its own
`moss_image/human-controls/` (7 controls) and `moss_image/styles/` (10 styles)
collections. Each item's targets and tensor shapes are checked against the
selected checkpoint as described under Schema 1.

Detailer, Realistic, and Adjust details and photorealism were removed after
controlled same-seed comparisons and continued use found no useful standalone
general-realism contribution. The bidirectional Detail image control remains
because its scope is distinct. The removed adapters' comparison evidence is
retained for audit.

The retained same-seed comparisons and conservative visual-review results are
documented in [Style and GirlsLike probe evidence](../evaluations/style-character-probes.md).

Service-owned adapters under `_internal/` are not public collections and do
not receive Studio metadata sidecars. Their prompt and invocation behavior
remain owned by the workflow that applies them.
