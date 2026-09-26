# LoRA metadata sidecars

Krea2Pipe separates LoRA behavior, descriptive metadata, and evaluation:

- `.krea2-collection.json` controls selection mode, labels, categories,
  default visibility, suggested and full slider bounds, and defaults.
- `.krea2-metadata.json` records trigger words, concise numerical-effect
  guidance, and source identity.
- `.krea2-evaluation.json` assigns evaluation profiles and adapter-specific
  constraints without affecting ordinary Studio discovery or generation.
- Markdown documents provide the longer human-readable audit trail.

All sidecars live beside the weights in each public one-level collection
directory. Top and subcategories are manifest metadata, not additional
folders. The service joins metadata by stable item id. No adapter-specific
trigger or guidance text is embedded in Python or TypeScript.

## Schema 1

Character items also expose a weight slider, using `default_strength`,
`min_strength`, `max_strength`, and `step` directly. Changing the weight does
not replace the selected character or reset its trigger bucket; zero disables
its rendering contribution without removing the selection.

Krea2 catalogs verify tensor targets and shapes, not just filenames or
collection labels. When `compatibility.base_models`, `compatibility.families`,
or `compatibility.backends` is declared, each must include `"krea2"`.
Without those declarations, recognizable Krea2 tensor pairs are still required.
An optional `format` must be `native_diffusion_model`, `peft_transformer`,
`kohya_lora_unet`, or `lokr`; optional `targets` must be `["dit"]`.
Conflicting declarations, unsupported targets, incomplete pairs, and mismatched
shapes exclude that item from Studio and Compare and reject direct job
selection. Invalid collection/metadata structure still rejects the whole
collection, as before.

Control items in `.krea2-collection.json` use `min_strength` and
`max_strength` as the validated full range. `recommended_min_strength` and
`recommended_max_strength` define the safer range shown when Studio first
opens; both fall back to the full range for older manifests. The default
strength must be inside the recommended range. `default_visible` determines
whether a control is common enough to show initially and defaults to `true`
when omitted. Human and Image controls use a `0.1` step. Studio offers
category-level **Show all** and **Extreme range** switches: the latter exposes
the full range and colors the recommended segment green and the outer segments
amber. An active uncommon control remains visible even after **Show all** is
turned off.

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
`profiled`, `unprofiled`, or `invalid`. An unprofiled adapter can run only the
generic Quick loadability profile; an invalid contract is reported explicitly
and cannot be queued.

```json
{
  "schema": 1,
  "collection": "styles",
  "defaults": {},
  "items": [
    {
      "id": "illustrator-v2",
      "profile": "style.illustration@1",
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

Compare accepts one to four ordered LoRA selections. For a single member,
Quick samples the recommended endpoints, Standard adds one representative
published extreme, and Deep uses up to four values to cover both the
recommended band and available extremes. Values are aligned to the item's
published `step`, duplicate and zero-strength variants are removed, and the
baseline remains the adapter-off result. `off-default` keeps its single active
value in Quick but uses the same broader ladder in Standard and Deep. Multiple
members use one fixed strength each and produce adapter-off,
cumulative-prefix, and complete-stack columns, avoiding a combinatorial
strength sweep. The composite profile round-robins nested selections from
every member profile; applicable required concepts and automatic trigger
choices are unioned deterministically. Stack order, strengths, contracts,
sources, prompts, and variants are all fingerprinted.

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
set. Manual rubric judgments, when added, belong in a mutable assessment store

Comparison renders are WebP files in
`job-output-dir/comparisons/<run-id>/<case-id>/<variant>/`. They stay
addressable through comparison details, including thumbnails and generation
metadata, but do not enter Gallery browsing, search, labelling samples, or
Gallery thumbnail prewarming. Manual rubric judgments, when added, belong in a mutable assessment store
separate from immutable run snapshots.

## Installed collection audit

### Characters

The 66 GirlsLike adapters match the files in
[`ifmylove2011/girlslike-krea2`](https://huggingface.co/ifmylove2011/girlslike-krea2)
by full SHA-256. Every character has one required name trigger in
`characters/.krea2-metadata.json`. The creator recommends strength 0.8 to 1.5,
uses 1.0 in showcase images, and warns that values above 2.0 can visibly
distort faces.

Two private externally trained adapters are published in
[`huangyingting/krea2-character-lokrs`](https://huggingface.co/huangyingting/krea2-character-lokrs):
Azhua WAXA V1 defaults to 1.3, and Huangyangtiantian WAXA C1 defaults to 0.7.
Their matched-seed probe sheets and metrics are stored beside the weights.
Azhua has substantial clothing leakage at higher strengths; Huangyangtiantian
is cleanest near 0.7 and becomes artifact-prone at 1.3.

Ten independent character adapters from Civitai are enabled after matched
ten-scenario identity probes: Nana: Ming Zhu (0.85), Zixuan: Golden Magnolia
(1.0), BSS Mila (1.0), Vivian: Shanghai Noir (1.0), Xiao Xi: Hangzhou Morning
(1.0), Yanxi: Chinese Glamour (1.0), LingLan: Dragon Grace (1.0), Rick's
Versatile Beauty v2 (1.0), Nari (1.0), and Jungnago v1 (1.0). The probes vary
seed, angle, expression, framing, clothing, setting, and light while preserving
a shared no-character base for each scenario. Xiao Xi and Yanxi are marked
sensitive because the probe found frequent revealing or nude clothing
overrides. Metadata records each exact source version, full SHA-256, trigger
requirements, probe guidance, and licensing caveats. Their
`independent-characters` collection and weights are installed automatically by
worker provisioning. BSS Mila is restricted to non-commercial use, requires
credit, and does not permit derivatives. Nari permits only the upstream
Civitai rental use, forbids derivatives, and requests no redistribution without
consent.

### Human controls

The 27 human controls under `human-controls/` are grouped for Studio by
applicability: Global, Women, and Men. A source audit of every exact Civitai
version places eight controls with direct cross-sex evidence under Global, 15
female-oriented or not-yet-cross-sex-verified controls under Women, and four
penis-anatomy controls under Men. Gaping anus remains under Women because the
publisher explicitly says its training dataset contains only women. Generic
controls with only female examples also remain there until the publisher or a
controlled male-subject test establishes broader use. Together with the image
controls, all 34 Loraholic controls match their exact latest Krea2 Civitai
releases by full SHA-256. Height and Age are visible by default under Global;
Hair length, Skin tone, Breast size, and Natural / augmented breast remain
visible by default under Women. Each category can reveal its remaining
controls without a separate sensitive-control disclosure. Every control
publishes its probe-derived recommended range and validated full range.
Superseded Breast Size, Ass and Thighs, Penis Size, Skin Tone, and Weight files
are not retained. See
[Loraholic controls](loraholic-controls.md) for the source-backed range and
context notes represented by `human-controls/.krea2-metadata.json`.

### Image controls

The seven image controls under `image-controls/` cover Global, Framing &
composition, Lighting & color, and Detail. Adult detail is global because it
changes adult-content rendering across the scene and can also affect pose and
camera angle. Detail and Adult detail are visible by default; category switches
reveal the other controls. All controls retain zero-neutral slider behavior.
The former `human-controls/` Adult-detail path remains a runtime alias so
existing jobs, recipes, and browser drafts continue to load after the move.

### Styles

| Style | Configured range/default | Trigger words | Creator guidance |
| --- | --- | --- | --- |
| Atmospheric photography | `0..1.5`, default `0.5` | None published | No strength range is published. The description emphasizes dramatic light/shadow and strong color contrast. |
| Commercial photography | `0.6..0.9`, default `0.75` | `Styles of commercial advertising photography` | The creator explicitly recommends `0.6..0.9`. |
| Illustrator V2 | `0..1.5`, default `1` | `Bradhamel art style` | Around `1.0`, 8-10 steps, `heunpp2 / sgm_uniform`; advanced enhancement preferably disabled. |
| Mystic XXX V3 | `0..1.5`, default `1` | None published | Euler/beta for 12 steps on Krea Turbo; no strength range is published. |
| Voyespy epoch 16 | `0..1.5`, default `1` | Nine complete concept phrases beginning with `downblouse`, `upskirt`, `asspy`, `bathspy`, `asslean`, `innersit`, `beachspy`, `windowspy`, or `underboob` | A trigger is required. Start the prompt with one complete trained phrase and do not combine the alternatives. A local same-seed probe confirmed all nine concepts and selected strength `1.0`. |
| Wetness | `-2..+2`, default `1` | None published | The creator recommends an always-active band around `-1..+1`; sign polarity is not published. |
| Candid beta | `0..9`, default `3` | None published | Behaves partly like Anti-babe and produces a relatively weak candid effect. |
Each style entry in `styles/.krea2-metadata.json` includes its exact Civitai
release URL, upstream filename, and verified SHA-256. The complete public
inventory is 76 characters, 34 controls, and 12 styles: 122 public adapters.
All 122 public adapters plus the private Identity Edit adapter have complete
targets with matching tensor shapes against
`moodyKrea2Mix_v50BF16.safetensors`.

Detailer, Realistic, and Adjust details and photorealism were removed after
controlled same-seed comparisons and continued use found no useful standalone
general-realism contribution. The bidirectional Detail image control and
targeted Skin detail human control remain because their scopes are distinct.
The removed adapters' comparison evidence is retained for audit.

The retained same-seed comparisons and conservative visual-review results are
documented in [Style and GirlsLike probe evidence](style-character-probes.md).

Service-owned adapters under `_internal/` are not public collections and do
not receive Studio metadata sidecars. Their prompt and invocation behavior
remain owned by the workflow that applies them.
