# Local HTTP service API and MCP server reference

[Documentation index](../README.md) | [Architecture](../architecture/architecture.md) | [Design](../architecture/design.md)

Complete operator and integrator reference for Imago's loopback ASGI HTTP API (`:8787`, OpenAPI 3.1 contract in [`backend/imago/openapi.json`](../../backend/imago/openapi.json)) and first-party MCP server (`:8790/mcp`).

## Local HTTP service API

Service mode and its submitted-job output root use flat TOML keys:

```toml
service-mode = true
api-host = "127.0.0.1"
api-port = 8787
media-dir = "/data/imago/media"
default-recipe-id = "default"
```

Probe and benchmark tools write their evidence below
`/data/imago/media/evaluations`. This subdirectory is not a catalog root, so
probe images never appear in Gallery.

| Setting | Default | Meaning |
| --- | --- | --- |
| `service-mode` | `false` | Run the API alongside source/theme processing. The installer seeds a new node's configuration from the repository `imago.toml`, which sets this to `true`. CLI `--prompt` and `--reset-status` never start the API. |
| `api-host` | `"127.0.0.1"` | Numeric loopback IPv4 or IPv6 address. Hostnames and non-loopback addresses are rejected. |
| `api-port` | `8787` | Unused TCP port from 1 to 65535. The installer never rewrites an existing configuration, so a custom port is kept. |
| `decode-vae` | unset | VAE used only for final pixel decoding; unset uses the model bundle's `decode_vae` component, else `vae`. Studio and submitted jobs may select another compatible checkpoint without changing the `vae` used for image/reference encoding. |
| `media-dir` | `"media"` | One storage root with managed `source/`, `jobs/`, `idle/`, and uncatalogued `evaluations/` subdirectories. |
| `default-recipe-id` | `"default"` | Stable internal id of the immutable Original recipe. The active default recipe is selected in Studio and persisted in `recipes.json`. |

There is intentionally no TLS and no sign-in. Loopback-only binding is
therefore mandatory; use operating-system access controls or an authenticated
local proxy if another trust boundary is needed. The only credential the API
checks itself is a personal access token (see below). Source service mode requires
`reconcile-interval > 0` so watching stays active. When a finite theme reaches
`prompt-count`, generation becomes idle but the API continues running.

Every request must carry exactly one `Host` authority matching the configured
numeric loopback address and listening port. This prevents a browser from
crossing the unauthenticated local API boundary through DNS rebinding. A
reverse proxy must replace the upstream authority, for example:

```caddyfile
reverse_proxy 127.0.0.1:8787 {
	header_up Host 127.0.0.1:8787
}
```

### Storage, identity, and access control

By default, Imago runs as a loopback-only single-user service (`auth.enabled = false`) with images stored on local disk via `DiskBlobStore` (`[storage] backend = "disk"`) and catalog metadata in SQLite (`.imago-control-plane.sqlite3`).

To configure object storage (Azure Blob Storage with user-delegation SAS 302 redirects) or PostgreSQL, set `database-url` and `[storage]`:

```toml
database-url = "postgresql+psycopg://imago@db.internal/imago"

[storage]
backend = "azure_blob"
account-url = "https://<account>.blob.core.windows.net"
container = "imago-media"
```

To enable built-in multi-user sign-in (OIDC Discovery + PKCE S256 + JWKS and/or GitHub OAuth requiring a primary verified email), add an `[auth]` table (secrets must come from `client-secret-env` or `client-secret-file`, never plaintext in TOML):

```toml
[auth]
enabled = true
public-origin = "https://imago.example.com"
registration-mode = "invite"
session-idle-days = 7
session-max-days = 30

[auth.providers.google]
kind = "oidc"
display-name = "Google"
issuer = "https://accounts.google.com"
client-id = "..."
client-secret-env = "IMAGO_GOOGLE_CLIENT_SECRET"

[auth.providers.github]
kind = "github"
display-name = "GitHub"
client-id = "..."
client-secret-env = "IMAGO_GITHUB_CLIENT_SECRET"
```

Bootstrap the first administrator with a single-use setup code:

```bash
imago --config /data/imago/imago.toml --create-setup-code --setup-code-minutes 15
```

When `[auth] enabled = true`, `Host` and `Origin` checks accept `public-origin`, browser sessions use server-side opaque tokens stored in a `__Host-imago_session` cookie (`Secure; HttpOnly; SameSite=Lax`), accounts are keyed by `(issuer, subject)` with explicit multi-provider linking (`POST /v1/auth/link/{provider}`), and administrators manage users, invitations, and registration mode via `/v1/admin/*` or the Studio Account modal.

### Access tokens for scripts and MCP

Scripts and MCP clients authenticate with a personal access token (`imago_pat_…`) bound to a user and workspace with hierarchical scopes (`read`, `generate`, `manage`, `admin`). Create one in Studio (the key button in the side rail) or on the node:

```bash
imago --config /data/imago/imago.toml --create-access-token "nightly batch" \
  --access-token-scope manage --access-token-days 90   # 0 never expires
imago --config /data/imago/imago.toml --list-access-tokens
imago --config /data/imago/imago.toml --revoke-access-token ID
```

The secret (`imago_pat_…`) is printed once; only its SHA-256 hash is stored in the control-plane database (`access_tokens` table). Send it as a bearer token to either the HTTP API or the MCP endpoint:

```bash
curl -H "Authorization: Bearer $IMAGO_TOKEN" https://imago.example.com/v1/images?limit=10
```

Scopes follow `read` (GET/HEAD) < `generate` (generation, edit, workflow, compare, upload endpoints) < `manage` (delete, trash, favorites, recipes, defaults) < `admin` (`/v1/admin/*`, requires an admin user). Every request carrying `imago_pat_` must present a valid, non-expired token for an active user or is rejected with `401`. PATs cannot manage tokens or linked identities (`403 session_required`).

### Trash

Deleting images in Gallery (or with `DELETE /v1/images/{id}` and
`POST /v1/images/delete`) renames each image into its area's `.trash/` in the
blob store, so it leaves the gallery while its bytes, thumbnails and favourite
marker stay. Gallery's trash button lists the entries, restores them to their
original path and ID (favorites included), or purges them permanently together
with their thumbnails and marker. Entries expire automatically after 30 days.
The API is `GET /v1/trash`,
`GET /v1/trash/{id}/thumbnail`, and `POST /v1/trash/restore`,
`/v1/trash/purge` (both `{"ids": [...]}`) and `/v1/trash/empty`.

Open `http://127.0.0.1:8787/` for the bundled Imago Studio interface. It
provides responsive Studio, Gallery, and Compare workspaces over the same-origin API,
including advanced generation overrides, live worker progress, durable recent
jobs, generation metadata, downloads, image deletion with a restorable trash, and persistent
configuration matrices and LoRA strength sweeps. Studio reads
`GET /v1/defaults` and prefills every setting with the value the service would
have applied, so the form shows real numbers instead of "Default" placeholders.
Recipe-aware discard actions restore the selected recipe, while temporary
settings can be discarded back to the active default. The workspace
organizes its right-side inspector as Base generation, Style, Character,
Refine & upscale (the Image pipeline), Image enhancements, Negative prompt, and
Saving. Base generation groups model selection, the model's workflow choice,
and the steps slider. Its Advanced settings disclosure contains sampler, scheduler,
CFG, and decode VAE. Advanced generation and DLSS settings share one disclosure
component; invalid advanced fields automatically reveal themselves before focus.
Mode-controlled sampling is explicitly identified, and switching back to
Standard restores the previous editable sampling settings.
Image enhancements groups optional cleanup,
tonal correction, and DLSS in execution order, with detailed DLSS controls collapsed
until requested. Inspector fields share the compact typography of Image and Human
controls, with 28-pixel desktop inputs and matching dropdown menus. All sliders
reuse the shared slider styling; touch inputs retain 44-pixel targets and text
entry avoids mobile browser auto-zoom. The built-in anatomy filter belongs to
Negative prompt; the file format belongs to Saving. Negative text and its guidance settings
have their own section. Image pipeline contains the
framing, processing type, calculated final size, conditional blend
status, and Visual guidance.
Visual guidance is shown only when the selected output processing does not use
tiled redraw; choosing a tiled-redraw type turns active guidance off before
hiding its controls. Stage parameters, precision, memory, and fallback choices
remain service-managed. Base generation exposes one model-declared workflow
choice instead of another sampler matrix; for Krea 2 its **Sampling** dropdown
offers Standard, Fast, and Explore. Fast selects a fixed four-step distilled Euler/simple kernel. Explore
selects Standard performance, removes the inherited creative stack, and uses
an eight-step Euler/simple program with SDA active only for the first two
steps. Choosing Fast or Explore turns reference guidance off and disables the
fixed sampling controls; both modes reject tiled redraw because it would add a
second diffusion pass with a different schedule. Choosing a style or reference
returns to a compatible Standard path. Drafts, recipes, queue reuse, metadata Remix, and recipe
fingerprints preserve the workflow field.
The workspace
retains unsaved prompt and configuration edits through navigation
and reloads within the browser tab; this draft is kept in session storage,
not on the server or shared across tabs. Edits stay local to the composer and
storage writes are debounced for 400 ms, with pending changes flushed on
navigation, unmount, and page hide. Only explicit edits override newly
loaded service defaults. The collapsed Negative prompt summary reports whether
text and negative guidance are active without exposing the prompt itself, and
job remixes restore both.
The defaults response also carries an `options` block describing what this deployment can
actually offer, so the composer only presents choices the service can honour:
framings, diffusion checkpoints, semantic LoRA collections, enhancement presets, conventional
upscalers, and SeedVR2 checkpoints are all read from the running service rather
than hard-coded. Studio compiles one named GirlsLike character, optional
Loraholic character-control sliders, and an ordered visual-style stack into the
existing `params.loras` job field. Character adapters start at their manifest
`default_strength`; selecting a character reveals a shared weight slider using
its `min_strength`, `max_strength`, and `step`. Weight changes retain the
character's trigger selection and survive drafts, recipes, and Remix. A zero
weight keeps the character selected so it can be adjusted again, but contributes
no adapter during rendering. Human controls are separate from named Character
selection. A control at zero is absent from the job rather than a no-op
adapter. Studio groups controls by their manifest category, shows common
Human and Image controls by default, and provides per-category switches to
reveal all controls or unlock full extreme ranges. Suggested slider segments
are green and unlocked outer segments are amber. Active uncommon controls
remain visible. All visual styles, including entries marked sensitive in
metadata, share the same Style picker. Each enabled LoRA owns an ordered
trigger bucket shown above the prompt: required alternatives select exactly
one by default, but their removable tag can intentionally disable the
automatic trigger without disabling the LoRA. Optional triggers are explicit
toggles, and removing a LoRA removes only its bucket. The user's prompt is
never rewritten; validated buckets are prepended only when the render is
encoded.
Delivery exposes PNG, JPEG, and WebP per job.
The configured job output root and subfolder remain service-managed and are not
shown in Studio. Saving Studio defaults also persists the selected image format.

The **Compare** workspace exposes two universal workflows. **Template matrix**
runs one to eight configurations over a reusable built-in prompt suite. The
planner uses one configuration-count stepper instead of separate capability and
comparison modes: one configuration automatically means capability evaluation,
while two to eight automatically means configuration comparison. The familiar
A/B setup remains the default, and C through H can be added for a wider matrix.
At count one, comparative attribution is hidden and one fixed configuration is
applied across the selected template. Each configuration selects its own
checkpoint and an ordered stack of up to four fixed-strength LoRAs, so the same
workflow covers model-only, LoRA-only, and combined configuration comparisons.
Six focused built-in
suites cover the capability families exercised by prior LoRA probes:

- **Visual effect and content retention** checks people, exact clothing,
  mature faces, motion, materials, surreal scenes, and a strict no-person
  clockwork-fox/red-plum still life for pure mechanical and object retention.
  This catches the wardrobe leakage, identity convergence, dropped objects,
  and subject replacement observed in style collections.
- **People and character consistency** checks a character across headshots,
  hair, full bodies, period settings, and multi-person scenes.
- **Human facial expressions · 32** keeps one adult face, camera, wardrobe,
  background, and lighting fixed while varying only observable brow, eye,
  cheek, mouth, jaw, gaze, and head-position cues. It spans neutral and
  positive affect, surprise, cognitive and social cues, self-conscious
  emotions, sadness, threat, aversion, and pain; Quick, Standard, and Deep
  cover nested 8-, 16-, and 32-expression sets.
- **Adult intimate expressions · 32** uses one clearly adult subject and a
  fixed private portrait setup to isolate observable facial cues across
  flirtation, desire, arousal, rising pleasure, climax, and afterglow. It is
  sensitive-only, requires explicit adult-content confirmation, and provides
  nested 8-, 16-, and 32-expression coverage.
- **Adult content and anatomy** spans nudity, female and male anatomy,
  partnered and group interaction, and bondage equipment.
- **Adult Chinese woman · 32 intimate poses** stresses participant count,
  limb ownership, pose topology, and contact placement over the complete pose
  catalog.

Quick, Standard, and Deep select nested coverage sizes within the chosen
suite. Every configuration must be unique. A single configuration is valid;
when there are several, each alternative must differ from configuration A.

Suite callers can send the complete matrix explicitly:

```json
{
  "kind": "suite",
  "configurations": [
    {"model": "base.safetensors", "loras": []},
    {
      "model": "candidate.safetensors",
      "loras": [{"id": "style.example", "strength": 0.75}]
    },
    {
      "model": "base.safetensors",
      "loras": [{"id": "control.example", "strength": 1.0}]
    }
  ],
  "template_id": "template.visual-content@1",
  "protocol": "quick",
  "seed_batches": 1
}
```

The eight-configuration ceiling is also constrained by
the final 64-render and 128 Mi-pixel budgets.

**LoRA strength sweep** fixes one checkpoint, an optional ordered LoRA stack,
and exactly one built-in or custom prompt. It then renders one distinct LoRA
at a configurable start, end, and step over one to four matched-seed batches.
Strength zero is always added as the adapter-off reference and the swept LoRA
cannot also appear in the fixed stack. The UI previews the exact schedule and
render count before submission.

Sweep prompt choices expose the selected LoRA profile's complete scenario set
and deterministic Quick recommendations. Required prompt-contract concepts are
inserted into applicable built-in prompts and into custom sweep prompts, and
the additions are retained in each case. Trigger isolation is an additive
`sweep_mode` that renders exactly three matched variants: LoRA off, LoRA on
without its trigger, and LoRA on with one published trigger. Omitting
`sweep_mode` retains the original strength-sweep behavior.

Template matrices accept one to four deterministic seed batches. Batch one
retains the original case IDs and seeds; later batches add stable seed
repetitions while remaining subject to the same 64-render and 128 Mi-pixel
limits. Preview plans report whether each alternative differs from
configuration A by one or multiple pixel-affecting variables. Multiple changes
remain valid but carry an attribution warning.
Setting
`strict_attribution: true` on a suite instead rejects any plan whose
difference count from A is not exactly one for every alternative. Each LoRA
addition, removal, or shared-LoRA strength change counts separately; changing
only the relative order of shared adapters counts as one LoRA-order change,
including when other adapters are added or removed in the same comparison.

Every variant in a template configuration group, or every strength within a
sweep batch, uses the same effective prompt, browser-safe stable seed,
dimensions, step count, sampler, and scheduler. When configurations require
different trigger words, the planner inserts one deterministic union into
every prompt and disables per-variant trigger reinjection, preserving
byte-for-byte prompt equivalence. The planner explicitly selects
`base-only@1`, clears unrelated LoRAs and negative guidance, and submits the
complete run through one atomic `SubmittedJobQueue.submit_many()` transaction,
including the persistent run plan. Comparison requests accept only the
`suite` and `sweep` kinds.

Every LoRA can own an independent `.imago-evaluation.json` contract that
selects a versioned profile, effect mode, strength schedule, trigger strategy,
target axis, required ordinary concepts, applicability, and optional canonical
sampling overrides. Invalid evaluation metadata never hides the adapter from
Studio. Compare instead reports it as invalid; an unprofiled adapter supports
only a generic Quick loadability check.

The shared evaluation catalog compiles typed semantic components into exact
English and Chinese prompts deterministically. A constrained coverage planner
selects profile-appropriate scenarios across framing, people count, era,
setting, light, pose, and declared semantic pairs without constructing a
Cartesian product. Quick is a strict prefix of Standard, which is a strict
prefix of Deep where the profile supports those protocols. Canonical sampling isolates the target effect. Sampling robustness rotates the
four strongest tested native pairs—Euler/beta, Heun++ 2/simple, exponential
Heun 2/SGM uniform, and DPM++ SDE GPU/simple—while preserving the paired
invariant inside every case. The custom-sampling panel also provides named
presets for the tested 1 MP, combined 2 MP base/quality-speed, LoRA-detail,
clean-output, and fastest-acceptable recommendations. Every finalist sampler
remains available for manual selection.

The versioned LoRA evaluation contracts validate published
strength ranges, sensitive-content requirements, trigger policy, and
applicability. Source hashes, fixed strengths, stack order, prompts, sampling,
and trigger choices enter the plan fingerprint.

The planner previews semantic coverage, compiled prompts, strength and sampling
schedules, render count, pixel budget, and a stable fingerprint before
submission. The submitted fingerprint must still match the resolved plan, so
metadata changes cannot silently queue work different from the preview. Results
form an edge-to-edge case-by-variant matrix with no card gaps; purpose, target,
strength, sampler, scheduler, seed, and fixed comparison invariants are
shown in compact captions below each image so evaluation pixels remain
unobstructed.

One run may contain at most 64 renders and 128 MiB-pixels. A strength sweep
supports at most 12 active strengths plus the zero reference and four seed
batches. These server-advertised limits are enforced again when previewing and
submitting; for example, the full 32-pose matrix fits at 1024 square but is
rejected at 2048 square.

Adult evaluation is an explicit opt-in. Its bilingual scenarios state
unambiguous adult ages and cover clothed, lingerie, partially clothed, nude, and
bondage states; aesthetic, erotic, and explicit intensity; female and male
sexual-organ detail; front, side, rear, low, and overhead viewpoints; dawn
through night; ancient, early-modern, and contemporary settings; and solo,
couple, and group compositions. Partnered and group scenarios explicitly state
consent. Quick uses four fixed diagnostic anchors, Standard broadens the
coverage without queueing the whole catalog, and Deep exhausts all adult
scenarios. Female-genital, male-genital, breast, anal, bondage, adult-style, and
adult-detail profiles keep purpose-specific prompts and checks. Sensitive LoRAs
and profiles containing only adult scenarios require `include_sensitive=true`.
Results are always WebP under
`media-dir/workspaces/<id>/compare/<run-id>/<case-id>/<variant>/`. Compare resolves
them through the image catalog so thumbnails and generation metadata remain
available, but this dedicated evaluation tree is excluded from Gallery search,
browsing, and Gallery thumbnail prewarming. The
`comparisons/` top-level job subdirectory is reserved for this purpose and is
rejected in ordinary jobs and recipes. Comparison notifications reconcile
aggregate run progress, so one variant cannot report the entire run as complete
or failed. Run definitions and durable job IDs live beside their jobs in the
submitted-job SQLite database. Revisioned per-case reviews are stored in a
separate `comparison_reviews` table and are removed with their run. Exactly
two configurations retain blind A/B/same decisions, per-variant defect tags
and notes, plus candidate/hold/reject disposition. Single-configuration,
three-or-more-configuration, and strength-sweep cases use a preferred result
instead; multi-configuration blind review assigns a stable anonymous A–H order
per case. The API rejects payloads that mix those review modes.
`PUT /v1/comparisons/{id}/review` saves a review;
`GET /v1/comparisons/{id}/export?format=json|markdown` downloads a durable
review snapshot together with derived completion, A/B/same, per-tag defect,
and hard-failure counts. Hard failures are anatomy, artifacts, content loss,
identity, prompt-adherence, and trigger-leakage defects. The result toolbar
keeps management behind one
compact action: rename changes only the display name, **Use settings** opens a
fresh planner without mutating the retained run, and guarded deletion removes
one terminal plan with its exact WebP result tree. Retention keeps active runs
and prunes the oldest terminal plan and output tree above 200 runs. `GET
/v1/comparisons/{id}` reconciles current queue state and resolves completed
images dynamically, so restarts do not require a second result database.

Identity Edit remains available through the service API and configuration,
but it is not exposed as a separate top-level web workspace. Historical
Identity Edit job remixes return to Studio with their compatible generation
settings and omit the identity references. The API accepts one required subject
image, an optional scene image, and an optional subject mask. PNG, JPEG, and WebP uploads are validated,
EXIF-oriented, alpha-composited over white, converted to metadata-free RGB PNG,
and reduced to a 2048 px maximum side before being content-addressed under
`state-dir/identity-references`. The prepared preview is returned to API
clients. The 24 most recently uploaded references are available through the API
as cached 128 px WebP thumbnails.
Only the opaque reference id enters the public job request;
the immutable queue snapshot resolves it into the existing `WorkflowConfig`, so a
queued edit survives a browser close or service restart without accepting a raw
server path. Duplicate prepared images share one stored file.

Identity Edit renders stay within Krea 2's 2 MP edit limit. The same queue, worker, model cache, sampler, output
writer, SeedVR2, and blend pipeline are used; selecting the `identity` reference
mode only adds the bundle's identity adapter to that configuration. It selects
Euler/simple, neutral reference strength, and no configured LoRAs, and rejects
tiled redraw. The normal checkpoint, prompt guidance,
SeedVR2, Blend, and delivery behavior
remain available. Retry preserves the original
reference ids; recipes intentionally store creative settings rather than
personal reference images.

Style Reference is a separate inline workflow in Studio's **Style** section.
It accepts one required and one optional managed image, shows upload progress,
dimensions, replacement and removal actions, and lets two inputs be reordered.
Enabling it retains the selected Krea 2 checkpoint, sampler, and scheduler
while normalizing incompatible inherited settings to the eight-step, CFG-1
execution contract before submission. One selected character remains available
with its triggers. Studio also keeps only Style, Human control, and Image
control adapters carrying the server-published compatibility flag, and hides
unapproved choices while the mode is active. Disabling it restores the prior
form settings during the mounted session; after a reload the draft still
restores the references and validated Style Reference settings. Concrete images
never enter recipes.

Studio groups generated-reference Visual Relay and uploaded references under
**Visual guidance** inside **Image pipeline**, next to **Output processing**,
because both affect the same image path. Guidance appears only for compatible
output processing; a preset that enables tiled redraw turns guidance off and
hides it, while Base only, SeedVR2, and Blend remain compatible. Each relay mode
also publishes its compatible diffusion models, so changing checkpoints removes
unsupported choices before submission. Its two sources remain mutually
exclusive behind one master switch. When enabled, Studio asks for either
**Two-stage** or **Reference image** and renders only that source's controls:
Visual Relay generates an intermediate image first, while an upload replaces
that first stage with the user's prepared image. References parked by an
automatic compatibility change remain in the tab draft and return when the
user re-enables the compatible source; explicitly choosing Two-stage still
clears the uploaded reference. An uploaded reference uses Krea 2's `structure`
reference mode: the image goes directly through Depth Anything V2 Large,
grounded image conditioning, and the pinned Krea 2 Depth ControlNet-LoRA
before target sampling. The per-job request is:

```json
{
  "prompt": "Turn this composition into a paper diorama",
  "references": {
    "mode": "structure",
    "images": { "structure": ["32-character-reference-id"] },
    "variant": "fast",
    "strength": 1.0
  }
}
```

`variant` accepts `fast` or `fidelity` and defaults to `fast` when omitted. Fast uses grounded image conditioning plus
Depth. Fidelity atomically adds the pinned Identity Edit adapter and a clean
source latent with the configured reference boost, preserving identity and
source detail more strongly at additional runtime and VRAM cost.

Depth control uses batch size 1 and CFG 1, accepts strengths above 0 through
2, and cannot be combined with generated-reference Visual Relay, a separate
Identity Edit request, negative guidance, seed variance, prompt adherence,
or tiled redraw. The direct target is capped at 4.3 million
pixels; SeedVR2 can enlarge the result afterward. Queue snapshots retain the
opaque reference id and variant across restarts and protect active
references from pruning. Generation metadata records the input hash, reference
mode, variant and strength, Identity/clean-latent settings, pinned models, and
`control_source`, `control_depth`, and `base` stages.

The optional scene is a composition and environment reference, not a second
identity input. It can compete with an incompatible generation prompt, so omit
it when the prompt defines a different setting or layout.

Composing and watching share one
page: a compact 52 px sticky top bar carries navigation together with service
state, the current stage, and concise background-lane counts. It avoids a
full-width divider or duplicate progress hairline; its Queue button opens a
right-side drawer with the source or theme lane above a dense, filterable list
of submitted jobs. Studio, Gallery, Compare, and every other main route share
one `workspace-canvas` background token, while cards, inspectors, media, and
the top bar retain their intentional elevation surfaces. Those surfaces use
one semantic palette across views: `chrome-surface` for navigation,
`panel-surface` for drawers and inspectors, `control-surface` for inputs and
buttons, and `media-canvas` behind images. The drawer only
opens when it is asked for, so submitting a prompt confirms with a
notification instead of sliding a panel over the composer. When a render
finishes, its notification is itself the button: clicking anywhere on the
message opens the gallery with that image already on screen in the viewer. Queue rows lead
with the output or current state plus one clipped line of size, runtime or steps,
and age. Hovering or focusing the row exposes its prompt, model, pipeline, seed,
files, and exact timeline without widening the drawer, while expanding it keeps
the complete settings available. Compact labelled icon actions can open the
output, send the prompt and settings back to the composer, retry a failed render
with its exact original request, or cancel a job that has not started yet, and a
banner above the list clears the entire backlog behind one confirmation while
leaving running work to finish. The composer
uses a flat, paper-and-graphite workspace with a deep-green accent, shared
with Gallery and Compare in both light and dark themes. The workspace starts
with its recipe controls, without promotional headings or introductory copy.
Visible interface copy is task-oriented rather than implementation-oriented:
navigation names the destination action, background work is shown as jobs and
renders, advanced Studio fields describe their effect, and comparison review
choices state the recommendation they record.
On a desktop, the prompt canvas and configuration inspector scroll
independently. **Describe image** and **Generate** sit directly below the prompt
editor; image description opens as a focused dialog instead of expanding the
canvas. Narrow viewports use a single document flow: prompt, actions, then
configuration, without a floating action bar. Short desktop windows keep both
columns and allow the page to scroll when needed. Text editors use a single
border that changes color on focus, without an additional outline.
Size is chosen as a framing rather
than as pixels: a **Framing** dropdown lists every aspect ratio the service
publishes without exposing its internal base dimensions. Each entry leads with
a rectangle drawn to that ratio, so the shape of the render reads before any
technical settings do; descriptive names ("Widescreen", "Portrait Photo") are
dropped because the glyph already communicates the shape. Because a dropdown mounted in the narrow
settings rail would otherwise truncate its own options, every menu measures its
content and grows past its trigger, hanging from the trigger's right edge when
it would otherwise run off screen. The selected pipeline preset owns the base
render budget. **Tiled redraw** and **Maximum detail** both use the source
workflow's 1.5 MP base, 2× tiled redraw, and ColorMatch front half. **Maximum
detail** continues through SeedVR2 with a 4096 long-edge cap and the
4x-UltraSharpV2 Lite blend at factor 0.4; the bypassed SkinContrast branch from the source
workflow is not reproduced. Studio shows the calculated final output dimensions
directly below the ratio and preset while keeping base pixels, stage toggles,
models, factors, and other enhancement parameters internal, except the direct
model-upscale recipe's model and output longest side.
When the selected preset includes the final blend, a compact read-only blend
row appears in the same **Image pipeline** section; presets without that
stage omit the row entirely.
There are no manual width and height fields; a remix carrying a size this
deployment no longer offers gets its own **Custom** entry rather than leaving
the control looking unset. Standard **Steps** use a slider over the model's tuned band (6-12 for Krea 2,
defaulting to 8); Fast stores its fixed four-step
distilled contract in recipes. There is no seed field at all, because a fresh
random seed is what an interactive
composer almost always wants; a remix that carries an exact seed says so in a
small status strip with a **Randomize** action, so reproducibility stays
available without occupying the rail. Independently collapsible, framed sections separate **Base generation**,
**Style**, **Character**, **Refine & upscale**, **Image enhancements**,
**Negative prompt**, and **Saving**.
Each section shows its current values in a compact summary; **Expand all** and
**Collapse all** support detailed editing.
Closing a section never discards its settings, and validation reopens the
affected section and focuses its invalid control. The model is a
dropdown of recognized checkpoints of every installed model family under
`diffusion_models`, the **LoRA stack** blends installed adapters compatible
with the selected model together with an
independent strength slider each, spanning **-10 to 10** in 0.05 increments.
Negative strengths reverse the adapter contribution; recipes, defaults, and
image or job remixes preserve the signed values. CFG stays with Base generation,
while the negative prompt and negative-guidance controls share their own
section. Its editor is a
single-line text box with no resize handle; existing or pasted line-separated
concepts appear with comma separators. An untouched empty field shows
`Artifacts, text, blur` in full and fills it as editable text on first focus,
after service defaults have loaded. Existing prompts and explicitly cleared
values are preserved; the suggestion is not submitted unless accepted by
focusing the field. The identity-edit
adapter is deliberately absent from that list: the pipeline attaches it itself
whenever edit mode runs and discards any manual copy, so offering it would only
invite a selection the renderer overrides. The rail earns its width rather than
spending it: short controls are inspector rows with the label beside the
control instead of stacked above it, so every control in a panel lands on the
same edge and costs one row rather than two, and only the step slider, the
prompt fields, and the LoRA stack take the full width. Per-field guidance lives
in the label's info affordance instead of a standing line of prose under every
control, so the settings that matter stay on screen together; the hint text is
still attached with `aria-describedby`, so assistive technology reads it
whether or not the bubble is open. Configuration controls and their portalled
menus share a compact type scale; touch devices keep larger targets and readable
input text. Dropdown menus are rendered in a
portal, so no panel can clip them. Every overlay is portalled to the document
body for a second reason as well: the view wrapper animates a transform, and a
transformed ancestor becomes the containing block for `position: fixed`, which
otherwise anchored a dialog to the scrolled page instead of the viewport and
stretched it to the full height of the gallery.

The Studio treats reusable generation setups as **recipes**, not as another
advanced-settings subsection. A compact recipe bar spans the prompt canvas and
settings inspector: selecting one restores framing, step count, checkpoint,
LoRA stack and trigger choices, guidance, sampler, scheduler,
enhancement, and output settings. The positive prompt remains independent on
the canvas, never marks a recipe as modified, is never saved in a recipe, and
survives recipe switches. The negative prompt remains recipe data because it is
part of negative-guidance sampling. Recipe save buttons appear only when
settings require a decision. Editable recipes expose **Discard changes** and
**Save changes**; modified Original and temporary settings expose **Save as new
recipe** instead. Clean recipes show no save action. Low-frequency duplication,
default selection, and deletion live in a compact More menu. Naming or
duplicating opens a focused dialog with name and optional description; failed
saves retain both fields for correction. Choosing another recipe while settings
are modified opens a blocking dialog with Save and switch, Discard and switch,
and Cancel; Original and temporary settings can be named and saved as a copy
without leaving that dialog. Delete and **Set as default** use focused
confirmation dialogs rather than surprise actions or expanding the recipe bar.
Deleting preserves the current canvas settings as temporary work unless they
exactly match another saved recipe. The
built-in **Original** recipe is an immutable recovery point seeded during first
initialization: it cannot be updated, renamed, or deleted. Setting another saved
recipe as default changes only the persisted default pointer, so Original and
the selected recipe both remain intact. New submitted jobs and source/theme
renders immediately use the selected default without rewriting TOML or
restarting the service. TOML retains operational settings and the stable
internal `default-recipe-id` used to identify Original; source paths, state,
device/API settings, and source/theme output layout never become recipe data.
Recipes and the active default pointer live in
`state-dir/recipes.json`, written via a sibling temporary file,
because they are user data rather than service topology.
The recipe store and `/v1/recipes` contract use Recipe terminology
consistently.

The codebase carries no compatibility readers, aliases, or migrations for older
stored formats: each store accepts only its current schema (job requests 24,
generation manifests 20, comparison runs 3, source index 8, theme progress 3,
idle generation state 2, recipes 4, workflow templates 2, workflow runs 2,
edit sessions 1; see the `*_SCHEMA_VERSION` and
`*_STORE_VERSION` constants). When a
stored format changes, operators reset the job queues instead — export queued
and running jobs, retire the job databases (dropping completed jobs and
comparison runs), install the new release, and resubmit the exported jobs
through `POST /v1/jobs` so the current schema and configuration apply. The
installer refuses, before it drains the running service, a release that
cannot open a store (`imago --check-stores`), so the reset comes first. The
source index is not part of that reset because it records which prompt-file
lines have already rendered.

Gallery and Compare start with compact task controls instead of introductory
headings. Gallery keeps thumbnail density in a compact picker alongside search
and filters. Compare places Template matrix and LoRA strength sweep planners
beside run history in a collapsible right sidebar. One to eight compact
configuration cards combine one model with an ordered LoRA stack; secondary
explanations use help tooltips, and the sweep renders its schedule as
scan-friendly chips. Selecting a retained comparison closes the sidebar for an
unobstructed result surface, and selecting an image opens a fixed, full-viewport
single/group viewer. That viewer has no dedicated top bar: title, mode,
navigation, and close controls live in a compact adaptive side or bottom
region together with the selected result's metadata, purpose, and check items.
An `i` control on the selected image opens only its prompt in a scrollable
translucent layer over that image, matching the compact Comparison grid
interaction without changing the image layout. The viewer enumerates
row/column and right-edge/bottom-edge placements for every viewport shape,
maximizes the complete uncropped image
area, and uses a source-ratio grid with zero gaps or rounded corners between
results. Only complete regular grids are eligible, so a three-image group uses
a `3×1` or `1×3` strip instead of a `2×2` grid with a black unused cell. The
strip fills one available axis and remains centered on the other. The reserved
image track and panel placement are independent: the
panel itself is physically anchored to `top/right/bottom: 0` for a side layout
or `left/right/bottom: 0` for a footer layout, so centering and subpixel sizing
of either a single image or a same-case group cannot pull controls away from
the viewport edge. New and recent work share the sidebar through tabs. The
sidebar and result surface are
independent scroll regions, including while the sidebar is collapsed, and the
result surface uses four edge-to-edge images per desktop row. Result
annotations use a compact caption below each image rather than covering
evaluation pixels. Single images and result grids are centered on both axes
within the available image region. Grid, tile, media, and image boxes have no
gap, padding, or margin, so multi-image layouts always have at least one
directly joined row or column. The layout marks the axis that must touch both
edges and CSS forces that stage dimension to its grid track's exact `100%`,
avoiding paired subpixel gutters after centering. Single images and
same-ratio groups fill their already source-ratio-matched cells directly;
mixed-ratio groups retain contained images. The adaptive panel centers its
selected-result metadata, purpose, and checks within the available panel
content area.

The result toolbar has a dedicated Review switch. Review is off by default and
the review region is then absent from both the DOM and the result layout, with
no reserved height beneath the grid. Turning it on inserts the review region
flush beneath the result grid, where the blind-review control, case rows, and
overall decision form make one continuous, gap-free surface. Each case remains
independently collapsible, and unsaved drafts survive toggling the panel or
changing retained runs. JSON and Markdown exports live in the adjacent
overflow menu instead of occupying permanent toolbar buttons. Review and
overflow use the same compact icon-button geometry, with Review's active state
showing whether the panel is enabled. The result and planner headers share one
fixed height and surface treatment, so their dividing line stays aligned. Any
viewport space beyond a short result grid belongs to the ordinary results
canvas rather than a hidden review container. That canvas uses the same
`paper-sunk` background as the image grid, so there is no color seam below the
last row; only an enabled, rendered review panel paints a review surface. The
review form uses fixed-height, non-resizable note fields, a compact save action,
side-by-side variant defect groups, and a one-row overall decision/notes/action
layout when width permits; its container query collapses that layout cleanly
for narrow result areas.

On a wide screen the viewer uses a one-row 112–132 px bottom band when that
gives larger images; its metadata, purpose, and checks occupy the left side,
while the single/group browsing controls occupy the far-right side. A side
control panel is used only when it produces more complete image pixels; in that
right-side form, metadata stays centered while the entire title, single/group,
paging, and close control block is anchored at the lower-right. Narrow bottom
layouts stack metadata first and browsing controls at the very bottom, so
nothing is pushed past the viewport. The selected image's
prompt layer scrolls independently when its content exceeds the image. Images can be
paged by swiping the picture sideways as well as by the arrows and arrow keys.
A swipe has to travel at least 56 px and be clearly more sideways than vertical,
so a tap on a control and a vertical scroll of the prompt layer both still do
what they say; mouse drags are ignored so text selection keeps working.
Controls sized for a dense desktop rail — the segmented filters, the flag and
favourite badges, the small buttons — grow to a 36 px minimum wherever the
pointer is coarse, and the label info affordance keeps its glyph size while its
pressable area extends past it, so the inspector rows keep their alignment.
Every hint uses an in-app tooltip
instead of the platform `title` bubble, so hints appear instantly and share the
interface typography. Studio can optionally queue every non-empty prompt line
as a separate job with the same generation settings. This multiline mode
accepts up to 2 MiB of UTF-8 text in total while retaining the submitted-job
limit of 32,768 characters for each individual line. **Describe image** opens an inline panel within the
prompt workspace, without a modal, focus trap, or page scroll lock. It accepts a PNG,
JPEG, or WebP from the file picker, drag and drop, or an image pasted directly
into the prompt field. The service passes it in memory to the resident
Qwen3-VL-4B vision model and returns an editable, generation-ready description;
the existing prompt is not replaced until the user explicitly chooses
**Use as prompt** or **Replace prompt**. Uploads are limited to 20 MB and 40
megapixels, are never written to disk, and are serialized with generation so
the vision request cannot race the renderer for GPU memory. A request waits for
the active render to finish, then runs before the next background source/theme
item so a continuous queue cannot starve the interactive action. The
interface subscribes to `GET /v1/events`, so worker progress, queue
transitions, and new images are pushed rather than polled; job outcomes surface
as keyed notifications. A normal job replaces its queued notification through
generation and completion, while every image in one comparison run updates one
shared comparison notification. Polling resumes
automatically only when the stream is unavailable. Gallery tiles stream 256/512
px WebP thumbnails through `srcset`, opening an image loads a 1024 px WebP
preview, and the original file is fetched only when the full resolution or a
download is requested. Original and thumbnail URLs carry the image record's
opaque `revision` token, and versioned thumbnails are served as immutable with
a long `max-age`, so a repeat visit renders the grid from the browser cache
without a single round trip; replacing a file changes the token and URL. Every
image response also carries an `ETag`, the server speaks HTTP/1.1 with
keep-alive and disables Nagle delays so small responses do not stall on a
reused connection. Thumbnail encoding runs outside the catalog lock behind a
per-file gate and a shared four-encode limit, so concurrent tiles are encoded
in bounded parallel work and a duplicate
request waits for the in-flight encode
instead of repeating it. Tiles are also encoded ahead of demand rather than on
first sight: publishing a rendered image queues its gallery sizes on a small
pool of daemon workers, and the service warms whatever the existing library is
still missing once at startup. Visible requests take priority over newly
published images, which take priority over background library warming.
Generating a tile costs roughly 90 ms, almost
all of it decoding the 4096 px original, which a gallery page would otherwise
pay for every visible image at once — measured on this catalog it moved the
median tile from 622 ms to 29 ms. When a larger tile is already cached the
smaller sizes downscale that instead of decoding the original again, which is
about four times cheaper. The listening socket also raises its accept queue
well above the 5 that `socketserver` defaults to; an overflowing queue is
dropped rather than refused, so a burst of connections used to stall on a
client's SYN retransmission for a full second.
Completed output paths are inserted into the catalog
directly before the image event is published; periodic directory scans still
recover external filesystem changes without putting a full walk on every
render's critical path. Scans run outside the record lock and merge concurrent
publications and deletions before replacing the snapshot. Sorted catalog
views, revision-keyed metadata, and search documents are reused; a bulk action
reconciles missing IDs once and removes cached thumbnails in one directory
pass rather than once per image. Startup backfill also prunes orphaned and
obsolete-revision thumbnail files after
a complete catalog scan; it also removes interrupted thumbnail encodes older
than an hour. In-flight encodes, active revisions, and unrelated files are
preserved. On the roughly 700-image local catalog,
requests separated by the reconciliation interval fell from 149-173 ms to
43-71 ms.

Memoized workspaces and image cards also keep worker
status updates and unchanged catalog records from rerendering the gallery. The
grid mounts only viewport rows plus a small overscan and any focused row;
loaded image records remain available for range selection and viewer paging.
Row geometry follows the measured responsive CSS grid, with scroll anchors and
keyboard focus preserved when rows are retired.
The production build emits gzip sidecars for hashed JavaScript and CSS assets;
the service negotiates them with representation-specific ETags and `Vary:
Accept-Encoding`. The original files remain available for clients that do not
accept gzip. Generation-data responses also support conditional ETag requests.

Gallery search runs against the complete server catalog — including unloaded
pages — and matches prompts, negative prompts, filenames, folders, and model
names, with separate Studio and Source filters. Metadata search documents are
indexed lazily by image revision so normal browsing has no indexing cost and
repeat searches do not reopen image files. The checkbox button in the Gallery
header turns the grid into a selection surface: clicking a tile marks it
instead of opening it, shift-clicking extends the run from the last marked
tile, and **Select loaded** takes everything fetched so far. The selection can
then be downloaded as one ZIP grouped by origin or deleted in a single request
behind a confirmation, which keeps clearing a bad batch to a couple of clicks
rather than one dialog per image. Bulk delete answers what to throw away; the
heart on a tile answers what to keep. Saved images are marked by an empty
object under their area's `.favorites/` in the blob store, so a mark survives a
restart, and the heart in the Gallery header filters the grid down to them.
Marks are written through optimistically and roll back with a notification if
the service rejects one. A deleted image keeps its mark in the trash, so a
restore brings it back marked, and the favourites count only includes images in
the gallery.
The image dialog keeps every control — browsing, favourite, describe, full
resolution, download, delete, and close — on one icon toolbar above the
artwork, split by a hairline into creative actions and file utilities, so
nothing overlaps the image and the metadata column scrolls independently
beside it. Each fact is stated once: the header carries the filename, origin,
true pixel size, format, byte size, and modified date, plus a badge saying
whether the preview or the original is on screen, and clicking the filename
copies the full path. The side column opens on a single **Prompt** panel with a
**Recorded** / **Described** toggle rather than two lookalike prompt blocks, so
the stored prompt and a fresh description share one surface and both can be
copied. **Describe** reads the image with the same resident Qwen3-VL-4B model
as the composer, but by catalog id, so an existing render is turned back into
an editable prompt without uploading a single byte; it switches the panel to
the **Described** tab so the result is never hidden below the fold, and can be
sent straight to the composer as a remix. Delete confirmation is anchored
directly under the header instead of inside the scrolling column, so pressing
Delete always shows its prompt. When portable generation metadata is present,
its Remix action sends the prompt, exact seed, dimensions, and compatible
sampling settings back to Studio for review without submitting a job
automatically.
The interface ships a light and a dark
theme in an "aurora studio" look — cool graphite neutrals lit by a fixed
violet-to-cyan gradient field, soft squircle surfaces, pill controls, and a
violet-to-fuchsia accent ramp — with locally vendored Inter and Space Mono
webfonts, so it never issues an external request. The UI is a prebuilt static bundle inside the Python package;
production deployment does not install Node.js or run a frontend build.

Local clients can submit a prompt plus an allowlisted `params` object and an
optional safe output subdirectory. Submitted jobs form a persistent
high-priority FIFO lane: an idle worker starts one immediately, while a busy
worker finishes its current source, theme, or submitted render and then runs
submitted jobs before taking more source/theme work. A running GPU call is
never interrupted.

Omitted parameters inherit the effective service configuration. At submission,
`"random"` is resolved to a concrete 64-bit seed and the complete
pixel-affecting generation configuration is stored with the job. A restart or
later TOML generation-setting change therefore cannot alter queued pixels.
Server-owned runtime settings—including `model-root`, device, output format,
and `media-dir`—are intentionally resolved from the current configuration
when the job runs. Unknown fields are rejected rather than silently ignored.
`model` is a model ID: a checkpoint path below `model-root/diffusion_models`
of at most a family directory and a file (for example
`krea2/krea2-moody-mix__v7.0-bf16.safetensors`), or a bundle's model ID such
as `moss_image_sft`; absolute paths, `..` and backslashes are rejected. Each
backend caches one runtime, so switching models replaces it; shared components
stay resident until residency evicts them (see Pipeline architecture).

| Job parameter | Accepted value |
| --- | --- |
| `seed` | Base-generation unsigned 64-bit integer or `"random"` |
| `workflow` | A workflow the selected model publishes in `/v1/defaults` (`standard`, or a model's own such as Krea 2's `fast` and `explore`); switching it applies that workflow's sampling |
| `width`, `height` | Supplied together, within the selected model's resolution policy (its side multiple, maximum side and pixel count; at most 4096 and 16,777,216 pixels by default) |
| `steps` | Integer from 1 through 100 |
| `batch_size` | Integer from 1 through 8: images rendered together from this prompt, seeds `seed` … `seed + n − 1`; defaults to the service's `batch-size`. Not accepted with drafts, Visual Relay, structure control, or Style Reference, and not stored in recipes |
| `model` | Existing model ID under `diffusion_models`, not a path |
| `loras` | Ordered array of at most 16 `{"name", "strength", "triggers", "trigger_disabled"}` objects; each name is an existing ID under `loras`, strength is finite with magnitude at most 10, and `triggers` is that LoRA's validated string bucket. `required_one` metadata requires exactly one published trigger unless the object explicitly supplies `triggers: []` with `trigger_disabled: true`; `optional` accepts an explicit subset. A top-level empty array disables every inherited adapter. |
| `negative_prompt` | String up to 32,768 characters; an empty string clears the service default. `(concept:weight)` weights are read only by models whose `/v1/defaults` backend entry sets `weighted_negative_prompt` (Krea 2); other models reject weighted syntax |
| `negative_guidance_strength` | Number from 0 through 1 |
| `negative_guidance_steps` | Integer from 1 through 100 |
| `cfg` | Positive finite number subject to the existing negative-guidance compatibility rules |
| `sampler` | One of the selected model's samplers (each model lists its own in `/v1/defaults`) |
| `scheduler` | One of the selected model's schedulers |
| `final_cleanup` | Boolean enabling edge-aware cleanup after blend and before tonal balance |
| `final_cleanup_strength` | Finite number from 0 through 1; `0.4` is the validated 4096-pixel default |
| `tonal_balance` | Boolean enabling color-preserving cast correction and conservative perceptual black/white-point mapping after all enhancement stages |
| `acceleration_mode` | `standard` or `turbo` |
| `decode_vae` | A bare VAE file name under `model-root/vae`, used only for the final decode |
| `vae_degrid`, `magic_prompt`, `snapback` | Booleans; accepted only by models that declare the toggle |
| `prompt_adherence_strength` | Number from 0 through 2 |
| `visual_relay_mode`, `visual_relay_source_prefix`, `visual_relay_target_prefix` | `off`, `fast` or `fidelity`, and prefixes of at most 4,096 characters |
| `restoration_mode`, `restoration_strength` | A restoration mode (see Optional restoration) and a number from 0 through 1 |
| `prompt_style`, `prompt_prefix` | A packaged prompt style, and a custom prefix of at most 2,048 characters |

Setting only `negative_prompt` does not implicitly enable negative guidance.
When the inherited strength is zero, submit
`negative_guidance_strength` as well.

Submitted images are written below `create/` in the workspace area
(`media-dir/workspaces/<id>/create/`); without `output.subdir` they go to
`create/<YYYY-MM>/`. Source and theme images use the owner workspace's
`batch/prompts/`. `output.subdir` is optional, relative, limited to 1,024
characters, and cannot contain hidden components or `..`, or start with a
service-owned directory (`create`, `workflows`, `edits`, `redraw`, `compare`,
`batch`). `media-dir` and `state-dir` must not overlap, and `media-dir` cannot
be the filesystem root.

Probe and benchmark scripts use `media-dir/evaluations`, outside all three
catalogued subdirectories, so their evidence is never indexed as user output.

Submitted prompts and state are stored in
`state-dir/.imago-submitted-job-queue.sqlite3`. On restart, a job that was
`running` is returned to `queued`; terminal jobs remain queryable. This gives
at-least-once execution: a hard crash after saving output but before recording
success can produce a duplicate on retry. Failed submitted jobs record their
error and normally leave the worker ready for later work. Because this lane
always has precedence, a continuous stream of submissions can delay file/theme
work.

The runtime opens only canonical Imago queue and state files under `/data/imago/state`.

The installer copies the repository's `imago.toml` (adding the
`/data/imago/prompts/**/*.txt` source) only when `/data/imago/imago.toml` is
absent, and never rewrites an existing file. Validation accepts only numeric
loopback `api-host`/`mcp-host`, and source service mode requires
`reconcile-interval` greater than zero.

Deployment validates an inactive release before stopping the running service.
Unknown request or configuration fields are rejected, including in completed
jobs. Keep runtime state separate between installations.
Every installer-managed model, state, output, probe, and log path must resolve
to a strict descendant of `/data`; `/data` itself and paths outside that mount
are rejected before ownership or sandbox changes. The shared
`/data/imago/imago.toml` must be a regular file, not a symbolic link.
During release-to-release upgrades, the drain phase lets the worker finish and
commit its active render without claiming new source, theme, or submitted
work. During drain and new-process startup, every mutating API request returns
HTTP 503 so rollback cannot discard a newly accepted job, recipe update, or
other state change. Source queue reconciliation finishes before
the new process reports healthy. The service also validates the configured
device, model resources, and output writability before reporting ready; missing
prerequisites are retried while HTTP remains available for diagnostics. It does
not dispatch work until readiness succeeds and the deployment transaction clears. The active-release symlink changes atomically; a failed
health check selects the previous release and restores the pre-cutover state
snapshot (the source, submitted and idle queue databases plus the recipe,
favorite, workflow-template, idle and theme files) before restarting it. Installation sets ownership only on approved installed
files and required directories; it does not recursively traverse the output
library, thumbnail cache, or release environments.

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Serve the bundled local Imago Studio interface |
| `GET /health` | Returns HTTP 200 when rendering prerequisites are ready and 503 while starting, degraded, or stopping; startup prerequisite failures include `readiness_error` |
| `GET /v1/status` | Process instance ID, active mode, worker stage, current source/theme item, queue progress, uptime, last error, and `readiness_error`; also `ready`, `source_paused`, `eta_seconds`, `idle_queue`, `last_outputs`, disk `storage`, and `invalid_source_files` (`{path, error}` for each prompt file the source queue skips until it is fixed) |
| `GET /v1/performance` | Bounded process-local stage wall/CUDA timings, queue wait, and model load/switch samples with P50/P95/max; no prompt text or paths |
| `GET /v1/memory` | GPU-resident model components, the last admissions, pinned host memory (parked components, kept copies, budget) and how component requests were served (resident, restored from host memory, loaded) |
| `POST /v1/jobs/{id}/promote` | Enhance a succeeded lossless draft without rerunning diffusion; accepts optional `enhancement` |
| `POST /v1/source/pause` / `POST /v1/source/resume` | Pause or resume source dispatch without interrupting the active render or foreground jobs |
| `DELETE /v1/jobs/{id}` | Cancel queued work immediately (HTTP 204) or request running foreground cancellation at the next safe stage (HTTP 202); HTTP 409 once it is finished |
| `GET /v1/events` | Server-sent event stream of `hello`, `status`, `jobs`, and `images` frames; resume with `Last-Event-ID` and inspect `hello.replay_complete`. `hello.status` and `status` frames include cached disk `storage`, and `jobs` frames carry a resource `scope` (`kind`, `id`) for targeted UI refreshes |
| `GET /v1/defaults` | Return the active default recipe plus `default_recipe_id`, `original_recipe_id`, composer `limits`, deployment-specific framings, Identity, Style Reference, and structure-control availability, versioned enhancement presets, normalized `backend_families` + `model_backends` references, conventional upscalers, and SeedVR2 checkpoints |
| `GET /v1/loras` | Return installed public LoRA collections and items with strong `ETag` / `If-None-Match` (`304 Not Modified`) caching |
| `PUT /v1/defaults` | Select a saved `recipe_id` as the default and apply it to subsequent submitted and source/theme renders without mutating either recipe |
| `GET /v1/recipes` | List prompt-free recipes plus the active `default_recipe_id` and immutable `original_recipe_id` under the state directory |
| `POST /v1/recipes` | Save a named recipe containing a complete validated generation setup; the positive prompt is intentionally excluded |
| `PUT /v1/recipes/{id}` | Replace a saved recipe while retaining its stable id and creation timestamp; Original is immutable |
| `DELETE /v1/recipes/{id}` | Delete a named recipe that is neither Original nor the active default |
| `GET /v1/comparisons/options` | Return installed model/LoRA targets with evaluation status and the versioned scenario/profile/protocol catalog with `ETag` / `If-None-Match` (`304 Not Modified`) caching |
| `GET /v1/comparisons?limit=20` | Return newest persistent comparison run summaries (`limit` accepts 1–100) |
| `POST /v1/comparisons/preview` | Resolve coverage, exact prompts, sampling and strength schedules, render/pixel budgets, and a stable plan fingerprint without creating jobs |
| `POST /v1/comparisons` | Atomically queue a built-in template matrix for one to eight unique model-plus-LoRA configurations, or one matched-seed LoRA strength sweep; an optional preview fingerprint rejects stale plans, output is forced to base-only WebP, and sensitive templates, prompts, or LoRAs require explicit opt-in |
| `GET /v1/comparisons/{id}` | Reconcile a stored comparison plan with its durable jobs and resolve completed outputs into normal catalog image records |
| `PUT /v1/comparisons/{id}` | Rename only the retained run's mutable display name |
| `DELETE /v1/comparisons/{id}` | Delete one terminal run and its exact comparison output tree; active runs return HTTP 409 |
| `GET /v1/workflow-templates` | List built-in (loaded declaratively from `backend/imago/workflow_catalog/*.json` with full `i18n` and `produces`/`accepts` chaining tags) and user-created guided workflow templates along with dynamically resolved `eligible_models` and capability-ranked `recommended_model`, with `ETag` / `If-None-Match` (`304 Not Modified`) caching |
| `POST /v1/workflow-templates` | Save a custom guided workflow template (`fanout`, `per_image`, or `prompt_file`) with optional `variables` (`text`/`select` using `{value, label, i18n?}` options), per-shot canvas dimensions, `produces`/`accepts` tags, and default `reference_variant` / `reference_strength` |
| `PUT /v1/workflow-templates/{id}` | Update a user-created workflow template; built-in templates are immutable |
| `DELETE /v1/workflow-templates/{id}` | Delete a user-created workflow template; built-in templates return HTTP 409 |
| `POST /v1/workflow-references/from-images` | Promote one or more existing Gallery catalog image IDs directly into `IdentityReferenceStore` as `source`, `identity`, or `mask` references (server-side, without re-uploading from the browser) |
| `POST /v1/workflow-runs/preview` | Compile a template submission (including `variables`, per-shot aspect/size overrides, `reference_variant`, and `reference_strength`) into resolved per-item prompts, dimensions, seeds, and references without enqueueing jobs |
| `POST /v1/workflow-runs` | Atomically create a workflow run and submit all compiled items to `SubmittedJobQueue` under `workflows/<run_id>/` while protecting bound references from eviction |
| `GET /v1/workflow-runs?limit=20` | List newest workflow runs with live reconciled status counts; `limit` accepts 1–200 |
| `GET /v1/workflow-runs/{id}` | Return a single workflow run with per-item live states, compiled prompts, seeds, bound variables, and resolved output catalog image records |
| `POST /v1/workflow-runs/{id}/export-references` | Promote completed workflow run outputs (confined to catalog output roots) into `IdentityReferenceStore` as `source` (preserving RGBA alpha) or `identity` references for chaining into a second workflow stage |
| `POST /v1/workflow-runs/{id}/items/{index}/retry` | Enqueue a replacement job for one item (optionally overriding `prompt` or `seed`), reusing the run's protected references |
| `POST /v1/workflow-runs/{id}/cancel` | Cancel all still-queued jobs belonging to a workflow run |
| `DELETE /v1/workflow-runs/{id}` | Delete one non-active workflow run record and release its reference protection; active runs return HTTP 409 |
| `POST /v1/workflow-runs/{id}/promote` | Promote succeeded draft items (`item_indices`, optional `enhancement`); HTTP 202 |
| `POST /v1/workflow-runs/{id}/retry-failed` | Requeue every failed item; HTTP 202 |
| `POST\|DELETE /v1/workflow-templates/{id}/preview`, `GET /v1/workflow-templates/{id}/previews/{file}` | Set, clear, or serve a template's preview images |
| `GET /v1/models` | The model catalog: declared bundles and installed local finetunes with `selectable`, `tasks`, and `reference_modes` |
| `GET /v1/jobs/{id}/program` | The job's resolved execution plan |
| `POST /v1/program/preview` | Like `/v1/generation/validate`, with an optional prompt |
| `GET\|POST /v1/edit-sessions`, `GET\|PATCH\|DELETE /v1/edit-sessions/{id}` | List, create, read, rename (`PATCH` with `{title}`), or delete conversational edit sessions on an uploaded or Gallery source |
| `POST /v1/edit-sessions/{id}/turns`, `POST /v1/edit-sessions/{id}/turns/{turn}/retry\|promote` | Queue an edit turn, retry it as a sibling attempt, or promote it to final 4K output |
| `GET /v1/regions/capabilities`, `POST /v1/regions/detect\|segment\|redraw\|save`, `GET /v1/regions/previews/{id}` | Face, hand and object detection, SAM 2.1 segmentation, and masked region redraw; saved results go to `media-dir/workspaces/<id>/redraw/` with a `region_redraw` manifest whose `rounds` list each redraw round |
| `GET /v1/capabilities` | Model-specific composer policies and shared typed finish ports. |
| `POST /v1/generation/validate` | Preview the same plan as submission without enqueueing or loading models. |
| `POST /v1/edit-references?kind=source\|mask` | Upload a lossless source or mask for generic editing; existing `/v1/identity-references/{id}` URLs can read either. |
| `POST /v1/jobs` | Queue a prompt with optional `params`, complete normalized `enhancement`, optional `references` selecting one of the model's declared reference modes (`mode`, uploaded ids by role in `images`, optional `edit_mask`, and optional `strength`, `variant`, `resolution` and `use_source_size`), and `output` (`subdir`, optional `format`); return HTTP 202 with requested and effective settings. `effective.params.width/height` are the base render canvas, while `effective.output.width/height` are the final pipeline output dimensions. |
| `POST /v1/jobs/batch` | Queue up to 100 jobs in one round trip via `{items: [...]}` or `{job, repeat: N}`; returns HTTP 202 with `{jobs, errors}` for partial or full success, or HTTP 400 when every item fails validation |
| `GET /v1/jobs?limit=50&cursor=ID` | Newest-first submitted jobs plus state counts; `limit` accepts 1–200 |
| `GET /v1/jobs/{id}` | Return submitted job state, timestamps, attempts, output paths, or error |
| `DELETE /v1/jobs?state=queued` | Drop the whole backlog and return `cleared` plus fresh counts; running work is left to finish |
| `GET /v1/images?limit=50&cursor=ID&q=TEXT&origin=create&favorite=true` | Newest-first catalog plus filtered `total` and the catalog-wide `favorites` count; `q` matches paths and embedded prompt/model metadata, `origin` accepts `create`, `workflow`, `edit`, `redraw`, `batch`, or `idle`, and `favorite=true` narrows to saved images |
| `GET /v1/images/resolve?path=…` | Resolve a result's store key (as listed in job and run results) to its exact catalog image |
| `POST /v1/images/describe` | Describe one raw PNG, JPEG, or WebP upload with resident Qwen3-VL-4B; returns an editable generation prompt and image dimensions |
| `POST /v1/identity-references` | Validate and preprocess one raw PNG, JPEG, or WebP managed input for Identity Edit, Style Reference, or structure control; persist it under the state directory and return its opaque id, prepared dimensions, and preview URL |
| `GET /v1/identity-references` | Return up to 24 most recently uploaded prepared references |
| `GET /v1/identity-references/{id}` | Return one prepared local managed reference by opaque id |
| `GET /v1/identity-references/{id}/thumbnail` | Return a cached 128 px WebP picker thumbnail for one prepared reference |
| `POST /v1/images/delete` | Delete up to 500 catalog images by id; returns `deleted`, `missing`, and `failed` identifiers |
| `POST /v1/images/archive` | Stream up to 500 catalog images back as one ZIP grouped by origin; HTTP 413 above 1 GiB |
| `GET /v1/images/{id}?rev=REVISION` | Download the original image; catalog responses supply the current versioned URL |
| `GET /v1/images/{id}/thumbnail?max_side=512&rev=REVISION` | Cached WebP thumbnail; defaults to 512 and accepts 1–1024 without upscaling |
| `GET /v1/images/{id}/generation-data` | Extract the embedded imago reproducibility manifest as JSON |
| `POST /v1/images/{id}/describe` | Describe an image already in the catalog without re-uploading its bytes |
| `PUT /v1/images/{id}/favorite` | Mark an image as saved; idempotent, and returns the record plus the new total |
| `DELETE /v1/images/{id}/favorite` | Remove the mark; idempotent |
| `DELETE /v1/images/{id}` | Permanently remove the image and cached thumbnails |

The status instance ID changes on every service start. Studio watches it through
the event stream and fallback status polling, then reloads itself after a
deployment so an older tab cannot keep stale models, recipes, or API behavior.

```bash
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/v1/status
curl http://127.0.0.1:8787/v1/defaults
curl -N http://127.0.0.1:8787/v1/events
curl -H 'Content-Type: image/png' --data-binary @reference.png \
  http://127.0.0.1:8787/v1/images/describe
IDENTITY_ID="$(
  curl -sS -H 'Content-Type: image/jpeg' --data-binary @subject.jpg \
    http://127.0.0.1:8787/v1/identity-references |
  python -c 'import json,sys; print(json.load(sys.stdin)["reference"]["id"])'
)"
STYLE_ID="$(
  curl -sS -H 'Content-Type: image/png' --data-binary @style.png \
    http://127.0.0.1:8787/v1/identity-references |
  python -c 'import json,sys; print(json.load(sys.stdin)["reference"]["id"])'
)"
curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H 'Content-Type: application/json' \
  --data "{
    \"prompt\":\"Create a photo of this person at a night market\",
    \"references\":{\"mode\":\"identity\",\"images\":{\"subject\":[\"$IDENTITY_ID\"]}},
    \"params\":{\"width\":1408,\"height\":1408}
  }"
curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H 'Content-Type: application/json' \
  --data "{
    \"prompt\":\"A glass observatory at dusk\",
    \"references\":{\"mode\":\"style\",\"images\":{\"style\":[\"$STYLE_ID\"]}}
  }"
curl 'http://127.0.0.1:8787/v1/jobs?limit=20'
curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H 'Content-Type: application/json' \
  --data '{
    "prompt":"A candid environmental portrait in a busy night market",
    "params":{
      "seed":"random",
      "width":1536,
      "height":1024,
      "steps":12,
      "loras":[{"name":"film-grain.safetensors","strength":0.6}],
      "negative_prompt":"blurry, distorted anatomy",
      "negative_guidance_strength":0.4
    },
    "output":{"subdir":"campaign-42"}
  }'
curl http://127.0.0.1:8787/v1/jobs/JOB_ID
curl -X DELETE http://127.0.0.1:8787/v1/jobs/JOB_ID
curl -X DELETE 'http://127.0.0.1:8787/v1/jobs?state=queued'
curl 'http://127.0.0.1:8787/v1/images?limit=20'
curl 'http://127.0.0.1:8787/v1/images?q=night+market&origin=create'
curl -o thumbnail.webp \
  'http://127.0.0.1:8787/v1/images/IMAGE_ID/thumbnail?max_side=1024'
curl http://127.0.0.1:8787/v1/images/IMAGE_ID/generation-data
curl -X POST http://127.0.0.1:8787/v1/images/IMAGE_ID/describe
curl -X PUT http://127.0.0.1:8787/v1/images/IMAGE_ID/favorite
curl -X DELETE http://127.0.0.1:8787/v1/images/IMAGE_ID/favorite
curl 'http://127.0.0.1:8787/v1/images?favorite=true'
curl -X DELETE http://127.0.0.1:8787/v1/images/IMAGE_ID
curl -X POST http://127.0.0.1:8787/v1/images/delete \
  -H 'Content-Type: application/json' \
  --data '{"ids":["IMAGE_ID_A","IMAGE_ID_B"]}'
curl -X POST http://127.0.0.1:8787/v1/images/archive \
  -H 'Content-Type: application/json' -o selection.zip \
  --data '{"ids":["IMAGE_ID_A","IMAGE_ID_B"]}'
```

JSON errors consistently use
`{"error":{"code":"...","message":"..."}}`. The image-list response contains
an `images` array, filtered `total`, a nullable `next_cursor`, and
`max_bulk_ids`, the most image IDs one bulk delete or archive may name; pass
the cursor unchanged with the same filters to fetch the next page. The job-list
response follows the same cursor convention
and also returns `counts` for `queued`, `running`, `succeeded`, and `failed`.
Status states are `starting`, `idle`, `running`, `degraded`, and `stopping`.
`GET /v1/events` pushes those transitions instead of requiring polling. It
opens with a `hello` frame carrying the current status snapshot, job counts,
a safe resume cursor, replay status, and the heartbeat interval, then emits `status` frames on
every worker transition, `jobs` frames on queue transitions with refreshed
`counts`, and an `images` frame when outputs land or images are deleted. Comment heartbeats
arrive every 15 seconds. Clients may resume after a drop by sending
`Last-Event-ID` (or `?last_event_id=`); missed events are replayed when they
are still buffered. `hello.resumed` reports that a cursor was supplied, while
`hello.replay_complete` reports whether its entire gap could be replayed; a
false value requires fresh job and image snapshots.
Consecutive `status` frames are coalesced so a slow reader receives the latest
state rather than a backlog, and the server accepts at most 32 concurrent
streams (`MAX_EVENT_STREAMS`), answering further attempts with HTTP 503 `too_many_streams`.
Job states are `queued`, `running`, `succeeded`, and `failed`. Job requests
must be UTF-8 JSON no larger than 64 KiB, contain only `prompt`, `params`,
`enhancement`, `references`, `output`, `draft`, and `promote`, and use a
non-empty prompt of at most 32,768 characters. Submission can
temporarily return HTTP 503 while a deployment health check is in progress.

The catalog is derived from the PNG, JPEG, and WebP objects in the blob store
below `media-dir` (`workspaces/<id>/` and `system/`; see
[storage.md](../architecture/storage.md)), so manual additions and deletions
are reflected without a database. Each image record includes an `origin`
(`create`, `workflow`, `edit`, `redraw`, `compare`, `batch`, or `idle`, the
first directory in its area) plus an opaque `revision`; IDs hash the area and
the path within it, while revisions change when the object behind an ID is
replaced. Hidden keys and unsupported files are excluded. Thumbnails are
objects under the area's `.thumbnails/`. Image IDs change if files are renamed.
A missing manifest returns 404; malformed or unsupported embedded data returns
422. Deletion moves the image into the area's `.trash/`, where it can be
restored for 30 days.
Deleting an image does not reset source/theme completion state, so it will not
automatically regenerate; use `--reset-status` when regeneration is intended.

`--generate-config` writes `imago.toml` in the current directory. Pass a
path to write elsewhere, for example
`imago --generate-config /etc/imago.toml`. The generated file contains
every operational default with comments plus a pinned pipeline selector;
profile-owned values stay in packaged, versioned definitions. Optional
`sources`, `theme`, and edit-reference entries are left commented. Existing
files are never overwritten.
Set `prompt-mode` to select one configured block; the other block is ignored.
A one-shot `--prompt` ignores both blocks but retains every generation setting
from the file.

Configuration schema 6 and all three profile header fields are mandatory;
files with any other schema are rejected.

Imago composes versioned base profiles with six enhancement presets:

| Enhancement preset | Fixed pipeline |
| --- | --- |
| `model-upscale@1` | Base → dedicated model upscale (`model-upscale-resolution`) |
| `base-only@1` | Base render only |
| `seedvr2@1` | Base → SeedVR2 |
| `seedvr2-blend@1` | Base → SeedVR2 → Blend |
| `tiled-redraw@2` | 1.5 MP base → 2× tiled redraw → ColorMatch |
| `tiled-redraw-seedvr2-blend@2` | 1.5 MP base → 2× tiled redraw → ColorMatch → SeedVR2 4096 → Blend 0.4 |

Five small service bundles select a base profile and a default enhancement
preset:

| Service profile | Enhancement |
| --- | --- |
| `fast@1` | `base-only@1` |
| `balanced@1` | `seedvr2-blend@1` |
| `maximum-detail@3` | `tiled-redraw-seedvr2-blend@2` |
| `visual-relay@1` | `base-only@1` |
| `visual-relay-4k@1` | `seedvr2-blend@1` |

Only the revision listed for each profile is packaged; a configuration that
pins any other revision is rejected. `maximum-detail@3` uses the 1.5 MP
source-workflow path. Every other declared bundle also gets a base and service
profile named after its bundle id, rendering that model with its own sampling
preset at 1 MP without enhancement. Identity Edit is a separate reference mode
and cannot be combined with tiled redraw. The deployed default is:

```toml
config-schema = 6
pipeline-profile = "balanced"
profile-revision = 1
```

Profiles are pinned: installing newer code does not silently change an
existing file. Applying a named profile moves the pin to its latest revision
and clears old overrides unless `--keep-pipeline-overrides` is supplied. Effective precedence is packaged
service bundle, then `[pipeline-overrides]`, then operational settings; a
configured `reference-mode` then fixes the settings and LoRAs that mode
declares. Inspect before generation
with:

```bash
imago --list-profiles
imago --show-profile balanced
imago --show-profile maximum-detail
imago --show-profile visual-relay
imago --show-profile visual-relay-4k
imago --config imago.toml --show-effective-config
```

Intentional pixel-affecting deviations belong only in the final table:

```toml
[pipeline-overrides]
steps = 10
sampler = "euler"
```

Supported aspect ratios are `1:1`, `2:3`, `3:2`, `3:4`, `4:3`, `4:5`, `5:4`,
`3:5`, `5:3`, `9:16`, `16:9`, `9:21`, and `21:9`. A random seed is chosen when the service starts; prompt
lines still receive durable source/content identities during that process, and
the resolved seed is written to image metadata. LoRAs are merged in listed
order and may each use a different strength. `dtype` controls model compute precision and VRAM;
`bfloat16` is recommended for the target A100, while `float16` is available
for hardware compatibility and `float32` mainly for debugging.

The final blend stage applies `blend-upscale-model`, resizes the reference with
Lanczos, optionally applies the configured 1× `blend-refiner-model`, and blends
the result into SeedVR2. Set `blend-refiner-model = ""` to skip refinement or
`run-blend = false` to return SeedVR2 directly.

The optional final-cleanup stage then suppresses weak high-frequency artifacts
while protecting structural edges. It is disabled by default and uses the
validated `final-cleanup-strength = 0.4` when enabled. Neutral tonal balance,
when enabled, runs after cleanup.

## First-party MCP server

Service mode also starts a first-party
[Streamable HTTP MCP](https://modelcontextprotocol.io/) endpoint at
`http://127.0.0.1:8790/mcp`. It is part of the main `imago` process, so
systemd startup, graceful drain, double-slot release switching, and rollback
cover the REST and MCP listeners together. MCP handlers call the fixed
loopback REST origin instead of opening the job databases or model directories;
REST remains the single source of truth for validation, queue ordering,
sensitive-content confirmation, deployment drains, and error responses.

```toml
mcp-enabled = true
mcp-host = "127.0.0.1"
mcp-port = 8790
```

The MCP listener, like the REST API, rejects non-loopback bindings. Disable it
with `mcp-enabled = false`. It intentionally implements no public
authentication: the loopback socket is the trust boundary, while an HTTPS edge
proxy owns caller identity, key revocation, rate limits, and audit policy.

The tool surface is limited to generation, workflow templates, conversational
editing and image retrieval:

| Purpose | MCP tool |
| --- | --- |
| Submit one constrained Base-only generation | `imago_generate` |
| Poll compact generation state | `imago_get_generation` |
| Retrieve that job's preview or full image | `imago_get_generation_image` |
| Retrieve any catalog image (workflow output or edit turn) by ID | `imago_get_image` |
| List built-in and custom workflow templates | `imago_list_workflow_templates` |
| Upload a source, identity or mask reference, or import a catalog image | `imago_upload_reference` |
| Run a workflow template, then poll its items | `imago_run_workflow_template`, `imago_get_workflow_run` |
| Start and inspect a conversational edit session | `imago_create_edit_session`, `imago_get_edit_session` |
| Submit, retry, or promote to 4K an edit turn | `imago_submit_edit_turn`, `imago_retry_edit_turn`, `imago_promote_edit_turn` |

`imago_generate` requires only `prompt`. `aspect_ratio` defaults to `1:1` and
accepts integer ratios from `1:4` through `4:1`, such as `3:2`, `4:3`, or
`16:9`. `scale_factor` is simple base-resolution math: `1` (the default) fixes
the long edge at 1024, while `2` fixes it at 2048; the short edge follows the
ratio and is rounded to the default model's side multiple. An optional `seed` accepts an unsigned
64-bit integer or `random`.

Every `imago_generate` job uses the service's currently configured base model, an empty
LoRA stack, Base-only output processing, one image, and no Visual Relay,
final cleanup, or tonal balance. It cannot select another
model, LoRA, reference, or enhancement profile. An MCP-enabled service requires
`batch-size = 1`; disable MCP before configuring larger native batches.

Generation creation returns a compact durable job ID rather than waiting for
GPU work. Poll `imago_get_generation` until `image_ready` is true, then pass
the same job ID to `imago_get_generation_image`; callers never need an image
catalog ID. `preview` defaults to a 1024 px WebP thumbnail and accepts
`max_side` from 1 to 1024, the thumbnail endpoint's range; `full` returns
the original PNG, JPEG, or WebP.
`imago_get_image` takes the same `variant` and `max_side` for the image IDs
that workflow runs and edit turns return. Raw preview and full-image responses
are capped at 8 MiB and 32 MiB respectively, and uploaded references at
12 MiB. `imago_get_generation` and `imago_get_generation_image` reject jobs
that do not match the restricted MCP base profile. Status/configuration discovery, queue mutation,
catalog listing, image deletion, recipes, and Comparison operations
are deliberately not exposed.

For private use without publishing another service, tunnel the loopback
listener and configure the AI client with `http://127.0.0.1:8790/mcp`:

```bash
ssh -N -L 8790:127.0.0.1:8790 -p <ssh-port> <admin-user>@<worker-host>
```

For unattended shared access, use a revocable API key at the pinned
`caddy-security` edge. The client sends `X-Api-Key` on every request, Caddy
authorizes the `mcp/client` role, removes the key and forced realm headers,
rewrites the upstream `Host` for MCP's DNS-rebinding guard, and only then
proxies to `127.0.0.1:8790`. The complete tested template, key creation,
rotation, revocation, and OAuth compatibility boundary are in
[`infra/docs/mcp-reverse-proxy.md`](../../../infra/docs/mcp-reverse-proxy.md).

Do not expose TCP 8790 or the unauthenticated REST listener directly. A
`caddy-security` browser JWT is not a durable machine credential: increasing
its lifetime does not renew it, and an HTML login redirect does not implement
MCP OAuth 2.1. Use the API-key path for clients with custom-header support and
a standards-compliant OAuth 2.1 gateway for clients that only support MCP
OAuth.

VS Code with GitHub Copilot can keep the API key in a password input:

```json
{
  "inputs": [
    {
      "type": "promptString",
      "id": "imago-api-key",
      "description": "Imago MCP API key",
      "password": true
    }
  ],
  "servers": {
    "imago": {
      "type": "http",
      "url": "https://imago.example.com/mcp",
      "headers": {
        "X-Api-Key": "${input:imago-api-key}"
      }
    }
  }
}
```

Claude Code accepts the same remote endpoint:

```bash
claude mcp add --transport http imago https://imago.example.com/mcp \
  --header "X-Api-Key: $IMAGO_MCP_API_KEY"
claude mcp get imago
```

Cursor uses the equivalent user-global `~/.cursor/mcp.json`; keep the file out
of repositories when it contains a literal API key:

```json
{
  "mcpServers": {
    "imago": {
      "url": "https://imago.example.com/mcp",
      "headers": {
        "X-Api-Key": "REPLACE_WITH_API_KEY"
      }
    }
  }
}
```

Check the listener independently with an MCP initialize request:

```bash
curl --fail-with-body http://127.0.0.1:8790/mcp \
  -H 'Accept: application/json, text/event-stream' \
  -H 'Content-Type: application/json' \
  --data '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"operator-probe","version":"1"}}}'
```

A successful JSON-RPC result proves the transport process is live;
`imago_get_generation` additionally proves MCP can reach the worker API when
called with a returned job ID.
