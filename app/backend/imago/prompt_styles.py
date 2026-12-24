"""Curated, empirically validated HD prompt style presets (prefix, suffix, negative)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_PROMPT_PREFIX_LENGTH = 2_048

#: Empirically validated large-format 65mm master optical quality suffix shared
#: across all 16 cinema presets so top-tier sharpness, natural skin pores, crisp
#: eye catchlights, and silky highlight roll-off come first before style grading.
_MASTER_IQ_SUFFIX = (
    "Edge-to-edge full-frame theatrical master still with no letterbox bars; "
    "pristine noise-free optical micro-contrast, lifelike natural skin pores "
    "and crisp eye catchlights, silky smooth highlight roll-off, rich finely "
    "resolved fabric and hair detail without harsh digital sharpening."
)
#: Concise high-signal master IQ negative shared by every preset on CFG runs —
#: removes coarse grain, oversharpening halos, plastic airbrushing, pitch-black
#: face murk, letterbox bars, and non-photoreal drift while staying compact.
_MASTER_IQ_NEGATIVE = (
    "letterbox, black bars, cinema bars, coarse film grain, heavy noise, "
    "oversharpened micro-noise, harsh digital sharpening, ringing halos, "
    "blotchy rough skin, plastic airbrushed skin, waxy smooth face, "
    "crushed pitch-black face, murky unreadable shadows, blurry mushy details, "
    "illustration, oil painting, watercolor, 3D render, CGI, anime, cartoon"
)


@dataclass(frozen=True)
class PromptStylePreset:
    style_id: str
    label: str
    group: str
    description: str
    prefix: str
    suffix: str = ""
    negative_append: str = ""

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.style_id,
            "label": self.label,
            "group": self.group,
            "description": self.description,
            "prefix": self.prefix,
            "suffix": self.suffix,
            "negative_append": self.negative_append,
        }


PROMPT_STYLE_PRESETS: tuple[PromptStylePreset, ...] = (
    # --- Group 1: Modern & Emotional ---
    PromptStylePreset(
        style_id="genre-modern-drama",
        label="Modern Urban Drama",
        group="Modern & Emotional",
        description=(
            "65mm large-format contemporary prestige cinema — balanced natural "
            "daylight and warm practicals, lifelike skin pores, neutral fidelity."
        ),
        prefix=(
            "Full-bleed theatrical contemporary drama cinema still shot on "
            "large-format 65mm master prime optics, extraordinary optical "
            "resolving power, lifelike human skin with subtle realistic pores "
            "and natural subsurface translucency, authentic modern architectural "
            "daylight balanced with clean practical interior lighting, refined "
            "true-to-life neutral color science."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Honest, restrained modern prestige cinema "
            "color fidelity and clean open tonal depth."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, heavy stylized color tint, "
            "neon oversaturation"
        ),
    ),
    PromptStylePreset(
        style_id="genre-romance-cinema",
        label="Romantic Love Story",
        group="Modern & Emotional",
        description=(
            "Luminous late-afternoon golden-rose daylight, flattering natural "
            "skin warmth, backlit hair rim glow, and silky shallow-focus bokeh."
        ),
        prefix=(
            "Full-bleed theatrical romance cinema still shot on large-format "
            "65mm master prime lenses at wide aperture, luminous late-afternoon "
            "warm golden-rose sunlight softly illuminating the subject's face "
            "and hair rim, flattering natural skin warmth with subtle pores, "
            "poetic shallow depth of field and silky optical bokeh, tender "
            "intimate atmosphere."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Tasteful luminous golden-rose romantic "
            "warmth, radiant gentle highlights, never garishly oversaturated."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, cold clinical blue light, "
            "harsh stark shadows, bleak desaturated mood"
        ),
    ),
    PromptStylePreset(
        style_id="genre-youth-arthouse",
        label="Youth Art-House",
        group="Modern & Emotional",
        description=(
            "Fresh airy East Asian spring-daylight art-house cinema — sky-cyan "
            "and ivory transparency, lifted clean shadows, crisp facial clarity."
        ),
        prefix=(
            "Full-bleed East Asian youth art-house cinema still captured on "
            "large-format 65mm master prime optics in bright airy spring "
            "daylight, delicate pale sky-cyan and clean ivory highlights, "
            "softly lifted clean shadows with zero heavy blacks, fresh luminous "
            "natural skin with razor-sharp eye clarity and serene poetic "
            "stillness."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Fresh breathable sky-cyan pastel daylight "
            "transparency with crisp facial clarity and zero overexposed "
            "washout."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, heavy dark shadows, murky brown cast, "
            "garish saturation, overexposed washed-out face"
        ),
    ),
    PromptStylePreset(
        style_id="genre-urban-comedy",
        label="Upscale Comedy & Life",
        group="Modern & Emotional",
        description=(
            "Bright sunlit contemporary slice-of-life cinema with lively clean "
            "natural colors, open shadow detail, and crisp cheerful polish."
        ),
        prefix=(
            "Full-bleed theatrical upscale comedy and slice-of-life cinema "
            "still photographed on large-format 65mm master prime lenses, "
            "bright cheerful sunlit warm daylight with lively crisp natural "
            "color richness, open clean shadow detail, sparkling highlight "
            "polish, vivid lifelike fabrics and radiant energetic human "
            "presence."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Crisp upbeat commercial-cinema luminance, "
            "balanced vibrant natural colors and clean sunlit clarity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, gloomy moody darkness, "
            "bleak grey desaturated cast, heavy noir shadows"
        ),
    ),
    # --- Group 2: Eastern & Epic ---
    PromptStylePreset(
        style_id="genre-period-epic",
        label="Historical Period Epic",
        group="Eastern & Epic",
        description=(
            "Stately 65mm historical epic cinema — dignified architectural "
            "depth, warm lantern-gold and daylight harmony, museum-grade fabric."
        ),
        prefix=(
            "Full-bleed prestige historical period epic cinema still shot on "
            "large-format 65mm cinema prime optics, stately theatrical "
            "composition and dignified architectural depth, warm golden "
            "lantern light harmonizing with soft natural courtyard daylight, "
            "exquisitely resolved silk weave, timber grain, and stone "
            "micro-textures, refined warm amber-umber and muted jade "
            "theatrical color grading."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Dignified museum-grade historical cinema "
            "tonal warmth, luminous legible faces and rich tactile wardrobe "
            "fidelity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, sterile modern fluorescent light, "
            "garish neon tint, flat clinical snapshot"
        ),
    ),
    PromptStylePreset(
        style_id="genre-wuxia-jianghu",
        label="Wuxia Martial Poetics",
        group="Eastern & Epic",
        description=(
            "Poetic Chinese wuxia cinema — drifting mountain mist and fine "
            "rain, refined ink-jade and warm bronze contrast, kinetic clarity."
        ),
        prefix=(
            "Full-bleed poetic Chinese wuxia martial-arts cinema still "
            "photographed on large-format 65mm master prime optics, "
            "atmospheric drifting mist and crisp rain-swept environmental "
            "depth, refined ink-jade, cool bamboo-slate, and warm "
            "antique-bronze color harmony, razor-sharp suspended rain "
            "droplets, flowing cloth dynamics, and sculpted natural "
            "directional light on the face."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Poetic ink-jade and warm-bronze theatrical "
            "contrast, crisp atmospheric depth and vivid tactile clarity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, flat mundane midday light, "
            "garish neon glow, plastic studio gloss"
        ),
    ),
    PromptStylePreset(
        style_id="genre-war-epic",
        label="War & Historical Realism",
        group="Eastern & Epic",
        description=(
            "Disciplined silver-retention historical war realism — desaturated "
            "cool-olive and slate tones, weathered textures, clear face light."
        ),
        prefix=(
            "Full-bleed prestige war-epic cinema still shot on 65mm cinema "
            "prime lenses in open overcast daylight with disciplined subtle "
            "silver-retention tonal grading, restrained desaturated "
            "cool-olive, slate-steel, and muted warm-ochre palette, crisp "
            "well-exposed facial light revealing authentic unretouched skin "
            "micro-texture and weathered fabric detail, light airborne "
            "atmospheric haze, monumental documentary gravity."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Tasteful restrained desaturated "
            "silver-olive realism with clearly lit crisp facial detail and "
            "open midtone legibility."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, vibrant candy colors, "
            "glossy fashion glamour, dreamy pastel bloom, dark underexposed face"
        ),
    ),
    PromptStylePreset(
        style_id="genre-fantasy-epic",
        label="Live-Action High Fantasy",
        group="Eastern & Epic",
        description=(
            "Practical-set 65mm live-action fantasy epic — volumetric golden "
            "sunbeams through mist, jewel-emerald and antique-gold, zero CGI."
        ),
        prefix=(
            "Full-bleed big-budget live-action high-fantasy cinema still "
            "filmed on practical sets with large-format 65mm master prime "
            "lenses, luminous golden volumetric sunbeams breaking through "
            "delicate atmospheric mist, rich deep jewel-emerald and warm "
            "burnished-gold theatrical color harmony, authentic real-world "
            "optical physics and extraordinary tactile detail."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Grandiose 100% live-action theatrical "
            "photography with luminous volumetric light shafts and zero CGI "
            "look."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, video-game render, "
            "flat mundane everyday daylight, plastic fantasy gloss"
        ),
    ),
    # --- Group 3: Action, Sci-Fi & Suspense ---
    PromptStylePreset(
        style_id="genre-action-blockbuster",
        label="Action Blockbuster",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Anamorphic theatrical action cinema — tasteful steel-teal shadows "
            "vs warm amber-copper key light, subtle oval bokeh and cyan flare."
        ),
        prefix=(
            "Full-bleed high-budget theatrical action blockbuster cinema still "
            "captured on wide anamorphic cinema prime lenses, crisp "
            "high-impact kinetic optical clarity, tasteful refined steel-teal "
            "environmental shadows contrasted against warm glowing "
            "amber-copper key light on the subject, subtle elongated oval "
            "bokeh and restrained horizontal cyan flare."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Glossy theatrical blockbuster depth with "
            "tasteful steel-teal and warm-amber separation, razor-sharp focus "
            "and zero motion mud."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, flat neutral daylight, "
            "dull washed-out low contrast, dreamy soft blur"
        ),
    ),
    PromptStylePreset(
        style_id="genre-scifi-epic",
        label="Hard Sci-Fi Cinema",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Sleek 65mm prestige hard sci-fi — cool sapphire-titanium "
            "architectural precision, balanced warm face light, crisp reflections."
        ),
        prefix=(
            "Full-bleed prestige hard sci-fi cinema still shot on large-format "
            "65mm master prime optics, monumental sleek architectural "
            "precision, cool refined sapphire-titanium and clean silver-ice "
            "ambient illumination balanced with crisp warm practical accent "
            "light on the face, ultra-clean glass, brushed metal, and fine "
            "material reflections."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Pristine futuristic 65mm optical precision, "
            "refined cool-sapphire architectural clarity and balanced facial "
            "luminance."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, rustic warm sepia cast, "
            "muddy vintage yellow, cluttered hazy blur"
        ),
    ),
    PromptStylePreset(
        style_id="genre-mystery-thriller",
        label="Mystery & Suspense Thriller",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Controlled cool slate-teal psychological thriller lighting with "
            "crisp directional key light sculpting the face against taut depth."
        ),
        prefix=(
            "Full-bleed prestige psychological mystery thriller cinema still "
            "filmed on large-format 65mm master prime optics, controlled cool "
            "slate-teal and clean muted-graphite theatrical color grading, "
            "crisp bright directional window key light clearly illuminating "
            "the subject's eyes, skin texture, and expression against taut "
            "atmospheric cool-slate depth."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Controlled tense cool-slate suspense "
            "atmosphere with bright razor-clear directional facial key light "
            "and clean readable midtones."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, bright cheerful warm sunshine, "
            "garish neon pink, flat even lighting, dark dim underexposed face"
        ),
    ),
    PromptStylePreset(
        style_id="genre-neo-noir",
        label="Modern Neo-Noir Crime",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Rain-slicked blue-hour twilight crime cinema — wet street "
            "reflections, warm amber practical face key light vs cool twilight."
        ),
        prefix=(
            "Full-bleed contemporary neo-noir crime cinema still captured on "
            "large-format 65mm fast prime lenses at rain-slicked blue-hour "
            "twilight, luminous wet urban reflections, glowing warm amber "
            "streetlamp and shopfront key light brightly and cleanly sculpting "
            "the subject's face and eyes against rich cool-blue twilight "
            "architectural depth."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Sleek atmospheric neo-noir chiaroscuro with "
            "glowing wet street reflections and bright razor-clean sculpted "
            "face illumination."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, flat bright midday sun, "
            "pale pastel low contrast, dark muddy dim face"
        ),
    ),
    # --- Group 4: Auteur Directors ---
    PromptStylePreset(
        style_id="director-zhang-yimou",
        label="Zhang Yimou · Sculptural Color",
        group="Auteur Directors",
        description=(
            "Monumental Chinese art-cinema visual grandeur — disciplined "
            "lacquer-crimson and lantern-gold vs deep slate-jade architecture."
        ),
        prefix=(
            "Full-bleed monumental Chinese art-cinema still inspired by Zhang "
            "Yimou's sculptural color cinematography, shot on large-format "
            "65mm master prime lenses, bold disciplined theatrical color "
            "contrast blending rich lacquer-crimson and glowing lantern-gold "
            "accents against deep slate-jade architectural shadow depth, "
            "luminous translucent light wrapping silk and mist with painterly "
            "grandeur."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Unmistakable Zhang Yimou sculptural "
            "crimson-gold-and-jade theatrical color mastery, monumental "
            "composition and museum-grade sharpness."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, plain dull flat daylight, "
            "muddy washed-out beige, casual handheld snapshot"
        ),
    ),
    PromptStylePreset(
        style_id="director-wes-anderson",
        label="Wes Anderson · Pastel Symmetry",
        group="Auteur Directors",
        description=(
            "Dead-center planar symmetrical live-action framing with sunlit "
            "buttercream, coral-peach, pale mint, and powder-blue design."
        ),
        prefix=(
            "Full-bleed dead-center symmetrical live-action cinema still "
            "inspired by Wes Anderson's storybook production design, "
            "photographed on large-format 65mm master prime lenses, precision "
            "planar architectural symmetry, curated sunlit warm pastel palette "
            "of buttercream yellow, muted coral-peach, pale mint-sage, and "
            "soft powder blue, crisp luminous front-lighting."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Unmistakable centered symmetrical framing, "
            "tasteful sunlit storybook pastel color harmony and crystal-sharp "
            "live-action clarity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, dark moody shadows, "
            "muddy gritty realism, asymmetrical tilted handheld chaos"
        ),
    ),
    PromptStylePreset(
        style_id="director-wong-kar-wai",
        label="Wong Kar-wai · 90s HK 35mm",
        group="Auteur Directors",
        description=(
            "Refined 1990s Hong Kong auteur cinema — lush emerald-jade "
            "ambience, warm tungsten-amber face light, subtle red-orange glow."
        ),
        prefix=(
            "Full-bleed 1990s Hong Kong auteur cinema still inspired by Wong "
            "Kar-wai, shot with fast vintage cinema primes at supreme optical "
            "clarity, tasteful rich emerald-jade ambient color tone paired "
            "with glowing warm tungsten-amber practical light illuminating the "
            "subject's face, delicate subtle red-orange optical halation "
            "around bright lights, intimate romantic shallow depth."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Refined nostalgic emerald-jade and glowing "
            "warm-amber Wong Kar-wai color poetry with sharp expressive eyes "
            "and luminous face key light."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, sterile neutral daylight, "
            "flat clinical white balance, cold lifeless lighting"
        ),
    ),
    PromptStylePreset(
        style_id="director-villeneuve",
        label="Denis Villeneuve · Monumental",
        group="Auteur Directors",
        description=(
            "Colossal minimalist IMAX 65mm scale — hushed atmospheric mist, "
            "sculpted light, disciplined sand-ochre and misty-slate restraint."
        ),
        prefix=(
            "Full-bleed colossal minimalist sci-fi and epic cinema still "
            "inspired by Denis Villeneuve's IMAX cinematography, captured on "
            "65mm large-format master prime lenses, serene monumental "
            "architectural scale and vast spatial stillness, sculpted soft "
            "directional light cutting through delicate atmospheric mist, "
            "disciplined restrained sand-ochre, warm travertine, and cool "
            "misty-slate color grading."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Unmistakable Villeneuve monumental scale, "
            "serene sand-and-slate tonal restraint and supreme IMAX 65mm "
            "optical precision."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, garish saturated rainbow colors, "
            "busy cluttered framing, cheap glossy neon"
        ),
    ),
)

PROMPT_STYLE_BY_ID: dict[str, PromptStylePreset] = {
    preset.style_id: preset for preset in PROMPT_STYLE_PRESETS
}
PROMPT_STYLE_CHOICES: frozenset[str] = frozenset(
    {"off", "custom", *PROMPT_STYLE_BY_ID}
)


def validate_prompt_style(style_id: str, custom_prefix: str = "") -> None:
    if not isinstance(style_id, str):
        raise ValueError("prompt_style must be a string")
    if not isinstance(custom_prefix, str):
        raise ValueError("prompt_prefix must be a string")
    if style_id not in PROMPT_STYLE_CHOICES:
        choices = ", ".join(sorted(PROMPT_STYLE_CHOICES))
        raise ValueError(f"prompt_style must be one of: {choices}")
    if len(custom_prefix) > MAX_PROMPT_PREFIX_LENGTH:
        raise ValueError(
            f"prompt_prefix must be at most {MAX_PROMPT_PREFIX_LENGTH} characters"
        )


def resolve_prompt_prefix(style_id: str, custom_prefix: str = "") -> str:
    if not style_id or style_id == "off":
        return ""
    if style_id == "custom":
        return custom_prefix.strip()
    preset = PROMPT_STYLE_BY_ID.get(style_id)
    return preset.prefix.strip() if preset is not None else ""


def resolve_prompt_suffix(style_id: str) -> str:
    if not style_id or style_id in {"off", "custom"}:
        return ""
    preset = PROMPT_STYLE_BY_ID.get(style_id)
    return preset.suffix.strip() if preset is not None else ""


def resolve_prompt_negative_append(style_id: str) -> str:
    if not style_id or style_id in {"off", "custom"}:
        return ""
    preset = PROMPT_STYLE_BY_ID.get(style_id)
    return preset.negative_append.strip() if preset is not None else ""


def apply_prompt_style(prompt: str, style_id: str, custom_prefix: str = "") -> str:
    prefix = resolve_prompt_prefix(style_id, custom_prefix)
    suffix = resolve_prompt_suffix(style_id)
    body = prompt.strip()
    if not prefix and not suffix:
        return prompt
    if not body:
        return " ".join(part for part in (prefix, suffix) if part)
    result = body
    if prefix and not result.casefold().startswith(prefix.casefold()):
        result = f"{prefix} {result}"
    if suffix and not result.casefold().endswith(suffix.casefold()):
        result = f"{result} {suffix}"
    return result


def apply_prompt_prefix(prompt: str, style_id: str, custom_prefix: str = "") -> str:
    return apply_prompt_style(prompt, style_id, custom_prefix)


def apply_prompt_negative_append(negative_prompt: str, style_id: str) -> str:
    addition = resolve_prompt_negative_append(style_id)
    if not addition:
        return negative_prompt
    base = negative_prompt.strip()
    if not base:
        return addition
    if addition.casefold() in base.casefold():
        return base
    separator = " " if base.endswith((",", ";")) else ", "
    return f"{base}{separator}{addition}"


def prompt_style_options() -> list[dict[str, Any]]:
    return [preset.as_json() for preset in PROMPT_STYLE_PRESETS]
