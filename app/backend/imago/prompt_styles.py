"""Curated, empirically validated HD prompt style presets (prefix, suffix, negative)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_PROMPT_PREFIX_LENGTH = 2_048

#: Shared anti-roughness / anti-letterbox / pure-photorealism negative terms
#: appended by every photorealistic style preset on CFG-capable runs.
_PHOTOREAL_NEGATIVE = (
    "letterbox, black bars, cinema bars, 2.39:1 bars, harsh digital sharpening, "
    "plastic airbrushed skin, illustration, oil painting, watercolor, "
    "3D render, CGI, anime, cartoon"
)
#: Face-legibility guard added to dramatic/high-contrast presets so subjects
#: stay brightly lit and readable without flattening the style into neutral
#: midday daylight.
_FACE_LIT_NEGATIVE = (
    f"{_PHOTOREAL_NEGATIVE}, pitch-black muddy face, "
    "completely dark unreadable shadows, underexposed murky gloom"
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
    # --- Group 1: Auteur Cinema ---
    PromptStylePreset(
        style_id="director-imax-realism",
        label="IMAX 65mm Realism",
        group="Auteur Cinema",
        description=(
            "65mm large-format neutral daylight benchmark with razor-clean "
            "resolving power, true-to-life skin pores, and zero color tint."
        ),
        prefix=(
            "Full-bleed photographic film still shot on 65mm large-format "
            "cinema optics, crystal-clear neutral daylight fidelity, "
            "razor-clean resolving power, authentic unretouched skin pores "
            "and natural true-to-life color balance."
        ),
        suffix=(
            "Edge-to-edge full-frame cinema reference with no letterbox bars; "
            "pure neutral color science, silky highlight roll-off, clean "
            "natural tonal range with zero artificial color tint."
        ),
        negative_append=f"{_FACE_LIT_NEGATIVE}, heavy color tint, stylized color grade",
    ),
    PromptStylePreset(
        style_id="director-hk-cinema",
        label="HK Neon-Emerald 35mm",
        group="Auteur Cinema",
        description=(
            "1990s Hong Kong auteur 35mm cinema — saturated emerald-jade green "
            "ambience, warm tungsten-amber practicals, and red-orange halation."
        ),
        prefix=(
            "Full-bleed Wong Kar-wai 1990s Hong Kong cinema film still shot on "
            "high-speed 35mm film with vintage fast lenses, saturated rich "
            "emerald-jade green ambient color cast paired with glowing warm "
            "tungsten-amber practical light illuminating the subject's face, "
            "dreamy red-orange optical halation blooming around bright lights, "
            "lush nostalgic step-printed cinema mood and shallow cinematic bokeh."
        ),
        suffix=(
            "Edge-to-edge full-frame 35mm film frame with no black bars; "
            "unmistakable lush emerald-green and glowing golden-amber color "
            "grading, soft romantic halation glow, bright luminous warm key "
            "light on the face against rich atmospheric color depth."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, plain neutral daylight, "
            "sterile white balance, flat clinical color"
        ),
    ),
    PromptStylePreset(
        style_id="cinema-teal-orange",
        label="Anamorphic Teal & Orange",
        group="Auteur Cinema",
        description=(
            "Hollywood blockbuster anamorphic grading — saturated steel-teal "
            "shadows vs glowing copper-amber highlights, oval bokeh, cyan flare."
        ),
        prefix=(
            "Full-bleed Hollywood blockbuster anamorphic cinema still shot on "
            "wide anamorphic prime lenses, bold dramatic teal-and-orange "
            "theatrical color grading with deep saturated steel-teal shadows "
            "and background contrasting strongly against radiant glowing "
            "copper-amber warm highlights on the subject, stretched vertical "
            "oval anamorphic bokeh and subtle horizontal cyan optical lens flare."
        ),
        suffix=(
            "Edge-to-edge full-frame blockbuster film grade with no black bars; "
            "unmistakable high-budget cyan-teal vs warm-amber split toning, "
            "crisp sculpted cinematic lighting, glossy theatrical depth and "
            "rich color separation."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, flat neutral daylight, "
            "dull muted washed-out color, plain snapshot"
        ),
    ),
    PromptStylePreset(
        style_id="cinema-pastel-symmetry",
        label="Pastel Symmetry Cinema",
        group="Auteur Cinema",
        description=(
            "Dead-center symmetrical live-action framing with storybook pastel "
            "production design in buttercream, coral-peach, and pale mint."
        ),
        prefix=(
            "Full-bleed dead-center symmetrical live-action cinema still with "
            "precision planar geometry and storybook theatrical color direction, "
            "curated sunlit warm pastel color palette of buttercream yellow, "
            "muted coral-peach, pale mint-sage, and soft powder blue, crisp "
            "even luminous front-lighting, immaculate whimsical real-world "
            "production design aesthetic."
        ),
        suffix=(
            "Edge-to-edge full-frame live-action film frame with no borders; "
            "unmistakable centered symmetrical balance, joyful sunlit "
            "warm-pastel color grading, crisp sharp focus throughout and "
            "charmingly stylized real-world theatrical polish."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, dark gloomy shadows, "
            "muddy brown tones, gritty handheld chaos"
        ),
    ),
    # --- Group 2: Dramatic Light & Time ---
    PromptStylePreset(
        style_id="cinema-blue-hour",
        label="Blue Hour Warm-vs-Cool",
        group="Dramatic Light & Time",
        description=(
            "Post-sunset electric cobalt-indigo twilight outdoors clashing "
            "against glowing golden-amber interior lamps illuminating the face."
        ),
        prefix=(
            "Full-bleed twilight blue-hour cinema still captured right after "
            "sunset, intense deep electric cobalt-indigo blue twilight sky and "
            "cool blue ambient light outdoors contrasting dramatically against "
            "glowing warm golden-amber interior tungsten lamps warmly "
            "illuminating the subject's face and skin, luminous dusk "
            "reflections on wet surfaces."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no black bars; "
            "breathtaking warm-amber key light versus deep luminous "
            "cobalt-blue twilight contrast, glowing practical lamps, rich "
            "jewel-like dusk atmosphere with clear radiant face illumination."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, bright flat midday daylight, "
            "dull grey overcast, colorless flat light"
        ),
    ),
    PromptStylePreset(
        style_id="cinema-golden-backlight",
        label="Golden-Hour Sun Flare",
        group="Dramatic Light & Time",
        description=(
            "Blazing low-angle golden sunset light pouring diagonally through "
            "warm atmospheric haze with glowing backlit hair rim halos."
        ),
        prefix=(
            "Full-bleed incandescent golden-hour sunset cinema still bathed in "
            "blazing low-angle golden sunlight pouring diagonally across the "
            "frame, radiant warm amber-honey rim light glowing brightly along "
            "hair and shoulders, dreamy golden volumetric sun flare and "
            "atmospheric warm light haze filling the air."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no black bars; dramatic "
            "glowing golden-amber warmth throughout the entire image, dazzling "
            "backlit hair halo, lush radiant sunset brilliance and poetic "
            "optical warmth."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, cold blue overcast, "
            "flat shadowless light, gloomy grey tone"
        ),
    ),
    PromptStylePreset(
        style_id="cinema-japanese-air",
        label="Japanese High-Key Airy",
        group="Dramatic Light & Time",
        description=(
            "Bright luminous Japanese art-house high-key spring daylight with "
            "airy pale sky-cyan highlights, lifted pastel shadows, zero blacks."
        ),
        prefix=(
            "Full-bleed Japanese art-house cinema still captured in bright "
            "luminous high-key spring daylight, airy pale sky-cyan and "
            "milky-ivory highlights glowing softly around windows and bright "
            "edges, gently lifted pastel shadows with zero heavy blacks, "
            "breathable natural skin with clear facial detail and ethereal "
            "poetic daylight stillness."
        ),
        suffix=(
            "Edge-to-edge full-frame film still with no black bars; "
            "unmistakably bright airy Japanese cyan-pastel transparency, "
            "feather-soft highlight bloom without washing out the face, "
            "pure serene high-key atmosphere."
        ),
        negative_append=(
            f"{_PHOTOREAL_NEGATIVE}, dark heavy shadows, crushed blacks, "
            "moody contrast, warm dark brown cast, garish saturation, "
            "overexposed washed-out face"
        ),
    ),
    PromptStylePreset(
        style_id="cinema-dramatic-beam",
        label="Sculpted Shaft-of-Light",
        group="Dramatic Light & Time",
        description=(
            "High-drama diagonal golden sunbeam cutting through floating dust "
            "motes to spotlight the face against deep moody interior shadows."
        ),
        prefix=(
            "Full-bleed high-drama chiaroscuro cinema still lit by a bold "
            "single directional shaft of warm golden sunlight slashing "
            "diagonally through visible floating dust motes in the air, "
            "brightly and radiantly illuminating the subject's face, eyes, and "
            "hands while the surrounding interior falls into deep moody "
            "natural shadows with subtle readable ambient detail."
        ),
        suffix=(
            "Edge-to-edge full-frame theatrical photograph with no black bars; "
            "intense bright sunlit focal spotlight on the subject contrasted "
            "against rich dark unlit room background, crisp atmospheric "
            "Tyndall light beam."
        ),
        negative_append=(
            f"{_PHOTOREAL_NEGATIVE}, flat even diffuse lighting, "
            "shadowless bright room, muddy dark obscured face, "
            "embossed wall texture"
        ),
    ),
    # --- Group 3: Film Chemistry & Optics ---
    PromptStylePreset(
        style_id="film-bleach-bypass",
        label="Bleach-Bypass Steel",
        group="Film Chemistry & Optics",
        description=(
            "Silver-retention 35mm bleach-bypass process — punchy metallic "
            "high contrast, heavily desaturated steel-olive palette, crisp grit."
        ),
        prefix=(
            "Full-bleed silver-retention bleach-bypass 35mm motion-picture "
            "still, striking punchy high-contrast metallic film chemistry, "
            "heavily desaturated cool steel-olive and gunmetal-slate color "
            "palette with pale understated skin tones, bright gleaming silver "
            "specular highlights, crisp gritty photochemical micro-texture."
        ),
        suffix=(
            "Edge-to-edge full-frame cinema print with no black bars; "
            "unmistakable bleach-bypass metallic silver sheen, stark "
            "desaturated cool-steel contrast and intense crisp realism."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, vibrant saturated colors, "
            "warm golden orange glow, soft dreamy pastel"
        ),
    ),
    PromptStylePreset(
        style_id="film-vintage-70s",
        label="1970s Warm Amber Film",
        group="Film Chemistry & Optics",
        description=(
            "Nostalgic 1970s Kodak 35mm print with warm honey-amber, faded "
            "ochre, and golden-tobacco patina, matte shadows, soft halation."
        ),
        prefix=(
            "Full-bleed authentic 1970s vintage Kodak 35mm cinema photograph, "
            "rich nostalgic warm honey-amber, faded ochre, and golden-tobacco "
            "photochemical color shift across the entire image, gently lifted "
            "warm matte shadows, soft golden vintage lens halation and creamy "
            "retro analog print warmth."
        ),
        suffix=(
            "Edge-to-edge full-frame retro film photograph with no borders; "
            "unmistakably warm nostalgic 1970s golden-brown analog color "
            "patina, soft velvety contrast and authentic photochemical grain."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, cold modern digital blue, "
            "sterile clinical sharp neutral white balance"
        ),
    ),
    PromptStylePreset(
        style_id="film-promist-dream",
        label="Pro-Mist Dream Halation",
        group="Film Chemistry & Optics",
        description=(
            "Heavy 1/2 Black Pro-Mist optical diffusion on tungsten film with "
            "blooming crimson-orange halation halos and pearlescent glow."
        ),
        prefix=(
            "Full-bleed dreamy optical cinema photograph shot through a heavy "
            "1/2 Black Pro-Mist diffusion filter on tungsten film with "
            "unmistakable glowing red-orange CineStill halation halos blooming "
            "radiantly around every lamp, bright window, and specular "
            "highlight, soft pearlescent atmospheric glow, velvety lifted "
            "pastel-magenta and warm-ivory shadows."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no borders; unmistakably "
            "soft luminous optical bloom and glowing crimson-amber light halos "
            "across every highlight, romantic dreamlike soft-focus realism "
            "while keeping eyes sharp."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, clinical razor-sharp digital crispness, "
            "dry harsh high-clarity contrast, zero bloom"
        ),
    ),
    PromptStylePreset(
        style_id="film-cross-process",
        label="Cross-Processed Vivid",
        group="Film Chemistry & Optics",
        description=(
            "Experimental E-6-in-C-41 cross-processed 35mm film — vibrant "
            "turquoise-emerald shadows, golden midtones, electric analog pop."
        ),
        prefix=(
            "Full-bleed authentic cross-processed E-6-in-C-41 analog 35mm film "
            "photograph, dramatic experimental photochemical color shift with "
            "vibrant turquoise-cyan shadows, rich emerald-green and warm "
            "golden-yellow midtones, punchy heightened analog contrast, "
            "saturated jewel-like color pop and subtle classic lens vignette."
        ),
        suffix=(
            "Edge-to-edge full-frame analog photograph with no borders; "
            "unmistakable bold retro cross-processed cyan-emerald-gold color "
            "chemistry, punchy lively contrast and electric analog vibrancy."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, neutral accurate white balance, "
            "dull desaturated grey, muted flat tone"
        ),
    ),
    # --- Group 4: Distinctive Photography ---
    PromptStylePreset(
        style_id="photo-direct-flash",
        label="90s Direct Flash Candid",
        group="Distinctive Photography",
        description=(
            "Raw 1990s 35mm point-and-shoot direct xenon flash candid with "
            "bright front speculars, crisp close drop shadow, rapid falloff."
        ),
        prefix=(
            "Full-bleed raw 1990s 35mm point-and-shoot candid photograph taken "
            "with a bright direct on-camera xenon flash, crisp bright "
            "front-flash specular highlights glinting on skin, glass, and "
            "surfaces, distinct tight hard flash shadow immediately behind the "
            "subject, rapid background light falloff into ambient dusk, "
            "unposed authentic documentary snapshot energy."
        ),
        suffix=(
            "Edge-to-edge full-frame flash photograph with no borders; "
            "unmistakable raw direct-flash lighting physics, punchy "
            "high-contrast candid realism, authentic film flash glare and zero "
            "studio softbox polish."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, soft diffused natural window light, "
            "evenly lit bright background, polished studio softbox"
        ),
    ),
    PromptStylePreset(
        style_id="photo-editorial-glamour",
        label="High-Fashion Glossy",
        group="Distinctive Photography",
        description=(
            "Luxury fashion magazine cover studio beauty-dish lighting with "
            "gleaming specular skin highlights, crisp contrast, couture gloss."
        ),
        prefix=(
            "Full-bleed high-impact luxury fashion magazine cover photograph "
            "shot on medium-format portrait optics, sculpted crisp studio "
            "beauty-dish key light creating radiant glossy highlights across "
            "cheekbones and fabrics, rich high-contrast polished tonal "
            "separation, bold fashion-forward editorial poise and crisp "
            "sculptural couture styling."
        ),
        suffix=(
            "Edge-to-edge full-frame luxury editorial photograph with no "
            "borders; unmistakable glossy magazine-grade studio lighting "
            "drama, crisp luxurious contrast, gleaming skin highlights and "
            "polished commercial authority."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, casual amateur snapshot, "
            "dull flat dreary overcast, muddy low contrast"
        ),
    ),
    PromptStylePreset(
        style_id="photo-cyber-neon",
        label="Neon Rainy-Night Glow",
        group="Distinctive Photography",
        description=(
            "Vivid electric magenta-pink and cyan-blue neon signage light, "
            "shimmering wet bokeh reflections, bright dual-tone rim light."
        ),
        prefix=(
            "Full-bleed vivid neon-lit rainy-night urban photograph bathed in "
            "radiant electric magenta-pink and glowing cyan-blue neon signage "
            "light, vibrant colorful neon bokeh reflections shimmering across "
            "wet window glass and rain-slicked streets, crisp dual-tone "
            "magenta and cyan rim light brightly illuminating the subject's "
            "face and hair."
        ),
        suffix=(
            "Edge-to-edge full-frame nocturnal photograph with no black bars; "
            "unmistakably vivid luminous neon-magenta and electric-cyan "
            "nightlife atmosphere, bright glowing wet reflections and clean "
            "colorful face illumination without murky black crush."
        ),
        negative_append=(
            f"{_FACE_LIT_NEGATIVE}, bright daytime sunlight, "
            "plain neutral white daylight, drab overcast grey"
        ),
    ),
    PromptStylePreset(
        style_id="photo-silver-monochrome",
        label="High-Contrast Silver B&W",
        group="Distinctive Photography",
        description=(
            "Dramatic darkroom silver-gelatin monochrome print with gleaming "
            "silver-white face highlights, deep obsidian blacks, pure B&W."
        ),
        prefix=(
            "Full-bleed dramatic fine-art black-and-white silver-gelatin "
            "darkroom photograph captured on a dedicated monochrome camera, "
            "bold sculpted high-contrast lighting with luminous gleaming "
            "silver-white highlights on the face and rich deep velvety "
            "obsidian blacks, crisp graphic light-and-shadow drama and pure "
            "timeless neutral grayscale."
        ),
        suffix=(
            "Edge-to-edge full-frame pure black-and-white photograph with no "
            "borders; completely colorless dramatic silver-gelatin tonal "
            "punch, stark sculptural contrast and gallery master-print clarity."
        ),
        negative_append=(
            f"{_PHOTOREAL_NEGATIVE}, color, colored photo, sepia tint, "
            "warm brown tint, blue tint, flat low-contrast muddy grey"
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
