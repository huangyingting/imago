"""Curated, empirically validated HD prompt style presets (prefix, suffix, negative)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_PROMPT_PREFIX_LENGTH = 2_048

#: Shared anti-roughness / anti-letterbox / pure-photorealism negative terms
#: appended by every photorealistic style preset on CFG-capable runs.
_PHOTOREAL_NEGATIVE = (
    "letterbox, black bars, cinema bars, 2.39:1 bars, harsh digital sharpening, "
    "halos, oversharpened micro-noise, coarse film grain, gritty noise, "
    "blotchy rough skin, posterized shadows, plastic airbrushed skin, "
    "illustration, oil painting, watercolor, 3D render, CGI, anime, cartoon"
)
#: Exposure guard added to luminous photorealistic presets so moody base
#: checkpoints stay well-exposed with open shadow detail instead of crushing
#: midtones into low-key gloom or blowing out bright skies.
_LUMINOUS_PHOTOREAL_NEGATIVE = (
    f"{_PHOTOREAL_NEGATIVE}, underexposed, overly dark, "
    "pitch-black shadows, crushed blacks, dark murky gloom, "
    "overexposed blown-out white sky"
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
    # --- Group 1: Director cinema ---
    PromptStylePreset(
        style_id="director-imax-realism",
        label="IMAX 65mm Realism",
        group="Director cinema",
        description=(
            "65mm large-format prime optical clarity with full-bleed framing, "
            "fine organic skin micro-texture, and zero coarse grain."
        ),
        prefix=(
            "Full-bleed photographic film still captured on a 65mm large-format "
            "cinema camera with precision prime optics, ultra-clean resolving power, "
            "natural unretouched human skin with subtle fine pores and delicate "
            "highlights, authentic tactile fabrics and practical-set depth."
        ),
        suffix=(
            "Edge-to-edge full-frame image filling the entire canvas with no "
            "letterbox bars; clean finely resolved optical detail, silky highlight "
            "roll-off, neutral natural color fidelity and tonal depth, ultra-fine "
            "nearly imperceptible grain."
        ),
        negative_append=_LUMINOUS_PHOTOREAL_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="director-hk-cinema",
        label="HK Lush 35mm",
        group="Director cinema",
        description=(
            "Luminous 1990s Hong Kong 35mm color harmony — glowing emerald-teal "
            "and warm amber-gold practicals with open well-exposed midtones."
        ),
        prefix=(
            "Full-bleed 35mm cinema still inspired by 1990s Hong Kong auteur "
            "cinematography on tungsten-balanced cinema film with vintage fast "
            "prime lenses, well-exposed luminous midtones, refined glowing "
            "emerald-teal and warm amber-gold color harmony, subtle optical "
            "halation on bright practical highlights, natural unretouched skin "
            "with delicate sheen."
        ),
        suffix=(
            "Edge-to-edge full-frame composition with no black bars; clean well-lit "
            "exposure with open translucent shadow detail, painterly warmth balancing "
            "glowing amber highlights and airy jade-cyan accents, fine smooth "
            "photochemical film texture."
        ),
        negative_append=_LUMINOUS_PHOTOREAL_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="director-monolith-epic",
        label="Luminous Monolith",
        group="Director cinema",
        description=(
            "Monumental architectural scale bathed in sculpted daylight and "
            "luminous atmospheric mist, muted ochre-ivory-slate grading, crisp detail."
        ),
        prefix=(
            "Full-bleed large-format 65mm cinema still shot on wide cinema prime "
            "optics, monumental quiet architectural framing, generous sculpted "
            "daylight cutting through luminous atmospheric mist, restrained muted "
            "warm-ochre, pale-ivory, and misty-slate color grading, crisp natural "
            "textures."
        ),
        suffix=(
            "Edge-to-edge full-frame image without letterbox borders; immense sense "
            "of spatial scale and clean cinematic depth, well-exposed clear midtones "
            "with open readable shadow detail and silky controlled highlights, finely "
            "resolved detail free of harsh sharpening."
        ),
        negative_append=_LUMINOUS_PHOTOREAL_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="director-golden-humanist",
        label="Golden-Hour Humanist",
        group="Director cinema",
        description=(
            "Poetic 65mm magic-hour natural sunlight, glowing warm hair rim light, "
            "open airy optical depth, and authentic unposed warmth."
        ),
        prefix=(
            "Full-bleed poetic natural-light cinema still shot on 65mm large-format "
            "film during golden magic hour, luminous low-angle warm sunlight creating "
            "delicate golden rim light along hair and shoulders, open airy optical "
            "depth, honest unposed human presence with finely resolved natural skin."
        ),
        suffix=(
            "Edge-to-edge full-frame composition with no black bars; gentle organic "
            "flare-free warm sunlight roll-off, radiant golden-hour color harmony, "
            "finely resolved tactile textures with smooth clean tonal transitions."
        ),
        negative_append=_LUMINOUS_PHOTOREAL_NEGATIVE,
    ),
    # --- Group 2: Light & Atmosphere ---
    PromptStylePreset(
        style_id="cinema-window-classical",
        label="Window-Light Classical",
        group="Light & Atmosphere",
        description=(
            "Generous soft directional north-window daylight with gentle sculptural "
            "modeling, radiant skin, and open readable shadows."
        ),
        prefix=(
            "Full-bleed prestige cinema still lit by generous soft directional "
            "north-window daylight, gentle sculptural light modeling wrapping "
            "smoothly across faces and woven fabrics, luminous warm ivory highlights "
            "transitioning smoothly into open readable cool-umber shadows, "
            "ultra-clean cinema prime clarity and finely resolved natural skin."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no cinema bars; well-exposed "
            "gallery-grade luminance where faces and textures stay bright and radiant "
            "while preserving three-dimensional shadow depth with zero black crush, "
            "realistic catchlights, smooth fine-grained cinematic finish."
        ),
        negative_append=_LUMINOUS_PHOTOREAL_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="cinema-japanese-air",
        label="Japanese Airy Daylight",
        group="Light & Atmosphere",
        description=(
            "Bright soft overcast spring daylight with lifted cool sky-cyan "
            "highlights, airy pastel shadows, and serene Japanese cinema transparency."
        ),
        prefix=(
            "Full-bleed Japanese art-house cinema still shot in bright soft overcast "
            "spring daylight with fast prime optics, luminous airy exposure filled "
            "with gentle natural window light, subtle cool sky-cyan highlights and "
            "softly lifted pastel shadows, delicate breathable skin texture with "
            "clear facial detail."
        ),
        suffix=(
            "Edge-to-edge full-frame composition with no black bars; calm poetic "
            "transparency, clean airy cool-pastel balance without blowing out facial "
            "highlights, soft natural daylight roll-off, understated everyday cinema "
            "atmosphere."
        ),
        negative_append=(
            f"{_PHOTOREAL_NEGATIVE}, underexposed, dark heavy shadows, "
            "crushed blacks, moody gloomy contrast, overexposed washed-out face, "
            "garish oversaturated colors"
        ),
    ),
    PromptStylePreset(
        style_id="cinema-sunlit-summer",
        label="Sun-Drenched 35mm",
        group="Light & Atmosphere",
        description=(
            "Radiant late-afternoon dappled sunbeams, vibrant natural greens, "
            "warm lively 35mm contrast, and crisp sunlit highlights."
        ),
        prefix=(
            "Full-bleed sunlit summer 35mm motion-picture still captured in radiant "
            "late-afternoon sunshine, crisp dappled warm sunbeams and lively foliage "
            "shadows, luminous golden warmth with vibrant natural greens and rich "
            "sunlit organic color saturation, classic 35mm optical depth."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no letterbox bars; sun-drenched "
            "lively contrast, sparkling clean highlights, warm nostalgic 35mm cinema "
            "color grading and fine organic film texture."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, cold clinical blue cast, "
            "bleak desaturated gloom"
        ),
    ),
    PromptStylePreset(
        style_id="cinema-nordic-overcast",
        label="Cool Overcast Realism",
        group="Light & Atmosphere",
        description=(
            "Crisp diffused silver-blue overcast daylight with restrained "
            "steel-slate neutral grading and serene, well-exposed atmospheric clarity."
        ),
        prefix=(
            "Full-bleed minimalist realism cinema still filmed under crisp diffused "
            "cool overcast daylight, clean silver-blue ambient illumination wrapping "
            "softly across faces and architecture, restrained cool steel-slate and "
            "muted neutral color grading, razor-clean prime optical focus."
        ),
        suffix=(
            "Edge-to-edge full-frame image without black bars; cool serene "
            "atmospheric clarity, clean well-exposed midtones with crisp sculpted "
            "tonal separation, refined understated calm without murky darkness."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, heavy orange yellow cast, "
            "warm sunset tint, garish neon"
        ),
    ),
    # --- Group 3: Film Stock & Period ---
    PromptStylePreset(
        style_id="period-cinema",
        label="Prestige Drama 35mm",
        group="Film Stock & Period",
        description=(
            "Classic tungsten-daylight 35mm cinema stock with tactile fabric and "
            "wood micro-textures, stately framing, and dignified theatrical warmth."
        ),
        prefix=(
            "Full-bleed theatrical drama film still shot on warm tungsten-daylight "
            "35mm motion-picture stock with classic cinema prime lenses, authentic "
            "tactile fabric weave, rich wood and natural material micro-textures, "
            "composed stately framing and luminous unretouched actor skin."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no letterbox bars; dignified "
            "warm theatrical film color grading, balanced practical and natural "
            "light with open readable shadow detail, silky analog highlight roll-off "
            "and fine photochemical texture."
        ),
        negative_append=_LUMINOUS_PHOTOREAL_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="film-portra-warm",
        label="Portra 400 Warm",
        group="Film Stock & Period",
        description=(
            "Medium-format Portra 400 color negative response with creamy peach-gold "
            "skin tones, generous shadow latitude, and silky analog roll-off."
        ),
        prefix=(
            "Full-bleed medium-format color negative photograph capturing authentic "
            "Portra 400 analog color response, creamy luminous peach-gold skin tones, "
            "soft gentle contrast with generous shadow latitude, warm pastel midtones "
            "and silky organic highlight roll-off, natural shallow depth of field."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no borders; timeless warm "
            "analog print aesthetic, delicate low-contrast elegance, clean natural "
            "skin pores and fine chemical grain free of digital harshness."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, harsh digital contrast, "
            "cold blue clinical tint, oversaturated HDR"
        ),
    ),
    PromptStylePreset(
        style_id="film-fuji-emerald",
        label="Fujifilm Cool Emerald",
        group="Film Stock & Period",
        description=(
            "35mm Japanese color negative with subtle jade-cyan shadow bias, crisp "
            "clean whites, fresh true-to-life skin, and smooth 50mm bokeh."
        ),
        prefix=(
            "Full-bleed 35mm Japanese color negative photograph with authentic "
            "cool-toned emerald-cyan shadow bias and crisp luminous highlights, "
            "clear clean whites, true-to-life fresh skin fidelity, breezy urban "
            "realism and smooth vintage 50mm prime bokeh."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no black bars; crisp cool-fresh "
            "analog transparency, subtle jade-mint tint in ambient shadows balanced "
            "with clean natural daylight, ultra-fine film texture."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, heavy warm orange cast, "
            "sepia vintage yellow tint, murky shadows"
        ),
    ),
    PromptStylePreset(
        style_id="film-kodachrome-64",
        label="Archival Slide 64",
        group="Film Stock & Period",
        description=(
            "Fine-grain archival daylight reversal transparency film with rich tonal "
            "density, deep clean primaries, and punchy documentary micro-contrast."
        ),
        prefix=(
            "Full-bleed archival color reversal slide photograph on crisp fine-grain "
            "daylight transparency film, rich luminous tonal density with deep clean "
            "primaries and crisp micro-contrast, razor-sharp optical focus and "
            "authentic late-20th-century documentary color fidelity."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no borders; vibrant positive "
            "transparency brilliance, clean anchored shadows with brightly lit faces, "
            "crisp optical clarity and authentic analog permanence."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, washed-out faded low contrast, "
            "muddy pastel haze, hazy milky blacks"
        ),
    ),
    # --- Group 4: Photography & Editorial ---
    PromptStylePreset(
        style_id="photo-editorial-fashion",
        label="Luxury Editorial",
        group="Photography & Editorial",
        description=(
            "Medium-format magazine editorial portraiture with sculpted clean "
            "daylight bounce, radiant skin texture, and crisp luxury garment drape."
        ),
        prefix=(
            "Full-bleed high-fashion magazine editorial photograph shot on "
            "medium-format portrait prime optics, sculpted clean studio-and-window "
            "bounce lighting, luminous glowing skin with refined authentic texture, "
            "crisp couture garment drape and weave, polished clean tonal separation."
        ),
        suffix=(
            "Edge-to-edge full-frame editorial photograph with no borders; confident "
            "luxury publication polish, bright radiant key light with clean open "
            "fill, balanced high-craft color harmony and silky optical depth."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, amateur snapshot, "
            "messy harsh flash, muddy drab color"
        ),
    ),
    PromptStylePreset(
        style_id="photo-street-candid",
        label="Street Candid Doc",
        group="Photography & Editorial",
        description=(
            "Unposed 35mm rangefinder reportage using pure available light, raw "
            "unretouched skin pores and stray hairs, and lived-in authenticity."
        ),
        prefix=(
            "Full-bleed candid documentary reportage photograph captured on a "
            "classic 35mm rangefinder prime lens using pure available ambient light, "
            "unposed authentic human moment, raw unretouched skin with natural pores, "
            "fine lines, and stray hairs, genuine lived-in environment."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no black bars; honest "
            "unpolished photojournalistic realism, crisp optical micro-contrast, "
            "natural everyday color balance and tactile real-world presence."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, posed studio glamour, "
            "fashion beauty lighting, glossy commercial look"
        ),
    ),
    PromptStylePreset(
        style_id="photo-macro-150mp",
        label="150MP Hyper-Detail",
        group="Photography & Editorial",
        description=(
            "Ultra-sharp medium-format technical photography resolving eyelashes, "
            "fine pores, and crisp thread weave under pristine neutral light."
        ),
        prefix=(
            "Full-bleed technical medium-format 150-megapixel photograph captured "
            "with an ultra-sharp apochromatic prime lens, astonishing optical "
            "resolving power revealing individual eyelashes, delicate iris texture, "
            "fine skin pores, and crisp fabric thread weave under clean neutral "
            "illumination."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no borders; clinical "
            "museum-grade sharpness without artificial sharpening halos, pristine "
            "neutral color accuracy, breathtaking micro-texture density across "
            "every surface."
        ),
        negative_append=(
            f"{_LUMINOUS_PHOTOREAL_NEGATIVE}, soft focus, blurry details, "
            "hazy dreamy glow, heavy film grain"
        ),
    ),
    PromptStylePreset(
        style_id="photo-silver-monochrome",
        label="Silver Monochrome",
        group="Photography & Editorial",
        description=(
            "Pure neutral silver-gelatin black-and-white darkroom print with "
            "luminous porcelain highlights, velvety detailed blacks, and zero color cast."
        ),
        prefix=(
            "Full-bleed fine-art black-and-white monochrome photograph captured on a "
            "dedicated monochrome rangefinder sensor with apochromatic prime optics, "
            "luminous ten-zone silver-gelatin tonal scale, radiant porcelain "
            "highlights, velvety yet detailed blacks, crisp tactile skin and fabric "
            "texture."
        ),
        suffix=(
            "Edge-to-edge full-frame pure monochrome photograph with no borders; "
            "completely colorless neutral silver-grey tonal elegance, sculpted "
            "directional light, timeless gallery darkroom print clarity."
        ),
        negative_append=(
            f"{_PHOTOREAL_NEGATIVE}, color, colored photo, sepia tint, "
            "warm brown tint, blue tint, underexposed muddy dark greys, "
            "flat washed-out contrast"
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
