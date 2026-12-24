"""Curated, empirically validated HD prompt style presets (prefix, suffix, negative)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_PROMPT_PREFIX_LENGTH = 2_048

#: Shared anti-roughness / anti-letterbox negative terms appended by director
#: cinema presets on CFG-capable runs (validated in issue #250).
_DIRECTOR_CINEMA_NEGATIVE = (
    "letterbox, black bars, cinema bars, 2.39:1 bars, harsh digital sharpening, "
    "halos, oversharpened micro-noise, coarse film grain, gritty noise, "
    "blotchy rough skin, posterized shadows, plastic airbrushed skin"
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
    PromptStylePreset(
        style_id="director-imax-realism",
        label="IMAX 65mm natural realism",
        group="Director cinema",
        description=(
            "ARRI Alexa 65 / 65mm prime optical clarity with full-bleed framing, "
            "fine organic skin micro-texture, and zero coarse grain (issue #250)."
        ),
        prefix=(
            "Full-bleed photographic film still, captured on ARRI Alexa 65 with "
            "Panavision 65mm prime optics, ultra-clean optical resolving power, "
            "natural unretouched human skin with subtle fine pores and delicate "
            "highlights, authentic tactile fabrics and practical-set depth."
        ),
        suffix=(
            "Edge-to-edge full-frame image filling the entire canvas with no "
            "letterbox bars; clean finely resolved optical detail, silky highlight "
            "roll-off, natural tonal depth, ultra-fine nearly imperceptible grain."
        ),
        negative_append=_DIRECTOR_CINEMA_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="director-hk-noir",
        label="Wong Kar-wai 500T neon noir",
        group="Director cinema",
        description=(
            "Christopher Doyle / Kodak Vision3 500T tungsten-jade atmospheric night "
            "color, lush wet reflections, and lyrical optical halation (issue #250)."
        ),
        prefix=(
            "Full-bleed 35mm cinema still inspired by 1990s Hong Kong neon-noir "
            "cinematography on Kodak Vision3 500T tungsten stock with vintage Cooke "
            "Speed Panchro primes, lush emerald-jade shadows, warm amber practical "
            "pools, subtle optical halation on specular highlights, natural refined skin."
        ),
        suffix=(
            "Edge-to-edge full-frame composition with no black bars; rich velvety "
            "shadows, painterly color separation between warm tungsten and cool "
            "jade-cyan reflections, fine smooth photochemical film texture."
        ),
        negative_append=_DIRECTOR_CINEMA_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="director-monolith-epic",
        label="Villeneuve atmospheric monolith",
        group="Director cinema",
        description=(
            "Roger Deakins / Greig Fraser monumental architectural scale, luminous "
            "atmospheric haze, muted earth-slate palette, and crisp fine detail (issue #250)."
        ),
        prefix=(
            "Full-bleed large-format cinema still photographed with ARRI Alexa LF "
            "and Panavision Sphero 65 lenses, monumental quiet composition, sculptural "
            "directional light cutting through soft atmospheric mist, restrained "
            "desaturated slate, ochre, and bronze color grading, crisp natural textures."
        ),
        suffix=(
            "Edge-to-edge full-frame image without letterbox borders; immense sense "
            "of physical scale and silence, graduated shadow falloff, finely resolved "
            "architectural and skin detail free of harsh sharpening."
        ),
        negative_append=_DIRECTOR_CINEMA_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="director-chiaroscuro",
        label="Deakins candlelit chiaroscuro",
        group="Director cinema",
        description=(
            "Single-source motivated practical lighting, sculptural shadow modeling, "
            "warm-amber vs cool-slate contrast, and finely resolved skin (issue #250)."
        ),
        prefix=(
            "Full-bleed master-cinematography film still lit primarily by motivated "
            "practical light sources, sculptural chiaroscuro falloff across faces and "
            "materials, warm golden-amber key light balanced against deep cool-blue "
            "ambient shadows, ARRI Master Prime clarity and refined natural skin."
        ),
        suffix=(
            "Edge-to-edge full-frame photograph with no cinema bars; velvety shadow "
            "gradation preserving subtle dark detail, realistic luminous catchlights, "
            "clean fine-grained cinematic finish."
        ),
        negative_append=_DIRECTOR_CINEMA_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="director-golden-humanist",
        label="Malick golden-hour humanist",
        group="Director cinema",
        description=(
            "Emmanuel Lubezki natural magic-hour backlight, luminous sun-kissed skin "
            "and hair rim light, organic airy depth, and delicate warmth (issue #250)."
        ),
        prefix=(
            "Full-bleed poetic natural-light cinema still shot on 65mm large-format "
            "film during golden magic hour, luminous backlit rim light along hair and "
            "shoulders, open airy optical depth, delicate warm amber-peach highlights "
            "and honest unposed human presence with fine natural skin."
        ),
        suffix=(
            "Edge-to-edge full-frame composition with no black bars; gentle organic "
            "flare-free highlight roll-off, rich natural color harmony, finely "
            "resolved tactile textures with smooth clean tonal transitions."
        ),
        negative_append=_DIRECTOR_CINEMA_NEGATIVE,
    ),
    PromptStylePreset(
        style_id="period-cinema",
        label="Period cinema 35mm",
        group="Cinema",
        description="ARRI Alexa 65 + Cooke prime lenses, 35mm film grain, real actors in period costume on a practical set.",
        prefix=(
            "Cinematic period film still: a photorealistic frame shot on ARRI Alexa 65 with Cooke prime lenses, "
            "subtle 35mm film grain. Real actors in historical costume on a practical set, authentic woven silk, "
            "wood, and lacquer textures, natural skin with visible pores and fine lines. Single photographic frame; "
            "no watermark, illustration, painting, CGI, video-game render or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="cinema-film",
        label="Cinematic 35mm film",
        group="Cinema",
        description="ARRI Alexa 65 + Cooke prime lenses, subtle 35mm grain, real actors on a practical set with natural skin.",
        prefix=(
            "Cinematic film still: a photorealistic frame shot on ARRI Alexa 65 with Cooke prime lenses, "
            "subtle 35mm film grain. Real actors in costume on a practical set, natural skin with visible pores "
            "and fine lines. Single photographic frame; no watermark, illustration, painting, CGI, video-game render "
            "or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="noir-neon",
        label="Nocturnal 35mm film",
        group="Cinema",
        description="Panavision anamorphic lenses on Kodak Vision3 500T film stock, deep blacks and fine nocturnal film grain.",
        prefix=(
            "Low-light 35mm cinema still: a photorealistic frame shot on Panavision anamorphic prime lenses "
            "with Kodak Vision3 500T high-speed film stock, rich deep blacks and organic shadow roll-off, crisp fine "
            "film grain, real people on a practical location, natural skin with visible pores and fine lines. "
            "Single photographic frame; no watermark, illustration, painting, CGI, video-game render or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="leica-photo",
        label="Leica documentary",
        group="Photography",
        description="Leica M11 50mm f/1.4 Summilux documentary realism with raw skin pores, stray hairs, and optical fidelity.",
        prefix=(
            "Candid documentary photograph: a photorealistic frame shot on Leica M11 with 50mm f/1.4 Summilux lens, "
            "natural optical tonal range, unposed real people on a real-world location, authentic raw skin with "
            "visible pores, fine lines, and stray hairs. Single photographic frame; no watermark, illustration, "
            "painting, CGI, video-game render or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="ultra-detailed",
        label="Ultra-detailed 150MP",
        group="Photography",
        description="Phase One IQ4 150MP medium-format optical micro-contrast for pores, lashes, and fine fabric weave.",
        prefix=(
            "Ultra-detailed medium-format photograph: a razor-sharp photorealistic frame shot on Phase One IQ4 150MP "
            "with 85mm prime lens, high optical micro-contrast and resolving power, real-world surfaces with crisp "
            "fabric weave, eyelashes, natural skin with visible pores and fine lines. Single photographic frame; "
            "no watermark, illustration, painting, CGI, video-game render or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="magazine-editorial",
        label="Editorial magazine",
        group="Photography",
        description="Hasselblad X2D medium-format 90mm portrait with refined tonal separation and crisp garment textures.",
        prefix=(
            "Editorial magazine photograph: a photorealistic frame shot on Hasselblad X2D medium format with 90mm "
            "prime lens, refined optical depth and clean tonal separation, crisp garment and material textures, "
            "high-resolution natural skin with visible pores and fine lines. Single photographic frame; no watermark, "
            "illustration, painting, CGI, video-game render or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="golden-hour",
        label="Portra 400 portrait",
        group="Photography",
        description="Canon RF 85mm f/1.2L with Kodak Portra 400 film color response, organic tonal roll-off, and natural skin.",
        prefix=(
            "Analog color portrait photograph: a photorealistic frame shot on Canon RF 85mm f/1.2L with Kodak Portra "
            "400 color response, gentle organic highlight roll-off, shallow optical depth of field, natural skin with "
            "visible pores, fine lines, and stray hairs. Single photographic frame; no watermark, illustration, "
            "painting, CGI, video-game render or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="vintage-analog",
        label="Medium-format vintage",
        group="Vintage & Art",
        description="Mamiya RZ67 110mm f/2.8 on Kodachrome 64 film with sharp optical focus and 1990s analog grain.",
        prefix=(
            "Vintage analog medium-format photograph: a sharp photorealistic frame shot on Mamiya RZ67 110mm f/2.8 "
            "with Kodachrome 64 film stock, crisp optical focus, authentic 1990s chemical print color response and "
            "fine analog grain, natural skin with visible pores and fine lines. Single photographic frame; "
            "no watermark, illustration, painting, CGI, video-game render or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="bw-fine-art",
        label="Fine art monochrome",
        group="Vintage & Art",
        description="Leica M11 Monochrom 50mm APO-Summicron pure black-and-white frame with ten-zone silver-gelatin tones.",
        prefix=(
            "Fine art monochrome photograph: a pure black-and-white frame shot on Leica M11 Monochrom with 50mm "
            "APO-Summicron lens, rich ten-zone silver-gelatin tonal gradation, deep blacks and crisp micro-detail, "
            "natural skin with visible pores and fine lines. Single monochrome photographic frame; no color, "
            "watermark, illustration, painting, CGI or airbrushed skin."
        ),
    ),
    PromptStylePreset(
        style_id="oil-painting",
        label="Classical oil painting",
        group="CG & Illustration",
        description="Textured linen canvas with visible oil brushstrokes, translucent glazes, and tactile painterly depth.",
        prefix=(
            "Classical oil painting on textured linen canvas: rich visible impasto brushstrokes, layered translucent "
            "oil glazes, fine painterly surface texture and tactile canvas weave throughout. Single painting frame; "
            "no watermark, live-action photography, camera lens grain, 3D CGI render or digital airbrush."
        ),
    ),
    PromptStylePreset(
        style_id="cinematic-3d",
        label="Cinematic 3D CGI",
        group="CG & Illustration",
        description="UE5 / Octane 3D animated film frame with stylized sculpt, subsurface skin shader, and PBR materials.",
        prefix=(
            "High-end 3D CGI animated film frame: stylized semi-realistic 3D character sculpt rendered in Unreal "
            "Engine 5 and Octane Render, detailed subsurface scattering skin shader, physically based fabric and "
            "individual hair strand simulation, crisp 3D optical depth of field. Single 3D CGI frame; no watermark, "
            "2D flat lineart, hand-drawn sketch or live-action photograph."
        ),
    ),
    PromptStylePreset(
        style_id="art-2d",
        label="2D anime film art",
        group="CG & Illustration",
        description="Theatrical 2D Japanese anime frame with crisp ink linework, cel-and-watercolor shading, and 2D artwork.",
        prefix=(
            "Theatrical 2D Japanese anime film frame: clean razor-sharp hand-drawn ink linework, stylized 2D anime "
            "character design, crisp cel-and-watercolor painted shading, detailed hand-painted 2D background artwork. "
            "Single 2D anime frame; no watermark, realistic human pores, live-action photograph, camera film grain "
            "or 3D CGI render."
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
