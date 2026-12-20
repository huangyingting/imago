"""Curated, empirically validated HD prompt style prefix presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_PROMPT_PREFIX_LENGTH = 2_048


@dataclass(frozen=True)
class PromptStylePreset:
    style_id: str
    label: str
    group: str
    description: str
    prefix: str

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.style_id,
            "label": self.label,
            "group": self.group,
            "description": self.description,
            "prefix": self.prefix,
        }


PROMPT_STYLE_PRESETS: tuple[PromptStylePreset, ...] = (
    PromptStylePreset(
        style_id="period-cinema",
        label="Period cinema 35mm",
        group="Cinema",
        description="Dramatic volumetric sunbeams, chiaroscuro shadows, silk texture, and 35mm period film grading.",
        prefix=(
            "Epic Chinese period drama 35mm film still, directed by Zhang Yimou and Wong Kar-wai, "
            "dramatic volumetric window sunbeams piercing soft incense haze, rich chiaroscuro shadow depth, "
            "luxurious silk embroidery texture, warm amber rim accents against deep jade shadows, "
            "anamorphic shallow depth of field, Kodak Vision3 500T film grain, theatrical color grading."
        ),
    ),
    PromptStylePreset(
        style_id="cinema-film",
        label="Cinematic 35mm film",
        group="Cinema",
        description="Anamorphic movie still look with directional key light, golden rim, and fine Portra grain.",
        prefix=(
            "Cinematic 35mm anamorphic movie still, dramatic directional key light and deep moody shadows, "
            "warm golden rim light on hair, teal-and-amber theatrical color grading, Kodak Portra 400 fine film grain, "
            "rich cinematic atmosphere and shallow depth of field."
        ),
    ),
    PromptStylePreset(
        style_id="noir-neon",
        label="Neo-noir neon cinema",
        group="Cinema",
        description="Electric cyan and crimson neon rim light with velvety deep shadows and cinema clarity.",
        prefix=(
            "Moody nocturnal neo-noir 35mm cinema still inspired by Wong Kar-wai and Blade Runner, "
            "dramatic electric cyan and crimson neon rim lighting reflecting off glossy surfaces and skin, "
            "deep velvety black shadows, crisp high-definition lens clarity, rich atmospheric bokeh and cinematic contrast."
        ),
    ),
    PromptStylePreset(
        style_id="leica-photo",
        label="Leica documentary",
        group="Photography",
        description="Authentic candid window-light photography with crisp tonal contrast and natural skin pores.",
        prefix=(
            "Candid documentary photograph shot on Leica M11 50mm f/1.4 Summilux, natural available window light "
            "with crisp tonal contrast, authentic raw skin pores and stray hairs, unposed realism, deep natural shadows, "
            "true-to-life optical color."
        ),
    ),
    PromptStylePreset(
        style_id="ultra-detailed",
        label="Ultra-detailed 150MP",
        group="Photography",
        description="Razor-sharp medium-format optical micro-contrast for pores, lashes, knits, and fine textures.",
        prefix=(
            "Commercial ultra-detailed photograph shot on Phase One XF IQ4 150MP medium format with 85mm sharp prime lens, "
            "sculpted directional natural window sidelight, high micro-contrast and crisp specular catchlights, "
            "every single eyelash, natural skin pore, fabric knit fiber, and wood grain rendered in razor-sharp 8K optical fidelity."
        ),
    ),
    PromptStylePreset(
        style_id="magazine-editorial",
        label="Editorial magazine",
        group="Photography",
        description="Hasselblad medium-format fashion portrait with sculptural rim lighting and luxury polish.",
        prefix=(
            "Vogue high-fashion editorial portrait photographed on Hasselblad X2D medium format 90mm lens, "
            "sculptural directional rim lighting, luminous skin specular highlights, refined studio-grade shadow contrast, "
            "crisp luxury fabric texture, polished contemporary magazine color grading."
        ),
    ),
    PromptStylePreset(
        style_id="golden-hour",
        label="Golden hour backlight",
        group="Photography",
        description="Warm low-angle sunset backlight with glowing hair rim light and crisp high-definition clarity.",
        prefix=(
            "Luminous golden hour portrait photograph shot on Canon RF 85mm f/1.2L, warm low-angle sunset backlight "
            "creating glowing amber hair rim light and translucent skin radiance, crisp optical sharpness, "
            "rich honey-gold highlights balanced with cool deep shadows, natural high-definition micro-detail."
        ),
    ),
    PromptStylePreset(
        style_id="vintage-analog",
        label="Medium-format vintage",
        group="Vintage & Art",
        description="Sharp Mamiya 6x7 Kodachrome film look with warm amber highlights, deep teal shadows, and zero haze.",
        prefix=(
            "Crisp medium-format 1990s vintage analog photograph shot on Mamiya RZ67 110mm f/2.8 with Kodachrome 64 film, "
            "razor-sharp optical focus and high micro-contrast, rich nostalgic warm amber highlights, deep emerald-teal shadows, "
            "classic authentic analog film grain and timeless editorial color palette, zero haze, ultra-clear detail."
        ),
    ),
    PromptStylePreset(
        style_id="bw-fine-art",
        label="Fine art monochrome",
        group="Vintage & Art",
        description="Leica Monochrom high-contrast black-and-white photography with sculptural silver-gelatin detail.",
        prefix=(
            "Fine art black and white monochrome photograph shot on Leica M11 Monochrom 50mm APO-Summicron, "
            "dramatic Ansel Adams ten-zone tonal contrast, luminous silver-gelatin highlights and deep rich blacks, "
            "sculptural directional sidelight, razor-sharp pores, eyelashes, and fabric textures, pure monochrome grayscale."
        ),
    ),
    PromptStylePreset(
        style_id="oil-painting",
        label="Classical oil painting",
        group="CG & Illustration",
        description="Museum-grade Rembrandt/Sargent impasto oil canvas with chiaroscuro gallery lighting and crisp brushstrokes.",
        prefix=(
            "Museum-quality classical oil painting on textured linen canvas in the style of John Singer Sargent and Rembrandt, "
            "rich visible impasto oil brushstrokes and palette knife texture, dramatic chiaroscuro gallery lighting, "
            "luminous glazed skin tones and deep amber-umber shadows, crisp masterful painterly detail, pure oil painting artwork, not a photograph."
        ),
    ),
    PromptStylePreset(
        style_id="cinematic-3d",
        label="Cinematic 3D CGI",
        group="CG & Illustration",
        description="High-end UE5/Octane 3D animated movie render with stylized sculpt, SSS skin, and volumetric rim light.",
        prefix=(
            "3D CG animated movie render, Final Fantasy VII Remake and Pixar style stylized 3D CGI character art, "
            "rendered in Octane and Unreal Engine 5, smooth sculpted 3D CG porcelain face with large expressive 3D anime-realistic eyes, "
            "glossy subsurface scattering skin shader, ultra-crisp 3D rendered individual hair strands and fabric physics, "
            "dramatic volumetric 3D studio rim lighting, pure 3D computer graphics render, not a real photo."
        ),
    ),
    PromptStylePreset(
        style_id="art-2d",
        label="2D anime film art",
        group="CG & Illustration",
        description="Theatrical 2D cel-shaded Japanese anime illustration with crisp ink linework and painterly lighting.",
        prefix=(
            "Pure 2D Japanese anime illustration, 2D cel-shaded theatrical anime film key visual in the style of Kyoto Animation and Makoto Shinkai, "
            "clean sharp black ink lineart outlines, stylized 2D anime character face with expressive anime eyes, "
            "vivid hand-painted gouache and watercolor background, luminous cel-shaded sunlight and crisp 2D highlights, "
            "flat 2D anime art style, strictly illustration, no 3D render, no realistic photograph."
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


def apply_prompt_prefix(prompt: str, style_id: str, custom_prefix: str = "") -> str:
    prefix = resolve_prompt_prefix(style_id, custom_prefix)
    body = prompt.strip()
    if not prefix:
        return prompt
    if not body:
        return prefix
    if body.casefold().startswith(prefix.casefold()):
        return body
    return f"{prefix} {body}"


def prompt_style_options() -> list[dict[str, Any]]:
    return [preset.as_json() for preset in PROMPT_STYLE_PRESETS]
