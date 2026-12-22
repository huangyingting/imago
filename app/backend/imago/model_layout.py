"""Canonical family-organized model directory layout and shared component rules.

Directory contract under ``model_root`` (``/data/ComfyUI/models``):
- ``diffusion_models/<family>/<slug>__<variant>.<ext>``
- ``loras/<family>/<collection>/<slug>__v<semver>.safetensors``
- ``loras/_internal/<family>/<slug>__v<semver>.safetensors``
- ``controlnet/<family>/<slug>__<variant>.<ext>``
- ``text_encoders/<encoder-arch>__<precision>.<ext>`` (shared pool)
- ``vae/<vae-arch>__<variant>.<ext>`` (shared pool)
- ``upscale_models/<scale>-<name>.<ext>`` (shared pool)
"""

from __future__ import annotations

import re
from typing import Iterable

MODEL_FAMILIES: tuple[str, ...] = ("krea2", "moss_image", "qwen_image", "z_image", "ideogram46")

FAMILY_LABELS: dict[str, str] = {
    "krea2": "Krea 2",
    "moss_image": "MOSS-Image",
    "qwen_image": "Qwen Image 2.1",
    "z_image": "Z-Image Turbo",
    "ideogram46": "Ideogram 4.6",
}

FAMILY_ORDER: dict[str, int] = {
    family: index for index, family in enumerate(MODEL_FAMILIES)
}

# Shared component defaults (canonical names inside shared pools).
DEFAULT_KREA2_DIT = "krea2/krea2-moody-mix__v7.0-bf16.safetensors"
DEFAULT_KREA2_TEXT_ENCODER = "qwen3-vl-4b__bf16.safetensors"
DEFAULT_KREA2_VAE = "qwen-image-16ch__bf16.safetensors"
DEFAULT_KREA2_CONTROL = "krea2/krea2-depth-control-lora__21889413.safetensors"
DEFAULT_KREA2_LORA = "krea2/styles/krea2-atmospheric-photography__v1.0.0.safetensors"
DEFAULT_KREA2_IDENTITY_LORA = "_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors"
DEFAULT_KREA2_FAST_LORA = "_internal/krea2/krea2-turbo-distill-4step__v1.1.0.safetensors"
DEFAULT_KREA2_EXPLORE_LORA = "_internal/krea2/krea2-turbo-sda__v1.0.0.safetensors"
DEFAULT_KREA2_STYLE_REF_LORA = "_internal/krea2/ostris-krea2-style-reference__v1.0.0.safetensors"
DEFAULT_MOSS_DMD_LORA = "_internal/moss_image/lodestones-moss-image-sft-8step-dmd__v1.0.0.safetensors"
DEFAULT_MOSS_INT8_TEXT_ENCODER = "qwen3.5-9b__int8_convrot.safetensors"
DEFAULT_MOSS_BF16_TEXT_ENCODER = "qwen3.5-9b__bf16"
DEFAULT_IDEOGRAM46_TEXT_ENCODER = "qwen3-vl-8b__bf16.safetensors"
DEFAULT_IDEOGRAM46_VAE = "flux2-vae__f32.safetensors"
DEFAULT_IDEOGRAM46_MAGIC_PROMPT_LORA = (
    "_internal/ideogram46/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
)
IDEOGRAM46_MAGIC_PROMPT_LORA_CANDIDATES: tuple[str, ...] = (
    DEFAULT_IDEOGRAM46_MAGIC_PROMPT_LORA,
    "ideogram46/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
    "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
)

_FAMILY_SLUG_PREFIXES: dict[str, tuple[str, ...]] = {
    "krea2": ("krea2-", "krea-"),
    "moss_image": ("moss-", "moss_image_"),
    "qwen_image": ("qwen-image-", "qwen_image_"),
    "z_image": ("z-image-", "z_image_"),
    "ideogram46": ("ideogram46-",),
}

_TOKEN_MAP: dict[str, str] = {
    "bf16": "BF16",
    "fp16": "FP16",
    "f16": "FP16",
    "fp8": "FP8",
    "f32": "FP32",
    "fp32": "FP32",
    "int8": "INT8",
    "convrot": "ConvRot",
    "int8_convrot": "INT8",
    "int8_tensorwise": "INT8",
    "tensorwise": "Tensorwise",
    "premium": "Premium",
    "sft": "SFT",
    "dmd": "DMD",
    "dev": "Dev",
    "rgba": "RGBA",
    "vae": "VAE",
    "pro": "Pro",
    "se": "SE",
    "turbo": "Turbo",
    "mix": "Mix",
    "moody": "Moody",
    "pornmaster": "PornMaster",
    "collectors": "Collectors",
}


def family_from_model_path(name: str | None) -> str | None:
    """Return the declared family prefix from ``<family>/<file>`` when recognized."""
    if not name or "/" not in name:
        return None
    head = name.split("/", 1)[0]
    return head if head in FAMILY_LABELS else None


def vae_latent_arch(name: str | None) -> str | None:
    """Classify a VAE asset name into its compatible latent architecture."""
    if not name:
        return None
    leaf = name.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if leaf.startswith("flux2-vae"):
        return "flux2_32ch"
    if leaf.startswith("qwen-image-64ch"):
        return "qwen_image_64ch_rgba"
    if leaf.startswith(("qwen-image-16ch", "wan2.1-vae")):
        return "krea2_16ch"
    if leaf.startswith("flux1-ae"):
        return "flux1_16ch"
    return None


def filter_decode_vaes(
    installed_vaes: Iterable[str],
    latent_arch: str,
) -> list[str]:
    """Return only installed VAEs whose latent architecture matches ``latent_arch``."""
    if not latent_arch:
        return []
    return [
        vae
        for vae in installed_vaes
        if vae_latent_arch(vae) == latent_arch
    ]


def _humanize_slug(slug: str) -> str:
    parts = [p for p in re.split(r"[-_]+", slug) if p]
    out: list[str] = []
    for part in parts:
        lower = part.casefold()
        if lower in _TOKEN_MAP:
            out.append(_TOKEN_MAP[lower])
        elif re.fullmatch(r"v\d+(?:\.\d+)?[a-z]*", lower):
            out.append(part.upper())
        else:
            out.append(part.capitalize())
    return " ".join(out)


def _format_variant_badge(variant: str) -> str:
    # Split on hyphens while keeping int8_convrot intact.
    raw_tokens = [tok for tok in variant.split("-") if tok]
    rendered: list[str] = []
    for tok in raw_tokens:
        lower = tok.casefold()
        if lower in _TOKEN_MAP:
            rendered.append(_TOKEN_MAP[lower])
        elif re.fullmatch(r"v\d+(?:\.\d+)?[a-z]*", lower):
            rendered.append(tok.upper())
        else:
            rendered.append(tok.replace("_", " ").upper() if len(tok) <= 4 else tok.capitalize())
    return " · ".join(rendered)


def parse_checkpoint_display(
    model_id: str,
    *,
    family: str | None = None,
    declared_name: str | None = None,
) -> tuple[str, str]:
    """Derive a clean ``(label, badge)`` pair for UI display from a canonical model ID."""
    resolved_family = family or family_from_model_path(model_id) or ""
    leaf = model_id.rsplit("/", 1)[-1]
    stem = re.sub(r"\.(?:safetensors|sft|ckpt|pth)$", "", leaf, flags=re.IGNORECASE)

    if "__" in stem:
        slug, variant = stem.split("__", 1)
    else:
        slug, variant = stem, ""

    badge = _format_variant_badge(variant) if variant else ""
    if "__" in stem:
        # Canonical <family>-<slug>__<variant> names already separate label and version badge cleanly.
        trimmed = slug
        for prefix in _FAMILY_SLUG_PREFIXES.get(resolved_family, ()):
            if trimmed.casefold().startswith(prefix):
                candidate = trimmed[len(prefix) :]
                if candidate:
                    trimmed = candidate
                break
        if declared_name and resolved_family in {"qwen_image", "z_image"}:
            return declared_name, badge
        label = _humanize_slug(trimmed) or declared_name or stem
        return label, badge

    if declared_name:
        return declared_name, badge

    label = _humanize_slug(slug) or stem
    return label, badge
