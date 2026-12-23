"""Canonical family-organized model directory layout and shared component rules.

Directory contract under ``model_root`` (``/data/ComfyUI/models``):
- ``diffusion_models/<family>/<slug>__<variant>.<ext>``
- ``loras/<family>/<collection>/<slug>__v<semver>.safetensors``
- ``loras/_internal/<family>/<slug>__v<semver>.safetensors``
- ``controlnet/<family>/<slug>__<variant>.<ext>``
- ``text_encoders/<encoder-arch>__<precision>.<ext>`` (shared pool)
- ``vae/<vae-arch>__<variant>.<ext>`` (shared pool)
- ``upscale_models/<scale>-<name>.<ext>`` (shared pool)
- ``SEEDVR2/`` (SeedVR2 weights and text embeddings)
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

from .loaders import MODEL_SUFFIXES

_MODEL_SUFFIX = re.compile(
    "(?:" + "|".join(re.escape(suffix) for suffix in MODEL_SUFFIXES) + ")$", re.IGNORECASE,
)

#: The directory under ``model_root`` that holds the SeedVR2 weights.
SEEDVR2_DIR = "SEEDVR2"

#: How file-format tokens (precision, quantization, component kind) read.
#: Checkpoint-name words come from the declared bundles instead.
_FORMAT_TOKENS: dict[str, str] = {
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
    "rgba": "RGBA",
    "vae": "VAE",
}


@lru_cache(maxsize=1)
def _declared_spellings() -> dict[str, str]:
    """Acronyms and mixed-case words as the declared bundle names spell them
    (``SFT``, ``DMD``, ``MOSS``), keyed by their lower-case form."""
    from .bundles import declared_bundles

    spellings: dict[str, str] = {}
    for bundle in declared_bundles():
        for word in re.split(r"[\s_/()-]+", bundle.name):
            if word and word != word.lower() and word != word.capitalize():
                spellings.setdefault(word.casefold(), word)
    return spellings


def _token_spelling(token: str) -> str | None:
    lower = token.casefold()
    return _FORMAT_TOKENS.get(lower) or _declared_spellings().get(lower)


def family_descriptor(family: str | None):
    """The first registered backend descriptor of ``family``."""
    from .backends.registry import registered_descriptors

    return next(
        (descriptor for descriptor in registered_descriptors() if descriptor.family == family),
        None,
    )


def family_from_model_path(name: str | None) -> str | None:
    """Return the declared family prefix from ``<family>/<file>`` when recognized."""
    if not name or "/" not in name:
        return None
    head = name.split("/", 1)[0]
    return head if family_descriptor(head) is not None else None


def vae_latent_arch(name: str | None) -> str | None:
    """The latent architecture of the backend whose VAEs ``name`` belongs to."""
    from .backends.registry import registered_descriptors

    return next(
        (descriptor.latent_arch for descriptor in registered_descriptors()
         if descriptor.decodes_vae(name)),
        None,
    )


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
        if spelling := _token_spelling(part):
            out.append(spelling)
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
        if spelling := _token_spelling(tok):
            rendered.append(spelling)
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
    stem = _MODEL_SUFFIX.sub("", leaf)

    if "__" in stem:
        slug, variant = stem.split("__", 1)
    else:
        slug, variant = stem, ""

    badge = _format_variant_badge(variant) if variant else ""
    if "__" in stem:
        # Canonical <family>-<slug>__<variant> names already separate label and version badge cleanly.
        if declared_name:
            return declared_name, badge
        trimmed = slug
        descriptor = family_descriptor(resolved_family)
        for prefix in descriptor.checkpoint_prefixes if descriptor is not None else ():
            if trimmed.casefold().startswith(prefix):
                candidate = trimmed[len(prefix) :]
                if candidate:
                    trimmed = candidate
                break
        label = _humanize_slug(trimmed) or stem
        return label, badge

    if declared_name:
        return declared_name, badge

    label = _humanize_slug(slug) or stem
    return label, badge
