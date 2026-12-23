"""MOSS-Image LoRA keys, targets and header validation."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ...loaders import DEFAULT_MODEL_ROOT, _require_family_lora
from ...lora import meta_weight_shapes, validate_lora_file

#: The projections a MOSS LoRA patches; ``qkv`` spans the fused q, k and v.
PROJECTIONS = frozenset({"q", "k", "v", "qkv", "o", "ffn_up_gate", "ffn_down"})
_KOHYA_KEY = re.compile(
    r"^lora_unet_layers_(\d+)_(?:proj_)?(ffn_up_gate|ffn_down|qkv|[qkvo])$"
)


def lora_target(stem: str) -> str | None:
    """The ``layers.<index>.<projection>`` target of a MOSS adapter tensor
    stem: Kohya ``lora_unet_layers_<index>_[proj_]<projection>`` or a native
    ``layers.<index>.[proj.]<projection>`` path, optionally under
    ``diffusion_model.``, ``transformer.`` or ``model.diffusion_model.``."""
    kohya = _KOHYA_KEY.match(stem)
    if kohya is not None:
        return f"layers.{kohya.group(1)}.{kohya.group(2)}"
    for prefix in ("diffusion_model.", "transformer.", "model.diffusion_model."):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    parts = stem.split(".")
    if len(parts) == 4 and parts[2] == "proj":
        parts = [parts[0], parts[1], parts[3]]
    if len(parts) != 3 or parts[0] != "layers" or not parts[1].isdigit():
        return None
    return f"layers.{parts[1]}.{parts[2]}" if parts[2] in PROJECTIONS else None


@lru_cache(maxsize=1)
def lora_targets() -> dict[str, tuple[int, ...]]:
    """Each LoRA target's weight shape in the standard MOSS DiT, including
    the fused ``qkv`` projection."""
    from ...models.moss_image import MOSSImageTransformer

    targets = {}
    for name, shape in meta_weight_shapes(MOSSImageTransformer).items():
        parts = name.split(".")
        if len(parts) == 4 and parts[0] == "layers" and parts[2] == "proj":
            targets[f"layers.{parts[1]}.{parts[3]}"] = shape
    for name, (rows, columns) in list(targets.items()):
        if name.endswith(".q"):
            targets[name.removesuffix(".q") + ".qkv"] = (3 * rows, columns)
    return targets


def require_moss_lora(
    name: str,
    model_root: str = DEFAULT_MODEL_ROOT,
) -> str:
    path = _require_family_lora(name, model_root, "moss_image")
    validate_moss_lora(path)
    return path


def validate_moss_lora(path: str | Path) -> None:
    """Validate a MOSS-Image-SFT LoRA (down/up or A/B, with or without ``.proj.``, including fused ``qkv``)."""
    validate_lora_file(path, lora_target, lora_targets(), label="MOSS", lokr=False)
