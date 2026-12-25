"""MOSS-Image LoRA keys, targets and header validation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from ...loaders import DEFAULT_MODEL_ROOT, _require_family_lora
from ...lora import meta_weight_shapes, validate_lora_file
from ...quantization import strip_checkpoint_prefix
from ...models.moss_image import MOSSImageTransformer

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
    parts = strip_checkpoint_prefix(stem).split(".")
    if len(parts) == 4 and parts[2] == "proj":
        parts = [parts[0], parts[1], parts[3]]
    if len(parts) != 3 or parts[0] != "layers" or not parts[1].isdigit():
        return None
    return f"layers.{parts[1]}.{parts[2]}" if parts[2] in PROJECTIONS else None


def projection_targets(shapes: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """Each LoRA target's weight shape in a MOSS DiT of these weight
    ``shapes`` (by module name), including the fused ``qkv`` projection."""
    targets = {}
    for name, shape in shapes.items():
        parts = name.split(".")
        if len(parts) == 4 and parts[0] == "layers" and parts[2] == "proj":
            targets[f"layers.{parts[1]}.{parts[3]}"] = shape
    for name, (rows, columns) in list(targets.items()):
        if name.endswith(".q"):
            targets[name.removesuffix(".q") + ".qkv"] = (3 * rows, columns)
    return targets


@lru_cache(maxsize=1)
def lora_targets() -> dict[str, tuple[int, ...]]:
    """Each LoRA target's weight shape in the standard MOSS DiT."""
    return projection_targets(meta_weight_shapes(MOSSImageTransformer))


def require_moss_lora(
    name: str,
    model_root: str = DEFAULT_MODEL_ROOT,
    *,
    model_path: str | Path | None = None,
) -> str:
    """The LoRA ``name``, checked against the DiT it will patch: a
    single-file checkpoint's own shapes at ``model_path``, else the
    standard MOSS DiT's."""
    path = _require_family_lora(name, model_root, "moss_image")
    targets = None
    if model_path is not None and Path(model_path).is_file():
        from .checkpoint import checkpoint_weight_shapes

        targets = projection_targets(checkpoint_weight_shapes(Path(model_path)))
    validate_moss_lora(path, targets)
    return path


def validate_moss_lora(path: str | Path, targets: Mapping[str, tuple[int, ...]] | None = None) -> None:
    """Validate a MOSS-Image-SFT LoRA (down/up or A/B, with or without
    ``.proj.``, including fused ``qkv``) against ``targets``, by default
    the standard MOSS DiT's."""
    validate_lora_file(path, lora_target, lora_targets() if targets is None else targets, label="MOSS", lokr=False)
