"""Krea 2 checkpoint, LoRA, VAE and text-encoder loading and asset checks."""

from __future__ import annotations

import logging
from functools import lru_cache
from math import prod
from pathlib import Path

import torch

from .. import accel
from ..asset_checks import Shapes, weight_shapes
from ..loaders import (
    DEFAULT_MODEL_ROOT,
    FP8LoadPlan,
    Int8LoadPlan,
    _load_into,
    _require_family_lora,
    _resolve_weight_only_fp8_backend,
    available_models,
    load_state_dict,
    require_model,
)
from ..lora import ADAPTER_SUFFIXES, _normalize_target
from ..models.dit import Krea2Config, SingleStreamDiT
from ..models.vae import WanVAE

logger = logging.getLogger(__name__)


def available_krea2_models(model_root: str = DEFAULT_MODEL_ROOT) -> list[str]:
    """List only positively recognized Krea2 diffusion checkpoints under ``diffusion_models/krea2/``."""
    from ..bundles import checkpoint_family

    models = []
    for name in available_models("diffusion_models", model_root, recursive=True):
        parts = name.split("/")
        if len(parts) != 2 or parts[0].startswith((".", "_")):
            continue
        if parts[0] != "krea2":
            continue
        if checkpoint_family(model_root, name) not in {None, "krea2"}:
            continue
        try:
            require_krea2_model(name, model_root)
        except (OSError, ValueError) as exc:
            logger.warning("excluding incompatible diffusion model %s: %s", name, exc)
        else:
            models.append(name)
    return models


def require_krea2_model(
    name: str, model_root: str = DEFAULT_MODEL_ROOT,
) -> str:
    path = require_model("diffusion_models", name, model_root, "Krea 2 checkpoint")
    krea2_checkpoint_shapes(path)
    return path


def require_krea2_lora(
    name: str,
    model_root: str = DEFAULT_MODEL_ROOT,
    *,
    model_path: str | Path | None = None,
) -> str:
    path = _require_family_lora(name, model_root, "krea2")
    targets = (
        krea2_checkpoint_shapes(model_path)
        if model_path is not None else None
    )
    validate_krea2_lora(path, targets)
    return path


def load_dit(
    name: str,
    device="cuda",
    dtype=torch.bfloat16,
    model_root: str = DEFAULT_MODEL_ROOT,
    fp8_backend: str = "auto",
    int8_backend: str = "auto",
) -> SingleStreamDiT:
    from ..marlin import dequantize_fp8_weight
    from ..quantization import (
        FLOAT8_DTYPES,
        parse_quantized_checkpoint,
        try_reserve_conversion,
    )
    from ..int8 import (
        dequantize_int8_convrot,
        resolve_int8_backend,
    )

    path = require_krea2_model(name, model_root)
    logger.info("loading diffusion model %s", path)
    sd = load_state_dict(path, prefix="model.diffusion_model.")
    # Some community Krea2 files carry two documented non-model payload
    # tensors; neither exists in the official architecture.
    sd.pop("last.down.weight", None)
    sd.pop("last.up.weight", None)
    checkpoint = parse_quantized_checkpoint(sd, label="Krea2")
    sd = checkpoint.state
    config = Krea2Config.from_state_dict(sd)
    logger.info("krea2 config: %s", config)
    with torch.device("meta"):
        model = SingleStreamDiT(config)
    if checkpoint.kind == "int8":
        selected_int8_backend = resolve_int8_backend(
            int8_backend,
            device,
            dtype,
        )
        reservation = (
            try_reserve_conversion(
                device,
                checkpoint.converted_nbytes(dtype),
            )
            if (
                selected_int8_backend == "convert"
                and int8_backend == "auto"
            )
            else None
        )
        try:
            if selected_int8_backend == "convert":
                sd = {
                    key: dequantize_int8_convrot(
                        value,
                        checkpoint.int8_specs[key],
                        dtype,
                        device,
                    )
                    if key in checkpoint.int8_specs
                    else value
                    for key, value in sd.items()
                }
            model = _load_into(
                model,
                sd,
                dtype,
                device,
                preserve_int8=selected_int8_backend == "kernel",
            )
        finally:
            if reservation is not None:
                reservation.release()
        if selected_int8_backend == "kernel":
            model._int8_load_plan = Int8LoadPlan(
                selected_int8_backend,
                dtype,
                checkpoint.int8_specs,
            )
        return model

    uses_float8 = checkpoint.kind == "fp8"
    converted_bytes = checkpoint.converted_nbytes(dtype)
    native_auto = (
        uses_float8
        and fp8_backend == "auto"
        and _resolve_weight_only_fp8_backend(
            fp8_backend,
            device,
            dtype,
            converted_bytes,
            available_bytes=0,
        )
        == "native"
    )
    reservation = (
        try_reserve_conversion(device, converted_bytes)
        if uses_float8 and fp8_backend == "auto" and not native_auto
        else None
    )
    try:
        backend = (
            "convert"
            if reservation is not None
            else _resolve_weight_only_fp8_backend(
                fp8_backend,
                device,
                dtype,
                converted_bytes,
                available_bytes=0 if fp8_backend == "auto" else None,
            )
            if uses_float8
            else "convert"
        )
        if backend == "convert":
            sd = {
                key: dequantize_fp8_weight(
                    value,
                    checkpoint.fp8_scales.get(key),
                    dtype,
                )
                if value.dtype in FLOAT8_DTYPES
                else value
                for key, value in sd.items()
            }
        model = _load_into(
            model,
            sd,
            dtype,
            device,
            preserve_float8=backend in {"native", "marlin"},
        )
    finally:
        if reservation is not None:
            reservation.release()
    if backend in {"native", "marlin"}:
        model._fp8_load_plan = FP8LoadPlan(
            backend,
            dtype,
            checkpoint.fp8_scales,
            checkpoint.scaled_fp8,
        )
    return model


def load_vae(name: str, device="cuda",
             dtype=torch.bfloat16, model_root: str = DEFAULT_MODEL_ROOT) -> WanVAE:
    path = require_model("vae", name, model_root, "image VAE")
    logger.info("loading vae %s", path)
    sd = load_state_dict(path)
    dim = sd["decoder.head.0.gamma"].shape[0]
    image_channels = sd["encoder.conv1.weight"].shape[1]
    conv_out_channels = sd["decoder.head.2.weight"].shape[0]
    with torch.device("meta"):
        model = WanVAE(dim=dim, z_dim=16, dim_mult=(1, 2, 4, 4), num_res_blocks=2,
                       attn_scales=(), temperal_downsample=(False, True, True),
                       image_channels=image_channels, conv_out_channels=conv_out_channels)
    if device != "cpu":
        accel.tune_backends()
    return _load_into(model, sd, dtype, device)


def load_text_encoder(
    name: str,
    device="cuda",
    dtype=torch.bfloat16,
    model_root: str = DEFAULT_MODEL_ROOT,
    fp8_backend: str = "auto",
    int8_backend: str = "auto",
):
    from ..models.text_encoder import Qwen3VLTextEncoder

    path = require_model("text_encoders", name, model_root, "text encoder")
    logger.info("loading text encoder %s", path)
    return Qwen3VLTextEncoder(
        path,
        device=device,
        dtype=dtype,
        fp8_backend=fp8_backend,
        int8_backend=int8_backend,
    )


def krea2_checkpoint_shapes(path: str | Path) -> Shapes:
    if Path(path).suffix.lower() == ".pth":
        raise ValueError("Krea2 diffusion checkpoints require a safetensors container")
    raw = weight_shapes(path)
    prefix = "model.diffusion_model."
    shapes = (
        {key.removeprefix(prefix): shape for key, shape in raw.items() if key.startswith(prefix)}
        if any(key.startswith(prefix) for key in raw)
        else raw
    )
    required = {
        "first.weight",
        "last.linear.weight",
        "blocks.0.attn.wq.weight",
        "blocks.0.attn.wk.weight",
        "blocks.0.attn.qknorm.qnorm.scale",
        "blocks.0.attn.qknorm.knorm.scale",
        "txtfusion.projector.weight",
        "txtfusion.layerwise_blocks.0.prenorm.scale",
    }
    if not required <= shapes.keys():
        raise ValueError(f"not a recognized Krea2 diffusion checkpoint: {path}")
    first = shapes["first.weight"]
    if (
        len(first) != 2 or first[0] <= 0 or first[1] != 64
        or shapes["last.linear.weight"] != (64, first[0])
        or shapes["blocks.0.attn.wq.weight"] != (first[0], first[0])
        or shapes["blocks.0.attn.qknorm.qnorm.scale"] != (128,)
        or shapes["blocks.0.attn.qknorm.knorm.scale"] != (128,)
    ):
        raise ValueError(f"unsupported Krea2 diffusion tensor shapes: {path}")
    return shapes


@lru_cache(maxsize=1)
def _standard_lora_targets() -> Shapes:
    with torch.device("meta"):
        model = SingleStreamDiT(Krea2Config())
    return {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
        if name.endswith(".weight")
    }


def validate_krea2_lora(path: str | Path, targets: Shapes | None = None) -> None:
    targets = _standard_lora_targets() if targets is None else targets
    kohya = {
        f"lora_unet_{name.removesuffix('.weight').replace('.', '_')}":
        name.removesuffix(".weight")
        for name in targets if name.endswith(".weight")
    }
    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for key, shape in weight_shapes(path).items():
        for suffix, slot in ADAPTER_SUFFIXES:
            if key.endswith(suffix):
                source = key[:-len(suffix)]
                target = kohya.get(source, _normalize_target(source, "diffusion_model."))
                pair = pairs.setdefault(target, {})
                if slot in pair:
                    raise ValueError(f"duplicate Krea2 LoRA tensor: {key}")
                pair[slot] = shape
                break
        else:
            raise ValueError(f"unsupported Krea2 LoRA tensor: {key}")
    if not pairs:
        raise ValueError(f"no Krea2 LoRA tensor pairs: {path}")
    for target, pair in pairs.items():
        expected = targets.get(target + ".weight")
        if expected is None:
            raise ValueError(f"LoRA target is not compatible with Krea2: {target}")
        if "alpha" in pair and prod(pair["alpha"]) != 1:
            raise ValueError(f"LoRA alpha must be scalar: {target}")
        if {"A", "B"} <= pair.keys() and not {"W1", "W2"} & pair.keys():
            a, b = pair["A"], pair["B"]
            if len(a) < 2 or len(b) < 2 or a[0] <= 0 or a[0] != prod(b[1:]):
                raise ValueError(f"invalid Krea2 LoRA rank: {target}")
            actual = (b[0], prod(a[1:]))
        elif {"W1", "W2"} <= pair.keys() and not {"A", "B"} & pair.keys():
            w1, w2 = pair["W1"], pair["W2"]
            if len(w1) != 2 or len(w2) != 2:
                raise ValueError(f"unsupported Krea2 LoKR dimensions: {target}")
            actual = tuple(left * right for left, right in zip(w1, w2))
        else:
            raise ValueError(f"incomplete Krea2 LoRA tensor pair: {target}")
        if actual != expected:
            raise ValueError(
                f"LoRA target {target} has shape {actual}, "
                f"but Krea2 requires {expected}"
            )
