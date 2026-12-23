"""Krea 2 checkpoint, LoRA, VAE and text-encoder loading and asset checks."""

from __future__ import annotations

import logging
from functools import lru_cache
from math import prod
from pathlib import Path

import torch

from .. import accel
from ..asset_checks import Shapes, lora_tensor_pairs, weight_shapes
from ..loaders import (
    DEFAULT_MODEL_ROOT,
    _load_into,
    _require_family_lora,
    load_quantized_into,
    load_state_dict,
    require_model,
)
from ..lora import ADAPTER_SUFFIXES, _normalize_target
from ..models.dit import Krea2Config, SingleStreamDiT
from ..models.vae import WanVAE
from .krea2_contract import TEXT_TAP_LAYERS

logger = logging.getLogger(__name__)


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
    from ..quantization import parse_quantized_checkpoint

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
    return load_quantized_into(
        model, checkpoint, device=device, dtype=dtype,
        fp8_backend=fp8_backend, int8_backend=int8_backend, reserve_conversion=True,
    )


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
        tap_layers=TEXT_TAP_LAYERS,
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
    def parse(key: str) -> tuple[str, str] | None:
        for suffix, slot in ADAPTER_SUFFIXES:
            if key.endswith(suffix):
                source = key[:-len(suffix)]
                return kohya.get(source, _normalize_target(source, "diffusion_model.")), slot
        return None

    for target, pair in lora_tensor_pairs(path, parse, "Krea2").items():
        expected = targets.get(target + ".weight")
        if expected is None:
            raise ValueError(f"LoRA target is not compatible with Krea2: {target}")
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
