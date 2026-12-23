"""Krea 2 checkpoint, LoRA, VAE and text-encoder loading and asset checks."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import torch

from .. import accel
from ..asset_checks import Shapes, weight_shapes
from ..loaders import (
    DEFAULT_MODEL_ROOT,
    _load_into,
    _require_family_lora,
    load_quantized_into,
    load_state_dict,
    require_model,
)
from ..lora import meta_weight_shapes, validate_lora_file, with_kohya_names
from ..models.dit import Krea2Config, SingleStreamDiT
from ..models.vae import WanVAE
from .krea2_contract import TEXT_TAP_LAYERS

logger = logging.getLogger(__name__)
#: Diffusers module names whose native module is not a plain rename.
_DIFFUSERS_EXACT_TARGETS = {
    "transformer.img_in": "first",
    "transformer.final_layer.linear": "last.linear",
    "transformer.time_embed.linear_1": "tmlp.0",
    "transformer.time_embed.linear_2": "tmlp.2",
    "transformer.time_mod_proj": "tproj.1",
    "transformer.txt_in.linear_1": "txtmlp.1",
    "transformer.txt_in.linear_2": "txtmlp.3",
}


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


def lora_target(stem: str) -> str:
    """The Krea 2 DiT module an adapter tensor stem names: native
    (``diffusion_model.<module>``) or official diffusers
    (``transformer.<module>``) names. Other stems are returned unchanged and
    match no module (Kohya stems resolve against the model's own modules)."""
    if stem.startswith("diffusion_model."):
        return stem.removeprefix("diffusion_model.").replace(
            "txtfusion.layerwise.blocks.",
            "txtfusion.layerwise_blocks.",
        ).replace(
            "txtfusion.refiner.blocks.",
            "txtfusion.refiner_blocks.",
        )
    exact = _DIFFUSERS_EXACT_TARGETS.get(stem)
    if exact is not None:
        return exact
    if not stem.startswith("transformer."):
        return stem
    normalized = stem.removeprefix("transformer.")
    normalized = normalized.replace("transformer_blocks.", "blocks.")
    normalized = normalized.replace("text_fusion.", "txtfusion.")
    normalized = normalized.replace(".attn.to_gate", ".attn.gate")
    normalized = normalized.replace(".attn.to_k", ".attn.wk")
    normalized = normalized.replace(".attn.to_out.0", ".attn.wo")
    normalized = normalized.replace(".attn.to_q", ".attn.wq")
    normalized = normalized.replace(".attn.to_v", ".attn.wv")
    return normalized.replace(".ff.", ".mlp.")


@lru_cache(maxsize=1)
def _standard_lora_targets() -> Shapes:
    return meta_weight_shapes(lambda: SingleStreamDiT(Krea2Config()))


def validate_krea2_lora(path: str | Path, targets: Shapes | None = None) -> None:
    """Check a LoRA against the standard Krea 2 DiT, or against ``targets``
    (a checkpoint's tensor shapes) when given."""
    targets = _standard_lora_targets() if targets is None else {
        name.removesuffix(".weight"): shape
        for name, shape in targets.items() if name.endswith(".weight")
    }
    validate_lora_file(
        path, with_kohya_names(targets, lora_target), targets, label="Krea2",
    )
